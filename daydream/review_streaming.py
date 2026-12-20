"""Streaming micro-challenge pump and cross-batch boundary overlap.

Dispatches fresh-context 1-3 claim micro-challenges on an isolated challenge budget as soon as
discovery admits unresolved revision-1 claims, sharing one challenge round token across concurrent
micro-challenges and relying on ``Review.owners`` so no ``(uid, rev)`` is ever double-challenged.
"""
from __future__ import annotations

import logging
import secrets
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from functools import partial
from typing import TYPE_CHECKING

import anyio

from daydream import review_capacity as cap
from daydream.backends.pi_hosted import UnsupportedHostedPolicy
from daydream.evidence.lifecycle import maybe_fork
from daydream.json_utils import canonical_json
from daydream.prompt_budget import truncate_utf8_to_budget
from daydream.review_budget import ReasonCode
from daydream.review_capacity import FINALIZATION_S, MIN_WORK_CALLS, DispatchSpec
from daydream.review_engine import LARGEST_TOOL_RESULT_BYTES

if TYPE_CHECKING:
    from collections.abc import AsyncIterator, Awaitable, Callable, Collection, Mapping, Sequence
    from contextlib import AbstractAsyncContextManager

    from daydream.backends import Backend
    from daydream.committed_review_model import Claim, Settings
    from daydream.evidence.recorder import EvidenceRecorder
    from daydream.review_budget import BudgetLedger, StopRecord
    from daydream.review_engine import Review
    from daydream.review_enrichment_models import BuiltChangeSummary
    from daydream.review_enrichments import Enrichments, SummaryTask
    from daydream.review_system1_hooks import System1Hooks
    from daydream.system1_triage import CoupledBatchPair

logger = logging.getLogger(__name__)
MICRO_CHALLENGE_MAX_CLAIMS, STREAM_CHALLENGE_CALL_CAP = 3, 12

type SlotDispatch = Callable[[AbstractAsyncContextManager[None], str, DispatchSpec, str], Awaitable[None]]


class Signal:
    """Lossless event-loop wake primitive for zero-polling streaming coordination."""

    def __init__(self) -> None:
        self._event = anyio.Event()
        self.closed = False

    def notify(self) -> None:
        prev, self._event = self._event, anyio.Event()
        prev.set()

    def close(self) -> None:
        self.closed = True
        self._event.set()

    async def wait_unless(self, ready: Callable[[], bool]) -> bool:
        """Wait until ``ready()`` holds or the signal closes; returns ``False`` once closed."""
        while not self.closed:
            if ready():
                return True
            await self._event.wait()
        return False


async def _run_guarded(
    work: Callable[[], Awaitable[None]], unsupported: list[UnsupportedHostedPolicy],
    on_finally: Callable[[], None] | None = None, *, scope: anyio.CancelScope | None = None,
) -> None:
    try:
        await work()
    except UnsupportedHostedPolicy as exc:
        unsupported.append(exc)
        if scope is not None:
            scope.cancel()
    finally:
        if on_finally is not None:
            on_finally()


def _cluster_units(group: Mapping[str, int], clusters: Sequence[Sequence[str]]) -> list[tuple[str, ...]]:
    cluster_of: dict[str, tuple[str, ...]] = {}
    for cluster in clusters:
        present = tuple(uid for uid in dict.fromkeys(cluster) if uid in group)
        if len(present) >= 2 and all(uid not in cluster_of for uid in present):
            cluster_of.update(dict.fromkeys(present, present))
    emitted, units = set[str](), list[tuple[str, ...]]()
    for uid in group:
        if uid not in emitted and (unit := tuple(u for u in cluster_of.get(uid, (uid,)) if u not in emitted)):
            emitted.update(unit)
            units.append(unit)
    return units


def _split_oversized_group(
    group: Mapping[str, int], *, max_claims: int, clusters: Sequence[Sequence[str]],
) -> list[dict[str, int]]:
    """Keep System 1 duplicate clusters atomic up to *max_claims*, splitting larger units into micro-challenges."""
    if len(group) <= max_claims:
        return [dict(group)]
    out: list[dict[str, int]] = []
    for unit in _cluster_units(group, clusters):
        for piece in (unit[i:i + max_claims] for i in range(0, len(unit), max_claims)):
            if not out or len(out[-1]) + len(piece) > max_claims:
                out.append({})
            out[-1].update((uid, group[uid]) for uid in piece)
    return out


def chunk_challenge_claims(
    review: Review, batches: Sequence[Sequence[str]], system1: System1Hooks, *, has_fast: bool,
    allowed_pairs: Collection[tuple[str, int]] | None = None,
) -> list[dict[str, int]]:
    """Partition unowned pending claims into 1-3 claim micro-challenges grouped by batch."""
    batch_of = {review.targets[t].file: idx for idx, batch in reversed(list(enumerate(batches))) for t in batch}
    allowed = None if allowed_pairs is None else set(allowed_pairs)
    available = {c.uid: c for c in review.pending()
                 if f"{c.uid}@{c.revision}" not in review.owners
                 and (allowed is None or (c.uid, c.revision) in allowed)}
    if not available:
        return []
    allowances = {uid: batch_of.get(c.payload.file, 0) for uid, c in available.items()}
    sizes = {uid: len(canonical_json(c.model_dump(mode="json")).encode()) + 1 for uid, c in available.items()}
    s1_groups = system1.challenge_groups(
        allowances, sizes, has_fast=has_fast, available={uid: c.revision for uid, c in available.items()},
        max_bytes=LARGEST_TOOL_RESULT_BYTES)
    if s1_groups:
        clusters = () if system1.challenge is None else system1.challenge.duplicate_clusters
        return [chunk for grp in s1_groups for chunk in _split_oversized_group(
            grp, max_claims=MICRO_CHALLENGE_MAX_CLAIMS, clusters=clusters)]
    return _chunk_by_bucket(available, allowances, sizes, max_claims=MICRO_CHALLENGE_MAX_CLAIMS)


def _chunk_by_bucket(
    available: Mapping[str, Claim], allowances: Mapping[str, int], sizes: Mapping[str, int], *, max_claims: int,
) -> list[dict[str, int]]:
    chunks, used = dict[int, list[dict[str, int]]](), dict[int, int]()
    for uid, bucket in allowances.items():
        if (bucket not in chunks or len(chunks[bucket][-1]) >= max_claims
                or used[bucket] + sizes[uid] > LARGEST_TOOL_RESULT_BYTES):
            chunks.setdefault(bucket, []).append({})
            used[bucket] = 1
        chunks[bucket][-1][uid] = available[uid].revision
        used[bucket] += sizes[uid]
    return [chunk for bucket_chunks in chunks.values() for chunk in bucket_chunks]


@dataclass(frozen=True)
class CrossBoundary:
    """Deterministic cross-batch edges, boundary target set, and pre-inlined focused excerpts."""

    pairs: tuple[CoupledBatchPair, ...]
    boundary_targets: frozenset[str]

    @property
    def has_edges(self) -> bool:
        return bool(self.boundary_targets)

    def ready_for_overlap(self, batches: Sequence[Sequence[str]], review: Review) -> bool:
        """Whether boundary targets (or a completed batch when decoupled) are decided while trailing work remains."""
        if not any(t not in review.decisions for batch in batches for t in batch):
            return False
        if self.boundary_targets:
            return all(t in review.decisions for t in self.boundary_targets)
        return any(bool(batch) and all(t in review.decisions for t in batch) for batch in batches)


def analyze_cross_boundaries(batches: Sequence[Sequence[str]], review: Review,
                             import_graph: Mapping[str, set[str]]) -> CrossBoundary:
    """Compute cross-batch import boundaries and bounded pre-inlined excerpts for ``cross_assignment``."""
    if len(batches) < 2:
        return CrossBoundary((), frozenset())
    from daydream import system1_triage as s1t  # noqa: PLC0415 -- keep System 1 lazy at CLI startup

    files = [tuple(dict.fromkeys(review.targets[t].file for t in batch)) for batch in batches]
    edges_by_pair = s1t.find_cross_batch_edges(files, import_graph)
    if not edges_by_pair:
        return CrossBoundary((), frozenset())
    excerpts = [truncate_utf8_to_budget("\n".join(review.inputs.diffs[t] for t in batch),
                                        s1t.CROSS_SUMMARY_DIFF_PER_BATCH_BYTES) for batch in batches]
    ranked = sorted(edges_by_pair, key=lambda pair: (-len(edges_by_pair[pair]), pair))[:s1t.MAX_FOCUSED_CROSS_PAIRS]
    pairs = tuple(s1t.CoupledBatchPair(a, b, files[a], files[b], tuple(edges_by_pair[(a, b)]), 1.0,
                                       excerpts[a], excerpts[b]) for a, b in ranked)
    edge_files = {p for edges in edges_by_pair.values() for edge in edges for p in edge}
    boundary_targets = frozenset(t for b in batches for t in b if review.targets[t].file in edge_files)
    return CrossBoundary(pairs, boundary_targets)


def cross_pairs_ready(pairs: Sequence[CoupledBatchPair], batches: Sequence[Sequence[str]], review: Review) -> bool:
    """Whether every target participating in *pairs* (edge endpoints, or whole batches if edge-free) is decided."""
    for pair in pairs:
        files = {p for edge in pair.import_edges for p in edge}
        if any(t not in review.decisions and (not files or review.targets[t].file in files)
               for idx in (pair.batch_a, pair.batch_b) for t in batches[idx]):
            return False
    return True


async def run_with_overlapping_cross(
    boundary: CrossBoundary, batches: Sequence[Sequence[str]], review: Review, signal: Signal,
    run_local: Callable[[], Awaitable[None]], run_cross: Callable[[], Awaitable[bool]],
) -> bool:
    """Run local discovery alongside an overlapping cross-assignment once boundary targets settle."""
    started, unsupported = False, list[UnsupportedHostedPolicy]()

    async def cross_task(scope: anyio.CancelScope) -> None:
        async def _dispatch() -> None:
            nonlocal started
            started = await run_cross()

        if await signal.wait_unless(lambda: boundary.ready_for_overlap(batches, review)):
            await _run_guarded(_dispatch, unsupported, scope=scope)

    async with anyio.create_task_group() as group:
        group.start_soon(partial(_run_guarded, run_local, unsupported, signal.close, scope=group.cancel_scope))
        group.start_soon(cross_task, group.cancel_scope)
    if unsupported:
        raise unsupported[0]
    return started


def recovery_groups(
    review: Review, system1: System1Hooks, unsupplied: set[str],
) -> list[tuple[list[str], bool]]:
    """Collect follow-up batches and solo capacity-stopped targets for overlap recovery."""
    latest = {t: a for a in review.attempts.values() if a.attempt_id in review.closed_attempts
              and a.kind in {"discovery", "follow_up"} for t in a.targets}
    cap_solo = {t for t, a in latest.items() if len(a.targets) == 1 and cap.capacity_stopped(review, a.attempt_id)}
    left = [t for t in review.undecided() if not (t in unsupplied and t in cap_solo)]
    sup = system1.order_batches(review.inputs.batches([t for t in left if t not in cap_solo], system1.import_graph),
                                review)
    return [*((batch, True) for batch in sup),
            *(([t], False) for t in system1.order([t for t in left if t in cap_solo], review))]


def diff_by_file(review: Review) -> dict[str, str]:
    """Aggregate captured target diffs by file path."""
    by_file: dict[str, str] = {}
    for target in review.inputs.targets:
        by_file[target.file] = by_file.get(target.file, "") + review.inputs.diffs[target.target_id]
    return by_file


def settle_attempt(review: Review, attempt_id: str, budget: BudgetLedger, stop: StopRecord | None, *,
                   settled: bool, route: str | None) -> None:
    """Close authority before recording; unsettled or uncleaned native work is a backend failure."""
    review.close(attempt_id)
    binding = review.attempts[attempt_id].binding
    if stop is None and not (settled and binding is not None and binding.cleanup_complete):
        stop = budget.stop(ReasonCode.BACKEND_FAILURE)
    review.finish(attempt_id, stop, settled=settled, allocation=budget.limit, route=route)


@dataclass(frozen=True)
class PumpContext:
    """Immutable collaborators for one review's streaming challenge pump."""

    review: Review
    batches: Sequence[Sequence[str]]
    system1: System1Hooks
    settings: Settings
    gate: cap.CapacityGate
    backend: Backend
    budget: BudgetLedger
    diff_by_file: Mapping[str, str]
    has_fast: bool


class StreamingChallengePump:
    """Event-driven pump dispatching revision-1 micro-challenges concurrently with discovery."""

    def __init__(self, ctx: PumpContext, recorder: EvidenceRecorder | None, dispatch: SlotDispatch) -> None:
        self._ctx, self._recorder, self._dispatch = ctx, recorder, dispatch
        self.token, self._drain_on_stop, self._signal = secrets.token_hex(16), True, Signal()
        self.attempted, self.dispatched = set[tuple[str, int]](), list[str]()
        self.unsupported: list[UnsupportedHostedPolicy] = []
        self._active: dict[int, BudgetLedger] = {}
        self._workers: anyio.abc.TaskGroup | None = None

    def notify(self) -> None:
        self._signal.notify()

    def stop(self, *, drain: bool = True) -> None:
        self._drain_on_stop = self._drain_on_stop and drain
        self._signal.close()

    def _ready_pairs(self) -> set[tuple[str, int]]:
        r = self._ctx.review
        return {(c.uid, 1) for c in r.pending()
                if c.revision == 1 and (c.uid, 1) not in self.attempted and f"{c.uid}@1" not in r.owners}

    def _uncommitted_calls(self) -> int:
        return cap.uncommitted_calls(self._ctx.budget, self._active.values())

    def _budget_open(self) -> bool:
        ctx = self._ctx
        return (not self.unsupported and not ctx.budget.expired()
                and len(self._active) < ctx.gate.limit(ctx.backend)
                and self._uncommitted_calls() >= MIN_WORK_CALLS)

    async def _run_worker(self, attempt_id: str, worker_budget: BudgetLedger) -> None:
        ctx = self._ctx
        spec = DispatchSpec(ctx.budget, {"finalization_s": FINALIZATION_S}, budget=worker_budget)
        try:
            await _run_guarded(
                lambda: self._dispatch(
                    ctx.gate.priority_slot(ctx.backend, priority=cap.SlotPriority.STREAM_CHALLENGE),
                    attempt_id, spec, self.token),
                self.unsupported)
        finally:
            self._active.pop(id(worker_budget), None)
            worker_budget.release()
            if self.unsupported:
                self.stop(drain=False)
                if self._workers is not None:
                    self._workers.cancel_scope.cancel()
            else:
                self.notify()

    async def _drain_wave(self, workers: anyio.abc.TaskGroup) -> None:
        ctx = self._ctx
        if not self._budget_open() or not (ready := self._ready_pairs()):
            return
        await ctx.system1.challenge_triage(ctx.review, ctx.diff_by_file, ctx.budget, ctx.settings)
        chunks = chunk_challenge_claims(
            ctx.review, ctx.batches, ctx.system1, has_fast=ctx.has_fast, allowed_pairs=ready)
        uncommitted = self._uncommitted_calls()
        free_workers = max(0, ctx.gate.limit(ctx.backend) - len(self._active))
        slots = min(free_workers, uncommitted // MIN_WORK_CALLS)
        if not chunks or self.unsupported or ctx.budget.expired() or slots < 1:
            return
        capped = chunks[:slots]
        allocs = [min(STREAM_CHALLENGE_CALL_CAP, share) for share in cap.split_calls(uncommitted, len(capped))]
        attempt_ids = ctx.review.plan("challenge", claims=capped)
        for chunk in capped:
            self.attempted.update(chunk.items())
        self.dispatched.extend(attempt_ids)
        cap.emit_schedule_event(self._recorder, "challenge", "work_round", {
            "kind": "challenge", "attempt_ids": list(attempt_ids), "concurrency_limit": ctx.gate.limit(ctx.backend),
            "wall_remaining_s": cap.round_seconds(ctx.budget.remaining_s()), "allocations": list(allocs),
        })
        for attempt_id, alloc in zip(attempt_ids, allocs, strict=True):
            worker_budget = ctx.budget.carve("committed:challenge", limit=alloc)
            self._active[id(worker_budget)] = worker_budget
            workers.start_soon(self._run_worker, attempt_id, worker_budget)

    async def run(self) -> None:
        """Pump revision-1 micro-challenges until ``stop()`` and all spawned workers finish."""
        async with anyio.create_task_group() as workers:
            self._workers = workers
            while await self._signal.wait_unless(lambda: bool(self._ready_pairs()) and self._budget_open()):
                await self._drain_wave(workers)
            if self._drain_on_stop:
                await self._drain_wave(workers)
        self._workers = None
        if self.unsupported:
            raise self.unsupported[0]


async def run_streaming_stage(
    review: Review, pump: StreamingChallengePump, decision_signal: Signal | None,
    investigate: Callable[[], Awaitable[None]],
) -> None:
    """Bind ``Review`` admission callbacks and run investigation concurrently with the challenge pump."""
    unsupported: list[UnsupportedHostedPolicy] = []
    review.on_claims_admitted = pump.notify
    review.on_decisions_admitted = None if decision_signal is None else decision_signal.notify
    try:
        async with anyio.create_task_group() as group:
            group.start_soon(partial(_run_guarded, investigate, unsupported,
                                     lambda: pump.stop(drain=not unsupported), scope=group.cancel_scope))
            group.start_soon(partial(_run_guarded, pump.run, unsupported, scope=group.cancel_scope))
    finally:
        review.on_claims_admitted = None
        review.on_decisions_admitted = None
    if unsupported:
        raise unsupported[0]


@dataclass
class _PendingSummary:
    """State of one concurrent change-summary task joined before sealing."""

    outcome: tuple[BuiltChangeSummary | None, int] | None = None
    done: anyio.Event = field(default_factory=anyio.Event)
    wait_scope: anyio.CancelScope = field(default_factory=anyio.CancelScope)

    async def resolve(self) -> tuple[BuiltChangeSummary | None, int] | None:
        self.wait_scope.cancel()
        await self.done.wait()
        return self.outcome


async def _run_background_summary(
    gate: cap.CapacityGate, backend: Backend, ready: anyio.Event, enrichments: Enrichments,
    recorder: EvidenceRecorder | None, pending: _PendingSummary,
) -> None:
    try:
        with pending.wait_scope:
            await gate.acquire_spare(backend, ready)
            pending.outcome = (None, 0)
        if pending.outcome is None:
            return
        async with maybe_fork(recorder, "committed-summary"):
            pending.outcome = await enrichments.run_summary_isolated()
    except Exception as exc:  # noqa: BLE001 -- an enrichment never fails the review
        logger.warning("Concurrent review summary failed (%s): %s", type(exc).__name__, exc)
    finally:
        if pending.outcome is not None:
            gate.release_spare(backend)
        pending.done.set()


@asynccontextmanager
async def concurrent_summary(
    gate: cap.CapacityGate, backend: Backend, ready: anyio.Event, enrichments: Enrichments,
    recorder: EvidenceRecorder | None, *, enabled: bool,
) -> AsyncIterator[SummaryTask | None]:
    """Run one background change summary in a task group that joins or cancels cleanly before exit."""
    if not enabled:
        yield None
        return
    pending = _PendingSummary()
    raised: Exception | None = None
    async with anyio.create_task_group() as group:
        group.start_soon(_run_background_summary, gate, backend, ready, enrichments, recorder, pending)
        try:
            yield pending.resolve
            pending.wait_scope.cancel()
        except Exception as exc:  # noqa: BLE001 -- unwrap body error after joining background summary
            raised = exc
            group.cancel_scope.cancel()
    if raised is not None:
        raise raised


def exhausted_code(ledger: BudgetLedger, *, limit: int | None = None) -> ReasonCode | None:
    """Return wall or tool-budget exhaustion when *ledger* cannot fund another attempt."""
    if ledger.expired():
        return ReasonCode.HOST_WALL_BUDGET_EXHAUSTION
    rem = ledger.remaining_tool_calls
    avail = rem if limit is None or rem is None else min(rem, limit)
    return ReasonCode.HOST_TOOL_BUDGET_EXHAUSTION if avail is not None and avail < ledger.start_floor else None
