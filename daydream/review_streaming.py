"""Continuous barrierless challenge pool and concurrent cross-assignment.

Dispatches fresh-context 1-3 claim micro-challenges concurrently with investigation on the challenge
reserve, promotes seamlessly to the full review ledger without draining active workers, and dispatches
inline revisions and retries under ``Review.owners`` single-ownership with per-revision framing tokens.
"""
from __future__ import annotations

import asyncio
import secrets
from contextlib import AsyncExitStack, asynccontextmanager
from dataclasses import dataclass
from functools import partial
from typing import TYPE_CHECKING

import anyio

from daydream import review_capacity as cap
from daydream.backends.pi_hosted import UnsupportedHostedPolicy
from daydream.json_utils import canonical_json
from daydream.observability.spans import record_stop
from daydream.prompt_budget import truncate_utf8_to_budget
from daydream.review_capacity import FINALIZATION_S, MIN_WORK_CALLS, DispatchSpec
from daydream.review_engine import LARGEST_TOOL_RESULT_BYTES

if TYPE_CHECKING:
    from collections.abc import AsyncIterator, Awaitable, Callable, Collection, Mapping, Sequence
    from contextlib import AbstractAsyncContextManager

    from daydream.backends import Backend
    from daydream.committed_review_model import Claim, Settings
    from daydream.evidence.recorder import EvidenceRecorder
    from daydream.review_budget import BudgetLedger, ReasonCode
    from daydream.review_engine import Review
    from daydream.review_system1_hooks import System1Hooks
    from daydream.system1_triage import CoupledBatchPair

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
    work: Callable[[], Awaitable[None]], aborts: list[UnsupportedHostedPolicy | asyncio.CancelledError],
    on_finally: Callable[[], None] | None = None, *, scope: anyio.CancelScope | None = None,
) -> None:
    try:
        await work()
    except UnsupportedHostedPolicy as exc:
        aborts.append(exc)
        if scope is not None:
            scope.cancel()
    except asyncio.CancelledError as exc:
        if scope is not None and not scope.cancel_called:
            aborts.append(exc)
            scope.cancel()
        raise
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


def _chunk_revision(
    available: Mapping[str, Claim], batch_of: Mapping[str, int], system1: System1Hooks, *, has_fast: bool,
) -> list[dict[str, int]]:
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


def chunk_challenge_claims(
    review: Review, batches: Sequence[Sequence[str]], system1: System1Hooks, *, has_fast: bool,
    allowed_pairs: Collection[tuple[str, int]] | None = None,
) -> list[dict[str, int]]:
    """Partition unowned pending claims into single-revision 1-3 claim micro-challenges grouped by batch."""
    batch_of = {review.targets[t].file: idx for idx, batch in reversed(list(enumerate(batches))) for t in batch}
    allowed = None if allowed_pairs is None else set(allowed_pairs)
    available = {c.uid: c for c in review.pending()
                 if f"{c.uid}@{c.revision}" not in review.owners
                 and (allowed is None or (c.uid, c.revision) in allowed)}
    if not available:
        return []
    revs = sorted({c.revision for c in available.values()})
    return [chunk for rev in revs for chunk in _chunk_revision(
        {uid: c for uid, c in available.items() if c.revision == rev}, batch_of, system1, has_fast=has_fast)]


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


def analyze_cross_boundaries(
    batches: Sequence[Sequence[str]], review: Review, import_graph: Mapping[str, set[str]],
) -> tuple[CoupledBatchPair, ...]:
    """The highest-coupling cross-batch import pairs, with bounded pre-inlined excerpts for ``cross_assignment``."""
    from daydream import system1_triage as s1t  # noqa: PLC0415 -- keep System 1 lazy at CLI startup

    files = [tuple(dict.fromkeys(review.targets[t].file for t in batch)) for batch in batches]
    edges_by_pair = s1t.find_cross_batch_edges(files, import_graph)
    ranked = sorted(edges_by_pair, key=lambda pair: (-len(edges_by_pair[pair]), pair))[:s1t.MAX_FOCUSED_CROSS_PAIRS]
    excerpts = {index: truncate_utf8_to_budget("\n".join(review.inputs.diffs[t] for t in batches[index]),
                                               s1t.CROSS_SUMMARY_DIFF_PER_BATCH_BYTES)
                for index in {index for pair in ranked for index in pair}}
    return tuple(s1t.CoupledBatchPair(a, b, files[a], files[b], tuple(edges_by_pair[(a, b)]), 1.0,
                                      excerpts[a], excerpts[b]) for a, b in ranked)


async def run_concurrently(*works: Callable[[], Awaitable[None]]) -> None:
    """Run *works* together; an unsupported hosted policy in one cancels the others and is raised."""
    aborts = list[UnsupportedHostedPolicy | asyncio.CancelledError]()
    async with anyio.create_task_group() as group:
        for work in works:
            group.start_soon(partial(_run_guarded, work, aborts, scope=group.cancel_scope))
    if aborts:
        raise aborts[0]


@dataclass(frozen=True)
class PumpContext:
    """Immutable collaborators for one review's continuous challenge pool."""

    review: Review
    batches: Sequence[Sequence[str]]
    system1: System1Hooks
    settings: Settings
    gate: cap.CapacityGate
    backend: Backend
    budget: BudgetLedger
    diff_by_file: Mapping[str, str]
    has_fast: bool | Callable[[], bool]
    resolve: Callable[[str], str] = str


class StreamingChallengePump:
    """Event-driven continuous challenge pool across streaming and final modes."""

    def __init__(
        self, ctx: PumpContext, recorder: EvidenceRecorder | None, dispatch: SlotDispatch,
        *, final_mode: bool = False, discovery_backend: Backend | None = None,
    ) -> None:
        self._ctx, self._recorder, self._dispatch = ctx, recorder, dispatch
        self._parent, self._final_mode, self._aborted = ctx.budget, final_mode, False
        self._discovery_backend = discovery_backend
        self._signal, self._rev_tokens = Signal(), dict[int, str]()
        self.attempted, self.dispatched = set[tuple[str, int]](), list[str]()
        self._prog, self._retry, self._retried_stops = (set[tuple[str, int]]() for _ in range(3))
        self._aborts: list[UnsupportedHostedPolicy | asyncio.CancelledError] = []
        self._active: dict[int, BudgetLedger] = {}
        self._floor: set[int] = set()
        self._queued_stream: dict[int, anyio.CancelScope] = {}
        self._workers: anyio.abc.TaskGroup | None = None

    def notify(self) -> None:
        self._signal.notify()

    def promote_to_final(self, ledger: BudgetLedger | None = None) -> None:
        """Switch new worker carving to *ledger* and final priority without draining active workers."""
        if ledger is not None:
            self._parent = ledger
        self._final_mode = True
        self._signal.notify()

    def stop(self) -> None:
        self._aborted = True
        self._signal.close()

    def fold_retries(self, attempt_ids: Sequence[str]) -> None:
        if not attempt_ids:
            return
        new_prog, new_retry = cap.retryable_claims(
            self._ctx.review, attempt_ids, self._ctx.resolve, retried_stops=self._retried_stops)
        self._prog |= new_prog
        self._retry = (self._retry | new_retry) - self._prog - self._retried_stops

    def _ready_pairs(self) -> set[tuple[str, int]]:
        r = self._ctx.review
        pending = {(c.uid, c.revision) for c in r.pending()}
        self._prog &= pending
        self._retry = (self._retry & pending) - self._prog - self._retried_stops
        return {pair for pair in (pending - self.attempted) | self._prog | self._retry
                if f"{pair[0]}@{pair[1]}" not in r.owners}

    @property
    def _minimum(self) -> int:
        return 1 if self._final_mode else MIN_WORK_CALLS

    def _refusal_code(self) -> ReasonCode | None:
        return self._parent.refusal_code(avail=self._parent.remaining_tool_calls, start_floor=self._minimum)

    def _budget_open(self) -> bool:
        ctx = self._ctx
        return not self._aborted and len(self._active) < ctx.gate.limit(ctx.backend) and self._refusal_code() is None

    def _should_wake(self) -> bool:
        if self._aborted:
            return True
        ready = self._ready_pairs()
        if ready and self._budget_open():
            return True
        return self._final_mode and not self._active and (not ready or self._refusal_code() is not None)

    def _stream_floor_limit(self) -> int:
        ctx = self._ctx
        limit = ctx.gate.limit(ctx.backend)
        if self._discovery_backend is not None:
            limit = min(limit, ctx.gate.limit(self._discovery_backend))
        return min(2, limit // 4)

    def _worker_priority(self, key: int) -> cap.SlotPriority:
        if self._final_mode:
            self._floor.discard(key)
            return cap.SlotPriority.CHALLENGE
        if key in self._floor or len(self._floor) < self._stream_floor_limit():
            self._floor.add(key)
            return cap.SlotPriority.STREAM_FLOOR
        return cap.SlotPriority.STREAM_CHALLENGE

    def _promote_queued(self) -> None:
        if self._final_mode or self._aborted or self._aborts:
            return
        while self._queued_stream and len(self._floor) < self._stream_floor_limit():
            q_key = next(iter(self._queued_stream))
            self._queued_stream.pop(q_key).cancel()
            self._floor.add(q_key)

    async def _enter_cancellable_slot(
        self, key: int, cm: AbstractAsyncContextManager[None], stack: AsyncExitStack,
    ) -> bool:
        with anyio.CancelScope() as scope:
            self._queued_stream[key] = scope
            try:
                await stack.enter_async_context(cm)
            finally:
                self._queued_stream.pop(key, None)
        await anyio.lowlevel.checkpoint_if_cancelled()
        return not scope.cancelled_caught

    @asynccontextmanager
    async def _worker_slot(self, key: int) -> AsyncIterator[None]:
        async with AsyncExitStack() as stack:
            while True:
                prio = self._worker_priority(key)
                cm = self._ctx.gate.priority_slot(self._ctx.backend, priority=prio)
                if prio != cap.SlotPriority.STREAM_CHALLENGE or not self._stream_floor_limit():
                    await stack.enter_async_context(cm)
                    break
                if await self._enter_cancellable_slot(key, cm, stack):
                    break
            yield

    async def _run_worker(self, attempt_id: str, revision: int, worker_budget: BudgetLedger) -> None:
        key = id(worker_budget)
        spec = DispatchSpec(self._parent, {"finalization_s": FINALIZATION_S}, budget=worker_budget)
        token = self._rev_tokens.setdefault(revision, secrets.token_hex(16))
        try:
            await _run_guarded(
                lambda: self._dispatch(self._worker_slot(key), attempt_id, spec, token),
                self._aborts, scope=None if self._workers is None else self._workers.cancel_scope)
        finally:
            self.fold_retries([attempt_id])
            self._queued_stream.pop(key, None)
            self._floor.discard(key)
            self._active.pop(key, None)
            worker_budget.release()
            if self._aborts:
                self.stop()
                if self._workers is not None:
                    self._workers.cancel_scope.cancel()
            else:
                self._promote_queued()
                self._signal.notify()

    async def _dispatch_ready(self, workers: anyio.abc.TaskGroup) -> None:
        ctx = self._ctx
        await ctx.system1.challenge_triage(ctx.review, ctx.diff_by_file, self._parent, ctx.settings)
        if not self._budget_open() or not (ready := self._ready_pairs()):
            return
        has_fast = ctx.has_fast() if callable(ctx.has_fast) else ctx.has_fast
        chunks = chunk_challenge_claims(
            ctx.review, ctx.batches, ctx.system1, has_fast=has_fast, allowed_pairs=ready)
        avail = self._parent.remaining_tool_calls
        free = max(0, ctx.gate.limit(ctx.backend) - len(self._active))
        limit = None if self._final_mode else STREAM_CHALLENGE_CALL_CAP
        capped = chunks[:free if avail is None else min(free, avail // self._minimum)]
        if not capped:
            return
        pool = self._parent.carve_pool("committed:challenge", len(capped), minimum=self._minimum, limit=limit)
        if not pool:
            return
        attempt_ids = ctx.review.plan("challenge", claims=capped)
        sent = {pair for chunk in capped for pair in chunk.items()}
        self._prog, self._retried_stops, self._retry, self.attempted = (
            self._prog - sent, self._retried_stops | (sent & self._retry), self._retry - sent, self.attempted | sent)
        self.dispatched.extend(attempt_ids)
        cap.emit_schedule_event(self._recorder, "challenge", "work_round", {
            "kind": "challenge", "attempt_ids": list(attempt_ids), "concurrency_limit": ctx.gate.limit(ctx.backend),
            "wall_remaining_s": cap.round_seconds(self._parent.remaining_s()), "allocations": [],
            "shared_calls": avail, "minimum_per_assignment": self._minimum,
        })
        for attempt_id, chunk, worker_budget in zip(attempt_ids, capped, pool, strict=True):
            key = id(worker_budget)
            self._active[key] = worker_budget
            self._worker_priority(key)
            workers.start_soon(self._run_worker, attempt_id, next(iter(chunk.values())), worker_budget)

    def _finish_if_idle(self) -> bool:
        if not self._final_mode or self._active:
            return False
        if self._ready_pairs() and (code := self._refusal_code()) is not None:
            stop = self._parent.stop(code)
            record_stop(stop)
            self._ctx.review.host_stop("challenge", stop)
        return True

    async def run(self) -> None:
        """Continuously dispatch and drain challenge workers across streaming and final modes."""
        async with anyio.create_task_group() as workers:
            self._workers = workers
            while await self._signal.wait_unless(self._should_wake):
                if self._aborted:
                    break
                if self._ready_pairs() and self._budget_open():
                    await self._dispatch_ready(workers)
                elif self._finish_if_idle():
                    break
        self._workers = None
        if self._aborts:
            raise self._aborts[0]


async def run_streaming_stage(
    review: Review, pump: StreamingChallengePump, investigate: Callable[[], Awaitable[None]],
    *, final_ledger: BudgetLedger | None = None,
) -> None:
    """Bind the ``Review`` admission callback and run investigation concurrently with the challenge pool."""
    aborts: list[UnsupportedHostedPolicy | asyncio.CancelledError] = []
    review.on_claims_admitted = pump.notify

    async def _run_investigate() -> None:
        await investigate()
        pump.promote_to_final(final_ledger)

    try:
        async with anyio.create_task_group() as group:
            group.start_soon(partial(_run_guarded, _run_investigate, aborts, scope=group.cancel_scope))
            group.start_soon(partial(_run_guarded, pump.run, aborts, scope=group.cancel_scope))
    finally:
        review.on_claims_admitted = None
    if aborts:
        raise aborts[0]
