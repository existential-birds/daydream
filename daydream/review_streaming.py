"""Streaming micro-challenge pump, confirmed-set deduplication, and cross-batch boundary overlap.

Dispatches fresh-context 1-3 claim micro-challenges on an isolated challenge budget as soon as
discovery admits unresolved revision-1 claims, sharing one challenge round token across concurrent
micro-challenges and relying on ``Review.owners`` so no ``(uid, rev)`` is ever double-challenged.
"""
from __future__ import annotations

import re
import secrets
from dataclasses import dataclass
from functools import partial
from typing import TYPE_CHECKING

import anyio

from daydream import review_capacity as cap
from daydream.backends.pi_hosted import UnsupportedHostedPolicy
from daydream.evidence.lifecycle import phase_scope
from daydream.evidence.models import DaydreamPhase
from daydream.json_utils import canonical_json
from daydream.prompt_budget import truncate_utf8_to_budget
from daydream.review_capacity import FINALIZATION_S, DispatchSpec
from daydream.review_engine import LARGEST_TOOL_RESULT_BYTES
from daydream.severity import SEVERITY_RANK

if TYPE_CHECKING:
    from collections.abc import Awaitable, Callable, Collection, Mapping, Sequence
    from contextlib import AbstractAsyncContextManager

    from daydream.backends import Backend
    from daydream.committed_review_model import Claim, Settings
    from daydream.evidence.recorder import EvidenceRecorder
    from daydream.review_budget import BudgetLedger
    from daydream.review_engine import Review
    from daydream.review_system1_hooks import System1Hooks
    from daydream.system1_triage import CoupledBatchPair

MICRO_CHALLENGE_MAX_CLAIMS = 3
STREAM_CHALLENGE_CALL_CAP = 12
_DEDUP_LINE_RADIUS = 2
_DEDUP_JACCARD_MIN = 0.85
_DEDUP_S1_THRESHOLD = 0.90
_DEDUP_S1_BUDGET_S = 0.9
_TOKEN_RE = re.compile(r"[a-z0-9_]{2,}")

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
    emitted: set[str] = set()
    units: list[tuple[str, ...]] = []
    for uid in group:
        if uid in emitted:
            continue
        unit = tuple(u for u in cluster_of.get(uid, (uid,)) if u not in emitted)
        if unit:
            emitted.update(unit)
            units.append(unit)
    return units


def _split_oversized_group(
    group: Mapping[str, int], *, max_claims: int, clusters: Sequence[Sequence[str]],
) -> list[dict[str, int]]:
    """Keep System 1 duplicate clusters atomic while splitting unrelated claims into micro-challenges."""
    if len(group) <= max_claims:
        return [dict(group)]
    out: list[dict[str, int]] = []
    for unit in _cluster_units(group, clusters):
        if not out or len(out[-1]) + len(unit) > max_claims:
            out.append({})
        for uid in unit:
            out[-1][uid] = group[uid]
    return out


def chunk_challenge_claims(
    review: Review, batches: Sequence[Sequence[str]], system1: System1Hooks, *, has_fast: bool,
    allowed_pairs: Collection[tuple[str, int]] | None = None,
) -> list[dict[str, int]]:
    """Partition unowned pending claims into 1-3 claim micro-challenges grouped by batch."""
    max_claims = MICRO_CHALLENGE_MAX_CLAIMS
    batch_of = {review.targets[t].file: idx for idx, batch in reversed(list(enumerate(batches))) for t in batch}
    allowed = None if allowed_pairs is None else set(allowed_pairs)
    available = {
        c.uid: c for c in review.pending()
        if f"{c.uid}@{c.revision}" not in review.owners
        and (allowed is None or (c.uid, c.revision) in allowed)
    }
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
            grp, max_claims=max_claims, clusters=clusters)]
    return _chunk_by_bucket(available, allowances, sizes, max_claims=max_claims)


def _chunk_by_bucket(
    available: Mapping[str, Claim], allowances: Mapping[str, int], sizes: Mapping[str, int], *, max_claims: int,
) -> list[dict[str, int]]:
    chunks: dict[int, list[dict[str, int]]] = {}
    used: dict[int, int] = {}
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


def analyze_cross_boundaries(
    batches: Sequence[Sequence[str]], review: Review, import_graph: Mapping[str, set[str]],
) -> CrossBoundary:
    """Compute cross-batch import boundaries and bounded pre-inlined excerpts for ``cross_assignment``."""
    if len(batches) < 2:
        return CrossBoundary((), frozenset())
    from daydream.system1_triage import (  # noqa: PLC0415 -- keep System 1 lazy at CLI startup
        CROSS_SUMMARY_DIFF_PER_BATCH_BYTES,
        MAX_FOCUSED_CROSS_PAIRS,
        CoupledBatchPair,
        find_cross_batch_edges,
    )

    files = [tuple(dict.fromkeys(review.targets[t].file for t in batch)) for batch in batches]
    edges_by_pair = find_cross_batch_edges(files, import_graph)
    if not edges_by_pair:
        return CrossBoundary((), frozenset())
    excerpts = [
        truncate_utf8_to_budget("\n".join(review.inputs.diffs[t] for t in batch), CROSS_SUMMARY_DIFF_PER_BATCH_BYTES)
        for batch in batches
    ]
    ranked = sorted(edges_by_pair, key=lambda pair: (-len(edges_by_pair[pair]), pair))[:MAX_FOCUSED_CROSS_PAIRS]
    pairs = tuple(
        CoupledBatchPair(a, b, files[a], files[b], tuple(edges_by_pair[(a, b)]), 1.0, excerpts[a], excerpts[b])
        for a, b in ranked
    )
    boundary_targets = frozenset(t for pair in edges_by_pair for idx in pair for t in batches[idx])
    return CrossBoundary(pairs, boundary_targets)


async def run_with_overlapping_cross(
    boundary: CrossBoundary, batches: Sequence[Sequence[str]], review: Review, signal: Signal,
    run_local: Callable[[], Awaitable[None]], run_cross: Callable[[], Awaitable[None]],
) -> bool:
    """Run local discovery alongside an overlapping cross-assignment once boundary targets settle."""
    started = False
    unsupported: list[UnsupportedHostedPolicy] = []

    async def cross_task(scope: anyio.CancelScope) -> None:
        nonlocal started
        if await signal.wait_unless(lambda: boundary.ready_for_overlap(batches, review)):
            started = True
            await _run_guarded(run_cross, unsupported, scope=scope)

    async with anyio.create_task_group() as group:
        group.start_soon(partial(_run_guarded, run_local, unsupported, signal.close, scope=group.cancel_scope))
        group.start_soon(cross_task, group.cancel_scope)
    if unsupported:
        raise unsupported[0]
    return started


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
        self._ctx = ctx
        self._recorder = recorder
        self._dispatch = dispatch
        self.token = secrets.token_hex(16)
        self.attempted: set[tuple[str, int]] = set()
        self.dispatched: list[str] = []
        self.unsupported: list[UnsupportedHostedPolicy] = []
        self._active: set[BudgetLedger] = set()
        self._workers: anyio.abc.TaskGroup | None = None
        self._drain_on_stop = True
        self._signal = Signal()

    def notify(self) -> None:
        self._signal.notify()

    def stop(self, *, drain: bool = True) -> None:
        self._drain_on_stop = self._drain_on_stop and drain
        self._signal.close()

    def _ready_pairs(self) -> set[tuple[str, int]]:
        review = self._ctx.review
        return {
            (c.uid, 1) for c in review.pending()
            if c.revision == 1 and (c.uid, 1) not in self.attempted and f"{c.uid}@1" not in review.owners
        }

    def _uncommitted_calls(self) -> int:
        committed = sum(max(0, (b.limit or 0) - b.charged) for b in self._active)
        return max(0, cap.remaining_calls(self._ctx.budget) - committed)

    def _budget_open(self) -> bool:
        return not self.unsupported and not self._ctx.budget.expired() and self._uncommitted_calls() >= 1

    async def _run_worker(self, attempt_id: str, worker_budget: BudgetLedger) -> None:
        ctx = self._ctx
        spec = DispatchSpec(ctx.budget, {"finalization_s": FINALIZATION_S}, budget=worker_budget)
        try:
            await _run_guarded(
                lambda: self._dispatch(ctx.gate.priority_slot(ctx.backend), attempt_id, spec, self.token),
                self.unsupported)
        finally:
            self._active.discard(worker_budget)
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
        if not chunks or self.unsupported or ctx.budget.expired() or uncommitted < 1:
            return
        capped = chunks[:uncommitted]
        allocs = [min(STREAM_CHALLENGE_CALL_CAP, max(1, share)) for share in cap.split_calls(uncommitted, len(capped))]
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
            self._active.add(worker_budget)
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


def _norm_tokens(claim: Claim) -> set[str]:
    text = f"{claim.payload.claim} {claim.payload.trigger} {claim.payload.consequence}".lower()
    return set(_TOKEN_RE.findall(text))


def _ranges_overlap(left: Claim, right: Claim) -> bool:
    if left.payload.line is not None and right.payload.line is not None:
        return abs(left.payload.line - right.payload.line) <= _DEDUP_LINE_RADIUS
    file = left.payload.file
    left_ranges = [r.source_range for r in left.payload.evidence_refs if r.path == file and r.source_range is not None]
    right_ranges = [
        r.source_range for r in right.payload.evidence_refs if r.path == file and r.source_range is not None]
    return any(a.start <= b.end and b.start <= a.end for a in left_ranges for b in right_ranges)


def _is_text_duplicate(keeper: Claim, candidate: Claim) -> bool:
    if keeper.payload.file != candidate.payload.file or not _ranges_overlap(keeper, candidate):
        return False
    if " ".join(keeper.payload.claim.lower().split()) == " ".join(candidate.payload.claim.lower().split()):
        return True
    a, b = _norm_tokens(keeper), _norm_tokens(candidate)
    return bool(a and b) and len(a & b) / len(a | b) >= _DEDUP_JACCARD_MIN


def _confirmed_attempt(claim: Claim) -> str | None:
    return next((v.attempt_id for v in reversed(claim.verdicts)
                 if v.revision == claim.revision and v.verdict == "confirmed"), None)


async def dedup_confirmed_claims(review: Review, system1: System1Hooks, ledger: BudgetLedger) -> None:
    """Lightweight (<1s) deduplication over confirmed claims from independent micro-challenges."""
    confirmed = sorted(review.findings(), key=lambda c: (SEVERITY_RANK[c.payload.severity], c.id))
    if len(confirmed) < 2:
        return
    keepers: list[Claim] = []
    for candidate in confirmed:
        cand_attempt = _confirmed_attempt(candidate)
        dup_of = next((k for k in keepers if _confirmed_attempt(k) != cand_attempt
                       and _is_text_duplicate(k, candidate)), None)
        if dup_of is not None:
            review.host_dedup_claim(
                candidate.uid, duplicate_of=dup_of.uid,
                grounds=f"confirmed_set_dedup: restates confirmed finding {dup_of.uid}")
        else:
            keepers.append(candidate)
    await _dedup_confirmed_system1(review, system1, ledger, keepers)


def _cross_attempt_same_file_pairs(keepers: Sequence[Claim]) -> list[tuple[Claim, Claim]]:
    return [
        (left, right)
        for idx, left in enumerate(keepers)
        for right in keepers[idx + 1:]
        if left.payload.file == right.payload.file and _confirmed_attempt(left) != _confirmed_attempt(right)
    ]


async def _dedup_confirmed_system1(
    review: Review, system1: System1Hooks, ledger: BudgetLedger, keepers: Sequence[Claim],
) -> None:
    """Optional sub-second System 1 semantic dedup for same-file pairs from distinct challenge attempts."""
    if system1.client is None or not (pairs := _cross_attempt_same_file_pairs(keepers)):
        return
    remaining_s = ledger.remaining_s()
    budget_s = _DEDUP_S1_BUDGET_S if remaining_s is None else min(_DEDUP_S1_BUDGET_S, remaining_s)
    if (ready := system1.client.with_remaining_budget(budget_s)) is None:
        return
    from daydream.system1 import usable  # noqa: PLC0415
    from daydream.system1_triage import CLAIM_DUPLICATE_QUESTIONS, MAX_DUPLICATE_PAIRS  # noqa: PLC0415

    capped = pairs[:MAX_DUPLICATE_PAIRS]
    items = [({"file": left.payload.file,
               "claim_a": {"title": left.title, "line": left.payload.line, "claim": left.payload.claim,
                           "trigger": left.payload.trigger},
               "claim_b": {"title": right.title, "line": right.payload.line, "claim": right.payload.claim,
                           "trigger": right.payload.trigger}}, CLAIM_DUPLICATE_QUESTIONS)
             for left, right in capped]
    async with phase_scope(DaydreamPhase.CHALLENGE, stage="system1-confirmed-dedup"):
        outcomes = await ready.evaluate_many(items, phase=DaydreamPhase.CHALLENGE, session_id=review.run_id)
    for (keeper, candidate), outcome in zip(capped, outcomes, strict=True):
        decided = usable(outcome)
        if (decided is not None and (prob := decided.noul("is_duplicate")) is not None
                and prob >= _DEDUP_S1_THRESHOLD and review.claims[keeper.uid].disposition == "confirmed"):
            review.host_dedup_claim(
                candidate.uid, duplicate_of=keeper.uid,
                grounds=f"confirmed_set_dedup: semantic duplicate of {keeper.uid} (p={prob:.3f})")
