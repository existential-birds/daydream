"""Priority-aware backend capacity gating and concurrent change-summary lifecycle for review scheduling."""

from __future__ import annotations

import heapq
import logging
import secrets
from contextlib import asynccontextmanager, contextmanager
from dataclasses import dataclass, field
from enum import IntEnum
from typing import TYPE_CHECKING

import anyio

from daydream.backends import effective_fanout_concurrency
from daydream.committed_review_prompts import ReviewGuidance
from daydream.evidence.lifecycle import maybe_fork
from daydream.evidence.models import DaydreamPhase
from daydream.review_budget import BudgetLedger
from daydream.review_oneshot import PreparedAcceleration, ReviewAcceleration

if TYPE_CHECKING:
    from collections.abc import AsyncIterator, Awaitable, Callable, Collection, Iterator, Mapping, Sequence
    from pathlib import Path

    from daydream.backends import Backend
    from daydream.evidence.recorder import EvidenceRecorder
    from daydream.review_engine import Review
    from daydream.review_enrichment_models import BuiltChangeSummary
    from daydream.review_enrichments import Enrichments, SummaryTask
    from daydream.review_result import AnalyzedSubject, ImmutableReviewInput, JsonObject
    from daydream.review_system1_hooks import System1Hooks

logger = logging.getLogger(__name__)
MIN_WORK_CALLS = 2
FINALIZATION_S = 120
type Reserves = Mapping[str, float]


@dataclass(frozen=True)
class Window:
    """The review's start, its investigation-and-challenge deadline, its tool calls and its planned batches."""

    started: float
    deadline: float
    tool_calls: int
    batches: list[tuple[str, ...]]


@dataclass(frozen=True)
class ReviewChange:
    """The captured diff and files, an import graph the caller built, and any commit freezing tracked edits."""

    diff_path: Path
    files: list[str]
    import_graph: tuple[Mapping[str, set[str]], bool] | None = None
    worktree_snapshot: str | None = None


@dataclass(frozen=True, kw_only=True)
class ReviewPlan:
    """What one review covers, with which authority, beyond the profile, workspace and backends."""

    acceleration: ReviewAcceleration = field(default_factory=ReviewAcceleration)
    prepared: PreparedAcceleration = field(default_factory=PreparedAcceleration)
    run_id: str
    subject: AnalyzedSubject
    change: ReviewChange
    started: float
    allowed_tools: frozenset[str] | None = None
    immutable_input: ImmutableReviewInput | None = None
    historical_context: Mapping[str, str] | None = None
    system1_env: Mapping[str, str] | None = None
    requested: frozenset[str] = frozenset()
    guidance: ReviewGuidance = field(default_factory=ReviewGuidance)


@dataclass(frozen=True)
class DispatchSpec:
    """Budget and delivery options for one scheduled attempt and any inline one-shot continuation."""

    parent: BudgetLedger
    reserves: Reserves
    allocation: int | None = None
    budget: BudgetLedger | None = None
    assignment_id: str | None = None
    supply: bool = True
    ready: anyio.Event | None = None  # set once the attempt may dispatch from the slot it already holds

    def preview_calls(self) -> tuple[int | None, bool]:
        """Return ``(remaining_tool_calls, pooled)`` the child dispatch ledger carries without carving."""
        if self.budget is not None:
            return self.budget.remaining_tool_calls, self.budget.pooled
        parent_rem = self.parent.remaining_tool_calls
        if parent_rem is None or self.allocation is None:
            return (self.allocation if parent_rem is None else parent_rem), False
        return min(parent_rem, self.allocation), False


@dataclass(frozen=True)
class ScheduleBudgets:
    """Cumulative review ledger carved into investigation, local, cross-assignment, and challenge reserves."""

    ledger: BudgetLedger
    investigation: BudgetLedger
    local: BudgetLedger
    challenge: BudgetLedger
    span: float
    cross_calls: int
    decompose: bool
    cross_reserves: Reserves
    local_reserves: Reserves
    limits_section: dict[str, float | int]

    @classmethod
    def carve(cls, *, started: float, deadline: float, tool_calls: int, batch_count: int) -> ScheduleBudgets:
        ledger = BudgetLedger("committed", deadline=deadline, limit=tool_calls, start_floor=1, started=started)
        investigation_calls = tool_calls // 2
        cross_calls = max(MIN_WORK_CALLS, investigation_calls // 4)
        decompose = batch_count >= 2 and (investigation_calls - cross_calls >= MIN_WORK_CALLS * batch_count)
        span = deadline - started
        investigation = ledger.carve("committed:investigation", limit=investigation_calls)
        local = (investigation.carve("committed:local", limit=investigation_calls - cross_calls)
                 if decompose else investigation)
        challenge = ledger.carve("committed:challenge", limit=tool_calls - investigation_calls)
        cross_reserves: Reserves = {"challenge_tool_calls": tool_calls - investigation_calls,
                                    "finalization_s": FINALIZATION_S}
        local_reserves: Reserves = ({"cross_assignment_tool_calls": cross_calls, **cross_reserves}
                                    if decompose else cross_reserves)
        limits = {"effective_investigation_s": span, "protected_finalization_s": FINALIZATION_S,
                  "protected_challenge_tool_calls": tool_calls - investigation_calls}
        return cls(ledger=ledger, investigation=investigation, local=local, challenge=challenge, span=span,
                   cross_calls=cross_calls, decompose=decompose, cross_reserves=cross_reserves,
                   local_reserves=local_reserves, limits_section=limits)


def split_calls(total: int, count: int) -> list[int]:
    """Divide *total* tool calls evenly across *count* slots, putting remainders first."""
    base, extra = divmod(total, count)
    return [base + (index < extra) for index in range(count)]


def remaining_calls(ledger: BudgetLedger) -> int:
    """Remaining tool calls on a bounded ledger."""
    calls = ledger.remaining_tool_calls
    assert calls is not None
    return calls


def _unverdicted_pending(review: Review, uid: str, rev: int) -> bool:
    claim = review.claims.get(uid)
    return (claim is not None and claim.revision == rev and claim.disposition == "unresolved"
            and not any(v.revision == rev for v in claim.verdicts))


def retryable_claims(review: Review, prev: Sequence[str], resolve: Callable[[str], str],
    *, retried_stops: Collection[tuple[str, int]] = ()) -> tuple[set[tuple[str, int]], set[tuple[str, int]]]:
    """Return ``(progressed, stopped)`` unverdicted pending claim revisions from *prev* attempts."""
    prog, stopped = set[tuple[str, int]](), set[tuple[str, int]]()
    for aid in prev:
        att = review.attempts[resolved := resolve(aid)]
        if not (att.progress or review.stopped(resolved) is not None):
            continue
        target = prog if att.progress else stopped
        target.update((uid, rev) for uid, rev in att.claims.items() if _unverdicted_pending(review, uid, rev))
    return prog, stopped - prog - set(retried_stops)


def round_seconds(value: float | None) -> float | None:
    return None if value is None else round(value, 3)


def emit_schedule_event(recorder: EvidenceRecorder | None, kind: str, name: str, metadata: JsonObject) -> None:
    """Emit one planner/scheduler event (``review_plan``, ``work_round``, ``work_dispatch``) on the root document."""
    while recorder is not None and recorder.parent is not None:
        recorder = recorder.parent
    if recorder is not None:
        recorder.emit_phase_event(DaydreamPhase.CHALLENGE if kind == "challenge" else DaydreamPhase.REVIEW, name,
                                  metadata=metadata)


def emit_review_plan(recorder: EvidenceRecorder | None, budgets: ScheduleBudgets, batches: list[tuple[str, ...]],
                     total_targets: int, concurrency_limit: int) -> None:
    """Emit the root ``review_plan`` schedule event."""
    emit_schedule_event(recorder, "discovery", "review_plan", {
        "decomposed": budgets.decompose, "batch_count": len(batches), "total_targets": total_targets,
        "concurrency_limit": concurrency_limit,
        "budgets": {"investigation_s": round(budgets.span, 3), "finalization_s": FINALIZATION_S,
                    "tool_calls": budgets.ledger.limit, "local_calls": budgets.local.limit,
                    "cross_calls": budgets.cross_calls if budgets.decompose else 0},
        "work_items": [{"batch_index": i, "target_count": len(b), "targets": list(b)} for i, b in enumerate(batches)]})


def plan_round(attempt_ids: list[str], kind: str, concurrency_limit: int, recorder: EvidenceRecorder | None,
               parent: BudgetLedger, reserves: Reserves) -> list[DispatchSpec]:
    """Allocate fixed cross-assignment shares or a pooled local budget and emit ``work_round``."""
    base_event: JsonObject = {"kind": kind, "attempt_ids": list(attempt_ids), "concurrency_limit": concurrency_limit,
                              "wall_remaining_s": round_seconds(parent.remaining_s())}
    if kind == "cross_assignment":
        allocations = split_calls(remaining_calls(parent), len(attempt_ids))
        emit_schedule_event(recorder, kind, "work_round", {**base_event, "allocations": list(allocations)})
        return [DispatchSpec(parent, reserves, allocation=alloc) for alloc in allocations]
    shared_calls = remaining_calls(parent)
    pool = parent.carve_pool(f"committed:{kind}", len(attempt_ids), minimum=MIN_WORK_CALLS)
    assert pool is not None
    emit_schedule_event(recorder, kind, "work_round", {
        **base_event, "allocations": [], "shared_calls": shared_calls, "minimum_per_assignment": MIN_WORK_CALLS})
    return [DispatchSpec(parent, reserves, budget=budget, assignment_id=attempt_id)
            for attempt_id, budget in zip(attempt_ids, pool, strict=True)]


def capacity_stopped(review: Review, attempt_id: str) -> bool:
    """Whether *attempt_id* stopped on ``native_capacity`` before admitting progress."""
    attempt = review.attempts[attempt_id]
    fatal = attempt.binding.fatal_error if attempt.binding is not None else None
    return fatal is not None and fatal.code == "native_capacity" and not attempt.progress


def _attempt_follow_ups(review: Review, system1: System1Hooks, attempt_id: str,
                        retried_unsupplied: set[str]) -> list[tuple[list[str], bool]]:
    attempt = review.attempts[attempt_id]
    left = [t for t in attempt.targets if t not in review.decisions and t not in review.owners]
    if not left:
        return []
    if capacity_stopped(review, attempt_id):
        if len(left) > 1:
            return [(left[:len(left) // 2], True), (left[len(left) // 2:], True)]
        # Retry a solo capacity-stopped target once with supply=False; stop if already retried unsupplied.
        return [(left, False)] if left[0] not in retried_unsupplied else []
    return [(system1.order(left, review), True)] if attempt.progress else []


def follow_up_groups(review: Review, system1: System1Hooks, followed: set[str], retried_unsupplied: set[str],
                     *, attempt_ids: Collection[str] | None = None) -> list[tuple[list[str], bool]]:
    """Collect ``(targets, supply)`` follow-up groups from closed attempts that progressed or hit capacity."""
    groups: list[tuple[list[str], bool]] = []
    for attempt in list(review.attempts.values()):
        aid = attempt.attempt_id
        match = aid in attempt_ids if attempt_ids is not None else attempt.kind in {"discovery", "follow_up"}
        if aid not in review.closed_attempts or not match or aid in followed:
            continue
        followed.add(aid)
        groups.extend(_attempt_follow_ups(review, system1, aid, retried_unsupplied))
    return groups


@contextmanager
def shared_round_tokens(round_tokens: dict[str, str], kind: str, attempt_ids: Sequence[str]) -> Iterator[None]:
    """Bind one shared framing token across the sibling attempts of a round; follow-ups keep their own."""
    if kind != "follow_up":
        round_tokens.update(dict.fromkeys(attempt_ids, secrets.token_hex(16)))
    try:
        yield
    finally:
        for attempt_id in attempt_ids:
            round_tokens.pop(attempt_id, None)


class SlotPriority(IntEnum):
    """Strict total order of PriorityLimiter priority lanes (lowest integer enters first)."""

    CROSS, STREAM_FLOOR, DISCOVERY, CHALLENGE, STREAM_CHALLENGE, BACKGROUND = range(6)


_SPARE_PRIORITY = int(SlotPriority.BACKGROUND) + 1


@dataclass(eq=False)
class _Waiter:
    """One queued or pre-reserved slot request ordered by ``(priority, seq)``."""

    priority: int
    seq: int
    backend: Backend
    event: anyio.Event = field(default_factory=anyio.Event)
    armed: bool = True
    enqueued: bool = False
    done: bool = False


def _stale(priority: int, waiter: _Waiter) -> bool:
    return waiter.done or priority != waiter.priority


def _count_is(backends: Sequence[Backend], target: Backend) -> int:
    return sum(1 for item in backends if item is target)


class SlotLease:
    """Cancellable, promotable handle for one slot on a ``PriorityLimiter``."""

    def __init__(
        self,
        enter: Callable[[], Awaitable[None]],
        leave: Callable[[], None],
        promote: Callable[[int], None],
        cancel: Callable[[], None],
    ) -> None:
        self._enter, self._leave, self._promote, self._cancel = enter, leave, promote, cancel

    async def __aenter__(self) -> None:
        await self._enter()

    async def __aexit__(self, *_exc: object) -> None:
        self._leave()

    def promote(self, priority: int) -> None:
        self._promote(priority)

    def cancel(self) -> None:
        self._cancel()


class PriorityLimiter:
    """Heap-backed review-wide limiter enforcing a global ceiling and independent per-backend caps."""

    def __init__(self, ceiling: int) -> None:
        self._ceiling, self._seq = ceiling, 0
        self._active: list[Backend] = []
        self._heap: list[tuple[int, int, _Waiter]] = []

    def limit(self, backend: Backend) -> int:
        """Effective concurrency limit for *backend* within this limiter's ceiling."""
        return effective_fanout_concurrency(self._ceiling, backend)

    def can_share(self, *backends: Backend) -> bool:
        """Whether every backend allows at least two concurrent invocations within this limiter's ceiling."""
        return all(self.limit(backend) >= 2 for backend in backends)

    @property
    def active_count(self) -> int:
        """Total number of currently held slots across all backends."""
        return len(self._active)

    def _active_for(self, backend: Backend) -> int:
        return _count_is(self._active, backend)

    def _fits(self, backend: Backend, promised: Sequence[Backend]) -> bool:
        return (len(self._active) + len(promised) < self._ceiling
                and self._active_for(backend) + _count_is(promised, backend) < self.limit(backend))

    def _release(self, backend: Backend) -> None:
        for index, active in enumerate(self._active):
            if active is backend:
                del self._active[index]
                break
        self._dispatch()

    def _push(self, waiter: _Waiter) -> None:
        waiter.enqueued = True
        heapq.heappush(self._heap, (waiter.priority, waiter.seq, waiter))

    def _next_waiter(self, backend: Backend, priority: int, *, armed: bool) -> _Waiter:
        self._seq += 1
        return _Waiter(priority=priority, seq=self._seq, backend=backend, armed=armed)

    def _runnable(self) -> list[_Waiter]:
        deferred: list[tuple[int, int, _Waiter]] = []
        ready: list[_Waiter] = []
        promised: list[Backend] = []
        top_priority: int | None = None
        while self._heap:
            priority, seq, waiter = heapq.heappop(self._heap)
            if _stale(priority, waiter):
                continue
            if top_priority is None:
                top_priority = priority
            if priority > top_priority:
                deferred.append((priority, seq, waiter))
                break
            deferred.append((priority, seq, waiter))
            if waiter.armed and self._fits(waiter.backend, promised):
                promised.append(waiter.backend)
                ready.append(waiter)
        for item in deferred:
            heapq.heappush(self._heap, item)
        return ready

    def _dispatch(self) -> None:
        for waiter in self._runnable():
            waiter.event.set()

    async def _acquire_waiter(self, waiter: _Waiter) -> None:
        try:
            await anyio.lowlevel.checkpoint_if_cancelled()
            waiter.armed = True
            if not waiter.enqueued:
                self._push(waiter)
            while not waiter.done and waiter not in self._runnable():
                waiter.event = anyio.Event()
                self._dispatch()
                await waiter.event.wait()
                await anyio.lowlevel.checkpoint_if_cancelled()
        except BaseException:
            waiter.done = True
            self._dispatch()
            raise
        if waiter.done:
            raise anyio.get_cancelled_exc_class()()
        waiter.done = True
        self._active.append(waiter.backend)
        self._dispatch()

    def _cancel_waiter(self, waiter: _Waiter) -> None:
        if not waiter.done:
            waiter.done = True
            waiter.event.set()
            self._dispatch()

    def _promote_waiter(self, waiter: _Waiter, priority: int) -> None:
        if waiter.done or priority >= waiter.priority:
            return
        waiter.priority = priority
        if waiter.enqueued:
            self._push(waiter)
            self._dispatch()

    def _lease(self, backend: Backend, priority: int, *, pre_queued: bool) -> SlotLease:
        waiter = self._next_waiter(backend, priority, armed=False)
        if pre_queued:
            self._push(waiter)
        return SlotLease(
            lambda: self._acquire_waiter(waiter),
            lambda: self._release(waiter.backend),
            lambda prio: self._promote_waiter(waiter, prio),
            lambda: self._cancel_waiter(waiter),
        )

    def slot(self, backend: Backend, *, priority: int = SlotPriority.BACKGROUND) -> SlotLease:
        """Return a lease for one slot on *backend* in *priority* lane."""
        return self._lease(backend, priority, pre_queued=False)

    @contextmanager
    def reserve(
        self, backend: Backend, count: int, *, priority: int = SlotPriority.BACKGROUND,
    ) -> Iterator[list[SlotLease]]:
        """Pre-reserve waiting slots for one fan-out round so cancellation or skip never leaks counts."""
        leases = [self._lease(backend, priority, pre_queued=True) for _ in range(max(0, count))]
        try:
            yield leases
        finally:
            for lease in leases:
                lease.cancel()

    async def acquire_spare(self, backend: Backend, ready: anyio.Event) -> None:
        """Acquire a slot on *backend* once *ready* is set, no priority work is waiting, and capacity is free."""
        await ready.wait()
        await self._acquire_waiter(self._next_waiter(backend, _SPARE_PRIORITY, armed=True))

    def release_spare(self, backend: Backend) -> None:
        self._release(backend)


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


async def _run_background_summary(gate: PriorityLimiter, backend: Backend, ready: anyio.Event,
                                  enrichments: Enrichments, recorder: EvidenceRecorder | None,
                                  pending: _PendingSummary) -> None:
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
async def concurrent_summary(gate: PriorityLimiter, backend: Backend, ready: anyio.Event, enrichments: Enrichments,
                             recorder: EvidenceRecorder | None, *, enabled: bool) -> AsyncIterator[SummaryTask | None]:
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
