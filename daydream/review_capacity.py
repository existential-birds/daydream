"""Priority-aware backend capacity gating and dispatch budget helpers for review scheduling."""

from __future__ import annotations

import secrets
from contextlib import asynccontextmanager, contextmanager
from dataclasses import dataclass, field
from enum import IntEnum
from typing import TYPE_CHECKING

import anyio

from daydream.backends import effective_fanout_concurrency
from daydream.committed_review_prompts import ReviewGuidance
from daydream.evidence.models import DaydreamPhase
from daydream.evidence.recorder import get_current_recorder
from daydream.review_budget import BudgetLedger
from daydream.review_oneshot import PreparedAcceleration, ReviewAcceleration

if TYPE_CHECKING:
    from collections.abc import AsyncIterator, Callable, Collection, Iterable, Iterator, Mapping, Sequence
    from pathlib import Path

    from daydream.backends import Backend
    from daydream.evidence.recorder import EvidenceRecorder
    from daydream.review_admission import Attempt
    from daydream.review_engine import Review
    from daydream.review_result import AnalyzedSubject, ImmutableReviewInput, JsonObject
    from daydream.review_system1_hooks import System1Hooks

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
class _ReviewPlanAcceleration:
    """Optional precompiled context, prior decisions, and one-shot fast path."""

    acceleration: ReviewAcceleration = field(default_factory=ReviewAcceleration)
    prepared: PreparedAcceleration = field(default_factory=PreparedAcceleration)


@dataclass(frozen=True, kw_only=True)
class ReviewPlan(_ReviewPlanAcceleration):
    """What one review covers, with which authority, beyond the profile, workspace and backends."""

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
        ledger = BudgetLedger("committed", deadline=deadline, limit=tool_calls, start_floor=1)
        investigation_calls = tool_calls // 2
        cross_calls = max(MIN_WORK_CALLS, investigation_calls // 4)
        decompose = batch_count >= 2 and (
            investigation_calls - cross_calls >= MIN_WORK_CALLS * batch_count)
        span = deadline - started
        cross_deadline = started + span / 2
        local_deadline = started + span * (3 / 8 if decompose else 1 / 2)
        investigation = ledger.carve("committed:investigation", limit=investigation_calls, deadline=cross_deadline)
        local = investigation.carve("committed:local", deadline=local_deadline,
                                    limit=investigation_calls - (cross_calls if decompose else 0))
        challenge = ledger.carve("committed:challenge", limit=tool_calls - investigation_calls, deadline=deadline)
        cross_reserves: Reserves = {"challenge_tool_calls": tool_calls - investigation_calls,
                                    "challenge_s": round(deadline - cross_deadline, 3),
                                    "finalization_s": FINALIZATION_S}
        local_reserves: Reserves = ({"cross_assignment_tool_calls": cross_calls,
                                     "cross_assignment_s": round(cross_deadline - local_deadline, 3),
                                     **cross_reserves} if decompose else cross_reserves)
        limits = {"effective_investigation_s": span, "protected_finalization_s": FINALIZATION_S,
                  "protected_challenge_s": deadline - cross_deadline,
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


def uncommitted_calls(parent: BudgetLedger, active: Iterable[BudgetLedger]) -> int:
    """Remaining calls on *parent* minus unspent own limits on *active* ledgers, following transfers."""
    with parent.reserve.lock:
        committed, seen = 0, {id(parent)}
        for budget in active:
            cur = budget
            while cur.reserve.lock is parent.reserve.lock and cur.transferred_to is not None:
                cur = cur.transferred_to
            if cur.reserve.lock is not parent.reserve.lock:
                raise ValueError("active ledger must belong to parent reserve tree")
            if id(cur) not in seen and not cur.reserve.released:
                seen.add(id(cur))
                committed += max(0, (cur.limit or 0) - cur.charged)
        return max(0, remaining_calls(parent) - committed)


def _unverdicted_pending(review: Review, uid: str, rev: int) -> bool:
    claim = review.claims.get(uid)
    return (claim is not None and claim.revision == rev and claim.disposition == "unresolved"
            and not any(v.revision == rev for v in claim.verdicts))


def retryable_claims(review: Review, prev: Sequence[str], resolve: Callable[[str], str], *,
                     retried_stops: Collection[tuple[str, int]] = (),
                     ) -> tuple[set[tuple[str, int]], set[tuple[str, int]]]:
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


def emit_review_plan(
    recorder: EvidenceRecorder | None, budgets: ScheduleBudgets, batches: list[tuple[str, ...]],
    total_targets: int, concurrency_limit: int,
) -> None:
    """Emit the root ``review_plan`` schedule event."""
    emit_schedule_event(recorder, "discovery", "review_plan", {
        "decomposed": budgets.decompose, "batch_count": len(batches), "total_targets": total_targets,
        "concurrency_limit": concurrency_limit,
        "budgets": {"investigation_s": round(budgets.span, 3), "finalization_s": FINALIZATION_S,
                    "tool_calls": budgets.ledger.limit, "local_calls": budgets.local.limit,
                    "cross_calls": budgets.cross_calls if budgets.decompose else 0},
        "work_items": [{"batch_index": i, "target_count": len(b_targets), "targets": list(b_targets)}
                       for i, b_targets in enumerate(batches)]})


def plan_round(
    attempt_ids: list[str], kind: str, concurrency_limit: int, recorder: EvidenceRecorder | None,
    parent: BudgetLedger, reserves: Reserves,
) -> list[DispatchSpec]:
    """Allocate fixed challenge/cross-assignment shares or a pooled local budget and emit ``work_round``."""
    base_event: JsonObject = {
        "kind": kind, "attempt_ids": list(attempt_ids), "concurrency_limit": concurrency_limit,
        "wall_remaining_s": round_seconds(parent.remaining_s()),
    }
    if kind in {"challenge", "cross_assignment"}:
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


def _attempt_follow_ups(
    review: Review, system1: System1Hooks, attempt_id: str, retried_unsupplied: set[str],
) -> list[tuple[list[str], bool]]:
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


def follow_up_groups(
    review: Review, system1: System1Hooks, followed: set[str], retried_unsupplied: set[str], *,
    attempt_ids: Collection[str] | None = None,
) -> list[tuple[list[str], bool]]:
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


def is_incremental(attempt: Attempt, *, supply: bool) -> bool:
    """Whether *attempt* lacks supplied context or exceeds 16 claims/targets."""
    return not supply or len(attempt.claims if attempt.kind == "challenge" else attempt.targets) > 16


def multi_budget(attempt: Attempt, route: str, dispatch: DispatchSpec, system1: System1Hooks) -> BudgetLedger:
    """Carve or cap the child budget ledger for one multi-turn attempt."""
    if (budget := dispatch.budget) is not None:
        if route == "challenge_fast" and (calls := budget.remaining_tool_calls) is not None:
            budget.cap_remaining(system1.fast_challenge_allocation(calls, MIN_WORK_CALLS))
        return budget
    base = dispatch.parent.remaining_tool_calls if (limit := dispatch.allocation) is None else limit
    if route == "challenge_fast" and base is not None:
        limit = system1.fast_challenge_allocation(base, MIN_WORK_CALLS)
    return dispatch.parent.carve(f"committed:{attempt.kind}", limit=limit)


def announce_dispatch(attempt: Attempt, route: str, budget: BudgetLedger, *, supply: bool,
                      queue_wait_ns: int = 0, assignment_id: str | None = None) -> bool:
    """Emit ``work_dispatch`` and return whether ``review_admit`` should be exposed."""
    incremental, recorder = is_incremental(attempt, supply=supply), get_current_recorder()
    if recorder is not None:
        # Host callbacks run outside the attempt's task context, so they read this captured recorder.
        attempt.origin = lambda: (recorder.trajectory_id, recorder.active_invocation_id)
    metadata: JsonObject = {
        "attempt_id": attempt.attempt_id, "kind": attempt.kind, "route": route,
        "trajectory_id": None if recorder is None else recorder.trajectory_id, "allocation": budget.limit,
        "wall_remaining_s": round_seconds(budget.remaining_s()), "queue_wait_ns": queue_wait_ns,
        "incremental_admission": incremental, **({} if assignment_id is None else {"assignment_id": assignment_id})}
    emit_schedule_event(recorder, attempt.kind, "work_dispatch", metadata)
    return incremental


@contextmanager
def shared_round_tokens(round_tokens: dict[str, str], kind: str, attempt_ids: Sequence[str]) -> Iterator[None]:
    """Bind one shared framing token across sibling discovery or challenge attempts."""
    if kind not in {"discovery", "challenge"}:
        yield
        return
    round_tokens.update(dict.fromkeys(attempt_ids, secrets.token_hex(16)))
    try:
        yield
    finally:
        for attempt_id in attempt_ids:
            round_tokens.pop(attempt_id, None)


class SlotPriority(IntEnum):
    """Strict total order of CapacityGate priority lanes (lowest integer enters first)."""

    CROSS, DISCOVERY, CHALLENGE, STREAM_CHALLENGE, BACKGROUND = range(5)


class CapacityGate:
    """Review-wide capacity gate with strict total-order priority lanes over optional background work."""

    def __init__(self, ceiling: int) -> None:
        self._ceiling = ceiling
        self._active_total = 0
        self._active: dict[int, tuple[int, int]] = {}
        self._waiting: dict[int, int] = {}
        self._changed = anyio.Event()

    def limit(self, backend: Backend) -> int:
        """Effective concurrency limit for *backend* within this gate's ceiling."""
        return effective_fanout_concurrency(self._ceiling, backend)

    def can_share(self, *backends: Backend) -> bool:
        """Whether every backend allows at least two concurrent invocations within this gate's ceiling."""
        return all(self.limit(backend) >= 2 for backend in backends)

    def _notify(self) -> None:
        self._changed.set()
        self._changed = anyio.Event()

    def _higher_waiting(self, priority: int) -> bool:
        return any(count > 0 and lane < priority for lane, count in self._waiting.items())

    def _can_acquire(self, cap: int) -> bool:
        effective = min((self._ceiling, cap, *(active_cap for _, active_cap in self._active.values())))
        return self._active_total < effective

    def _acquire(self, backend: Backend, cap: int) -> None:
        key = id(backend)
        count, _ = self._active.get(key, (0, cap))
        self._active[key] = (count + 1, cap)
        self._active_total += 1

    def _release(self, backend: Backend) -> None:
        key = id(backend)
        count, cap = self._active[key]
        if count == 1:
            del self._active[key]
        else:
            self._active[key] = (count - 1, cap)
        self._active_total -= 1
        self._notify()

    def _reserve_waiting(self, priority: int, count: int) -> None:
        if count > 0:
            self._waiting[priority] = self._waiting.get(priority, 0) + count

    def _release_waiting(self, priority: int, count: int) -> None:
        if count <= 0:
            return
        rem = self._waiting.get(priority, 0) - count
        if rem > 0:
            self._waiting[priority] = rem
        else:
            self._waiting.pop(priority, None)
            self._notify()

    @asynccontextmanager
    async def priority_slot(self, backend: Backend, *, priority: int = SlotPriority.BACKGROUND,
                            pre_reserved: bool = False) -> AsyncIterator[None]:
        if not pre_reserved:
            self._reserve_waiting(priority, 1)
        try:
            cap = self.limit(backend)
            while self._higher_waiting(priority) or not self._can_acquire(cap):
                await self._changed.wait()
            await anyio.lowlevel.checkpoint_if_cancelled()
            self._acquire(backend, cap)
        finally:
            self._release_waiting(priority, 1)
        try:
            yield
        finally:
            self._release(backend)

    @contextmanager
    def priority_batch(self, backend: Backend, count: int,
                       *, priority: int = SlotPriority.BACKGROUND) -> Iterator[PriorityBatch]:
        """Pre-reserve waiting slots for one fan-out round so cancellation never leaks counts."""
        batch = PriorityBatch(self, backend, count, priority=priority)
        try:
            yield batch
        finally:
            batch.close()

    async def acquire_spare(self, backend: Backend, ready: anyio.Event) -> None:
        """Acquire a slot on *backend* once *ready* is set, no priority work is waiting, and capacity is free."""
        cap = self.limit(backend)
        await ready.wait()
        while self._higher_waiting(SlotPriority.BACKGROUND + 1) or not self._can_acquire(cap):
            await self._changed.wait()
        await anyio.lowlevel.checkpoint_if_cancelled()
        self._acquire(backend, cap)

    def release_spare(self, backend: Backend) -> None:
        self._release(backend)


class PriorityBatch:
    """One fan-out round's pre-reserved priority slots on a ``CapacityGate``."""

    def __init__(self, gate: CapacityGate, backend: Backend, count: int,
                 *, priority: int = SlotPriority.BACKGROUND) -> None:
        self._gate, self._backend, self._unentered, self._priority = gate, backend, count, priority
        gate._reserve_waiting(priority, count)  # noqa: SLF001 -- owned friend helper of CapacityGate

    def skip(self) -> None:
        """Release one unentered slot immediately when a task is skipped before waiting."""
        if self._unentered > 0:
            self._unentered -= 1
            self._gate._release_waiting(self._priority, 1)  # noqa: SLF001 -- owned friend helper

    @asynccontextmanager
    async def slot(self) -> AsyncIterator[None]:
        self._unentered -= 1
        async with self._gate.priority_slot(self._backend, priority=self._priority, pre_reserved=True):
            yield

    def close(self) -> None:
        if self._unentered:
            self._gate._release_waiting(self._priority, self._unentered)  # noqa: SLF001 -- owned friend helper
            self._unentered = 0
