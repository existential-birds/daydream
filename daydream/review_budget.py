"""Host-owned budget ledgers and content-free stop records; budget stops are incomplete coverage, not failures."""

from __future__ import annotations

import re
import threading
from dataclasses import asdict, dataclass
from enum import StrEnum
from functools import partial
from operator import is_
from typing import TYPE_CHECKING, Annotated, Literal, TypedDict

from pydantic import ConfigDict, Field, WithJsonSchema, with_config

from daydream import clock
from daydream.repo_config import StrictModel
from daydream.retry import FailureClass, RetrySuppression, WaitCredit, classify_failure

if TYPE_CHECKING:
    from collections.abc import Iterator

    from pydantic import JsonValue


class ReasonCode(StrEnum):
    """The one public cause vocabulary: every stop's ``code`` and every outcome's reasons."""

    BACKEND_FAILURE = "backend_failure"
    AUTHENTICATION_FAILURE = "authentication_failure"
    MALFORMED_OUTPUT = "malformed_output"
    MISSING_OUTPUT = "missing_output"
    MALFORMED_ARTIFACT = "malformed_artifact"
    MISSING_ARTIFACT = "missing_artifact"
    EVIDENCE_INCOMPLETE = "evidence_incomplete"
    HOST_WALL_BUDGET_EXHAUSTION = "host_wall_budget_exhaustion"
    HOST_TOOL_BUDGET_EXHAUSTION = "host_tool_budget_exhaustion"
    SYNTHESIS_FAILURE = "synthesis_failure"
    INTERRUPTION = "interruption"
    UNEXPECTED_ANALYSIS_FAILURE = "unexpected_analysis_failure"
    COVERAGE_UNKNOWN = "coverage_unknown"
    POLICY_VETO = "policy_veto"
    DIRTY_SNAPSHOT = "dirty_snapshot"


BUDGET_REASON_CODES = frozenset({ReasonCode.HOST_WALL_BUDGET_EXHAUSTION, ReasonCode.HOST_TOOL_BUDGET_EXHAUSTION})
_FAILURE_CODES = {
    FailureClass.AUTH_CONFIG: ReasonCode.AUTHENTICATION_FAILURE, FailureClass.SCHEMA: ReasonCode.MALFORMED_OUTPUT,
    FailureClass.MISSING_OUTPUT: ReasonCode.MISSING_OUTPUT, FailureClass.TOOL_POLICY: ReasonCode.POLICY_VETO}


def reason_for_exception(exc: BaseException) -> ReasonCode:
    """The one exception-to-code mapping: a declared code, else the retry policy's failure class."""
    declared = str(getattr(exc, "reason_code", None))
    if declared in ReasonCode.__members__.values():
        return ReasonCode(declared)
    return _FAILURE_CODES.get(classify_failure(exc).failure_class, ReasonCode.BACKEND_FAILURE)


# Host-chosen identifiers only: ledger owners, exception type names and backend categories.
_NAME = re.compile(r"[A-Za-z_][A-Za-z0-9_.:-]{0,127}")
_CATEGORY = re.compile(r"[A-Z][A-Z0-9_]{0,63}")
_Name = Annotated[str, WithJsonSchema({"type": "string", "pattern": f"^{_NAME.pattern}$"})]
_Count = Annotated[int, Field(ge=0)]
_Seconds = Annotated[float, Field(ge=0)]
_ReturnCode = Annotated[int, Field(ge=-2_147_483_648, le=4_294_967_295)]
LifecycleStage = Literal["preterminal_stream", "terminal_drain", "process_reap", "cleanup"]
_is_none = partial(is_, None)


@with_config(ConfigDict(extra="forbid", strict=True))
class _ErrorFacts(TypedDict):
    type: _Name
    failure_class: Annotated[str, WithJsonSchema({"enum": [member.value for member in FailureClass]})]
    category: Annotated[str, Field(pattern=f"^{_CATEGORY.pattern}$")] | None
    status: Annotated[int, Field(ge=100, le=599)] | None
    retryable: bool


@with_config(ConfigDict(extra="forbid", strict=True))
class ProgressFacts(TypedDict):
    """Whether native output was still arriving when an attempt stopped."""

    idle_s: _Seconds | None
    active_tools: _Count


@dataclass(frozen=True)
class AttemptLifecycle:
    """Closed, content-free backend attempt evidence (seconds since dispatch); absent observations stay None."""

    attempt: int
    backend: str = ""
    elapsed_s: float = 0.0
    lines: int = 0
    last_progress_s: float | None = None
    active_tools: int = 0
    terminal_s: float | None = None
    stdout_eof: bool = False
    returncode: int | None = None
    expired: LifecycleStage | None = None

    def progress_facts(self) -> ProgressFacts:
        idle = None if self.last_progress_s is None else round(max(0.0, self.elapsed_s - self.last_progress_s), 3)
        return {"idle_s": idle, "active_tools": self.active_tools}

    def to_dict(self) -> dict[str, str | bool | int | float | None]:
        return asdict(self)


def _error_facts(exc: BaseException) -> _ErrorFacts:
    """A backend failure's content-free facts; a value that is not a bounded identifier is not recorded."""
    decision = classify_failure(exc)
    category, status = getattr(exc, "category", None), getattr(exc, "status", None)
    return {"type": name if _NAME.fullmatch(name := type(exc).__name__) else "Exception",
            "failure_class": decision.failure_class.value,
            "category": category if isinstance(category, str) and _CATEGORY.fullmatch(category) else None,
            "status": status if type(status) is int and 100 <= status <= 599 else None,
            "retryable": decision.retries_allowed}


class StopRecord(StrictModel):
    """One content-free stop, carried unchanged from where it is observed to the sealed result.

    ``owner`` is the work that stopped; ``bound`` the ledger whose ``limit`` applied, with its ``spent``.
    ``error`` keeps the last backend failure even when a deadline ended the call; optional lifecycle
    facts and ``retry_suppressed`` stay unset and omitted when unobserved.
    """

    model_config = ConfigDict(json_schema_serialization_defaults_required=True)

    code: ReasonCode
    owner: _Name
    bound: _Name | None = None
    limit: _Count | _Seconds | None = None
    spent: _Count | _Seconds | None = None
    attempts: _Count = 0
    error: _ErrorFacts | None = None
    progress: ProgressFacts | None = None
    expired_stage: LifecycleStage | None = Field(default=None, exclude_if=_is_none)
    returncode: _ReturnCode | None = Field(default=None, exclude_if=_is_none)
    stdout_eof: bool | None = Field(default=None, exclude_if=_is_none)
    lines: _Count | None = Field(default=None, exclude_if=_is_none)
    elapsed_s: _Seconds | None = Field(default=None, exclude_if=_is_none)
    retry_suppressed: RetrySuppression | None = Field(default=None, exclude_if=_is_none)

    @classmethod
    def of(cls, exc: BaseException, owner: str) -> StopRecord:
        """A host failure that no invocation ledger observed."""
        return cls(code=reason_for_exception(exc), owner=owner, error=_error_facts(exc))

    def to_dict(self) -> dict[str, JsonValue]:
        return self.model_dump(mode="json")

    def attributes(self) -> dict[str, JsonValue]:
        """The ``daydream.stop.*`` trace attributes: nested facts flattened one level, absent facts omitted."""
        flat: dict[str, JsonValue] = {}
        for key, value in self.to_dict().items():
            for name, item in (value.items() if isinstance(value, dict) else [(None, value)]):
                if item is not None:
                    flat[f"daydream.stop.{key}" + (f".{name}" if name else "")] = item
        return flat


type _Bound = tuple[str | None, float | int | None, float | int | None]
type ChargeResult = Literal["charged", "protected", "exhausted"]


@dataclass
class _Reserve:
    """Tree-shared lock and pooled reservation accounting for one ledger node."""

    lock: threading.RLock
    minimum: int = 0
    own: int = 0
    subtree: int = 0
    released: bool = False
    held_last_terminal: bool = False


class BudgetLedger:
    """One budget owner's absolute deadline and charged tool-call count; the host's only authority.

    A relative ``wall_s`` is anchored once, when ``run_agent`` starts. Refused starts are never charged; a retryable
    provider failure refunds its attempt's charges and its backoff wait (``wait_credit`` moves the tree's deadlines),
    never running time. A carved child charges its ancestors too and remembers which ledger set its deadline and limit.
    Pooled siblings share their parent's surplus while protecting ``max(1, minimum - charged)`` starts each until
    released or transferred. ``start_floor`` refuses a dispatch whose remaining calls cannot fit minimum work.
    """

    def __init__(self, owner: str, *, deadline: float | None = None, limit: int | None = None,
                 wall_s: float | None = None, start_floor: int = 0, parent: BudgetLedger | None = None) -> None:
        self.wait_credit: WaitCredit = WaitCredit() if parent is None else parent.wait_credit
        self.owner, self.deadline, self.limit, self.wall_s = owner, deadline, limit, wall_s
        self.start_floor, self.parent = start_floor, parent
        self.charged = self.attempts = 0
        self.started: float | None = None
        self.stopped: StopRecord | None = None
        self.deadline_owner = self.limit_owner = self
        self.transferred_to: BudgetLedger | None = None
        self.reserve: _Reserve = _Reserve(threading.RLock() if parent is None else parent.reserve.lock)
    def __repr__(self) -> str:
        return f"BudgetLedger({self.owner!r}, deadline={self.deadline}, limit={self.limit}, charged={self.charged})"
    @property
    def deadline(self) -> float | None:
        """The absolute deadline, moved out by the retry waits credited to this tree."""
        return None if self._deadline is None else self._deadline + self.wait_credit.seconds
    @deadline.setter
    def deadline(self, value: float | None) -> None:
        self._deadline = None if value is None else value - self.wait_credit.seconds
    @property
    def pooled(self) -> bool:
        """Whether this ledger draws from a shared parent pool with protected minimum starts."""
        return self.reserve.minimum > 0
    @property
    def has_held_last_terminal(self) -> bool:
        """Whether this ledger holds a terminal start that consumed its last spendable start."""
        with self.reserve.lock:
            return self.reserve.held_last_terminal
    def _chain(self) -> Iterator[BudgetLedger]:
        ledger: BudgetLedger | None = self
        while ledger is not None:
            yield ledger
            ledger = ledger.parent
    def _set_reserved(self, new_reserved: int) -> None:
        delta = new_reserved - self.reserve.own
        if not delta:
            return
        self.reserve.own = new_reserved
        for ledger in self._chain():
            ledger.reserve.subtree += delta
    def _sync_reserved(self) -> None:
        reserve = self.reserve
        if reserve.released or reserve.minimum <= 0:
            return
        target = max(1, reserve.minimum - self.charged)
        if (spendable := self._spendable()) is not None:
            target = min(target, spendable)
        self._set_reserved(target)
    def _spendable(self, *, refund: int = 0) -> int | None:
        amount, own = min(max(0, refund), self.charged), self.reserve.own
        return min((max(0, ledger.limit - (ledger.charged - amount) - (ledger.reserve.subtree - own))
                    for ledger in self._chain() if ledger.limit is not None), default=None)
    def _child(self, owner: str, *, limit: int | None, limit_owner: BudgetLedger | None,
               deadline: float | None = None, start_floor: int | None = None) -> BudgetLedger:
        own_deadline = deadline is not None and (self.deadline is None or deadline <= self.deadline)
        child = BudgetLedger(owner, deadline=deadline if own_deadline else self.deadline, limit=limit, parent=self,
                             start_floor=self.start_floor if start_floor is None else start_floor)
        child.started = clock.monotonic()
        child.deadline_owner = child if own_deadline else self.deadline_owner
        child.limit_owner = child if limit_owner is None else limit_owner
        return child
    def _apply_charge(self, spendable: int | None, *, terminal: bool) -> None:
        for ledger in self._chain():
            ledger.charged += 1
        self._sync_reserved()
        self.reserve.held_last_terminal = terminal and spendable == 1
    def anchor(self) -> BudgetLedger:
        """Fix a relative wall allowance to an absolute deadline, once."""
        with self.reserve.lock:
            now = clock.monotonic()
            self.started = now if self.started is None else self.started
            if self.wall_s is not None and (self.deadline is None or now + self.wall_s <= self.deadline):
                self.deadline, self.deadline_owner = now + self.wall_s, self
            self.wall_s = None
            return self
    def begin(self) -> BudgetLedger:
        """Start one invocation: a reused ledger forgets the previous attempts and stop."""
        with self.reserve.lock:
            self.stopped, self.attempts = None, 0
            return self

    def carve(self, owner: str, *, limit: int | None = None, deadline: float | None = None,
              start_floor: int | None = None) -> BudgetLedger:
        """Allocate a child within this ledger's remaining calls and deadline; a tighter own bound applies."""
        with self.reserve.lock:
            self.anchor()
            inherits_limit = (remaining := self._spendable()) is not None and (limit is None or remaining < limit)
            return self._child(owner, limit=remaining if inherits_limit else limit,
                               limit_owner=self.limit_owner if inherits_limit else None,
                               deadline=deadline, start_floor=start_floor)
    def carve_pool(self, owner: str, count: int, *, minimum: int,
                   limit: int | None = None) -> list[BudgetLedger] | None:
        """Atomically reserve *minimum* starts (with optional per-sibling *limit*) for *count* siblings, or None."""
        if minimum < 1:
            raise ValueError("pooled minimum must be at least 1")
        if limit is not None and limit < minimum:
            raise ValueError("pooled limit must be at least minimum")
        if self.pooled:
            raise ValueError("cannot carve a nested pool from a pooled sibling")
        if count <= 0:
            return []
        with self.reserve.lock:
            self.anchor()
            if (spendable := self._spendable()) is not None and spendable < count * minimum:
                return None
            siblings: list[BudgetLedger] = []
            for _ in range(count):
                child = self._child(owner, limit=limit, limit_owner=None if limit is not None else self.limit_owner)
                child.reserve.minimum = child.reserve.own = child.reserve.subtree = minimum
                siblings.append(child)
            for ledger in self._chain():
                ledger.reserve.subtree += count * minimum
            return siblings
    def carve_isolated(self, owner: str, sibling: BudgetLedger, *, limit: int, reserve: int) -> BudgetLedger | None:
        """Atomically cap *sibling* and carve a non-overlapping child (keeping *reserve*), or None if tight."""
        if reserve < 0 or sibling.reserve.lock is not self.reserve.lock:
            raise ValueError("carve_isolated requires non-negative reserve and same-tree sibling")
        with self.reserve.lock:
            self.anchor()
            if limit <= 0:
                return None
            if (avail := self._spendable()) is None:
                return self._child(owner, limit=limit, limit_owner=None)
            if (alloc := min(limit, avail - reserve)) <= 0 or alloc < min(limit, reserve):
                return None
            cap = sibling.charged + sibling.reserve.subtree + (avail - alloc - reserve)
            if sibling.limit is None or cap < sibling.limit:
                sibling.limit, sibling.limit_owner = cap, sibling
            return self._child(owner, limit=alloc, limit_owner=None)
    def cap_remaining(self, max_remaining: int) -> None:
        """Tighten an unpooled ledger's limit so at most *max_remaining* calls remain."""
        with self.reserve.lock:
            capped = self.charged + max(0, max_remaining)
            if self.limit is None or capped < self.limit:
                self.limit, self.limit_owner = capped, self
    @property
    def remaining_tool_calls(self) -> int | None:
        with self.reserve.lock:
            return self._spendable()

    def remaining_after_refund(self, refund: int) -> int | None:
        """Spendable tool calls once *refund* pending charges on this ledger are restored."""
        with self.reserve.lock:
            return self._spendable(refund=refund)
    def remaining_s(self) -> float | None:
        return None if self.deadline is None else max(0.0, self.deadline - clock.monotonic())
    def expired(self) -> bool:
        return self.deadline is not None and clock.monotonic() >= self.deadline
    def refusal_code(self, *, avail: int | None = None, start_floor: int = 1) -> ReasonCode | None:
        """Wall exhaustion when expired, else tool exhaustion when *avail* is below *start_floor*."""
        if self.expired():
            return ReasonCode.HOST_WALL_BUDGET_EXHAUSTION
        return ReasonCode.HOST_TOOL_BUDGET_EXHAUSTION if avail is not None and avail < start_floor else None
    def admit_start(self, *, terminal: bool = False, protect_last: bool = False) -> ChargeResult:
        """Atomically check spendable balance and charge one start, distinguishing protection from exhaustion."""
        with self.reserve.lock:
            spendable = self._spendable()
            if spendable == 0:
                return "exhausted"
            if protect_last and spendable == 1 and not terminal:
                return "protected"
            self._apply_charge(spendable, terminal=terminal)
            return "charged"
    def charge(self, *, terminal: bool = False) -> bool:
        """Charge one tool start, unless the spendable balance is spent."""
        return self.admit_start(terminal=terminal) == "charged"
    def dispatch(self) -> int:
        """Count one dispatched attempt; the returned count is its refund point."""
        with self.reserve.lock:
            self.attempts += 1
            return self.charged

    def refund_held_terminal(self) -> bool:
        """Atomically refund a rejected protected last submission once and restore its reservation."""
        with self.reserve.lock:
            if not self.reserve.held_last_terminal:
                return False
            self.reserve.held_last_terminal = False
            for ledger in self._chain():
                ledger.charged -= 1
            self._sync_reserved()
            return True
    def clear_held_terminal(self) -> None:
        """Clear any held-terminal marker once validation completes or fails closed."""
        with self.reserve.lock:
            self.reserve.held_last_terminal = False
    def refund(self, since: int) -> None:
        """Refund charges made after the ``since`` dispatch snapshot; time is never refunded."""
        with self.reserve.lock:
            amount = max(0, self.charged - since)
            self.reserve.held_last_terminal = False
            if amount:
                for ledger in self._chain():
                    ledger.charged -= amount
            self._sync_reserved()

    def release(self) -> None:
        """Release this ledger's unused pooled protection once."""
        with self.reserve.lock:
            if self.reserve.released:
                return
            self.reserve.released = True
            self.reserve.held_last_terminal = False
            self._set_reserved(0)
    def transfer(self, owner: str) -> BudgetLedger:
        """Atomically transfer balance, net charges, reservation and deadline to a continuation ledger."""
        with self.reserve.lock:
            if self.reserve.released:
                raise ValueError("cannot transfer a released budget ledger")
            self.anchor()
            child = BudgetLedger(owner, deadline=self.deadline, limit=self.limit, parent=self.parent,
                                 start_floor=self.start_floor)
            child.started, child.charged = self.started, self.charged
            child.deadline_owner = child if self.deadline_owner is self else self.deadline_owner
            child.limit_owner = child if self.limit_owner is self else self.limit_owner
            child.reserve.minimum = self.reserve.minimum
            child.reserve.own = child.reserve.subtree = self.reserve.own
            self.reserve.subtree -= self.reserve.own
            self.reserve.own, self.reserve.released, self.reserve.held_last_terminal = 0, True, False
            self.transferred_to = child
            return child

    def _bound(self, code: ReasonCode) -> _Bound:
        with self.reserve.lock:
            if code is ReasonCode.HOST_WALL_BUDGET_EXHAUSTION and self.deadline is not None:
                bound, now = self.deadline_owner, clock.monotonic()
                started = now if bound.started is None else bound.started
                limit = None if bound.deadline is None else round(max(0.0, bound.deadline - started), 3)
                return bound.owner, limit, round(now - started, 3)
            capped = [(max(0, ledger.limit - ledger.charged - (ledger.reserve.subtree - self.reserve.own)), ledger)
                      for ledger in self._chain() if ledger.limit is not None]
            if code is not ReasonCode.HOST_TOOL_BUDGET_EXHAUSTION or not capped:
                return None, None, None
            bound = min(capped, key=lambda pair: pair[0])[1].limit_owner
            return bound.owner, bound.limit, bound.charged

    def stop(self, code: ReasonCode, *, error: BaseException | None = None, progress: AttemptLifecycle | None = None,
             retry_suppressed: RetrySuppression | None = None) -> StopRecord:
        """Record this owner's one stop; a ledger limit names the ledger whose limit applied."""
        bound, limit, spent = self._bound(code)
        self.stopped = StopRecord.model_validate({
            "code": code, "owner": self.owner, "bound": bound, "limit": limit, "spent": spent,
            "attempts": self.attempts, "error": None if error is None else _error_facts(error),
            "progress": None if progress is None else progress.progress_facts(),
            "retry_suppressed": retry_suppressed, **({} if progress is None else {
                "expired_stage": progress.expired, "returncode": progress.returncode,
                "stdout_eof": progress.stdout_eof, "lines": progress.lines, "elapsed_s": progress.elapsed_s})})
        return self.stopped

    def fail(self, exc: BaseException, *, progress: AttemptLifecycle | None = None,
             retry_suppressed: RetrySuppression | None = None) -> StopRecord:
        """Record a failure that ended this owner's work: the one exception-to-code mapping and its facts."""
        return self.stop(reason_for_exception(exc), error=exc, progress=progress, retry_suppressed=retry_suppressed)


class BudgetExhausted(Exception):
    """The ledger deadline, not a liveness failure, ended a backend read."""

    retryable = False
    reason_code = ReasonCode.HOST_WALL_BUDGET_EXHAUSTION.value
