"""Persist incomplete review coverage without turning budget stops into run failures."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from enum import StrEnum
from typing import TYPE_CHECKING, Annotated, Any, TypedDict

from pydantic import ConfigDict, Field, WithJsonSchema, with_config

from daydream import clock
from daydream.repo_config import StrictModel
from daydream.retry import FailureClass, classify_failure

if TYPE_CHECKING:
    from collections.abc import Iterator

    from daydream.backends.lifecycle import AttemptLifecycle


def review_scale_for_diff(diff: str) -> int:
    """Give large changes room to finish without slowing modest reviews."""
    lines = diff.count("\n") + bool(diff and not diff.endswith("\n"))
    size_kib = len(diff.encode("utf-8")) / 1024
    return next((scale for scale, max_lines, max_kib in ((9, 10_000, 512), (6, 5_000, 256), (3, 1_000, 64))
                 if lines > max_lines or size_kib > max_kib), 1)


def review_deadline_at(seconds: float, *, diff: str = "", scaled: bool = False) -> float:
    """A review's one absolute deadline, including queue and retry time; ``scaled`` grows it with the diff."""
    return clock.monotonic() + seconds * (review_scale_for_diff(diff) if scaled else 1)


class ReasonCode(StrEnum):
    """The one public cause vocabulary: every stop's ``code`` and every outcome's reasons."""

    BACKEND_FAILURE = 'backend_failure'
    AUTHENTICATION_FAILURE = 'authentication_failure'
    MALFORMED_OUTPUT = 'malformed_output'
    MISSING_OUTPUT = 'missing_output'
    MALFORMED_ARTIFACT = 'malformed_artifact'
    MISSING_ARTIFACT = 'missing_artifact'
    EVIDENCE_INCOMPLETE = 'evidence_incomplete'
    HOST_WALL_BUDGET_EXHAUSTION = 'host_wall_budget_exhaustion'
    HOST_TOOL_BUDGET_EXHAUSTION = 'host_tool_budget_exhaustion'
    SYNTHESIS_FAILURE = 'synthesis_failure'
    INTERRUPTION = 'interruption'
    UNEXPECTED_ANALYSIS_FAILURE = 'unexpected_analysis_failure'
    COVERAGE_UNKNOWN = 'coverage_unknown'
    POLICY_VETO = 'policy_veto'
    DIRTY_SNAPSHOT = 'dirty_snapshot'


#: The codes a ledger limit assigns; their stops name the ledger whose limit applied.
BUDGET_REASON_CODES = frozenset({ReasonCode.HOST_WALL_BUDGET_EXHAUSTION, ReasonCode.HOST_TOOL_BUDGET_EXHAUSTION})


def reason_for_exception(exc: BaseException) -> ReasonCode:
    """The one exception-to-code mapping: a declared code, else the retry policy's failure class."""
    try:
        return ReasonCode(str(getattr(exc, 'reason_code', None)))
    except ValueError:
        pass
    return {
        FailureClass.AUTH_CONFIG: ReasonCode.AUTHENTICATION_FAILURE,
        FailureClass.SCHEMA: ReasonCode.MALFORMED_OUTPUT,
        FailureClass.TOOL_POLICY: ReasonCode.POLICY_VETO,
    }.get(classify_failure(exc).failure_class, ReasonCode.BACKEND_FAILURE)


# Host-chosen identifiers only: ledger owners, exception type names and backend categories.
_NAME = re.compile(r'[A-Za-z_][A-Za-z0-9_.:-]{0,127}')
_CATEGORY = re.compile(r'[A-Z][A-Z0-9_]{0,63}')
# Owners are checked where a stop is sealed, not when it is observed.
_Name = Annotated[str, WithJsonSchema({'type': 'string', 'pattern': f'^{_NAME.pattern}$'})]
_Count = Annotated[int, Field(ge=0)]
_Seconds = Annotated[float, Field(ge=0)]


@with_config(ConfigDict(extra='forbid', strict=True))
class _ErrorFacts(TypedDict):
    type: _Name
    failure_class: Annotated[str, WithJsonSchema({'enum': [member.value for member in FailureClass]})]
    category: Annotated[str, Field(pattern=f'^{_CATEGORY.pattern}$')] | None
    status: Annotated[int, Field(ge=100, le=599)] | None
    retryable: bool


@with_config(ConfigDict(extra='forbid', strict=True))
class _ProgressFacts(TypedDict):
    idle_s: _Seconds | None
    active_tools: _Count


def _error_facts(exc: BaseException) -> _ErrorFacts:
    """A backend failure's content-free facts; a value that is not a bounded identifier is not recorded."""
    decision = classify_failure(exc)
    category, status = getattr(exc, 'category', None), getattr(exc, 'status', None)
    return {
        'type': name if _NAME.fullmatch(name := type(exc).__name__) else 'Exception',
        'failure_class': decision.failure_class.value,
        'category': category if isinstance(category, str) and _CATEGORY.fullmatch(category) else None,
        'status': status if type(status) is int and 100 <= status <= 599 else None,
        'retryable': decision.retries_allowed,
    }


class StopRecord(StrictModel):
    """One stop, described where it is observed and carried unchanged to the sealed result.

    Content-free and observed only: ``owner`` is the work that stopped and ``bound`` the ledger
    whose limit applied, with that ledger's ``limit`` and ``spent`` (seconds or tool calls).
    ``attempts`` counts dispatched attempts. ``error`` keeps the last backend failure even when a
    deadline ended the call, and ``progress`` the last attempt's native progress, when its
    backend observes it. Reason codes, span status and every rendered text are projections of it.
    """

    model_config = ConfigDict(json_schema_serialization_defaults_required=True)

    code: ReasonCode
    owner: _Name
    bound: _Name | None = None
    limit: _Count | _Seconds | None = None
    spent: _Count | _Seconds | None = None
    attempts: _Count = 0
    error: _ErrorFacts | None = None
    progress: _ProgressFacts | None = None

    @classmethod
    def of(cls, exc: BaseException, owner: str) -> StopRecord:
        """A host failure that no invocation ledger observed."""
        return cls(code=reason_for_exception(exc), owner=owner, error=_error_facts(exc))

    def to_dict(self) -> dict[str, Any]:
        return self.model_dump(mode='json')

    def attributes(self) -> dict[str, Any]:
        """The ``daydream.stop.*`` trace attributes: nested facts flattened one level, absent facts omitted."""
        flat: dict[str, Any] = {}
        for key, value in self.to_dict().items():
            for name, item in (value.items() if isinstance(value, dict) else [(None, value)]):
                if item is not None:
                    flat[f"daydream.stop.{key}" + (f".{name}" if name else "")] = item
        return flat


@dataclass(eq=False)
class BudgetLedger:
    """One budget owner's absolute deadline and charged tool-call count.

    ``deadline`` is absolute on ``clock.monotonic()``. A relative ``wall_s`` is anchored
    once, when ``run_agent`` starts after admission, and is never re-based. ``charged``
    counts authorized tool starts against ``limit``; refused and over-limit starts are
    never charged. A retry after a retryable provider failure refunds that
    attempt's charges; elapsed time and compaction never renew anything. A carved child
    charges and refunds its ancestors too, so parallel siblings never share a count, and
    remembers which ledger set its deadline, so a stop names the limit that applied.
    ``start_floor`` refuses a dispatch whose remaining calls cannot fit minimum work.
    """

    owner: str
    deadline: float | None = None
    limit: int | None = None
    wall_s: float | None = None
    start_floor: int = 0
    parent: BudgetLedger | None = field(default=None, repr=False)
    charged: int = 0
    started: float | None = None
    attempts: int = field(default=0, init=False)
    stopped: StopRecord | None = field(default=None, init=False)
    _deadline_owner: BudgetLedger | None = field(default=None, init=False, repr=False)
    _limit_owner: BudgetLedger | None = field(default=None, init=False, repr=False)

    def _chain(self) -> Iterator[BudgetLedger]:
        ledger: BudgetLedger | None = self
        while ledger is not None:
            yield ledger
            ledger = ledger.parent

    def anchor(self) -> BudgetLedger:
        """Fix a relative wall allowance to an absolute deadline, once."""
        now = clock.monotonic()
        if self.started is None:
            self.started = now
        if self.wall_s is not None:
            bound = now + self.wall_s
            if self.deadline is None or bound <= self.deadline:
                self.deadline, self._deadline_owner = bound, None
            self.wall_s = None
        return self

    def begin(self) -> BudgetLedger:
        """Start one invocation: a reused ledger forgets the previous attempts and stop."""
        self.stopped = None
        self.attempts = 0
        return self

    def carve(self, owner: str, *, limit: int | None = None, deadline: float | None = None,
              start_floor: int | None = None) -> BudgetLedger:
        """Allocate a child within this ledger's remaining calls and deadline."""
        self.anchor()
        remaining = self.remaining_tool_calls
        # The child's own limit or deadline applies when it is at least as tight as the inherited one.
        inherits_limit = remaining is not None and (limit is None or remaining < limit)
        if remaining is not None:
            limit = remaining if limit is None else min(limit, remaining)
        child = BudgetLedger(
            owner, deadline=self.deadline, limit=limit,
            start_floor=self.start_floor if start_floor is None else start_floor,
            parent=self, started=clock.monotonic(),
        )
        if deadline is not None and (self.deadline is None or deadline <= self.deadline):
            child.deadline = deadline
        else:
            child._deadline_owner = self._deadline_owner or self
        if inherits_limit:
            child._limit_owner = self._limit_owner or self
        return child

    @property
    def remaining_tool_calls(self) -> int | None:
        return min((max(0, ledger.limit - ledger.charged) for ledger in self._chain() if ledger.limit is not None),
                   default=None)

    def remaining_s(self) -> float | None:
        return None if self.deadline is None else max(0.0, self.deadline - clock.monotonic())

    def expired(self) -> bool:
        return self.deadline is not None and clock.monotonic() >= self.deadline

    def charge(self) -> bool:
        """Charge one tool start, unless the allocation is spent."""
        if self.remaining_tool_calls == 0:
            return False
        for ledger in self._chain():
            ledger.charged += 1
        return True

    def dispatch(self) -> int:
        """Count one dispatched attempt; the returned count is its refund point."""
        self.attempts += 1
        return self.charged

    def refund(self, since: int) -> None:
        """Refund charges made after the ``since`` dispatch snapshot; time is never refunded."""
        amount = max(0, self.charged - since)
        for ledger in self._chain():
            ledger.charged -= amount

    def stop(self, code: ReasonCode, *, error: BaseException | None = None,
             progress: AttemptLifecycle | None = None) -> StopRecord:
        """Record this owner's one stop; a ledger limit names the ledger whose limit applied."""
        bound: BudgetLedger | None = None
        limit = spent = None
        if code is ReasonCode.HOST_WALL_BUDGET_EXHAUSTION and self.deadline is not None:
            bound = self._deadline_owner or self
            started = bound.started if bound.started is not None else clock.monotonic()
            limit = round(max(0.0, bound.deadline - started), 3) if bound.deadline is not None else None
            spent = round(max(0.0, clock.monotonic() - started), 3)
        elif code is ReasonCode.HOST_TOOL_BUDGET_EXHAUSTION:
            capped = [ledger for ledger in self._chain() if ledger.limit is not None]
            if capped:
                tightest = min(capped, key=lambda ledger: max(0, (ledger.limit or 0) - ledger.charged))
                bound = tightest._limit_owner or tightest
                limit, spent = bound.limit, bound.charged
        self.stopped = StopRecord(code=code, owner=self.owner, bound=bound.owner if bound is not None else None,
                                  limit=limit, spent=spent, attempts=self.attempts,
                                  error=_error_facts(error) if error is not None else None,
                                  progress=progress.progress_facts() if progress is not None else None)
        return self.stopped

    def fail(self, exc: BaseException, *, progress: AttemptLifecycle | None = None) -> StopRecord:
        """Record a failure that ended this owner's work: the one exception-to-code mapping and its facts."""
        return self.stop(reason_for_exception(exc), error=exc, progress=progress)


class BudgetExhausted(Exception):
    """The ledger deadline, not a liveness failure, ended a backend read."""

    retryable = False
    reason_code = ReasonCode.HOST_WALL_BUDGET_EXHAUSTION.value
