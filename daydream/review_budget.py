"""Host-owned budget ledgers and content-free stop records; budget stops are incomplete coverage, not failures."""

from __future__ import annotations

import re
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
    from pydantic import JsonValue


class ReasonCode(StrEnum):
    """The one public cause vocabulary: every stop's ``code`` and every outcome's reasons."""

    BACKEND_FAILURE = "backend_failure"
    AUTHENTICATION_FAILURE = "authentication_failure"
    PROVIDER_SPENDING_LIMIT = "provider_spending_limit"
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
    FailureClass.AUTH_CONFIG: ReasonCode.AUTHENTICATION_FAILURE,
    FailureClass.SPENDING_LIMIT: ReasonCode.PROVIDER_SPENDING_LIMIT, FailureClass.SCHEMA: ReasonCode.MALFORMED_OUTPUT,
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
LifecycleStage = Literal[
    "launch_process_start", "launch_first_line", "launch_ready",
    "preterminal_stream", "terminal_drain", "process_reap", "cleanup",
]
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
    process_started_s: float | None = None
    first_line_s: float | None = None
    ready_s: float | None = None
    max_stdout_gap_s: float | None = None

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
    ``error`` keeps the first failed attempt's error across retries (or a single attempt's last failed turn)
    even when a deadline ended the call, unless a later attempt raises a permanent non-budget error; optional
    lifecycle facts and ``retry_suppressed`` stay unset and omitted when unobserved.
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
type ChargeResult = Literal["charged", "reserved", "protected", "exhausted"]


@dataclass
class _Bucket:
    """One slot in a flat ``BudgetPool``: lineage, cap, charge total, and optional pool minimum."""

    owner: str
    chain: tuple[int, ...]
    ancestors: frozenset[int]
    limit: int | None
    limit_owner: int
    charged: int = 0
    minimum: int = 0
    released: bool = False
    uncapped: tuple[int | None, int] | None = None


class BudgetPool:
    """Flat single-owner tool-call accounting and pooled reservations for one budget tree."""

    def __init__(self) -> None:
        self.wait_credit = WaitCredit()
        self._buckets: list[_Bucket] = []
        self._ledgers: list[BudgetLedger] = []
        self._reserved: dict[int, int] = {}

    def bucket(self, bid: int) -> _Bucket:
        return self._buckets[bid]

    def ledger(self, bid: int) -> BudgetLedger:
        return self._ledgers[bid]

    def add(self, ledger: BudgetLedger, owner: str, *, parent: int | None, limit: int | None,
            limit_owner: int | None = None) -> int:
        bid = len(self._buckets)
        chain = (bid,) if parent is None else (bid, *self._buckets[parent].chain)
        self._buckets.append(
            _Bucket(owner, chain, frozenset(chain), limit, bid if limit_owner is None else limit_owner))
        self._ledgers.append(ledger)
        return bid

    def reserved_under(self, ancestor: int, *, excluding: int = -1) -> int:
        return sum(own for bid, own in self._reserved.items()
                   if bid != excluding and ancestor in self._buckets[bid].ancestors)

    def spendable(self, bid: int, *, refund: int = 0) -> int | None:
        bucket = self._buckets[bid]
        amount = min(max(0, refund), bucket.charged)
        return min((max(0, anc.limit - (anc.charged - amount) - self.reserved_under(anc_id, excluding=bid))
                    for anc_id in bucket.chain if (anc := self._buckets[anc_id]).limit is not None), default=None)

    def _sync_reserved(self, bid: int) -> None:
        bucket = self._buckets[bid]
        if bucket.released or bucket.minimum <= 0:
            self._reserved.pop(bid, None)
            return
        target = max(1, bucket.minimum - bucket.charged)
        if (avail := self.spendable(bid)) is not None:
            target = min(target, avail)
        if target > 0:
            self._reserved[bid] = target
        else:
            self._reserved.pop(bid, None)

    def reserve(self, bid: int, minimum: int) -> None:
        self._buckets[bid].minimum = minimum
        self._reserved[bid] = minimum

    def admit_start(self, bid: int, *, terminal: bool = False, protect_last: bool = False) -> ChargeResult:
        avail = self.spendable(bid)
        if avail == 0:
            return "exhausted"
        if protect_last and avail == 1 and not terminal:
            return "protected"
        for anc_id in self._buckets[bid].chain:
            self._buckets[anc_id].charged += 1
        self._sync_reserved(bid)
        return "reserved" if protect_last and terminal and avail == 1 else "charged"

    def refund(self, bid: int, since: int) -> None:
        bucket = self._buckets[bid]
        if amount := max(0, bucket.charged - since):
            for anc_id in bucket.chain:
                self._buckets[anc_id].charged -= amount
        self._sync_reserved(bid)

    def cap_remaining(self, bid: int, max_remaining: int) -> None:
        bucket = self._buckets[bid]
        capped = bucket.charged + max(0, max_remaining)
        if bucket.limit is None or capped < bucket.limit:
            if bucket.uncapped is None:
                bucket.uncapped = (bucket.limit, bucket.limit_owner)
            bucket.limit, bucket.limit_owner = capped, bid
            self._sync_reserved(bid)

    def restore_cap(self, bid: int) -> None:
        bucket = self._buckets[bid]
        if bucket.uncapped is None:
            return
        bucket.limit, bucket.limit_owner = bucket.uncapped
        bucket.uncapped = None
        self._sync_reserved(bid)

    def release(self, bid: int) -> None:
        bucket = self._buckets[bid]
        if not bucket.released:
            bucket.released = True
            self._reserved.pop(bid, None)

    def transfer(self, src: int, ledger: BudgetLedger, owner: str) -> int:
        src_b = self._buckets[src]
        if src_b.released:
            raise ValueError("cannot transfer a released budget ledger")
        parent = src_b.chain[1] if len(src_b.chain) > 1 else None
        limit_owner = None if src_b.limit_owner == src else src_b.limit_owner
        dst = self.add(ledger, owner, parent=parent, limit=src_b.limit, limit_owner=limit_owner)
        dst_b = self._buckets[dst]
        dst_b.charged, dst_b.minimum = src_b.charged, src_b.minimum
        if src_b.uncapped is not None:
            orig_limit, orig_owner = src_b.uncapped
            dst_b.uncapped = (orig_limit, dst if orig_owner == src else orig_owner)
        if own := self._reserved.pop(src, 0):
            self._reserved[dst] = own
        src_b.released = True
        return dst

    def tool_bound(self, bid: int) -> _Bound:
        capped = [(max(0, anc.limit - anc.charged - self.reserved_under(anc_id, excluding=bid)), anc)
                  for anc_id in self._buckets[bid].chain if (anc := self._buckets[anc_id]).limit is not None]
        if not capped:
            return None, None, None
        owner_b = self._buckets[min(capped, key=lambda pair: pair[0])[1].limit_owner]
        return owner_b.owner, owner_b.limit, owner_b.charged


class BudgetLedger:
    """One budget owner's absolute deadline and handle onto a tree's flat ``BudgetPool``.

    A relative ``wall_s`` is anchored once, when ``run_agent`` starts. Refused starts are never charged; a retryable
    provider failure refunds its attempt's charges and its backoff wait (``wait_credit`` moves the tree's deadlines),
    never running time. A carved child charges its ancestors too and remembers which ledger set its deadline and limit.
    Pooled siblings share their parent's surplus while protecting ``max(1, minimum - charged)`` starts each until
    released or transferred. ``start_floor`` refuses a dispatch whose remaining calls cannot fit minimum work.
    """

    def __init__(self, owner: str, *, deadline: float | None = None, limit: int | None = None,  # noqa: PLR0913
                 wall_s: float | None = None, start_floor: int = 0, parent: BudgetLedger | None = None,
                 started: float | None = None) -> None:
        self.pool: BudgetPool = BudgetPool() if parent is None else parent.pool
        self.owner, self.wall_s = owner, wall_s
        self.start_floor, self.parent, self.started = start_floor, parent, started
        self._deadline: float | None = None
        self.deadline = deadline
        self.attempts = 0
        self.stopped: StopRecord | None = None
        self.deadline_owner = self
        self.bucket_id: int = self.pool.add(
            self, owner, parent=None if parent is None else parent.bucket_id, limit=limit)

    def __repr__(self) -> str:
        return f"BudgetLedger({self.owner!r}, deadline={self.deadline}, limit={self.limit}, charged={self.charged})"

    @property
    def wait_credit(self) -> WaitCredit:
        return self.pool.wait_credit

    @property
    def deadline(self) -> float | None:
        """The absolute deadline, moved out by the retry waits credited to this tree."""
        return None if self._deadline is None else self._deadline + self.pool.wait_credit.seconds

    @deadline.setter
    def deadline(self, value: float | None) -> None:
        self._deadline = None if value is None else value - self.pool.wait_credit.seconds

    @property
    def limit(self) -> int | None:
        return self.pool.bucket(self.bucket_id).limit

    @property
    def limit_owner(self) -> BudgetLedger:
        return self.pool.ledger(self.pool.bucket(self.bucket_id).limit_owner)

    @property
    def charged(self) -> int:
        return self.pool.bucket(self.bucket_id).charged

    @property
    def minimum(self) -> int:
        return self.pool.bucket(self.bucket_id).minimum

    @property
    def pooled(self) -> bool:
        """Whether this ledger draws from a shared parent pool with protected minimum starts."""
        return self.minimum > 0

    def _spawn(self, owner: str, *, parent: BudgetLedger | None, deadline: float | None,
               start_floor: int, started: float | None) -> BudgetLedger:
        child = object.__new__(BudgetLedger)
        child.pool = self.pool
        child.owner, child.parent, child.wall_s = owner, parent, None
        child.start_floor, child.started = start_floor, started
        child.deadline = deadline
        child.attempts, child.stopped = 0, None
        child.deadline_owner = child
        return child

    def _child(self, owner: str, *, limit: int | None, limit_owner: int | None,
               deadline: float | None = None, start_floor: int | None = None) -> BudgetLedger:
        own_deadline = deadline is not None and (self.deadline is None or deadline < self.deadline)
        child = self._spawn(owner, parent=self, deadline=deadline if own_deadline else self.deadline,
                            start_floor=self.start_floor if start_floor is None else start_floor,
                            started=clock.monotonic())
        child.deadline_owner = child if own_deadline else self.deadline_owner
        child.bucket_id = self.pool.add(child, owner, parent=self.bucket_id, limit=limit, limit_owner=limit_owner)
        return child

    def anchor(self) -> BudgetLedger:
        """Fix a relative wall allowance to an absolute deadline, once."""
        now = clock.monotonic()
        self.started = now if self.started is None else self.started
        if self.wall_s is not None and (self.deadline is None or now + self.wall_s < self.deadline):
            self.deadline, self.deadline_owner = now + self.wall_s, self
        self.wall_s = None
        return self

    def begin(self) -> BudgetLedger:
        """Start one invocation: a reused ledger forgets the previous attempts and stop."""
        self.stopped, self.attempts = None, 0
        return self

    def carve(self, owner: str, *, limit: int | None = None, deadline: float | None = None,
              start_floor: int | None = None) -> BudgetLedger:
        """Allocate a child within this ledger's remaining calls and deadline; a tighter own bound applies."""
        self.anchor()
        inherits_limit = (remaining := self.pool.spendable(self.bucket_id)) is not None and (
            limit is None or remaining < limit)
        owner_id = self.pool.bucket(self.bucket_id).limit_owner if inherits_limit else None
        return self._child(owner, limit=remaining if inherits_limit else limit, limit_owner=owner_id,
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
        self.anchor()
        if (spendable := self.pool.spendable(self.bucket_id)) is not None and spendable < count * minimum:
            return None
        owner_id = None if limit is not None else self.pool.bucket(self.bucket_id).limit_owner
        siblings: list[BudgetLedger] = []
        for _ in range(count):
            child = self._child(owner, limit=limit, limit_owner=owner_id)
            self.pool.reserve(child.bucket_id, minimum)
            siblings.append(child)
        return siblings

    def cap_remaining(self, max_remaining: int) -> None:
        """Tighten a ledger's limit so at most *max_remaining* calls remain."""
        self.pool.cap_remaining(self.bucket_id, max_remaining)

    def restore_cap(self) -> None:
        """Restore the limit and limit owner saved before ``cap_remaining`` tightened this ledger."""
        self.pool.restore_cap(self.bucket_id)

    @property
    def remaining_tool_calls(self) -> int | None:
        return self.pool.spendable(self.bucket_id)

    def remaining_after_refund(self, refund: int) -> int | None:
        """Spendable tool calls once *refund* pending charges on this ledger are restored."""
        return self.pool.spendable(self.bucket_id, refund=refund)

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
        """Check spendable balance and charge one start, distinguishing protection from exhaustion."""
        return self.pool.admit_start(self.bucket_id, terminal=terminal, protect_last=protect_last)

    def charge(self, *, terminal: bool = False) -> bool:
        """Charge one tool start, unless the spendable balance is spent."""
        return self.admit_start(terminal=terminal) in {"charged", "reserved"}

    def dispatch(self) -> int:
        """Count one dispatched attempt; the returned count is its refund point."""
        self.attempts += 1
        return self.charged

    def refund(self, since: int) -> None:
        """Refund charges made after the ``since`` dispatch snapshot; time is never refunded."""
        self.pool.refund(self.bucket_id, since)

    def release(self) -> None:
        """Release this ledger's unused pooled protection once."""
        self.pool.release(self.bucket_id)

    def transfer(self, owner: str) -> BudgetLedger:
        """Atomically transfer balance, net charges, reservation and deadline to a continuation ledger."""
        if self.pool.bucket(self.bucket_id).released:
            raise ValueError("cannot transfer a released budget ledger")
        self.anchor()
        child = self._spawn(owner, parent=self.parent, deadline=self.deadline,
                            start_floor=self.start_floor, started=self.started)
        child.deadline_owner = child if self.deadline_owner is self else self.deadline_owner
        child.bucket_id = self.pool.transfer(self.bucket_id, child, owner)
        return child

    def _bound(self, code: ReasonCode) -> _Bound:
        if code is ReasonCode.HOST_WALL_BUDGET_EXHAUSTION and self.deadline is not None:
            bound, now = self.deadline_owner, clock.monotonic()
            started = now if bound.started is None else bound.started
            limit = None if bound.deadline is None else round(max(0.0, bound.deadline - started), 3)
            return bound.owner, limit, round(max(0.0, now - started), 3)
        if code is not ReasonCode.HOST_TOOL_BUDGET_EXHAUSTION:
            return None, None, None
        return self.pool.tool_bound(self.bucket_id)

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
