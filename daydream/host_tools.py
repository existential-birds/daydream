"""Synchronous admission for one live native review assignment.

The native agent owns ordinary reads and tool execution; this binding owns one domain callback and charges
the invocation's budget ledger across short-lived per-attempt endpoints. Acceptance runs on the event-loop
thread without an await, so authority closure and state installation have an unambiguous order.
"""

from __future__ import annotations

import asyncio
import json
import math
from contextlib import asynccontextmanager, contextmanager, suppress
from typing import TYPE_CHECKING, Unpack

import anyio
from pydantic import ValidationError

from daydream import clock, host_tool_state as state
from daydream.host_tool_state import (
    MAX_REJECTION_BYTES as _MAX_REJECTION_BYTES,
    HostTool,
    HostToolCallBudgetExceeded,
    HostToolFatal,
    HostToolRejected,
    NativeCapacityRequirement,
    UnsubmittedTurn,
)
from daydream.review_budget import BudgetLedger

if TYPE_CHECKING:
    from collections.abc import AsyncIterator, Callable, Iterator, Set

    from daydream.host_tool_state import BindingOptions, HostToolFailureCode, JsonObject

MAX_FRAME_BYTES, MAX_ARGUMENT_BYTES, MAX_RESULT_BYTES = 256 * 1024, 128 * 1024, 128 * 1024
SETUP_TIMEOUT_S, CLEANUP_TIMEOUT_S = 60.0, 2.0  # a fresh sandbox reads each setup step from a cold disk
NATIVE_SUBMIT, PROTECTED_DENIAL_LIMIT = "structured_output", 32  # denials before failing closed
CONSECUTIVE_SUBMISSION_REJECTION_LIMIT = 4

__all__ = [
    "CONSECUTIVE_SUBMISSION_REJECTION_LIMIT", "NATIVE_SUBMIT", "_MAX_REJECTION_BYTES", "HostTool", "HostToolBinding",
    "HostToolCallBudgetExceeded", "HostToolEndpoint", "HostToolFatal", "HostToolRejected", "NativeCapacityRequirement",
    "UnsubmittedTurn",
]


class HostToolBinding:
    """One review capability charging one budget ledger, with attempt-local correlation.

    ``budget`` is the invocation's ledger; a bare ``deadline`` builds one. ``calls`` records
    every admitted native start identity once; ``denied_starts`` are the subset refused to keep
    the protected submission start, or refunded as its rejected submission.
    ``validate`` is a slow check an endpoint may run off its loop before a mutating callback;
    ``validated`` is true only inside the callback that directly follows a successful run.
    """

    def __init__(self, *, accept: Callable[[JsonObject], object], deadline: float | None = None,
                 budget: BudgetLedger | None = None, **options: Unpack[BindingOptions]) -> None:
        self.budget = (budget or BudgetLedger("host_tools", start_floor=1, deadline=deadline)).anchor()
        if self.budget.deadline is None or not math.isfinite(self.budget.deadline):
            raise ValueError("host tools require a finite absolute monotonic deadline")
        self.host_tools = dict(options.get("host_tools") or {})
        if NATIVE_SUBMIT in self.host_tools:
            raise ValueError("the terminal submission tool cannot be a nonterminal host tool")
        self.calls = self.rejections = self.denied_starts = self.prompt_bytes = 0
        self._submitting = self.consecutive_submission_rejections = 0
        self.protected_submission = options.get("protected_submission", False)
        self.validate, self.validated = options.get("validate"), False
        self.validation_error: Exception | None = None
        self.state: state.BindingState[HostToolFatal] = state.Closed()
        self.native_settled = self.cleanup_complete = self._session_active = self._cleanup_failed = False
        self._reserved_for_submit, self._accept = False, accept
        self.allowed_tools = None if (allowed := options.get("allowed_tools")) is None else frozenset(allowed)
        self.schema: JsonObject | None = None  # set only through configure_schema
        self._admitted: set[str] = set()
        self._pending, self._host_pending = dict[str, str](), dict[str, str]()
        self.reserves, self.native_requirement = dict(options.get("reserves") or {}), options.get("native_requirement")
        self.native_limits: JsonObject | None = None
        self.retry_context: Callable[[], str] | None = None  # admitted work shown on retry first message
        self.retry_unsubmitted: bool = options.get("retry_unsubmitted", True)

    @property
    def deadline(self) -> float:
        assert self.budget.deadline is not None
        return self.budget.deadline

    @property
    def accepted(self) -> bool:
        return state.acceptance(self.state) is not None

    @property
    def accepted_result(self) -> JsonObject | None:
        return None if (accepted := state.acceptance(self.state)) is None else accepted.result

    @property
    def possibly_accepted(self) -> bool:
        return state.possibly_accepted(self.state)

    @property
    def authority_open(self) -> bool:
        return state.authority_open(self.state)

    @property
    def closed(self) -> bool:
        """Permanently revoked: accepted, failed or finally closed."""
        return state.permanently_closed(self.state)

    @property
    def fatal_error(self) -> HostToolFatal | None:
        return self.state.error if isinstance(self.state, state.Failed) else None

    @contextmanager
    def submitting(self) -> Iterator[None]:
        """Block additional starts while async terminal submission validation is in flight."""
        self._submitting += 1
        try:
            yield
        finally:
            self._submitting -= 1

    def configure_schema(self, schema: JsonObject) -> None:
        """Bind readiness to the model-facing schema."""
        if self._session_active or self.possibly_accepted:
            raise ValueError("cannot change an active host submission schema")
        self.schema = json.loads(state.encode_strict(schema))

    def restrict(self, *, allowed_tools: Set[str]) -> None:
        """Narrow the granted tools; a grant is never widened."""
        self.allowed_tools = (frozenset(allowed_tools) if self.allowed_tools is None
                              else self.allowed_tools & allowed_tools)

    def _check_open(self, *, preacceptance: bool | None = None) -> None:
        if self.fatal_error is not None:
            raise self.fatal_error
        if clock.monotonic() >= self.deadline:
            raise self._fatal("Host-tool absolute deadline expired", code="deadline_expired",
                              preacceptance=preacceptance)
        if not self.authority_open:
            raise self._fatal("Host-tool authority is closed", code="authority_closed", preacceptance=preacceptance)

    def ensure_open(self) -> None:
        """Recheck authority immediately before the domain installs prepared state."""
        self._check_open(preacceptance=not self.accepted)

    def _clear_pending(self) -> None:
        self._pending.clear()
        self._host_pending.clear()

    @contextmanager
    def _without_reserved_submit(self) -> Iterator[None]:
        reserved, self._reserved_for_submit = self._reserved_for_submit, False
        try:
            yield
        finally:
            if self._pending and self.authority_open:
                self._reserved_for_submit = reserved

    def fail(self, error: HostToolFatal) -> HostToolFatal:
        """Retain the first terminal host condition and synchronously revoke authority."""
        self.state = failed = state.failed(self.state, error)
        self._clear_pending()
        self._reserved_for_submit = False
        return failed.error

    def _fatal(self, message: str, *, code: HostToolFailureCode, preacceptance: bool | None = None) -> HostToolFatal:
        self.rejections += 1
        pre = not self.possibly_accepted if preacceptance is None else preacceptance
        return self.fail(HostToolFatal(message, code=code, preacceptance=pre))

    def _exhausted(self, message: str) -> HostToolFatal:
        return self.fail(HostToolCallBudgetExceeded(message, preacceptance=not self.possibly_accepted))

    def _deny_protected(self, outcome: str | HostToolRejected) -> HostToolRejected | HostToolFatal:
        self.denied_starts += 1
        if isinstance(outcome, str):
            self.rejections += 1
        if self.denied_starts > PROTECTED_DENIAL_LIMIT:
            return self._exhausted(f"More than {PROTECTED_DENIAL_LIMIT} starts were denied after the remaining tool "
                                   "start was reserved for structured_output; no further native calls are authorized")
        if isinstance(outcome, HostToolRejected):
            self.budget.refund(self.budget.charged - 1)
            return outcome
        return HostToolRejected(outcome, code="capacity_protected")

    def _reject(self, rejection: HostToolRejected, *, submission: bool = False) -> HostToolRejected | HostToolFatal:
        self.rejections += 1
        if self.possibly_accepted:
            return self.fail(HostToolFatal("Host callback could not confirm a new submission after terminal acceptance",
                                           code="native_correlation", preacceptance=False))
        if submission:
            self.consecutive_submission_rejections += 1
            if self.consecutive_submission_rejections >= CONSECUTIVE_SUBMISSION_REJECTION_LIMIT:
                fatal = self.fail(HostToolFatal(
                    f"{CONSECUTIVE_SUBMISSION_REJECTION_LIMIT} consecutive submissions were rejected; ending attempt "
                    f"with incomplete evidence. Rejected submission: {rejection}",
                    code="evidence_incomplete", preacceptance=True))
                fatal.__cause__ = rejection
                return fatal
        if self._reserved_for_submit:
            self._reserved_for_submit = False
            return self._deny_protected(rejection)
        if self.budget.remaining_tool_calls != 0:
            return rejection
        fatal = self._exhausted(
            f"Tool-call allocation exhausted; no calls remain for correction. Rejected submission: {rejection}")
        fatal.__cause__ = rejection
        return fatal

    def _arguments_key(self, arguments: object) -> str:
        try:
            return state.arguments_key(arguments, max_bytes=MAX_ARGUMENT_BYTES)
        except HostToolRejected as exc:
            raise self._reject(exc, submission=True) from None

    def _identity(self, call_id: object, name: object) -> tuple[str, str]:
        if (not isinstance(call_id, str) or not isinstance(name, str)
                or not 0 < state.utf8_size(call_id) <= 512 or not 0 < len(name) <= 256):
            raise self._fatal("Invalid native tool identity or name prevents host correlation",
                              code="native_correlation")
        if call_id in self._admitted:
            raise self._fatal("Native tool identity was already charged; repeated starts cannot be correlated",
                              code="native_correlation")
        return call_id, name

    def _charge(self, name: str, *, terminal: bool) -> None:
        """Charge one start; a protected binding keeps its last start for the sole terminal submission."""
        allow_terminal = name == NATIVE_SUBMIT and terminal
        outcome = self.budget.admit_start(terminal=allow_terminal,
                                          protect_last=self.protected_submission and not self.possibly_accepted)
        if outcome == "protected":
            raise self._deny_protected(
                "Tool start denied: the remaining tool start is reserved for structured_output. Submit your final "
                "batch now with structured_output alone, truthfully marking unfinished targets.")
        if outcome == "exhausted":
            self.rejections += 1
            raise self._exhausted("Tool-call allocation exhausted; no further native calls are authorized")
        self._reserved_for_submit = outcome == "reserved"

    def admit(self, call_id: object, name: object, arguments: object, *, terminal: bool = False,
              malformed: str | None = None) -> None:
        """Charge real starts to the ledger before native validation; only sole final calls can submit.

        Pi awaits this admission before it emits the start; ``malformed`` is a charged correctable rejection.
        """
        self._check_open()
        call_id, name = self._identity(call_id, name)
        self.calls += 1
        self._admitted.add(call_id)
        if self._submitting or self._pending or isinstance(self.state, state.Accepting):
            raise self._deny_protected("Tool start denied: a structured_output submission is already in progress. "
                                       "Wait for the submission result before making another call.")
        self._charge(name, terminal=terminal)
        if self.allowed_tools is not None and name not in self.allowed_tools:
            raise self._reject(HostToolRejected(
                "This tool is not granted by the operator's read-only policy; use only granted tools",
                code="permission_denied"))
        if malformed is not None:
            raise self._reject(HostToolRejected(malformed))
        if name in self.host_tools:
            self._host_pending[call_id] = name
        elif name == NATIVE_SUBMIT:
            if not terminal:
                raise self._reject(HostToolRejected("Submit structured_output alone in a completed native generation"),
                                   submission=True)
            self._pending[call_id] = self._arguments_key(arguments)

    def observe_start(self, call_id: object, name: object) -> None:
        """Count once an uncharged native start while authority is open; closed authority never charges it."""
        if self.authority_open and call_id not in self._admitted:
            with suppress(HostToolRejected):
                self.admit(call_id, name, None)

    def _invoke(self, name: str, callback: Callable[[JsonObject], object], arguments: JsonObject, *,
                preacceptance: bool, mutating: bool = False) -> object:
        """Run one callback: a correction reopens authority; anything uncertain prohibits replay."""
        try:
            return callback(arguments)
        except (HostToolRejected, ValidationError) as exc:
            self.state = state.refused(self.state)
            raise self._reject(state.rejection(name, exc), submission=mutating) from exc
        except HostToolFatal as exc:
            if exc.preacceptance:
                self.state = state.refused(self.state)
            raise self.fail(exc) from exc.__cause__  # the callback's own fatal keeps its own cause
        except Exception as exc:
            what = "acceptance" if name == NATIVE_SUBMIT else name
            raise self.fail(HostToolFatal(f"Host {what} callback failed unexpectedly", code="callback_failed",
                                          preacceptance=preacceptance)) from exc
        except BaseException:
            self.close_authority()
            raise

    def _bounded(self, value: object, extra: JsonObject, *, failure: str, preacceptance: bool) -> JsonObject:
        if (result := state.bounded_json_result(value, extra, max_bytes=MAX_RESULT_BYTES)) is None:
            raise self.fail(HostToolFatal(failure, code="invalid_result", preacceptance=preacceptance))
        return result

    def submit(self, call_id: object, arguments: object) -> JsonObject:
        """Synchronously accept once, immediately after the final authority/deadline check."""
        acceptance = state.acceptance(self.state)
        if acceptance is None:
            self._check_open()
        # Until it matches an admitted final call, a submission has charged no start of its own.
        with self._without_reserved_submit():
            key = self._arguments_key(arguments)
        if acceptance is not None and acceptance.identity == (call_id, key):
            return acceptance.result
        self._check_open()
        if self.possibly_accepted:
            raise self._fatal("This invocation has already entered terminal acceptance", code="native_correlation")
        if not isinstance(call_id, str) or self._pending.pop(call_id, None) != key:
            raise self._fatal("Host callback has no matching completed native terminal call", code="native_correlation")
        assert isinstance(arguments, dict)
        # No await or detached thread separates this last check from domain installation; the
        # callback preflights before changing state, and uncertain failures prohibit replay.
        self._check_open()
        self.state = state.Accepting()
        result = self._invoke(NATIVE_SUBMIT, self._accept, arguments, preacceptance=False, mutating=True)
        admitted = self._bounded(result, {}, failure="Host acceptance returned an invalid canonical result",
                                 preacceptance=False)
        self.consecutive_submission_rejections = 0
        self.state = state.Accepted(admitted, (call_id, key))
        self._reserved_for_submit = False
        self._pending.clear()
        return admitted

    def capacity(self) -> JsonObject:
        """Current host ledger, distinct from any dispatch-time snapshot in instructions."""
        return {"basis": "current host ledger after charging this call; supersedes dispatch-time snapshots",
                "remaining_tool_calls": self.budget.remaining_tool_calls, "denied_starts": self.denied_starts,
                "consecutive_submission_rejections": self.consecutive_submission_rejections,
                "remaining_s": round(max(0.0, self.deadline - clock.monotonic()), 3),
                "protected": dict(self.reserves), "protected_submission_calls": int(self.protected_submission)}

    def call(self, call_id: object, name: object, arguments: object) -> JsonObject:
        """Serve one charged nonterminal host tool exactly once for its admitted start."""
        self._check_open()
        with self._without_reserved_submit():
            if self.possibly_accepted:
                raise self._fatal("This invocation has already entered terminal acceptance", code="native_correlation")
            pending = self._host_pending.pop(call_id, None) if isinstance(call_id, str) else None
            if pending is None or pending != name:
                raise self._fatal("Host tool call has no matching unused admitted start", code="native_correlation")
            tool = self.host_tools[pending]
            if not isinstance(arguments, dict):
                raise self._reject(
                    HostToolRejected(f"Invalid {pending} arguments; submit a JSON object"), submission=tool.mutating)
            self._check_open()
            result = self._invoke(pending, tool.callback, arguments, preacceptance=not tool.mutating,
                                  mutating=tool.mutating)
            if tool.mutating:
                self.consecutive_submission_rejections = 0
            return self._bounded(result, {"capacity": self.capacity()}, preacceptance=not tool.mutating,
                                 failure=f"Host {pending} returned an invalid bounded result")

    def check_native_limits(self, reported: object) -> JsonObject:
        """Record native model/compaction limits and refuse a whole invocation that cannot fit."""
        self.native_limits, refusal = state.native_capacity(reported, self.native_requirement, self.prompt_bytes)
        if refusal is not None:
            raise self._fatal(refusal, code="native_capacity")
        return self.native_limits

    def _open_attempt(self) -> None:
        if self.fatal_error is not None:
            raise self.fatal_error
        if self.closed:
            raise self._fatal("Host-tool authority is closed", code="authority_closed")
        if self._session_active or self.possibly_accepted or self._cleanup_failed:
            raise ValueError("host-tool binding cannot start another native attempt")
        if clock.monotonic() >= self.deadline:
            raise self._fatal("Host-tool absolute deadline expired before native setup", code="deadline_expired")
        self._session_active, self.cleanup_complete, self.native_settled = True, False, False
        self._admitted.clear()
        self._clear_pending()

    @asynccontextmanager
    async def attempt[E: HostToolEndpoint](self, endpoint: Callable[[HostToolBinding], E]) -> AsyncIterator[E]:
        """Open one attempt's endpoint; unaccepted retries keep the ledger and its deadline."""
        self._open_attempt()
        server = endpoint(self)
        try:
            try:
                async with asyncio.timeout(min(SETUP_TIMEOUT_S, max(0, self.deadline - clock.monotonic()))):
                    await server.start()
            except TimeoutError as exc:
                if clock.monotonic() >= self.deadline:
                    raise self._fatal("Host-tool absolute deadline expired during native setup",
                                      code="deadline_expired") from exc
                raise
            self.state = state.Open()
            self._check_open()
            yield server
        finally:
            self.close_attempt()
            with anyio.CancelScope(shield=True):
                try:
                    async with asyncio.timeout(CLEANUP_TIMEOUT_S):
                        await server.close()
                except TimeoutError:
                    self._cleanup_failed = True
            self._session_active = False
            self.cleanup_complete = not self._cleanup_failed and server.closed

    def close_authority(self) -> None:
        """Permanently revoke the capability before joining native resources."""
        self._revoke(state.Closed(final=True))

    def close_attempt(self) -> None:
        """Revoke this transport; a permitted live retry keeps the ledger."""
        self._revoke(state.Closed())

    def _revoke(self, closed: state.Closed) -> None:
        self.state = state.revoked(self.state, closed)
        self._clear_pending()
        self._reserved_for_submit = False


class HostToolEndpoint:
    """One attempt's native callback transport; offers ``schemas()`` and retires safely on close."""

    def __init__(self, binding: HostToolBinding, *, on_ready: Callable[[], None] | None = None) -> None:
        self.binding = binding
        self._ready_flag = False
        self._on_ready = on_ready
        self.closed = self._closing = False

    @property
    def ready(self) -> bool:
        return self._ready_flag

    @ready.setter
    def ready(self, value: bool) -> None:
        self._ready_flag = value
        if value and self._on_ready is not None:
            self._on_ready()

    def schemas(self) -> JsonObject:
        """Exact model-visible schemas: nonterminal host tools, then the terminal submission."""
        tools: JsonObject = {name: tool.schema for name, tool in sorted(self.binding.host_tools.items())}
        return {**tools, NATIVE_SUBMIT: self.binding.schema}

    def current(self) -> bool:
        """Whether a callback may reach the binding; revoked, unfailed and unaccepted authority changes nothing."""
        binding = self.binding
        return not self._closing and (binding.authority_open or binding.accepted or binding.fatal_error is not None)

    def fail(self, error: HostToolFatal) -> HostToolFatal:
        # A retired endpoint cannot revoke a newer attempt on the same binding.
        if self._closing or not self.binding.authority_open:
            return self.binding.fatal_error or error
        return self.binding.fail(error)

    def fatal(self, message: str, *, code: HostToolFailureCode) -> HostToolFatal:
        return self.fail(HostToolFatal(message, code=code, preacceptance=not self.binding.possibly_accepted))

    async def start(self) -> None:
        """Acquire transport resources before authority opens."""

    async def close(self) -> None:
        """Revoke this attempt before its transport resources are released."""
        if not self._closing:
            self.binding.close_attempt()
        self._closing = self.closed = True
