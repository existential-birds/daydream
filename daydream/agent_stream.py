"""One attempt's event stream ownership, observation, accumulated output and host-owned output resolution.

The stream scope closes its invocation once within a shielded grace and freezes
lifecycle evidence without an await, so cancellation cannot drop it. Observers see
every event before presentation, supervision and budgets can interrupt handling.
"""

from __future__ import annotations

import contextlib
from dataclasses import dataclass, field, replace
from typing import TYPE_CHECKING, Literal

import anyio

from daydream.backends import (
    AgentEvent,
    AgentEventStream,
    AgentRequest,
    RequestEvent,
    ResultEvent,
    TextEvent,
    TurnEndEvent,
)
from daydream.config import BUDGET_CLEANUP_GRACE_S
from daydream.diagnostics import exception_text
from daydream.json_utils import extract_json, extract_json_by_schema, validates_schema
from daydream.redaction import redact_text
from daydream.retry import FailureClass
from daydream.review_budget import BUDGET_REASON_CODES, ReasonCode, StopRecord, reason_for_exception

if TYPE_CHECKING:
    from collections.abc import AsyncIterator, Callable
    from types import TracebackType

    from daydream.backends import ContinuationToken
    from daydream.backends.driver import LifecycleCollector
    from daydream.evidence.accumulator import AttemptAccumulator
    from daydream.host_tools import HostToolBinding
    from daydream.json_utils import JsonSchema

_COMMITTED_TURN_BYTES = 128 * 1024


@dataclass(frozen=True)
class Completed:
    """The turn ended on its own with this resolved result (text when no schema applies)."""
    output: object
    continuation: ContinuationToken | None = None


@dataclass(frozen=True)
class InvalidStructuredOutput:
    """A required structured result the host could not accept; ``output`` is the final text."""
    output: str
    reason: Literal["malformed_output", "missing_output"]
    continuation: ContinuationToken | None = None


@dataclass(frozen=True)
class Stopped:
    """A host limit, veto or interruption ended the turn; ``output`` is the partial result."""
    stop: StopRecord
    output: object = ""
    continuation: ContinuationToken | None = None


type AgentOutcome = Completed | InvalidStructuredOutput | Stopped


def stop_of(outcome: AgentOutcome) -> StopRecord | None:
    """The outcome's stop, or None when the turn ended on its own."""
    return outcome.stop if isinstance(outcome, Stopped) else None


class ToolSupervisorFailure(Exception):
    """A supervisor failure: never retried, and its message is scrubbed because outer handlers may print it."""
    failure_class = FailureClass.TOOL_POLICY
    retryable = False

    def __init__(self, original: Exception) -> None:
        self.original, self.subtype = original, type(original).__name__
        try:
            message = redact_text(exception_text(original) or "")
        except Exception:  # noqa: BLE001 - fail closed if redaction itself fails
            message = ""
        super().__init__(message)


def observed_failure(exc: BaseException, host_tools: HostToolBinding | None) -> BaseException:
    """The binding's fatal error when it caused ``exc``: the failure the host observed, not its wrapper."""
    fatal = host_tools.fatal_error if host_tools is not None else None
    return fatal if fatal is not None and fatal in (exc, exc.__cause__) else exc


class EventStreamScope:
    """Idempotent owner for one backend invocation's event stream and its lifecycle evidence."""

    def __init__(self, event_iter: AgentEventStream, lifecycle: LifecycleCollector, accumulator: AttemptAccumulator,
                 host_tools: HostToolBinding | None) -> None:
        self.event_iter, self.lifecycle, self.accumulator = event_iter, lifecycle, accumulator
        self.host_tools = host_tools
        self.closed = False
        self.ledger_stop: ReasonCode | None = None

    async def __aenter__(self) -> EventStreamScope:
        self.token = self.lifecycle.bind()
        self.accumulator.observe_backend_lifecycle(self.lifecycle)
        return self

    async def __aexit__(self, _type: type[BaseException] | None, exc: BaseException | None,
                        _traceback: TracebackType | None) -> None:
        if self.host_tools is not None and exc is not None and (
                isinstance(exc, ToolSupervisorFailure) or not isinstance(exc, Exception)):
            self.host_tools.close_authority()
        try:
            await self.aclose()
        finally:
            # No await between freezing and handing evidence on: cancellation cannot drop it.
            try:
                if (snapshot := self.lifecycle.finalize()) is not None:
                    self.accumulator.record_backend_lifecycle(snapshot)
            finally:
                self.lifecycle.reset(self.token)

    async def events(self) -> AsyncIterator[AgentEvent]:
        """Yield events; a ledger limit that ends the stream sets ``ledger_stop`` instead of raising.

        Only a ledger limit, never a backend failure, and a binding failure only before possible acceptance.
        """
        while True:
            try:
                event = await anext(self.event_iter)
            except StopAsyncIteration:
                return
            except Exception as exc:
                failure = observed_failure(exc, self.host_tools)
                code = reason_for_exception(failure)
                if code not in BUDGET_REASON_CODES or not getattr(failure, "preacceptance", True):
                    raise
                self.ledger_stop = code
                return
            yield event

    async def aclose(self) -> None:
        """Close the invocation once without masking its outcome."""
        if self.closed:
            return
        self.closed = True
        if self.host_tools is not None:
            self.host_tools.close_attempt()
        with contextlib.suppress(Exception):  # cleanup must not mask the invocation outcome
            with anyio.move_on_after(BUDGET_CLEANUP_GRACE_S, shield=True) as scope:
                await self.event_iter.aclose()
            if scope.cancel_called:
                self.lifecycle.expiry("cleanup")


def _utf8(text: str) -> int:
    return len(text.encode("utf-8", "surrogatepass"))


class Observers:
    """One attempt's accumulator, fed every event once the effective system prompt is reconciled."""

    def __init__(self, attempt: AttemptAccumulator, request: AgentRequest, *, supported: bool, number: int,
                 stage_scope_id: str | None, recorded_system_prompt: Callable[[str], str] | None) -> None:
        """Record the exact UTF-8 sizes of the host's execute arguments."""
        self.attempt, self.recorded_system_prompt = attempt, recorded_system_prompt
        supplied = request.instructions is not None
        self.dispatch: dict[str, int | str] = {
            "attempt": number, "user_utf8_bytes": _utf8(request.prompt),
            "system_disposition": "supplied" if supplied else "absent" if supported else "unsupported",
            **({"system_utf8_bytes": _utf8(request.instructions)} if request.instructions is not None else {}),
            **({"stage_scope_id": stage_scope_id} if stage_scope_id is not None else {})}
        attempt.record_host_dispatch(self.dispatch)

    def observe(self, event: AgentEvent) -> AgentEvent:
        """Reconcile dispatch bytes with the effective system prompt, rewrite it, then observe."""
        if isinstance(event, RequestEvent) and event.system_prompt is not None:
            if self.dispatch["system_disposition"] != "unsupported":
                self.attempt.record_host_dispatch({**self.dispatch, "system_disposition": "supplied",
                                                   "system_utf8_bytes": _utf8(event.system_prompt)})
            if self.recorded_system_prompt is not None:
                event = replace(event, system_prompt=self.recorded_system_prompt(event.system_prompt))
        # The sole telemetry reducer runs before UI callbacks, supervision and budgets.
        self.attempt.observe(event)
        return event


@dataclass
class AttemptOutput:
    """One attempt's accumulated output; a failed attempt's partials never leak into the result."""
    committed: bool
    structured: bool
    parts: list[str] = field(default_factory=list)
    turn_bytes: int = 0
    overflow: bool = False
    completed: tuple[str, bool] = ("", False)
    result: object = None
    continuation: ContinuationToken | None = None
    native_output: bool = False
    kept: tuple[int, int, bool] = (0, 0, False)

    def absorb(self, event: AgentEvent, *, host_tools: bool) -> None:
        if isinstance(event, RequestEvent):
            # A host-tool or native submission is the only output; prose never becomes it.
            native = event.controls.native_schema is True and event.output_schema is not None
            self.native_output = host_tools or native
        elif isinstance(event, TextEvent) and not self.native_output:
            self._text(event.text)
        elif isinstance(event, TurnEndEvent) and self.structured:
            self.completed = "".join(self.parts), self.overflow
            self.parts, self.turn_bytes, self.overflow = [], 0, False
        elif isinstance(event, TurnEndEvent):
            if event.finish_reason == "error":  # a failed request's partial text is never output
                count, self.turn_bytes, self.overflow = self.kept
                del self.parts[count:]
            self.kept = len(self.parts), self.turn_bytes, self.overflow
        elif isinstance(event, ResultEvent):
            self.result, self.continuation = event.structured_output, event.continuation

    def _text(self, text: str) -> None:
        """A committed turn keeps at most 128 KiB of final text; an overflow is never salvaged."""
        size = _utf8(text) if self.committed else 0
        if self.turn_bytes + size > _COMMITTED_TURN_BYTES:
            self.overflow = True
        elif text or not self.committed:
            self.parts.append(text)
            self.turn_bytes += size

    def raw(self) -> tuple[str, bool]:
        """The final text and whether it overflowed: the open turn, else the last completed one."""
        if not self.structured or self.parts or self.overflow:
            return "".join(self.parts), self.overflow and self.structured
        return self.completed


def _salvageable(value: object, schema: JsonSchema) -> bool:
    """Full validity, or an object carrying every required key with a list in each required array slot.

    Nested records are validated downstream by the callers that accept salvage.
    """
    if validates_schema(value, schema):
        return True
    required, properties = schema.get("required"), schema.get("properties")
    slots = properties if isinstance(properties, dict) else {}
    return isinstance(value, dict) and isinstance(required, list) and all(
        key in value and (isinstance(value[key], list) or not _array_slot(slots.get(str(key)))) for key in required)


def _array_slot(prop: object) -> bool:
    return isinstance(prop, dict) and prop.get("type") == "array"


@dataclass(frozen=True)
class OutputPolicy:
    """The caller's validation policy: a staged (committed) dispatch admits only a complete valid root."""
    schema: JsonSchema
    validate: bool
    require_full_schema: bool
    staged: bool

    def usable(self, value: object, *, strict: bool) -> bool:
        return value is not None and (not self.validate or (
            validates_schema(value, self.schema) if strict else _salvageable(value, self.schema)))

    def select(self, raw: str, *, strict: bool) -> object:
        """The last text candidate the caller's own gate admits, strictly preferring full validity.

        A vacuous gate keeps largest-span extraction. The loose salvage scan runs only when
        nothing validates, so an incidental later object never displaces a fully valid answer.
        """
        if not self.validate:
            return extract_json(raw)
        selected = extract_json_by_schema(raw, schema=self.schema, accept=validates_schema,
                                          require_complete_root=self.staged)
        if selected.value is None and not (self.staged or strict):
            return extract_json_by_schema(raw, schema=self.schema, accept=_salvageable).value
        return selected.value


def resolve_output(structured_result: object, raw: str, policy: OutputPolicy | None, *, native_output: bool,
                   text_overflow: bool) -> Completed | InvalidStructuredOutput:
    """Resolve native authority or final text under the caller's policy (None: free text).

    Native submissions, overflowed text and staged native payloads are authoritative:
    their rejection forbids salvaging prose from the same invocation.
    """
    if policy is None:
        return Completed(raw)
    strict = policy.require_full_schema or native_output
    if policy.usable(structured_result, strict=strict):
        return Completed(structured_result)
    prose = not (native_output or text_overflow or not raw.strip() or (policy.staged and structured_result is not None))
    selected = policy.select(raw, strict=strict) if prose else None
    if (accepted := policy.usable(selected, strict=strict)) or not strict:
        return Completed(selected if accepted else raw)
    missing = structured_result is None and not raw.strip() and not text_overflow
    return InvalidStructuredOutput(raw, "missing_output" if missing else "malformed_output")
