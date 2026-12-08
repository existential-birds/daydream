"""One attempt's event stream ownership and observation for ``run_agent``.

The stream scope closes its invocation once within a shielded grace and freezes
lifecycle evidence without an await, so cancellation cannot drop it. Observers see
every event before presentation, supervision and budgets can interrupt handling.
"""

from __future__ import annotations

import contextlib
from dataclasses import replace
from typing import TYPE_CHECKING

import anyio

from daydream.backends import AgentEvent, AgentEventStream, AgentRequest, RequestEvent
from daydream.config import BUDGET_CLEANUP_GRACE_S
from daydream.diagnostics import exception_text
from daydream.redaction import redact_text
from daydream.retry import FailureClass
from daydream.review_budget import BUDGET_REASON_CODES, ReasonCode, reason_for_exception

if TYPE_CHECKING:
    from collections.abc import AsyncIterator, Callable
    from types import TracebackType

    from daydream.backends.lifecycle import LifecycleCollector
    from daydream.evidence.accumulator import AttemptAccumulator
    from daydream.host_tools import HostToolBinding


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
