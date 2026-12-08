"""One attempt's event stream ownership and observation for ``run_agent``.

The stream scope closes its invocation once within a shielded grace and freezes
lifecycle evidence without an await, so cancellation cannot drop it. Observers see
every event before presentation, supervision and budgets can interrupt handling.
"""

from __future__ import annotations

from dataclasses import replace
from typing import TYPE_CHECKING, Any

import anyio

from daydream.backends import AgentEvent, AgentEventStream, AgentRequest, RequestEvent
from daydream.config import BUDGET_CLEANUP_GRACE_S
from daydream.diagnostics import exception_text
from daydream.retry import FailureClass
from daydream.review_budget import BUDGET_REASON_CODES, ReasonCode, reason_for_exception
from daydream.ui.console import print_warning

if TYPE_CHECKING:
    from collections.abc import AsyncIterator, Callable
    from types import TracebackType

    from rich.console import Console

    from daydream.backends.lifecycle import AttemptLifecycle, LifecycleCollector
    from daydream.host_tools import HostToolBinding


class ToolSupervisorFailure(Exception):
    """Keeps supervisor failures out of backend retries: a veto is permanent."""

    failure_class = FailureClass.TOOL_POLICY

    def __init__(self, original: Exception) -> None:
        self.original = original
        super().__init__(exception_text(original) or "")

    @property
    def subtype(self) -> str:
        """The original error's type name for trajectory recording."""
        return type(self.original).__name__


def observed_failure(exc: BaseException, host_tools: HostToolBinding | None) -> BaseException:
    """The binding's fatal error when it caused ``exc``: the failure the host observed, not its wrapper."""
    fatal = host_tools.fatal_error if host_tools is not None else None
    return fatal if fatal is not None and fatal in (exc, exc.__cause__) else exc


class EventStreamScope:
    """Idempotent owner for one backend invocation's event stream and its lifecycle evidence."""

    def __init__(self, event_iter: AgentEventStream, lifecycle: LifecycleCollector,
                 record_lifecycle: Callable[[AttemptLifecycle], None], host_tools: HostToolBinding | None) -> None:
        self.event_iter = event_iter
        self._closed = False
        self._lifecycle = lifecycle
        self._record_lifecycle = record_lifecycle
        self._host_tools = host_tools
        self.ledger_stop: ReasonCode | None = None

    async def __aenter__(self) -> EventStreamScope:
        self._token = self._lifecycle.bind()
        return self

    async def __aexit__(self, _type: type[BaseException] | None, exc: BaseException | None,
                        _traceback: TracebackType | None) -> None:
        if self._host_tools is not None and (
                isinstance(exc, ToolSupervisorFailure) or (exc is not None and not isinstance(exc, Exception))):
            self._host_tools.close_authority()
        try:
            await self.aclose()
        finally:
            # No await between freezing and handing evidence on: cancellation cannot drop it.
            try:
                snapshot = self._lifecycle.finalize()
                if snapshot is not None:
                    self._record_lifecycle(snapshot)
            finally:
                self._lifecycle.reset(self._token)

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
                failure = observed_failure(exc, self._host_tools)
                code = reason_for_exception(failure)
                if code not in BUDGET_REASON_CODES or not getattr(failure, "preacceptance", True):
                    raise
                self.ledger_stop = code
                return
            yield event

    async def aclose(self) -> None:
        """Close the invocation once without masking its outcome."""
        if self._closed:
            return
        self._closed = True
        if self._host_tools is not None:
            self._host_tools.close_attempt()
        try:
            with anyio.move_on_after(BUDGET_CLEANUP_GRACE_S, shield=True) as scope:
                await self.event_iter.aclose()
            if scope.cancel_called:
                self._lifecycle.expiry("cleanup")
        except Exception:  # noqa: BLE001 - cleanup must not mask the invocation outcome
            pass


def measure_dispatch(request: AgentRequest, *, supported: bool, attempt: int,
                      stage_scope_id: str | None, console: Console) -> dict[str, int | str] | None:
    """Exact UTF-8 sizes of the host's execute arguments, or a warning and None: measuring never interrupts work."""
    instructions = request.instructions
    try:
        measured: dict[str, int | str] = {
            "attempt": attempt, "user_utf8_bytes": len(request.prompt.encode("utf-8")),
            "system_disposition": "supplied" if instructions is not None else "absent" if supported else "unsupported",
        }
        if instructions is not None:
            measured["system_utf8_bytes"] = len(instructions.encode("utf-8"))
    except UnicodeError as exc:
        print_warning(console, f"Host dispatch measurement failed: {type(exc).__name__}")
        return None
    if stage_scope_id is not None:
        measured["stage_scope_id"] = stage_scope_id
    return measured


class Observers:
    """One attempt's trace scope and optional recorder invocation, fed the same events."""

    def __init__(self, observed: Any, inv: Any, dispatch: dict[str, int | str] | None,  # noqa: ANN401 - scope objects
                 recorded_system_prompt: Callable[[str], str] | None) -> None:
        self.observed, self.inv, self._dispatch = observed, inv, dispatch
        self._recorded_system_prompt = recorded_system_prompt
        if dispatch is not None:
            self.record_dispatch(dispatch)

    def record_dispatch(self, dispatch: dict[str, int | str]) -> None:
        self.observed.record_host_dispatch(dispatch)
        if self.inv is not None:
            self.inv.record_host_dispatch(dispatch)

    def observe(self, event: AgentEvent) -> AgentEvent:
        """Reconcile dispatch bytes with the effective system prompt, redact it, then observe."""
        if isinstance(event, RequestEvent) and event.system_prompt is not None:
            if self._dispatch is not None and self._dispatch["system_disposition"] != "unsupported":
                self.record_dispatch({**self._dispatch, "system_disposition": "supplied",
                                      "system_utf8_bytes": len(event.system_prompt.encode("utf-8", "surrogatepass"))})
            if self._recorded_system_prompt is not None:
                event = replace(event, system_prompt=self._recorded_system_prompt(event.system_prompt))
        # The sole telemetry observers run before UI callbacks, supervision and budgets.
        self.observed.observe(event)
        if self.inv is not None:
            self.inv.observe(event)
        return event

    def lifecycle(self, snapshot: AttemptLifecycle) -> None:
        if self.inv is not None:
            self.inv.record_backend_lifecycle(snapshot)
        self.observed.record_backend_lifecycle(snapshot)
