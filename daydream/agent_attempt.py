"""The attempt ladder behind ``run_agent``: dispatch, event consumption, stops and retries.

Each attempt owns and closes its stream. A retry after a retryable provider failure
refunds that attempt's tool charges only once it dispatches; elapsed time is never
refunded. A deadline/tool/veto stop returns partial output with bounded cleanup; a
pre-dispatch or pre-backoff stop discards failed partials. Every stop, returned or
raised, is recorded once on the ledger with the last backend failure and the last
attempt's progress.
"""

from __future__ import annotations

import asyncio
import logging
import sys
from contextlib import nullcontext
from dataclasses import dataclass, field, replace
from typing import TYPE_CHECKING, Any, Literal

import anyio

from daydream import clock
from daydream.agent_output import AgentOutcome, Stopped, resolve_output
from daydream.agent_stream import (
    EventStreamScope,
    Observers,
    ToolSupervisorFailure,
    measure_dispatch,
    observed_failure,
)
from daydream.artifacts.session import artifact_session_active, assert_model_cwd_clean
from daydream.backends import (
    AgentEvent,
    AgentRequest,
    Backend,
    ContinuationToken,
    HostToolOutput,
    JsonOutput,
    RequestEvent,
    ResultEvent,
    TextEvent,
    TextOutput,
    ToolStartEvent,
    TurnEndEvent,
)
from daydream.backends.lifecycle import AttemptLifecycle, LifecycleCollector
from daydream.config import BUDGET_CLEANUP_GRACE_S
from daydream.observability.spans import attempt_scope
from daydream.outage_circuit import Closed, HalfOpen
from daydream.retry import classify_failure, plan_retry_delay, retry_hint
from daydream.review_budget import BudgetLedger, ReasonCode, StopRecord
from daydream.run_context import resolve_run_context
from daydream.shell_display import supervisor_shell_command
from daydream.trajectory import DaydreamPhase, get_current_recorder
from daydream.ui.stream import AgentDisplay

if TYPE_CHECKING:
    from collections.abc import Callable
    from pathlib import Path

    from rich.console import Console
    from rich.text import Text

    from daydream.host_tools import HostToolBinding
    from daydream.prompt_budget import PreparedSanctionedInputs

_logger = logging.getLogger(__name__)
_COMMITTED_TURN_BYTES = 128 * 1024
_WALL = ReasonCode.HOST_WALL_BUDGET_EXHAUSTION


@dataclass(frozen=True)
class Observation:
    """How one call is observed: its stage scope, progress callback and recorded system prompt."""

    stage_scope_id: str | None = None
    progress_callback: Callable[[Text], Any] | None = None
    recorded_system_prompt: Callable[[str], str] | None = None


@dataclass(frozen=True)
class Call:
    """One logical invocation's fixed inputs; ``request`` is the template every attempt renews."""

    backend: Backend
    cwd: Path
    request: AgentRequest
    phase: DaydreamPhase
    budget: BudgetLedger
    require_full_schema: bool
    sanctioned_inputs: PreparedSanctionedInputs | None
    observation: Observation

    @property
    def host_tools(self) -> HostToolBinding | None:
        output = self.request.output
        return output.binding if isinstance(output, HostToolOutput) else None

    @property
    def committed(self) -> bool:
        return self.request.instructions is not None

    @property
    def instructions_served(self) -> bool:
        """Host-tool adapters serve committed-review instructions as the system prompt."""
        return self.host_tools is not None or self.backend.capabilities.review_instructions

    def close_authority(self) -> None:
        if self.host_tools is not None:
            self.host_tools.close_authority()


@dataclass
class _Output:
    """One attempt's accumulated output; a failed attempt's partials never leak into the result."""

    committed: bool
    structured: bool
    parts: list[str] = field(default_factory=list)
    turn_bytes: int = 0
    overflow: bool = False
    completed_text: str | None = None
    completed_overflow: bool = False
    result: Any = None
    continuation: ContinuationToken | None = None
    native_output: bool = False

    def absorb(self, event: AgentEvent, call: Call) -> None:
        if isinstance(event, RequestEvent):
            # A host-tool or native submission is the only output; prose never becomes it.
            self.native_output = call.host_tools is not None or (
                event.controls.native_schema is True and event.output_schema is not None)
        elif isinstance(event, TextEvent) and not self.native_output:
            self._text(event.text)
        elif isinstance(event, TurnEndEvent) and self.structured:
            self.completed_text, self.completed_overflow = "".join(self.parts), self.overflow
            self.parts, self.turn_bytes, self.overflow = [], 0, False
        elif isinstance(event, ResultEvent):
            self.result, self.continuation = event.structured_output, event.continuation

    def _text(self, text: str) -> None:
        # A committed turn keeps at most 128 KiB of final text; an overflow is never salvaged.
        size = len(text.encode()) if self.committed else 0
        if self.turn_bytes + size > _COMMITTED_TURN_BYTES:
            self.overflow = True
        elif text or not self.committed:
            self.parts.append(text)
            self.turn_bytes += size

    def raw(self) -> tuple[str, bool]:
        """The final text and whether it overflowed: the open turn, else the last completed one."""
        if not self.structured or self.parts or self.overflow:
            return "".join(self.parts), self.overflow and self.structured
        return self.completed_text or "", self.completed_overflow


type _Recovery = Literal["retry", "stop", "raise"]


class AttemptLadder:
    """Run one call's attempts under its ledger and resolve the outcome."""

    def __init__(self, call: Call, console: Console) -> None:
        self.call, self.console = call, console
        self.context = resolve_run_context()
        self.policy = call.backend.capabilities.retry
        self.pending_refund = self.refund_point = 0
        self.last_error: BaseException | None = None
        self.lifecycle: LifecycleCollector | None = None
        self.retry_class: str | None = None
        self.stop: StopRecord | None = None
        self.output = self._fresh()

    def _fresh(self) -> _Output:
        return _Output(self.call.committed, not isinstance(self.call.request.output, TextOutput))

    def progress(self) -> AttemptLifecycle | None:
        return self.lifecycle.snapshot() if self.lifecycle is not None else None

    async def run(self) -> AgentOutcome:
        budget, code = self.call.budget, None
        for attempt in range(self.policy.attempts + 1):
            self.output, self.stop, budget.stopped = self._fresh(), None, None
            remaining = budget.remaining_tool_calls
            remaining = None if remaining is None else remaining + self.pending_refund
            # Never dispatch once the deadline is spent or the remaining calls cannot fit minimum work.
            code = (_WALL if budget.expired() else ReasonCode.HOST_TOOL_BUDGET_EXHAUSTION
                    if remaining is not None and remaining < budget.start_floor else None)
            if code is not None:
                self.call.close_authority()
                break
            retry, code = await self._run_attempt(attempt, remaining)
            if not retry:
                break
        if code is not None and self.stop is None:  # a stop before any attempt dispatched
            self.stop = budget.stop(code, error=self.last_error, progress=self.progress())
        return self._outcome()

    async def _run_attempt(self, attempt: int, remaining: int | None) -> tuple[bool, ReasonCode | None]:
        """One attempt and its recovery: whether to retry, and the stop that ends the ladder."""
        display = AgentDisplay(self.console, self.context.policy, self.call.observation.progress_callback,
                               structured=self.output.structured)
        try:
            code = await self._attempt(attempt, remaining, display)
        except ToolSupervisorFailure:
            raise
        except Exception as exc:
            recovery = await self._recover(exc, attempt, display)
            if recovery == "raise":
                raise
            if recovery == "retry":
                return True, None
            self.output = self._fresh()
            return False, _WALL
        finally:
            self._finish(display)
        if code is None:
            self.context.outage_circuit.record_success()
        return False, code

    def _finish(self, display: AgentDisplay) -> None:
        """Record a failure or cancellation that ends the ladder as its stop, unless one was recorded first."""
        primary, budget = sys.exception(), self.call.budget
        if isinstance(primary, asyncio.CancelledError) and budget.stopped is None:
            budget.stop(ReasonCode.INTERRUPTION, error=self.last_error, progress=self.progress())
        elif isinstance(primary, Exception) and budget.stopped is None:
            budget.fail(observed_failure(primary, self.call.host_tools), progress=self.progress())
        try:
            display.finish()
        except Exception as exc:
            if primary is None:
                raise
            primary.add_note(f"Log text unavailable ({type(exc).__name__[:64]})")

    def _request(self, attempt: int, remaining: int | None) -> AgentRequest:
        call = self.call
        prompt, instructions = call.request.prompt, call.request.instructions if call.instructions_served else None
        if call.committed and attempt > 0:
            update = ("\n\nRetry dispatch-time snapshot (supersedes the earlier invocation allocation): "
                      f"current invocation allocation: {remaining} tool calls. Failed-attempt calls were refunded, "
                      "elapsed time was not; future-stage reserves remain excluded.")
            prompt += update
            instructions = instructions and instructions + update
            if call.host_tools is not None and call.host_tools.retry_context is not None:
                prompt += call.host_tools.retry_context()
        return replace(call.request, prompt=prompt, instructions=instructions, deadline=call.budget.deadline,
                       tool_call_budget=remaining)

    def _dispatch(self, attempt: int, remaining: int | None) -> AgentRequest | None:
        """Check the workspace and deadline, then refund retried calls and open the attempt."""
        call, budget = self.call, self.call.budget
        if artifact_session_active():
            assert_model_cwd_clean(call.cwd)
        if call.sanctioned_inputs is not None:
            call.sanctioned_inputs.revalidate(call.backend, call.cwd, call.request.read_only)
        dispatched = clock.monotonic()
        if budget.deadline is not None and dispatched >= budget.deadline:
            call.close_authority()
            return None
        # The retry is a fresh conversation, so it regains the failed attempts' calls.
        budget.refund(budget.charged - self.pending_refund)
        self.pending_refund = 0
        self.refund_point = budget.dispatch()
        self.lifecycle = LifecycleCollector(attempt=attempt + 1, started_at=dispatched)
        return self._request(attempt, remaining)

    async def _attempt(self, attempt: int, remaining: int | None, display: AgentDisplay) -> ReasonCode | None:
        call = self.call
        request = self._dispatch(attempt, remaining)
        if request is None or self.lifecycle is None:
            return _WALL
        events = call.backend.execute(call.cwd, request)
        recorder = get_current_recorder()
        dispatch = measure_dispatch(request, supported=call.instructions_served, attempt=attempt + 1,
                                     stage_scope_id=call.observation.stage_scope_id, console=self.console)
        async with (attempt_scope(attempt + 1) as observed,
                    recorder.invocation(phase=call.phase) if recorder is not None else nullcontext(None) as inv):
            observers = Observers(observed, inv, dispatch, call.observation.recorded_system_prompt)
            async with EventStreamScope(events, self.lifecycle, observers.lifecycle, call.host_tools) as scope:
                if inv is not None:
                    inv.observe_backend_lifecycle(self.lifecycle)
                    if self.retry_class is not None:
                        inv.record_retry(self.retry_class)
                    inv.observe_user_step(prompt=request.prompt)
                # The deadline is read per event and backstopped in real time.
                with anyio.move_on_after(call.budget.remaining_s()) as wall:
                    code = await self._consume(scope, observers, display) or scope.ledger_stop
                    await display.flush()
                code = code or (_WALL if wall.cancelled_caught else None)
                if code is not None:
                    await self._abort(code, scope, observers, display)
        return code

    async def _consume(self, scope: EventStreamScope, observers: Observers,
                       display: AgentDisplay) -> ReasonCode | None:
        call, budget = self.call, self.call.budget
        async for native in scope.events():
            # Host tools charge the ledger at admission, before the native start is emitted.
            over_limit = isinstance(native, ToolStartEvent) and call.host_tools is None and not budget.charge()
            event = observers.observe(native)
            if (code := self._admit(event, over_limit=over_limit)) is not None:
                return code
            await display.observe(event)
        return None

    def _admit(self, event: AgentEvent, *, over_limit: bool) -> ReasonCode | None:
        """Absorb one observed event, or the stop it causes."""
        # After expiry, received native starts are still supervised and charged; nothing else is admitted.
        expired, start = self.call.budget.expired(), isinstance(event, ToolStartEvent)
        if expired and not (self.output.native_output and start):
            return _WALL
        self.output.absorb(event, self.call)
        if not isinstance(event, ToolStartEvent):
            return None
        return self._supervise(event) or (_WALL if expired else None) or (
            ReasonCode.HOST_TOOL_BUDGET_EXHAUSTION if over_limit else None)

    def _supervise(self, event: ToolStartEvent) -> ReasonCode | None:
        supervisor = self.context.hooks.tool_supervisor
        if supervisor is None:
            return None
        arguments = event.input
        command = arguments.get("command") if event.name == "shell" else None
        if isinstance(command, str):
            # The strip-only entry point keeps start-anchored deny patterns meaningful.
            arguments = {**arguments, "command": supervisor_shell_command(command)}
        try:
            decision = supervisor(event.name, arguments, self.call.phase)
        except Exception as exc:
            raise ToolSupervisorFailure(exc) from exc
        if not decision.veto:
            return None
        recorder = get_current_recorder()
        if recorder is not None:
            recorder.emit_tool_veto(event.name, decision.reason, phase=self.call.phase)
        return ReasonCode.POLICY_VETO

    async def _abort(self, code: ReasonCode, scope: EventStreamScope, observers: Observers,
                     display: AgentDisplay) -> None:
        """Describe the stop when observed, then close within a shielded grace that keeps the partial result."""
        self.stop = self.call.budget.stop(code, error=self.last_error, progress=self.progress())
        self.call.close_authority()
        observers.observed.abort(code)
        with anyio.move_on_after(BUDGET_CLEANUP_GRACE_S, shield=True) as cleanup:
            # Stamp the turn before aclose(): a hung subprocess can block the close until the grace fires.
            if observers.inv is not None:
                observers.inv.mark_aborted(code)
                observers.inv.observe(TurnEndEvent())
            await scope.aclose()
        if cleanup.cancel_called:
            _logger.warning("post-expiry cleanup exceeded its %ss grace; continuing with the captured partial result",
                            BUDGET_CLEANUP_GRACE_S)
        await display.aborted(code)

    def _retry_cap(self, exc: Exception) -> int:
        host = self.call.host_tools
        if host is not None and (host.possibly_accepted or host.fatal_error is not None):
            return 0  # a terminal host failure, or a callback that may have installed state, is never replayed
        return min(self.policy.attempts, getattr(exc, "max_retries", self.policy.attempts))

    async def _recover(self, exc: Exception, attempt: int, display: AgentDisplay) -> _Recovery:
        """Retry, stop on the spent deadline, or raise; a permanent class wins over a transient message."""
        await display.flush()
        budget, circuit = self.call.budget, self.context.outage_circuit
        self.last_error = observed_failure(exc, self.call.host_tools)
        decision, cap = classify_failure(exc), self._retry_cap(exc)
        # A completed turn that only lacks its output is the provider answering, not an outage.
        completed = getattr(exc, "reason_code", None) == "missing_output"
        if completed:
            circuit.record_success()
        if not decision.retries_allowed or attempt >= cap:
            return "stop" if decision.retries_allowed and cap > 0 and budget.expired() else "raise"
        if budget.expired():
            return "stop"
        if not await self._backoff(exc, attempt, cap=cap, completed=completed, display=display):
            return "raise"
        self.pending_refund += budget.charged - self.refund_point
        self.retry_class = decision.failure_class.value
        return "retry"

    async def _backoff(self, exc: Exception, attempt: int, *, cap: int, completed: bool,
                       display: AgentDisplay) -> bool:
        """Pass the outage circuit, wait the planned delay, and pass it again; False re-raises."""
        budget, circuit = self.call.budget, self.context.outage_circuit
        admission = circuit.admit_retry(clock.monotonic())
        opened_here = not (completed or (admission.allowed and isinstance(admission.state, HalfOpen))) and (
            circuit.record_failure(clock.monotonic()))
        if not admission.allowed:
            return False
        hint = retry_hint(exc)
        delay = plan_retry_delay(self.policy, attempt=attempt, deadline_remaining_s=budget.remaining_s(), hint=hint)
        if delay is None:
            budget.stop(_WALL, error=self.last_error, progress=self.progress())
            return False
        note = " (server-advertised wait)" if hint is not None else ""
        await display.retry(f"Backend error ({type(exc).__name__}), retrying attempt {attempt + 2}/{cap + 1} "
                            f"after {delay:.1f}s{note}...")
        display.discard()
        await anyio.sleep(delay)
        # A sibling may have opened the circuit during backoff; a granted half-open probe is not consumed twice.
        return opened_here or not isinstance(admission.state, Closed) or circuit.admit_retry(clock.monotonic()).allowed

    def _outcome(self) -> AgentOutcome:
        output, call = self.output, self.call
        raw, overflow = output.raw()
        structured = None if output.native_output and self.stop is not None else output.result
        mode = call.request.output
        resolved = resolve_output(
            structured, raw, native_output=output.native_output, text_overflow=overflow,
            output_schema=None if isinstance(mode, TextOutput) else mode.schema,
            validate_structured_output=not isinstance(mode, JsonOutput) or mode.validate,
            require_full_schema=call.require_full_schema, staged=call.committed)
        if self.stop is not None:
            return Stopped(self.stop, resolved.output, output.continuation)
        return replace(resolved, continuation=output.continuation)

