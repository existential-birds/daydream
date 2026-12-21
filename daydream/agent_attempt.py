"""The attempt ladder behind ``run_agent``: dispatch, event consumption, stops and retries.

Each attempt owns and closes its stream. A retry after a retryable provider failure
refunds that attempt's tool charges only once it dispatches, and its backoff wait is
credited back to the ledger tree; running time is never refunded. A deadline/tool/veto
stop returns partial output with bounded cleanup; a pre-dispatch or pre-backoff stop
discards failed partials. Every stop, returned or raised, is recorded once on the ledger
with the last backend failure and the last attempt's progress.
"""

from __future__ import annotations

import asyncio
import logging
import sys
from contextlib import suppress
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, Literal

import anyio

from daydream import clock
from daydream.agent_stream import (
    AgentOutcome,
    AttemptOutput,
    EventStreamScope,
    Observers,
    OutputPolicy,
    Stopped,
    ToolSupervisorFailure,
    observed_failure,
    resolve_output,
)
from daydream.artifacts.session import artifact_session_active, assert_model_cwd_clean
from daydream.backends import (
    AgentEvent,
    AgentRequest,
    Backend,
    JsonOutput,
    TextOutput,
    ToolStartEvent,
    TurnEndEvent,
)
from daydream.backends.driver import LifecycleCollector
from daydream.backends.policy import display_shell_command
from daydream.config import BUDGET_CLEANUP_GRACE_S
from daydream.evidence.accumulator import accumulate
from daydream.evidence.lifecycle import TRACE_EVENT
from daydream.evidence.recorder import get_current_recorder
from daydream.observability.spans import attempt_scope
from daydream.redaction_filters import HOST_TOKEN_FRAMING_PREFIX
from daydream.retry import Closed, FailureClass, HalfOpen, RetryDecision, classify_failure, plan_retry_delay, retry_hint
from daydream.review_budget import BudgetLedger, ReasonCode, StopRecord
from daydream.run_context import bind_attempt_phase, resolve_run_context
from daydream.ui.stream import AgentDisplay

if TYPE_CHECKING:
    from collections.abc import Callable
    from pathlib import Path

    from rich.console import Console
    from rich.text import Text

    from daydream.evidence.models import DaydreamPhase
    from daydream.host_tools import HostToolBinding
    from daydream.prompt_budget import PreparedSanctionedInputs
    from daydream.retry import RetrySuppression

_logger = logging.getLogger(__name__)
_WALL = ReasonCode.HOST_WALL_BUDGET_EXHAUSTION


def serves_instructions(backend: Backend, host_tools: HostToolBinding | None) -> bool:
    """Host-tool adapters and instruction-capable backends serve committed-review instructions as system text."""
    return host_tools is not None or backend.capabilities.review_instructions


def host_token(instructions: str | None) -> str | None:
    """Extract the trailing host framing token from standing instructions, if present."""
    if not instructions:
        return None
    _, sep, tail = instructions.rpartition(f"\n{HOST_TOKEN_FRAMING_PREFIX}")
    token = tail.strip()
    return token if sep and token and "\n" not in tail.rstrip("\n") else None


def _host_retry_suppression(host: HostToolBinding | None) -> RetrySuppression | None:
    if host is None:
        return None
    if host.possibly_accepted:
        return "possibly_accepted"
    return "fatal_error" if host.fatal_error is not None else None


def _retry_suffix(call: Call, remaining: int | None) -> str:
    """Host-token-framed retry allocation note plus earlier admitted work, for a retried committed dispatch."""
    suffix = ""
    if remaining is not None:
        prefix = f"{token} " if (token := host_token(call.request.instructions)) else ""
        if call.budget.pooled:
            suffix += (f"\n\n{prefix}Retry dispatch-time snapshot (supersedes the earlier snapshot): "
                       f"current spendable balance: {remaining} tool calls (shared pool across sibling assignments). "
                       "Failed-attempt calls were refunded, its running time was not; future-stage reserves and "
                       "sibling minimums remain excluded.")
        else:
            suffix += (f"\n\n{prefix}Retry dispatch-time snapshot (supersedes the earlier invocation allocation): "
                       f"current invocation allocation: {remaining} tool calls. Failed-attempt calls were refunded, "
                       "its running time was not; future-stage reserves remain excluded.")
    if call.host_tools is not None and call.host_tools.retry_context is not None:
        suffix += call.host_tools.retry_context()
    return suffix


@dataclass(frozen=True)
class Observation:
    """How one call is observed: its stage scope, progress callback and recorded system prompt."""
    stage_scope_id: str | None = None
    progress_callback: Callable[[Text], object] | None = None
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
        return self.request.host_tools

    @property
    def committed(self) -> bool:
        return self.request.instructions is not None

    @property
    def instructions_served(self) -> bool:
        """Host-tool adapters serve committed-review instructions as the system prompt."""
        return serves_instructions(self.backend, self.host_tools)

    def close_authority(self) -> None:
        if self.host_tools is not None:
            self.host_tools.close_authority()


class AttemptLadder:
    """Run one call's attempts under its ledger and resolve the outcome."""

    def __init__(self, call: Call, console: Console) -> None:
        self.call, self.console = call, console
        self.context = resolve_run_context()
        self.policy = call.backend.capabilities.retry
        self.pending_refund = self.refund_point = 0
        self.last_error: BaseException | None = None
        self.lifecycle = LifecycleCollector(attempt=0, started_at=0.0)  # inactive until the first dispatch
        self.retry_class: str | None = None
        self.retry_suppressed: RetrySuppression | None = None
        self.stop: StopRecord | None = None
        self.output = self._fresh()

    def _fresh(self) -> AttemptOutput:
        return AttemptOutput(self.call.committed, not isinstance(self.call.request.output, TextOutput))

    def _record_stop(self, code: ReasonCode) -> StopRecord:
        return self.call.budget.stop(code, error=self.last_error, progress=self.lifecycle.snapshot(),
                                     retry_suppressed=self.retry_suppressed)

    async def run(self) -> AgentOutcome:
        budget, code = self.call.budget, None
        for attempt in range(self.policy.attempts + 1):
            self.output, self.stop, budget.stopped = self._fresh(), None, None
            self.retry_suppressed = None
            remaining = budget.remaining_after_refund(self.pending_refund)
            if (code := self._refusal(remaining)) is not None:
                break
            with bind_attempt_phase(self.call.phase):
                retry, code = await self._run_attempt(attempt)
            if not retry:
                break
        if code is not None and self.stop is None:  # a stop before any attempt dispatched
            self.stop = self._record_stop(code)
        return self._outcome()

    def _refusal(self, avail: int | None) -> ReasonCode | None:
        """Never dispatch once the deadline is spent or the remaining calls cannot fit minimum work."""
        budget = self.call.budget
        if (code := budget.refusal_code(avail=avail, start_floor=budget.start_floor)) is not None:
            self.call.close_authority()
        return code

    async def _run_attempt(self, attempt: int) -> tuple[bool, ReasonCode | None]:
        """One attempt and its recovery: whether to retry, and the stop that ends the ladder."""
        display = AgentDisplay(self.console, self.context.policy, self.call.observation.progress_callback,
                               structured=self.output.structured)
        try:
            code = await self._attempt(attempt, display)
        except ToolSupervisorFailure:
            raise
        except Exception as exc:
            recovery = await self._recover(exc, attempt, display)
            if recovery == "raise":
                raise
            if recovery == "stop":
                self.output = self._fresh()
            return recovery == "retry", None if recovery == "retry" else _WALL
        finally:
            self._finish(display)
        if code is None:
            self.context.outage_circuit.record_success()
        return False, code

    def _finish(self, display: AgentDisplay) -> None:
        """Record a failure or cancellation that ends the ladder as its stop, unless one was recorded first."""
        primary, budget = sys.exception(), self.call.budget
        if isinstance(primary, asyncio.CancelledError) and budget.stopped is None:
            self._record_stop(ReasonCode.INTERRUPTION)
        elif isinstance(primary, Exception) and budget.stopped is None:
            budget.fail(observed_failure(primary, self.call.host_tools), progress=self.lifecycle.snapshot(),
                        retry_suppressed=self.retry_suppressed)
        try:
            display.finish()
        except Exception as exc:
            if primary is None:
                raise
            primary.add_note(f"Log text unavailable ({type(exc).__name__[:64]})")

    def _dispatch(self, attempt: int) -> AgentRequest | None:
        """Check the workspace and deadline, refund retried calls, and renew the request for this attempt."""
        call, budget = self.call, self.call.budget
        if artifact_session_active():
            assert_model_cwd_clean(call.cwd)
        if call.sanctioned_inputs is not None:
            call.sanctioned_inputs.revalidate(call.backend, call.cwd, read_only=call.request.read_only)
        dispatched = clock.monotonic()
        if budget.deadline is not None and dispatched >= budget.deadline:
            call.close_authority()
            return None
        # The retry is a fresh conversation, so it regains the failed attempts' calls.
        budget.refund(budget.charged - self.pending_refund)
        self.pending_refund, self.refund_point = 0, budget.dispatch()
        remaining = budget.remaining_tool_calls
        self.lifecycle = LifecycleCollector(attempt=attempt + 1, started_at=dispatched)
        prompt, instructions = call.request.prompt, call.request.instructions if call.instructions_served else None
        if call.committed and attempt > 0:
            prompt += _retry_suffix(call, remaining)
        return replace(call.request, prompt=prompt, instructions=instructions, deadline=budget.deadline,
                       tool_call_budget=remaining)

    async def _attempt(self, attempt: int, display: AgentDisplay) -> ReasonCode | None:
        call = self.call
        request = self._dispatch(attempt)
        if request is None:
            return _WALL
        events = call.backend.execute(call.cwd, request)
        async with (attempt_scope(attempt + 1) as sink,
                    accumulate(get_current_recorder(), call.phase, sink) as accumulated):
            observers = Observers(accumulated, request, supported=call.instructions_served, number=attempt + 1,
                                  stage_scope_id=call.observation.stage_scope_id,
                                  recorded_system_prompt=call.observation.recorded_system_prompt)
            async with EventStreamScope(events, self.lifecycle, accumulated, call.host_tools) as scope:
                if self.retry_class is not None:
                    accumulated.record_retry(self.retry_class)
                accumulated.observe_user_step(request.prompt)
                # The deadline is read per event and backstopped in real time.
                code: ReasonCode | None = None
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
        self.output.absorb(event, host_tools=self.call.host_tools is not None)
        if not isinstance(event, ToolStartEvent):
            return None
        return self._supervise(event) or (_WALL if expired else None) or (
            ReasonCode.HOST_TOOL_BUDGET_EXHAUSTION if over_limit else None)

    def _supervise(self, event: ToolStartEvent) -> ReasonCode | None:
        supervisor = self.context.hooks.tool_supervisor
        if supervisor is None:
            return None
        arguments, command = event.input, event.input.get("command") if event.name == "shell" else None
        if isinstance(command, str):
            # The strip-only entry point keeps start-anchored deny patterns meaningful.
            arguments = {**arguments, "command": display_shell_command(command)}
        try:
            decision = supervisor(event.name, arguments, self.call.phase)
        except Exception as exc:
            raise ToolSupervisorFailure(exc) from exc
        if not decision.veto:
            return None
        if (recorder := get_current_recorder()) is not None:
            recorder.emit_phase_event(self.call.phase, "tool_veto",
                                      metadata={"tool_name": event.name, "reason": decision.reason})
        return ReasonCode.POLICY_VETO

    async def _abort(self, code: ReasonCode, scope: EventStreamScope, observers: Observers,
                     display: AgentDisplay) -> None:
        """Describe the stop when observed, then close within a shielded grace that keeps the partial result."""
        self.call.close_authority()
        # Stamp the turn before aclose(): a hung subprocess can block the close until the grace fires.
        observers.attempt.abort(code)
        observers.attempt.observe(TurnEndEvent())
        with anyio.move_on_after(BUDGET_CLEANUP_GRACE_S, shield=True) as cleanup:
            await scope.aclose()
        if cleanup.cancel_called:
            _logger.warning("post-expiry cleanup exceeded its %ss grace; continuing with the captured partial result",
                            BUDGET_CLEANUP_GRACE_S)
        # Cleanup may record expiry and final observations; freeze them before describing the stop.
        self.lifecycle.finalize()
        self.stop = self._record_stop(code)
        await display.aborted(code)

    def _effective_cap(self, exc: Exception, decision: RetryDecision, attempt: int, *, missing_output: bool) -> int:
        host, circuit = self.call.host_tools, self.context.outage_circuit
        # A terminal host failure, or a callback that may have installed state, is never replayed.
        normal_cap = min(self.policy.attempts, getattr(exc, "max_retries", self.policy.attempts))
        host_suppression = _host_retry_suppression(host)
        cap = 0 if host_suppression is not None else normal_cap
        if host_suppression is not None and decision.retries_allowed and attempt < normal_cap:
            self.retry_suppressed = host_suppression
        if missing_output:
            # A completed turn that only lacks its output is the provider answering, not an outage.
            circuit.record_success()
            if host is not None and not host.retry_unsubmitted:
                cap = 0
        return cap

    async def _recover(self, exc: Exception, attempt: int,
                       display: AgentDisplay) -> Literal["retry", "stop", "raise"]:
        """Retry, stop on the spent deadline, or raise; a permanent class wins over a transient message."""
        await display.flush()
        self.last_error = observed_failure(exc, self.call.host_tools)
        decision = classify_failure(exc)
        missing_output = decision.failure_class is FailureClass.MISSING_OUTPUT
        cap = self._effective_cap(exc, decision, attempt, missing_output=missing_output)
        if decision.retries_allowed and cap > 0 and self.call.budget.expired():
            return "stop"
        if not decision.retries_allowed or attempt >= cap:
            return "raise"
        if missing_output:
            await display.retry(f"Backend turn unsubmitted ({type(exc).__name__}), "
                                f"retrying attempt {attempt + 2}/{cap + 1} with 0.0s backoff...")
            display.discard()
        elif not await self._backoff(exc, attempt, cap, display,
                                     metered=decision.failure_class is FailureClass.RATE_LIMIT):
            return "raise"
        self.pending_refund += self.call.budget.charged - self.refund_point
        self.retry_class = decision.failure_class.value
        return "retry"

    def _record_retry_backoff(self, attempt: int, delay: float, exc: Exception) -> None:
        """Record the planned retry wait as bounded local evidence and an active-span event."""
        delay_s = round(delay, 3)
        metadata = {"delay_s": delay_s, "attempt": attempt + 1,
                    "failure_class": classify_failure(exc).failure_class.value}
        if (recorder := get_current_recorder()) is not None:
            with suppress(Exception):  # recording never interrupts retry recovery
                recorder.emit_phase_event(self.call.phase, "retry_backoff", scope_id=recorder.next_id("event"),
                                          metadata=metadata)
        if (record := TRACE_EVENT.get()) is not None:
            with suppress(Exception):  # recording never interrupts retry recovery
                record("daydream.retry.backoff", {f"daydream.retry.{key}": value for key, value in metadata.items()})

    async def _backoff(self, exc: Exception, attempt: int, cap: int, display: AgentDisplay, *, metered: bool) -> bool:
        """Pass the outage circuit, wait the planned delay, and pass it again; False re-raises.

        A ``metered`` failure is a rate limit: the provider answering, not an outage. It only waits, neither
        counted by the circuit nor refused by it.
        """
        budget, circuit = self.call.budget, self.context.outage_circuit
        allowed, state = (True, None) if metered else circuit.admit_retry(clock.monotonic())
        opened_here = (not metered and not (allowed and isinstance(state, HalfOpen))
                       and circuit.record_failure(clock.monotonic()))
        if not allowed:
            self.retry_suppressed = "outage_circuit"
            return False
        hint = retry_hint(exc)
        delay = plan_retry_delay(self.policy, attempt=attempt, deadline_remaining_s=budget.remaining_s(), hint=hint)
        if delay is None:
            self._record_stop(_WALL)
            return False
        note = " (server-advertised wait)" if hint is not None and delay <= hint else ""
        await display.retry(f"Backend error ({type(exc).__name__}), retrying attempt {attempt + 2}/{cap + 1} "
                            f"after {delay:.1f}s{note}...")
        display.discard()
        self._record_retry_backoff(attempt, delay, exc)
        # Nothing runs during the wait: it must fit the remaining budget, and is then credited back to it.
        with budget.wait_credit.wait(clock.monotonic, self.policy.wait_credit_s):
            await anyio.sleep(delay)
        # A sibling may have opened the circuit during backoff; a granted half-open probe is not consumed twice.
        if metered or opened_here or not isinstance(state, Closed) or circuit.admit_retry(clock.monotonic())[0]:
            return True
        self.retry_suppressed = "outage_circuit"
        return False

    def _outcome(self) -> AgentOutcome:
        output, request = self.output, self.call.request
        raw, overflow = output.raw()
        policy = None if request.schema is None else OutputPolicy(
            request.schema, not isinstance(request.output, JsonOutput) or request.output.validate,
            self.call.require_full_schema, staged=self.call.committed)
        resolved = resolve_output(None if output.native_output and self.stop is not None else output.result, raw,
                                  policy, native_output=output.native_output, text_overflow=overflow)
        if self.stop is not None:
            return Stopped(self.stop, resolved.output, output.continuation)
        return replace(resolved, continuation=output.continuation)
