"""Agent invocation: one budget ledger, retried attempts, supervision and the resolved outcome.

``run_agent`` composes the prompt once, then runs attempts until one completes, a
host limit stops the call, or a failure cannot be retried. Each attempt owns and
closes its event stream; recorder observation precedes presentation and
supervision. Backend failures may retry; supervisor failures never do.
"""

from __future__ import annotations

import asyncio
import logging
from typing import TYPE_CHECKING, TypedDict, Unpack

import anyio
from rich.console import Console

from daydream.agent_attempt import AttemptLadder, Call, Observation, host_token, serves_instructions
from daydream.agent_stream import (
    AgentOutcome,
    Completed,
    InvalidStructuredOutput,
    Stopped,
    ToolSupervisorFailure,
    stop_of,
)
from daydream.backends import AgentRequest, Backend, ContinuationToken, HostToolOutput, JsonOutput, TextOutput
from daydream.config import BUDGET_CLEANUP_GRACE_S
from daydream.diagnostics import exception_text, sanitize_verbose_message
from daydream.evidence.models import DaydreamPhase, HostEvent
from daydream.evidence.recorder import get_current_recorder
from daydream.observability.spans import agent_scope
from daydream.prompts.grounding import REPOSITORY_SEARCH_GUIDANCE
from daydream.redaction import redact_text
from daydream.redaction_filters import HOST_TOKEN_FRAMING_PREFIX
from daydream.review_budget import BudgetLedger, StopRecord
from daydream.run_context import current_run_context, resolve_run_context
from daydream.ui import print_error
from daydream.ui.stream import present_result

if TYPE_CHECKING:
    from collections.abc import Callable, Mapping
    from pathlib import Path

    from pydantic import JsonValue
    from rich.console import JustifyMethod, OverflowMethod
    from rich.style import Style
    from rich.text import Text

    from daydream.host_tools import HostToolBinding
    from daydream.prompt_budget import PreparedSanctionedInputs

__all__ = ["AgentOutcome", "Completed", "InvalidStructuredOutput", "Stopped", "composed_prompt_bytes",
           "console", "is_environmental_failure", "run_agent", "stop_of"]
_logger = logging.getLogger(__name__)
_SEARCH_PHASES = frozenset({DaydreamPhase.REVIEW, DaydreamPhase.DEEP, DaydreamPhase.VERIFY, DaydreamPhase.CHALLENGE})


class _PrintOptions(TypedDict, total=False):
    """``Console.print`` keyword options, forwarded unchanged."""
    sep: str
    end: str
    style: str | Style | None
    justify: JustifyMethod | None
    overflow: OverflowMethod | None
    no_wrap: bool | None
    emoji: bool | None
    markup: bool | None
    highlight: bool | None
    width: int | None
    height: int | None
    crop: bool
    soft_wrap: bool | None
    new_line_start: bool


class _LogRedactingConsole(Console):
    """Redact string console payloads in verbose mode, including UI calls outside agent-event emission."""

    def print(self, *objects: object, **kwargs: Unpack[_PrintOptions]) -> None:
        context = current_run_context()
        if context is not None and context.policy.log_mode:
            objects = tuple(redact_text(obj) if isinstance(obj, str) else obj for obj in objects)
        super().print(*objects, **kwargs)


console = _LogRedactingConsole()


def is_environmental_failure(test_output: str) -> bool:
    """Recognize infrastructure failures case-insensitively to stop futile code-heal turns."""
    lowered = test_output.lower()
    return any(signature in lowered for signature in (
        "connection refused", "localhost:5432", ":6379", "container is not running", "make db-up", "econnrefused"))


def _guidance(backend: Backend, phase: DaydreamPhase, *, read_only: bool, committed: bool) -> str | None:
    """The one insertion point of search guidance, so composed text can only quote it as untrusted data."""
    if not (read_only or committed) or phase not in _SEARCH_PHASES:
        return None
    return (backend.capabilities.search_guidance if read_only else None) or REPOSITORY_SEARCH_GUIDANCE


def _append_guidance(instructions: str, guidance: str) -> str:
    """Place search guidance before any trailing host-token line so static prefixes stay cache-aligned."""
    marker = f"\n{HOST_TOKEN_FRAMING_PREFIX}"
    head, sep, tail = instructions.rpartition(marker)
    if sep and "\n" not in tail.rstrip("\n"):
        return f"{head}\n\n{guidance}{sep}{tail}"
    return f"{instructions}\n\n{guidance}"


def _dispatch_snapshot(remaining_calls: int | None, *, pooled: bool, instructions: str) -> str | None:
    if remaining_calls is None:
        return None
    prefix = f"{token} " if (token := host_token(instructions)) else ""
    if pooled:
        return (f"{prefix}Reviewer dispatch-time snapshot: current spendable balance: {remaining_calls} tool calls "
                "(shared pool across sibling assignments; future-stage reserves and sibling minimums are "
                "already excluded; do not subtract them again). Host tool results report live remaining capacity.")
    return (f"{prefix}Reviewer dispatch-time snapshot: current invocation allocation: {remaining_calls} tool calls. "
            "Future-stage reserves are already excluded from this allocation; do not subtract them again. "
            "Host tool results report live remaining capacity.")


def _compose_parts(
    prompt: str, instructions: str | None, *, remaining_calls: int | None, pooled: bool,
    guidance: str | None, serve_instructions: bool,
) -> tuple[str, str | None]:
    if instructions is not None and (snapshot := _dispatch_snapshot(remaining_calls, pooled=pooled,
                                                                   instructions=instructions)) is not None:
        prompt += "\n\n" + snapshot
    if guidance is not None:
        if instructions is not None and serve_instructions:
            instructions = _append_guidance(instructions, guidance)
        else:
            prompt += "\n\n" + guidance
    return prompt, instructions


def _compose(prompt: str, budget: BudgetLedger, instructions: str | None, guidance: str | None,
             sanctioned_inputs: PreparedSanctionedInputs | None, *,
             serve_instructions: bool) -> tuple[str, str | None]:
    """The dispatched prompt and system instructions: cache-stable system text, call allocation, guidance."""
    if sanctioned_inputs is not None:
        # Callers may already have rendered this suffix; move it after the budget instructions.
        prompt = prompt.removesuffix(sanctioned_inputs.render_prompt("") or "\0")
    prompt, instructions = _compose_parts(
        prompt, instructions, remaining_calls=budget.remaining_tool_calls, pooled=budget.pooled,
        guidance=guidance, serve_instructions=serve_instructions)
    return (prompt if sanctioned_inputs is None else sanctioned_inputs.render_prompt(prompt)), instructions


def composed_prompt_bytes(prompt: str, instructions: str, *, remaining_calls: int | None, pooled: bool,
                          guidance: str, serve_instructions: bool = True) -> int:
    """Exact UTF-8 byte count of ``_compose()`` output before carving a dispatch ledger."""
    composed_prompt, composed_inst = _compose_parts(
        prompt, instructions, remaining_calls=remaining_calls, pooled=pooled,
        guidance=guidance, serve_instructions=serve_instructions)
    return len((composed_inst or "").encode()) + len(composed_prompt.encode())


def _invocation_ledger(backend: Backend, phase: DaydreamPhase, budget: BudgetLedger | None,
                       host_tools: HostToolBinding | None, *, continuation: ContinuationToken | None) -> BudgetLedger:
    """The one ledger, anchored after admission; host tools must charge their own."""
    if host_tools is not None:
        if not backend.capabilities.host_tools:
            raise NotImplementedError(f"{type(backend).__name__} does not support host tools")
        if continuation is not None:
            raise ValueError("host tools require a fresh invocation")
        if budget is not None and budget is not host_tools.budget:
            raise ValueError("host tools must charge the invocation's budget ledger")
        budget = host_tools.budget
    return (budget if budget is not None else BudgetLedger(phase.value)).anchor().begin()


async def run_agent(  # noqa: PLR0913 - the phase-facing invocation surface
    backend: Backend, cwd: Path, prompt: str, *, phase: DaydreamPhase,
    output_schema: Mapping[str, JsonValue] | None = None, progress_callback: Callable[[Text], object] | None = None,
    continuation: ContinuationToken | None = None, read_only: bool = False, persist_session: bool = True,
    budget: BudgetLedger | None = None, validate_structured_output: bool = True, require_full_schema: bool = False,
    sanctioned_inputs: PreparedSanctionedInputs | None = None, review_system_instructions: str | None = None,
    review_stage_scope_id: str | None = None, host_tools: HostToolBinding | None = None,
    recorded_system_prompt: Callable[[str], str] | None = None,
) -> AgentOutcome:
    """Run one logical agent, tracing exactly the outcome the phase receives.

    ``budget`` is the invocation's one ledger (absolute deadline and charged tool calls),
    anchored here after admission so queue time is never charged; host tools charge the
    same ledger. ``review_system_instructions`` marks a committed-review dispatch: its
    ledger needs a deadline and its dispatch-time allocation is rendered to the model.
    ``recorded_system_prompt`` rewrites ``RequestEvent.system_prompt`` before observers
    see it. An invocation that raises leaves its stop on the ledger's ``stopped``.
    """
    budget = _invocation_ledger(backend, phase, budget, host_tools, continuation=continuation)
    if review_system_instructions is not None and budget.deadline is None:
        raise ValueError("a committed-review dispatch requires an absolute deadline")
    guidance = _guidance(backend, phase, read_only=read_only, committed=review_system_instructions is not None)
    prompt, instructions = _compose(prompt, budget, review_system_instructions, guidance, sanctioned_inputs,
                                    serve_instructions=serves_instructions(backend, host_tools))
    schema = None if output_schema is None else dict(output_schema)
    mode = (HostToolOutput(schema or {}, host_tools) if host_tools is not None
            else JsonOutput(schema, validate_structured_output) if schema is not None else TextOutput())
    request = AgentRequest(prompt, mode, continuation, read_only, persist_session, instructions)
    call = Call(backend, cwd, request, phase, budget, require_full_schema, sanctioned_inputs,
                Observation(review_stage_scope_id, progress_callback, recorded_system_prompt))
    backend_name = type(backend).__name__.removesuffix("Backend").lower()
    with agent_scope(phase.value, backend=backend_name, model=backend.model) as observed:
        observed.content("traceloop.entity.input", {"prompt": prompt, "output_schema": output_schema})
        try:
            outcome = await _execute(call)
        finally:
            # One record per stop, including one that ends in an exception.
            if budget.stopped is not None:
                observed.attrs(budget.stopped.attributes())
                _retain_stop(phase, budget.stopped)
        if output_schema is not None and instructions is None and not isinstance(outcome.output, str):
            present_result(resolve_run_context().policy, outcome.output)
        observed.output(outcome.output)
        stop = stop_of(outcome)
        observed.finish(1 if stop else 0, reason=stop.code if stop else None)
        return outcome


def _retain_stop(phase: DaydreamPhase, stop: StopRecord) -> None:
    """Write a stop's one local-evidence record; recording never changes the run."""
    try:
        if (recorder := get_current_recorder()) is not None:
            recorder.emit_phase_event(HostEvent(phase=phase, event="stop", metadata=stop.to_dict()))
    except Exception:
        _logger.exception("failed to record a stop")


def _report_failure(exc: Exception) -> None:
    """Print a sanitized fatal diagnostic: error messages can embed secrets or terminal controls."""
    supervisor = isinstance(exc, ToolSupervisorFailure)
    name = exc.subtype if isinstance(exc, ToolSupervisorFailure) else type(exc).__name__
    message, category = (exception_text(exc) or "").strip(), getattr(exc, "category", None)
    diagnostic = (f"{name}: {message}" if message else name) + (f" [{category}]" if isinstance(category, str) else "")
    print_error(console, "Tool Supervisor Failure" if supervisor else "Backend Execution Error",
                sanitize_verbose_message(diagnostic))


async def _execute(call: Call) -> AgentOutcome:
    with resolve_run_context().backend_registration(call.backend):
        try:
            return await AttemptLadder(call, console).run()
        except Exception as exc:
            _report_failure(exc)
            raise
        except asyncio.CancelledError:
            # The attempt stream already closed; one fanout task must not terminate a shared backend's siblings.
            call.close_authority()
            raise
        except BaseException:
            # Reap the backend's subprocesses on interruption without masking the signal.
            try:
                with anyio.move_on_after(BUDGET_CLEANUP_GRACE_S, shield=True) as scope:
                    await call.backend.cancel()
                if scope.cancel_called:
                    _logger.warning("backend shutdown exceeded its %ss grace", BUDGET_CLEANUP_GRACE_S)
            except BaseException:  # even a CancelledError from cancel() must not mask the signal
                _logger.exception("backend.cancel() failed during shutdown")
            raise
