"""Agent invocation: one budget ledger, retried attempts, supervision and the resolved outcome.

``run_agent`` composes the prompt once, then runs attempts until one completes, a
host limit stops the call, or a failure cannot be retried. Each attempt owns and
closes its event stream; recorder observation precedes presentation and
supervision. Backend failures may retry; supervisor failures never do.
"""

from __future__ import annotations

import asyncio
import logging
from collections.abc import Callable
from pathlib import Path
from typing import TYPE_CHECKING, Any

import anyio
from rich.console import Console

from daydream.agent_attempt import AttemptLadder, Call as _Call, Observation
from daydream.agent_output import (
    AgentOutcome as AgentOutcome,
    Completed as Completed,
    InvalidStructuredOutput as InvalidStructuredOutput,
    Stopped as Stopped,
    stop_of as stop_of,
)
from daydream.agent_stream import ToolSupervisorFailure as _ToolSupervisorFailure
from daydream.backends import (
    AgentRequest,
    Backend,
    ContinuationToken,
    HostToolOutput,
    JsonOutput,
    OutputMode,
    TextOutput,
)
from daydream.config import BUDGET_CLEANUP_GRACE_S
from daydream.diagnostics import exception_text, sanitize_verbose_message
from daydream.evidence.models import DaydreamPhase
from daydream.evidence.recorder import get_current_recorder
from daydream.observability.spans import agent_scope
from daydream.prompts.grounding import REPOSITORY_SEARCH_GUIDANCE
from daydream.redaction import redact_text
from daydream.review_budget import BudgetLedger, StopRecord
from daydream.run_context import current_run_context, resolve_gate as resolve_gate, resolve_run_context
from daydream.ui import print_error
from daydream.ui.stream import present_result

if TYPE_CHECKING:
    from rich.text import Text

    from daydream.host_tools import HostToolBinding
    from daydream.prompt_budget import PreparedSanctionedInputs

_logger = logging.getLogger(__name__)
_SEARCH_PHASES = frozenset({DaydreamPhase.REVIEW, DaydreamPhase.DEEP, DaydreamPhase.VERIFY, DaydreamPhase.CHALLENGE})


class _RedactedSupervisorError(RuntimeError):
    """Stand-in keeping the type name and a scrubbed message when rebuilding cannot remove secrets."""

    def __init__(self, original_type_name: str, message: str) -> None:
        self.original_type_name = original_type_name
        self.retryable: bool = False
        super().__init__(message)


def _scrubbed_supervisor_error(original: BaseException) -> BaseException:
    """Rebuild from scrubbed args; custom str/repr and OSError fields must never leak a credential."""
    scrubbed_args = tuple(redact_text(a) if isinstance(a, str) else a for a in original.args)
    try:
        clone = type(original)(*scrubbed_args)
    except (AttributeError, TypeError):
        clone = None
    clone_text = exception_text(clone) if clone is not None else None
    retryable = getattr(original, "retryable", False)
    if clone is not None and clone_text is not None and redact_text(clone_text) == clone_text:
        setattr(clone, "retryable", retryable)
        return clone
    try:
        message = redact_text(exception_text(original) or "")
    except Exception:  # noqa: BLE001 - fail closed if redaction itself fails
        message = ""
    stand_in = _RedactedSupervisorError(type(original).__name__, message)
    stand_in.retryable = retryable
    return stand_in


class _LogRedactingConsole(Console):
    """Redact string console payloads in verbose mode, including UI calls outside agent-event emission."""

    def print(self, *objects: Any, **kwargs: Any) -> None:  # noqa: ANN401 - Console's signature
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


def _output_mode(output_schema: dict[str, Any] | None, host_tools: HostToolBinding | None, *,
                 validate: bool) -> OutputMode:
    if host_tools is not None:
        return HostToolOutput(output_schema or {}, host_tools)
    return TextOutput() if output_schema is None else JsonOutput(output_schema, validate)


def _compose(backend: Backend, prompt: str, *, phase: DaydreamPhase, budget: BudgetLedger, read_only: bool,
             instructions: str | None, sanctioned_inputs: PreparedSanctionedInputs | None) -> tuple[str, str | None]:
    """The dispatched prompt and system instructions: budget snapshot, search guidance, sanctioned inputs."""
    if sanctioned_inputs is not None:
        # Callers may already have rendered this suffix; move it after the budget instructions.
        prompt = prompt.removesuffix(sanctioned_inputs.render_prompt("") or "\0")
    if instructions is not None:
        snapshot = ("Reviewer dispatch-time snapshot: hard wall allowance: "
                    f"{budget.remaining_s() or 0.0:g} seconds until the absolute deadline; "
                    f"current invocation allocation: {budget.remaining_tool_calls} tool calls. "
                    "Future-stage reserves are already excluded from this allocation; do not subtract them again. ")
        prompt += "\n\n" + snapshot
        instructions = "\n\n".join(item for item in (instructions, snapshot) if item)
    if (read_only or instructions is not None) and phase in _SEARCH_PHASES:
        # The only insertion of the guidance: composed text can quote it as untrusted data.
        guidance = (backend.capabilities.search_guidance if read_only else None) or REPOSITORY_SEARCH_GUIDANCE
        prompt += "\n\n" + guidance
        instructions = instructions and instructions + "\n\n" + guidance
    if sanctioned_inputs is not None:
        prompt = sanctioned_inputs.render_prompt(prompt)
    return prompt, instructions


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
    output_schema: dict[str, Any] | None = None, progress_callback: Callable[[Text], Any] | None = None,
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
    prompt, instructions = _compose(backend, prompt, phase=phase, budget=budget, read_only=read_only,
                                    instructions=review_system_instructions, sanctioned_inputs=sanctioned_inputs)
    request = AgentRequest(prompt, _output_mode(output_schema, host_tools, validate=validate_structured_output),
                           continuation, read_only, persist_session, instructions)
    call = _Call(backend, cwd, request, phase, budget, require_full_schema, sanctioned_inputs,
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
    recorder = get_current_recorder()
    if recorder is not None:
        try:
            recorder.emit_phase_event(phase, "stop", metadata=stop.to_dict())
        except Exception:  # noqa: BLE001 - telemetry must never break the run
            _logger.exception("failed to record a stop")


def _report_failure(exc: Exception) -> None:
    """Print a sanitized fatal diagnostic: error messages can embed secrets or terminal controls."""
    if isinstance(exc, _ToolSupervisorFailure):
        detail = exception_text(exc.original) or ""
        name = type(exc.original).__name__
        print_error(console, "Tool Supervisor Failure", sanitize_verbose_message(f"{name}: {detail}" if detail
                                                                                 else name))
        return
    category = getattr(exc, "category", None)
    message = (exception_text(exc) or "").strip()
    diagnostic = f"{type(exc).__name__}: {message}" if message else type(exc).__name__
    if isinstance(category, str):
        diagnostic += f" [{category}]"
    print_error(console, "Backend Execution Error", sanitize_verbose_message(diagnostic))


async def _shutdown(backend: Backend) -> None:
    """Reap a backend's subprocesses on interruption without masking the signal."""
    try:
        with anyio.move_on_after(BUDGET_CLEANUP_GRACE_S, shield=True) as scope:
            await backend.cancel()
        if scope.cancel_called:
            _logger.warning("backend shutdown exceeded its %ss grace", BUDGET_CLEANUP_GRACE_S)
    except BaseException:  # noqa: BLE001 -- even a CancelledError from cancel() must not mask the original signal
        _logger.exception("backend.cancel() failed during shutdown")


async def _execute(call: _Call) -> AgentOutcome:
    run_context = resolve_run_context()
    with run_context.backend_registration(call.backend):
        try:
            return await AttemptLadder(call, console).run()
        except _ToolSupervisorFailure as exc:
            _report_failure(exc)
            # Outer handlers may print str(exc) unredacted; rebuild rather than only changing args.
            raise _scrubbed_supervisor_error(exc.original) from exc.original
        except Exception as exc:
            _report_failure(exc)
            raise
        except asyncio.CancelledError:
            # The attempt stream already closed; one fanout task must not terminate a shared backend's siblings.
            call.close_authority()
            raise
        except BaseException:
            await _shutdown(call.backend)
            raise

