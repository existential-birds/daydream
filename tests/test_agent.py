"""Agent tool-supervision failures."""

from typing import TYPE_CHECKING

import pytest

from daydream.agent import run_agent
from daydream.agent_stream import ToolSupervisorFailure
from daydream.backends import ResultEvent, ToolStartEvent
from daydream.evidence.models import DaydreamPhase
from daydream.hooks import Hooks, ToolDecision
from daydream.run_context import InteractionPolicy, RunContext, bind_run_context
from tests.harness.backend import ScriptedBackend
from tests.harness.specs import capture_agent_console

if TYPE_CHECKING:
    from pathlib import Path


class ExplodingStrError(RuntimeError):
    """A hostile supervisor exception: its ``__str__`` itself raises."""

    def __str__(self) -> str:
        raise RuntimeError("boom in str")


@pytest.mark.anyio
@pytest.mark.parametrize(("error", "message"), [
    (OSError(2, "failed auth with ZAI_API_KEY=credential-shaped-supervisor-value"), "[REDACTED_ENV_VAR]"),
    (ExplodingStrError("secret-shaped-payload"), ""),
], ids=["credential", "hostile-str"])
async def test_supervisor_failure_is_scrubbed_and_never_retried(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, error: Exception, message: str,
) -> None:
    """A raising supervisor surfaces one redacted, nonretryable failure that keeps the original type name."""
    _, output = capture_agent_console(monkeypatch, force_terminal=False)

    def supervisor(*_args: object) -> ToolDecision:
        raise error

    backend = ScriptedBackend(events=[ToolStartEvent(id="t1", name="bash", input={"command": "opaque"}),
                                      ResultEvent(structured_output=None, continuation=None)], retry_attempts=2)
    with (bind_run_context(RunContext(InteractionPolicy(), hooks=Hooks(tool_supervisor=supervisor))),
          pytest.raises(ToolSupervisorFailure) as excinfo):
        await run_agent(backend, tmp_path, "inspect", phase=DaydreamPhase.REVIEW)
    raised = excinfo.value
    assert (raised.subtype, raised.retryable, backend.call_count) == (type(error).__name__, False, 1)
    assert message in str(raised)
    rendered = output.getvalue()
    assert "Tool Supervisor Failure" in rendered
    for secret in ("credential-shaped-supervisor-value", "secret-shaped-payload", "boom in str"):
        assert secret not in str(raised) + rendered
