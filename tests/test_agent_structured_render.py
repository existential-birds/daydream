"""Agent terminal rendering, log redaction, and structured-result/fallback precedence."""
from __future__ import annotations

import json
from typing import TYPE_CHECKING

from daydream.agent import run_agent
from daydream.backends import AgentEvent, ResultEvent, TextEvent, ThinkingEvent, ToolResultEvent, ToolStartEvent
from daydream.evidence.models import DaydreamPhase
from daydream.run_context import InteractionPolicy, RunContext, bind_run_context
from tests.harness.backend import ScriptedBackend

if TYPE_CHECKING:
    from pathlib import Path

    import pytest
    from pydantic import JsonValue

_SENTINEL = "ghp_" + "x" * 16


async def test_log_mode_emission_redacts_sentinels_on_agent_path(
    tmp_path: Path, capsys: pytest.CaptureFixture[str],
) -> None:
    """Redact every logged event type while returning the original structured result."""
    payload: dict[str, JsonValue] = {
        "status": "complete", "token": _SENTINEL, "nested": {"path": f"/Users/{_SENTINEL}"},
        "conventions": [{"name": "OpenAPI First", "description": "x", "source": "AGENTS.md"}]}
    backend = ScriptedBackend(events=[
        TextEvent(text=f"All source artifacts are empty: `stack-python-records.json` is `[]`. token={_SENTINEL}"),
        ThinkingEvent(text=f"thinking about {_SENTINEL}"),
        ToolStartEvent(id="t", name="bash", input={"command": f"echo {_SENTINEL}"}),
        ToolResultEvent(id="t", output=f"token={_SENTINEL}", is_error=False),
        ResultEvent(structured_output=payload, continuation=None),
    ], model="mock-model")
    with bind_run_context(RunContext(InteractionPolicy(log_mode=True))):
        outcome = await run_agent(backend, tmp_path, "scan", phase=DaydreamPhase.REVIEW,
                                  output_schema={"type": "object"})
    assert outcome.output == payload  # the returned object is raw/unchanged
    out = capsys.readouterr().out
    assert "[REDACTED_API_KEY]" in out
    assert _SENTINEL not in out
    assert out.count("[result]") == 1
    assert "OpenAPI First" in out


async def test_salvageable_text_requires_lists_in_required_array_slots(
    tmp_path: Path, capsys: pytest.CaptureFixture[str],
) -> None:
    """Without full validation, prose JSON is admitted only when every required array slot holds a list.

    A rejected primary result is never logged; only the resolved fallback appears, once and redacted.
    """
    schema: dict[str, JsonValue] = {"type": "object", "required": ["issues", "summary"],
              "properties": {"issues": {"type": "array"}, "summary": {"type": "string"}}}

    async def resolve(text: str, primary: JsonValue = None) -> object:
        events: list[AgentEvent] = [TextEvent(text=text), ResultEvent(structured_output=primary, continuation=None)]
        with bind_run_context(RunContext(InteractionPolicy(log_mode=True))):
            return (await run_agent(ScriptedBackend(events=events), tmp_path, "review", phase=DaydreamPhase.REVIEW,
                                    output_schema=schema)).output

    salvageable = {"issues": [{"description": "Accepted " + _SENTINEL}], "summary": 5}
    assert await resolve(json.dumps(salvageable), {"issues": "invalid", "summary": "REJECTED_RESULT"}) == salvageable
    output = capsys.readouterr().out
    assert output.count("[result]") == 1
    assert '[result] {"issues": [' in output
    assert "REJECTED_RESULT" not in output
    assert _SENTINEL not in output
    # Unsalvageable prose stays raw text, never an object.
    assert await resolve('{"issues": "none", "summary": "ok"}') == '{"issues": "none", "summary": "ok"}'
