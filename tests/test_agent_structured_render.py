"""Agent terminal rendering, log redaction, and structured-result/fallback precedence."""
from __future__ import annotations

import json
from typing import TYPE_CHECKING

from daydream.agent import run_agent
from daydream.backends import AgentEvent, ResultEvent, TextEvent
from daydream.evidence.models import DaydreamPhase
from daydream.run_context import InteractionPolicy, RunContext, bind_run_context
from tests.harness.backend import ScriptedBackend

if TYPE_CHECKING:
    from pathlib import Path

    import pytest
    from pydantic import JsonValue

_SENTINEL = "ghp_" + "x" * 16


async def test_salvageable_text_requires_lists_in_required_array_slots(
    tmp_path: Path, capsys: pytest.CaptureFixture[str],
) -> None:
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
    assert (output.count("[result]"), '[result] {"issues": [' in output,
            "REJECTED_RESULT" not in output, _SENTINEL not in output) == (1, True, True, True)
    assert await resolve('{"issues": "none", "summary": "ok"}') == '{"issues": "none", "summary": "ok"}'
