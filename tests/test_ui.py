"""Tests for the terminal UI: message helpers and per-sink agent streaming."""

from __future__ import annotations

import re
from io import StringIO
from typing import TYPE_CHECKING

import pytest
from rich.console import Console
from rich.text import Text

from daydream.agent import run_agent
from daydream.backends import (
    AgentEvent,
    ResultEvent,
    TextEvent,
    ThinkingEvent,
    TokenUsage,
    ToolResultEvent,
    ToolStartEvent,
    UsageEvent,
)
from daydream.evidence.models import DaydreamPhase
from daydream.run_context import InteractionPolicy, RunContext, bind_run_context
from daydream.ui import print_dim, print_error, print_success, print_warning
from daydream.ui.stream import AgentDisplay
from tests.conftest import capture_agent_console
from tests.harness.backend import ScriptedBackend

if TYPE_CHECKING:
    from pathlib import Path

_CANARY = "opaque-ui-canary"


def test_messages_print_caller_text_literally() -> None:
    """Message helpers print caller text literally: bracketed text neither styles, vanishes nor raises."""
    literal = "docs/notes[/x].md in routes/[slug]"
    console = Console(file=StringIO(), record=True, force_terminal=True, width=200)
    for show in (print_success, print_dim, print_warning):
        show(console, literal)
    print_error(console, literal, "")
    assert console.export_text().count(literal) == 4


def _tool_events() -> list[AgentEvent]:
    """Tool calls whose secret crosses the summary cap or sits under a sensitive key."""
    return [
        ToolStartEvent("cap", "Bash", {"command": "x" * 190 + f" token={_CANARY}"}),
        ToolResultEvent("cap", f"first line token={_CANARY}\nsecond", is_error=False),
        ToolStartEvent("auth", "Inspect", {"dry_run": True, "timeout": "5", "password": _CANARY}),
        ToolStartEvent("cd", "shell", {"command": "cd /srv/app && make test"}),
        ToolResultEvent("cd", "\n".join(f"row-{i}" for i in range(25)), is_error=True),
    ]


@pytest.mark.parametrize("sink", ["log", "callback", "live", "quiet"])
async def test_every_sink_redacts_whole_values_before_cutting(sink: str, capsys: pytest.CaptureFixture[str]) -> None:
    console = Console(file=StringIO(), record=True, width=60, force_terminal=False)
    lines: list[Text] = []
    policy = InteractionPolicy(log_mode=sink == "log", quiet=sink == "quiet")
    display = AgentDisplay(console, policy, lines.append if sink == "callback" else None, structured=False)
    events = [TextEvent(f"narration token={_CANARY[:5]}"), TextEvent(_CANARY[5:]), ThinkingEvent("pondering"),
              *_tool_events(), UsageEvent("turn", TokenUsage(12, 3), message_id="m"),
              UsageEvent("total", TokenUsage(1, 1), cost_usd=0.5)]
    for event in events:
        await display.observe(event)
    await display.retry("retrying soon")
    display.finish()
    visible = console.export_text() + "\n".join(line.plain for line in lines) + capsys.readouterr().out
    assert _CANARY not in visible and "[REDACTED" in visible
    assert "make test" in visible and "cd /srv/app" not in visible
    assert "retrying soon" in visible and "narration" in visible
    assert not console._live_stack
    if sink == "log":
        assert "[tool:Bash result] first line token=" in visible and "[tool:shell ERROR] row-0" in visible
        assert "[metrics] prompt=12 completion=3" in visible and "[cost] $0.5000" in visible
    elif sink == "live":
        assert "pondering" in visible and "row-19" in visible and "row-20" not in visible
        assert "(5 more lines)" in visible and "$0.5000" in visible
    elif sink == "quiet":
        assert "row-0" not in visible and "first line" not in visible


async def test_agent_transcript_keeps_thought_order_and_coalesces_callback_text(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Live delivery preserves event order; callback delivery receives one coalesced narration line."""
    console, output = capture_agent_console(monkeypatch, force_terminal=True, no_color=False, width=120,
                                            color_system="truecolor")
    events: list[AgentEvent] = [*[ThinkingEvent(text=f"thought {i} of the stream") for i in range(3)],
              TextEvent("I'll search **files**."),
              ToolStartEvent("glob", "Glob", {"pattern": "**/*.py", "path": "/project"}),
              ToolResultEvent("glob", "/project/src/main.py", is_error=False),
              ToolStartEvent("task", "TaskOutput", {"task_id": "b0nsmwb99", "block": True}),
              TextEvent("B"), TextEvent("ash"), TextEvent(" is"), TextEvent(" blocked."),
              ResultEvent(structured_output=None, continuation=None)]
    with bind_run_context(RunContext(InteractionPolicy())):
        await run_agent(ScriptedBackend(events=events, model="mock-model"), tmp_path, "inspect",
                        phase=DaydreamPhase.REVIEW)
    plain = re.sub(r"\x1b\[[0-9;]*m", "", output.getvalue())
    positions = [plain.index(value) for value in ("thought 0", "thought 2", "I'll search", "Glob **/*.py",
                                                    "/project/src/main.py", "TaskOutput b0nsmwb99", "Bash is blocked.")]
    assert positions == sorted(positions) and "**files**" not in plain
    assert not console._live_stack

    lines: list[Text] = []
    result = (await run_agent(ScriptedBackend(events=events, model="mock-model"), tmp_path, "fix",
                              phase=DaydreamPhase.FIX, progress_callback=lines.append)).output
    assert isinstance(result, str) and result.endswith("Bash is blocked.")
    plain_lines = [line.plain for line in lines]
    assert "    Bash is blocked." in plain_lines and "    B" not in plain_lines
    assert "    TaskOutput b0nsmwb99" in plain_lines and "    Glob **/*.py" in plain_lines
