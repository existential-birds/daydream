"""Tests for the terminal UI: message helpers and per-sink agent streaming."""

from __future__ import annotations

import io
import os
import re
from contextlib import redirect_stdout
from io import StringIO
from typing import TYPE_CHECKING

import anyio
import pytest
from rich.console import Console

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
from tests.harness.backend import ScriptedBackend
from tests.harness.specs import capture_agent_console

if TYPE_CHECKING:
    from collections.abc import AsyncIterator
    from pathlib import Path

    from rich.text import Text

_CANARY = "opaque-ui-canary"
_SINK_EXPECTATIONS = {
    "log": (
        "[tool:Bash result] first line token=",
        "[tool:shell ERROR] row-0",
        "[metrics] prompt=12 completion=3",
        "[cost] $0.5000",
        "[retry] retrying soon",
    ),
    "callback": ("    Bash x", "    Inspect", "    shell make test", "    [retry] retrying soon"),
    "live": ("pondering", "row-19", "(5 more lines)", "$0.5000"),
    "quiet": ("pondering", "$0.5000"),
}


def _assert_no_live_display(console: Console) -> None:
    """A new status line can start only when the display stopped its own."""
    with console.status("next"):
        pass


def test_messages_print_caller_text_literally() -> None:
    """Message helpers print caller text literally: bracketed text neither styles, vanishes nor raises."""
    literal = "docs/notes[/x].md in routes/[slug]"
    console = Console(file=StringIO(), record=True, force_terminal=True, width=200)
    for show in (print_success, print_dim, print_warning):
        show(console, literal)
    print_error(console, literal, "")
    assert console.export_text().count(literal) == 4


@pytest.mark.parametrize("sink", list(_SINK_EXPECTATIONS))
async def test_every_sink_redacts_whole_values_before_cutting(sink: str, capsys: pytest.CaptureFixture[str]) -> None:
    """A secret split across text chunks, crossing the summary cap or under a sensitive key never shows."""
    console = Console(file=StringIO(), record=True, width=60, force_terminal=False)
    lines: list[Text] = []
    policy = InteractionPolicy(log_mode=sink == "log", quiet=sink == "quiet")
    display = AgentDisplay(console, policy, lines.append if sink == "callback" else None, structured=False)
    events: list[AgentEvent] = [
        TextEvent(f"narration token={_CANARY[:5]}"),
        TextEvent(_CANARY[5:]),
        ThinkingEvent("pondering"),
        ToolStartEvent("cap", "Bash", {"command": "x" * 190 + f" token={_CANARY}"}),
        ToolResultEvent("cap", f"first line token={_CANARY}\nsecond", is_error=False),
        ToolStartEvent("auth", "Inspect", {"dry_run": True, "timeout": "5", "password": _CANARY}),
        ToolStartEvent("cd", "shell", {"command": "cd /srv/app && make test"}),
        ToolResultEvent("cd", "\n".join(f"row-{i}" for i in range(25)), is_error=True),
        UsageEvent("turn", TokenUsage(12, 3), message_id="m"),
        UsageEvent("total", TokenUsage(1, 1), cost_usd=0.5),
    ]
    for event in events:
        await display.observe(event)
    await display.retry("retrying soon")
    await display.aborted("budget spent")
    display.finish()
    visible = console.export_text() + "\n".join(line.plain for line in lines) + capsys.readouterr().out
    assert _CANARY not in visible
    assert "[REDACTED" in visible
    assert "cd /srv/app" not in visible
    assert "budget spent" in visible
    assert "narration" in visible
    assert all(expected in visible for expected in _SINK_EXPECTATIONS[sink]), visible
    assert "row-20" not in visible
    assert ("first line" in visible) is (sink in {"log", "live"})
    _assert_no_live_display(console)


async def test_agent_transcript_keeps_thought_order_and_coalesces_callback_text(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Live delivery preserves event order; callback delivery receives one coalesced narration line."""
    console, output = capture_agent_console(
        monkeypatch, force_terminal=True, no_color=False, width=120, color_system="truecolor"
    )
    events: list[AgentEvent] = [
        *[ThinkingEvent(text=f"thought {i} of the stream") for i in range(3)],
        TextEvent("I'll search **files**."),
        ToolStartEvent("glob", "Glob", {"pattern": "**/*.py", "path": "/project"}),
        ToolResultEvent("glob", "/project/src/main.py", is_error=False),
        ToolStartEvent("task", "TaskOutput", {"task_id": "b0nsmwb99", "block": True}),
        *[TextEvent(chunk) for chunk in ("B", "ash", " is", " blocked.")],
        ResultEvent(structured_output=None, continuation=None),
    ]
    with bind_run_context(RunContext(InteractionPolicy())):
        await run_agent(ScriptedBackend(events=events, model="mock-model"), tmp_path, "go", phase=DaydreamPhase.REVIEW)
    plain = re.sub(r"\x1b\[[0-9;]*m", "", output.getvalue())
    order = ("thought 0", "thought 2", "I'll search", "Glob **/*.py", "/project/src/main.py", "TaskOutput b0nsmwb99")
    positions = [plain.index(value) for value in (*order, "Bash is blocked.")]
    assert positions == sorted(positions)
    assert "**files**" not in plain
    _assert_no_live_display(console)

    lines: list[Text] = []
    backend = ScriptedBackend(events=events, model="mock-model")
    result = await run_agent(backend, tmp_path, "fix", phase=DaydreamPhase.FIX, progress_callback=lines.append)
    assert isinstance(result.output, str)
    assert result.output.endswith("Bash is blocked.")
    plain_lines = [line.plain for line in lines]
    assert {"    Bash is blocked.", "    TaskOutput b0nsmwb99", "    Glob **/*.py"} <= set(plain_lines)
    assert "    B" not in plain_lines


async def test_cancelled_log_agent_drains_text_into_closed_pipe_without_losing_cancellation(tmp_path: Path) -> None:
    """Cancellation drains buffered log text; a closed stdout is noted on the cancellation, never replacing it."""
    ready, closed = anyio.Event(), anyio.Event()
    captured: list[BaseException] = []

    async def respond(*_args: object) -> AsyncIterator[AgentEvent]:
        try:
            yield TextEvent("ordinary public ")
            yield TextEvent("narration")
            ready.set()
            await anyio.sleep_forever()
        finally:
            closed.set()

    async def invoke() -> None:
        try:
            await run_agent(ScriptedBackend(responder=respond), tmp_path, "go", phase=DaydreamPhase.REVIEW)
        except BaseException as exc:
            captured.append(exc)
            raise

    read_fd, write_fd = os.pipe()
    os.close(read_fd)
    with (
        io.TextIOWrapper(io.FileIO(write_fd, "w"), write_through=True) as stream,
        redirect_stdout(stream),
        bind_run_context(RunContext(InteractionPolicy(log_mode=True))),
    ):
        async with anyio.create_task_group() as group:
            group.start_soon(invoke)
            with anyio.fail_after(5):
                await ready.wait()
            group.cancel_scope.cancel()
    assert [type(exc) for exc in captured] == [anyio.get_cancelled_exc_class()]
    assert closed.is_set()
    assert any("BrokenPipeError" in note for note in getattr(captured[0], "__notes__", []))
