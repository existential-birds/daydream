from __future__ import annotations

import io
import os
from contextlib import redirect_stdout
from io import StringIO
from typing import TYPE_CHECKING

import anyio
from rich.console import Console

from daydream import backends as be, run_context as rc
from daydream.agent import run_agent
from daydream.evidence.models import DaydreamPhase
from daydream.ui.stream import AgentDisplay
from tests.harness.backend import ScriptedBackend

if TYPE_CHECKING:
    from collections.abc import AsyncIterator
    from pathlib import Path

    import pytest
    from rich.text import Text

_CANARY = "opaque-ui-canary"
_EXPECT = {
    "log": ("[tool:Bash result] first line token=", "[tool:shell ERROR] row-0", "[metrics] prompt=12 completion=3",
            "[cost] $0.5000", "[retry] retrying soon"),
    "callback": ("    Bash x", "    Inspect", "    shell make test", "    [retry] retrying soon"),
    "live": ("pondering", "row-19", "(5 more lines)", "$0.5000"), "quiet": ("pondering", "$0.5000")}


async def test_ui_stream_contracts(
    tmp_path: Path, capsys: pytest.CaptureFixture[str],
) -> None:
    for sink, expected_values in _EXPECT.items():
        console = Console(file=StringIO(), record=True, width=60, force_terminal=False)
        lines: list[Text] = []
        display = AgentDisplay(console, rc.InteractionPolicy(log_mode=sink == "log", quiet=sink == "quiet"),
                               lines.append if sink == "callback" else None, structured=False)
        events: list[be.AgentEvent] = [
            be.TextEvent(f"narration token={_CANARY[:5]}"), be.TextEvent(_CANARY[5:]), be.ThinkingEvent("pondering"),
            be.ToolStartEvent("cap", "Bash", {"command": "x" * 190 + f" token={_CANARY}"}),
            be.ToolResultEvent("cap", f"first line token={_CANARY}\nsecond", is_error=False),
            be.ToolStartEvent("auth", "Inspect", {"dry_run": True, "timeout": "5", "password": _CANARY}),
            be.ToolStartEvent("cd", "shell", {"command": "cd /srv/app && make test"}),
            be.ToolResultEvent("cd", "\n".join(f"row-{i}" for i in range(25)), is_error=True),
            be.UsageEvent("turn", be.TokenUsage(12, 3), message_id="m"),
            be.UsageEvent("total", be.TokenUsage(1, 1), cost_usd=0.5)]
        for event in events:
            await display.observe(event)
        await display.retry("retrying soon")
        await display.aborted("budget spent")
        display.finish()
        visible = console.export_text() + "\n".join(line.plain for line in lines) + capsys.readouterr().out
        assert (_CANARY not in visible, "[REDACTED" in visible, "cd /srv/app" not in visible, "budget spent" in visible,
                "narration" in visible, "row-20" not in visible, ("first line" in visible) is (sink in {"log", "live"}),
                sink == "callback" or visible.index("narration") < visible.index("pondering") < visible.index("Bash"),
                sum("narration" in line.plain for line in lines) == (sink == "callback"),
                all(expected in visible for expected in expected_values)) == (True,) * 10
    ready, captured = anyio.Event(), list[BaseException]()

    async def respond(*_args: object) -> AsyncIterator[be.AgentEvent]:
        yield be.TextEvent("ordinary public ")
        yield be.TextEvent("narration")
        ready.set()
        await anyio.sleep_forever()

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
        rc.bind_run_context(rc.RunContext(rc.InteractionPolicy(log_mode=True))),
    ):
        async with anyio.create_task_group() as group:
            group.start_soon(invoke)
            with anyio.fail_after(5):
                await ready.wait()
            group.cancel_scope.cancel()
    assert ([type(exc) for exc in captured],
            any("BrokenPipeError" in note for note in getattr(captured[0], "__notes__", []))) == (
        [anyio.get_cancelled_exc_class()], True)
