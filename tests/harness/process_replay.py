"""Subprocess mocks replaying canned Codex/Pi JSONL through the driver's spawn seam."""

from __future__ import annotations

from functools import partial
from typing import TYPE_CHECKING
from unittest.mock import AsyncMock, MagicMock, patch

from daydream.backends import AgentEvent, AgentRequest, Backend, HostToolOutput, JsonOutput, TextOutput
from tests.harness.fake_cli_process import ImmediateStdout, cli_process

if TYPE_CHECKING:
    from collections.abc import Callable
    from pathlib import Path

    from pydantic import JsonValue

    from daydream.backends import ContinuationToken
    from daydream.host_tools import HostToolBinding


def make_request(prompt: str, *, output_schema: dict[str, JsonValue] | None = None,
                 host_tools: HostToolBinding | None = None, review_instructions: str | None = None,
                 continuation: ContinuationToken | None = None, read_only: bool = False) -> AgentRequest:
    """Build an AgentRequest from the keyword spelling tests use."""
    output = (HostToolOutput(output_schema or {}, host_tools) if host_tools is not None
              else JsonOutput(output_schema) if output_schema is not None else TextOutput())
    return AgentRequest(prompt, output, continuation=continuation, read_only=read_only,
                        instructions=review_instructions)


async def replay_process(backend: Backend, process: MagicMock, cwd: Path,
                         prompt: str | AgentRequest) -> tuple[list[AgentEvent], AsyncMock]:
    """Collect a canned execution and expose the spawn mock's arguments."""
    request = prompt if isinstance(prompt, AgentRequest) else make_request(prompt)
    with patch("daydream.backends.driver.asyncio.create_subprocess_exec", return_value=process) as spawn:
        events = [event async for event in backend.execute(cwd, request)]
    return events, spawn


def make_mock_process(lines: list[str], *, writable_stdin: bool) -> MagicMock:
    """Replay JSONL lines then EOF; Pi passes its prompt as a file, so only Codex gets a stdin pipe."""
    process = cli_process(ImmediateStdout(lines))
    if not writable_stdin:
        process.stdin = None
    return process


def make_mock_process_from_fixture(fixtures_dir: Path, name: str, *, writable_stdin: bool) -> MagicMock:
    """Replay a recorded JSONL fixture file."""
    return make_mock_process((fixtures_dir / name).read_text().strip().split("\n"), writable_stdin=writable_stdin)


def bind_replay(fixtures_dir: Path, *, writable_stdin: bool,
                ) -> tuple[Callable[[list[str]], MagicMock], Callable[[str], MagicMock]]:
    """Bind one backend's fixture dir and stdin mode to the replay builders."""
    return (partial(make_mock_process, writable_stdin=writable_stdin),
            partial(make_mock_process_from_fixture, fixtures_dir, writable_stdin=writable_stdin))
