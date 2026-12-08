"""In-process CLI doubles at the driver's spawn seam, canned JSONL replay, and real-process readiness waits.

``FakeCliProcess`` models silent streams and SIGTERM-resistant children without spawning or
racing scripted sleeps: a pending readline leaves the tested timeout as the only timer.
terminate exits with -SIGTERM unless ignored; kill always exits with -SIGKILL; exit closes
stdout and wait resolves only after exit. ``install_fake_cli_process`` replaces only OS
spawning, so real argv, reads, idle windows and shielded teardown stay active.
"""

from __future__ import annotations

import asyncio
import os
from dataclasses import dataclass, field
from functools import partial
from pathlib import Path
from typing import TYPE_CHECKING, Any, TypedDict, Unpack
from unittest.mock import AsyncMock, MagicMock, patch

from daydream.backends import AgentEvent, AgentRequest, Backend, HostToolOutput, JsonOutput, TextOutput
from daydream.backends.driver import CliProcess, StreamStalledError

if TYPE_CHECKING:
    from collections.abc import Callable

    import pytest
    from pydantic import JsonValue

    from daydream.backends import ContinuationToken
    from daydream.host_tools import HostToolBinding

SIGTERM_RC, SIGKILL_RC = -15, -9
_SPAWN = "daydream.backends.driver.asyncio.create_subprocess_exec"
CODEX_FIXTURES = Path(__file__).parent.parent / "fixtures" / "codex_jsonl"


class _FakeStdin:
    def __init__(self) -> None:
        self.data, self.closed = b"", False

    def write(self, data: bytes) -> None:
        self.data += data

    def close(self) -> None:
        self.closed = True


class ImmediateStdout:
    def __init__(self, lines: list[str]) -> None:
        self._lines = iter(lines)

    async def readline(self) -> bytes:
        line = next(self._lines, None)
        return b"" if line is None else (line + "\n").encode()


def cli_process(stdout: object) -> MagicMock:
    """A mocked subprocess with the full write/wait/terminate surface."""
    process = MagicMock(stdout=stdout, stderr=ImmediateStdout([]), returncode=0)
    process.wait = AsyncMock(return_value=0)
    return process


def make_mock_process(lines: list[str], *, writable_stdin: bool = True) -> MagicMock:
    """Replay JSONL lines then EOF; Pi passes its prompt as a file, so only Codex gets a stdin pipe."""
    process = cli_process(ImmediateStdout(lines))
    if not writable_stdin:
        process.stdin = None
    return process


def make_mock_process_from_fixture(name: str, fixtures_dir: Path = CODEX_FIXTURES, *,
                                   writable_stdin: bool = True) -> MagicMock:
    return make_mock_process((fixtures_dir / name).read_text().strip().split("\n"), writable_stdin=writable_stdin)


def bind_replay(fixtures_dir: Path, *, writable_stdin: bool,
                ) -> tuple[Callable[[list[str]], MagicMock], Callable[[str], MagicMock]]:
    """Bind one backend's fixture dir and stdin mode to the replay builders."""
    return (partial(make_mock_process, writable_stdin=writable_stdin),
            partial(make_mock_process_from_fixture, fixtures_dir=fixtures_dir, writable_stdin=writable_stdin))


def make_request(prompt: str, *, output_schema: dict[str, JsonValue] | None = None,
                 host_tools: HostToolBinding | None = None, review_instructions: str | None = None,
                 continuation: ContinuationToken | None = None, read_only: bool = False) -> AgentRequest:
    output = (HostToolOutput(output_schema or {}, host_tools) if host_tools is not None
              else JsonOutput(output_schema) if output_schema is not None else TextOutput())
    return AgentRequest(prompt, output, continuation=continuation, read_only=read_only,
                        instructions=review_instructions)


async def replay_process(backend: Backend, process: MagicMock, cwd: Path,
                         prompt: str | AgentRequest) -> tuple[list[AgentEvent], AsyncMock]:
    """Collect a canned execution and expose the spawn mock's arguments."""
    request = prompt if isinstance(prompt, AgentRequest) else make_request(prompt)
    with patch(_SPAWN, return_value=process) as spawn:
        events = [event async for event in backend.execute(cwd, request)]
    return events, spawn


class _FakePipeTransport:
    """transport.close releases read descriptors even when a descendant keeps stderr open."""

    def __init__(self, proc: FakeCliProcess) -> None:
        self._proc, self.closed = proc, False

    def close(self) -> None:
        self.closed = True
        self._proc.release_pipes()

    def get_pipe_transport(self, _fd: int) -> None:
        """Pipes close only with the whole transport."""


class _ObservedStdout(asyncio.StreamReader):
    """Expose when a real reader has consumed its script and waits for more bytes."""

    _buffer: bytearray

    def __init__(self) -> None:
        super().__init__()
        self.blocked = asyncio.Event()

    def waiting(self) -> bool:
        return not self._buffer and not self.at_eof()

    async def readline(self) -> bytes:
        if self.waiting():
            self.blocked.set()
        return await super().readline()


class FakeCliProcess:
    def __init__(self, lines: list[str], *, hang: bool = False, exit_code: int = 0, ignore_sigterm: bool = False,
                 stderr_lines: list[str] | None = None, stderr_held_open: bool = False) -> None:
        self.stdout: asyncio.StreamReader = _ObservedStdout()
        for line in lines:
            self.stdout.feed_data((line + "\n").encode())
        self.stderr: asyncio.StreamReader | None = None
        if stderr_lines is not None or stderr_held_open:
            self.stderr = asyncio.StreamReader()
            for line in stderr_lines or []:
                self.stderr.feed_data((line + "\n").encode())
        self._stderr_held_open, self._ignore_sigterm = stderr_held_open, ignore_sigterm
        self.stdin = _FakeStdin()
        self.returncode: int | None = None
        self.reaped = False
        self.terminate_calls = self.kill_calls = 0
        self._exited = asyncio.Event()
        self._transport = _FakePipeTransport(self)
        if not hang:
            self._exit(exit_code)

    def _exit(self, code: int) -> None:
        if self.returncode is None:
            self.returncode = code
            self.stdout.feed_eof()
            # A descendant holding the inherited stderr fd keeps its EOF from arriving.
            if not self._stderr_held_open:
                self.release_pipes()
            self._exited.set()

    def release_pipes(self) -> None:
        if self.stderr is not None:
            self.stderr.feed_eof()

    def terminate(self) -> None:
        self.terminate_calls += 1
        if not self._ignore_sigterm:
            self._exit(SIGTERM_RC)

    def kill(self) -> None:
        self.kill_calls += 1
        self._exit(SIGKILL_RC)

    async def wait(self) -> int:
        await self._exited.wait()
        self.reaped = True
        assert self.returncode is not None
        return self.returncode

    def finish(self, lines: list[str], *, exit_code: int = 0) -> None:
        """Release a scripted live peer with final stdout bytes and process exit."""
        for line in lines:
            self.stdout.feed_data((line + "\n").encode())
        self._exit(exit_code)


@dataclass
class FakeCliSpawner:
    """Records every launch the backend attempted."""

    procs: list[FakeCliProcess] = field(default_factory=list)
    argvs: list[tuple[str, ...]] = field(default_factory=list)
    kwargs: list[dict[str, Any]] = field(default_factory=list)
    entered: asyncio.Event = field(default_factory=asyncio.Event)

    async def wait_for_read(self, index: int = 0) -> None:
        """Wait until the selected child has consumed its initial stdout script."""
        await self.entered.wait()
        while len(self.procs) <= index:
            await asyncio.sleep(0)
        stdout = self.procs[index].stdout
        assert isinstance(stdout, _ObservedStdout)
        await stdout.blocked.wait()


@dataclass
class FakeCliScript:
    lines: list[str] = field(default_factory=list)
    hang: bool = False
    exit_code: int = 0


class ProcessOptions(TypedDict, total=False):
    ignore_sigterm: bool
    stderr_lines: list[str] | None
    stderr_held_open: bool


def install_fake_cli_process(
    monkeypatch: pytest.MonkeyPatch, cli: str, *, lines: list[str], hang: bool = False, exit_code: int = 0,
    scripts: list[FakeCliScript] | None = None, **process: Unpack[ProcessOptions],
) -> FakeCliSpawner:
    """Patch spawning at the transport seam, asserting the declared CLI is argv[0]; each launch is fresh."""
    spawner = FakeCliSpawner()

    async def fake_exec(*args: object, **kwargs: object) -> FakeCliProcess:
        assert args[0] == cli, f"spawned CLI argv[0] {args[0]!r} does not match declared cli {cli!r}"
        script = scripts[len(spawner.argvs)] if scripts is not None else FakeCliScript(lines, hang, exit_code)
        spawner.argvs.append(tuple(str(a) for a in args))
        spawner.kwargs.append(kwargs)
        spawner.entered.set()
        proc = FakeCliProcess(script.lines, hang=script.hang, exit_code=script.exit_code, **process)
        spawner.procs.append(proc)
        return proc

    monkeypatch.setattr(_SPAWN, fake_exec)
    return spawner


def patch_stall_when_blocked(monkeypatch: pytest.MonkeyPatch) -> list[float | None]:
    """Raise the driver's ``StreamStalledError`` once fake stdout drains while a read window is set."""
    seen_timeouts: list[float | None] = []

    async def deterministic_readline(self: CliProcess, stdout: asyncio.StreamReader, timeout_s: float | None) -> bytes:
        seen_timeouts.append(timeout_s)
        if timeout_s is not None and isinstance(stdout, _ObservedStdout) and stdout.waiting():
            stdout.blocked.set()
            raise StreamStalledError(self.cli, timeout_s)
        return await stdout.readline()

    monkeypatch.setattr(CliProcess, "_readline", deterministic_readline)
    return seen_timeouts


async def _until(done: Callable[[], bool], failure: str, timeout_s: float) -> None:
    """Poll an OS fact; *timeout_s* bounds failure only, it never decides success."""
    loop = asyncio.get_running_loop()
    deadline = loop.time() + timeout_s
    while not done():
        if loop.time() > deadline:
            raise TimeoutError(failure)
        await asyncio.sleep(0.01)


def _group_gone(pgid: int) -> bool:
    try:
        os.killpg(pgid, 0)
    except (ProcessLookupError, PermissionError):  # EPERM: a foreign-UID process recycled the PGID
        return True
    return False


async def wait_for_process_group_gone(pgid: int, *, timeout_s: float = 30.0) -> None:
    """Reparented zombies can answer killpg(pgid, 0) after the direct child is reaped; await their reaping."""
    await _until(lambda: _group_gone(pgid), f"process group {pgid} still alive after {timeout_s}s", timeout_s)


def fd_count() -> int | None:
    """The open-descriptor count from ``/dev/fd``, or None if absent."""
    fd_dir = Path("/dev/fd")
    return len(list(fd_dir.iterdir())) if fd_dir.is_dir() else None


async def wait_for_fd_baseline(baseline: int | None, *, timeout_s: float = 30.0) -> None:
    await _until(lambda: fd_count() == baseline, f"fd count did not return to baseline {baseline}", timeout_s)
