"""Model silent streams and SIGTERM-resistant children without spawning processes or racing scripted
sleeps. A permanently pending readline leaves the tested timeout as the only timer.

terminate exits with -SIGTERM unless ignored; kill always exits with -SIGKILL. Exit closes stdout,
and wait resolves only after exit and marks the child reaped.

install_fake_cli_process replaces only OS spawning at the shared transport seam. Real argv, reads,
idle windows, and shielded terminate/kill teardown remain active.
"""

from __future__ import annotations

import asyncio
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, TypedDict, Unpack
from unittest.mock import AsyncMock, MagicMock

from daydream.backends.driver import CliProcess, StreamStalledError

if TYPE_CHECKING:
    import pytest

SIGTERM_RC = -15
SIGKILL_RC = -9


class _FakeStdin:
    """The write/close surface CodexBackend drives to deliver the prompt."""

    def __init__(self) -> None:
        self.data = b""
        self.closed = False

    def write(self, data: bytes) -> None:
        self.data += data

    def close(self) -> None:
        self.closed = True


class ImmediateStdout:
    def __init__(self, lines: list[str]) -> None:
        self._lines = iter(lines)

    async def readline(self) -> bytes:
        try:
            return (next(self._lines) + "\n").encode()
        except StopIteration:
            return b""


def cli_process(stdout: object) -> MagicMock:
    """A mocked subprocess with the full write/wait/terminate surface."""
    process = MagicMock()
    process.stdout = stdout
    process.stderr = ImmediateStdout([])  # read only when the adapter gives stderr its own sink
    process.stdin = MagicMock()
    process.stdin.write = MagicMock()
    process.stdin.close = MagicMock()
    process.wait = AsyncMock(return_value=0)
    process.returncode = 0
    process.terminate = MagicMock()
    process.kill = MagicMock()
    return process


class _FakePipeTransport:
    """Model transport.close releasing read descriptors even when a descendant keeps stderr open."""

    def __init__(self, proc: FakeCliProcess) -> None:
        self._proc = proc
        self.closed = False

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
        """Every scripted byte is consumed and the stream is still open."""
        return not self._buffer and not self.at_eof()

    async def readline(self) -> bytes:
        if self.waiting():
            self.blocked.set()
        return await super().readline()


class FakeCliProcess:

    def __init__(self, lines: list[str], *, hang: bool = False, exit_code: int = 0, ignore_sigterm: bool = False,
        stderr_lines: list[str] | None = None, stderr_held_open: bool = False,
    ) -> None:
        self.stdout: asyncio.StreamReader = _ObservedStdout()
        for line in lines:
            self.stdout.feed_data((line + "\n").encode())
        self.stderr: asyncio.StreamReader | None = None
        if stderr_lines is not None or stderr_held_open:
            self.stderr = asyncio.StreamReader()
            for line in stderr_lines or []:
                self.stderr.feed_data((line + "\n").encode())
        self._stderr_held_open = stderr_held_open
        self.stdin = _FakeStdin()
        self.returncode: int | None = None
        self.reaped = False
        self.terminate_calls = 0
        self.kill_calls = 0
        self._ignore_sigterm = ignore_sigterm
        self._exited = asyncio.Event()
        self._transport = _FakePipeTransport(self)
        if not hang:
            self._exit(exit_code)

    def _exit(self, code: int) -> None:
        if self.returncode is None:
            self.returncode = code
            self.stdout.feed_eof()
            # A descendant holding the inherited stderr fd keeps its EOF from
            # arriving; the child's own death alone does not end the drain.
            if not self._stderr_held_open:
                self.release_pipes()
            self._exited.set()

    def release_pipes(self) -> None:
        """Model the teardown's fd release (real: ``proc._transport.close()``)."""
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
    """Records every launch the backend attempted (the spawn counter)."""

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
    """One launch's external-process behavior."""

    lines: list[str] = field(default_factory=list)
    hang: bool = False
    exit_code: int = 0


class ProcessOptions(TypedDict, total=False):
    """Process behaviour shared by every launch of one installed CLI."""

    ignore_sigterm: bool
    stderr_lines: list[str] | None
    stderr_held_open: bool


def install_fake_cli_process(
    monkeypatch: pytest.MonkeyPatch, cli: str, *, lines: list[str], hang: bool = False, exit_code: int = 0,
    scripts: list[FakeCliScript] | None = None, **process: Unpack[ProcessOptions],
) -> FakeCliSpawner:
    """Patch spawning at the transport seam and assert the declared CLI is argv[0]. Each launch gets a
    fresh process recorded by the returned spawner. stderr options model a separate stderr pipe,
    including a descendant holding it open after child exit until teardown releases descriptors.
    """
    spawner = FakeCliSpawner()

    async def fake_exec(*args: object, **kwargs: object) -> FakeCliProcess:
        assert args[0] == cli, (f"spawned CLI argv[0] {args[0]!r} does not match declared cli {cli!r}")
        script = scripts[len(spawner.argvs)] if scripts is not None else FakeCliScript(lines, hang, exit_code)
        spawner.argvs.append(tuple(str(a) for a in args))
        spawner.kwargs.append(kwargs)
        spawner.entered.set()
        proc = FakeCliProcess(script.lines, hang=script.hang, exit_code=script.exit_code, **process)
        spawner.procs.append(proc)
        return proc

    monkeypatch.setattr("daydream.backends.driver.asyncio.create_subprocess_exec", fake_exec)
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
