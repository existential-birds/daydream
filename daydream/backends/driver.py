"""One subprocess JSONL driver for the CLI adapters (Codex, Pi and plugin adapters).

The driver owns spawning, stdin, idle and terminal-drain reads, a 20-line redacted
stderr ring, the exit reap, shielded teardown, version probes and lifecycle
observation. Adapters supply a per-invocation ``CliCodec`` that decodes lines into
events and decides the outcome; the driver never interprets the protocol. Teardown
always precedes ``finalize``, so a result is delivered only after the child's
observed exit and bounded cleanup.
"""

from __future__ import annotations

import asyncio
import contextlib
import hashlib
import json
import re
from collections import deque
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Protocol

import anyio

from daydream.backends import STREAM_IDLE_TIMEOUT_ENV, AgentEvent
from daydream.backends.lifecycle import LifecycleCollector, current_lifecycle
from daydream.process_teardown import cancel_processes, observe_process_exit, terminate_process
from daydream.redaction import redact_structured_text

if TYPE_CHECKING:
    from collections.abc import AsyncGenerator, AsyncIterator, Callable, Iterable
    from pathlib import Path

STDOUT_LIMIT_BYTES = 10 * 1024 * 1024
_EXCERPT_LINES = 20
_EXCERPT_CHARS = 256
# A stripped Rust backtrace frame (`N: symbol`) or its location (`at path:line`).
_BACKTRACE_FRAME = re.compile(r"\d+: |at ")
_PEM = re.compile(r"-----(BEGIN|END) [A-Z0-9 ]*PRIVATE KEY-----")


class StreamStalledError(Exception):
    """The CLI produced no stdout for the idle window; one fresh subprocess may recover it."""

    retryable = True
    max_retries = 1

    def __init__(self, cli: str, timeout_s: float) -> None:
        super().__init__(f"{cli} CLI produced no output for {timeout_s:g}s; the stream is stalled. The subprocess "
                         f"was terminated. Set {STREAM_IDLE_TIMEOUT_ENV} to widen the window (0 disables idle "
                         "detection entirely).")
        self.cli, self.timeout_s = cli, timeout_s


@dataclass
class SpawnSpec:
    """One child's argv, complete environment and input; ``merge_stderr`` reads stderr as stdout."""

    argv: list[str]
    env: dict[str, str]
    cwd: Path | None = None
    stdin: bytes | None = None
    merge_stderr: bool = False
    # Sees each complete raw stderr line before redaction, such as a CLI's structured error line.
    stderr_sink: Callable[[str], None] | None = None


@dataclass
class ExitStatus:
    """What the host observed when the stream ended: exit code, cleanup expiry and the stderr excerpt."""

    returncode: int | None
    cleanup_expired: bool
    excerpt: list[str] = field(default_factory=list)


class CliCodec(Protocol):
    """One invocation's protocol: prepared argv, line decoding and the outcome after teardown."""

    spec: SpawnSpec
    reap_timeout_s: float | None
    cleanup_timeout_s: float | None

    def line_timeout(self) -> float | None:
        """This line's read window; zero or less after a terminal deadline drains only buffered lines."""
        ...

    def decode(self, line: str) -> Iterable[AgentEvent]:
        """Events for one stripped stdout line; raises to stop the invocation."""
        ...

    def closing(self) -> None:
        """Revoke host authority before the process is torn down."""
        ...

    def finalize(self, status: ExitStatus) -> Iterable[AgentEvent]:
        """Terminal events after exit and cleanup; raises for an unsuccessful outcome."""
        ...

    def failed(self, error: Exception, status: ExitStatus) -> Iterable[AgentEvent]:
        """Diagnostics for an invocation ending in *error*, which the driver re-raises unless this raises."""
        ...


def selection_identity(*parts: object) -> dict[str, object]:
    """An opaque SHA-256 identity of a native selection; callers pass no credentials or environment."""
    encoded = json.dumps(parts, sort_keys=True, default=str).encode()
    return {"configuration_identity": hashlib.sha256(encoded).hexdigest()}


def process_exit_message(display: str, returncode: int, lines: list[str]) -> str:
    """Render an exit with the last ten captured lines, or a no-output fallback."""
    shown = lines[-10:]
    detail = (f"\n{display} CLI output (last {len(shown)} non-JSON lines):\n" + "\n".join(shown) if shown
              else f"\n(no non-JSON output captured — {display.lower()} may have crashed before writing to stdout)")
    return f"{display} CLI exited with return code {returncode}.{detail}"


class CliProcess:
    """One spawned child: decoded stdout lines, a redacted stderr ring, reap and idempotent teardown."""

    def __init__(self, cli: str, spec: SpawnSpec, lifecycle: LifecycleCollector | None) -> None:
        self.cli, self._spec, self.lifecycle = cli, spec, lifecycle
        self.excerpt: deque[str] = deque(maxlen=_EXCERPT_LINES)
        self.proc: asyncio.subprocess.Process | None = None
        self._drain: asyncio.Task[None] | None = None
        self._in_key = self._in_backtrace = False
        self._closed: asyncio.Future[bool] | None = None

    @property
    def returncode(self) -> int | None:
        return None if self.proc is None else self.proc.returncode

    def note(self, line: str) -> None:
        """Keep one non-protocol line, skipping backtraces and private-key blocks, redacted and capped."""
        if _PEM.search(line):
            self._in_key = "BEGIN" in line
            return
        # A backtrace ends at its first line that is not a frame, so frames never push the cause out.
        self._in_backtrace = line.casefold() == "stack backtrace:" or (
            self._in_backtrace and _BACKTRACE_FRAME.match(line) is not None)
        if not self._in_backtrace and not self._in_key and line:
            self.excerpt.append(redact_structured_text(line)[:_EXCERPT_CHARS])

    async def start(self) -> None:
        spec = self._spec
        spawn = asyncio.create_task(asyncio.create_subprocess_exec(
            *spec.argv, stdin=asyncio.subprocess.PIPE if spec.stdin is not None else asyncio.subprocess.DEVNULL,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.STDOUT if spec.merge_stderr else asyncio.subprocess.PIPE,
            start_new_session=True, limit=STDOUT_LIMIT_BYTES, env=spec.env,
            cwd=None if spec.cwd is None else str(spec.cwd)))
        try:
            self.proc = await asyncio.shield(spawn)
        except asyncio.CancelledError:
            # A spawn that completes after cancellation is still this invocation's child to reap.
            with anyio.CancelScope(shield=True), contextlib.suppress(Exception):
                self.proc = await spawn
            raise
        if spec.stdin is not None and self.proc.stdin is not None:
            self.proc.stdin.write(spec.stdin)
            self.proc.stdin.close()
        if self.proc.stderr is not None:
            self._drain = asyncio.create_task(self._drain_stderr(self.proc.stderr))

    async def _drain_stderr(self, stderr: asyncio.StreamReader) -> None:
        while True:
            try:
                raw = await stderr.readline()
            except ValueError:  # an over-limit line is discarded; stderr is diagnostic only
                self.note("stderr diagnostic line exceeded stream limit and was discarded")
                continue
            if not raw:
                return
            line = raw.decode(errors="replace").strip()
            if self._spec.stderr_sink is not None:
                self._spec.stderr_sink(line)
            self.note(line)

    async def _readline(self, stdout: asyncio.StreamReader, timeout_s: float | None) -> bytes:
        try:
            async with asyncio.timeout(None if timeout_s is None else max(0.0, timeout_s)):
                return await stdout.readline()
        except TimeoutError as exc:
            raise StreamStalledError(self.cli, timeout_s or 0) from exc

    def _window(self, stdout: asyncio.StreamReader, timeout_s: float | None, drained: int) -> float | None:
        """After an expired window only an exited child's buffered lines, at most 1024, drain."""
        if timeout_s is not None and timeout_s <= 0 and (
                self.returncode is None or (not stdout.at_eof() and drained >= 1024)):
            raise StreamStalledError(self.cli, 0)
        return timeout_s

    async def lines(self, timeout_for_line: Callable[[], float | None]) -> AsyncIterator[str]:
        """Yield stripped lines until EOF; the drain after expiry never waits for a descendant's pipe."""
        assert self.proc is not None
        assert self.proc.stdout is not None
        stdout, drained = self.proc.stdout, 0
        while raw := await self._readline(stdout, timeout_s := self._window(stdout, timeout_for_line(), drained)):
            drained += timeout_s is not None and timeout_s <= 0
            if self.lifecycle is not None:
                self.lifecycle.line()
            yield raw.decode(errors="replace").strip()  # invalid UTF-8 becomes a malformed line, not a crash
        if self.lifecycle is not None:
            self.lifecycle.eof()

    async def reap(self, timeout_s: float | None) -> int:
        """The actual exit code; a TimeoutError means the child outlived the allowance."""
        assert self.proc is not None
        async with asyncio.timeout(timeout_s):
            returncode = await observe_process_exit(self.proc)
            await self.proc.wait()
        if self.lifecycle is not None:
            self.lifecycle.exited(returncode)
        return returncode

    async def close(self, cleanup_timeout_s: float | None) -> bool:
        """Terminate, reap and join the stderr drain once; True when cleanup outlived its allowance."""
        if self._closed is not None:
            return await asyncio.shield(self._closed)
        self._closed = asyncio.get_running_loop().create_future()
        expired = False
        with anyio.CancelScope(shield=True):
            try:
                async with asyncio.timeout(cleanup_timeout_s):
                    if self.proc is not None:
                        await terminate_process(self.proc, cleanup_timeout_s=cleanup_timeout_s)
                    if self._drain is not None:
                        await asyncio.gather(self._drain, return_exceptions=True)
            except TimeoutError:
                expired = True  # recorded by the driver after the codec names any earlier expiry
            if self.proc is not None and self.proc.returncode is not None and self.lifecycle is not None:
                self.lifecycle.exited(self.proc.returncode)
        self._closed.set_result(expired)
        return expired


class SubprocessJsonlDriver:
    """Run one adapter's CLI invocations and own their live processes for shutdown."""

    def __init__(self, cli: str) -> None:
        self.cli = cli
        self._live: set[CliProcess] = set()

    async def run(self, codec: CliCodec) -> AsyncGenerator[AgentEvent]:
        """Spawn, decode, reap, tear down and finalize one invocation."""
        process = CliProcess(self.cli, codec.spec, current_lifecycle())
        self._live.add(process)
        try:
            await process.start()
            async for line in process.lines(codec.line_timeout):
                for event in codec.decode(line):
                    yield event
            returncode = await process.reap(codec.reap_timeout_s)
            codec.closing()
            expired = await process.close(codec.cleanup_timeout_s)
            for event in codec.finalize(ExitStatus(returncode, expired, list(process.excerpt))):
                yield event
        except Exception as error:
            codec.closing()
            expired = await process.close(codec.cleanup_timeout_s)
            for event in codec.failed(error, ExitStatus(process.returncode, expired, list(process.excerpt))):
                yield event
            raise
        finally:
            codec.closing()
            if await process.close(codec.cleanup_timeout_s) and process.lifecycle is not None:
                process.lifecycle.expiry("cleanup")
            self._live.discard(process)

    async def probe(self, argv: list[str], env: dict[str, str], *, cwd: Path | None,
                    timeout_s: float) -> tuple[int | None, list[str]]:
        """Run one short command such as ``--version``: its exit code (None on timeout) and nonempty lines."""
        process = CliProcess(argv[0], SpawnSpec(argv, env, cwd), None)
        self._live.add(process)
        lines: list[str] = []
        try:
            async with asyncio.timeout(timeout_s):
                await process.start()
                lines = [line async for line in process.lines(lambda: None) if line][:2]
                return await process.reap(None), lines
        except TimeoutError:
            return None, lines
        finally:
            await process.close(timeout_s)
            self._live.discard(process)

    async def cancel(self) -> None:
        """Terminate and reap every live process of this adapter."""
        live = [process for process in list(self._live) if process.proc is not None]
        await cancel_processes([process.proc for process in live if process.proc is not None])
        with anyio.CancelScope(shield=True):
            for process in live:
                await process.close(None)
