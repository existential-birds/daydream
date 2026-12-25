"""The subprocess JSONL driver, wire primitives and attempt lifecycle evidence shared by the CLI adapters.

The driver owns spawning, stdin, idle and terminal-drain reads, a 20-line redacted
stderr ring, the exit reap, shielded teardown, version probes and lifecycle
observation. Adapters supply a per-invocation ``CliCodec`` that decodes lines into
events and decides the outcome; the driver never interprets the protocol. Teardown
always precedes ``finalize``, so a result is delivered only after the child's
observed exit and bounded cleanup.

The runner owns each attempt's ``LifecycleCollector`` and freezes it synchronously
before recorder/span finalization. Times are seconds since dispatch on Daydream's
monotonic clock; observing activity never changes timeout or retry decisions.
"""

from __future__ import annotations

import asyncio
import contextlib
import hashlib
import json
import logging
import re
import tempfile
from collections import deque
from contextvars import ContextVar, Token
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import TYPE_CHECKING, Annotated, Protocol, TypeVar

import anyio
from pydantic import BaseModel, ConfigDict, ValidationError, WrapValidator

from daydream import clock
from daydream.backends import STREAM_IDLE_TIMEOUT_ENV, AgentEvent, RequestEvent
from daydream.process_teardown import cancel_processes, observe_process_exit, terminate_process
from daydream.redaction import redact_structured_text
from daydream.review_budget import AttemptLifecycle, LifecycleStage

if TYPE_CHECKING:
    from collections.abc import AsyncGenerator, AsyncIterator, Callable, Iterable
    from contextlib import AsyncExitStack

    from pydantic import ValidatorFunctionWrapHandler

T = TypeVar("T")
STDOUT_LIMIT_BYTES = 10 * 1024 * 1024
_EXCERPT_LINES, _EXCERPT_CHARS = 20, 256
# A stripped Rust backtrace frame (`N: symbol`) or its location (`at path:line`).
_BACKTRACE_FRAME = re.compile(r"\d+: |at ")
_PEM = re.compile(r"-----(BEGIN|END) [A-Z0-9 ]*PRIVATE KEY-----")
_logger = logging.getLogger(__name__)


def _soft(value: object, handler: ValidatorFunctionWrapHandler) -> object:
    try:
        return handler(value)
    except ValidationError:
        return None


# A field that is None when its native value has the wrong shape, so one bad field never drops an event.
Soft = Annotated[T | None, WrapValidator(_soft)]


class Wire(BaseModel):
    """A frozen, non-coercing view of one native record; unknown native keys are ignored."""
    model_config = ConfigDict(strict=True, frozen=True)


@dataclass
class StagedRequestEvent(RequestEvent):
    """A CLI dispatch superseded by its assembled request, with private paths for tool redaction."""
    provisional: bool = True
    private_tool_paths: tuple[str, ...] = field(default=(), repr=False, compare=False)


def private_file(stack: AsyncExitStack, text: str, *, prefix: str, suffix: str) -> Path:
    """A closed private UTF-8 file removed when *stack* closes."""
    with tempfile.NamedTemporaryFile("w", encoding="utf-8", prefix=prefix, suffix=suffix, delete=False) as handle:
        handle.write(text)
    path = Path(handle.name).absolute()
    stack.callback(path.unlink, missing_ok=True)
    return path


def selection_identity(*parts: object) -> dict[str, object]:
    """An opaque SHA-256 identity of a native selection; callers pass no credentials or environment."""
    encoded = json.dumps(parts, sort_keys=True, default=str).encode()
    return {"configuration_identity": hashlib.sha256(encoded).hexdigest()}


class LifecycleCollector:
    """Accumulate one attempt's scalar evidence until an idempotent freeze; no native payload is accepted."""

    def __init__(self, *, attempt: int, started_at: float) -> None:
        self._started_at = started_at
        self._snapshot = AttemptLifecycle(attempt=attempt)
        self._active = self._finalized = False

    def bind(self) -> Token[LifecycleCollector | None]:
        """Bind this attempt only; concurrent invocations inherit separate collectors."""
        return _CURRENT.set(self)

    @staticmethod
    def reset(token: Token[LifecycleCollector | None]) -> None:
        _CURRENT.reset(token)

    def _elapsed(self) -> float:
        return max(0.0, clock.monotonic() - self._started_at)

    def _update(self, snapshot: AttemptLifecycle) -> None:
        if not self._finalized:
            self._snapshot = snapshot

    def activate(self, backend: str) -> None:
        self._active = True
        self._update(replace(self._snapshot, backend=backend))

    def process_started(self) -> None:
        if self._snapshot.process_started_s is None:
            self._update(replace(self._snapshot, process_started_s=self._elapsed()))

    def line(self) -> None:
        elapsed = self._elapsed()
        first = elapsed if self._snapshot.first_line_s is None else self._snapshot.first_line_s
        self._update(replace(self._snapshot, lines=self._snapshot.lines + 1, first_line_s=first,
                             last_progress_s=elapsed))

    def ready(self) -> None:
        if self._snapshot.ready_s is None:
            self._update(replace(self._snapshot, ready_s=self._elapsed()))

    def active_tools(self, count: int) -> None:
        self._update(replace(self._snapshot, active_tools=max(0, count), last_progress_s=self._elapsed()))

    def terminal(self) -> None:
        if self._snapshot.terminal_s is None:
            self._update(replace(self._snapshot, terminal_s=self._elapsed()))

    def eof(self) -> None:
        self._update(replace(self._snapshot, stdout_eof=True))

    def exited(self, returncode: int) -> None:
        if self._snapshot.returncode is None:
            self._update(replace(self._snapshot, returncode=returncode))

    def expiry(self, stage: LifecycleStage) -> None:
        self._update(replace(self._snapshot, expired=self._snapshot.expired or stage))

    def snapshot(self) -> AttemptLifecycle | None:
        """Current facts without freezing the attempt; None when no adapter activated it."""
        if not self._active:
            return None
        return self._snapshot if self._finalized else replace(self._snapshot, elapsed_s=self._elapsed())

    def finalize(self) -> AttemptLifecycle | None:
        """Freeze without awaiting or yielding, including on cancellation/GeneratorExit."""
        snapshot = self.snapshot()
        if snapshot is not None:
            self._snapshot, self._finalized = snapshot, True
        return snapshot


_CURRENT: ContextVar[LifecycleCollector | None] = ContextVar("backend_lifecycle", default=None)


def current_lifecycle() -> LifecycleCollector | None:
    """The runner-owned collector, if executing inside an attempt."""
    return _CURRENT.get()


def attempt_lifecycle() -> LifecycleCollector:
    """The runner-owned collector, or an unbound one whose evidence nobody reads."""
    return _CURRENT.get() or LifecycleCollector(attempt=0, started_at=0.0)


class StreamStalledError(Exception):
    """The CLI produced no stdout for the idle window; one fresh subprocess may recover it."""
    retryable = True
    max_retries = 1

    def __init__(self, cli: str, timeout_s: float, *, stage: LifecycleStage | None = None,
                 pre_call: bool = False) -> None:
        if stage is not None and stage.startswith("launch_"):
            message = (f"{cli} CLI did not finish launching within {timeout_s:g}s during {stage}; "
                       "the subprocess was terminated.")
        else:
            phase = f" during {stage}" if stage else ""
            message = (f"{cli} CLI produced no output for {timeout_s:g}s{phase}; the stream is stalled. The "
                       f"subprocess was terminated. Set {STREAM_IDLE_TIMEOUT_ENV} to widen the window (0 disables "
                       "idle detection entirely).")
        super().__init__(message)
        self.cli, self.timeout_s, self.stage, self.pre_call = cli, timeout_s, stage, pre_call


def pre_call_launch_stage(
    error: StreamStalledError, *, saw_line: bool, ready: bool, bound: bool,
) -> LifecycleStage | None:
    """Classify a pre-provider launch stall regardless of whether a collector is bound."""
    if error.stage == "launch_process_start":
        return "launch_process_start"
    if not saw_line:
        return "launch_first_line"
    return "launch_ready" if bound and not ready else None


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

    def decode(self, line: str) -> Iterable[AgentEvent]:
        """Events for one stripped stdout line; raises to stop the invocation."""

    def closing(self) -> None:
        """Revoke host authority before the process is torn down."""

    def finalize(self, status: ExitStatus) -> Iterable[AgentEvent]:
        """Terminal events after exit and cleanup; raises for an unsuccessful outcome."""

    def failed(self, error: Exception, status: ExitStatus) -> Iterable[AgentEvent]:
        """Diagnostics for an invocation ending in *error*, which the driver re-raises unless this raises."""


def process_exit_message(display: str, returncode: int, lines: list[str]) -> str:
    """Render an exit with the last ten captured lines, or a no-output fallback."""
    shown = lines[-10:]
    detail = (f"\n{display} CLI output (last {len(shown)} non-JSON lines):\n" + "\n".join(shown) if shown
              else f"\n(no non-JSON output captured — {display.lower()} may have crashed before writing to stdout)")
    return f"{display} CLI exited with return code {returncode}.{detail}"


class CliProcess:
    """One spawned child: decoded stdout lines, a redacted stderr ring, reap and idempotent teardown."""

    def __init__(self, cli: str, spec: SpawnSpec, lifecycle: LifecycleCollector) -> None:
        self.cli, self._spec, self.lifecycle = cli, spec, lifecycle
        self.excerpt: deque[str] = deque(maxlen=_EXCERPT_LINES)
        self.proc: asyncio.subprocess.Process | None = None
        self._drain: asyncio.Task[None] | None = None
        self._in_key = self._in_backtrace = False
        self._closed: asyncio.Future[bool] | None = None
        self._spawn: asyncio.Task[asyncio.subprocess.Process] | None = None
        self._late_spawn: asyncio.Task[asyncio.subprocess.Process] | None = None
        self._late_cleanup_timeout_s: float | None = None
        self._on_late_settled: Callable[[], None] | None = None
        self._late_reaps: set[asyncio.Task[None]] = set()

    @property
    def has_pending_late_spawn(self) -> bool:
        return self._late_spawn is not None or bool(self._late_reaps)

    def on_late_settled(self, callback: Callable[[], None]) -> None:
        if not self.has_pending_late_spawn:
            callback()
        else:
            self._on_late_settled = callback

    def _notify_late_settled(self) -> None:
        if not self.has_pending_late_spawn and self._on_late_settled is not None:
            callback, self._on_late_settled = self._on_late_settled, None
            callback()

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

    async def _await_spawn(self, spawn: asyncio.Task[asyncio.subprocess.Process],
                           timeout_s: float | None) -> asyncio.subprocess.Process:
        async with asyncio.timeout(timeout_s):
            return await asyncio.shield(spawn)

    def _spawn_stalled(self, timeout_s: float) -> StreamStalledError:
        return StreamStalledError(self.cli, timeout_s, stage="launch_process_start", pre_call=True)

    async def start(self, timeout_s: float | None = None) -> None:
        if timeout_s is not None and timeout_s <= 0:
            raise self._spawn_stalled(0)
        spec = self._spec
        spawn = asyncio.create_task(asyncio.create_subprocess_exec(
            *spec.argv, stdin=asyncio.subprocess.PIPE if spec.stdin is not None else asyncio.subprocess.DEVNULL,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.STDOUT if spec.merge_stderr else asyncio.subprocess.PIPE,
            start_new_session=True, limit=STDOUT_LIMIT_BYTES, env=spec.env,
            cwd=None if spec.cwd is None else str(spec.cwd)))
        self._spawn = spawn
        try:
            self.proc = await self._await_spawn(spawn, timeout_s)
        except TimeoutError as exc:
            spawn.cancel()
            raise self._spawn_stalled(timeout_s or 0) from exc
        except asyncio.CancelledError:
            # A spawn that completes after cancellation is still this invocation's child to reap.
            with anyio.CancelScope(shield=True), contextlib.suppress(Exception):
                self.proc = await spawn
                self.lifecycle.process_started()
            raise
        self.lifecycle.process_started()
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
            self.lifecycle.line()
            yield raw.decode(errors="replace").strip()  # invalid UTF-8 becomes a malformed line, not a crash
        self.lifecycle.eof()

    async def reap(self, timeout_s: float | None) -> int:
        """The actual exit code; a TimeoutError means the child outlived the allowance."""
        assert self.proc is not None
        async with asyncio.timeout(timeout_s):
            returncode = await observe_process_exit(self.proc)
            await self.proc.wait()
        self.lifecycle.exited(returncode)
        return returncode

    async def _reclaim_spawn(self) -> None:
        if self.proc is not None or self._spawn is None:
            return
        try:
            self.proc = await asyncio.shield(self._spawn)
            self.lifecycle.process_started()
        except asyncio.CancelledError:
            if not self._spawn.cancelled():
                raise
        except Exception:  # noqa: BLE001 - a failed late spawn leaves no child to reap
            pass
        if self._spawn.done():
            self._spawn = None

    async def _reclaim_before_close(self, cleanup_timeout_s: float | None) -> None:
        if self._spawn is not None and cleanup_timeout_s is None:
            with contextlib.suppress(TimeoutError):
                async with asyncio.timeout(0.0):
                    await self._reclaim_spawn()
        else:
            await self._reclaim_spawn()

    async def _terminate_late(self, proc: asyncio.subprocess.Process) -> None:
        try:
            await terminate_process(proc, cleanup_timeout_s=self._late_cleanup_timeout_s)
        finally:
            if proc.returncode is not None:
                self.lifecycle.exited(proc.returncode)

    def _reap_done(self, done: asyncio.Task[None]) -> None:
        if done not in self._late_reaps:
            return
        self._late_reaps.discard(done)
        if not done.cancelled() and (exc := done.exception()) is not None:
            _logger.warning("late spawn cleanup failed for %s: %s", self.cli, exc)
        self._notify_late_settled()

    def _on_late_spawn_done(self, task: asyncio.Task[asyncio.subprocess.Process]) -> None:
        if self._late_spawn is not task:
            return
        self._late_spawn = None
        if task.cancelled() or task.exception() is not None:
            self._notify_late_settled()
            return
        proc = task.result()
        self.proc = proc
        self.lifecycle.process_started()
        reaper = asyncio.get_running_loop().create_task(self._terminate_late(proc))
        self._late_reaps.add(reaper)
        reaper.add_done_callback(self._reap_done)

    def _arm_late_spawn_cleanup(self, cleanup_timeout_s: float | None) -> None:
        if self.proc is not None or self._spawn is None:
            return
        spawn, self._spawn = self._spawn, None
        self._late_spawn = spawn
        self._late_cleanup_timeout_s = cleanup_timeout_s
        if spawn.done():
            self._on_late_spawn_done(spawn)
        else:
            spawn.add_done_callback(self._on_late_spawn_done)

    async def await_late_cleanup(self) -> None:
        """Await any pending late spawn (cancelling if not yet cancelled) and its termination/reap task."""
        if (spawn := self._late_spawn) is not None:
            if not spawn.cancelling():
                spawn.cancel()
            await asyncio.gather(spawn, return_exceptions=True)
            self._on_late_spawn_done(spawn)
        if self._late_reaps:
            reaps = list(self._late_reaps)
            await asyncio.gather(*reaps, return_exceptions=True)
            for reaper in reaps:
                self._reap_done(reaper)

    async def close(self, cleanup_timeout_s: float | None) -> bool:
        """Terminate, reap and join the stderr drain once; True when cleanup outlived its allowance."""
        if self._closed is not None:
            return await asyncio.shield(self._closed)
        self._closed = asyncio.get_running_loop().create_future()
        expired = False
        with anyio.CancelScope(shield=True):
            try:
                async with asyncio.timeout(cleanup_timeout_s):
                    await self._reclaim_before_close(cleanup_timeout_s)
                    if self.proc is not None:
                        await terminate_process(self.proc, cleanup_timeout_s=cleanup_timeout_s)
                    if self._drain is not None:
                        await asyncio.gather(self._drain, return_exceptions=True)
            except TimeoutError:
                expired = True  # recorded by the driver after the codec names any earlier expiry
            self._arm_late_spawn_cleanup(cleanup_timeout_s)
            if self.returncode is not None:
                self.lifecycle.exited(self.returncode)
        self._closed.set_result(expired)
        return expired


class SubprocessJsonlDriver:
    """Run one adapter's CLI invocations and own their live processes for shutdown."""

    def __init__(self, cli: str) -> None:
        self.cli = cli
        self._live: set[CliProcess] = set()

    async def run(self, codec: CliCodec) -> AsyncGenerator[AgentEvent]:
        """Spawn, decode, reap, tear down and finalize one invocation."""
        process = CliProcess(self.cli, codec.spec, attempt_lifecycle())
        self._live.add(process)
        try:
            await process.start(codec.line_timeout())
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
            if await process.close(codec.cleanup_timeout_s):
                process.lifecycle.expiry("cleanup")
            process.on_late_settled(lambda: self._live.discard(process))

    async def probe(self, argv: list[str], env: dict[str, str], *, cwd: Path | None,
                    timeout_s: float) -> tuple[int | None, list[str]]:
        """Run one short command such as ``--version``: its exit code (None on timeout) and nonempty lines."""
        process = CliProcess(argv[0], SpawnSpec(argv, env, cwd), LifecycleCollector(attempt=0, started_at=0.0))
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
        # A still-spawning process is left to its own invocation: closing it now would cache an empty close.
        all_live = list(self._live)
        live = [process for process in all_live if process.proc is not None]
        await cancel_processes([process.proc for process in live if process.proc is not None])
        with anyio.CancelScope(shield=True):
            for process in live:
                await process.close(None)
            for process in all_live:
                if process.has_pending_late_spawn:
                    await process.await_late_cleanup()
