"""Shielded process-group teardown shared by native CLIs, Git and test commands.

Children run with ``start_new_session=True``, so pgid == pid. The group is signalled
before the direct child dies (macOS may deny signalling orphaned grandchildren, which
would retain pipe writers), and pipes are closed explicitly because surviving writers
can prevent StreamReader EOF. Teardown is shielded from level-triggered AnyIO
cancellation; otherwise a cancelled generator's first await can abort the reap.
"""

from __future__ import annotations

import asyncio
import contextlib
import os
import signal

import anyio

# Grace between SIGTERM and SIGKILL; a cooperative CLI exits long before it.
TERMINATE_GRACE_S = 5.0


class ProcessCleanupTimeout(TimeoutError):
    """The direct child's exit/join did not finish within bounded cleanup."""


async def observe_process_exit(proc: asyncio.subprocess.Process) -> int:
    """Poll the public returncode: a ``Process.wait()`` waiter can outlive the exit until inherited pipes close."""
    while proc.returncode is None:
        await asyncio.sleep(0.01)
    return proc.returncode


def _signal_group(proc: asyncio.subprocess.Process, sig: int) -> None:
    pid = getattr(proc, "pid", None)  # test doubles may carry no integer pid
    if isinstance(pid, int):
        with contextlib.suppress(ProcessLookupError, PermissionError):
            os.killpg(pid, sig)


def _close_pipes(proc: asyncio.subprocess.Process, *, close_transport: bool = True) -> None:
    """Close the fd-owning transport and stdin, even without StreamReader EOF.

    Closing the transport calls ``Popen.poll()``, which can reap a killed child before
    asyncio's watcher and turn its status into 255, so a pending exit closes only the pipes.
    """
    transport = getattr(proc, "_transport", None)
    pipes = [transport] if close_transport else [transport and transport.get_pipe_transport(fd) for fd in (0, 1, 2)]
    for pipe in pipes:
        if pipe is not None:
            pipe.close()
    if proc.stdin is not None:
        proc.stdin.close()


async def _escalate(proc: asyncio.subprocess.Process, grace: float) -> None:
    with contextlib.suppress(ProcessLookupError):
        proc.terminate()
    try:
        async with asyncio.timeout(grace):
            await observe_process_exit(proc)
    except TimeoutError:
        _signal_group(proc, signal.SIGKILL)
        with contextlib.suppress(ProcessLookupError):
            proc.kill()
        # An escaped writer must not keep asyncio's exit waiter alive.
        _close_pipes(proc, close_transport=False)
        await observe_process_exit(proc)


async def terminate_process(proc: asyncio.subprocess.Process, timeout: float | None = None, *,
                            cleanup_timeout_s: float | None = None) -> None:
    """Idempotent SIGTERM, grace, SIGKILL, reap and pipe close of one process group.

    A zero grace requests immediate escalation, not zero time to observe the exit.
    Raises ProcessCleanupTimeout when the whole allowance expires.
    """
    grace = TERMINATE_GRACE_S if timeout is None else timeout
    allowance = max(0.1, grace * 2) if cleanup_timeout_s is None else cleanup_timeout_s
    with anyio.CancelScope(shield=True):
        try:
            async with asyncio.timeout(allowance):
                _signal_group(proc, signal.SIGTERM)
                if proc.returncode is None:
                    await _escalate(proc, min(grace, allowance / 2))
                _signal_group(proc, signal.SIGKILL)
                await proc.wait()
        except TimeoutError as exc:
            raise ProcessCleanupTimeout("process exit/join allowance expired during cleanup") from exc
        finally:
            _signal_group(proc, signal.SIGKILL)
            _close_pipes(proc)


async def cancel_processes(processes: list[asyncio.subprocess.Process]) -> None:
    """Shield and join teardown of a process snapshot, releasing all groups and pipes."""
    with anyio.CancelScope(shield=True):
        await asyncio.gather(*(terminate_process(process) for process in list(processes)))
