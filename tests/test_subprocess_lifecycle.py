"""Real-path test for subprocess termination: process-group reaping and fd release."""

import asyncio
import contextlib
import os
import signal
import sys
from pathlib import Path

from daydream.process_teardown import terminate_process
from tests.harness.fake_cli_process import wait_for_process_group_gone

_PAUSE_FOREVER = "import signal\nwhile True:\n    signal.pause()\n"


def _fd_count() -> int:
    return len(list(Path("/dev/fd").iterdir()))


async def _wait_for_fd_baseline(baseline: int, *, timeout_s: float = 30.0) -> None:
    deadline = (loop := asyncio.get_running_loop()).time() + timeout_s
    while _fd_count() != baseline:
        if loop.time() > deadline:
            raise TimeoutError(f"fd count did not return to baseline {baseline}")
        await asyncio.sleep(0.01)


async def test_terminate_reaps_the_group_without_waiting_for_an_escaped_pipe_writer() -> None:
    """Teardown reaps the child's whole group, not just the direct child, and repeats safely; the direct
    child's exit bounds cleanup even when an escaped writer outside the group retains stdout."""
    child = (
        "import signal, subprocess, sys\n"
        "signal.signal(signal.SIGTERM, signal.SIG_IGN)\n"
        f"subprocess.Popen([sys.executable, '-c', {_PAUSE_FOREVER!r}])\n"
        f"writer = subprocess.Popen([sys.executable, '-c', {_PAUSE_FOREVER!r}], start_new_session=True)\n"
        "print(writer.pid, flush=True)\n"
        "while True:\n"
        "    signal.pause()\n"
    )
    base = _fd_count()
    proc = await asyncio.create_subprocess_exec(
        sys.executable, "-c", child, stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.STDOUT, start_new_session=True,
    )
    assert proc.stdout is not None
    async with asyncio.timeout(30):
        writer_pid = int(await proc.stdout.readline())
    # Zero TERM grace escalates immediately to SIGKILL; escaped writer blocks forever until finally.
    cleanup = asyncio.create_task(terminate_process(proc, timeout=0.0, cleanup_timeout_s=15))
    try:
        async with asyncio.timeout(30):
            await asyncio.shield(cleanup)
        assert proc.returncode == -signal.SIGKILL
        await wait_for_process_group_gone(proc.pid)
        await terminate_process(proc)  # cancel + finally may both close the same process
        await _wait_for_fd_baseline(base)
    finally:
        # The escaped session intentionally cannot be cleaned by killpg(proc.pid).
        # Release it even when the baseline remains blocked in proc.wait().
        with contextlib.suppress(ProcessLookupError):
            os.killpg(writer_pid, signal.SIGKILL)
        async with asyncio.timeout(30):
            await cleanup
