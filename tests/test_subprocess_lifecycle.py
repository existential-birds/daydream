"""Real-path tests for subprocess termination: process-group reaping and fd release."""

import asyncio
import contextlib
import os
import signal
import sys

from daydream.process_teardown import cancel_processes, terminate_process
from tests.harness.fake_cli_process import (
    fd_count,
    wait_for_fd_baseline,
    wait_for_process_group_gone,
)

_PAUSE_FOREVER = "import signal\nwhile True:\n    signal.pause()\n"
# A group leader whose same-group child also holds the pipe until signalled.
_GROUP_HOLDER = (
    f"import signal, subprocess, sys; subprocess.Popen([sys.executable, '-c', {_PAUSE_FOREVER!r}]); "
    "print('UP', flush=True)\nwhile True:\n    signal.pause()\n"
)


async def test_cancel_processes_kills_groups_and_releases_fds() -> None:
    """Cancellation reaps every tracked process group, not just direct children; teardown may repeat."""
    base = fd_count()
    procs = []
    for _ in range(2):
        proc = await asyncio.create_subprocess_exec(
            sys.executable, "-c", _GROUP_HOLDER, stdin=asyncio.subprocess.PIPE, stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.STDOUT, start_new_session=True,
        )
        assert proc.stdout is not None
        assert await proc.stdout.readline() == b"UP\n"
        procs.append(proc)
    pgids = [os.getpgid(p.pid) for p in procs]
    assert pgids == [p.pid for p in procs]
    await cancel_processes(procs)
    for pgid in pgids:
        await wait_for_process_group_gone(pgid)
    await terminate_process(procs[0])  # cancel + finally may both close the same process
    await wait_for_fd_baseline(base)


async def test_terminate_process_does_not_wait_for_escaped_pipe_writer() -> None:
    """Actual direct-child exit bounds cleanup even when an escaped writer retains stdout."""
    child = (
        "import signal, subprocess, sys\n"
        "signal.signal(signal.SIGTERM, signal.SIG_IGN)\n"
        f"writer = subprocess.Popen([sys.executable, '-c', {_PAUSE_FOREVER!r}], start_new_session=True)\n"
        "print(writer.pid, flush=True)\n"
        "while True:\n"
        "    signal.pause()\n"
    )
    base = fd_count()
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
        await wait_for_fd_baseline(base)
    finally:
        # The escaped session intentionally cannot be cleaned by killpg(proc.pid).
        # Release it even when the baseline remains blocked in proc.wait().
        with contextlib.suppress(ProcessLookupError):
            os.killpg(writer_pid, signal.SIGKILL)
        async with asyncio.timeout(30):
            await cleanup
