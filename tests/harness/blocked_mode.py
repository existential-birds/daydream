"""Await a blocked-mode protocol fixture's ``entered`` FIFO from the test body."""

from __future__ import annotations

import contextlib
import os
import select
import time
from typing import TYPE_CHECKING

import anyio

if TYPE_CHECKING:
    from tests.harness.protocol_cli import ProtocolCli


async def wait_for_entered(fixture: ProtocolCli, timeout_s: float = 30.0) -> int:
    """Return the pid the blocked invocation publishes; the timeout only guards against a hang."""
    stop_r, stop_w = os.pipe()

    def _wait() -> int:
        deadline, buffer = time.monotonic() + timeout_s, bytearray()
        entered = os.open(fixture.entered, os.O_RDWR | os.O_NONBLOCK)
        try:
            while b"\n" not in buffer:
                remaining = deadline - time.monotonic()
                ready = select.select([entered, stop_r], [], [], max(remaining, 0))[0]
                if remaining <= 0 or not ready or stop_r in ready:
                    raise AssertionError("blocked protocol invocation never published entered")
                with contextlib.suppress(BlockingIOError):
                    buffer.extend(os.read(entered, 4096))
        finally:
            os.close(entered)
            os.close(stop_r)
        return int(buffer.partition(b"\n")[0].decode("ascii").strip())

    try:
        return await anyio.to_thread.run_sync(_wait, abandon_on_cancel=True)
    finally:
        os.close(stop_w)
