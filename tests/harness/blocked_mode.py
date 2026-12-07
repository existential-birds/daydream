"""Drive a blocked-mode protocol fixture from the test body via its entered/release FIFOs."""

from __future__ import annotations

import os
import select
import threading
import time
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import TYPE_CHECKING

import anyio

if TYPE_CHECKING:  # pragma: no cover - import cycle guard for the fixture type
    from tests.harness.protocol_cli import ProtocolCli


def _read_entered_pid(fd: int, buf: bytearray, *, stop_fd: int, deadline: float) -> int | None:
    """Wait on the ``entered`` FIFO for one PID line; return ``None`` if stopped."""
    while b"\n" not in buf:
        remaining = deadline - time.monotonic()
        if remaining <= 0 or not (ready := select.select([fd, stop_fd], [], [], remaining)[0]):
            raise TimeoutError("blocked protocol invocation did not enter")
        if stop_fd in ready:
            return None
        if chunk := os.read(fd, 4096):
            buf.extend(chunk)
    line, _, rest = buf.partition(b"\n")
    buf[:] = rest
    return int(line.decode("ascii").strip())


@contextmanager
def blocking_releaser(
    fixture: ProtocolCli, expected_pids: int, *, replacement: tuple[Path, bytes] | None = None,
    timeout_s: float = 30, join_timeout_s: float = 30, name: str = "protocol-cli-releaser",
) -> Iterator[threading.Thread]:
    """Release each blocked invocation through the FIFOs; surface thread failures on exit."""
    stop_r, stop_w = os.pipe()
    failures: list[BaseException] = []

    def _run() -> None:
        buf = bytearray()
        deadline = time.monotonic() + timeout_s
        entered_fd = os.open(fixture.entered, os.O_RDWR | os.O_NONBLOCK)
        try:
            for index in range(expected_pids):
                if _read_entered_pid(entered_fd, buf, stop_fd=stop_r, deadline=deadline) is None:
                    return
                if index == 0 and replacement is not None:
                    replacement[0].write_bytes(replacement[1])
                with fixture.release.open("wb", buffering=0) as fifo:
                    fifo.write(b"release")
        except BaseException as exc:  # surfaced by the test body
            failures.append(exc)
        finally:
            os.close(entered_fd)
            os.close(stop_r)

    thread = threading.Thread(target=_run, name=name, daemon=True)
    thread.start()
    try:
        yield thread
    finally:
        os.close(stop_w)
        thread.join(timeout=join_timeout_s)
    assert not thread.is_alive(), f"releaser {name} did not stop"
    assert failures == [], f"releaser {name} failed: {failures[0]!r}"


async def wait_for_entered(fixture: ProtocolCli, timeout_s: float = 30.0) -> int:
    """Await the blocked fixture's ``entered`` FIFO; return its pid."""
    stop_r, stop_w = os.pipe()

    def _wait() -> int:
        entered_fd = os.open(fixture.entered, os.O_RDWR | os.O_NONBLOCK)
        try:
            pid = _read_entered_pid(entered_fd, bytearray(), stop_fd=stop_r, deadline=time.monotonic() + timeout_s)
        finally:
            os.close(entered_fd)
            os.close(stop_r)
        if pid is None:
            raise TimeoutError("blocked protocol invocation never published entered")
        return pid

    try:
        return await anyio.to_thread.run_sync(_wait, abandon_on_cancel=True)
    except TimeoutError as exc:
        raise AssertionError("blocked protocol invocation never published entered") from exc
    finally:
        os.close(stop_w)
