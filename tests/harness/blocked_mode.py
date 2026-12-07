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
        try:
            chunk = os.read(fd, 4096)
        except BlockingIOError:
            continue
        if chunk:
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
        deadline = time.monotonic() + timeout_s
        entered_fd: int | None = None
        try:
            entered_fd = os.open(fixture.entered, os.O_RDWR | os.O_NONBLOCK)
            for index in range(expected_pids):
                with fixture._entered_lock:
                    if select.select([stop_r], [], [], 0)[0]:
                        return
                    if fixture._unreleased_pids:
                        fixture._unreleased_pids.pop(0)
                    else:
                        pid = _read_entered_pid(
                            entered_fd, fixture._entered_buf, stop_fd=stop_r, deadline=deadline,
                        )
                        if pid is None:
                            return
                        fixture._observed_pids.append(pid)
                if index == 0 and replacement is not None:
                    replacement[0].write_bytes(replacement[1])
                with fixture.release.open("wb", buffering=0) as fifo:
                    fifo.write(b"release")
        except BaseException as exc:  # surfaced by the test body
            failures.append(exc)
        finally:
            if entered_fd is not None:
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
    if fixture._observed_pids:
        return fixture._observed_pids[-1]
    stop_r, stop_w = os.pipe()

    def _wait() -> int:
        deadline = time.monotonic() + timeout_s
        try:
            remaining = deadline - time.monotonic()
            if remaining <= 0 or not fixture._entered_lock.acquire(timeout=remaining):
                raise TimeoutError("blocked protocol invocation never published entered")
            try:
                if fixture._observed_pids:
                    return fixture._observed_pids[-1]
                entered_fd = os.open(fixture.entered, os.O_RDWR | os.O_NONBLOCK)
                try:
                    pid = _read_entered_pid(
                        entered_fd, fixture._entered_buf, stop_fd=stop_r, deadline=deadline,
                    )
                finally:
                    os.close(entered_fd)
                if pid is None:
                    raise TimeoutError("blocked protocol invocation never published entered")
                fixture._observed_pids.append(pid)
                fixture._unreleased_pids.append(pid)
                return pid
            finally:
                fixture._entered_lock.release()
        finally:
            os.close(stop_r)

    try:
        return await anyio.to_thread.run_sync(_wait, abandon_on_cancel=True)
    except TimeoutError as exc:
        raise AssertionError("blocked protocol invocation never published entered") from exc
    finally:
        os.close(stop_w)
