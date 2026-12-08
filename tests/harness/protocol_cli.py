"""External, stdlib-only CLI fixtures that exercise real adapter transports.

The installer copies this module into a disposable executable with its configuration
embedded, not passed through the model's environment or prompt. Block mode publishes its
pid through an ``entered`` FIFO and waits on ``release`` before answering.
"""

import contextlib
import json
import os
import select
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

_FIXTURE_CONFIG: dict[str, Any] = globals().get("_FIXTURE_CONFIG", {})


@dataclass(frozen=True)
class ProtocolCli:
    bin_dir: Path
    observations: Path
    entered: Path

    def read_observations(self) -> list[dict[str, Any]]:
        return [json.loads(path.read_text(encoding="utf-8")) for path in sorted(self.observations.glob("*.json"))]


def install_protocol_cli(
    root: Path, backend: Literal["codex", "pi"], *, response_mode: Literal["success", "block"] = "success",
) -> ProtocolCli:
    root = root.resolve()
    bin_dir, observations = root / "bin", root / "observations"
    bin_dir.mkdir(parents=True)
    observations.mkdir()
    if response_mode == "block":
        os.mkfifo(root / "entered", mode=0o600)
        os.mkfifo(root / "release", mode=0o600)
    executable = bin_dir / backend
    config = {"root": str(root), "backend": backend, "response_mode": response_mode}
    executable.write_text(
        f"#!{sys.executable}\n_FIXTURE_CONFIG = {config!r}\n" + Path(__file__).read_text(encoding="utf-8"),
        encoding="utf-8",
    )
    executable.chmod(0o700)
    return ProtocolCli(bin_dir, observations, root / "entered")


async def wait_for_entered(fixture: ProtocolCli, timeout_s: float = 30.0) -> int:
    """Return the pid the blocked invocation publishes; the timeout only guards against a hang."""
    import anyio  # noqa: PLC0415 - the copied executable stays stdlib-only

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


def _observe(path: Path, outcome: str) -> None:
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps({"response_mode": _FIXTURE_CONFIG["response_mode"], "pid": os.getpid(),
                                     "process_outcome": outcome}), encoding="utf-8")
    temporary.replace(path)


def _emit(*events: dict[str, Any]) -> None:
    for event in events:
        print(json.dumps(event), flush=True)


def _emit_backend_events(backend: str, model: str) -> None:
    text = "CURRENT_REASONING_CANARY"
    if backend == "codex":
        _emit({"type": "thread.started", "thread_id": "fixture-thread"},
              {"type": "item.started", "item": {"type": "agent_message", "id": "msg-1", "content": []}},
              {"type": "item.completed", "item": {
                  "type": "agent_message", "id": "msg-1", "content": [{"type": "text", "text": text}]}},
              {"type": "turn.completed", "usage": {"input_tokens": 10, "output_tokens": 5}})
        return
    message = {"role": "assistant", "content": [{"type": "text", "text": text}],
               "model": model, "provider": "nous", "timestamp": 1700000000000}
    completed = {**message, "usage": {"input": 10, "output": 5, "cacheRead": 0}, "stopReason": "stop"}
    _emit({"type": "session", "sessionId": "fixture-pi-session"}, {"type": "agent_start"}, {"type": "turn_start"},
          {"type": "message_start", "message": message}, {"type": "message_end", "message": completed},
          {"type": "turn_end", "message": completed}, {"type": "agent_end", "messages": []},
          {"type": "agent_settled"})


def _run_cli() -> int:
    root, backend, mode = Path(_FIXTURE_CONFIG["root"]), _FIXTURE_CONFIG["backend"], _FIXTURE_CONFIG["response_mode"]
    sys.stdin.buffer.read()
    path = root / "observations" / f"{time.monotonic_ns():020d}-{backend}-{os.getpid()}.json"
    _observe(path, "entered")
    if mode == "block":
        with (root / "entered").open("wb", buffering=0) as entered_fifo:
            entered_fifo.write(f"{os.getpid()}\n".encode("ascii"))
        with (root / "release").open("r", encoding="utf-8") as release:
            release.read()
    argv = sys.argv[1:]
    _emit_backend_events(backend, argv[argv.index("--model") + 1] if "--model" in argv else "fixture-model")
    _observe(path, mode)
    return 0


if __name__ == "__main__":
    raise SystemExit(_run_cli())
