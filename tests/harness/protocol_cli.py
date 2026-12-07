"""External, stdlib-only CLI fixtures that exercise real adapter transports.

The installer copies this module into a disposable executable. Observation
configuration is embedded there, not passed through the model's environment or
prompt. Only test canary booleans and hashes are recorded, never file contents.
"""

import hashlib
import json
import os
import sys
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

_FIXTURE_CONFIG: dict[str, Any] = globals().get("_FIXTURE_CONFIG", {})


@dataclass(frozen=True)
class ProtocolCli:
    bin_dir: Path
    executable: Path
    observations: Path
    entered: Path
    release: Path
    _entered_lock: threading.Lock = field(default_factory=threading.Lock, compare=False, repr=False)
    _entered_buf: bytearray = field(default_factory=bytearray, compare=False, repr=False)
    _observed_pids: list[int] = field(default_factory=list, compare=False, repr=False)
    _unreleased_pids: list[int] = field(default_factory=list, compare=False, repr=False)

    def read_observations(self) -> list[dict[str, Any]]:
        return [json.loads(path.read_text(encoding="utf-8")) for path in sorted(self.observations.glob("*.json"))]


def install_protocol_cli(
    root: Path, backend: Literal["codex", "pi", "osprey"], *, response_mode: Literal["success", "block"] = "success",
) -> ProtocolCli:
    """Install a real executable; block mode handshakes through entered/release FIFOs."""
    root = root.resolve()
    bin_dir, observations = root / "bin", root / "observations"
    bin_dir.mkdir(parents=True)
    observations.mkdir()
    entered, release = root / "entered", root / "release"
    if response_mode == "block":
        os.mkfifo(entered, mode=0o600)
        os.mkfifo(release, mode=0o600)
    executable = bin_dir / backend
    config = {"root": str(root), "backend": backend, "response_mode": response_mode}
    executable.write_text(
        f"#!{sys.executable}\n_FIXTURE_CONFIG = {config!r}\n" + Path(__file__).read_text(encoding="utf-8"),
        encoding="utf-8",
    )
    executable.chmod(0o700)
    return ProtocolCli(bin_dir, executable, observations, entered, release)


def _atomic_observation(path: Path, payload: dict[str, Any]) -> None:
    temporary = path.with_suffix(f".{os.getpid()}.tmp")
    temporary.write_text(json.dumps(payload, sort_keys=True), encoding="utf-8")
    os.replace(temporary, path)


def _cwd_observation(cwd: Path) -> dict[str, Any]:
    source_canary = False
    count = 0
    truncated = False
    pending = [cwd]
    while pending and not truncated:
        with os.scandir(pending.pop()) as children:
            for entry in children:
                if count >= 256:
                    truncated = True
                    break
                count += 1
                if entry.is_dir(follow_symlinks=False):
                    pending.append(Path(entry.path))
                elif entry.is_file(follow_symlinks=False):
                    with Path(entry.path).open("rb") as handle:
                        payload = handle.read(131_073)
                    if len(payload) > 131_072:
                        truncated = True
                    else:
                        source_canary = source_canary or b"SOURCE_CANARY" in payload
    return {"cwd_canaries": {"SOURCE_CANARY": source_canary}, "walk_truncated": truncated}


def _observed_argv(backend: str, argv: list[str]) -> list[str]:
    """Admit known fixture flags only; omit content-bearing option values."""
    switches = frozenset({"codex": "exec --experimental-json",
        "pi": "--no-session --no-skills --no-tools --no-extensions",
        "osprey": "agent --events-jsonl --sandbox --read-only --ultracode"
                  " --atif-system-prompt-plaintext --immutable-runtime-surface"
                  " --compress-context=true --compress-context=false",
    }[backend].split())
    values = frozenset({"codex": "--model --sandbox --cd --output-schema resume",
        "pi": "--mode --model --provider --thinking --tools --session-id --extension",
        "osprey": "--model --toolset --temperature --atif-output --turn-timeout"
                  " --stream-idle-timeout-secs --streaming-timeout-secs --empty-completion-threshold"
                  " --driver-max-retries --approval --allowed-root --compress-min-bytes"
                  " --tool-result-cap --tool-result-head --tool-result-tail --tool-result-max-lines"
                  " --tool-result-raw-dir --retry-failure-threshold --no-progress-family-threshold"
                  " --no-progress-family-window --no-progress-artifact-threshold"
                  " --no-progress-suppression-window --fork-from --resume --output-schema"
                  " --max-subagents --llm-rpm --effort --observation-budget-update-bytes"
                  " --observation-budget-inline-bytes --observation-budget-admission-bytes",
    }[backend].split())
    content = frozenset(
        {"codex": "-c", "pi": "--append-system-prompt --system-prompt", "osprey": "--persona --var"}[backend].split()
    )
    recorded: list[str] = []
    index = 0
    while index < len(argv):
        flag = argv[index]
        if flag in switches:
            recorded.append(flag)
            index += 1
        elif flag in values | content and index + 1 < len(argv):
            recorded.extend([flag, "[content omitted]" if flag in content else argv[index + 1]])
            index += 2
        else:
            raise ValueError("unsupported or incomplete fixture argument")
    return recorded


def _option(argv: list[str], name: str, default: str) -> str:
    return argv[argv.index(name) + 1] if name in argv else default


def _emit(event: dict[str, Any]) -> None:
    print(json.dumps(event), flush=True)


def _emit_backend_events(backend: str, model: str) -> None:
    text = "CURRENT_REASONING_CANARY"
    if backend == "codex":
        _emit({"type": "thread.started", "thread_id": "fixture-thread"})
        _emit({"type": "item.started", "item": {"type": "agent_message", "id": "msg-1", "content": []}})
        _emit({"type": "item.completed", "item": {
            "type": "agent_message", "id": "msg-1", "content": [{"type": "text", "text": text}],
        }})
        _emit({"type": "turn.completed", "usage": {"input_tokens": 10, "output_tokens": 5}})
    elif backend == "pi":
        message = {"role": "assistant", "content": [{"type": "text", "text": text}],
                   "model": model, "provider": "nous", "timestamp": 1700000000000}
        completed = {**message, "usage": {"input": 10, "output": 5, "cacheRead": 0}, "stopReason": "stop"}
        pi_events: tuple[dict[str, Any], ...] = (
            {"type": "session", "sessionId": "fixture-pi-session"}, {"type": "agent_start"}, {"type": "turn_start"},
            {"type": "message_start", "message": message}, {"type": "message_end", "message": completed},
            {"type": "turn_end", "message": completed}, {"type": "agent_end", "messages": []},
            {"type": "agent_settled"},
        )
        for event in pi_events:
            _emit(event)
    else:
        osprey_events: tuple[dict[str, Any], ...] = (
            {"event": "protocol", "version": 2},
            {"event": "session_start", "session_id": "fixture-osprey-session",
             "started_at": "2026-09-06T00:00:00Z", "model": model, "provider": "fixture-provider"},
            {"event": "turn_start", "turn_id": "turn-1", "timestamp": "2026-09-06T00:00:00Z"},
            {"event": "text_delta", "content": text},
            {"event": "turn_end", "turn_id": "turn-1", "usage_reported": True, "duration_ms": 1,
             "prompt_tokens": 10, "completion_tokens": 5, "cached_tokens": 0, "thinking_tokens": 0,
             "cost_usd": None, "model": model},
            {"event": "session_end", "total_turns": 1, "session_wallclock_ms": 1, "total_cost_usd": None,
             "total_prompt_tokens": 10, "total_completion_tokens": 5, "total_cached_tokens": 0,
             "total_cache_write_tokens": 0, "total_thinking_tokens": 0, "total_oom_kills": 0,
             "p50_turn_ms": 1, "p99_turn_ms": 1, "avg_turn_cost_usd": None, "structured_output": None,
             "outcome": "completed", "verification": None, "exit_code": 0},
        )
        for event in osprey_events:
            _emit(event)


def _run_cli() -> int:
    config = _FIXTURE_CONFIG
    root, backend, mode = Path(config["root"]), config["backend"], config["response_mode"]
    argv = sys.argv[1:]
    stdin = sys.stdin.buffer.read()
    piped_prompt = backend == "codex" or (backend == "pi" and bool(stdin))
    prompt = stdin.decode("utf-8") if piped_prompt else argv[-1]
    if backend == "pi" and not piped_prompt and prompt.startswith("@"):
        prompt = Path(prompt[1:]).read_text(encoding="utf-8")
    cwd = Path(_option(argv, "--cd", str(Path.cwd()))).resolve()
    observation = {
        "response_mode": mode, "pid": os.getpid(),
        "argv": _observed_argv(backend, argv if piped_prompt else argv[:-1]),
        "inherited_cwd": str(Path.cwd()), "effective_cwd": str(cwd),
        "stdin_bytes": len(stdin), "prompt_sha256": hashlib.sha256(prompt.encode()).hexdigest(),
        "process_outcome": "entered", **_cwd_observation(cwd),
    }
    path = root / "observations" / f"{time.monotonic_ns():020d}-{backend}-{os.getpid()}.json"
    _atomic_observation(path, observation)
    if mode == "block":
        with (root / "entered").open("wb", buffering=0) as entered_fifo:
            entered_fifo.write(f"{os.getpid()}\n".encode("ascii"))
        with (root / "release").open("r", encoding="utf-8") as release:
            release.read()
    _emit_backend_events(backend, _option(argv, "--model", "fixture-model"))
    observation["process_outcome"] = mode
    _atomic_observation(path, observation)
    return 0


if __name__ == "__main__":
    raise SystemExit(_run_cli())
