"""Adapters and their SDKs load lazily: only a fresh interpreter proves the module graph."""

from __future__ import annotations

import os
import subprocess
import sys
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from pathlib import Path

    import pytest

_MESSAGE = {"role": "assistant", "content": [{"type": "text", "text": "CURRENT_REASONING_CANARY"}], "model": "m"}
_DONE = {**_MESSAGE, "usage": {"input": 10, "output": 5}, "stopReason": "stop"}
_PI_ROWS = [{"type": "session", "sessionId": "s"}, {"type": "turn_start"},
            {"type": "message_start", "message": _MESSAGE}, {"type": "message_end", "message": _DONE},
            {"type": "turn_end", "message": _DONE}, {"type": "agent_settled"}]


def test_fresh_process_loads_only_the_selected_native_adapter(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """CLI help and run-start selection load only the selected adapters; Claude still loads when selected."""
    bin_dir, target = tmp_path / "bin", tmp_path / "repo"
    bin_dir.mkdir()
    target.mkdir()
    (bin_dir / "pi").write_text(f"#!{sys.executable}\nimport json, sys\nsys.stdin.read()\n" + "".join(
        f"print(json.dumps({row!r}))\n" for row in _PI_ROWS))
    (bin_dir / "pi").chmod(0o700)
    monkeypatch.setenv("PATH", f"{bin_dir}{os.pathsep}{os.environ['PATH']}")
    monkeypatch.setenv("PI_PROVIDER", "nous")
    monkeypatch.delenv("PI_API_KEY", raising=False)
    script = """
import asyncio
import contextlib
import io
import sys
from pathlib import Path

assert not any(name == "daydream" or name.startswith("daydream.") for name in sys.modules)
# Only the selected adapter may load an SDK.
sys.modules["claude_agent_sdk"] = None
# The host endpoint serves MCP only for an invocation that carries host tools.
sys.modules["mcp"] = sys.modules["uvicorn"] = None
# ATIF export is the separate daydream-atif package: recording and every evidence consumer run without it.
sys.modules["daydream_atif"] = sys.modules["harbor"] = None
MODULES = {"antigravity": "daydream_backend_antigravity", **{name: f"daydream.backends.{name}"
                                                             for name in ("claude", "codex", "pi")}}
ADAPTERS = set(MODULES.values())

def loaded():
    return ADAPTERS & set(sys.modules)

from daydream.cli import main
with contextlib.redirect_stdout(io.StringIO()):
    try:
        main(["--help"])
    except SystemExit as exc:
        assert exc.code == 0, exc.code
    else:
        raise AssertionError("--help returned")
assert loaded() == set(), loaded()
assert not {"daydream.system1", "daydream.review_system1", "daydream.backends.openai_compat"} & set(sys.modules)
import daydream.review_oneshot as _review_oneshot
assert _review_oneshot.validate_one_shot_config(None) is None
assert "daydream.backends.openai_compat" not in sys.modules
_saved_httpx = {k: sys.modules.pop(k) for k in list(sys.modules) if k == "httpx" or k.startswith("httpx.")}
sys.modules["httpx"] = None
from daydream.backends.openai_compat import OneShotConfig as _OneShotConfig
assert _OneShotConfig(endpoint_url="https://api.example.com/v1", model="m").model == "m"
del sys.modules["httpx"]
sys.modules.update(_saved_httpx)

from daydream.backends import AgentRequest, ResultEvent, TextEvent, load_adapters
from daydream.repo_config import RepoConfig
from daydream.run_session import resolve_backend
from daydream.run_spec import ModelChoice, ModelPolicy, RunSpec, Unattended
from daydream.runner import run

target = Path(sys.argv[1])
backends = {}
for name in ("codex", "antigravity", "pi"):
    before = loaded()
    # Run start loads what a Codex run with this review override can select, and nothing else.
    repo = RepoConfig.model_validate(
        {"backend": "codex", "phases": {"review": {"backend": name, "model": "fixture-model"}}})
    policy = ModelPolicy(ModelChoice(), repo)
    load_adapters(policy.selectable_backends())
    assert loaded() - before == {MODULES[name]}, (name, loaded() - before)
    backends[name] = resolve_backend(policy, "review", cwd=target)
    # Each adapter declares its sanctioned-input transport; consumers read it without importing adapters.
    assert backends[name].input_transport == {"codex": "inline_when_read_only", "pi": "diff_reference"}.get(
        name, "exact_paths")
    assert loaded() - before == {MODULES[name]}, (name, loaded() - before)
# runner.run fails at start, before any work, when any phase selects Claude without its SDK.
try:
    asyncio.run(run(RunSpec(target=target, models=ModelChoice(backend="claude"), interaction=Unattended())))
except ImportError:
    pass
else:
    raise AssertionError("Claude selection loaded without its SDK")
assert not any(target.iterdir())
assert sys.modules["claude_agent_sdk"] is None and "daydream.backends.claude" not in sys.modules

async def run_pi():
    events = [event async for event in backends["pi"].execute(
        target, AgentRequest("Ordinary Pi call", persist_session=False))]
    assert [event.text if isinstance(event, TextEvent) else "result" for event in events
            if isinstance(event, (ResultEvent, TextEvent))] == ["CURRENT_REASONING_CANARY", "result"]

asyncio.run(run_pi())
assert sys.modules["uvicorn"] is None

import daydream.committed_review, daydream.run_record.capture, daydream.run_artifacts  # noqa: E401
import daydream.review_publish.publish, daydream.commands.admin  # noqa: E401
from daydream.evidence.models import DAYDREAM_DIRNAME, DaydreamPhase, DaydreamRunFlow, run_directory, run_document_path
from daydream.evidence.recorder import EvidenceRecorder

async def record():
    path = run_document_path(run_directory(target / "evidence" / DAYDREAM_DIRNAME, "run"))
    recorder = EvidenceRecorder(path=path, run_flow=DaydreamRunFlow.DEEP,
                                target_dir=target / "evidence", agent_model_name="", session_id="run")
    async with recorder, recorder.invocation(phase=DaydreamPhase.REVIEW) as invocation:
        invocation.observe(TextEvent("recorded"))
        invocation.observe(ResultEvent(structured_output=None, continuation=None))
    return recorder.reference().validated("run")[1]

assert len(asyncio.run(record())["steps"]) == 1

del sys.modules["claude_agent_sdk"], sys.modules["mcp"], sys.modules["uvicorn"]
assert type(resolve_backend(ModelPolicy(ModelChoice(), RepoConfig()), "review")).__name__ == "ClaudeBackend"
assert "claude_agent_sdk" in sys.modules
"""
    result = subprocess.run([sys.executable, "-c", script, str(target)], capture_output=True, text=True, timeout=30,
                            check=False)
    assert result.returncode == 0, result.stderr
