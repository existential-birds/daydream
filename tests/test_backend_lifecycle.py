"""Shared fan-out admission across the CLI backends."""

from __future__ import annotations

import os
import subprocess
import sys
from types import SimpleNamespace
from typing import TYPE_CHECKING

import pytest

from daydream.backends import BackendCapabilities, BackendExecutionInput, effective_fanout_concurrency
from tests.harness.protocol_cli import install_protocol_cli

if TYPE_CHECKING:
    from pathlib import Path


@pytest.mark.parametrize(("raw", "expected"), [("6", 6), ("0", 10)])
def test_endpoint_fanout_admission_and_workflow_ceiling(
    caplog: pytest.LogCaptureFixture,
    raw: str,
    expected: int,
) -> None:
    """One positive fan-out variable serves every backend, Pi included; malformed values keep its default."""
    environment = {"DAYDREAM_FANOUT_CONCURRENCY": raw}
    hint = BackendExecutionInput.from_environment(environment, backend="pi").fanout_concurrency
    assert hint == expected
    backend = SimpleNamespace(capabilities=BackendCapabilities(fanout_concurrency=hint))
    assert effective_fanout_concurrency(2, backend) == 2
    assert ("must be positive; using default 10" in caplog.text) is (raw == "0")


def test_fresh_process_loads_only_the_selected_native_adapter(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """CLI help and run-start selection load only the selected adapters; Claude still loads when selected.

    Only a fresh interpreter proves the module graph: the suite has already loaded every adapter.
    """
    fixture = install_protocol_cli(tmp_path / "external", "pi")
    target = tmp_path / "repo"
    target.mkdir()
    monkeypatch.setenv("PATH", f"{fixture.bin_dir}{os.pathsep}{os.environ['PATH']}")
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
# ATIF export is benchmark-only: recording and every evidence consumer must run without it.
sys.modules["tools.harbor_export"] = sys.modules["harbor"] = None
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
assert "daydream.system1" not in sys.modules
assert "daydream.review_system1" not in sys.modules

from daydream.backends import AgentRequest, ResultEvent, TextEvent
from daydream.backends import load_adapters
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
    assert any(isinstance(event, ResultEvent) for event in events)
    assert [event.text for event in events if isinstance(event, TextEvent)] == ["CURRENT_REASONING_CANARY"]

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
    async with recorder:
        async with recorder.invocation(phase=DaydreamPhase.REVIEW) as invocation:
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
    (observation,) = fixture.read_observations()
    assert observation["process_outcome"] == "success"
