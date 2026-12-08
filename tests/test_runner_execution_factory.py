"""Injected execution factories exercised through a real review."""

from __future__ import annotations

import os
from collections.abc import Callable
from pathlib import Path
from typing import TYPE_CHECKING, Any

import pytest

from daydream import runner
from daydream.backends import BackendExecutionInput
from daydream.evidence.models import RUN_DOCUMENT_NAME
from daydream.git.models import EnvTokenAuth
from daydream.github_app import GitHubExecutionInput
from daydream.run_session import BackendInputs
from daydream.run_spec import EvidenceOptions, ModelChoice, RunSpec
from tests.harness.stub_backend import StubBackend

if TYPE_CHECKING:
    from tests.harness.fake_gh import FakeGh


async def test_runner_injected_execution_reaches_a_real_review_with_one_backend_per_phase(
    deep_target: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, make_spec: Callable[..., RunSpec],
    fake_gh: FakeGh,
) -> None:
    """An injected execution input owns every created backend and GitHub call, bypassing ambient App env.

    A phase's backend is created once and reused by every turn; the private key never reaches the trajectory.
    """
    repo = deep_target
    backend_name, login = "claude", "execution-owner"
    source = {
        "PATH": os.environ["PATH"], "HOME": str(tmp_path / "execution-home"),
        "ANTHROPIC_API_KEY": "factory-owned-private-key", "DAYDREAM_PI_RETRY_ATTEMPTS": "0",
    }
    backend_input = BackendExecutionInput.from_environment(source, backend=backend_name)
    github_input = GitHubExecutionInput(EnvTokenAuth(token="execution-token"))
    execution = runner.RunnerExecutionInput(BackendInputs(backend_input), github_input)
    created: list[Any] = []
    fake_gh.set_response("GET", "user", {"login": login})
    def create_backend(
        name: str, model: str | None = None, *, execution_input: Any = None, audit_root: Path | None = None,
        **kwargs: Any,
    ) -> Any:
        assert (name, model, audit_root) == (backend_name, "factory-model", None)
        assert execution_input is backend_input
        backend: Any = StubBackend(repo, model=model or "")
        backend.reasoning_effort = kwargs.get("reasoning_effort")
        backend.retry_policy = execution_input.retry_policy
        created.append(backend)
        return backend
    monkeypatch.setattr("daydream.run_session.create_backend", create_backend)
    # An injected GitHub capability must bypass ambient App validation/mint.
    monkeypatch.setenv("DAYDREAM_APP_ID", "malformed-parent-app-id")
    monkeypatch.setenv("DAYDREAM_APP_PRIVATE_KEY", "parent-private-key")
    spec = make_spec(
        repo, models=ModelChoice(backend=backend_name, model="factory-model"),
        evidence=EvidenceOptions(trajectory_path=tmp_path / RUN_DOCUMENT_NAME),
    )
    result = await runner.run(
        spec, execution=execution, private_base=tmp_path / "private",
    )
    assert result == 0
    assert [(call.endpoint, call.token) for call in fake_gh.calls("GET")] == [("user", "execution-token")]
    # Every phase resolves to one key, so one backend serves every turn of the run.
    assert len(created) == 1 and created[0].calls
    assert created[0].reasoning_effort is None
    trajectory = (tmp_path / RUN_DOCUMENT_NAME).read_text()
    assert "factory-owned-private-key" not in trajectory
    assert "parent-private-key" not in trajectory
