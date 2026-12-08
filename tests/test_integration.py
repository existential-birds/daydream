"""Integration tests for the full review-fix-test flow."""
import asyncio
import json
from typing import TYPE_CHECKING, Any

import pytest

from daydream.evidence.models import RUN_DOCUMENT_NAME
from daydream.run_spec import FixLoopMode, PinnedPRTarget, PinnedRepo, PRCommentMode, RunSpec
from daydream.runner import run
from tests.harness.git_helpers import bare_remote, git as _git, seed_feature_branch
from tests.harness.remote_ci import (
    finish_remote_ci_fake,
    seed_pr_identity,
    serve_no_ci_policy,
    start_remote_ci_fake,
)
from tests.harness.stub_backend import StubBackend, install_stub_backend, silence
from tests.harness.trajectory import read_trajectory

if TYPE_CHECKING:
    from collections.abc import Callable
    from pathlib import Path

    from tests.harness.fake_gh import FakeGitHubClient


def _load_trajectory(project: Path, session_id: str) -> dict[str, Any]:
    """Reduce the root evidence document for ``session_id`` from ``project``'s run dir."""
    return read_trajectory(project / ".daydream" / "runs" / session_id / RUN_DOCUMENT_NAME)

def _remote_ci_phase_end(trajectory: dict[str, Any]) -> dict[str, Any]:
    """Return the single ``remote-ci`` ``phase_end`` event, asserting uniqueness."""
    ends: list[dict[str, Any]] = [event for event in trajectory["extra"]["phase_events"]
                                  if event["phase"] == "remote-ci" and event["event"] == "phase_end"]
    (end,) = ends
    return end


async def _wait_for_blocked_remote_ci(fake_gh: FakeGitHubClient, *, runner_task: asyncio.Task[int]) -> None:
    """Return once the remote-CI request blocks; fail if the runner ends first."""
    waiter = asyncio.ensure_future(asyncio.to_thread(fake_gh.blocked.wait, 30))
    done, _ = await asyncio.wait({waiter, runner_task}, return_when=asyncio.FIRST_COMPLETED)
    if runner_task in done:
        fake_gh.blocked.set()
        await waiter
        raise AssertionError(f"runner ended before the blocking remote-CI request started: {runner_task!r}")
    assert waiter.result()

def _live_deep_dir(workspaces_root: Path) -> Path:
    """Locate the sole active session: remote CI evidence lives in its private tree."""
    matches = sorted(workspaces_root.glob("*/runs/*/.daydream/deep"))
    assert len(matches) == 1, f"expected exactly one live deep dir, got {matches}"
    return matches[0]

def _seed_stale_verdict_project(tmp_path: Path, fake_gh: FakeGitHubClient) -> tuple[Path, Path]:
    """Seed a fork-pushed feature branch, its PR identity and a stale remote-CI verdict."""
    project = tmp_path / "remote ci project"
    old_sha = seed_feature_branch(
        project,
        base={"main.py": "def hello():\n    return 'world'\n"},
        feature={"main.py": "def hello():\n    return 'universe'\n"},
    )
    remote = bare_remote(tmp_path / "remote ci origin.git")
    raw_remote = "https://github.com/fork-user/project.git"
    _git(project, "config", f"url.{remote.resolve().as_uri()}.insteadOf", raw_remote)
    _git(project, "remote", "add", "origin", raw_remote)
    deep = project / ".daydream" / "deep"
    deep.mkdir(parents=True)
    verdict_path = deep / "remote-ci-verdict.json"
    verdict_path.write_text(json.dumps({"session_id": "old-session", "status": "failed"}))
    serve_no_ci_policy(fake_gh)
    seed_pr_identity(fake_gh, head_sha=old_sha)
    return project, verdict_path


async def test_runner_remote_ci_cancellation_persists_the_cancelled_verdict(
    tmp_path: Path, workspaces_root: Path, install_backend: Callable[[object], object],
    make_spec: Callable[..., RunSpec], fake_gh: FakeGitHubClient,
) -> None:
    """Cancellation releases the in-flight GitHub request before durable operator state; a stale verdict never
    survives."""
    project, verdict_path = _seed_stale_verdict_project(tmp_path, fake_gh)
    seeder = start_remote_ci_fake(project, fake_gh, tmp_path / "pre push hook ran")
    backend = StubBackend(project)
    backend.review_claims = [{"title": "Add type hints to function", "file": "main.py", "line": 1}]
    backend.fix_edit_line = "# typed\n"
    install_backend(backend)
    task = asyncio.create_task(run(make_spec(
        project, FixLoopMode(test_command="true"), git=PinnedPRTarget(number=7),
        github=PinnedRepo("base-user/project"))))
    try:
        await _wait_for_blocked_remote_ci(fake_gh, runner_task=task)
        # Mid-run artifacts stay private, and the accepted fix gate already retired the stale verdict.
        assert not (_live_deep_dir(workspaces_root) / "remote-ci-verdict.json").exists()
    finally:
        task.cancel()
        try:
            with pytest.raises(asyncio.CancelledError):
                await task
        finally:
            finish_remote_ci_fake(seeder)
    assert fake_gh.released.is_set()
    verdict = json.loads(verdict_path.read_text())
    assert (verdict["status"], verdict["session_id"] != "old-session") == ("cancelled", True)
    assert verdict["target"]["pushed_sha"] == _git(project, "rev-parse", "HEAD")
    verdict_bytes = verdict_path.read_bytes()
    calls = len(fake_gh.records)
    await asyncio.sleep(0)
    assert verdict_path.read_bytes() == verdict_bytes
    assert len(fake_gh.records) == calls
    trajectory = _load_trajectory(project, verdict["session_id"])
    assert trajectory["session_id"] == verdict["session_id"]
    end = _remote_ci_phase_end(trajectory)
    assert (end["status"], end["reason_code"], end["metadata"]["stop_reason"]) == ("cancelled",) * 3

async def test_run_comment_pr_lookup_failure_and_absence_exit_nonzero(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, make_spec: Callable[..., RunSpec], fake_gh: FakeGitHubClient,
) -> None:
    """A failed (auth) or empty PR lookup stops comment mode before model dispatch or posting."""
    seed_feature_branch(tmp_path, base={"app.py": "print('hello')"}, feature={"app.py": "print('world')"})
    silence(monkeypatch)
    backend = install_stub_backend(monkeypatch, tmp_path)
    errors: list[str] = []
    monkeypatch.setattr("daydream.runner.print_error", lambda _console, _title, message: errors.append(message))
    monkeypatch.setenv("GH_REPO", "acme/widgets")
    for outcome, expected in (("auth_failure", "authentication required"), ("absence", "No target PR found")):
        errors.clear()
        fake_gh.set_response("GET", "repos/acme/widgets/pulls/7",
                             {"__error__": expected} if outcome == "auth_failure" else None)
        assert await run(make_spec(tmp_path, PRCommentMode(), git=PinnedPRTarget(number=7))) == 1, outcome
        assert any(expected in message for message in errors), (outcome, errors)
        assert outcome == "absence" or all("No target PR found" not in message for message in errors), outcome
    assert not backend.calls
    assert fake_gh.calls("POST", "repos/acme/widgets/pulls/7/reviews") == []
