"""Unified runner dispatch, finalization and manifest identity tests."""

from __future__ import annotations

import json
import shutil
from dataclasses import replace
from typing import TYPE_CHECKING, Any
from unittest.mock import AsyncMock

import anyio
import pytest

from daydream import runner
from daydream.backends import ResultEvent, TextEvent
from daydream.deep.review_terminal import write_findings_for
from daydream.evidence.documents import RunWriteSnapshot, TrajectoryDocumentReference
from daydream.evidence.models import RUN_DOCUMENT_NAME, DaydreamRunFlow
from daydream.findings import Handoff
from daydream.fix.models import FixItem, FixVerdict
from daydream.git.models import GitError
from daydream.git.repo import GitRepo
from daydream.github_app import GitHubExecutionInput
from daydream.repo_config import PhaseSettings, RepoConfig
from daydream.review_planning import capture_review_workspace
from daydream.review_publish.models import PRInfo
from daydream.run_artifacts import RunSnapshotCaptureError, RunWriteCapture, capture_manifest_run_identity
from daydream.run_session import BackendPool, GitHubTarget
from daydream.run_spec import (
    BranchTarget,
    FindingsExportMode,
    FixLoopMode,
    FlowMode,
    LocalCheckout,
    LocalReviewMode,
    PinnedPRTarget,
    PinnedRepo,
    PRCommentMode,
    ReviewOptions,
    RunSpec,
)
from daydream.workspace import WorkContext
from tests.harness.backend import ScriptedBackend
from tests.harness.git_helpers import git as _git, init_repo as _init_repo, public_tree
from tests.harness.review_result import terminal_result
from tests.harness.specs import capture_agent_console, make_session
from tests.harness.stub_backend import StubBackend
from tests.harness.trajectory import make_recorder, read_trajectory

if TYPE_CHECKING:
    from collections.abc import Callable
    from pathlib import Path

_ARTIFACT_PR = PRInfo(
    number=7, head_sha="a" * 40, base_sha="b" * 40, base_ref="main", head_ref="feature", owner="owner", repo="repo",
    url="https://example.invalid/owner/repo/pull/7",
)


class _UnbornFlow(FlowMode):
    """A plugin flow that admits an unborn checkout and must never be dispatched here."""

    flow = "improve"
    allow_unborn = True

    async def run(self, *_args: object) -> int:
        pytest.fail("an approved-head mismatch must stop before flow dispatch")


@pytest.mark.usefixtures("fake_gh")
async def test_approved_head_mismatch_stops_before_dispatch(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, feature_branch_repo: Path, make_spec: Callable[..., RunSpec],
) -> None:
    """An unborn flow checkout and a differing born head both refuse an approved head without touching the tree."""
    repo = tmp_path / "unborn"
    _init_repo(repo)
    (repo / "staged.py").write_text("value = 1\n")
    _git(repo, "add", "staged.py")
    before = GitRepo(repo).staged_patch()
    assert await runner.run(make_spec(repo, _UnbornFlow(), review=ReviewOptions(approved_head_sha="a" * 40))) == 1
    assert GitRepo(repo).is_unborn_head()
    assert GitRepo(repo).staged_patch() == before
    monkeypatch.setattr("daydream.runner.run_review", lambda *_a, **_k: pytest.fail("dispatched on a head mismatch"))
    spec = make_spec(feature_branch_repo, FixLoopMode(), review=ReviewOptions(approved_head_sha="F00D"))
    assert await runner.run(spec) == 1


def test_run_write_capture_retains_valid_final_without_io_and_records_invalid(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The recorder callback is a non-raising immutable handoff that checks references, never their files."""
    recorder = make_recorder(tmp_path, path=tmp_path / RUN_DOCUMENT_NAME, agent_model_name="test", session_id="session")
    path = tmp_path / RUN_DOCUMENT_NAME
    prepared = RunWriteSnapshot(status="complete", cutoff_at="2026-09-06T00:00:00Z", root_trajectory_id="session",
                                documents=(TrajectoryDocumentReference("session", path, path, 2, "1" * 64),))
    child = TrajectoryDocumentReference("session:child", tmp_path / "child.json", tmp_path / "child.json", 2, "0" * 64)
    final = replace(prepared, documents=(*prepared.documents, child))
    capture = RunWriteCapture(session_id="session")
    capture.retain(recorder, final)
    assert (capture.final, capture.partial, capture.validation_error) == (final, None, None)
    assert not path.exists()
    assert not child.private_path.exists()
    for invalid in (replace(prepared, status="partial", root_trajectory_id="other"),
                    replace(final, documents=(*prepared.documents, replace(child, sha256="unchecked")))):
        capture.retain(recorder, invalid)
        assert capture.final is final
        assert isinstance(capture.validation_error, RunSnapshotCaptureError)
    # A BaseException during validation (a signal arriving mid-flush) propagates instead of being recorded.
    capture = RunWriteCapture(session_id="session")

    def interrupt(_snapshot: RunWriteSnapshot, _session_id: str) -> None:
        raise KeyboardInterrupt

    monkeypatch.setattr(RunWriteSnapshot, "validate", interrupt)
    with pytest.raises(KeyboardInterrupt):
        capture.retain(recorder, prepared)
    assert (capture.partial, capture.final, capture.validation_error) == (None, None, None)


def test_findings_artifact_uses_the_captured_pr_without_github(
    feature_branch_repo: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str],
) -> None:
    """A captured identity replaces target resolution; the prepared notice never exposes the private write path."""
    head = _git(feature_branch_repo, "rev-parse", "HEAD")
    monkeypatch.setattr("daydream.review_publish.placement.find_pr_by_number",
                        lambda *_a, **_k: pytest.fail("no live PR lookup at export"))
    destination = feature_branch_repo.parent / "private" / "runtime" / "secret" / "findings.json"
    assert write_findings_for(
        GitRepo(feature_branch_repo), destination, [], captured_pr=replace(_ARTIFACT_PR, head_sha=head, base_sha=head),
        handoff=Handoff(terminal_result(head_sha=head), "", run_info="Fixture run info"),
    ) == 0
    assert json.loads(destination.read_text())["head_sha"] == head
    output = capsys.readouterr().out
    assert "Findings artifact prepared." in output
    assert str(destination) not in output


def _assert_partial_run_sealed(reviewed: Path, private: Path) -> None:
    """The cancelled run published partial evidence and incomplete coverage, keeping user edits under runs/."""
    public = reviewed / ".daydream"
    run_dir, = (path for path in (public / "runs").iterdir() if path.name != "earlier")
    assert read_trajectory(run_dir / RUN_DOCUMENT_NAME)["extra"]["partial"] is True
    sealed = json.loads((public / "deep/committed-review.json").read_text())
    assert [claim["title"] for claim in sealed["claims"]] == ["Admitted before cancellation"]
    assert sealed["findings"] == []
    assert sealed["terminal_result"]["analysis_state"] == "incomplete"
    assert json.loads((public / "deep/review-coverage.json").read_text())["run_id"] == sealed["run_id"]
    # Its summary is written beside it, though nothing is delivered.
    summary = json.loads((public / "deep/review-summary.json").read_text())
    assert (summary["run_id"], summary["terminal"]["pipeline_state"]) == (sealed["run_id"], "cancelled")
    assert "Admitted before cancellation" in (reviewed / ".review-output.md").read_text()
    assert not list(private.rglob("review-capture-*"))
    assert (public / "runs/earlier/evidence").read_bytes() == b"edited during the run"
    assert not (public / "runs/deleted").exists()
    assert (public / "custom/keep.txt").read_bytes() == b"kept"


@pytest.mark.usefixtures("fake_gh")
async def test_artifact_session_runner_cancellation_finalizes_then_propagates(
    tmp_path: Path, feature_branch_repo: Path, monkeypatch: pytest.MonkeyPatch, make_spec: Callable[..., RunSpec],
) -> None:
    """A review cancelled on the ordinary route seals what it admitted before the cancellation escapes.

    The run owner cancels its backend and durably publishes partial evidence; the claim and its
    unfinished coverage are published, and the embedder's result handler is not called. Its model
    works in a captured source, so the checkout's public tree stays visible and unchanged meanwhile,
    and a user's edit or deletion under runs/ during the run is carried as it is.
    """
    reviewed, public = feature_branch_repo, feature_branch_repo / ".daydream"
    for relative, content in (("runs/earlier/evidence", b"earlier"), ("runs/deleted/evidence", b"deleted"),
                              ("custom/keep.txt", b"kept")):
        (public / relative).parent.mkdir(parents=True, exist_ok=True)
        (public / relative).write_bytes(content)
    seeded = public_tree(reviewed)
    reviewer = StubBackend(reviewed)
    reviewer.review_claims = [{"title": "Admitted before cancellation", "file": "main.py", "line": 1}]
    cancel = AsyncMock()
    monkeypatch.setattr(reviewer, "cancel", cancel)
    monkeypatch.setattr("daydream.run_session.create_backend", lambda *_args, **_kwargs: reviewer)
    head, base = GitRepo(reviewed).head_sha(), _git(reviewed, "rev-parse", "main")
    monkeypatch.setattr("daydream.review_publish.placement.find_pr_by_number", lambda *_a, **_k: replace(
        _ARTIFACT_PR, head_sha=head, base_sha=base, pr_base_sha=base))
    exported = tmp_path / "cancelled-findings.json"
    spec = make_spec(reviewed, FindingsExportMode(exported), git=PinnedPRTarget(number=7, base="main"))
    caught: list[BaseException] = []
    handled: list[Any] = []
    observed: list[Any] = []

    async def review() -> None:
        try:
            await runner.run(spec, private_base=tmp_path / "private", review_result_handler=handled.append)
        except BaseException as exc:
            caught.append(exc)
            raise

    async with anyio.create_task_group() as group:
        def edit_then_cancel(kind: str) -> None:
            if kind == "discovery":
                observed.append(public_tree(reviewed))
                if observed == [seeded]:
                    (public / "runs/earlier/evidence").write_bytes(b"edited during the run")
                    shutil.rmtree(public / "runs/deleted")
                group.cancel_scope.cancel()

        reviewer.review_after_acceptance = edit_then_cancel
        group.start_soon(review)
    assert observed == [seeded]
    assert [type(exc) for exc in caught] == [anyio.get_cancelled_exc_class()]
    assert cancel.await_count
    assert handled == []
    assert not exported.exists()
    _assert_partial_run_sealed(reviewed, tmp_path / "private")


async def test_owner_preflight_failure_never_reaches_identity_or_backend(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, make_spec: Callable[..., RunSpec],
) -> None:
    """Invalid ownership fails inside the run trace before token minting or backend creation.

    Configured App credentials make premature identity resolution observable.
    """
    monkeypatch.setenv("DAYDREAM_APP_ID", "12345")
    monkeypatch.setenv("DAYDREAM_APP_PRIVATE_KEY", "test-private-key")
    monkeypatch.setattr("daydream.github_app.find_installation", lambda *_a: pytest.fail("minted a token"))
    monkeypatch.setattr("daydream.run_session.create_backend", lambda *_a, **_k: pytest.fail("built a backend"))
    # A valid directory with no Git repository, on a posting run that would mint a token.
    assert await runner.run(make_spec(tmp_path, PRCommentMode(), github=PinnedRepo("acme/widgets"))) == 1


async def test_capture_review_workspace_refuses_an_unpinned_comment_base(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Comment mode requires a pinned PR base."""
    work = WorkContext(repo=tmp_path, source=tmp_path, base_branch="main", base_sha="1" * 40, head_branch="feature",
                       head_sha="2" * 40, run_id="run-1")
    owner: Any = None
    monkeypatch.setattr("daydream.review_publish.placement.find_pr_by_number", lambda *_a, **_k: _ARTIFACT_PR)
    monkeypatch.setattr("daydream.review_publish.placement.find_open_pr", lambda *_a, **_k: _ARTIFACT_PR)
    for git, target in ((PinnedPRTarget(number=7), GitHubTarget(pr_number=7)),
                        (BranchTarget(branch="feature"), GitHubTarget()), (LocalCheckout(), GitHubTarget())):
        spec = RunSpec(mode=PRCommentMode(), git=git)
        with pytest.raises(GitError, match="base could not be pinned"):
            async with capture_review_workspace(work, spec, owner, GitHubExecutionInput(), target):
                pytest.fail("an unpinned base yielded a captured workspace")


@pytest.mark.usefixtures("fake_gh")
async def test_fix_cycle_failing_tests_bounded_fix_then_handoff(
    monkeypatch: pytest.MonkeyPatch, feature_branch_repo: Path, make_spec: Callable[..., RunSpec],
) -> None:
    """Unattended failure runs one repair turn on the FIX backend, then writes a deterministic handoff and exits 1.

    The real host suite runs twice, stdin is never read, and nothing is committed.
    """
    reviewer = StubBackend(feature_branch_repo)
    reviewer.review_claims = [{"title": "medium issue in main.py", "file": "main.py", "line": 1}]
    capture_agent_console(monkeypatch)
    monkeypatch.setattr("daydream.runner.console", type("C", (), {"print": lambda *_a, **_kw: None})())
    # The backend raises if the heal loop calls it past its script -- the bounded-loop guard.
    repair_backend = ScriptedBackend(script=[
        (TextEvent(text="Applied fix attempt"), ResultEvent(structured_output=None, continuation=None)),
        (AssertionError("backend invoked beyond scripted call count"),)], model="stub-model")
    monkeypatch.setattr(BackendPool, "get", lambda _pool, phase, **_kwargs: (
        reviewer if phase in ("review", "arbiter") else repair_backend))

    async def resolved(_backend: object, _repo: object, items: list[FixItem], **_k: object) -> list[FixVerdict]:
        return [FixVerdict(verdict="resolved", issue_id=item.id) for item in items]

    commit = AsyncMock()
    monkeypatch.setattr("daydream.fix.loop.verify_recommendations", AsyncMock(return_value=[]))
    monkeypatch.setattr("daydream.fix.verify.verify_fixes", resolved)
    monkeypatch.setattr("daydream.fix.loop.fix_round", AsyncMock(return_value={}))
    monkeypatch.setattr("daydream.fix.finalize.commit_push", commit)
    monkeypatch.setattr("builtins.input", lambda *_a: pytest.fail("input() must not be called under --yes"))

    assert await runner.run(make_spec(feature_branch_repo, FixLoopMode(test_command="false"))) == 1
    assert not commit.await_count, "a commit ran despite tests failing"
    deep = feature_branch_repo / ".daydream" / "deep"
    handoff = (deep / "handoff.md").read_text(encoding="utf-8")
    assert "`false` did not pass" in handoff, handoff
    assert "1. done: stop" in handoff, handoff
    verdict = json.loads((deep / "test-verdict.json").read_text())
    assert verdict["outcome"] == "failed"
    assert [run["kind"] for run in verdict["runs"]] == ["failed", "failed"]
    assert [repair["kind"] for repair in verdict["repairs"]] == ["done"]
    # The single bounded repair turn ran on the FIX-configured backend, not read-only.
    repair = repair_backend.prompts[0]
    assert "Analyze the failures and fix them" in repair
    assert "CONCISE MODE" not in repair
    assert all(value in repair.lower() for value in ("generated", "migration", "package manifests", "lockfile update"))
    assert repair_backend.read_only_calls == [False]


def test_manifest_identity_preserves_mode_capabilities(tmp_path: Path, make_work: Callable[..., WorkContext]) -> None:
    """A PR flow owns only the fix phase; a TTT review-only mode is labeled from the mode that ran."""
    work = make_work(tmp_path)
    repo = RepoConfig(phases={"fix": PhaseSettings(backend="codex"), "test": PhaseSettings(backend="pi")})
    identity = capture_manifest_run_identity(make_session(work, repo=repo), DaydreamRunFlow.PR)
    assert (identity.fix_backend, identity.test_backend) == ("codex", None)
    phases = identity.phases
    assert (phases.fix, phases.test, phases.merge, phases.push, phases.remote_ci) == (True, False, False, False, False)
    review_only = make_session(work, spec=RunSpec(mode=LocalReviewMode(), target=tmp_path))
    assert capture_manifest_run_identity(review_only, DaydreamRunFlow.TTT).review_only is True
