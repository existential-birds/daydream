from __future__ import annotations

import json
import os
import shutil
from dataclasses import replace
from typing import TYPE_CHECKING, Any, cast
from unittest.mock import AsyncMock

import anyio
import pytest

from daydream import runner
from daydream.backends import BackendExecutionInput
from daydream.evidence.journal import RunWriteSnapshot, TrajectoryDocumentReference
from daydream.evidence.models import RUN_DOCUMENT_NAME
from daydream.git.models import EnvTokenAuth, GitError
from daydream.git.repo import GitRepo
from daydream.github_app import GitHubExecutionInput
from daydream.hooks import Hooks, ToolDecision
from daydream.review_planning import capture_review_workspace
from daydream.run_artifacts import RunSnapshotCaptureError, RunWriteCapture
from daydream.run_session import BackendInputs, GitHubTarget
from daydream.run_spec import (
    BranchTarget,
    EvidenceOptions,
    FindingsExportMode,
    FlowMode,
    LocalCheckout,
    ModelChoice,
    PinnedPRTarget,
    PinnedRepo,
    PRCommentMode,
    ReviewOptions,
    RunSpec,
)
from tests.harness.dataset import read_runs
from tests.harness.git_helpers import git as _git, init_repo as _init_repo, public_tree
from tests.harness.review_result import pr_info
from tests.harness.stub_backend import StubBackend
from tests.harness.trajectory import make_recorder, read_trajectory

if TYPE_CHECKING:
    from collections.abc import Callable
    from pathlib import Path

    from daydream.review_result import FinalizedReview
    from daydream.workspace import WorkContext
    from tests.harness.fake_gh import FakeGitHubClient
_ARTIFACT_PR = pr_info(head_sha="a" * 40, base_sha="b" * 40, owner="owner", repo="repo",
                       url="https://example.invalid/owner/repo/pull/7")
class _UnbornFlow(FlowMode):
    flow = "improve"
    allow_unborn = True
    async def run(self, *_args: object) -> int:
        pytest.fail("an approved-head mismatch must stop before flow dispatch")
@pytest.mark.usefixtures("fake_gh")
async def test_preflight_failures_stop_before_identity_backend_or_dispatch(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, make_spec: Callable[..., RunSpec],
) -> None:
    repo = tmp_path / "unborn"
    _init_repo(repo)
    (repo / "staged.py").write_text("value = 1\n")
    _git(repo, "add", "staged.py")
    before = GitRepo(repo).staged_patch()
    assert (await runner.run(make_spec(repo, _UnbornFlow(), review=ReviewOptions(approved_head_sha="a" * 40))),
            GitRepo(repo).is_unborn_head(), GitRepo(repo).staged_patch()) == (1, True, before)
    for name, value in (("DAYDREAM_APP_ID", "12345"), ("DAYDREAM_APP_PRIVATE_KEY", "test-private-key")):
        monkeypatch.setenv(name, value)
    monkeypatch.setattr("daydream.github_app.find_installation", lambda *_a: pytest.fail("minted a token"))
    monkeypatch.setattr("daydream.run_session.create_backend", lambda *_a, **_k: pytest.fail("built a backend"))
    owned = tmp_path / "unowned"
    owned.mkdir()
    assert await runner.run(make_spec(owned, PRCommentMode(), github=PinnedRepo("acme/widgets"))) == 1
def test_run_write_capture_retains_valid_final_without_io_and_records_invalid(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    recorder = make_recorder(tmp_path, path=tmp_path / RUN_DOCUMENT_NAME, agent_model_name="test", session_id="session")
    path = tmp_path / RUN_DOCUMENT_NAME
    prepared = RunWriteSnapshot(status="complete", cutoff_at="2026-09-06T00:00:00Z", root_trajectory_id="session",
                                documents=(TrajectoryDocumentReference("session", path, path, 2, "1" * 64),))
    child = TrajectoryDocumentReference("session:child", tmp_path / "child.json", tmp_path / "child.json", 2, "0" * 64)
    final = replace(prepared, documents=(*prepared.documents, child))
    capture = RunWriteCapture(session_id="session")
    capture.retain(recorder, final)
    assert (capture.final, capture.partial, capture.validation_error, path.exists(), child.private_path.exists()) == (
        final, None, None, False, False)
    for invalid in (replace(prepared, status="partial", root_trajectory_id="other"),
                    replace(final, documents=(*prepared.documents, replace(child, sha256="unchecked")))):
        capture.retain(recorder, invalid)
        assert (capture.final is final, isinstance(capture.validation_error, RunSnapshotCaptureError)) == (True, True)
    capture = RunWriteCapture(session_id="session")
    def interrupt(*_args: object) -> None:
        raise KeyboardInterrupt
    monkeypatch.setattr(RunWriteSnapshot, "validate", interrupt)
    with pytest.raises(KeyboardInterrupt):
        capture.retain(recorder, prepared)
    assert (capture.partial, capture.final, capture.validation_error) == (None, None, None)
def _assert_partial_run_sealed(reviewed: Path, private: Path) -> None:
    public = reviewed / ".daydream"
    run_dir, = (path for path in (public / "runs").iterdir() if path.name != "earlier")
    sealed = json.loads((public / "deep/committed-review.json").read_text())
    summary = json.loads((public / "deep/review-summary.json").read_text())
    assert read_trajectory(run_dir / RUN_DOCUMENT_NAME)["extra"]["partial"] is True
    assert [claim["title"] for claim in sealed["claims"]] == ["Admitted before cancellation"]
    assert (sealed["findings"], sealed["terminal_result"]["analysis_state"]) == ([], "incomplete")
    assert json.loads((public / "deep/review-coverage.json").read_text())["run_id"] == sealed["run_id"]
    assert (summary["run_id"], summary["terminal"]["pipeline_state"]) == (sealed["run_id"], "cancelled")
    assert "Admitted before cancellation" in (reviewed / ".review-output.md").read_text()
    assert not list(private.rglob("review-capture-*"))
    assert (public / "runs/earlier/evidence").read_bytes() == b"edited during the run"
    assert not (public / "runs/deleted").exists()
@pytest.mark.usefixtures("fake_gh")
async def test_artifact_session_runner_cancellation_finalizes_then_propagates(
    tmp_path: Path, feature_branch_repo: Path, monkeypatch: pytest.MonkeyPatch, make_spec: Callable[..., RunSpec],
) -> None:
    reviewed, public = feature_branch_repo, feature_branch_repo / ".daydream"
    for relative, content in (("runs/earlier/evidence", b"earlier"), ("runs/deleted/evidence", b"deleted")):
        (public / relative).parent.mkdir(parents=True, exist_ok=True)
        (public / relative).write_bytes(content)
    seeded = public_tree(reviewed)
    reviewer = StubBackend(reviewed)
    reviewer.review_claims = [{"title": "Admitted before cancellation", "file": "main.py", "line": 1}]
    cancel = AsyncMock()
    monkeypatch.setattr(reviewer, "cancel", cancel)
    monkeypatch.setattr("daydream.run_session.create_backend", lambda *_args, **_kwargs: reviewer)
    head, base = GitRepo(reviewed).head_sha(), _git(reviewed, "rev-parse", "main")
    monkeypatch.setattr("daydream.review_publish.placement.find_pr_by_number",
                        lambda *_a, **_k: replace(_ARTIFACT_PR, head_sha=head, base_sha=base, pr_base_sha=base))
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
    assert (observed, [type(exc) for exc in caught], handled, bool(cancel.await_count), exported.exists()) == (
        [seeded], [anyio.get_cancelled_exc_class()], [], True, False)
    _assert_partial_run_sealed(reviewed, tmp_path / "private")
async def test_capture_review_workspace_refuses_an_unpinned_comment_base(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, make_work: Callable[..., WorkContext],
) -> None:
    work, owner = make_work(tmp_path), cast("Any", None)
    monkeypatch.setattr("daydream.review_publish.placement.find_open_pr", lambda *_a, **_k: _ARTIFACT_PR)
    for found, git, target in ((None, PinnedPRTarget(number=7), GitHubTarget(pr_number=7)),
                               (_ARTIFACT_PR, PinnedPRTarget(number=7), GitHubTarget(pr_number=7)),
                               (_ARTIFACT_PR, BranchTarget(branch="feature"), GitHubTarget()),
                               (_ARTIFACT_PR, LocalCheckout(), GitHubTarget())):
        monkeypatch.setattr("daydream.review_publish.placement.find_pr_by_number", lambda *_a, pr=found, **_k: pr)
        spec = RunSpec(mode=PRCommentMode(), git=git)
        with pytest.raises(GitError, match="No target PR found" if found is None else "base could not be pinned"):
            async with capture_review_workspace(work, spec, owner, GitHubExecutionInput(), target):
                pytest.fail("an unpinned base yielded a captured workspace")
@pytest.mark.usefixtures("fake_gh")
async def test_filter_findings_rewrites_items_before_the_review_is_sealed(
    multi_stack_target: Path, install_backend: Callable[[object], object], make_spec: Callable[..., RunSpec],
    capsys: pytest.CaptureFixture[str],
) -> None:
    backend = StubBackend(multi_stack_target)
    backend.review_claims = [{"title": "Greeting drift", "file": "api.py", "line": 1},
                             {"title": "DROP_ME", "file": "App.tsx", "line": 1},
                             {"title": "Refuted drift", "file": "api.py", "line": 1, "verdict": "rejected"}]
    install_backend(backend)
    delivered: list[FinalizedReview] = []
    store = multi_stack_target.parent / "records"
    hooks = Hooks(filter_findings=lambda items: [dict(item, description="KEEP_ME") for item in items
                                                 if item["description"] != "DROP_ME"])
    spec = make_spec(multi_stack_target, evidence=EvidenceOptions(capture=True, store_path=store))
    assert await runner.run(spec, review_result_handler=delivered.append, hooks=hooks) == 0
    (review,) = delivered
    sealed = json.loads((multi_stack_target / ".daydream/deep/committed-review.json").read_text())
    (captured,) = read_runs(store)
    kept = [("KEEP_ME", sealed["findings"][0]["item_uid"])]
    summary = json.loads((multi_stack_target / ".daydream/deep/review-summary.json").read_text())
    printed = " ".join(capsys.readouterr().out.replace("║", " ").split())
    assert [finding["title"] for finding in sealed["findings"]] == ["Greeting drift", "DROP_ME"]
    assert (review.terminal_result, review.terminal_result["projection_valid"]) == (sealed["terminal_result"], True)
    assert [(item["description"], item["item_uid"]) for item in review.items] == kept
    assert [(item["description"], item["item_uid"]) for item in captured["findings"]["value"]["items"]] == kept
    assert (review.summary, summary["run_id"]) == (summary, sealed["run_id"])
    assert summary["counts"]["claims"] == {"proposed": 3, "confirmed": 2, "rejected": 1, "unresolved": 0,
                                           "duplicate": 0}
    assert summary["counts"]["findings"] == {"confirmed": 2, "delivered": 1}
    assert "Review complete: 1 confirmed finding delivered (the reviewer confirmed 2)." in printed
    assert "Confirmed findings: 1." in (multi_stack_target / ".daydream/deep/review-output.md").read_text()
async def test_configured_and_hook_tool_supervisors_conflict_before_any_work(
    multi_stack_target: Path, make_spec: Callable[..., RunSpec], capsys: pytest.CaptureFixture[str],
) -> None:
    (multi_stack_target / ".daydream.toml").write_text('[fix.supervisor]\nmode = "rules"\n')
    hooks = Hooks(tool_supervisor=lambda *_args: ToolDecision(veto=False))
    assert await runner.run(make_spec(multi_stack_target), hooks=hooks) == 1
    assert "tool supervisor conflict" in capsys.readouterr().out.lower()
async def test_runner_injected_execution_reaches_a_real_review_with_one_backend_per_phase(
    feature_branch_repo: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, make_spec: Callable[..., RunSpec],
    fake_gh: FakeGitHubClient,
) -> None:
    repo = feature_branch_repo
    backend_name, login = "claude", "execution-owner"
    source = {"PATH": os.environ["PATH"], "HOME": str(tmp_path / "execution-home"),
              "ANTHROPIC_API_KEY": "factory-owned-private-key", "DAYDREAM_PI_RETRY_ATTEMPTS": "0"}
    backend_input = BackendExecutionInput.from_environment(source, backend=backend_name)
    github_input = GitHubExecutionInput(EnvTokenAuth(token="execution-token"))
    overrides: dict[str, BackendExecutionInput | None] = {}
    execution = runner.RunnerExecutionInput(BackendInputs(backend_input, overrides), github_input)
    overrides[backend_name] = None
    created: list[tuple[StubBackend, object]] = []
    fake_gh.set_response("GET", "user", {"login": login})
    def create_backend(name: str, model: str | None = None, *, execution_input: BackendExecutionInput | None = None,
                       audit_root: Path | None = None, **kwargs: object) -> StubBackend:
        assert (name, model, audit_root, execution_input is backend_input) == ("claude", "factory-model", None, True)
        created.append((StubBackend(repo, model=model or ""), kwargs.get("reasoning_effort")))
        return created[-1][0]
    monkeypatch.setattr("daydream.run_session.create_backend", create_backend)
    for name,value in (("DAYDREAM_APP_ID","malformed-parent-app-id"),("DAYDREAM_APP_PRIVATE_KEY","parent-private-key")):
        monkeypatch.setenv(name, value)
    spec = make_spec(repo, models=ModelChoice(backend=backend_name, model="factory-model"),
                     evidence=EvidenceOptions(trajectory_path=tmp_path / RUN_DOCUMENT_NAME))
    assert await runner.run(spec, execution=execution, private_base=tmp_path / "private") == 0
    assert [(call.endpoint, call.token) for call in fake_gh.calls("GET")] == [("user", "execution-token")]
    ((backend, effort),) = created
    trajectory = (tmp_path / RUN_DOCUMENT_NAME).read_text()
    assert (bool(backend.calls), effort, "factory-owned-private-key" in trajectory,
            "parent-private-key" in trajectory) == (True, None, False, False)
