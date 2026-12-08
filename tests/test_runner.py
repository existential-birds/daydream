"""Unified runner dispatch, finalization and manifest identity tests."""

from __future__ import annotations

import json
import shutil
from collections.abc import Callable
from dataclasses import replace
from pathlib import Path
from typing import Any, Literal

import anyio
import pytest

from daydream import git_ops, runner
from daydream.backends import (
    AgentEvent,
    ResultEvent,
    TextEvent,
)
from daydream.deep.review_terminal import write_findings_for_parsed
from daydream.github_app import GitHubExecutionInput
from daydream.pr_review import PRInfo
from daydream.repo_config import PhaseSettings, RepoConfig
from daydream.review_capture import capture_review_workspace
from daydream.reviews.rendering import DEFAULT_RENDERERS
from daydream.run_artifacts import (
    _RunSnapshotCaptureError,
    _RunWriteCapture,
    capture_manifest_run_identity,
)
from daydream.run_session import BackendPool, GitHubTarget
from daydream.run_spec import (
    BranchTarget,
    FindingsExportMode,
    FixLoopMode,
    ImproveAuditMode,
    LocalCheckout,
    LocalReviewMode,
    PinnedPRTarget,
    PinnedRepo,
    PRCommentMode,
    ReviewOptions,
    RunSpec,
)
from daydream.trajectory import (
    RUN_DOCUMENT_NAME,
    DaydreamRunFlow,
    EvidenceRecorder,
    RunWriteSnapshot,
    TrajectoryDocumentReference,
)
from daydream.workspace import WorkContext
from tests.conftest import capture_agent_console
from tests.harness.backend import ScriptedBackend, Turn
from tests.harness.git_helpers import commit as _commit, git as _git, init_repo as _init_repo
from tests.harness.specs import make_session
from tests.harness.stub_backend import StubBackend
from tests.harness.trajectory import make_recorder, read_trajectory
from tests.harness.tree_manifest import public_tree

_RESULT = ResultEvent(structured_output=None, continuation=None)

_ARTIFACT_PR = PRInfo(
    number=7, head_sha="a" * 40, base_sha="b" * 40, base_ref="main", head_ref="feature", owner="owner", repo="repo",
    url="https://example.invalid/owner/repo/pull/7",
)

@pytest.mark.usefixtures("fake_gh")
async def test_unborn_improve_approved_head_rejected_before_backend(
    tmp_path: Path, make_spec: Callable[..., RunSpec],
) -> None:
    repo = tmp_path / "unborn"
    _init_repo(repo)
    (repo / "staged.py").write_text("value = 1\n")
    _git(repo, "add", "staged.py")
    before = git_ops.staged_patch(repo)
    spec = make_spec(repo, ImproveAuditMode(), review=ReviewOptions(approved_head_sha="a" * 40))
    assert await runner.run(spec) == 1
    assert git_ops.is_unborn_head(repo)
    assert git_ops.staged_patch(repo) == before

_FIX_TURN: tuple[AgentEvent, ...] = (TextEvent(text="Applied fix attempt"), _RESULT)
# Raised if the heal loop calls the backend past its script -- the bounded-loop guard.
_BEYOND_SCRIPT: Turn = (AssertionError("backend invoked beyond scripted call count"),)

def _handoff_turn(body: str) -> Turn:
    """The read-only failure-summarizer's structured handoff response."""
    return (ResultEvent(structured_output={"handoff_prompt": body}, continuation=None),)

@pytest.fixture
def capture_recorder(tmp_path: Path) -> EvidenceRecorder:
    """A bare recorder identifying the ``session`` run for capture tests."""
    return make_recorder(tmp_path, path=tmp_path / RUN_DOCUMENT_NAME, agent_model_name="test", session_id="session")

def _capture_snapshot(
    tmp_path: Path, status: Literal["complete", "partial"], *, root: str = "session",
    cutoff_at: str = "2026-09-06T00:00:00Z",
) -> RunWriteSnapshot:
    """One single-document run-write snapshot whose referenced file is never written."""
    path = tmp_path / RUN_DOCUMENT_NAME
    return RunWriteSnapshot(
        status=status, cutoff_at=cutoff_at, root_trajectory_id=root,
        documents=(TrajectoryDocumentReference("session", path, path, 2, "1" * 64),),
    )

def test_run_write_capture_retains_valid_final_without_io_and_records_invalid(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capture_recorder: EvidenceRecorder
) -> None:
    """The recorder callback is a non-raising immutable handoff, not finalization."""
    # Documents are references: retention checks their metadata, never their files.
    child = TrajectoryDocumentReference("session:child", tmp_path / "child.json", tmp_path / "child.json", 2, "0" * 64)
    prepared = _capture_snapshot(tmp_path, "complete")
    final = replace(prepared, documents=(*prepared.documents, child))
    capture = _RunWriteCapture(session_id="session")
    capture.retain(capture_recorder, final)
    assert capture.final is final
    assert capture.partial is None
    assert capture.validation_error is None
    assert not final.documents[0].path.exists() and not child.private_path.exists()
    for invalid in (_capture_snapshot(tmp_path, "partial", root="other"),
                    replace(final, documents=(*prepared.documents, replace(child, sha256="unchecked")))):
        capture.retain(capture_recorder, invalid)
        assert capture.final is final
        assert isinstance(capture.validation_error, _RunSnapshotCaptureError)
    # A BaseException during validation (a signal arriving mid-flush) propagates instead of being recorded.
    capture = _RunWriteCapture(session_id="session")
    def interrupt(_snapshot: RunWriteSnapshot, _session_id: str) -> None:
        raise KeyboardInterrupt
    monkeypatch.setattr(RunWriteSnapshot, "validate", interrupt)
    with pytest.raises(KeyboardInterrupt):
        capture.retain(capture_recorder, prepared)
    assert (capture.partial, capture.final, capture.validation_error) == (None, None, None)

def test_diagram_artifact_uses_the_captured_pr_and_the_run_auth(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str],
) -> None:
    """A captured identity replaces target resolution; classification keeps the run auth.

    The prepared-artifact notice never exposes the private write path.
    """
    repo = tmp_path / "repo"
    _init_repo(repo)
    (repo / "app.py").write_text("VALUE = 1\n")
    _git(repo, "add", "app.py")
    _commit(repo, "base")
    head = git_ops.head_sha(repo)
    auth = git_ops.StaticGitHubAuth({"PATH": "/usr/bin", "GH_TOKEN": "artifact-owner"})
    seen: list[git_ops.GitHubAuth] = []
    monkeypatch.setattr("daydream.pr_review.find_pr_by_number",
                        lambda *_a, **_k: pytest.fail("no live PR lookup at export"))

    def read_diff(
        target_dir: Path, number: int, *, auth: git_ops.GitHubAuth = git_ops.INHERIT_GITHUB_AUTH,
    ) -> str:
        assert target_dir == repo
        assert number == 7
        seen.append(auth)
        return ""
    monkeypatch.setattr(git_ops, "gh_pr_diff", read_diff)
    destination = tmp_path / "private" / "runtime" / "secret" / "findings.json"

    assert write_findings_for_parsed(
        repo, destination, [], auth=auth, kind="diagram",
        renderers=DEFAULT_RENDERERS,
        run_info="Fixture run info", captured_pr=replace(_ARTIFACT_PR, head_sha=head, base_sha=head),
    ) == 0

    # base == head leaves the local changed-file diff empty, so the GitHub-side
    # read is reached and must carry the owning session's auth.
    assert seen == [auth]
    assert json.loads(destination.read_text())["head_sha"] == head
    assert "artifact-owner" not in destination.read_text()
    output = capsys.readouterr().out
    assert "Findings artifact prepared." in output and str(destination) not in output

    # The captured identity is required: the writer has no live-lookup fallback left.
    with pytest.raises(TypeError):
        write_findings_for_parsed(  # type: ignore[call-arg]
            repo, destination, [], auth=auth, kind="diagram",
            renderers=DEFAULT_RENDERERS,
            run_info="Fixture run info",
        )

def _feature_repo(tmp_path: Path) -> Path:
    """Real git repo with one committed change on ``feature`` over ``main``."""
    repo = tmp_path / "repo"
    _init_repo(repo)
    (repo / "app.py").write_text("VALUE = 1\n")
    _git(repo, "add", "app.py")
    _commit(repo, "base")
    _git(repo, "checkout", "-b", "feature")
    (repo / "app.py").write_text("VALUE = 2\n")
    _git(repo, "add", "app.py")
    _commit(repo, "feature")
    return repo

def _pin_findings_pr(monkeypatch: pytest.MonkeyPatch, target: Path) -> None:
    """Pin PR 7 at the checkout's head over ``main`` for the findings-out artifact."""
    head, base = git_ops.head_sha(target), _git(target, "rev-parse", "main")
    pr = PRInfo(number=7, head_sha=head, base_sha=base, base_ref="main", head_ref="feature", owner="o", repo="r",
                url="https://example.invalid/pr/7", pr_base_sha=base)
    monkeypatch.setattr("daydream.pr_review.find_pr_by_number", lambda *_a, **_k: pr)

@pytest.fixture
def silence_runner_ui(silence_console: Callable[..., None]) -> None:
    """Mute runner UI only; phase hero/model bindings stay live for the AWAKEN ordering test."""
    silence_console("daydream.runner")

@pytest.mark.usefixtures("fake_gh")
async def test_artifact_session_runner_cancellation_finalizes_then_propagates(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, make_spec: Callable[..., RunSpec],
) -> None:
    """A review cancelled on the ordinary route seals what it admitted before the cancellation escapes.

    The run owner cancels its backend and durably publishes partial evidence; the claim and its
    unfinished coverage are published, and the embedder's result handler is not called. Its model
    works in a captured source, so the checkout's public tree stays visible and unchanged meanwhile,
    and a user's edit or deletion under runs/ during the run is carried as it is.
    """

    reviewed = _feature_repo(tmp_path / "reviewed")
    public = reviewed / ".daydream"
    for relative, content in (("runs/earlier/evidence", b"earlier"), ("runs/deleted/evidence", b"deleted"),
                              ("custom/keep.txt", b"kept")):
        (public / relative).parent.mkdir(parents=True, exist_ok=True)
        (public / relative).write_bytes(content)
    seeded = public_tree(reviewed)
    reviewer = StubBackend(reviewed)
    reviewer.review_claims = [{"title": "Admitted before cancellation", "file": "app.py", "line": 1}]
    cancelled: list[bool] = []

    async def record_cancel() -> None:
        cancelled.append(True)
    monkeypatch.setattr(reviewer, "cancel", record_cancel)
    monkeypatch.setattr("daydream.run_session.create_backend", lambda *_args, **_kwargs: reviewer)
    caught: list[BaseException] = []
    exported = tmp_path / "cancelled-findings.json"
    _pin_findings_pr(monkeypatch, reviewed)
    spec = make_spec(reviewed, FindingsExportMode(exported), git=PinnedPRTarget(number=7, base="main"))
    handled: list[Any] = []

    async def review() -> None:
        try:
            await runner.run(spec, private_base=tmp_path / "private",
                             review_result_handler=handled.append)
        except BaseException as exc:
            caught.append(exc)
            raise
    observed: list[Any] = []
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
    assert len(caught) == 1 and isinstance(caught[0], anyio.get_cancelled_exc_class())
    assert cancelled and handled == [] and not exported.exists()
    run_dir, = (path for path in (public / "runs").iterdir() if path.name != "earlier")
    assert read_trajectory(run_dir / RUN_DOCUMENT_NAME)["extra"]["partial"] is True
    sealed = json.loads((reviewed / ".daydream/deep/committed-review.json").read_text())
    assert [claim["title"] for claim in sealed["claims"]] == ["Admitted before cancellation"]
    assert sealed["findings"] == [] and sealed["terminal_result"]["analysis_state"] == "incomplete"
    coverage = json.loads((reviewed / ".daydream/deep/review-coverage.json").read_text())
    assert coverage["run_id"] == sealed["run_id"]
    # Its summary is written beside it, though nothing is delivered.
    summary = json.loads((reviewed / ".daydream/deep/review-summary.json").read_text())
    assert (summary["run_id"], summary["terminal"]["pipeline_state"]) == (sealed["run_id"], "cancelled")
    assert "Admitted before cancellation" in (reviewed / ".review-output.md").read_text()
    assert not list((tmp_path / "private").rglob("review-capture-*"))
    assert (public / "runs/earlier/evidence").read_bytes() == b"edited during the run"
    assert not (public / "runs/deleted").exists() and (public / "custom/keep.txt").read_bytes() == b"kept"


@pytest.mark.usefixtures("fake_gh")
async def test_run_rejects_head_mismatch_on_real_worktree(
    monkeypatch: pytest.MonkeyPatch,
    silence_runner_ui: None,  # noqa: F841
    deep_target: Path, make_spec: Callable[..., RunSpec],
) -> None:
    async def _forbidden(*_args: Any, **_kwargs: Any) -> int:
        pytest.fail("a head mismatch must stop before flow dispatch")

    for name in ("run_review", "run_diagram", "run_improve"):
        monkeypatch.setattr(f"daydream.runner.{name}", _forbidden)
    spec = make_spec(deep_target, FixLoopMode(), review=ReviewOptions(approved_head_sha="DEADBEEF"))
    assert await runner.run(spec) == 1

async def test_owner_preflight_failure_never_reaches_identity_or_backend(
    monkeypatch: pytest.MonkeyPatch,
    silence_runner_ui: None,  # noqa: F841
    tmp_path: Path, make_spec: Callable[..., RunSpec],
) -> None:
    """Invalid ownership fails inside the run trace before token minting or backend creation.

    Configured App credentials make premature identity resolution observable.
    """
    monkeypatch.setenv("DAYDREAM_APP_ID", "12345")
    monkeypatch.setenv("DAYDREAM_APP_PRIVATE_KEY", "test-private-key")
    def mint_forbidden(*_args: object) -> None:
        pytest.fail("owner preflight failure must not mint an App installation token")
    def backend_forbidden(*_args: object, **_kwargs: object) -> None:
        pytest.fail("owner preflight failure must not construct a backend")
    monkeypatch.setattr("daydream.github_app._mint_installation_token", mint_forbidden)
    monkeypatch.setattr("daydream.run_session.create_backend", backend_forbidden)
    # A valid directory with no Git repository, on a posting run that would mint a token.
    spec = make_spec(tmp_path, PRCommentMode(), github=PinnedRepo("acme/widgets"))
    assert await runner.run(spec) == 1

async def test_capture_review_workspace_refuses_an_unpinned_comment_base(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Comment mode requires a pinned PR base."""
    work = WorkContext(repo=tmp_path, source=tmp_path, base_branch="main", base_sha="1" * 40, head_branch="feature",
                       head_sha="2" * 40, is_ephemeral=False, run_id="run-1")
    owner: Any = None
    monkeypatch.setattr("daydream.pr_review.find_pr_by_number", lambda *_a, **_k: _ARTIFACT_PR)
    monkeypatch.setattr("daydream.pr_review.capture_pr_base_tip", lambda *_a, **_k: None)
    monkeypatch.setattr("daydream.pr_review.find_open_pr", lambda *_a, **_k: _ARTIFACT_PR)
    for git, target in ((PinnedPRTarget(number=7), GitHubTarget(pr_number=7)),
                        (BranchTarget(branch="feature"), GitHubTarget()), (LocalCheckout(), GitHubTarget())):
        spec = RunSpec(mode=PRCommentMode(), git=git)
        with pytest.raises(git_ops.GitError, match="base could not be pinned"):
            async with capture_review_workspace(work, spec, owner, GitHubExecutionInput(), target):
                pytest.fail("an unpinned base yielded a captured workspace")


# --- Deep fix-cycle hero is followed by Model: dim line --------------------

def _fix_item(item_id: int = 1, *, severity: str = "medium") -> dict[str, Any]:
    """Build a validated merged item targeting the fixture's tracked file."""
    return {
        "id": item_id, "lens": "per-stack", "file": "main.py", "line": 1, "severity": severity,
        "description": f"{severity} issue in main.py", "confidence": "MEDIUM", "rationale": "rationale",
        "evidence": "main.py:1", "source_uids": [f"python:{item_id}"], "related_files": None,
    }

async def _stub_verify(*_a: Any, **_kw: Any) -> dict[str, Any]:
    return {"verdicts": []}

async def _stub_fix_verify(
    _backend: Any, _work: Any, items: list[dict[str, Any]], *_args: Any, **_kwargs: Any,
) -> list[dict[str, Any]]:
    """Resolve every canonical item for fix-cycle harnesses."""
    return [
        {"issue_id": item["id"], "verdict": "resolved", "reason": "harness"}
        for item in items
    ]

async def _noop_fix(*_a: Any, **_k: Any) -> dict[str, str]:
    return {}

async def _drive_fix_cycle_failing(
    monkeypatch: pytest.MonkeyPatch, target: Path, spec: RunSpec, *, script: list[Turn], repair_turn: Turn,
) -> tuple[int, ScriptedBackend, ScriptedBackend, list[bool]]:
    """Drive real test-and-heal after a scripted review. Stub verify/fix, spy on commits, forbid stdin,
    and reject excess healing via _BEYOND_SCRIPT. Return exit code, backends, and commit calls.

    Test execution runs as a real host process; the read-only summarizer runs on the
    TEST phase's backend. The heal turn runs on the FIX phase's backend (issue #1210) and
    is scripted through ``repair_turn`` rather than through ``script``.
    """
    reviewer = StubBackend(target)
    reviewer.review_claims = [{"title": _fix_item()["description"], "file": "main.py", "line": 1}]
    # The backend script observes phases; mute only terminal output.
    capture_agent_console(monkeypatch)
    monkeypatch.setattr("daydream.runner.console", type("C", (), {"print": lambda *a, **kw: None})())
    test_backend = ScriptedBackend(script=[*script, _BEYOND_SCRIPT], model="test-model-xyz")
    repair_backend = ScriptedBackend(script=[repair_turn, _BEYOND_SCRIPT], model="stub-model")
    # Route by phase above the pool's cache, which keys on the resolved backend and model alone.
    monkeypatch.setattr(
        BackendPool, "get",
        lambda _pool, phase, **_kwargs: (
            reviewer if phase in ("review", "arbiter") else test_backend if phase == "test" else repair_backend
        ),
    )
    monkeypatch.setattr("daydream.deep.fix_steps.phase_verify_recommendations", _stub_verify)
    monkeypatch.setattr("daydream.deep.fix_steps.phase_fix_verify", _stub_fix_verify)
    commit_calls: list[bool] = []
    async def _spy_commit(*_a: Any, **_k: Any) -> None:
        commit_calls.append(True)
    monkeypatch.setattr("daydream.deep.fix_steps.phase_fix_parallel", _noop_fix)
    monkeypatch.setattr("daydream.deep.fix_steps.phase_commit_push", _spy_commit)
    monkeypatch.setattr("daydream.phases.handoff.clipboard_available", lambda: False)
    def _forbidden_input(*_a: Any, **_k: Any) -> str:
        raise AssertionError("input() must not be called under --yes")
    monkeypatch.setattr("builtins.input", _forbidden_input)
    exit_code = await runner.run(spec)
    return exit_code, test_backend, repair_backend, commit_calls

def _assert_single_handoff(repo: Path, body: str) -> None:
    """Assert exactly one handoff, whose authored text is ``body``.

    The host appends its own sections after the turn's text (the repair-attempt
    record names a run-scoped execution id, so it can never be part of a
    fixed expected body), so the authored text is matched as a prefix.
    """
    handoffs = list(repo.glob(".daydream/runs/*/handoff.md"))
    assert len(handoffs) == 1, f"expected exactly one handoff.md, got {handoffs!r}"
    assert handoffs[0].read_text(encoding="utf-8").startswith(body)

@pytest.mark.usefixtures("fake_gh")
async def test_fix_cycle_failing_tests_bounded_fix_then_handoff(
    monkeypatch: pytest.MonkeyPatch, feature_branch_repo: Path, make_spec: Callable[..., RunSpec],
) -> None:
    """Unattended failure runs one heal attempt, then writes a handoff and exits 1.

    The real cycle follows fail/fix/fail/summary, never reads stdin, and emits one fix prompt.
    The fix prompt is served by the FIX backend; only the summary stays on TEST.
    """
    calls: list[tuple[str, str]] = []  # (kind, payload)
    def _hero_spy(_console: Any, title: Any, _description: Any) -> None:
        calls.append(("hero", title))
    def _dim_spy(_console: Any, message: Any) -> None:
        calls.append(("dim", message))
    monkeypatch.setattr("daydream.ui.print_phase_hero", _hero_spy)
    monkeypatch.setattr("daydream.ui.print_dim", _dim_spy)
    exit_code, test_backend, repair_backend, commit_calls = await _drive_fix_cycle_failing(
        monkeypatch, feature_branch_repo,
        make_spec(feature_branch_repo, FixLoopMode(test_command="false")),
        # Suite executions are host processes; reject a second TEST backend turn after the handoff.
        script=[_handoff_turn("# Handoff\n\n--yes bounded fix failure")],
        repair_turn=_FIX_TURN,
    )
    assert exit_code == 1
    _assert_single_handoff(feature_branch_repo, "# Handoff\n\n--yes bounded fix failure")
    assert commit_calls == [], "a commit ran despite tests failing"
    assert len(test_backend.prompts) == 1, test_backend.prompts
    assert "read-only failure-summarizer" in test_backend.prompts[0]
    assert test_backend.read_only_calls == [True]
    verdict = json.loads((feature_branch_repo / ".daydream" / "deep" / "test-verdict.json").read_text())
    assert len(verdict["attempts"]) == 2
    assert all(attempt["kind"] == "host" and not attempt["passed"] for attempt in verdict["attempts"])
    assert len(verdict["repairs"]) == 1
    # The single bounded repair turn ran on the FIX-configured backend, never on TEST.
    repair = repair_backend.prompts[0]
    assert "Analyze the failures and fix them" in repair and "CONCISE MODE" not in repair
    assert all(value in repair.lower() for value in ("generated", "migration", "package manifests", "lockfile update"))
    assert repair_backend.read_only_calls == [False]
    assert all("Analyze the failures and fix them" not in p for p in test_backend.prompts), test_backend.prompts

    awaken_idx = next(( i for i, (kind, payload) in enumerate(calls) if kind == "hero" and payload == "AWAKEN" ), None)
    assert awaken_idx is not None, f"AWAKEN hero never rendered; calls={calls!r}"
    assert awaken_idx + 1 < len(calls), "AWAKEN hero has no following call"
    next_kind, next_payload = calls[awaken_idx + 1]
    assert next_kind == "dim", (
        f"Call after AWAKEN hero was not a dim line; got {(next_kind, next_payload)!r}"
    )
    assert next_payload == "Model: test-model-xyz", (
        f"Dim line after AWAKEN hero did not echo the test backend's model; got {next_payload!r}"
    )

@pytest.mark.parametrize(
    'flow', [DaydreamRunFlow.PR, ]
)
def test_manifest_identity_preserves_mode_capabilities(
    tmp_path: Path, flow: DaydreamRunFlow, make_work: Callable[..., WorkContext],
) -> None:
    work = make_work(tmp_path)
    repo = RepoConfig(phases={"fix": PhaseSettings(backend="codex"), "test": PhaseSettings(backend="pi")})
    identity = capture_manifest_run_identity(make_session(work, repo=repo), flow)
    runs_fix = flow in (DaydreamRunFlow.NORMAL, DaydreamRunFlow.DEEP, DaydreamRunFlow.PR)
    runs_test = flow in (DaydreamRunFlow.NORMAL, DaydreamRunFlow.DEEP)
    assert identity.fix_backend == ("codex" if runs_fix else None)
    assert identity.test_backend == ("pi" if runs_test else None)
    assert identity.phases.fix is runs_fix
    assert identity.phases.test is runs_test
    assert identity.phases.merge is (flow in (DaydreamRunFlow.NORMAL, DaydreamRunFlow.DEEP, DaydreamRunFlow.TTT))
    assert identity.phases.push is runs_test
    assert identity.phases.remote_ci is runs_test
    # The labels follow the mode that ran.
    review_only = make_session(work, spec=RunSpec(mode=LocalReviewMode(), target=tmp_path))
    review = capture_manifest_run_identity(review_only, DaydreamRunFlow.TTT)
    assert review.review_only is True
