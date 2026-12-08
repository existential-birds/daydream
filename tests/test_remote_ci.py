"""Exact pushed-SHA remote CI: strict rows, pure verdict evaluation, the policy-once waiter and run cancellation."""

from __future__ import annotations

import asyncio
import json
from typing import TYPE_CHECKING

import pytest

from daydream.evidence.models import RUN_DOCUMENT_NAME
from daydream.fix.finalize import report_ci
from daydream.remote_ci import (
    CIObservation,
    Limits,
    ObservationState,
    Policy,
    Poll,
    PullRow,
    RemoteCIOutcome,
    RemoteCITarget,
    RequiredContext,
    Timing,
    branch_policy,
    evaluate,
    observations,
    wait,
)
from daydream.run_spec import FixLoopMode, PinnedPRTarget, PinnedRepo
from daydream.runner import run
from tests.harness.git_helpers import bare_remote, git, seed_feature_branch
from tests.harness.remote_ci import serve_commit_ci, serve_no_ci_policy, virtual_wait
from tests.harness.specs import make_spec
from tests.harness.stub_backend import install_stub_backend
from tests.harness.trajectory import read_trajectory

if TYPE_CHECKING:
    from pathlib import Path

    from tests.harness.fake_gh import FakeGitHubClient
    from tests.harness.remote_ci import NoCIRemote

PUSHED, MERGE, BASE = "1" * 40, "2" * 40, "repos/example/project"
TARGET = RemoteCITarget(base_repository="example/project", base_ref="main", head_repository="contributor/fork",
                        head_ref="feature/ci", pr_number=42, pr_url="https://github.com/example/project/pull/42",
                        remote="origin", pushed_sha=PUSHED)
SECRET = "sk-12345678901234567890"
BUILD = Policy(contexts=(RequiredContext(context="Build"),))


def _pull(head: str = PUSHED, /, **overrides: object) -> dict[str, object]:
    return {"number": 42, "html_url": TARGET.pr_url, "state": "open", "merge_commit_sha": None,
            "base": {"ref": "main", "repo": {"full_name": "Example/Project"}},
            "head": {"ref": "feature/ci", "sha": head, "repo": {"full_name": "Contributor/Fork"}}, **overrides}


def _check(row_id: int, name: str, conclusion: str | None = "success", **fields: object) -> dict[str, object]:
    return {"id": row_id, "name": name, "head_sha": PUSHED, "app": {"id": 10}, "status": "completed",
            "conclusion": conclusion, "details_url": None, "output": {"title": None, "summary": None}, **fields}


def _status(row_id: int, context: str, state: str = "success") -> dict[str, object]:
    return {"id": row_id, "context": context, "state": state, "target_url": None, "description": None}


def _run(context: str, state: ObservationState = "pass", app_id: int = 10) -> CIObservation:
    return CIObservation(source="check_run", context=context, app_id=app_id, state=state, raw_state=state)


def _timing(elapsed: float, stable: int = 2) -> Timing:
    return Timing(discovery_s=60, completion_s=120, stable_required=2, elapsed_s=elapsed, stable_polls=stable)


def _poll(*observed: CIObservation, merge: tuple[CIObservation, ...] = (), head: str = PUSHED,
          **pull: object) -> Poll:
    return Poll(pull=PullRow.model_validate(_pull(head, **pull)), head=observed, merge=merge)


def test_observations_keep_the_latest_row_per_identity_and_fail_closed_on_foreign_or_unknown_rows() -> None:
    """The newest check per (name, app) and status per context count; URLs and prose are redacted and bounded."""
    found = observations(
        [_check(2, "Build", "failure"), _check(1, "Build"), _check(3, "Build", None, app={"id": 11}, status="queued"),
         _check(4, "Lint", details_url=f"https://ci.test/run?token={SECRET}&X-Amz-Signature={SECRET}&sig={SECRET}",
                output={"summary": f"Bearer {SECRET} " + "x" * 3000}),
         _check(5, "Unsafe", details_url="https://user:pw@ci.test/run")],
        [_status(9, "lint", "pending"), _status(8, "LINT", "failure")], sha=PUSHED)
    assert [(o.source, o.context, o.state, o.app_id) for o in found] == [
        ("check_run", "Build", "fail", 10), ("check_run", "Build", "pending", 11), ("check_run", "Lint", "pass", 10),
        ("check_run", "Unsafe", "pass", 10), ("status", "lint", "pending", None)]
    lint, unsafe = found[2], found[3]
    assert SECRET not in (lint.url or "") + (lint.diagnostic or "")
    assert len(lint.diagnostic or "") <= 2000
    assert (lint.url or "").startswith("https://ci.test/run?")
    assert unsafe.url is None, "credentialed URLs never become evidence"
    rejected: list[tuple[list[dict[str, object]], list[dict[str, object]]]] = [
        ([_check(1, "Build", head_sha=MERGE)], []), ([_check(1, "Build", "mystery")], []),
        ([], [_status(1, "ci", "exploded")]), ([{"id": 1}], []), ([_check(1, "Build", None)], []),
        ([_check(1, "Build", "success", status="queued")], [])]
    for checks, statuses in rejected:
        with pytest.raises(ValueError, match=r"different SHA|strict validation|exactly when it is completed"):
            observations(checks, statuses, sha=PUSHED)


@pytest.mark.parametrize(("policy", "poll", "elapsed", "stable", "expected"), [
    pytest.param(BUILD, _poll(_run("Build", "fail")), 1, 1, "failed", id="required-failure"),
    pytest.param(BUILD, _poll(_run("Build", "pending")), 119, 9, "pending", id="required-pending"),
    pytest.param(BUILD, _poll(_run("Build", "pending")), 120, 9, "timed_out", id="pending-at-completion"),
    pytest.param(BUILD, _poll(), 59, 9, "pending", id="required-not-yet-discovered"),
    pytest.param(BUILD, _poll(), 60, 9, "missing", id="required-missing-after-discovery"),
    pytest.param(Policy(), _poll(_run("Advisory")), 1, 1, "pending", id="green-but-unstable"),
    pytest.param(Policy(), _poll(_run("Advisory")), 1, 2, "passed", id="green-and-stable"),
    pytest.param(Policy(), _poll(), 60, 2, "no_ci", id="observably-no-ci"),
    pytest.param(Policy(active_workflows=1), _poll(), 60, 9, "missing", id="active-workflow-never-reported"),
    pytest.param(Policy(), _poll(head="3" * 40), 60, 9, "missing", id="push-never-became-head"),
    pytest.param(Policy(), _poll(_run("Advisory"), state="closed"), 1, 9, "superseded", id="closed"),
    pytest.param(Policy(), _poll(_run("Advisory"), base={"ref": "release", "repo": {"full_name": "example/project"}}),
                 1, 9, "superseded", id="identity-changed"),
])
def test_evaluate_classifies_every_terminal_and_waiting_state(
    policy: Policy, poll: Poll, elapsed: float, stable: int, expected: str,
) -> None:
    assert evaluate(TARGET, policy, poll, _timing(elapsed, stable)).status == expected


def test_app_pinned_contexts_and_merge_fallback_bind_the_right_evidence(monkeypatch: pytest.MonkeyPatch) -> None:
    """A pinned context accepts only its app's check run; merge evidence counts only when the head has none."""
    pinned = Policy(contexts=(RequiredContext(context="Build", app_id=10),))
    foreign = (_run("Build", app_id=11),
               CIObservation(source="status", context="build", state="pending", raw_state="pending"))
    outcome = evaluate(TARGET, pinned, _poll(*foreign), _timing(60))
    assert outcome.evidence is not None
    assert (outcome.status, outcome.evidence.missing, outcome.evidence.advisory) == (
        "missing", ("Build (app 10)",), foreign)
    unpinned = Policy(contexts=(RequiredContext(context="BUILD"),))
    assert evaluate(TARGET, unpinned, _poll(*foreign), _timing(60)).status == "pending", "statuses match casefolded"
    merged = evaluate(TARGET, pinned, _poll(merge=(_run("Build"),), merge_commit_sha=MERGE), _timing(1))
    head_wins = evaluate(TARGET, pinned, _poll(_run("Build", "fail"), merge=(_run("Build"),),
                                               merge_commit_sha=MERGE), _timing(1))
    assert [(o.status, o.evidence and o.evidence.evidence_sha) for o in (merged, head_wins)] == [
        ("passed", MERGE), ("failed", PUSHED)]
    printed: list[str] = []
    for name in ("print_info", "print_warning", "print_success"):
        monkeypatch.setattr(f"daydream.fix.finalize.ui.{name}", lambda _c, message: printed.append(message))
    report_ci(outcome)
    assert printed == ["Remote CI result: missing — required CI was not reported", "Missing CI: Build (app 10)",
                       "Advisory not green CI: build"]


def test_policy_unions_rulesets_and_classic_protection_with_pinned_apps_winning() -> None:
    rules: list[dict[str, object]] = [{"type": "pull_request", "parameters": {"required_approving_review_count": 1}},
                                      {"type": "required_status_checks", "parameters": {"required_status_checks": [
                                          {"context": "Build", "integration_id": 10}, {"context": "Docs"}]}}]
    classic = {"strict": True, "contexts": ["Build", "Lint"], "checks": [{"context": "Lint", "app_id": None}]}
    workflows: list[dict[str, object]] = [{"id": 1, "state": "active"}, {"id": 2, "state": "disabled_manually"}]
    assert branch_policy(rules, classic, workflows) == Policy(contexts=(
        RequiredContext(context="Build", app_id=10), RequiredContext(context="Docs"), RequiredContext(context="Lint")),
        active_workflows=1)
    assert branch_policy([], None, []) == Policy()


def _serve(fake_gh: FakeGitHubClient, pulls: list[dict[str, object]], checks: list[dict[str, object]]) -> None:
    """Serve an unprotected branch, successive PR rows (the last repeats), and fixed head check runs."""
    serve_no_ci_policy(fake_gh, "example/project")
    fake_gh.set_response("GET", f"{BASE}/pulls/42", lambda _payload: pulls.pop(0) if len(pulls) > 1 else pulls[0])
    serve_commit_ci(fake_gh, "example/project", PUSHED, checks)


async def _wait(published: list[RemoteCIOutcome]) -> RemoteCIOutcome:
    return await virtual_wait(TARGET, auth=None, publish=published.append,
                              limits=Limits(poll_s=10, discovery_s=60, completion_s=120))


async def test_wait_reads_policy_once_publishes_every_poll_and_supersedes_a_moved_head(
    fake_gh: FakeGitHubClient,
) -> None:
    published: list[RemoteCIOutcome] = []
    _serve(fake_gh, [_pull()], [_check(1, "Build")])
    assert (await _wait(published)).status == "passed"
    assert [outcome.status for outcome in published] == ["pending", "passed"]
    assert [len(fake_gh.calls("GET", f"{BASE}/{path}")) for path in (
        "rules/branches/main", "branches/main/protection/required_status_checks", "actions/workflows",
        "pulls/42")] == [1, 1, 1, 2]
    published = []
    _serve(fake_gh, [_pull("3" * 40), _pull(), _pull("4" * 40)], [_check(1, "Build", None, status="queued")])
    outcome = await _wait(published)
    assert [o.status for o in published] == ["pending", "pending", "superseded"]
    assert outcome.reason == "the pull request head changed after binding to the pushed commit"


async def test_wait_fails_closed_on_unavailable_or_expired_evidence(fake_gh: FakeGitHubClient) -> None:
    """API errors and malformed rows are unavailable with a redacted diagnostic; an expired budget is timed out."""
    error: dict[str, object] = {"__error__": f"HTTP 500 token={SECRET}"}
    for pull in (error, _pull(state="merged", title=SECRET)):
        published: list[RemoteCIOutcome] = []
        _serve(fake_gh, [pull], [])
        outcome = await _wait(published)
        assert (outcome.status, published) == ("unavailable", [outcome])
        assert SECRET not in (outcome.diagnostic or SECRET)
        assert len(outcome.diagnostic or "") <= 2000
    times = iter([0.0, 10_000.0])
    published = []
    outcome = await wait(TARGET, auth=None, publish=published.append, clock=lambda: next(times, 10_000.0))
    assert (outcome.status, outcome.evidence, published) == ("timed_out", None, [outcome])


async def test_runner_remote_ci_cancellation_persists_the_cancelled_verdict(
    tmp_path: Path, workspaces_root: Path, monkeypatch: pytest.MonkeyPatch, fake_gh: FakeGitHubClient,
    no_ci_remote: NoCIRemote,
) -> None:
    """Cancellation releases the in-flight GitHub request before durable state; a stale verdict never survives."""
    project = tmp_path / "remote ci project"
    seed_feature_branch(project, base={"main.py": "A = 1\n"}, feature={"main.py": "A = 2\n"})
    no_ci_remote.connect(project, bare_remote(tmp_path / "remote ci origin.git"), block=True)
    verdict_path = project / ".daydream/deep/remote-ci-verdict.json"
    verdict_path.parent.mkdir(parents=True)
    verdict_path.write_text(json.dumps({"session_id": "old-session", "status": "failed"}))
    backend = install_stub_backend(monkeypatch, project)
    backend.review_claims = [{"title": "Add type hints to function", "file": "main.py", "line": 1}]
    backend.fix_edit_line = "# typed\n"
    task = asyncio.create_task(run(make_spec(project, FixLoopMode(test_command="true"), git=PinnedPRTarget(number=7),
                                             github=PinnedRepo(no_ci_remote.base_repository))))
    try:
        waiter = asyncio.ensure_future(asyncio.to_thread(fake_gh.blocked.wait, 30))
        done, _ = await asyncio.wait({waiter, task}, return_when=asyncio.FIRST_COMPLETED)
        fake_gh.blocked.set()
        await waiter
        assert task not in done, f"runner ended before the blocking remote-CI request started: {task!r}"
        # Mid-run artifacts stay private, and the accepted fix gate already retired the stale verdict.
        (live,) = workspaces_root.glob("*/runs/*/.daydream/deep")
        assert not (live / "remote-ci-verdict.json").exists()
    finally:
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
    assert fake_gh.released.is_set()
    verdict = json.loads(verdict_path.read_text())
    assert (verdict["status"], verdict["session_id"] != "old-session") == ("cancelled", True)
    assert verdict["target"]["pushed_sha"] == git(project, "rev-parse", "HEAD")
    verdict_bytes, calls = verdict_path.read_bytes(), len(fake_gh.records)
    await asyncio.sleep(0)
    assert (verdict_path.read_bytes(), len(fake_gh.records)) == (verdict_bytes, calls)
    trajectory = read_trajectory(project / ".daydream" / "runs" / verdict["session_id"] / RUN_DOCUMENT_NAME)
    (end,) = (event for event in trajectory["extra"]["phase_events"]
              if event["phase"] == "remote-ci" and event["event"] == "phase_end")
    assert (end["status"], end["reason_code"], end["metadata"]["stop_reason"]) == ("cancelled",) * 3
