"""Exact pushed-SHA remote CI: strict rows, pure verdict evaluation, and the policy-once polling waiter."""

from __future__ import annotations

from typing import Any

import anyio
import pytest

from daydream.fix.finalize import report_ci
from daydream.remote_ci import (
    CheckRunObs,
    CIObservation,
    LegacyStatusObs,
    Policy,
    Poll,
    PullRow,
    RemoteCIOutcome,
    RemoteCITarget,
    RequiredContext,
    Timing,
    evaluate,
    observations,
)
from daydream.remote_ci.wait import Limits, branch_policy, wait
from tests.harness.fake_gh import FakeGh

PUSHED = "1" * 40
MERGE = "2" * 40
BASE = "repos/example/project"
TARGET = RemoteCITarget(base_repository="example/project", base_ref="main", head_repository="contributor/fork",
                        head_ref="feature/ci", pr_number=42, pr_url="https://github.com/example/project/pull/42",
                        remote="origin", pushed_sha=PUSHED)
SECRET = "sk-12345678901234567890"


def _pull(head: str = PUSHED, /, **overrides: object) -> dict[str, Any]:
    row: dict[str, Any] = {
        "number": 42, "html_url": TARGET.pr_url, "state": "open", "merge_commit_sha": None,
        "base": {"ref": "main", "repo": {"full_name": "Example/Project"}},
        "head": {"ref": "feature/ci", "sha": head, "repo": {"full_name": "Contributor/Fork"}}}
    return {**row, **overrides}


def _check(row_id: int, name: str, conclusion: str | None = "success", *, sha: str = PUSHED, app_id: int = 10,
           status: str = "completed", url: str | None = None, summary: str | None = None) -> dict[str, Any]:
    return {"id": row_id, "name": name, "head_sha": sha, "app": {"id": app_id}, "status": status,
            "conclusion": conclusion, "details_url": url, "output": {"title": None, "summary": summary}}


def _status(row_id: int, context: str, state: str = "success") -> dict[str, Any]:
    return {"id": row_id, "context": context, "state": state, "target_url": None, "description": None}


def _run(context: str, state: str = "pass", app_id: int = 10) -> CheckRunObs:
    return CheckRunObs(context=context, app_id=app_id, state=state, raw_state=state)  # type: ignore[arg-type]


def _timing(elapsed: float, stable: int = 2) -> Timing:
    return Timing(discovery_s=60, completion_s=120, stable_required=2, elapsed_s=elapsed, stable_polls=stable)


def _poll(*observed: CIObservation, merge: tuple[CIObservation, ...] = (), head: str = PUSHED,
          **pull: object) -> Poll:
    return Poll(pull=PullRow.model_validate(_pull(head, **pull)), head=observed, merge=merge)


def test_observations_keep_the_latest_row_per_identity_and_fail_closed_on_foreign_or_unknown_rows() -> None:
    """The newest check per (name, app) and status per context count; URLs and prose are redacted and bounded."""
    found = observations(
        [_check(2, "Build", "failure"), _check(1, "Build"), _check(3, "Build", None, app_id=11, status="queued"),
         _check(4, "Lint", url=f"https://ci.test/run?token={SECRET}&X-Amz-Signature={SECRET}&sig={SECRET}",
                summary=f"Bearer {SECRET} " + "x" * 3000),
         _check(5, "Unsafe", url="https://user:pw@ci.test/run")],
        [_status(9, "lint", "pending"), _status(8, "LINT", "failure")], sha=PUSHED)
    assert [(o.source, o.context, o.state, getattr(o, "app_id", None)) for o in found] == [
        ("check_run", "Build", "fail", 10), ("check_run", "Build", "pending", 11), ("check_run", "Lint", "pass", 10),
        ("check_run", "Unsafe", "pass", 10), ("status", "lint", "pending", None)]
    lint, unsafe = found[2], found[3]
    assert SECRET not in (lint.url or "") + (lint.diagnostic or "") and len(lint.diagnostic or "") <= 2000
    assert (lint.url or "").startswith("https://ci.test/run?")
    assert unsafe.url is None, "credentialed URLs never become evidence"
    rejected: list[tuple[list[dict[str, object]], list[dict[str, object]]]] = [
        ([_check(1, "Build", sha=MERGE)], []), ([_check(1, "Build", "mystery")], []),
        ([], [_status(1, "ci", "exploded")]), ([{"id": 1}], []), ([_check(1, "Build", None)], []),
        ([_check(1, "Build", "success", status="queued")], [])]
    for checks, statuses in rejected:
        with pytest.raises(ValueError, match=r"different SHA|strict validation|exactly when it is completed"):
            observations(checks, statuses, sha=PUSHED)


@pytest.mark.parametrize(("policy", "poll", "elapsed", "stable", "expected"), [
    pytest.param(Policy(contexts=(RequiredContext(context="Build"),)), _poll(_run("Build", "fail")), 1, 1,
                 "failed", id="required-failure"),
    pytest.param(Policy(contexts=(RequiredContext(context="Build"),)), _poll(_run("Build", "pending")), 119, 9,
                 "pending", id="required-pending"),
    pytest.param(Policy(contexts=(RequiredContext(context="Build"),)), _poll(_run("Build", "pending")), 120, 9,
                 "timed_out", id="pending-at-completion"),
    pytest.param(Policy(contexts=(RequiredContext(context="Build"),)), _poll(), 59, 9, "pending",
                 id="required-not-yet-discovered"),
    pytest.param(Policy(contexts=(RequiredContext(context="Build"),)), _poll(), 60, 9, "missing",
                 id="required-missing-after-discovery"),
    pytest.param(Policy(), _poll(_run("Advisory", "pending")), 1, 9, "pending", id="policyless-reported-pending"),
    pytest.param(Policy(), _poll(_run("Advisory")), 1, 1, "pending", id="green-but-unstable"),
    pytest.param(Policy(), _poll(_run("Advisory")), 1, 2, "passed", id="green-and-stable"),
    pytest.param(Policy(), _poll(), 59, 9, "pending", id="nothing-before-discovery"),
    pytest.param(Policy(), _poll(), 60, 1, "pending", id="nothing-unstable"),
    pytest.param(Policy(), _poll(), 60, 2, "no_ci", id="observably-no-ci"),
    pytest.param(Policy(active_workflows=1), _poll(), 60, 9, "missing", id="active-workflow-never-reported"),
    pytest.param(Policy(), _poll(head="3" * 40), 59, 9, "pending", id="push-not-yet-head"),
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
    foreign = (_run("Build", app_id=11), LegacyStatusObs(context="build", state="pass", raw_state="success"))
    outcome = evaluate(TARGET, pinned, _poll(*foreign), _timing(60))
    assert outcome.status == "missing" and outcome.evidence is not None
    assert (outcome.evidence.missing, outcome.evidence.advisory) == (("Build (app 10)",), foreign)
    unpinned = Policy(contexts=(RequiredContext(context="BUILD"),))
    assert evaluate(TARGET, unpinned, _poll(*foreign), _timing(1)).status == "passed", "statuses match casefolded"

    merged = evaluate(TARGET, pinned, _poll(merge=(_run("Build"),), merge_commit_sha=MERGE), _timing(1))
    head_wins = evaluate(TARGET, pinned, _poll(_run("Build", "fail"), merge=(_run("Build"),),
                                               merge_commit_sha=MERGE), _timing(1))
    assert (merged.status, merged.evidence and merged.evidence.evidence_sha) == ("passed", MERGE)
    assert (head_wins.status, head_wins.evidence and head_wins.evidence.evidence_sha) == ("failed", PUSHED)

    printed: list[str] = []
    for name in ("print_info", "print_warning", "print_success"):
        monkeypatch.setattr(f"daydream.fix.finalize.ui.{name}", lambda _c, message: printed.append(message))
    report_ci(outcome)
    assert printed == ["Remote CI result: missing — required CI was not reported", "Missing CI: Build (app 10)"]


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


class _Clock:
    """A virtual monotonic clock that only ``sleep`` advances."""

    def __init__(self) -> None:
        self.now = 0.0

    async def sleep(self, delay: float) -> None:
        self.now += delay
        await anyio.lowlevel.checkpoint()


def _serve(fake_gh: FakeGh, pulls: list[dict[str, Any]], checks: list[dict[str, Any]]) -> None:
    """Serve an unprotected branch, successive PR rows (the last repeats), and fixed head check runs."""
    fake_gh.set_response("GET", f"{BASE}/rules/branches/main?per_page=100&page=1", [])
    fake_gh.set_response("GET", f"{BASE}/branches/main/protection/required_status_checks", None)
    fake_gh.set_response("GET", f"{BASE}/actions/workflows?per_page=100&page=1", {"total_count": 0, "workflows": []})
    fake_gh.set_response("GET", f"{BASE}/pulls/42", pulls[0] if len(pulls) == 1 else
                         lambda _payload: pulls.pop(0) if len(pulls) > 1 else pulls[0])
    fake_gh.set_response("GET", f"{BASE}/commits/{PUSHED}/check-runs?filter=latest&per_page=100&page=1",
                         {"total_count": len(checks), "check_runs": checks})
    fake_gh.set_response("GET", f"{BASE}/commits/{PUSHED}/statuses?per_page=100&page=1", [])


async def _wait(clock: _Clock, published: list[RemoteCIOutcome]) -> RemoteCIOutcome:
    return await wait(TARGET, auth=None, publish=published.append, limits=Limits(poll_s=10, discovery_s=60,
                      completion_s=120), clock=lambda: clock.now, sleep=clock.sleep)


async def test_wait_reads_policy_once_publishes_every_poll_and_supersedes_a_moved_head(fake_gh: FakeGh) -> None:
    clock, published = _Clock(), list[RemoteCIOutcome]()
    _serve(fake_gh, [_pull()], [_check(1, "Build")])
    assert (await _wait(clock, published)).status == "passed"
    assert [outcome.status for outcome in published] == ["pending", "passed"]
    assert [len(fake_gh.calls("GET", f"{BASE}/{path}")) for path in (
        "rules/branches/main", "branches/main/protection/required_status_checks", "actions/workflows",
        "pulls/42")] == [1, 1, 1, 2]

    clock, published = _Clock(), list[RemoteCIOutcome]()
    _serve(fake_gh, [_pull("3" * 40), _pull(), _pull("4" * 40)], [_check(1, "Build", None, status="queued")])
    outcome = await _wait(clock, published)
    assert [o.status for o in published] == ["pending", "pending", "superseded"]
    assert outcome.reason == "the pull request head changed after binding to the pushed commit"


async def test_wait_fails_closed_on_unavailable_or_expired_evidence(fake_gh: FakeGh) -> None:
    """API errors and malformed rows are unavailable with a redacted diagnostic; an expired budget is timed out."""
    for pull in ({"__error__": f"HTTP 500 token={SECRET}"}, _pull(state="merged", title=SECRET)):
        clock, published = _Clock(), list[RemoteCIOutcome]()
        _serve(fake_gh, [pull], [])
        outcome = await _wait(clock, published)
        assert (outcome.status, published) == ("unavailable", [outcome])
        assert outcome.diagnostic and SECRET not in outcome.diagnostic and len(outcome.diagnostic) <= 2000

    times = iter([0.0, 10_000.0])
    published = list[RemoteCIOutcome]()
    outcome = await wait(TARGET, auth=None, publish=published.append, clock=lambda: next(times, 10_000.0))
    assert (outcome.status, outcome.evidence, published) == ("timed_out", None, [outcome])


@pytest.mark.parametrize("interrupt", ["cancelled", "keyboard"])
async def test_wait_interruption_publishes_cancelled_then_propagates(fake_gh: FakeGh, interrupt: str) -> None:
    _serve(fake_gh, [_pull()], [_check(1, "Build", None, status="in_progress")])
    published: list[RemoteCIOutcome] = []
    with anyio.CancelScope() as scope:
        async def stop(_delay: float) -> None:
            if interrupt == "keyboard":
                raise KeyboardInterrupt
            scope.cancel()
            await anyio.lowlevel.checkpoint()

        if interrupt == "keyboard":
            with pytest.raises(KeyboardInterrupt):
                await wait(TARGET, auth=None, publish=published.append, sleep=stop)
        else:
            await wait(TARGET, auth=None, publish=published.append, sleep=stop)
    assert scope.cancelled_caught is (interrupt == "cancelled")
    assert [o.status for o in published] == ["pending", "cancelled"]
    assert published[-1].evidence == published[0].evidence and published[-1].target == TARGET
