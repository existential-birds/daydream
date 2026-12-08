"""Dataset capture and the run bundle through real runner/worktree paths with only backend calls mocked."""

from __future__ import annotations

import copy
import json
from typing import TYPE_CHECKING, Any

from daydream.evidence.models import DOCUMENT_SUFFIX, RUN_DOCUMENT_NAME, siblings_directory
from daydream.git.repo import GitRepo
from daydream.repo_config import load_repo_config
from daydream.run_spec import (
    DumpBundle,
    EvidenceOptions,
    FixLoopMode,
    Interactive,
    ModelChoice,
    ModelPolicy,
    PinnedPRTarget,
    PinnedRepo,
)
from daydream.runner import run
from tests.harness.dataset import read_runs
from tests.harness.git_helpers import bare_remote, git
from tests.harness.specs import make_spec
from tests.harness.stub_backend import StubBackend, force_interactive, silence
from tests.harness.trajectory import read_trajectory

if TYPE_CHECKING:
    from pathlib import Path

    import pytest

    from tests.harness.remote_ci import NoCIRemote

MARK = "# daydream recommended change"


def _assert_bundle(run_dir: Path, target: Path) -> tuple[dict[str, Any], str]:
    """Check the bundled evidence documents and patches; return the root document and recommended patch."""
    trajectory = read_trajectory(run_dir / RUN_DOCUMENT_NAME)
    siblings = [read_trajectory(path) for path in siblings_directory(run_dir).glob(f"*{DOCUMENT_SUFFIX}")]
    assert siblings
    assert {document["session_id"] for document in siblings} == {trajectory["session_id"]}
    for document in (trajectory, *siblings):
        steps = document["steps"]
        assert [step["step_id"] for step in steps] == list(range(1, len(steps) + 1))
        assert {step["extra"]["daydream_run_flow"] for step in steps if step["source"] == "agent"} <= {"deep"}
    assert not any("Run the project's test suite" in step.get("message", "") for step in trajectory["steps"])
    verdict = json.loads((target / ".daydream/deep/test-verdict.json").read_text())
    assert verdict["passed"]
    assert [entry["kind"] for entry in verdict["runs"]] == ["passed"]
    # Discovery ran on the review phase's backend; the merge events belong to the root session.
    assert trajectory["extra"]["review_backend"] == "codex"
    merges = [event["session_id"] for event in trajectory["extra"]["phase_events"] if event["phase"] == "merge"]
    assert merges == [trajectory["session_id"]] * 2
    recommended, diff = (run_dir / "recommended.patch").read_text(), (run_dir / "diff.patch").read_text()
    assert MARK in recommended
    assert MARK not in diff
    # The sealed result and its summary live beside the other deep artifacts, so the bundle retains them.
    assert (run_dir / "deep/review-summary.json").is_file()
    assert json.loads((run_dir / "deep/committed-review.json").read_text())["run_id"] == trajectory["session_id"]
    return trajectory, recommended


async def test_deep_run_bundles_records_and_separates_recommended_from_reviewed_patch(
    multi_stack_target: Path, monkeypatch: pytest.MonkeyPatch, tmp_path: Path, no_ci_remote: NoCIRemote,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Bundle, record and push tracked fixes while the record names the reviewer that ran."""
    target, store = multi_stack_target, tmp_path / "records"
    repo = GitRepo(target)
    head_before = repo.head_sha()
    base_before, original_diff = repo.resolve_diff_merge_base("main", head_before), repo.branch_diff("main")
    remote = bare_remote(tmp_path / "origin.git")
    no_ci_remote.connect(target, remote)
    silence(monkeypatch)
    force_interactive(monkeypatch)
    stub = StubBackend(target)
    # One instance per resolved phase backend, as the real factory builds them; the copies share the script.
    monkeypatch.setattr("daydream.run_session.create_backend", lambda *_args, **_kwargs: copy.copy(stub))
    stub.fix_edit_line = MARK + "\n"
    stub.review_claims = [{"title": "Sample issue", "file": "api.py", "line": 1}]
    # Untracked repository policy: Pi by default, with the review phase on Codex.
    (target / ".daydream.toml").write_text('backend = "pi"\n\n[phases.review]\nbackend = "codex"\n')
    assert await run(make_spec(
        target, FixLoopMode(), interaction=Interactive("yes"),
        git=PinnedPRTarget(number=no_ci_remote.pr_number), github=PinnedRepo(no_ci_remote.base_repository),
        evidence=EvidenceOptions(capture=True, store_path=store), archive=DumpBundle(tmp_path / "bundle"),
    )) == 0
    # Review context stays on the reviewer's own instances: no turn that may edit the checkout runs on one.
    assert {call["review_bound"] for call in stub.calls if call["review_instructions"]} == {True}
    assert {call["review_bound"] for call in stub.calls if not call["read_only"]} == {False}
    assert "Matched" in capsys.readouterr().out.split("Verdict Join", 1)[1].split("Total", 1)[0]
    head_after = repo.head_sha()
    assert git(remote, "rev-parse", "refs/heads/feature") == head_after != head_before
    message = git(target, "log", "-1", "--format=%B")
    assert all(trailer in message for trailer in ("Daydream-Run:", "Daydream-Version:"))
    _, recommended = _assert_bundle(tmp_path / "bundle", target)

    captured = read_runs(store)[0]
    # The record lists each phase a review and fix can run, with what it resolved to; no retired phase is listed.
    resolved = captured["provenance"]["resolved_phases"]
    review_model = ModelPolicy(ModelChoice(), load_repo_config(target)).model("review")
    assert sorted(resolved) == ["arbiter", "fix", "review", "test", "verify"]
    assert (resolved["review"]["backend"], resolved["review"]["model"]) == ("codex", review_model)
    assert (resolved["arbiter"]["backend"], resolved["fix"]["backend"]) == ("pi", "pi")
    analyzed = captured["original_task"]["value"]
    assert (analyzed["analyzed_revision"]["head_sha"], analyzed["analyzed_revision"]["merge_base_sha"],
            analyzed["diff"]) == (head_before, base_before, original_diff)
    assert captured["final_state"]["value"]["head_sha"] == head_after
    patch = captured["recommended_patch"]["value"]
    assert (patch["patch"], patch["capture"]["capture_point"]) == (recommended, "post_test")
    item = captured["findings"]["value"]["items"][0]
    assert item["item_uid"]
    assert (item["source_uids"], item["description"], item["severity"]) == ([item["uid"]], "Sample issue", "medium")
    outcomes = captured["verification"]["value"]["fix-outcomes.json"]
    assert outcomes["recommendations"][0]["issue_id"] == item["id"]
    assert outcomes["outcomes"][item["item_uid"]]["verdict"] == "resolved"
