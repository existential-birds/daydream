"""Dataset capture and the run bundle through real runner/worktree paths with only backend calls mocked.

Verify the recorded provenance and the separate recommended versus reviewed patches of a deep run.
"""

from __future__ import annotations

import copy
import json
from pathlib import Path

import pytest

from daydream.dataset import LocalRecordStore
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
from daydream.training.labeler_signals import local_commit_applied_signal
from tests.harness.dataset import read_records
from tests.harness.git_helpers import bare_remote, git
from tests.harness.remote_ci import NoCIRemote
from tests.harness.specs import make_spec
from tests.harness.stub_backend import (
    StubBackend,
    force_interactive,
    silence,
)
from tests.harness.trajectory import diff_adding, read_trajectory


async def _run_real_phases_deep(
    multi_stack_target: Path, monkeypatch: pytest.MonkeyPatch, work_dir: Path, no_ci_remote: NoCIRemote,
    dataset_store: Path,
) -> tuple[Path, int]:
    """Run real internal phases against a bare remote; return ``(remote, exit_code)``."""
    remote = bare_remote(work_dir / "origin.git")
    no_ci_remote.connect(multi_stack_target, remote)
    silence(monkeypatch)
    force_interactive(monkeypatch)
    stub = StubBackend(multi_stack_target)
    # One instance per resolved phase backend, as the real factory builds them; the copies share the script.
    monkeypatch.setattr("daydream.run_session.create_backend", lambda name, model=None, **kwargs: copy.copy(stub))
    stub.fix_edit_line = "# daydream recommended change\n"
    stub.review_claims = [{"title": "Sample issue", "file": "api.py", "line": 1}]
    # Untracked repository policy: Pi by default, with the review phase on Codex.
    (multi_stack_target / ".daydream.toml").write_text('backend = "pi"\n\n[phases.review]\nbackend = "codex"\n')
    exit_code = await run(make_spec(
        multi_stack_target, FixLoopMode(), interaction=Interactive("yes"),
        git=PinnedPRTarget(number=no_ci_remote.pr_number), github=PinnedRepo(no_ci_remote.base_repository),
        evidence=EvidenceOptions(capture=True, store_path=dataset_store), archive=DumpBundle(work_dir / "bundle"),
    ))
    # Review context stays on the reviewer's own instances: no turn that may edit the checkout runs on one.
    assert {call["review_bound"] for call in stub.calls if call["review_instructions"]} == {True}
    assert {call["review_bound"] for call in stub.calls if not call["read_only"]} == {False}
    return remote, exit_code


async def test_deep_run_bundles_records_and_separates_recommended_from_reviewed_patch(
    multi_stack_target: Path, monkeypatch: pytest.MonkeyPatch, tmp_path: Path, no_ci_remote: NoCIRemote,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Bundle, record and push tracked fixes while the record names the reviewer that ran."""
    head_before = GitRepo(multi_stack_target).head_sha()
    base_before = GitRepo(multi_stack_target).resolve_diff_merge_base("main", head_before)
    original_diff = GitRepo(multi_stack_target).branch_diff("main")
    store = LocalRecordStore(tmp_path / "records")
    remote, exit_code = await _run_real_phases_deep(
        multi_stack_target, monkeypatch, tmp_path, no_ci_remote, store.root)
    assert exit_code == 0
    join = capsys.readouterr().out.split("Verdict Join", 1)[1].split("Total", 1)[0]
    assert "Matched" in join
    head_after = GitRepo(multi_stack_target).head_sha()
    assert head_after != head_before
    assert git(remote, "rev-parse", "refs/heads/feature") == head_after
    commit_message = git(multi_stack_target, "log", "-1", "--format=%B")
    assert "Daydream-Run:" in commit_message
    assert "Daydream-Version:" in commit_message

    run_dir = tmp_path / "bundle"
    trajectory = read_trajectory(run_dir / RUN_DOCUMENT_NAME)
    siblings = [read_trajectory(path) for path in siblings_directory(run_dir).glob(f"*{DOCUMENT_SUFFIX}")]
    assert len(siblings) >= 1
    for document in siblings:
        assert document["session_id"] == trajectory["session_id"]
    for document in (trajectory, *siblings):
        assert [step["step_id"] for step in document["steps"]] == list(range(1, len(document["steps"]) + 1))
        assert all(
            step["extra"]["daydream_run_flow"] == "deep" for step in document["steps"] if step["source"] == "agent"
        )
    assert not any("Run the project's test suite" in step.get("message", "") for step in trajectory["steps"])
    verdict = json.loads((multi_stack_target / ".daydream/deep/test-verdict.json").read_text())
    assert verdict["passed"] and [run["kind"] for run in verdict["runs"]] == ["passed"]

    # Stored records name the reviewer that ran: discovery on the review phase's backend, not on a phase
    # table this build ignores.
    review_model = ModelPolicy(ModelChoice(), load_repo_config(multi_stack_target)).model("review")
    assert trajectory["extra"]["review_backend"] == "codex"
    merge_events = [event for event in trajectory["extra"]["phase_events"] if event["phase"] == "merge"]
    assert len(merge_events) == 2
    assert {event["session_id"] for event in merge_events} == {trajectory["session_id"]}

    recommended = run_dir / "recommended.patch"
    diff = run_dir / "diff.patch"
    assert recommended.is_file()
    assert diff.is_file()
    recommended_text = recommended.read_text()
    diff_text = diff.read_text()
    assert recommended_text != diff_text
    assert "# daydream recommended change" in recommended_text
    assert "# daydream recommended change" not in diff_text
    # The sealed result and its summary live beside the other deep artifacts, so the run bundle retains them.
    assert (run_dir / "deep/review-summary.json").is_file()
    assert json.loads((run_dir / "deep/committed-review.json").read_text())["run_id"] == trajectory["session_id"]
    captured = read_records(store).runs[0]
    # The record lists each phase a review and fix can run, with what it resolved to; no retired phase is listed.
    resolved = captured["provenance"]["resolved_phases"]
    assert sorted(resolved) == ["arbiter", "fix", "review", "test", "verify"]
    assert (resolved["review"]["backend"], resolved["review"]["model"]) == ("codex", review_model)
    assert resolved["arbiter"]["backend"] == "pi" and resolved["fix"]["backend"] == "pi"
    task = captured["original_task"]["value"]
    assert (task["analyzed_revision"]["head_sha"], task["analyzed_revision"]["merge_base_sha"]) == (
        head_before, base_before)
    assert task["diff"] == original_diff and captured["final_state"]["value"]["head_sha"] == head_after
    assert captured["recommended_patch"]["value"]["patch"] == recommended_text
    item = captured["findings"]["value"]["items"][0]
    assert item["item_uid"] and item["source_uids"] == [item["uid"]]
    assert (item["description"], item["severity"]) == ("Sample issue", "medium")
    verification = captured["verification"]["value"]
    outcomes = verification["fix-outcomes.json"]
    assert outcomes["recommendations"][0]["issue_id"] == item["id"]
    assert outcomes["outcomes"][item["item_uid"]]["verdict"] == "resolved"
    assert captured["recommended_patch"]["value"]["capture"]["capture_point"] == "post_test"


def test_local_commit_applied_signal_uses_recommended_patch(tmp_path: Path,
) -> None:
    file_contents = "existing\nreviewed = 2\n"
    expected_verdict = "rejected"
    (tmp_path / "diff.patch").write_text(diff_adding("reviewed = 2"))
    (tmp_path / "recommended.patch").write_text(diff_adding("recommended = 1"))
    row = {"repo_slug": "org/repo", "head_sha": "abc", "branch": "feature",
           "recommended_patch": (tmp_path / "recommended.patch").read_text()}
    sig = local_commit_applied_signal(
        row, repo_clone=tmp_path, commits_since_fetcher=lambda repo, branch, since: ["c1"],
        file_at_fetcher=lambda repo, path, sha: file_contents,
    )
    assert sig.verdict == expected_verdict
