"""Dataset capture and the run bundle through real runner/worktree paths with only backend calls mocked."""

from __future__ import annotations

import copy
from typing import TYPE_CHECKING

from daydream import run_spec as rs
from daydream.git.repo import GitRepo
from daydream.runner import run
from tests.harness.dataset import read_runs
from tests.harness.git_helpers import bare_remote, git
from tests.harness.specs import make_spec
from tests.harness.stub_backend import StubBackend, force_interactive

if TYPE_CHECKING:
    from pathlib import Path

    import pytest

    from tests.harness.remote_ci import NoCIRemote

MARK = "# daydream recommended change"


async def test_deep_run_bundles_records_and_separates_recommended_from_reviewed_patch(
    multi_stack_target: Path, monkeypatch: pytest.MonkeyPatch, tmp_path: Path, no_ci_remote: NoCIRemote,
) -> None:
    target, store = multi_stack_target, tmp_path / "records"
    repo, remote = GitRepo(target), bare_remote(tmp_path / "origin.git")
    head_before = repo.head_sha()
    no_ci_remote.connect(target, remote)
    force_interactive(monkeypatch)
    stub = StubBackend(target)
    monkeypatch.setattr("daydream.run_session.create_backend", lambda *_args, **_kwargs: copy.copy(stub))
    stub.fix_edit_line = MARK + "\n"
    stub.review_claims = [{"title": "Sample issue", "file": "api.py", "line": 1}]
    assert await run(make_spec(
        target, rs.FixLoopMode(), interaction=rs.Interactive("yes"),
        git=rs.PinnedPRTarget(number=no_ci_remote.pr_number), github=rs.PinnedRepo(no_ci_remote.base_repository),
        evidence=rs.EvidenceOptions(capture=True, store_path=store), archive=rs.DumpBundle(tmp_path / "bundle"))) == 0
    head_after = repo.head_sha()
    assert git(remote, "rev-parse", "refs/heads/feature") == head_after != head_before
    run_dir = tmp_path / "bundle"
    recommended = (run_dir / "recommended.patch").read_text()
    assert (MARK in recommended, MARK in (run_dir / "diff.patch").read_text()) == (True, False)
    captured = read_runs(store)[0]
    patch = captured["recommended_patch"]["value"]
    assert (patch["patch"], patch["capture"]["capture_point"]) == (recommended, "post_test")
