"""The suite-wide GitHub guard and the fake's absence and schema contracts."""

import subprocess
from pathlib import Path

import pytest

from daydream.git.github import GitHubClient, file_at_ref
from daydream.git.models import EnvTokenAuth, GitError, PathAbsentError, RepoId
from daydream.github_app import resolve_user_identity
from tests.harness import github_schema
from tests.harness.fake_gh import install_fake_gh, install_gh_guard


def test_gh_guard_fails_unowned_calls_while_fake_gh_owns_classifiable_absence(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """No request or ``gh`` process reaches GitHub without a fake, and the owning test fails even when
    production swallows the failure. A valueless canned response is an HTTP 404 production classifies."""
    guard = install_gh_guard(tmp_path / "guard", monkeypatch)
    assert resolve_user_identity(EnvTokenAuth(token="explicit")) == "unknown"
    assert resolve_user_identity() == "unknown"  # ambient: `gh auth token` reaches the guard shim
    assert subprocess.run(["sh", "-c", "gh auth status"], check=False).returncode == 1
    with pytest.raises(AssertionError, match="no fake") as failure:
        guard.finish()
    assert failure.value.args[0].splitlines()[1:] == ["gh auth token", "gh auth status", "GET /user"]

    fake_gh = install_fake_gh(monkeypatch)
    fake_gh.set_response("GET", "repos/o/r/contents/a.py")
    with pytest.raises(PathAbsentError):
        file_at_ref(GitHubClient(), RepoId(owner="o", name="r"), "0" * 40, "a.py")
    fake_gh.set_response("GET", "user", {"login": "fake"})
    assert resolve_user_identity() == "fake"
    with pytest.raises(GitError, match="no canned response"):
        GitHubClient().get("repos/o/r/unknown")
    assert len(guard.calls()) == 3

    # The GraphQL schema subset the fake validates against must flag fields GitHub does not define.
    bad = """
    query X($o:String!,$n:String!,$p:Int!) {
      repository(owner:$o,name:$n) { pullRequest(number:$p) { reviewThreads(first:50) {
        nodes { id isResolved isResolvedBy side startSide
                comments(first:100) { nodes { author { login type isBot } } } }
      } } }
    }
    """
    assert {"side", "startSide", "isResolvedBy", "isBot", "type"} <= github_schema.unknown_query_fields(bad)
