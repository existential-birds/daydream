from __future__ import annotations

import shutil
import subprocess
from base64 import b64encode
from typing import TYPE_CHECKING, Any

import pytest

from daydream.git.models import GitError, SnapshotPreparationError
from daydream.git.repo import GitRepo, clone
from daydream.git.worktree_state import writable_copy
from tests.harness.git_helpers import commit, git, init_repo, repo_with_main, write_and_stage

if TYPE_CHECKING:
    from pathlib import Path


def test_run_and_clone_redact_credentials_and_retry_only_read_timeouts(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[tuple[list[str], dict[str, str]]] = []

    def failing(cmd: list[str], **kwargs: Any) -> subprocess.CompletedProcess[bytes]:  # noqa: ANN401 -- run double
        calls.append((cmd, kwargs["env"] or {}))
        if cmd[1] == "slow":
            raise subprocess.TimeoutExpired(cmd, kwargs["timeout"])
        stderr = b"fatal: unable to access 'https://user:ghp_canaryfake123@unreachable.invalid/o/r.git/'"
        return subprocess.CompletedProcess(cmd, 128, b"", stderr)

    monkeypatch.setattr(subprocess, "run", failing)
    repo = GitRepo(tmp_path)
    for attempt in (lambda: repo.run("fetch", check="git fetch failed"),
                    lambda: clone("https://github.com/o/r.git", tmp_path / "out", token="ghp_canaryfake123")):
        with pytest.raises(GitError) as raised:
            attempt()
        assert "ghp_canaryfake123" not in str(raised.value)
    argv, env = calls[-1]
    assert ("ghp_canaryfake123" not in " ".join(argv),
            b64encode(b"x-access-token:ghp_canaryfake123").decode() in env["GIT_CONFIG_VALUE_0"]) == (True, True)
    for operation, attempts in ((repo.read, 3), (repo.run, 1)):
        calls.clear()
        with pytest.raises(GitError, match="timed out"):
            operation("slow")
        assert len(calls) == attempts


def test_ref_remote_and_base_queries_fail_closed(git_repo: Path) -> None:
    repo = GitRepo(git_repo)
    assert (repo.ref_exists("-not-a-ref"), repo.is_ancestor("-not-a-ref"), repo.merge_base("absent") is None) == (
        False, False, True)
    oldest = repo.head_sha()
    git(git_repo, "checkout", "-b", "feature")
    write_and_stage(git_repo, "feature.txt", "feature\n")
    head = commit(git_repo, "feature")
    git(git_repo, "update-ref", "refs/remotes/one/main", head)
    git(git_repo, "update-ref", "refs/remotes/two/main", oldest)
    with pytest.raises(GitError, match="exact PR head"):
        repo.resolve_pr_merge_base([], "refs/heads/main", "HEAD")
    with pytest.raises(GitError, match="invalid PR base ref"):
        repo.resolve_pr_merge_base([], "main", head)
    with pytest.raises(GitError, match="fetch/align the base remote"):
        repo.resolve_pr_merge_base(["refs/remotes/one/main", "refs/remotes/two/main"], "refs/heads/main", head)
    git(git_repo, "remote", "add", "origin", "https://github.com/acme/widgets.git")
    upstream = git(git_repo, "commit-tree", git(git_repo, "rev-parse", "HEAD^{tree}"), "-p", head, "-m", "upstream")
    git(git_repo, "update-ref", "refs/remotes/origin/main", upstream)
    git(git_repo, "branch", "--set-upstream-to=origin/main", "main")
    assert repo.merge_base("main") == head
    git(git_repo, "config", "remote.broken.fetch", "+refs/heads/*:refs/remotes/broken/*")
    with pytest.raises(GitError, match=r"remote 'broken'.*fetch URL"):
        repo.remote_urls()
    (git_repo / "nested").mkdir()
    with pytest.raises(GitError, match="pass the worktree root"):
        GitRepo(git_repo / "nested").assert_is_worktree()
    (git_repo / ".git" / "HEAD").write_text("invalid head contents\n")
    with pytest.raises(GitError):
        repo.is_unborn_head()


def test_update_refs_feature_history_and_writable_copy(tmp_path: Path, git_repo: Path) -> None:
    repo = GitRepo(repo_with_main(tmp_path, name="update_refs_inject"))
    oid = repo.head_sha()
    for bad, value in (("refs/heads/bad\nname", oid), ("-dash-start", oid), ("refs/heads/ok", "not-a-sha")):
        with pytest.raises(GitError, match="invalid ref update"):
            repo.update_refs({bad: value})
    assert repo.branch_diff("main", exclude=["a.txt", "b.txt"]) == ""
    for name in ("staged/a.txt", "to-directory"):
        write_and_stage(git_repo, name, "old\n")
    commit(git_repo, "mixed source tree")
    shutil.rmtree(git_repo / "staged")
    (git_repo / "staged").write_bytes(b"staged replacement")
    (git_repo / "to-directory").unlink()
    (git_repo / "to-directory").mkdir()
    (git_repo / "to-directory/child.txt").write_bytes(b"child")
    git(git_repo, "add", "-A")
    copy = writable_copy(git_repo, tmp_path / "copy", include_untracked=False).repo
    assert (copy / "staged").read_bytes() == b"staged replacement"
    init_repo(linked := tmp_path / "linked")
    write_and_stage(linked, "parent/child.txt", "tracked\n")
    commit(linked, "tracked parent")
    shutil.rmtree(linked / "parent")
    (linked / "parent").symlink_to(tmp_path, target_is_directory=True)
    with pytest.raises(SnapshotPreparationError, match="symlinked parent"):
        writable_copy(linked, tmp_path / "refused", include_untracked=False)
