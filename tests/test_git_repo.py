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


def _identity(repo: Path) -> tuple[str, str, bytes, str]:
    """Observe HEAD, worktree/index status, exact staged bytes, and all refs."""
    return (git(repo, "rev-parse", "HEAD"), git(repo, "status", "--short"), GitRepo(repo).staged_patch(),
            git(repo, "for-each-ref", "--format=%(refname) %(objectname)"))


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
def test_update_refs_and_feature_history_window(tmp_path: Path) -> None:
    repo = GitRepo(repo_with_main(tmp_path, name="update_refs_inject"))
    oid = repo.head_sha()
    for bad, value in (("refs/heads/bad\nname", oid), ("-dash-start", oid), ("refs/heads/ok", "not-a-sha")):
        with pytest.raises(GitError, match="invalid ref update"):
            repo.update_refs({bad: value})
    repo = GitRepo(path := repo_with_main(tmp_path, name="feature_window"))
    repo.create_branch("feat/slash-name")
    write_and_stage(path, "shared.txt", "line 15 FEAT\n")
    commit(path, "feature")
    assert "+line 15 FEAT" in repo.branch_diff("main")
def test_writable_copy_preserves_mixed_index_and_refuses_symlinked_parents(
    tmp_path: Path, git_repo: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    write_and_stage(git_repo, {"staged/a.txt": "old\n", "staged/b.txt": "old\n", "to-directory": "old\n"})
    for name in (" leading and trailing ", "line\nbreak"):
        write_and_stage(git_repo, name, b"tracked\x00\xff")
    commit(git_repo, "mixed source tree")
    shutil.rmtree(git_repo / "staged")
    (git_repo / "staged").write_bytes(b"staged replacement\x00\xff")
    (git_repo / "to-directory").unlink()
    (git_repo / "to-directory").mkdir()
    (git_repo / "to-directory/child.txt").write_bytes(b"child\x00\xff")
    git(git_repo, "add", "-A")
    before = _identity(git_repo)
    (hostile := tmp_path / "hostile-config").write_text("[include]\n\tpath = /x\n[core]\n\thooksPath = /x\n")
    with monkeypatch.context() as inherited:
        inherited.setenv("GIT_DIR", str(tmp_path / "elsewhere"))
        inherited.setenv("GIT_CONFIG_GLOBAL", str(hostile))
        inherited.setenv("GIT_INDEX_FILE", str(tmp_path / "index"))
        copy = writable_copy(git_repo, tmp_path / "copy", include_untracked=False).repo
    assert ((copy / "staged").read_bytes(), (copy / "to-directory/child.txt").read_bytes(),
            (copy / "line\nbreak").read_bytes()) == (
        b"staged replacement\x00\xff", b"child\x00\xff", b"tracked\x00\xff")
    copied = GitRepo(copy)
    assert (copied.staged_patch(), copied.remote_urls(), _identity(git_repo)) == (before[2], {}, before)
    init_repo(linked := tmp_path / "linked")
    write_and_stage(linked, "parent/child.txt", "tracked\n")
    commit(linked, "tracked parent")
    shutil.rmtree(linked / "parent")
    (linked / "parent").symlink_to(tmp_path, target_is_directory=True)
    with pytest.raises(SnapshotPreparationError, match="symlinked parent"):
        writable_copy(linked, tmp_path / "refused", include_untracked=False)
