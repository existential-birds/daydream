"""Real-Git proofs for :mod:`daydream.git.repo` and the writable copy in :mod:`daydream.git.worktree_state`."""

from __future__ import annotations

import shutil
import subprocess
from base64 import b64encode
from typing import TYPE_CHECKING, Any

import pytest

from daydream.artifacts.workspace_owner import CodeWorkspace
from daydream.git.models import GitError, SnapshotPreparationError
from daydream.git.repo import GitRepo, clone
from daydream.git.worktree_state import snapshot_index, writable_copy
from tests.conftest import _make_repo_with_main
from tests.harness.git_helpers import bare_remote, commit, git, init_repo, write_and_stage

if TYPE_CHECKING:
    from pathlib import Path


def _identity(repo: Path) -> tuple[str, str, bytes, str]:
    """Observe HEAD, worktree/index status, exact staged bytes, and all refs."""
    return (git(repo, "rev-parse", "HEAD"), git(repo, "status", "--short"), GitRepo(repo).staged_patch(),
            git(repo, "for-each-ref", "--format=%(refname) %(objectname)"))


def test_run_redacts_failures_and_retries_only_timeouts(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Credentials in Git diagnostics never reach errors; reads retry timeouts, mutations never replay."""
    calls: list[list[str]] = []

    def failing(cmd: list[str], **kwargs: Any) -> subprocess.CompletedProcess[bytes]:  # noqa: ANN401 -- run double
        calls.append(cmd)
        if cmd[1] == "slow":
            raise subprocess.TimeoutExpired(cmd, kwargs["timeout"])
        stderr = b"fatal: unable to access 'https://user:ghp_canaryfake123@unreachable.invalid/o/r.git/'"
        return subprocess.CompletedProcess(cmd, 128, b"", stderr)

    monkeypatch.setattr(subprocess, "run", failing)
    repo = GitRepo(tmp_path)
    with pytest.raises(GitError) as raised:
        repo.run("fetch", check="git fetch failed")
    assert "ghp_canaryfake123" not in str(raised.value)
    calls.clear()
    with pytest.raises(GitError, match="timed out"):
        repo.read("slow")
    assert len(calls) == 3
    calls.clear()
    with pytest.raises(GitError, match="timed out"):
        repo.run("slow")
    assert len(calls) == 1


def test_ref_remote_and_base_queries_fail_closed(tmp_path: Path, git_repo: Path) -> None:
    """Dash-leading or missing refs never reach Git as options, PR bases resolve only from agreeing remotes,
    remote reads and upstream merge bases follow configuration, and failed enumeration never reads as empty."""
    repo = GitRepo(git_repo)
    assert repo.ref_exists("-not-a-ref") is False
    assert repo.ref_exists("--exec=evil") is False
    assert repo.is_ancestor("missing") is False
    assert repo.is_ancestor("-not-a-ref") is False
    assert repo.merge_base("-no-such-ref") is None
    assert repo.merge_base("main", "-no-such-ref") is None
    for head in ("HEAD", "f" * 40):
        with pytest.raises(GitError, match="exact PR head"):
            repo.resolve_pr_merge_base([], "refs/heads/main", head)
    for local_ref in ("main", "refs/heads/main~1"):
        with pytest.raises(GitError, match="invalid PR base ref"):
            repo.resolve_pr_merge_base([], local_ref, repo.head_sha())
    oldest = repo.head_sha()
    write_and_stage(git_repo, "base-update.txt", "new base\n")
    newer = commit(git_repo, "base update")
    git(git_repo, "checkout", "-b", "feature")
    write_and_stage(git_repo, "feature.txt", "feature\n")
    head = commit(git_repo, "feature")
    git(git_repo, "update-ref", "refs/remotes/one/main", newer)
    git(git_repo, "update-ref", "refs/remotes/two/main", oldest)
    with pytest.raises(GitError, match="fetch/align the base remote"):
        repo.resolve_pr_merge_base(["refs/remotes/one/main", "refs/remotes/absent/main", "refs/remotes/two/main"],
                                   "refs/heads/main", head)
    assert repo.remote_urls() == {}
    assert repo.remote_url() is None
    git(git_repo, "remote", "add", "origin", "https://github.com/acme/widgets.git")
    assert repo.remote_url() == "https://github.com/acme/widgets.git"
    assert repo.remote_url("absent") is None
    # A base whose upstream is ahead measures the feature against that upstream, not the stale local branch.
    upstream = git(git_repo, "commit-tree", git(git_repo, "rev-parse", "HEAD^{tree}"), "-p", head, "-m", "upstream")
    git(git_repo, "update-ref", "refs/remotes/origin/main", upstream)
    git(git_repo, "branch", "--set-upstream-to=origin/main", "main")
    assert repo.merge_base("main") == head
    git(git_repo, "config", "remote.broken.fetch", "+refs/heads/*:refs/remotes/broken/*")
    with pytest.raises(GitError, match=r"remote 'broken'.*fetch URL"):
        repo.remote_urls()
    (git_repo / "nested").mkdir()
    for missing in (GitRepo(tmp_path / "absent"), GitRepo(git_repo / "nested")):
        with pytest.raises(GitError, match="pass the worktree root"):
            missing.assert_is_worktree()
    outside = GitRepo(tmp_path / "outside")
    outside.root.mkdir()
    for query in (outside.ls_files, outside.untracked, outside.git_dirs, lambda: outside.symbolic_head(strict=True)):
        with pytest.raises(GitError):
            query()
    (git_repo / ".git" / "HEAD").write_text("invalid head contents\n")
    with pytest.raises(GitError):
        repo.is_unborn_head()


def test_update_refs_rejects_injectable_ref_names_before_shell_out(tmp_path: Path) -> None:
    """Invalid refs and OIDs never inject extra update-ref stdin commands; one bad ref aborts the batch."""
    repo = GitRepo(_make_repo_with_main(tmp_path, name="update_refs_inject"))
    oid = repo.head_sha()
    good = {f"refs/heads/{name}": oid for name in ("unlock", "release/9.9", "topic.LOCK")}
    repo.update_refs(good)
    assert all(repo.sha(ref) == oid for ref in good)
    with pytest.raises(GitError, match="git update-ref failed"):
        repo.update_refs({"refs/heads/ok": oid, "refs/heads/foo..bar": oid})
    for bad, value in (("refs/heads/bad\nname", oid), ("refs/heads/two words", oid), ("-dash-start", oid),
                       ("refs/heads/ok", "not-a-sha")):
        with pytest.raises(GitError, match="invalid ref update"):
            repo.update_refs({bad: value})
    assert not repo.branch_exists("ok")
    assert not repo.branch_exists("bad")


def test_feature_history_diff_and_publication_follow_the_same_commit_window(tmp_path: Path) -> None:
    """A real branch advances through empty, divergent and published states with one diff decoding."""
    path = _make_repo_with_main(tmp_path)
    repo = GitRepo(path)
    git(path, "remote", "add", "origin", str(bare_remote(tmp_path / "remote.git")))
    original = [f"line {n}" for n in range(1, 31)]
    write_and_stage(path, "shared.txt", "\n".join(original) + "\n")
    common = commit(path, "shared baseline")
    git(path, "push", "origin", "main")
    repo.create_branch("feat/slash-name")
    assert repo.upstream_ahead_count("feat/slash-name") == 0
    assert not repo.branch_exists("absent")
    assert repo.sha(git(path, "rev-parse", "HEAD^{tree}")) is None
    assert repo.log_shas("main", "HEAD") == []
    assert repo.log_shas("main", "absent") is None
    feature = original.copy()
    feature[14] = "line 15 FEAT"
    write_and_stage(path, "shared.txt", "\n".join(feature) + "\n")
    write_and_stage(path, "keep.txt", b"keep caf\xe9\n")  # Not UTF-8.
    write_and_stage(path, "drop.txt", "drop\n")
    # A tracked path can share a revision's spelling; every diff separates revisions from paths.
    write_and_stage(path, "HEAD/module.py", "VALUE = 1\n")
    assert "HEAD/module.py" in snapshot_index(path).paths
    tip = commit(path, "feature")
    assert repo.log_shas("main", "HEAD") == [tip]
    git(path, "checkout", "main")
    main = original.copy()
    main[14] = "line 15 MAIN"
    write_and_stage(path, "shared.txt", "\n".join(main) + "\n")
    commit(path, "advance main")
    git(path, "checkout", "feat/slash-name")
    assert repo.merge_base("main") == common
    assert repo.is_ancestor(common, tip)
    assert not repo.is_ancestor(tip, common)
    direct = repo.diff("main..HEAD", paths=["shared.txt"])
    assert "-line 15 MAIN" in direct
    assert "+line 15 FEAT" in direct
    full, excluded = repo.branch_diff("main"), repo.branch_diff("main", exclude=["drop.txt"])
    assert "+keep caf\ufffd\n" in full
    assert "MAIN" not in full
    assert "drop.txt" not in excluded
    assert repo.changed_paths("main", "HEAD") == ["HEAD/module.py", "drop.txt", "keep.txt", "shared.txt"]
    assert not repo.remote_contains_commit("feat/slash-name", tip)
    repo.push_branch("feat/slash-name")
    assert repo.remote_contains_commit("feat/slash-name", tip)


def test_linked_worktree_lock_and_pre_push_hook_discovery(tmp_path: Path, git_repo: Path) -> None:
    """A locked worktree refuses removal and lock metadata must be a regular file; hooks resolve through
    ``core.hooksPath`` and need the mode bit."""
    repo = GitRepo(git_repo)
    linked = tmp_path / "linked"
    repo.worktree_add(linked, "main", lock_reason="run")
    with pytest.raises(GitError, match="git worktree remove"):
        repo.worktree_remove(linked)
    repo.worktree_unlock(linked)
    (GitRepo(linked).git_dirs()[0] / "locked").mkdir()
    with pytest.raises(GitError, match="lock metadata is unsafe"):
        GitRepo(linked).worktree_lock_mtime()
    hook = git_repo / ".git" / "hooks" / "pre-push"
    hook.parent.mkdir(exist_ok=True)
    hook.write_text("#!/bin/sh\n")
    hook.chmod(0o644)
    assert not repo.has_executable_pre_push_hook()
    hook.chmod(0o755)
    assert repo.has_executable_pre_push_hook()
    custom = tmp_path / "hooks"
    custom.mkdir()
    git(git_repo, "config", "core.hooksPath", str(custom))
    assert not repo.has_executable_pre_push_hook()


def test_git_workspace_classification_and_refusal(tmp_path: Path) -> None:
    """Nested and linked directories are workspaces, standalone ones are not, and bare storage refuses."""
    repo = _make_repo_with_main(tmp_path / "real")
    (repo / "src").mkdir()
    linked = tmp_path / "linked"
    git(repo, "worktree", "add", "--detach", str(linked), "HEAD")
    for directory in (repo, repo / "src", linked):
        assert CodeWorkspace.standalone(directory).is_git_workspace, directory
    standalone = tmp_path / "standalone"
    standalone.mkdir()
    assert not CodeWorkspace.standalone(standalone).is_git_workspace
    (standalone / ".git").write_text("gitdir: missing\n")
    bare = tmp_path / "bare"
    bare.mkdir()
    git(bare, "init", "--bare")
    (bare / "src").mkdir()
    for refused in (bare / "src", standalone):
        with pytest.raises(GitError):
            CodeWorkspace.standalone(refused)


def test_clone_keeps_tokens_out_of_argv_and_errors(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """The clone token reaches Git only through its environment; argv and failure text never carry it."""
    seen: dict[str, Any] = {}

    def fake_run(cmd: list[str], **kwargs: Any) -> subprocess.CompletedProcess[bytes]:  # noqa: ANN401 -- run double
        seen.update(cmd=cmd, env=kwargs["env"])
        return subprocess.CompletedProcess(cmd, 128, b"", b"fatal: https://user:ghp_canaryfake123@host/o/r failed")

    monkeypatch.setattr(subprocess, "run", fake_run)
    with pytest.raises(GitError) as raised:
        clone("https://github.com/o/r.git", tmp_path / "out", token="ghp_canaryfake123", blobless=True)
    assert "ghp_canaryfake123" not in " ".join(seen["cmd"])
    assert "ghp_canaryfake123" not in str(raised.value)
    assert any("ghp_canaryfake123" in value or b64encode(b"x-access-token:ghp_canaryfake123").decode() in value
               for value in seen["env"].values())


def test_writable_copy_preserves_mixed_index_and_worktree_and_refuses_symlinked_parents(
    tmp_path: Path, git_repo: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """One copy preserves path-type transitions and exact filename bytes, never touching the source or
    honoring inherited Git routing and configuration."""
    for name in ("staged/a.txt", "staged/b.txt", "working/child.txt", "to-directory"):
        write_and_stage(git_repo, name, "old\n")
    for name in (" leading and trailing ", "line\nbreak"):
        write_and_stage(git_repo, name, b"tracked\x00\xff")
    commit(git_repo, "mixed source tree")
    shutil.rmtree(git_repo / "staged")
    (git_repo / "staged").write_bytes(b"staged replacement\x00\xff")
    (git_repo / "to-directory").unlink()
    (git_repo / "to-directory").mkdir()
    (git_repo / "to-directory/child.txt").write_bytes(b"child\x00\xff")
    git(git_repo, "add", "-A")
    shutil.rmtree(git_repo / "working")
    (git_repo / "working").write_bytes(b"working replacement\x00\xfe")
    (git_repo / " scratch ").write_bytes(b"untracked\x00\xfe")
    before = _identity(git_repo)
    hostile = tmp_path / "hostile-config"
    hostile.write_text("[include]\n\tpath = /nonexistent\n[core]\n\thooksPath = /nonexistent\n")
    with monkeypatch.context() as inherited:
        for name, value in (("GIT_DIR", str(tmp_path / "elsewhere")), ("GIT_CONFIG_GLOBAL", str(hostile)),
                            ("GIT_INDEX_FILE", str(tmp_path / "index"))):
            inherited.setenv(name, value)
        copy = writable_copy(git_repo, tmp_path / "copy", include_untracked=False).repo
    assert (copy / "staged").read_bytes() == b"staged replacement\x00\xff"
    assert (copy / "to-directory/child.txt").read_bytes() == b"child\x00\xff"
    assert GitRepo(copy).staged_patch() == before[2]
    assert GitRepo(copy).ls_files() == GitRepo(git_repo).ls_files()
    assert git(copy, "status", "--short", "--untracked-files=no") == git(
        git_repo, "status", "--short", "--untracked-files=no")
    assert (copy / "line\nbreak").read_bytes() == b"tracked\x00\xff"
    assert not (copy / " scratch ").exists()
    assert GitRepo(copy).remote_urls() == {}
    assert _identity(git_repo) == before
    # A tracked parent replaced by a symlink to outside is refused before anything is copied through it.
    outside = tmp_path / "outside"
    outside.mkdir()
    (outside / "child.txt").write_text("untouched")
    init_repo(linked := tmp_path / "linked")
    write_and_stage(linked, "parent/child.txt", "tracked\n")
    commit(linked, "tracked parent")
    shutil.rmtree(linked / "parent")
    (linked / "parent").symlink_to(outside, target_is_directory=True)
    with pytest.raises(SnapshotPreparationError, match="symlinked parent"):
        writable_copy(linked, tmp_path / "refused", include_untracked=False)
    assert (outside / "child.txt").read_text() == "untouched"
