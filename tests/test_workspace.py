from __future__ import annotations

from typing import TYPE_CHECKING

import pytest

from daydream.artifacts.storage import ArtifactVisibilityError, resolve_private_workspace_owner
from daydream.git.models import BranchNotFoundError, GitError
from daydream.git.repo import GitRepo
from daydream.workspace import WorkspaceCopyPathError, WorkspaceRequest, copy_files_into_ephemeral, open_workspace
from tests.harness.git_helpers import git, init_repo

if TYPE_CHECKING:
    from pathlib import Path

    from daydream.artifacts.storage import PrivateWorkspaceOwner
    from tests.harness.fake_gh import FakeGitHubClient


def _owner(repo: Path, tmp_path: Path) -> PrivateWorkspaceOwner:
    return resolve_private_workspace_owner(repo, base=tmp_path / "private")


async def test_worktree_base_prefers_the_open_pr_base_and_warns_on_the_checked_out_branch(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, repo_with_origin: Path, fake_gh: FakeGitHubClient,
) -> None:
    repo = repo_with_origin
    git(repo, "branch", "develop")
    git(repo, "checkout", "-b", "feature")
    git(repo, "push", "-u", "origin", "feature", "develop")
    warnings: list[str] = []
    monkeypatch.setattr("daydream.workspace.print_warning", lambda _console, message: warnings.append(message))
    monkeypatch.setattr(GitRepo, "upstream_ahead_count", lambda _self, branch: 2 if branch == "feature" else 0)
    owner, request = _owner(repo, tmp_path), WorkspaceRequest(branch="feature")

    async def base(repository: str | None) -> str:
        async with open_workspace(repo, request, private_owner=owner, repository=repository) as work:
            assert work.repo != repo
            assert work.head_sha == git(repo, "rev-parse", "origin/feature")
            return work.base_branch
    fake_gh.set_response("GET", "repos/acme/widgets/pulls", {"__error__": "HTTP 401: Bad credentials"})
    assert await base("acme/widgets") == "main"
    fake_gh.serve_pull("acme/widgets", 3, head=("feature", "0" * 40), base=("develop", "0" * 40))
    assert (await base("acme/widgets"), await base(None), len(fake_gh.records)) == ("develop", "main", 2)
    assert warnings == ["feature is checked out in cwd and is 2 commits behind origin/feature — "
                        "reviewing origin/feature."] * 3
    for unknown, error in ((WorkspaceRequest(branch="nope", base="main"), "branch 'nope' not found"),
                           (WorkspaceRequest(base="deadbeef"), "base ref 'deadbeef' not found")):
        with pytest.raises(BranchNotFoundError, match=error):
            async with open_workspace(repo, unknown, private_owner=owner):
                pass


async def test_unsafe_unborn_and_copy_requests_fail_closed(
    tmp_path: Path, repo_with_origin: Path,
) -> None:
    repo = repo_with_origin
    owner = _owner(repo, tmp_path)
    sidecar = tmp_path / "sidecar"
    git(tmp_path, "clone", git(repo, "remote", "get-url", "origin"), str(sidecar))
    git(sidecar, "config", "user.email", "test@example.com")
    git(sidecar, "config", "user.name", "Tester")
    git(sidecar, "commit", "--allow-empty", "-m", "advance origin")
    git(sidecar, "push", "origin", "main")
    before_fetch = git(repo, "rev-parse", "origin/main")
    (tmp_path / "outside").mkdir()
    owner.worktrees.symlink_to(tmp_path / "outside", target_is_directory=True)
    with pytest.raises(ArtifactVisibilityError, match="symlinked component"):
        async with open_workspace(repo, WorkspaceRequest(base="main", ephemeral=True), private_owner=owner):
            pass
    assert git(repo, "rev-parse", "origin/main") == before_fetch != git(sidecar, "rev-parse", "HEAD")
    (repo / ".daydream").write_bytes(b"operator namespace bytes\x00")
    worktrees = git(repo, "worktree", "list", "--porcelain")
    with pytest.raises(ArtifactVisibilityError, match="public operational storage"):
        async with open_workspace(repo, WorkspaceRequest(base="main"), private_owner=_owner(repo, tmp_path / "b")):
            pass
    assert (repo / ".daydream").read_bytes() == b"operator namespace bytes\x00"
    assert git(repo, "worktree", "list", "--porcelain") == worktrees
    unborn = tmp_path / "unborn"
    init_repo(unborn)
    async with open_workspace(unborn, WorkspaceRequest(allow_unborn=True)) as work:
        assert (work.is_unborn, work.base_branch, work.base_sha) == (True, "main", None)
    with pytest.raises(GitError, match="unborn improve"):
        async with open_workspace(unborn, WorkspaceRequest(branch="trunk", allow_unborn=True)):
            pass
    for root_label in ("source", "destination"):
        src, dest = tmp_path / f"repo-{root_label}", tmp_path / f"dest-{root_label}"
        outside = tmp_path / f"out-{root_label}"
        for directory in (src, dest, outside):
            directory.mkdir()
        escaping, real = (src, dest) if root_label == "source" else (dest, src)
        (escaping / "sub").symlink_to(outside, target_is_directory=True)
        (real / "sub").mkdir()
        (real / "sub" / "leak.txt").write_text("real\n")
        with pytest.raises(WorkspaceCopyPathError, match=f"resolves outside the {root_label} worktree"):
            copy_files_into_ephemeral(src, dest, configured=["sub/leak.txt"])
        assert list(outside.iterdir()) == []


async def test_ephemeral_copy_configuration_overrides_then_falls_back_to_defaults(
    tmp_path: Path, repo_with_origin: Path,
) -> None:
    repo = repo_with_origin
    (repo / ".gitignore").write_text(".env\n.env.local\nlocal/\n")
    for name, content in ((".env", "DEFAULT=1\n"), ("custom.cfg", "k=v\n"), ("local/secrets.toml", "token = 'x'\n")):
        (repo / name).parent.mkdir(exist_ok=True)
        (repo / name).write_text(content)
    owner = _owner(repo, tmp_path)
    configured = WorkspaceRequest(base="main", ephemeral=True, copy=True,
                                  copy_paths=["custom.cfg", "local/secrets.toml"])
    async with open_workspace(repo, configured, private_owner=owner) as work:
        assert ((work.repo / "custom.cfg").read_text(), (work.repo / "local/secrets.toml").read_text(),
                (work.repo / ".env").exists()) == ("k=v\n", "token = 'x'\n", False)
    async with open_workspace(repo, WorkspaceRequest(base="main", ephemeral=True, copy=True),
                              private_owner=owner) as fallback:
        assert (fallback.repo / ".env").read_text() == "DEFAULT=1\n"
        assert not any((fallback.repo / name).exists() for name in ("custom.cfg", ".env.local"))
    assert not any(path.exists() for path in (work.repo, fallback.repo))
    assert ((repo / "custom.cfg").read_text(), (repo / ".env").read_text()) == ("k=v\n", "DEFAULT=1\n")
    (tmp_path / "outside-source.txt").write_text("secret\n")
    traversing = WorkspaceRequest(base="main", ephemeral=True, copy=True,
                                  copy_paths=["custom.cfg", "../outside-source.txt"])
    with pytest.raises(WorkspaceCopyPathError, match="must be relative and must not contain"):
        async with open_workspace(repo, traversing, private_owner=owner):
            pass
    assert list(owner.worktrees.iterdir()) == []
