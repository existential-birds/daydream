"""Exercise workspace opening against real Git repositories and bare remotes."""

from __future__ import annotations

import tempfile
from typing import TYPE_CHECKING

import anyio
import pytest

from daydream.artifacts.models import ArtifactVisibilityError, PrivateWorkspaceOwner
from daydream.artifacts.workspace_owner import resolve_private_workspace_owner
from daydream.git.models import BranchNotFoundError, GitError, SnapshotPreparationError
from daydream.git.repo import GitRepo
from daydream.workspace import (
    WorkspaceCopyPathError,
    WorkspaceRequest,
    copy_files_into_ephemeral,
    open_audit_workspace,
    open_workspace,
)
from tests.harness.git_helpers import commit, configure_identity, git, init_repo

if TYPE_CHECKING:
    from pathlib import Path

    from tests.harness.fake_gh import FakeGitHubClient


def _owner(repo: Path, tmp_path: Path) -> PrivateWorkspaceOwner:
    return resolve_private_workspace_owner(repo, base=tmp_path / "private")


async def test_worktree_base_prefers_the_open_pr_base_and_warns_on_the_checked_out_branch(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, repo_with_origin: Path, fake_gh: FakeGitHubClient,
) -> None:
    repo = repo_with_origin
    git(repo, "branch", "develop")
    git(repo, "push", "origin", "develop")
    git(repo, "checkout", "-b", "feature")
    git(repo, "push", "-u", "origin", "feature")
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
    assert await base("acme/widgets") == "develop"
    # Without a known repository nothing is asked.
    assert await base(None) == "main"
    assert len(fake_gh.records) == 2
    assert warnings == ["feature is checked out in cwd and is 2 commits behind origin/feature — "
                        "reviewing origin/feature."] * 3


async def test_unsafe_operational_storage_rejects_before_any_mutation(tmp_path: Path, repo_with_origin: Path) -> None:
    """A symlinked private worktree root rejects before fetch; a file at public ``.daydream`` before anything."""
    repo = repo_with_origin
    owner = _owner(repo, tmp_path)
    sidecar = tmp_path / "sidecar"
    git(tmp_path, "clone", git(repo, "remote", "get-url", "origin"), str(sidecar))
    configure_identity(sidecar)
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


@pytest.mark.parametrize(("request_", "error"), [
    (WorkspaceRequest(branch="nope-not-here", base="main"), "branch 'nope-not-here' not found"),
    (WorkspaceRequest(base="deadbeef"), "base ref 'deadbeef' not found"),
])
async def test_unknown_branch_or_base_ref_raises_named_error(
    repo_with_origin: Path, request_: WorkspaceRequest, error: str,
) -> None:
    with pytest.raises(BranchNotFoundError, match=error):
        async with open_workspace(repo_with_origin, request_):
            pass


async def test_unborn_checkout_needs_opt_in_and_rejects_commit_anchored_options(tmp_path: Path) -> None:
    repo = tmp_path / "unborn"
    init_repo(repo)
    async with open_workspace(repo, WorkspaceRequest(allow_unborn=True)) as work:
        assert work.is_unborn
        assert work.base_branch == "main"
        assert work.base_sha is None
    with pytest.raises(GitError, match="unborn improve"):
        async with open_workspace(repo, WorkspaceRequest(branch="trunk", allow_unborn=True)):
            pytest.fail("commit-anchored mode admitted unborn repository")


@pytest.mark.parametrize("root_label", ["source", "destination"])
def test_copy_rejects_resolved_symlink_escape(tmp_path: Path, root_label: str) -> None:
    """A source- or destination-side symlink escaping its worktree is rejected before any write."""
    repo, dest, outside = tmp_path / "repo", tmp_path / "ephemeral", tmp_path / "outside"
    for directory in (repo, dest, outside):
        directory.mkdir()
    escaping, real = (repo, dest) if root_label == "source" else (dest, repo)
    (escaping / "sub").symlink_to(outside, target_is_directory=True)
    (real / "sub").mkdir()
    (real / "sub" / "leak.txt").write_text("real\n")
    with pytest.raises(WorkspaceCopyPathError, match=f"resolves outside the {root_label} worktree"):
        copy_files_into_ephemeral(repo, dest, configured=["sub/leak.txt"])
    assert list(outside.iterdir()) == []


async def test_ephemeral_copy_configuration_overrides_then_falls_back_to_defaults(
    tmp_path: Path, repo_with_origin: Path,
) -> None:
    repo = repo_with_origin
    (repo / ".gitignore").write_text(".env\n.env.local\nlocal/\n")
    git(repo, "add", ".gitignore")
    commit(repo, "ignore env")
    (repo / ".env").write_text("DEFAULT=1\n")
    (repo / "custom.cfg").write_text("k=v\n")
    (repo / "local").mkdir()
    (repo / "local/secrets.toml").write_text("token = 'x'\n")
    owner = _owner(repo, tmp_path)
    configured = WorkspaceRequest(
        base="main", ephemeral=True, copy=True, copy_paths=["custom.cfg", "local/secrets.toml"])
    async with open_workspace(repo, configured, private_owner=owner) as work:
        assert (work.repo / "custom.cfg").read_text() == "k=v\n"
        assert (work.repo / "local/secrets.toml").read_text() == "token = 'x'\n"
        assert not (work.repo / ".env").exists()
    async with open_workspace(repo, WorkspaceRequest(base="main", ephemeral=True, copy=True),
                              private_owner=owner) as fallback:
        assert (fallback.repo / ".env").read_text() == "DEFAULT=1\n"
        assert not (fallback.repo / "custom.cfg").exists()
        assert not (fallback.repo / ".env.local").exists()
    assert not work.repo.exists()
    assert not fallback.repo.exists()
    assert (repo / "custom.cfg").read_text() == "k=v\n"
    assert (repo / ".env").read_text() == "DEFAULT=1\n"


def _source_signature(repo: Path) -> tuple[object, ...]:
    return (git(repo, "rev-parse", "HEAD"), git(repo, "show-ref"), GitRepo(repo).status_porcelain(),
            git(repo, "ls-files", "--stage"), git(repo, "worktree", "list", "--porcelain"))


async def test_audit_workspace_refuses_a_raced_head_and_redacts_probe_failures(
    monkeypatch: pytest.MonkeyPatch, repo_with_origin: Path,
) -> None:
    repo = repo_with_origin
    recorded = git(repo, "rev-parse", "HEAD")
    git(repo, "commit", "--allow-empty", "-m", "advance after workspace open")
    before = _source_signature(repo)
    with pytest.raises(SnapshotPreparationError, match="HEAD changed") as raced:
        async with open_audit_workspace(repo, run_id="race", branch_base_ref="main", expected_head_sha=recorded):
            pytest.fail("raced source yielded an audit workspace")
    head = git(repo, "rev-parse", "HEAD")

    def leaky(_git: GitRepo, *_args: object) -> str:
        raise GitError(f"PRIVATE_STDOUT_SENTINEL in {repo} at {head}")

    monkeypatch.setattr(GitRepo, "resolve_diff_merge_base", leaky)
    with pytest.raises(SnapshotPreparationError, match=r"^cannot resolve branch-focus diff merge-base$"):
        async with open_audit_workspace(repo, run_id="probe", branch_base_ref="main", expected_head_sha=head):
            pytest.fail("failed source probe yielded an audit workspace")
    assert str(repo) not in str(raced.value)
    assert _source_signature(repo) == before


async def test_audit_workspace_cleanup_failure_preserves_primary(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture, repo_with_origin: Path,
) -> None:
    """A cleanup failure surfaces alone, but never replaces a primary error; cancellation still cleans up."""
    repo = repo_with_origin
    with anyio.CancelScope() as scope:
        async with open_audit_workspace(repo, run_id="cleanup-cancel") as audit:
            scope.cancel()
            await anyio.lowlevel.checkpoint()
    assert not audit.repo.exists()
    real_cleanup = tempfile.TemporaryDirectory.cleanup

    def failing_cleanup(instance: tempfile.TemporaryDirectory[str]) -> None:
        real_cleanup(instance)
        raise OSError("injected cleanup failure")

    monkeypatch.setattr(tempfile.TemporaryDirectory, "cleanup", failing_cleanup)
    with pytest.raises(GitError, match="cleanup failed"):
        async with open_audit_workspace(repo, run_id="cleanup-alone"):
            pass
    with pytest.raises(RuntimeError, match="primary"):
        async with open_audit_workspace(repo, run_id="cleanup-primary"):
            raise RuntimeError("primary")
    assert "cleanup failed during primary error" in caplog.text
