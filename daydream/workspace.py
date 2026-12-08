"""Open in-place, ephemeral worktree, and independent audit workspaces."""

from __future__ import annotations

import logging
import secrets
import shutil
import stat
import tempfile
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import TYPE_CHECKING

from daydream.agent import console
from daydream.artifacts.models import ArtifactVisibilityError, PrivateWorkspaceOwner
from daydream.artifacts.workspace_owner import (
    CodeWorkspace,
    operational_worktree_root,
    remove_operational_worktree,
    resolve_private_workspace_owner,
    validate_private_workspace_owner,
)
from daydream.git.github import GitHubClient, open_pull_requests
from daydream.git.models import BranchNotFoundError, GitError, GitHubAuth, RepoId, SnapshotPreparationError
from daydream.git.repo import GitRepo
from daydream.git.worktree_state import IndependentSnapshot, writable_copy
from daydream.ui import print_warning

if TYPE_CHECKING:
    import os
    from collections.abc import AsyncIterator, Sequence

    from daydream.git.snapshot import IsolatedRepo
    from daydream.review_publish.models import PRInfo

_logger = logging.getLogger(__name__)


class WorkspaceCopyPathError(GitError):
    """A copy entry escapes either workspace; all entries are checked before any copy."""


@dataclass(frozen=True, kw_only=True)
class WorkspaceRequest:
    """Which checkout to open: in place, or a detached worktree when ``branch`` or ``ephemeral`` asks.

    ``copy`` copies ignored support files into a worktree: ``copy_paths`` (``[workspace] copy``)
    replaces the ignored ``.env*`` defaults and ``extra_copy`` adds to either. ``allow_unborn``
    admits an unborn checkout for flows without commit anchors.
    """

    branch: str | None = None
    base: str | None = None
    ephemeral: bool = False
    copy: bool = False
    copy_paths: Sequence[str] | None = None
    extra_copy: Sequence[Path] = ()
    allow_unborn: bool = False


@dataclass(frozen=True)
class WorkContext:
    """Resolved working repository and its source, with commit anchors captured at open.

    ``base_sha`` is the merge-base, ``head_branch`` is None for detached HEAD, and both SHA
    anchors are None only for an explicitly admitted unborn checkout. ``run_id`` identifies
    ephemeral paths and intent files. ``reviewed_worktree`` is the dangling commit freezing
    tracked uncommitted edits when a live-checkout review's diff is taken.
    """

    repo: Path
    source: Path
    base_branch: str
    base_sha: str | None
    head_branch: str | None
    head_sha: str | None
    is_ephemeral: bool
    run_id: str
    captured_source: IsolatedRepo | None = field(default=None, kw_only=True, repr=False, compare=False)
    review_pr: PRInfo | None = field(default=None, kw_only=True, repr=False, compare=False)
    reviewed_worktree: str | None = field(default=None, kw_only=True, repr=False, compare=False)

    def __post_init__(self) -> None:
        if (self.base_sha is None) != (self.head_sha is None):
            raise ValueError("workspace commit anchors must both exist or both be absent")

    @property
    def is_unborn(self) -> bool:
        """True only for an explicitly admitted unborn checkout."""
        return self.head_sha is None

    @property
    def checkout(self) -> Path | IsolatedRepo:
        """What the run's models read: the captured source when there is one, else ``repo``."""
        return self.repo if self.captured_source is None else self.captured_source

    @property
    def source_git(self) -> GitRepo:
        """Git for ``source``: a prepared immutable tree reads its private storage, never discovered storage."""
        captured = self.captured_source
        return captured.git if captured is not None and captured.root == self.source else GitRepo(self.source)


@asynccontextmanager
async def open_workspace(
    source: Path, request: WorkspaceRequest | None = None, *, private_owner: PrivateWorkspaceOwner | None = None,
    auth: GitHubAuth | None = None, repository: str | None = None,
) -> AsyncIterator[WorkContext]:
    """Open in place unless the request selects a detached worktree.

    The source's private owner is validated before any mutation. A worktree run fetches first and
    checks out origin/<branch>, else HEAD; the base defaults to an open PR's base, then the default
    branch. Cleanup requires the original source; unsafe source changes retain the worktree.
    Mode-specific wrong-branch checks belong to the runner.
    """
    request = request or WorkspaceRequest()
    GitRepo(source).assert_is_worktree()
    if private_owner is None:
        private_owner = resolve_private_workspace_owner(source)
    else:
        validate_private_workspace_owner(private_owner, source=source)
    source = private_owner.source
    code, git = CodeWorkspace(source), GitRepo(source)
    _reject_public_operational_storage(source)
    if request.allow_unborn and code.run(git.is_unborn_head):
        yield _unborn(source, request, code.run(lambda: git.symbolic_head(strict=True)))
        return
    run_id = _make_run_id()
    if request.branch is None and not request.ephemeral:
        base = code.run(lambda: _resolve_base(git, request, auth, repository))
        yield code.run(lambda: _anchored(source, source, base, run_id))
        return
    worktree = operational_worktree_root(private_owner) / run_id
    code.run(git.fetch)
    ref = code.run(lambda: _resolve_ref(git, request.branch))
    base = code.run(lambda: _resolve_base(git, request, auth, repository))
    try:
        code.run(lambda: git.worktree_add(worktree, ref))
        if request.copy:
            code.run(lambda: CodeWorkspace(worktree).run(lambda: copy_files_into_ephemeral(
                source, worktree, configured=request.copy_paths, extra=request.extra_copy)))
        yield CodeWorkspace(worktree).run(lambda: _anchored(worktree, source, base, run_id))
    finally:
        try:
            remove_operational_worktree(private_owner, code, worktree)
        except ArtifactVisibilityError:
            print_warning(console, "Worktree cleanup skipped: original source is unavailable or changed.")
        except GitError:
            print_warning(console, "Worktree cleanup failed; the operational worktree was retained.")


def _unborn(source: Path, request: WorkspaceRequest, symbolic: str | None) -> WorkContext:
    """An unborn checkout requires a symbolic HEAD and no branch, base or worktree override."""
    if request.branch is not None or request.base is not None or request.ephemeral:
        raise GitError("unborn improve requires an in-place checkout without branch/base overrides")
    if symbolic is None:
        raise GitError("unborn improve requires a symbolic HEAD")
    return WorkContext(repo=source, source=source, base_branch=symbolic, base_sha=None,
                       head_branch=symbolic, head_sha=None, is_ephemeral=False, run_id=_make_run_id())


def _anchored(repo: Path, source: Path, base: str, run_id: str) -> WorkContext:
    """Anchor ``repo`` on the merge-base with ``base``, which may be any commit-ish."""
    git = GitRepo(repo)
    if not git.ref_exists(base):
        raise BranchNotFoundError(f"base ref '{base}' not found in {repo}")
    base_sha = git.merge_base(base)
    if base_sha is None:
        raise BranchNotFoundError(f"could not resolve merge-base for '{base}' in {repo}")
    return WorkContext(repo=repo, source=source, base_branch=base, base_sha=base_sha,
                       head_branch=git.current_branch(), head_sha=git.head_sha(), is_ephemeral=repo != source,
                       run_id=run_id)


def _lstat(path: Path) -> os.stat_result | None:
    try:
        return path.lstat()
    except FileNotFoundError:
        return None
    except OSError as exc:
        raise ArtifactVisibilityError("public operational storage is inaccessible") from exc


def _reject_public_operational_storage(source: Path) -> None:
    """Refuse unsupported source-local worktrees without following or changing operator data."""
    root = _lstat(source / ".daydream")
    if root is None:
        return
    if not stat.S_ISDIR(root.st_mode):
        raise ArtifactVisibilityError("public operational storage ancestor must be a real directory")
    for namespace in ("worktrees", "audit"):
        if _lstat(source / ".daydream" / namespace) is not None:
            raise ArtifactVisibilityError(f"Unsupported public operational storage .daydream/{namespace}; "
                                          "relocate it before opening a workspace")


@dataclass(frozen=True)
class AuditWorkspace:
    """Independent audit repository plus the boundaries its backend must enforce.

    ``branch_base_sha`` is the source-resolved immutable merge-base for a branch-focus run;
    it is absent for full-repository and unborn audits.
    """

    repo: Path
    outward_symlinks: frozenset[Path]
    branch_base_sha: str | None = None


@asynccontextmanager
async def open_audit_workspace(
    source: Path, *, run_id: str, branch_base_ref: str | None = None, expected_head_sha: str | None = None,
) -> AsyncIterator[AuditWorkspace]:
    """Open an outside-source snapshot of tracked state with independent objects, index and refs.

    This isolates Git storage, not host filesystem access: the backend enforces the tool-root
    boundary. ``branch_base_ref`` and ``expected_head_sha`` come together; the source's
    remote-preferred diff base is resolved before cloning and both commits are attested in the
    clone. The temporary directory is removed on every exit; a cleanup failure surfaces only
    when no primary error is active, otherwise it is logged.
    """
    if (branch_base_ref is None) != (expected_head_sha is None):
        raise SnapshotPreparationError("audit snapshot branch-base inputs must be paired")
    source = source.resolve(strict=True)
    source_git = GitRepo(source)
    source_git.assert_is_worktree()
    temporary = tempfile.TemporaryDirectory(prefix=f"daydream-audit-{run_id}-")
    try:
        base_sha = None if branch_base_ref is None or expected_head_sha is None else _source_branch_base(
            source_git, branch_base_ref, expected_head_sha)
        snapshot = _outside_snapshot(source, Path(temporary.name).resolve())
        if base_sha is not None and expected_head_sha is not None:
            _attest_snapshot(GitRepo(snapshot.repo), base_sha, expected_head_sha)
        yield AuditWorkspace(repo=snapshot.repo, outward_symlinks=snapshot.outward_symlinks, branch_base_sha=base_sha)
    except BaseException:
        _cleanup(temporary, primary=True)
        raise
    _cleanup(temporary, primary=False)


def _outside_snapshot(source: Path, root: Path) -> IndependentSnapshot:
    if source.is_relative_to(root) or root.is_relative_to(source):
        raise SnapshotPreparationError("audit temporary directory must be outside source")
    return writable_copy(source, root / "repo", include_untracked=False)


def _source_branch_base(git: GitRepo, base_ref: str, expected_head: str) -> str:
    try:
        head = git.head_sha()
        base = git.resolve_diff_merge_base(base_ref, expected_head) if head == expected_head else None
    except GitError as exc:
        raise SnapshotPreparationError("cannot resolve branch-focus diff merge-base") from exc
    if base is None:
        raise SnapshotPreparationError("source HEAD changed after workspace resolution")
    return base


def _attest_snapshot(git: GitRepo, base_sha: str, expected_head: str) -> None:
    try:
        head_matches = git.head_sha() == expected_head
        present = git.sha(base_sha) is not None
        ancestor = present and git.is_ancestor(base_sha, expected_head)
    except GitError as exc:
        raise SnapshotPreparationError("cannot verify branch-focus commits in audit snapshot") from exc
    if not head_matches:
        raise SnapshotPreparationError("audit snapshot HEAD does not match the recorded source HEAD")
    if not present:
        raise SnapshotPreparationError("branch-focus diff base object is missing from audit snapshot")
    if not ancestor:
        raise SnapshotPreparationError("branch-focus diff base is not an ancestor of audit snapshot HEAD")


def _cleanup(temporary: tempfile.TemporaryDirectory[str], *, primary: bool) -> None:
    try:
        temporary.cleanup()
    except Exception as exc:
        if not primary:
            raise GitError(f"audit snapshot cleanup failed: {type(exc).__name__}") from exc
        _logger.warning("audit snapshot cleanup failed during primary error: %s", type(exc).__name__)


def copy_files_into_ephemeral(
    source: Path, dest: Path, *, configured: Sequence[str] | None = None, extra: Sequence[Path] = (),
) -> None:
    """Copy configured support files, then additive ``extra`` entries, in first-seen order.

    ``configured`` replaces the defaults: ignored .env/.env.local/.env.* files. Missing entries
    and non-files are skipped. Every entry is validated against both roots before anything is
    copied: absolute, parent-traversing, unresolvable or outward-symlink paths abort the copy.
    """
    if configured is None:
        git = GitRepo(source)
        defaults = (".env", ".env.local", *(path.name for path in source.glob(".env.*")))
        entries = [path for path in dict.fromkeys(map(Path, defaults)) if git.check_ignore(str(path))]
    else:
        entries = [Path(path) for path in configured]
    unique = list(dict.fromkeys([*entries, *extra]))
    for entry in unique:
        _check_copy_path(entry, source, "source")
        _check_copy_path(entry, dest, "destination")
    for entry in unique:
        if (source / entry).is_file():
            (dest / entry).parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(source / entry, dest / entry)


def _check_copy_path(entry: Path, root: Path, label: str) -> None:
    """Require a relative, parent-free path whose resolved target stays within root (inward symlinks pass)."""
    if entry.is_absolute() or ".." in entry.parts:
        raise WorkspaceCopyPathError(f"workspace copy path must be relative and must not contain '..': {entry}")
    try:
        resolved = (root / entry).resolve(strict=False)
    except (OSError, RuntimeError) as exc:
        raise WorkspaceCopyPathError(
            f"workspace copy path could not be resolved in the {label} worktree: {entry}") from exc
    if not resolved.is_relative_to(root.resolve()):
        raise WorkspaceCopyPathError(f"workspace copy path resolves outside the {label} worktree: {entry}")


def _make_run_id() -> str:
    """Return a unique ``<UTC YYYYMMDDHHMMSS>-<hex8>`` identifier."""
    return f"{datetime.now(UTC).strftime('%Y%m%d%H%M%S')}-{secrets.token_hex(4)}"


def _resolve_ref(source: GitRepo, branch: str | None) -> str:
    """The ref a worktree checks out: HEAD, or origin/<branch>, warning when that branch is checked out."""
    if branch is None:
        return source.head_sha()
    if not source.branch_exists(branch):
        raise BranchNotFoundError(f"branch '{branch}' not found locally or on origin in {source.root}")
    if source.current_branch() == branch:
        # Without an upstream the count is 0; the message still states it.
        ahead = source.upstream_ahead_count(branch)
        print_warning(console, f"{branch} is checked out in cwd and is {ahead} commits behind "
                               f"origin/{branch} — reviewing origin/{branch}.")
    return f"origin/{branch}"


def _resolve_base(source: GitRepo, request: WorkspaceRequest, auth: GitHubAuth | None, repository: str | None) -> str:
    """An explicit base, else the branch's open PR base, else the repository default branch."""
    if request.base is not None:
        return request.base
    target = None if repository is None else RepoId.parse(repository)
    if request.branch is None or target is None:
        return source.default_branch()
    try:
        pulls = open_pull_requests(GitHubClient(auth), target, request.branch)
    except GitError as exc:
        _logger.debug("PR base lookup failed for branch %r: %s", request.branch, exc)
        pulls = []
    return pulls[0].base.ref if pulls else source.default_branch()
