"""One private workspace root per checkout, its exclusive lock, and checkout availability guards."""

from __future__ import annotations

import contextlib
import fcntl
import hashlib
import json
import os
import stat
import weakref
from datetime import UTC, datetime
from pathlib import Path
from typing import TYPE_CHECKING

from daydream.artifacts import fs
from daydream.artifacts.models import (
    PUBLIC_ROOTS,
    ArtifactSourceUnavailableError,
    ArtifactVisibilityError,
    PrivateWorkspaceOwner,
)
from daydream.git.models import GitError
from daydream.git.repo import GitRepo

if TYPE_CHECKING:
    from collections.abc import Callable

_HOLDER_LIMIT = 4096


def _default_private_base() -> Path:
    """Return the default private base; tests patch only this provider."""
    return Path.home() / ".daydream"


def _git_identity(source: Path, git: GitRepo | None = None) -> tuple[Path, Path]:
    """The canonical source and its Git common directory, read through ``git`` when its storage is explicit."""
    try:
        canonical = source.resolve(strict=True)
        return canonical, (git or GitRepo(canonical)).git_dirs()[1]
    except (OSError, GitError) as exc:
        raise ArtifactVisibilityError("could not resolve private workspace Git ownership") from exc


def resolve_private_workspace_owner(source: Path, *, base: Path | None = None,
                                    git: GitRepo | None = None) -> PrivateWorkspaceOwner:
    """Create ``<base>/workspaces/<sha256(source, git common dir)>`` and return its owner."""
    canonical, common = _git_identity(source, git)
    selected = fs.projection_path(_default_private_base() if base is None else base)
    key = hashlib.sha256(b"\0".join((b"daydream-workspace-v2", os.fsencode(canonical), os.fsencode(common))))
    owner = PrivateWorkspaceOwner(canonical, common, key.hexdigest(), selected / "workspaces" / key.hexdigest())
    if fs.overlaps(owner.root, canonical) or fs.overlaps(owner.root, common):
        raise ArtifactVisibilityError("private storage root overlaps source Git ownership")
    fs.create_private_directory(owner.root)
    return owner


def validate_private_workspace_owner(owner: PrivateWorkspaceOwner, *, source: Path, repo: Path | None = None,
                                     git: GitRepo | None = None) -> None:
    """Reattest a supplied owner against *source* (and an optional *repo* sharing its Git storage)."""
    canonical, common = _git_identity(source, git)
    if (canonical, common) != (owner.source, owner.git_common_dir) or owner.root.name != owner.workspace_key:
        raise ArtifactVisibilityError("private workspace owner identity mismatch")
    fs.validate_private_directory(owner.root, label="private workspace root")
    if repo is not None and _git_identity(repo)[1] != common:
        raise ArtifactVisibilityError("artifact repo does not share the source Git identity")


def operational_worktree_root(owner: PrivateWorkspaceOwner) -> Path:
    """Create and return the private operational worktree directory."""
    fs.create_private_directory(owner.worktrees)
    return owner.worktrees


def remove_operational_worktree(owner: PrivateWorkspaceOwner, source_code: CodeWorkspace, path: Path) -> None:
    """Remove *path* through the guarded source checkout; a replaced checkout is reported, never followed."""
    if not owner.git_common_dir.is_dir():
        raise ArtifactSourceUnavailableError("source Git directory is unavailable")
    source_code.run(lambda: GitRepo(source_code.path).worktree_remove(path))


def _open_lock(owner: PrivateWorkspaceOwner) -> int:
    try:
        # Never O_TRUNC: a contender must not wipe the holder's metadata before flock fails.
        descriptor = os.open(owner.root / ".artifact.lock", os.O_CREAT | os.O_RDWR | os.O_NOFOLLOW, 0o600)
    except OSError as exc:
        raise ArtifactVisibilityError("artifact workspace lock is unsafe") from exc
    if not stat.S_ISREG(os.fstat(descriptor).st_mode):
        os.close(descriptor)
        raise ArtifactVisibilityError("artifact workspace lock is unsafe")
    return descriptor


def acquire_workspace_lock(owner: PrivateWorkspaceOwner, session_id: str) -> int:
    """Take the checkout's exclusive non-blocking lock and record its holder; return the held descriptor."""
    descriptor = _open_lock(owner)
    try:
        fcntl.flock(descriptor, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError as exc:
        message = _contention_message(descriptor)
        os.close(descriptor)
        raise ArtifactVisibilityError(message) from exc
    holder = {"pid": os.getpid(), "session_id": session_id[:128], "started_at": datetime.now(UTC).isoformat()}
    try:
        os.ftruncate(descriptor, 0)
        os.pwrite(descriptor, json.dumps(holder, separators=(",", ":")).encode(), 0)
    except BaseException:
        release_workspace_lock(descriptor)
        raise
    return descriptor


def release_workspace_lock(descriptor: int) -> None:
    """Clear the holder metadata before unlocking, then close the descriptor."""
    try:
        os.ftruncate(descriptor, 0)
        fcntl.flock(descriptor, fcntl.LOCK_UN)
    finally:
        os.close(descriptor)


def _contention_message(descriptor: int) -> str:
    try:
        holder = json.loads(os.pread(descriptor, _HOLDER_LIMIT, 0))
    except (OSError, ValueError, RecursionError):
        holder = None
    pid = holder.get("pid") if isinstance(holder, dict) else None
    run = holder.get("session_id") if isinstance(holder, dict) else None
    details: list[str] = []
    if type(pid) is int and pid > 0:
        details.append(f"PID {pid}")
    if isinstance(run, str) and run.strip() and run.isprintable():
        details.append(f"run {run}")
    named = f" ({', '.join(details)})" if details else ""
    return (
        f"artifact workspace is locked by another process{named}; wait for the active review to finish "
        "or run against a separate checkout (git worktree add <path> <ref>)"
    )


def _parked_record(owner: PrivateWorkspaceOwner) -> Path:
    return owner.root / "parked"


def park_public_roots(owner: PrivateWorkspaceOwner) -> None:
    """Rename the public roots aside, recording where before the first rename."""
    if not any(os.path.lexists(owner.source / name) for name in PUBLIC_ROOTS):
        return
    # A rename never crosses filesystems: a checkout on another device parks in its Git directory.
    device = owner.source.stat().st_dev
    location = next((path for path in (owner.root / "parked-roots", owner.git_common_dir / "daydream-parked")
                     if path.parent.stat().st_dev == device), None)
    if location is None:
        raise ArtifactVisibilityError(
            f"cannot hide {owner.source}'s .daydream/ during the run: neither the private workspace root nor its "
            "Git directory is on the checkout's filesystem; move or remove .daydream/ and .review-output.md")
    location.mkdir(mode=0o700, exist_ok=True)
    fs.write_private_bytes(_parked_record(owner), os.fsencode(location))
    for name in PUBLIC_ROOTS:
        if os.path.lexists(owner.source / name):
            (owner.source / name).rename(location / name)


def unpark_public_roots(owner: PrivateWorkspaceOwner) -> None:
    """Return parked public roots (also after a crash), refusing when a competing tree appeared meanwhile."""
    try:
        location = Path(os.fsdecode(_parked_record(owner).read_bytes()))
    except FileNotFoundError:
        return
    parked = [name for name in PUBLIC_ROOTS if os.path.lexists(location / name)]
    for name in parked:
        if os.path.lexists(owner.source / name):
            raise ArtifactVisibilityError(
                f"{owner.source / name} appeared while the earlier one was parked at {location / name}; "
                "both are kept: merge or remove one and rerun"
            )
    for name in parked:
        (location / name).rename(owner.source / name)
    _parked_record(owner).unlink()
    with contextlib.suppress(OSError):
        location.rmdir()


def _is_git_workspace(path: Path) -> bool:
    """Whether the path is inside a worktree; only confirmed standalone storage answers False."""
    proc = GitRepo(path, {**os.environ, "LC_ALL": "C"}).run("rev-parse", "--is-inside-work-tree", timeout=5)
    if proc.returncode == 0 and proc.stdout.strip() == b"true":
        return True
    if proc.returncode == 128 and b"not a git repository" in proc.stderr:
        resolved = path.resolve(strict=True)
        if not any(os.path.lexists(parent / ".git") for parent in (resolved, *resolved.parents)):
            return False
    raise GitError("cannot inspect Git workspace")


class CodeWorkspace:
    """A checkout whose loss or replacement during an operation is reported, never silently followed."""

    def __init__(self, path: Path, *, is_git_workspace: bool = True) -> None:
        self.path = path
        self.is_git_workspace = is_git_workspace
        self._identity = self._stat()
        # Holding the directory open keeps its inode from being reused by a recreated checkout.
        try:
            held = os.open(path, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
        except OSError as exc:
            raise ArtifactSourceUnavailableError(f"artifact checkout {path} is unavailable") from exc
        weakref.finalize(self, os.close, held)
        if (os.fstat(held).st_dev, os.fstat(held).st_ino) != self._identity[:2]:
            raise ArtifactVisibilityError(f"artifact checkout {path} was replaced")

    @classmethod
    def standalone(cls, path: Path) -> CodeWorkspace:
        """Guard standalone Git or plain-directory analysis."""
        workspace = cls(path, is_git_workspace=False)
        workspace.is_git_workspace = workspace.run(lambda: _is_git_workspace(path))
        return workspace

    def _stat(self) -> tuple[int, int, tuple[int, int, int] | None, bytes]:
        """The checkout's identity and its Git link's, including a ``.git`` file's redirect."""
        try:
            metadata = self.path.lstat()
        except (FileNotFoundError, PermissionError) as exc:
            raise ArtifactSourceUnavailableError(f"artifact checkout {self.path} is unavailable") from exc
        if not stat.S_ISDIR(metadata.st_mode):
            raise ArtifactVisibilityError(f"artifact checkout {self.path} is not a real directory")
        link = self.path / ".git"
        try:
            git = link.lstat()
        except FileNotFoundError:
            return metadata.st_dev, metadata.st_ino, None, b""
        redirect = link.read_bytes() if stat.S_ISREG(git.st_mode) else b""
        return metadata.st_dev, metadata.st_ino, (git.st_dev, git.st_ino, git.st_mode), redirect

    def validate(self) -> None:
        if self._stat() != self._identity:
            raise ArtifactVisibilityError(f"artifact checkout {self.path} was replaced")

    def run[T](self, operation: Callable[[], T]) -> T:
        """Run *operation*, classifying a checkout lost before, during or after it."""
        self.validate()
        try:
            result = operation()
        except (GitError, OSError):
            self.validate()
            raise
        self.validate()
        return result
