"""Private artifact storage: the per-checkout root and lock, parking, no-follow checks, atomic publication,
checkout guards and run retention (docs/runtime.md#artifacts-and-recovery)."""

from __future__ import annotations

import contextlib
import fcntl
import hashlib
import json
import os
import secrets
import shutil
import stat
import tempfile
import weakref
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import TYPE_CHECKING, Literal

from daydream.git.models import GitError
from daydream.git.repo import GitRepo
from daydream.json_utils import _fsync_directory, atomic_write_bytes

if TYPE_CHECKING:
    from collections.abc import Callable

DAYDREAM = ".daydream"
REVIEW_OUTPUT = ".review-output.md"
#: Public roots a hidden in-place run parks, in park order.
PUBLIC_ROOTS = (DAYDREAM, REVIEW_OUTPUT)
type LeafKind = Literal["file", "directory"]


class ArtifactVisibilityError(RuntimeError):
    """A run artifact namespace could not be opened or used safely."""


class ArtifactSourceUnavailableError(ArtifactVisibilityError):
    """An expected held checkout is missing or inaccessible, with its OS cause."""


@dataclass(frozen=True)
class PrivateWorkspaceOwner:
    """One checkout's private root: ``<base>/workspaces/<sha256(source, git common dir)>``."""

    source: Path
    git_common_dir: Path
    workspace_key: str
    root: Path

    @property
    def runs(self) -> Path:
        return self.root / "runs"

    @property
    def worktrees(self) -> Path:
        return self.root / "worktrees"


def absolute_lexical(path: Path) -> Path:
    """Normalize without resolving links, so a symlinked component stays visible to checks."""
    return Path(os.path.normpath(path.absolute()))


def projection_path(path: Path) -> Path:
    """Admit one absolute, already-normalized path without resolving absent components."""
    if not path.is_absolute() or "\0" in os.fspath(path) or absolute_lexical(path) != path:
        raise ArtifactVisibilityError("artifact path is unsafe")
    return path


def overlaps(left: Path, right: Path) -> bool:
    return left == right or left in right.parents or right in left.parents


def refuse_symlinks(path: Path, *, leaf: LeafKind) -> None:
    """Refuse a symlink anywhere in *path*'s existing ancestry, or an existing leaf of the wrong kind."""
    for index, component in enumerate((path, *path.parents)):
        try:
            mode = component.lstat().st_mode
        except FileNotFoundError:
            continue
        except OSError as exc:
            raise ArtifactVisibilityError("artifact path could not be inspected") from exc
        if stat.S_ISLNK(mode):
            raise ArtifactVisibilityError(f"artifact path {path} has a symlinked component")
        if not (stat.S_ISDIR(mode) if index or leaf == "directory" else stat.S_ISREG(mode)):
            raise ArtifactVisibilityError(f"artifact path {path} has the wrong filesystem type")


def validate_private_directory(path: Path, *, label: str) -> None:
    """Refuse anything but a real, mode-0700 directory at *path*."""
    try:
        metadata = path.lstat()
    except OSError as exc:
        raise ArtifactVisibilityError(f"{label} is not an accessible directory") from exc
    if not stat.S_ISDIR(metadata.st_mode) or stat.S_IMODE(metadata.st_mode) != 0o700:
        raise ArtifactVisibilityError(f"{label} must be a real mode-0700 directory")


def create_private_directory(path: Path) -> None:
    """Create *path* and its missing parents as mode-0700 directories, refusing symlinked ancestry."""
    refuse_symlinks(path, leaf="directory")
    for directory in reversed((path, *path.parents)):
        if not directory.exists():
            directory.mkdir(mode=0o700, exist_ok=True)
            directory.chmod(0o700)
    validate_private_directory(path, label="private storage directory")


def write_private_bytes(path: Path, content: bytes) -> None:
    """Atomically replace one file after refusing symlinked targets."""
    refuse_symlinks(path, leaf="file")
    atomic_write_bytes(path, content, fsync=True, dir_fsync=True, mode=0o600)


def publish_file(source: Path, target: Path) -> None:
    """Atomically replace *target* with a streamed copy of *source*, keeping its permission bits."""
    refuse_symlinks(target, leaf="file")
    target.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary = tempfile.mkstemp(prefix=f".{target.name}.", dir=target.parent)
    try:
        with os.fdopen(descriptor, "wb") as writer, source.open("rb") as reader:
            shutil.copyfileobj(reader, writer)
            writer.flush()
            os.fsync(writer.fileno())
        Path(temporary).chmod(stat.S_IMODE(source.stat().st_mode))
        Path(temporary).replace(target)
    except BaseException:
        Path(temporary).unlink(missing_ok=True)
        raise
    _fsync_directory(target.parent)


def regular_files(root: Path, *, skip: Path | None = None) -> list[Path]:
    """Every regular file under *root* outside *skip*, refusing any link or special entry."""
    files: list[Path] = []
    for directory, names, leaves in os.walk(root):
        names[:] = [name for name in names if Path(directory, name) != skip]
        for entry in (Path(directory, name) for name in (*names, *leaves)):
            mode = entry.lstat().st_mode
            if not (stat.S_ISDIR(mode) or stat.S_ISREG(mode)):
                raise ArtifactVisibilityError(f"run artifact {entry} is not a regular file or directory")
            files += [entry] if stat.S_ISREG(mode) else []
    return sorted(files)


def overlay_tree(source: Path, target: Path, *, skip: Path | None = None) -> None:
    """Publish every file under *source* into *target*, preserving files *source* does not name."""
    refuse_symlinks(target, leaf="directory")
    for path in regular_files(source, skip=skip):
        publish_file(path, target / path.relative_to(source))


def publish_new_tree(source: Path, target: Path) -> None:
    """Copy *source* beside the absent *target*, then install it with one directory rename."""
    refuse_symlinks(target, leaf="directory")
    if os.path.lexists(target):
        raise ArtifactVisibilityError(f"public run evidence {target} already exists")
    regular_files(source)
    target.parent.mkdir(parents=True, exist_ok=True)
    staged = target.parent / f".{target.name}.{secrets.token_hex(4)}.tmp"
    try:
        shutil.copytree(source, staged, symlinks=True)
        staged.rename(target)
    except BaseException:
        shutil.rmtree(staged, ignore_errors=True)
        raise
    _fsync_directory(target.parent)


def prune_runs(runs: Path, *, current: str, retained: int) -> int:
    """Keep the newest *retained* run directories, *current* included; never follow links.

    Runs are created and finalized only under the workspace lock, so every other run is finished.
    Return how many could not be deleted; each stays in place.
    """
    try:
        if not all(stat.S_ISDIR(directory.lstat().st_mode) for directory in (runs.parent, runs)):
            return 1
        finished = [run for run in runs.iterdir() if run.name != current and stat.S_ISDIR(run.lstat().st_mode)]
        finished.sort(key=lambda run: (run.lstat().st_mtime_ns, run.name), reverse=True)
    except FileNotFoundError:
        return 0
    except OSError:
        return 1
    failures = 0
    for run in finished[max(retained - (runs / current).is_dir(), 0):]:
        try:
            shutil.rmtree(run)
        except OSError:
            failures += 1
    return failures


def _default_private_base() -> Path:
    """Return the default private base; tests patch only this provider."""
    return Path.home() / ".daydream"


def _git_identity(source: Path, git: GitRepo | None = None) -> tuple[Path, Path]:
    try:
        canonical = source.resolve(strict=True)
        return canonical, (git or GitRepo(canonical)).git_dirs()[1]
    except (OSError, GitError) as exc:
        raise ArtifactVisibilityError("could not resolve private workspace Git ownership") from exc


def resolve_private_workspace_owner(source: Path, *, base: Path | None = None,
                                    git: GitRepo | None = None) -> PrivateWorkspaceOwner:
    """Create ``<base>/workspaces/<sha256(source, git common dir)>`` and return its owner."""
    canonical, common = _git_identity(source, git)
    selected = projection_path(_default_private_base() if base is None else base)
    key = hashlib.sha256(b"\0".join((b"daydream-workspace-v2", os.fsencode(canonical), os.fsencode(common))))
    owner = PrivateWorkspaceOwner(canonical, common, key.hexdigest(), selected / "workspaces" / key.hexdigest())
    if overlaps(owner.root, canonical) or overlaps(owner.root, common):
        raise ArtifactVisibilityError("private storage root overlaps source Git ownership")
    create_private_directory(owner.root)
    return owner


def validate_private_workspace_owner(owner: PrivateWorkspaceOwner, *, source: Path, repo: Path | None = None,
                                     git: GitRepo | None = None) -> None:
    """Reattest a supplied owner against *source* (and an optional *repo* sharing its Git storage)."""
    canonical, common = _git_identity(source, git)
    if (canonical, common) != (owner.source, owner.git_common_dir) or owner.root.name != owner.workspace_key:
        raise ArtifactVisibilityError("private workspace owner identity mismatch")
    validate_private_directory(owner.root, label="private workspace root")
    if repo is not None and _git_identity(repo)[1] != common:
        raise ArtifactVisibilityError("artifact repo does not share the source Git identity")


def operational_worktree_root(owner: PrivateWorkspaceOwner) -> Path:
    create_private_directory(owner.worktrees)
    return owner.worktrees


def remove_operational_worktree(owner: PrivateWorkspaceOwner, source_code: CodeWorkspace, path: Path) -> None:
    """Remove *path* through the guarded source checkout; a replaced checkout is reported, never followed."""
    if not owner.git_common_dir.is_dir():
        raise ArtifactSourceUnavailableError("source Git directory is unavailable")
    source_code.run(lambda: GitRepo(source_code.path).worktree_remove(path))


def acquire_workspace_lock(owner: PrivateWorkspaceOwner, session_id: str) -> int:
    """Take the checkout's exclusive non-blocking lock and record its holder; return the held descriptor."""
    try:
        # Never O_TRUNC: a contender must not wipe the holder's metadata before flock fails.
        descriptor = os.open(owner.root / ".artifact.lock", os.O_CREAT | os.O_RDWR | os.O_NOFOLLOW, 0o600)
    except OSError as exc:
        raise ArtifactVisibilityError("artifact workspace lock is unsafe") from exc
    if not stat.S_ISREG(os.fstat(descriptor).st_mode):
        os.close(descriptor)
        raise ArtifactVisibilityError("artifact workspace lock is unsafe")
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
        holder = json.loads(os.pread(descriptor, 4096, 0))
    except (OSError, ValueError, RecursionError):
        holder = None
    pid, run = (holder.get("pid"), holder.get("session_id")) if isinstance(holder, dict) else (None, None)
    details = [*([f"PID {pid}"] if type(pid) is int and pid > 0 else []),
               *([f"run {run}"] if isinstance(run, str) and run.strip() and run.isprintable() else [])]
    named = f" ({', '.join(details)})" if details else ""
    return (f"artifact workspace is locked by another process{named}; wait for the active review to finish "
            "or run against a separate checkout (git worktree add <path> <ref>)")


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
    write_private_bytes(owner.root / "parked", os.fsencode(location))
    for name in PUBLIC_ROOTS:
        if os.path.lexists(owner.source / name):
            (owner.source / name).rename(location / name)


def unpark_public_roots(owner: PrivateWorkspaceOwner) -> None:
    """Return parked public roots (also after a crash), refusing when a competing tree appeared meanwhile."""
    try:
        location = Path(os.fsdecode((owner.root / "parked").read_bytes()))
    except FileNotFoundError:
        return
    parked = [name for name in PUBLIC_ROOTS if os.path.lexists(location / name)]
    for name in parked:
        if os.path.lexists(owner.source / name):
            raise ArtifactVisibilityError(
                f"{owner.source / name} appeared while the earlier one was parked at {location / name}; "
                "both are kept: merge or remove one and rerun")
    for name in parked:
        (location / name).rename(owner.source / name)
    (owner.root / "parked").unlink()
    with contextlib.suppress(OSError):
        location.rmdir()


class CodeWorkspace:
    """A checkout whose loss or replacement during an operation is reported, never silently followed."""

    def __init__(self, path: Path) -> None:
        self.path = path
        self._identity = self._stat()
        # Holding the directory open keeps its inode from being reused by a recreated checkout.
        try:
            held = os.open(path, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
        except OSError as exc:
            raise ArtifactSourceUnavailableError(f"artifact checkout {path} is unavailable") from exc
        weakref.finalize(self, os.close, held)
        if (os.fstat(held).st_dev, os.fstat(held).st_ino) != self._identity[:2]:
            raise ArtifactVisibilityError(f"artifact checkout {path} was replaced")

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
