"""No-follow path checks and atomic file/directory publication for run artifacts."""

from __future__ import annotations

import os
import secrets
import shutil
import stat
import tempfile
from pathlib import Path
from typing import Literal

from daydream.artifacts.models import ArtifactVisibilityError
from daydream.json_utils import _fsync_directory, atomic_write_bytes

type LeafKind = Literal["file", "directory"]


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
        expected = stat.S_ISDIR(mode) if index or leaf == "directory" else stat.S_ISREG(mode)
        if not expected:
            raise ArtifactVisibilityError(f"artifact path {path} has the wrong filesystem type")


def validate_private_directory(path: Path, *, label: str, allow_absent: bool = False) -> None:
    """Refuse anything but a real, mode-0700 directory at *path*."""
    if allow_absent and not os.path.lexists(path):
        return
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
    """Atomically replace one file (``mkstemp``, ``fsync``, ``os.replace``) after refusing symlinked targets."""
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
        staged = Path(temporary)
        staged.chmod(stat.S_IMODE(source.stat().st_mode))
        staged.replace(target)
    except BaseException:
        Path(temporary).unlink(missing_ok=True)
        raise
    _fsync_directory(target.parent)


def regular_files(root: Path, *, skip: Path | None = None) -> list[Path]:
    """Every regular file under *root* outside *skip*, refusing any link or special entry."""
    files: list[Path] = []
    for directory, names, leaves in os.walk(root):
        names[:] = [name for name in names if Path(directory, name) != skip]
        for name in (*names, *leaves):
            entry = Path(directory, name)
            mode = entry.lstat().st_mode
            if not (stat.S_ISDIR(mode) or stat.S_ISREG(mode)):
                raise ArtifactVisibilityError(f"run artifact {entry} is not a regular file or directory")
            if stat.S_ISREG(mode):
                files.append(entry)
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
