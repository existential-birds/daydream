"""Link a bounded Git object store into fresh storage while Git's own maintenance may run (#2048).

Only durable object files are read: loose objects and pack data/index pairs. Transient and derivable files
(``maintenance.lock``, temporary objects and packs, commit-graph, multi-pack index, bitmaps, reverse indexes)
are never copied. Object files are immutable, so they are hard-linked when the filesystem allows it.
Background ``git maintenance`` may repack or prune mid-walk; every object a removed file held is in a file
written before the removal, so the walk repeats until one pass sees nothing vanish.
"""

from __future__ import annotations

import os
import re
import shutil
import stat
from dataclasses import dataclass, field
from pathlib import Path

from daydream.git.models import GitError, SourceTooLargeError

RERUN = "source changed during capture; stop concurrent writers and rerun the review"
_LAYOUT = "source object storage must hold only directories and bounded regular files"
_FANOUT = re.compile(r"[0-9a-f]{2}|pack")
_OBJECT_FILE = re.compile(r"[0-9a-f]{2}/[0-9a-f]{38}(?:[0-9a-f]{24})?"  # SHA-1 or SHA-256 loose objects
                          r"|pack/pack-[0-9a-f]{40}(?:[0-9a-f]{24})?\.(?:pack|idx)")
_PARTNER = {"pack": "idx", "idx": "pack"}
_PASSES = 4


class SourceUnstable(GitError):
    """The source changed while it was captured; a fresh capture may succeed."""


def _require(condition: bool) -> None:  # noqa: FBT001 -- an assertion helper
    if not condition:
        raise GitError(_LAYOUT)


def _entries(directory: Path) -> list[os.DirEntry[str]] | None:
    """Entries of *directory*, or ``None`` when concurrent maintenance removed it."""
    try:
        with os.scandir(directory) as entries:
            return list(entries)
    except FileNotFoundError:
        return None


def _listing(objects: Path) -> tuple[list[str], bool]:
    """Durable object files, and whether no directory vanished during the walk."""
    listed: list[str] = []
    stable = True
    for top in (entry for entry in _entries(objects) or () if _FANOUT.fullmatch(entry.name)):
        _require(top.is_dir(follow_symlinks=False))
        entries = _entries(Path(top.path))
        stable = stable and entries is not None
        files = [entry for entry in entries or () if _OBJECT_FILE.fullmatch(f"{top.name}/{entry.name}")]
        _require(all(entry.is_file(follow_symlinks=False) for entry in files))
        listed += [f"{top.name}/{entry.name}" for entry in files]
    return listed, stable


def _place(source: Path, destination: Path) -> int | None:
    """Hard-link (or copy) one object file; ``None`` when it vanished first."""
    destination.parent.mkdir(mode=0o700, exist_ok=True)
    try:
        os.link(source, destination, follow_symlinks=False)
    except FileNotFoundError:
        return None
    except OSError:  # another filesystem, or hard links refused
        try:
            shutil.copyfile(source, destination, follow_symlinks=False)
        except FileNotFoundError:
            return None
    info = destination.lstat()
    _require(stat.S_ISREG(info.st_mode))
    return info.st_size


@dataclass
class _Copy:
    objects: Path
    target: Path
    max_files: int
    max_bytes: int
    placed: dict[str, int] = field(default_factory=dict)
    total: int = 0

    def run_pass(self) -> bool:
        """Place every newly listed file; ``True`` when nothing vanished."""
        listed, stable = _listing(self.objects)
        for name in sorted(set(listed) - self.placed.keys()):
            size = _place(self.objects / name, self.target / name)
            if size is None:
                stable = False
                continue
            self.placed[name], self.total = size, self.total + size
            if len(self.placed) > self.max_files or self.total > self.max_bytes:
                raise SourceTooLargeError("source object population exceeds the supported size")
        return stable

    def drop_lone_pack_halves(self) -> None:
        """A pack whose index (or index whose pack) vanished is unusable; its objects were found elsewhere."""
        for name in self.placed:
            stem, _, suffix = name.rpartition(".")
            if name.startswith("pack/") and f"{stem}.{_PARTNER[suffix]}" not in self.placed:
                (self.target / name).unlink()


def copy_object_store(common: Path, git_dir: Path, *, max_files: int, max_bytes: int) -> None:
    """Place a bounded object store (and shallow boundary) in *git_dir*; alternates and symlinks are refused."""
    objects = common / "objects"
    alternates = objects / "info" / "alternates"
    if alternates.exists() and alternates.read_bytes().strip():
        raise GitError("source object alternates are unsupported")
    copy = _Copy(objects, git_dir / "objects", max_files, max_bytes)
    if not any(copy.run_pass() for _ in range(_PASSES)):
        raise SourceUnstable(RERUN)
    copy.drop_lone_pack_halves()
    if (common / "shallow").exists():
        shutil.copyfile(common / "shallow", git_dir / "shallow")
