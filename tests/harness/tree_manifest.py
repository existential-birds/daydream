"""No-follow tree snapshots for asserting that a run left operator bytes untouched."""

from __future__ import annotations

import hashlib
import os
import stat
from typing import TYPE_CHECKING, NamedTuple

if TYPE_CHECKING:
    from pathlib import Path


class TreeEntry(NamedTuple):
    path: str
    kind: str
    mode: int
    sha256: str | None


def tree_entries(root: Path, *paths: Path) -> tuple[TreeEntry, ...]:
    """Every entry under each existing *path*, relative to *root*, without following links."""
    entries: list[TreeEntry] = []
    pending = sorted((path for path in paths if os.path.lexists(path)), reverse=True)
    while pending:
        path = pending.pop()
        info = path.lstat()
        relative = path.relative_to(root).as_posix()
        mode = stat.S_IMODE(info.st_mode)
        if stat.S_ISDIR(info.st_mode):
            entries.append(TreeEntry(relative, "directory", mode, None))
            pending.extend(sorted(path.iterdir(), key=lambda child: os.fsencode(child.name), reverse=True))
        elif stat.S_ISLNK(info.st_mode):
            entries.append(TreeEntry(relative, "symlink", mode, str(path.readlink())))
        else:
            entries.append(TreeEntry(relative, "file", mode, hashlib.sha256(path.read_bytes()).hexdigest()))
    return tuple(entries)


def public_tree(root: Path) -> tuple[TreeEntry, ...]:
    """The checkout's generated public roots."""
    return tree_entries(root, root / ".daydream", root / ".review-output.md")
