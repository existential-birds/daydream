"""Normalize four smart-quote characters on agent-added lines in changed source files."""

from __future__ import annotations

import stat
from typing import TYPE_CHECKING

from daydream.diff_parser import parse_diff
from daydream.generated_files import is_generated_file
from daydream.git.models import GitError
from daydream.git.repo import GitRepo, literal
from daydream.json_utils import atomic_write_bytes

if TYPE_CHECKING:
    from collections.abc import Iterable
    from pathlib import Path

# U+201C/U+201D double and U+2018/U+2019 single quotation marks.
_SMART_QUOTE_TABLE = str.maketrans({"\u201c": '"', "\u201d": '"', "\u2018": "'", "\u2019": "'"})


def normalize_smart_quotes(text: str) -> str:
    """Translate four smart quotes to ASCII without reflowing or changing other text."""
    return text.translate(_SMART_QUOTE_TABLE)


def _added_lines(repo: Path, ref: str, paths: list[str]) -> dict[str, set[int]]:
    """Attribute added lines from Git's own unified diff; undecodable output raises GitError."""
    if not paths:
        return {}
    try:
        diff = GitRepo(repo).diff(ref, paths=[literal(p) for p in paths], strict=True)
        return {path: info.added_lines for path, info in parse_diff(diff).items()}
    except UnicodeDecodeError as exc:
        raise GitError(f"attribution diff against {ref} is not valid UTF-8: {exc}") from exc


def _normalized(text: str, added: set[int] | None) -> str:
    """Normalize the 1-based added lines (or the whole text); preserve CRLF endings."""
    if added is None:
        return normalize_smart_quotes(text)
    return "\n".join(normalize_smart_quotes(part) if index in added else part
                     for index, part in enumerate(text.split("\n"), start=1))


def scrub_smart_quotes_changed_files(
    repo: Path, changed_files: Iterable[str], *, pre_fix_ref: str,
) -> list[str]:
    """Normalize agent-added lines, returning rewritten paths in input order.

    Tracked additions come from the diff against pre_fix_ref; paths absent from it
    (untracked files) are normalized whole. Generated/.daydream files and per-file
    I/O or UTF-8 failures are skipped. Writes are atomic and follow symlinks.
    """
    changed = list(changed_files)
    attributed = _added_lines(repo, pre_fix_ref, changed)
    scrubbed: list[str] = []
    for path in changed:
        try:
            file_path = (repo / path).resolve() if (repo / path).is_symlink() else repo / path
            decoded = file_path.read_bytes().decode("utf-8")
            if path.startswith(".daydream/") or is_generated_file(path, decoded):
                continue
            normalized = _normalized(decoded, attributed.get(path))
            if normalized != decoded:
                atomic_write_bytes(file_path, normalized.encode("utf-8"), fsync=True, dir_fsync=True,
                                   mode=stat.S_IMODE(file_path.stat().st_mode))
                scrubbed.append(path)
        except (OSError, UnicodeDecodeError):
            continue
    return scrubbed
