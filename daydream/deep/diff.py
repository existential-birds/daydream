"""Shared full-diff reads and changed-file parsing for deep and Improve flows."""

from __future__ import annotations

import re
from collections.abc import Iterator, Mapping, Sequence
from pathlib import Path
from typing import Any

from daydream.hunk_index import _HUNK_HEADER, _unquote_git_path

_DIFF_BLOCK_SPLIT = re.compile(r"^(?=diff --git )", re.MULTILINE)
_DIFF_PLUS_HEADER = re.compile(r"^\+\+\+ (.+)$", re.MULTILINE)
_DIFF_MINUS_HEADER = re.compile(r"^--- (.+)$", re.MULTILINE)
_DIFF_GIT_HEADER = re.compile(r'^diff --git ("(?:[^"\\]|\\.)*"|a/.+?) ("(?:[^"\\]|\\.)*"|b/.+)$', re.MULTILINE)
_DIFF_RENAME_HEADER = re.compile(r"^rename to (.+)$", re.MULTILINE)


def _diff_block_path(block: str) -> str | None:
    """Resolve the changed path, preferring the post-state destination on renames.

    Deletions use the pre-state path; binary and mode-only changes use the git
    header. Skip /dev/null sentinels and non-diff fragments.
    """

    if not block.startswith("diff --git "):
        return None
    for pattern, prefix in ((_DIFF_PLUS_HEADER, "b/"), (_DIFF_MINUS_HEADER, "a/")):
        match = pattern.search(block)
        if match:
            path = _unquote_git_path(match.group(1).rstrip("\t"))
            if path != "/dev/null":
                return path.removeprefix(prefix)
    renamed = _DIFF_RENAME_HEADER.search(block)
    if renamed:
        return _unquote_git_path(renamed.group(1))
    # Unquoted Git paths may contain spaces or " b/"; symmetric a/ and b/ halves resolve unchanged identities.
    header = block.partition("\n")[0].removeprefix("diff --git ")
    midpoint = len(header) // 2
    before, after = header[:midpoint], header[midpoint + 1:]
    if (header[midpoint:midpoint + 1] == " " and before.startswith("a/")
            and after.startswith("b/") and before[2:] == after[2:]):
        return after[2:]
    git = _DIFF_GIT_HEADER.match(block)
    return _unquote_git_path(git.group(2)).removeprefix("b/") if git else None


def iter_diff_blocks(diff: str) -> Iterator[tuple[str, str]]:
    """Yield resolved paths and untouched file blocks in source order."""
    for block in _DIFF_BLOCK_SPLIT.split(diff):
        path = _diff_block_path(block)
        if path is not None:
            yield path, block


def assignment_file_sets(assignments: Sequence[Mapping[str, Any]]) -> tuple[set[str], set[str]]:
    """Return ``(changed_files, binary_files)`` derived from planned assignments."""
    changed_files = {part["file"] for part in assignments}
    binary_files = {part["file"] for part in assignments if part.get("binary")}
    return changed_files, binary_files


def diff_file_churn_key(row: Mapping[str, Any]) -> tuple[int, str]:
    """Order diff-stat rows by descending changed lines, breaking ties lexicographically by path."""
    return (-(row["added_lines"] + row["removed_lines"]), row["path"])


def diff_file_stats(diff: str, assignments: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """Compute per-file line counts and binary flags from the full captured diff, ordered by churn.

    Uses ``iter_diff_blocks`` rather than ``parse_hunks`` so pure deletions and binary or mode-only
    changes are preserved and reconciled against ``assignments``.
    """
    changed_files, binary_files = assignment_file_sets(assignments)
    counts: dict[str, list[int]] = {path: [0, 0] for path in changed_files}
    for path, block in iter_diff_blocks(diff):
        if path not in counts or path in binary_files:
            continue
        in_hunk = False
        for line in block.split("\n"):
            if _HUNK_HEADER.match(line):
                in_hunk = True
            elif not in_hunk:
                continue
            elif line.startswith("+"):
                counts[path][0] += 1
            elif line.startswith("-"):
                counts[path][1] += 1
    rows: list[dict[str, Any]] = [
        {"path": path, "added_lines": added, "removed_lines": removed, "binary": path in binary_files}
        for path, (added, removed) in counts.items()
    ]
    rows.sort(key=diff_file_churn_key)
    return rows


def _full_diff_pointer(diff_path: Path) -> str:
    """Shared paragraph pointing agents at the on-disk full PR diff."""
    return (
        f"The full PR diff (base..HEAD) is at {diff_path}. Read it directly; "
        "do NOT run `git diff` without a base ref -- on a clean branch that "
        "returns empty and hides committed changes."
    )


def _hunk_index_authority(diff_path: Path) -> str:
    """Name the hunk index adjacent to the routed full-diff artifact."""
    return (
        f"Changed line ranges are authoritative in `{diff_path.parent / 'hunk-index.json'}` "
        "— do not re-derive them with `git diff` (the index is written once at "
        "gather and is the single persisted source of changed-file/line ranges)."
    )


def _diff_changed_files(diff: str) -> list[str]:
    """Return unique changed paths in diff order."""
    return list(dict.fromkeys(path for path, _ in iter_diff_blocks(diff) if path))
