"""The one unified-diff parser: file blocks, header paths, hunks, added lines and the hunk index.

Posting, quote scrubbing, coverage, review assignments, verification selection and
diagram grounding all read changed ranges through this module.
"""

from __future__ import annotations

import codecs
import json
import re
from dataclasses import asdict, dataclass, field
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from collections.abc import Iterator, Mapping, Sequence
    from pathlib import Path

#: ``@@ -<old_start>[,<old_count>] +<new_start>[,<new_count>] @@``
HUNK_HEADER = re.compile(r"^@@ -(\d+)(?:,(\d+))? \+(\d+)(?:,(\d+))? @@")
PLUS_HEADER = re.compile(r"^\+\+\+ (.+)$", re.MULTILINE)
MINUS_HEADER = re.compile(r"^--- (.+)$", re.MULTILINE)
HUNK_INDEX_FILENAME = "hunk-index.json"
_BLOCK_SPLIT = re.compile(r"^(?=diff --git )", re.MULTILINE)
_GIT_HEADER = re.compile(r'^diff --git ("(?:[^"\\]|\\.)*"|a/.+?) ("(?:[^"\\]|\\.)*"|b/.+)$', re.MULTILINE)
_RENAME_TO = re.compile(r"^rename to (.+)$", re.MULTILINE)


def unquote_git_path(quoted: str) -> str:
    """Decode Git's C-style quoted path (escapes and octal UTF-8 bytes); unquoted paths pass through."""
    if len(quoted) < 2 or not (quoted.startswith('"') and quoted.endswith('"')):
        return quoted
    raw: bytes = codecs.escape_decode(quoted[1:-1].encode("utf-8"))[0]
    return raw.decode("utf-8")


@dataclass(frozen=True)
class Hunk:
    """One hunk's inclusive old/new bounds and its added/removed line counts."""

    old_start: int
    old_end: int
    new_start: int
    new_end: int
    added: int = 0
    removed: int = 0


@dataclass
class FileDiff:
    """One file's head-side hunks, totals, and added lines (new line → (hunk ordinal, text))."""

    hunks: list[Hunk] = field(default_factory=list)
    added_total: int = 0
    removed_total: int = 0
    added_text: dict[int, tuple[int, str]] = field(default_factory=dict)

    @property
    def ranges(self) -> list[tuple[int, int]]:
        return [(hunk.new_start, hunk.new_end) for hunk in self.hunks]

    @property
    def added_lines(self) -> set[int]:
        return set(self.added_text)


def _header_path(raw: str) -> str | None:
    """The ``+++`` path without quoting, ``b/`` or trailing tab; None for a deletion."""
    tail = unquote_git_path(raw[4:].rstrip("\t"))
    if tail == "/dev/null":
        return None
    return tail.removeprefix("b/")


class _Parser:
    def __init__(self) -> None:
        self.files: dict[str, FileDiff] = {}
        self.current: FileDiff | None = None
        self.hunk: list[int] | None = None  # old_start, old_end, new_start, new_end, added, removed
        self.new_line = 0

    def close_hunk(self) -> None:
        if self.current is not None and self.hunk is not None:
            self.current.hunks[-1] = Hunk(*self.hunk)

    def start_hunk(self, header: re.Match[str]) -> None:
        self.close_hunk()
        old_start, new_start = int(header[1]), int(header[3])
        old_count, new_count = int(header[2] or 1), int(header[4] or 1)
        self.new_line, self.hunk = new_start, None
        if new_count and self.current is not None:  # a pure deletion has no head-side range
            self.hunk = [old_start, old_start + old_count - 1, new_start, new_start + new_count - 1, 0, 0]
            self.current.hunks.append(Hunk(*self.hunk))

    def body(self, raw: str, current: FileDiff) -> None:
        if raw.startswith("+"):
            current.added_total += 1
            if self.hunk is not None:
                self.hunk[4] += 1
                current.added_text[self.new_line] = (len(current.hunks) - 1, raw[1:])
            self.new_line += 1
        elif raw.startswith("-"):
            current.removed_total += 1
            if self.hunk is not None:
                self.hunk[5] += 1
        elif raw.startswith(" "):
            self.new_line += 1

    def feed(self, raw: str, *, after_old_header: bool) -> None:
        if raw.startswith("+++ ") and after_old_header:
            self.close_hunk()
            path = _header_path(raw)
            self.current = None if path is None else self.files.setdefault(path, FileDiff())
            self.hunk, self.new_line = None, 0
        elif self.current is not None:
            header = HUNK_HEADER.match(raw)
            if header is not None:
                self.start_hunk(header)
            else:
                self.body(raw, self.current)


def parse_diff(diff_text: str) -> dict[str, FileDiff]:
    """Parse files that have a head-side ``+++`` path, in diff order; deletions and binaries are absent.

    A ``+++`` header counts only right after a ``---`` header; Git hunks split on LF only.
    """
    parser = _Parser()
    after_old_header = False
    for raw in diff_text.split("\n"):
        if raw.startswith("--- "):
            after_old_header = True
            continue
        parser.feed(raw, after_old_header=after_old_header)
        after_old_header = False
    parser.close_hunk()
    return parser.files


def _block_path(block: str) -> str | None:
    """A block's path: post-state on renames, pre-state on deletions, else the Git header."""
    for pattern, prefix in ((PLUS_HEADER, "b/"), (MINUS_HEADER, "a/")):
        match = pattern.search(block)
        if match and (path := unquote_git_path(match[1].rstrip("\t"))) != "/dev/null":
            return path.removeprefix(prefix)
    if renamed := _RENAME_TO.search(block):
        return unquote_git_path(renamed[1])
    # Unquoted paths may contain spaces or " b/"; symmetric halves resolve unchanged identities.
    header = block.partition("\n")[0].removeprefix("diff --git ")
    middle = len(header) // 2
    before, after = header[:middle], header[middle + 1:]
    if (header[middle:middle + 1] == " " and before.startswith("a/") and after.startswith("b/")
            and before[2:] == after[2:]):
        return after[2:]
    git = _GIT_HEADER.match(block)
    return unquote_git_path(git[2]).removeprefix("b/") if git else None


def iter_diff_blocks(diff: str) -> Iterator[tuple[str, str]]:
    """Yield each ``diff --git`` block, untouched, with its resolved path, in source order."""
    for block in _BLOCK_SPLIT.split(diff):
        if block.startswith("diff --git ") and (path := _block_path(block)) is not None:
            yield path, block


def changed_files(diff: str) -> list[str]:
    """Unique changed paths in diff order, including deletions, binaries and mode-only changes."""
    return list(dict.fromkeys(path for path, _block in iter_diff_blocks(diff)))


def range_distance(line: int, start: int, end: int) -> int:
    """Zero inside an inclusive range, else the distance to its nearest boundary."""
    return 0 if start <= line <= end else start - line if line < start else line - end


def assignment_file_sets(assignments: Sequence[Mapping[str, Any]]) -> tuple[set[str], set[str]]:
    """``(changed_files, binary_files)`` of planned review assignments."""
    return {part["file"] for part in assignments}, {part["file"] for part in assignments if part.get("binary")}


def churn_key(row: Mapping[str, Any]) -> tuple[int, str]:
    """Order diff-stat rows by descending changed lines, then path."""
    return -(row["added_lines"] + row["removed_lines"]), row["path"]


def diff_file_stats(diff: str, assignments: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """Per assigned file: added/removed lines and binary flag, ordered by ``churn_key``.

    Blocks, not ``+++`` files, so pure deletions and binary or mode-only changes still count.
    """
    changed, binary = assignment_file_sets(assignments)
    counts = {path: [0, 0] for path in changed}
    for path, block in iter_diff_blocks(diff):
        if path in counts and path not in binary:
            body = block.split("\n")
            start = next((index for index, line in enumerate(body) if HUNK_HEADER.match(line)), len(body))
            counts[path][0] += sum(line.startswith("+") for line in body[start:])
            counts[path][1] += sum(line.startswith("-") for line in body[start:])
    rows = [{"path": path, "added_lines": added, "removed_lines": removed, "binary": path in binary}
            for path, (added, removed) in counts.items()]
    return sorted(rows, key=churn_key)


def write_hunk_index(directory: Path, diff_text: str) -> Path:
    """Persist path-sorted hunks and totals as ``hunk-index.json``; return its path."""
    index = {path: {"hunks": [asdict(hunk) for hunk in info.hunks], "added_total": info.added_total,
                    "removed_total": info.removed_total} for path, info in parse_diff(diff_text).items()}
    path = directory / HUNK_INDEX_FILENAME
    path.write_text(json.dumps(index, sort_keys=True, indent=2))
    return path


def load_hunk_ranges(directory: Path) -> dict[str, list[tuple[int, int]]]:
    """Head-side ranges per file from a persisted index; a missing or malformed index is empty."""
    try:
        index = json.loads((directory / HUNK_INDEX_FILENAME).read_text())
        return {path: [(hunk["new_start"], hunk["new_end"]) for hunk in info["hunks"]] for path, info in index.items()}
    except (OSError, ValueError, TypeError, KeyError, AttributeError):
        return {}
