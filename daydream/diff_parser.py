"""The one unified-diff parser: file blocks, header paths, hunks and added lines.

Posting, quote scrubbing, coverage, review assignments and verification selection
all read changed ranges through this module.
"""

from __future__ import annotations

import codecs
import re
from dataclasses import dataclass, field
from itertools import pairwise
from typing import TYPE_CHECKING, Literal

if TYPE_CHECKING:
    from collections.abc import Iterator, Mapping, Sequence

#: ``@@ -<old_start>[,<old_count>] +<new_start>[,<new_count>] @@``
HUNK_HEADER = re.compile(r"^@@ -(\d+)(?:,(\d+))? \+(\d+)(?:,(\d+))? @@")
_HUNK_SPLIT = re.compile(r"(?m)^(?=@@ -\d+(?:,\d+)? \+\d+(?:,\d+)? @@)")
PLUS_HEADER = re.compile(r"^\+\+\+ (.+)$", re.MULTILINE)
MINUS_HEADER = re.compile(r"^--- (.+)$", re.MULTILINE)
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
    """One hunk's inclusive head-side bounds."""
    new_start: int
    new_end: int


@dataclass
class FileDiff:
    """One file's head-side hunks and added lines (new line → (hunk ordinal, text))."""
    hunks: list[Hunk] = field(default_factory=list)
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
    return None if tail == "/dev/null" else tail.removeprefix("b/")


def _file_bodies(diff_text: str) -> Iterator[tuple[str, list[str]]]:
    """Each head-side file's path and following lines; a ``+++`` header counts only right after ``---``."""
    path: str | None = None
    body: list[str] = []
    for previous, raw in pairwise(["", *diff_text.split("\n")]):
        if raw.startswith("+++ ") and previous.startswith("--- "):
            if path is not None:
                yield path, body
            path, body = _header_path(raw), []
        else:
            body.append(raw)
    if path is not None:
        yield path, body


def parse_diff(diff_text: str) -> dict[str, FileDiff]:
    """Parse files that have a head-side ``+++`` path, in diff order; deletions and binaries are absent.

    Git hunks split on LF only, and a pure-deletion hunk has no head-side range.
    """
    files: dict[str, FileDiff] = {}
    for path, body in _file_bodies(diff_text):
        _read_hunks(files.setdefault(path, FileDiff()), body)
    return files


def _read_hunks(current: FileDiff, body: list[str]) -> None:
    new_line, in_range = 0, False
    for raw in body:
        if header := HUNK_HEADER.match(raw):
            new_line, count = int(header[3]), int(header[4] or 1)
            if in_range := count > 0:
                current.hunks.append(Hunk(new_line, new_line + count - 1))
        elif raw.startswith(("+", " ")):
            if raw.startswith("+") and in_range:
                current.added_text[new_line] = (len(current.hunks) - 1, raw[1:])
            new_line += 1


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
    before, after = header[:middle], header[middle + 1 :]
    if (
        header[middle : middle + 1] == " "
        and before.startswith("a/")
        and after.startswith("b/")
        and before[2:] == after[2:]
    ):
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


@dataclass(frozen=True)
class _RawDiffHunk:
    """One raw unified-diff hunk with its block header and old/new spans (``None`` when count is 0)."""
    header: str
    old_span: tuple[int, int] | None
    new_span: tuple[int, int] | None
    old_start: int
    new_start: int
    text: str


def _optional_span(start: int, raw_count: str | None) -> tuple[int, int] | None:
    count = 1 if raw_count is None else int(raw_count)
    return (start, start + count - 1) if count > 0 else None


def _split_file_diff_hunks(file_diff: str) -> tuple[str, list[_RawDiffHunk]]:
    lead, hunks = "", list[_RawDiffHunk]()
    for block in _BLOCK_SPLIT.split(file_diff):
        if not block:
            continue
        block_header, *pieces = _HUNK_SPLIT.split(block)
        lead = lead or block_header
        hunks.extend(_RawDiffHunk(block_header, _optional_span(int(m[1]), m[2]), _optional_span(int(m[3]), m[4]),
                                  int(m[1]), int(m[3]), piece)
                     for piece in pieces if (m := HUNK_HEADER.match(piece)) is not None)
    return lead, hunks


def _hunk_distance(hunk: _RawDiffHunk, cited: Sequence[tuple[Literal["old", "new"], int, int]]) -> tuple[int, int]:
    scores: list[tuple[int, int]] = []
    for side, start, end in cited:
        span, anchor = (hunk.old_span, hunk.old_start) if side == "old" else (hunk.new_span, hunk.new_start)
        scores.append((0, max(0, span[0] - end, start - span[1])) if span is not None
                      else (1, max(0, anchor - end, start - anchor)))
    return min(scores)


def _render_hunks(hunks: Sequence[_RawDiffHunk]) -> str:
    parts, last_header = list[str](), None
    for hunk in hunks:
        if hunk.header and hunk.header != last_header:
            parts.append(hunk.header)
            last_header = hunk.header
        parts.append(hunk.text)
    return "".join(parts)


def select_cited_hunks(file_diff: str, cited_ranges: Sequence[tuple[Literal["old", "new"], int, int]]) -> str:
    """Select and deduplicate the nearest unified-diff hunk(s) in *file_diff* for *cited_ranges*."""
    if not file_diff:
        return ""
    lead, hunks = _split_file_diff_hunks(file_diff)
    if not hunks:
        return lead
    if not cited_ranges:
        return _render_hunks(hunks)
    scored = [(hunk, _hunk_distance(hunk, cited_ranges)) for hunk in hunks]
    best = min(dist for _, dist in scored)
    return _render_hunks([hunk for hunk, dist in scored if dist == best])


def _hunk_tail(
    deleted: list[int], added: list[tuple[int, int]], anchors: list[int], new_start: int, new_count: int,
) -> tuple[list[int], list[tuple[int, int]], list[int]]:
    if not added and new_count > 0:
        added.append((new_start, new_start + new_count - 1))
    if new_count == 0 and new_start > 0:
        anchors.append(new_start)
    return deleted, added, anchors


def _record_anchor(anchors: list[int], new_ln: int, new_count: int) -> None:
    if new_count > 0 and new_ln > 1 and (not anchors or anchors[-1] != new_ln - 1):
        anchors.append(new_ln - 1)


def _scan_hunk(
    lines: Sequence[str], start: int, header: tuple[int, int, int, int],
) -> tuple[list[int], list[tuple[int, int]], list[int]]:
    old_ln, old_rem, new_ln, new_rem = header
    deleted, added, anchors = list[int](), list[tuple[int, int]](), list[int]()
    for line in lines[start:]:
        if old_rem + new_rem <= 0 or line.startswith("@@ "):
            break
        prefix = line[:1]
        if prefix == "-" and old_rem > 0:
            deleted.append(old_ln)
            _record_anchor(anchors, new_ln, header[3])
            old_ln, old_rem = old_ln + 1, old_rem - 1
        elif prefix == "+" and new_rem > 0:
            added.append((new_ln, new_ln))
            new_ln, new_rem = new_ln + 1, new_rem - 1
        elif prefix in {"", " "}:
            step_old, step_new = int(old_rem > 0), int(new_rem > 0)
            old_ln, old_rem = old_ln + step_old, old_rem - step_old
            new_ln, new_rem = new_ln + step_new, new_rem - step_new
    return _hunk_tail(deleted, added, anchors, header[2], header[3])


def diff_hunk_lines(diff: str) -> tuple[list[int], list[tuple[int, int]], list[int]]:
    """Return ``(deleted_old_lines, new_spans, delete_anchors)`` across every hunk in *diff*."""
    lines, deleted, spans, anchors = diff.split("\n"), list[int](), list[tuple[int, int]](), list[int]()
    for idx, line in enumerate(lines):
        if (m := HUNK_HEADER.match(line)) is not None:
            header = (int(m[1]), int(m[2] or "1"), int(m[3]), int(m[4] or "1"))
            d_old, n_spans, d_anc = _scan_hunk(lines, idx + 1, header)
            deleted.extend(d_old)
            spans.extend(n_spans)
            anchors.extend(d_anc)
    return deleted, spans, anchors


def diff_old_paths(file_diff: str) -> set[str]:
    """Old-side paths declared in *file_diff* block headers (``--- a/...`` and ``rename from ...``)."""
    paths: set[str] = set()
    for block in _BLOCK_SPLIT.split(file_diff):
        for line in _HUNK_SPLIT.split(block, maxsplit=1)[0].splitlines():
            if line.startswith("--- ") and (raw := unquote_git_path(line[4:].rstrip("\t"))) != "/dev/null":
                paths.add(raw.removeprefix("a/"))
            elif line.startswith("rename from "):
                paths.add(unquote_git_path(line[12:].rstrip("\t")))
    return paths


def range_distance(line: int, start: int, end: int) -> int:
    """Zero inside an inclusive range, else the distance to its nearest boundary."""
    return 0 if start <= line <= end else start - line if line < start else line - end


def diff_file_stats(diff: str, assignments: Sequence[Mapping[str, object]]) -> list[dict[str, object]]:
    """Per assigned file: added/removed lines and binary flag, by descending churn, then path.

    Blocks, not ``+++`` files, so pure deletions and binary or mode-only changes still count.
    """
    binary = {part["file"] for part in assignments if part.get("binary")}
    counts = {str(part["file"]): [0, 0] for part in assignments}
    for path, block in iter_diff_blocks(diff):
        if path in counts and path not in binary:
            body = block.split("\n")
            start = next((index for index, line in enumerate(body) if HUNK_HEADER.match(line)), len(body))
            counts[path][0] += sum(line.startswith("+") for line in body[start:])
            counts[path][1] += sum(line.startswith("-") for line in body[start:])
    rows = sorted(counts.items(), key=lambda row: (-sum(row[1]), row[0]))
    return [{"path": path, "added_lines": added, "removed_lines": removed, "binary": path in binary}
            for path, (added, removed) in rows]  # fmt: skip
