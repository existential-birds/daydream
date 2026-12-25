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
class DiffHunk:
    """One raw unified-diff hunk with its block header, parsed bounds, and full hunk text."""
    header: str
    old_start: int
    old_count: int
    new_start: int
    new_count: int
    text: str

    @property
    def bounds(self) -> tuple[int, int, int, int]:
        return (self.old_start, self.old_count, self.new_start, self.new_count)
    @property
    def old_span(self) -> tuple[int, int] | None:
        return (self.old_start, self.old_start + self.old_count - 1) if self.old_count > 0 else None
    @property
    def new_span(self) -> tuple[int, int] | None:
        return (self.new_start, self.new_start + self.new_count - 1) if self.new_count > 0 else None


def split_file_diff_hunks(file_diff: str) -> tuple[str, list[DiffHunk]]:
    """Split a file's unified diff blocks into lead header and parsed hunks."""
    lead, hunks = "", list[DiffHunk]()
    for block in _BLOCK_SPLIT.split(file_diff):
        if not block:
            continue
        block_header, *pieces = _HUNK_SPLIT.split(block)
        lead = lead or block_header
        hunks.extend(DiffHunk(block_header, int(m[1]), int(m[2] or 1), int(m[3]), int(m[4] or 1), piece)
                     for piece in pieces if (m := HUNK_HEADER.match(piece)) is not None)
    return lead, hunks


type _HunkUnit = tuple[str, int, int, int]


def _split_lf_lines(text: str) -> list[str]:
    """Split on LF only, keeping line endings; the final line may lack one."""
    lines = text.split("\n")
    return [line + "\n" for line in lines[:-1]] + ([lines[-1]] if lines[-1] else [])


def _hunk_units(lines: Sequence[str], bounds: tuple[int, int, int, int]) -> list[_HunkUnit]:
    units: list[_HunkUnit] = []
    old_rem, new_rem = bounds[1], bounds[3]
    for line in lines:
        if line[:1] == "\\" and units:
            text, old, new, size = units[-1]
            units[-1] = (text + line, old, new, size + len(line.encode()))
            continue
        prefix = line[:1]
        if prefix == "-" and old_rem > 0:
            old, new = 1, 0
        elif prefix == "+" and new_rem > 0:
            old, new = 0, 1
        elif prefix in {"", " ", "\n"}:
            old, new = int(old_rem > 0), int(new_rem > 0)
        else:
            old, new = 0, 0
        old_rem, new_rem = old_rem - old, new_rem - new
        units.append((line, old, new, len(line.encode())))
    return units


def _is_change(unit: _HunkUnit) -> bool:
    return unit[1] != unit[2]


def _byte_reach(units: Sequence[_HunkUnit], max_bytes: int) -> list[int]:
    prefix = [0]
    for unit in units:
        prefix.append(prefix[-1] + unit[3])
    reach = [0] * len(units)
    end = 0
    for start in range(len(units)):
        while end < len(units) and prefix[end + 1] - prefix[start] <= max_bytes:
            end += 1
        reach[start] = end
    return reach


def _first_indices(units: Sequence[_HunkUnit], max_bytes: int) -> tuple[list[int], list[int]]:
    count = len(units)
    changes, oversize = [count] * (count + 1), [count] * (count + 1)
    for index in range(count - 1, -1, -1):
        changes[index] = index if _is_change(units[index]) else changes[index + 1]
        oversize[index] = index if units[index][3] > max_bytes else oversize[index + 1]
    return changes, oversize


def _suffix_feasible(units: Sequence[_HunkUnit], max_bytes: int) -> list[bool]:
    """Whether units from each index onward can split into change-bearing groups within *max_bytes*."""
    count = len(units)
    reach = _byte_reach(units, max_bytes)
    first_change, first_oversize = _first_indices(units, max_bytes)
    feasible, suffix = [False] * (count + 2), [0] * (count + 2)
    feasible[count], suffix[count] = True, 1
    for start in range(count - 1, -1, -1):
        change = first_change[start]
        if change < count:
            bounded = change + 1 <= reach[start] and suffix[change + 1] > suffix[reach[start] + 1]
            oversize = first_oversize[start]
            unbounded = oversize < count and suffix[max(change + 1, oversize + 1)] > 0
            feasible[start] = bounded or unbounded
        suffix[start] = suffix[start + 1] + int(feasible[start])
    return feasible


def _group_end(
    units: Sequence[_HunkUnit], start: int, max_bytes: int, desired: int, feasible: Sequence[bool],
) -> tuple[int, int]:
    used, end, has_change = 0, start, False
    last_valid: tuple[int, int] | None = None
    while end < len(units):
        size = units[end][3]
        if end > start and has_change and feasible[end]:
            last_valid = (end, used)
            if used + size > max_bytes or used + size > desired:
                return end, used
        elif last_valid is not None and used + size > max_bytes:
            return last_valid
        used += size
        end += 1
        has_change = has_change or _is_change(units[end - 1])
    return end, used


def _chunk_units(units: Sequence[_HunkUnit], max_bytes: int) -> list[list[_HunkUnit]]:
    """Split into balanced contiguous groups within *max_bytes*, each holding a change when required."""
    feasible = _suffix_feasible(units, max_bytes)
    if not feasible[0]:
        return [list(units)]
    groups: list[list[_HunkUnit]] = []
    start, remaining = 0, sum(unit[3] for unit in units)
    while start < len(units):
        chunks_left = max(1, (remaining + max_bytes - 1) // max_bytes)
        desired = max(1, (remaining + chunks_left - 1) // chunks_left)
        end, used = _group_end(units, start, max_bytes, desired, feasible)
        groups.append(list(units[start:end]))
        remaining -= used
        start = end
    return groups


def chunk_diff_hunk(
    piece: str, bounds: tuple[int, int, int, int], max_bytes: int,
) -> list[tuple[tuple[int, int, int, int], str]]:
    """Split one ``@@`` hunk piece into balanced contiguous sub-hunks within *max_bytes* of payload bytes."""
    lines = _split_lf_lines(piece)
    units = _hunk_units(lines[1:], bounds)
    if sum(unit[3] for unit in units) <= max_bytes:
        return [(bounds, piece)]
    header = HUNK_HEADER.match(lines[0])
    heading = lines[0][header.end():].removesuffix("\n") if header is not None else ""
    old_next = bounds[0] + (0 if bounds[1] else 1)
    new_next = bounds[2] + (0 if bounds[3] else 1)
    output = []
    for group in _chunk_units(units, max_bytes):
        old_count, new_count = sum(unit[1] for unit in group), sum(unit[2] for unit in group)
        old_start = old_next if old_count else old_next - 1
        new_start = new_next if new_count else new_next - 1
        rendered = (f"@@ -{old_start},{old_count} +{new_start},{new_count} @@{heading}\n"
                    f"{''.join(u[0] for u in group)}")
        output.append(((old_start, old_count, new_start, new_count), rendered))
        old_next, new_next = old_next + old_count, new_next + new_count
    return output


def _hunk_distance(hunk: DiffHunk, cited: Sequence[tuple[Literal["old", "new"], int, int]]) -> tuple[int, int]:
    scores: list[tuple[int, int]] = []
    for side, start, end in cited:
        span, anchor = (hunk.old_span, hunk.old_start) if side == "old" else (hunk.new_span, hunk.new_start)
        scores.append((0, max(0, span[0] - end, start - span[1])) if span is not None
                      else (1, max(0, anchor - end, start - anchor)))
    return min(scores)


def _render_hunks(hunks: Sequence[DiffHunk]) -> str:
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
    lead, hunks = split_file_diff_hunks(file_diff)
    if not hunks:
        return lead
    if not cited_ranges:
        return _render_hunks(hunks)
    scored = [(hunk, _hunk_distance(hunk, cited_ranges)) for hunk in hunks]
    best = min(dist for _, dist in scored)
    return _render_hunks([hunk for hunk, dist in scored if dist == best])


def _after_new_line(new_ln: int, header: tuple[int, int, int, int]) -> int:
    return new_ln - 1 if header[3] > 0 else header[2]


def _scan_hunk(
    lines: Sequence[str], start: int, header: tuple[int, int, int, int],
) -> tuple[list[tuple[int, int]], list[tuple[int, int]]]:
    old_ln, old_rem, new_ln, new_rem = header
    deleted, added = list[tuple[int, int]](), list[tuple[int, int]]()
    for idx in range(start, len(lines)):
        line = lines[idx]
        if old_rem + new_rem <= 0 or line.startswith("@@ "):
            break
        prefix = line[:1]
        if prefix == "-" and old_rem > 0:
            deleted.append((old_ln, _after_new_line(new_ln, header)))
            old_ln, old_rem = old_ln + 1, old_rem - 1
        elif prefix == "+" and new_rem > 0:
            added.append((new_ln, new_ln))
            new_ln, new_rem = new_ln + 1, new_rem - 1
        elif prefix in {"", " "}:
            step_old, step_new = int(old_rem > 0), int(new_rem > 0)
            old_ln, old_rem = old_ln + step_old, old_rem - step_old
            new_ln, new_rem = new_ln + step_new, new_rem - step_new
    return deleted, added


def diff_hunk_lines(diff: str) -> tuple[list[tuple[int, int]], list[tuple[int, int]]]:
    """Return ``(deleted_pairs, new_spans)`` across every hunk; each deletion is ``(old_ln, after_new_ln)``."""
    lines, deleted, spans = diff.split("\n"), list[tuple[int, int]](), list[tuple[int, int]]()
    for idx, line in enumerate(lines):
        if (m := HUNK_HEADER.match(line)) is not None:
            header = (int(m[1]), int(m[2] or "1"), int(m[3]), int(m[4] or "1"))
            d_pairs, n_spans = _scan_hunk(lines, idx + 1, header)
            deleted.extend(d_pairs)
            spans.extend(n_spans)
    return deleted, spans


def _plain_section_path(minus_line: str, plus_line: str) -> str | None:
    new_p = _header_path(plus_line)
    raw_old = unquote_git_path(minus_line[4:].rstrip("\t"))
    old_p = None if raw_old == "/dev/null" else raw_old.removeprefix("a/")
    return new_p if new_p is not None else old_p


def _step_hunk_rem(line: str, old_rem: int, new_rem: int) -> tuple[int, int]:
    if old_rem + new_rem == 0:
        return (int(m[2] or "1"), int(m[4] or "1")) if (m := HUNK_HEADER.match(line)) is not None else (0, 0)
    return (old_rem - int(line[:1] in {"-", " ", ""} and old_rem > 0),
            new_rem - int(line[:1] in {"+", " ", ""} and new_rem > 0))


def _split_plain_file_sections(diff: str) -> list[tuple[str | None, str]]:
    lines, sections, idx, old_rem, new_rem = diff.split("\n"), list[tuple[str | None, list[str]]](), 0, 0, 0
    while idx < len(lines):
        line = lines[idx]
        if (old_rem + new_rem == 0 and idx + 1 < len(lines)
                and line.startswith("--- ") and lines[idx + 1].startswith("+++ ")):
            sections.append((_plain_section_path(line, lines[idx + 1]), [line, lines[idx + 1]]))
            idx += 2
            continue
        old_rem, new_rem = _step_hunk_rem(line, old_rem, new_rem)
        if sections:
            sections[-1][1].append(line)
        idx += 1
    return [(sec_path, "\n".join(body)) for sec_path, body in sections]


def file_diff_for_path(diff: str, path: str) -> str:
    """Return only the diff section(s) belonging to *path* (preserving headerless single-file hunks)."""
    if blocks := list(iter_diff_blocks(diff)):
        return "".join(block for blk_path, block in blocks if blk_path == path)
    if sections := _split_plain_file_sections(diff):
        return "\n".join(body for sec_path, body in sections if sec_path == path)
    return diff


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
