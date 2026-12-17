"""Enriched first-message target context for committed-review discovery and follow-up.

Supplies bounded, confined frozen-blob context for discovery/follow-up targets: head-side
enclosing definitions, pre-change ``side="old"`` definitions, enclosing class/struct signatures,
imports, direct callers, and matching test snippets, scaling per-target caps across the batch.
"""
from __future__ import annotations

import codecs
import re
import time
from pathlib import Path, PurePosixPath
from typing import TYPE_CHECKING, Literal

from daydream.committed_review_prompts import instruction_json
from daydream.diff_parser import diff_hunk_lines, diff_old_paths
from daydream.git.models import GitError
from daydream.repository_paths import (
    git_observed_path_is_confined,
    is_test_path,
    path_is_hard_denied,
    strip_dot_slash,
    valid_repository_file_path,
)
from daydream.review_precompiled import file_lines
from daydream.tree_sitter_index import LANGUAGE_BY_SUFFIX, Definition, first_call_line, index_for_path

if TYPE_CHECKING:
    from collections.abc import Callable, Collection, Iterable, Sequence

    from daydream.committed_review_model import ReviewTarget
    from daydream.review_result import JsonObject

SUPPLIED_TARGET_CONTEXT_MAX_BYTES = 8 * 1024
SUPPLIED_TARGET_SINGLE_MAX_BYTES = 24 * 1024
SUPPLIED_CONTEXT_MESSAGE_MAX_BYTES = 32 * 1024

_CONTAINER_HEADER_MAX_LINES, _CONTAINER_MAX_BYTES = 20, 2048
_CALLER_MAX_BLOCKS, _CALLER_BLOCK_MAX_BYTES, _CALLER_WINDOW_RADIUS = 2, 2048, 8
CALLER_SCAN_WALL_BUDGET_S = 1.5
_TEST_SNIPPET_MAX_BYTES, _TEST_HEAD_LINES = 2560, 40
_TRIVIAL_SYMBOLS = frozenset({
    "__init__", "__str__", "__repr__", "__eq__", "__hash__", "__enter__", "__exit__",
    "__new__", "__call__", "constructor", "toString", "valueOf", "main", "init", "setup", "teardown",
})

type Block = tuple[JsonObject, str]
type Span = tuple[int, int]
type Side = Literal["old", "new"]
type SideReader = Callable[[Side, str], str | None]
type FileSearcher = Callable[[Sequence[str]], list[str]]


def _confined_file(repo: Path, rel_path: str) -> Path | None:
    full = repo / rel_path
    try:
        confined = git_observed_path_is_confined(repo, rel_path) and not full.is_symlink() and full.is_file()
    except OSError:
        return None
    return full if confined else None


def read_confined_utf8(repo: Path, rel_path: str, *, max_bytes: int | None = None) -> str | None:
    """Read a confined regular UTF-8 file (optionally prefix-bounded); reject symlinks, escapes, and binaries."""
    full = _confined_file(repo, rel_path)
    try:
        if full is None:
            return None
        with full.open("rb") as handle:
            raw = handle.read() if max_bytes is None else handle.read(max_bytes + 1)
        truncated = max_bytes is not None and len(raw) > max_bytes
        return None if b"\x00" in raw else codecs.getincrementaldecoder("utf-8")().decode(
            raw[:max_bytes] if truncated else raw, final=not truncated)
    except (OSError, UnicodeDecodeError):
        return None


def _read_text(repo: Path, side: Side, path: str, read_side: SideReader | None) -> str | None:
    if read_side is not None:
        return read_side(side, path)
    return read_confined_utf8(repo, path) if side == "new" else None


def _non_trivial_symbols(names: Sequence[str], *, limit: int | None = None) -> list[str]:
    filtered = [name for name in dict.fromkeys(names) if len(name) >= 3 and name not in _TRIVIAL_SYMBOLS]
    return filtered if limit is None else filtered[:limit]


def fit_whole_lines(lines: list[str], start: int, end: int, max_bytes: int) -> tuple[int, str] | None:
    """Fit the longest whole-line prefix of ``start..end`` (1-based inclusive) within ``max_bytes``."""
    lo, hi = max(1, start), min(len(lines), end)
    if lo > hi or max_bytes <= 0:
        return None
    fitted, acc = lo - 1, 0
    for line_no in range(lo, hi + 1):
        line_bytes = len(lines[line_no - 1].encode("utf-8")) + (1 if line_no > lo else 0)
        if acc + line_bytes > max_bytes:
            break
        acc += line_bytes
        fitted = line_no
    if fitted < lo:
        return None
    return fitted, "\n".join(lines[lo - 1:fitted])


def word_line(lines: list[str], symbol: str, *,
              skip_ranges: Sequence[Span] = (), allow_skipped: bool = True) -> int | None:
    """Return the first 1-based line containing *symbol* as a whole word (preferring lines outside *skip_ranges*)."""
    pattern = re.compile(rf"(?<!\w){re.escape(symbol)}(?!\w)")
    fallback: int | None = None
    for idx, line in enumerate(lines, start=1):
        if symbol in line and pattern.search(line):
            if not any(lo <= idx <= hi for lo, hi in skip_ranges):
                return idx
            fallback = idx if fallback is None else fallback
    return fallback if allow_skipped else None


def safe_frozen_path(repo: Path, raw_path: str) -> str | None:
    """Validate and confine a non-hard-denied repository path."""
    norm = strip_dot_slash(raw_path)
    if (not valid_repository_file_path(norm) or path_is_hard_denied(norm)
            or not git_observed_path_is_confined(repo, norm)):
        return None
    return norm


def conventional_test_paths(file_path: str) -> tuple[str, ...]:
    """Generate conventional test-file counterpart paths for a changed source file."""
    posix = PurePosixPath(file_path)
    suffix, stem = posix.suffix.lower(), posix.stem
    parent = "" if str(posix.parent) == "." else f"{posix.parent}/"
    if suffix == ".py" and not stem.startswith("test_") and not stem.endswith("_test"):
        nested = [f"tests/{parent.split('/', 1)[1]}test_{stem}.py"] if parent.count("/") > 1 else []
        candidates = [f"tests/test_{stem}.py", f"{parent}test_{stem}.py", f"{parent}tests/test_{stem}.py", *nested]
    elif suffix in {".ts", ".tsx", ".js", ".jsx"} and not stem.endswith((".test", ".spec")):
        candidates = [f"{parent}{stem}.test{suffix}", f"{parent}{stem}.spec{suffix}",
                      f"{parent}__tests__/{stem}.test{suffix}"]
    elif suffix in {".go", ".rs"} and not stem.endswith("_test"):
        candidates = [f"{parent}{stem}_test.go"] if suffix == ".go" else [f"tests/{stem}_test.rs", f"tests/{stem}.rs"]
    else:
        return ()
    return tuple(dict.fromkeys(candidates))


def _deletion_new_defs(
    definitions: Sequence[Definition], anchors: Sequence[int], old_names: Collection[str],
    existing: Sequence[Definition],
) -> list[Definition]:
    skip = {(d.line, d.end_line) for d in definitions
            if d.name not in old_names and any(d.line <= e.line and e.end_line <= d.end_line for e in existing)}
    skip.update((d.line, d.end_line) for d in existing)
    innermost: dict[Span, Definition] = {}
    for anchor in anchors:
        enclosing = [d for d in definitions if d.line <= anchor and (
            anchor + 1 <= d.end_line or (anchor <= d.end_line and d.name in old_names))]
        if enclosing and ((best := min(enclosing, key=lambda d: d.end_line - d.line)).line, best.end_line) not in skip:
            innermost[(best.line, best.end_line)] = best
    return list(innermost.values())


def _leaf_overlapping(definitions: list[Definition], low: int, high: int) -> list[Definition]:
    overlapping = [d for d in definitions if d.line <= high and d.end_line >= low]
    return [d for d in overlapping
            if not any(o is not d and d.line <= o.line and o.end_line <= d.end_line for o in overlapping)]


def _innermost_defs(definitions: list[Definition], spans: list[Span]) -> list[Definition]:
    innermost: dict[Span, Definition] = {}
    for low, high in spans:
        if enclosing := [d for d in definitions if d.line <= low and high <= d.end_line]:
            best = min(enclosing, key=lambda d: d.end_line - d.line)
            innermost[(best.line, best.end_line)] = best
        elif low < high:
            for defn in _leaf_overlapping(definitions, low, high):
                innermost[(defn.line, defn.end_line)] = defn
    return list(innermost.values())


def _import_blocks(ranges: list[Span], lines: list[str]) -> list[Span]:
    merged: list[Span] = []
    for start, end in ranges:
        if merged and all(not line.strip() for line in lines[merged[-1][1]:start - 1]):
            merged[-1] = (merged[-1][0], end)
        else:
            merged.append((start, end))
    return merged


def _budget_prefix(blocks: Iterable[Block], max_bytes: int) -> list[Block]:
    kept: list[Block] = []
    for meta, body in blocks:
        max_bytes -= len(instruction_json(meta).encode()) + len(body.encode())
        if max_bytes < 0:
            break
        kept.append((meta, body))
    return kept


def _make_import_blocks(
    target_id: str, path: str, ranges: list[Span], lines: list[str], *, side: Side = "new",
) -> list[Block]:
    return [({"target_id": target_id, "context": "imports", "path": path, "side": side,
              "source_range": {"start": start, "end": end}}, "\n".join(lines[start - 1:end]))
            for start, end in _import_blocks(ranges, lines)]


def _fitted_def_blocks(  # noqa: PLR0913 -- shared head/base fitted definition block builder
    target_id: str, path: str, lines: list[str], defs: Sequence[Definition], max_bytes: int, *,
    context: str = "enclosing_definition", side: Side = "new", skip_bodies: Collection[str] = (),
) -> list[Block]:
    out: list[Block] = []
    for d in defs:
        meta: JsonObject = {"target_id": target_id, "context": context, "path": path, "side": side,
                            "source_range": {"start": d.line, "end": d.end_line}}
        body_cap = max_bytes - len(instruction_json(meta).encode())
        if (body_cap > 0 and (fitted := fit_whole_lines(lines, d.line, d.end_line, body_cap)) is not None
                and fitted[1] not in skip_bodies):
            out.append(({**meta, "source_range": {"start": d.line, "end": fitted[0]}}, fitted[1]))
    return out


def _old_side_context(  # noqa: PLR0913 -- gathers old-side definitions, containers, and imports in one pass
    repo: Path, target: ReviewTarget, diff: str, deleted_old: Sequence[int],
    new_defs: Sequence[Definition], new_bodies: Collection[str], *,
    max_bytes: int, read_side: SideReader | None,
) -> tuple[list[Definition], list[Block], list[Block], list[Block]]:
    if read_side is None or (not deleted_old and not new_defs):
        return [], [], [], []
    old_paths = sorted(diff_old_paths(diff))
    old_path = old_paths[0] if old_paths else target.file
    if Path(old_path).suffix not in LANGUAGE_BY_SUFFIX or not git_observed_path_is_confined(repo, old_path):
        return [], [], [], []
    old_text = read_side("old", old_path)
    old_index = None if old_text is None else index_for_path(old_path, old_text.encode())
    if old_text is None or old_index is None:
        return [], [], [], []
    old_lines = file_lines(old_text)
    del_defs = _innermost_defs(old_index.definitions, [(ln, ln) for ln in deleted_old])
    seen_spans, wanted = {(d.line, d.end_line) for d in del_defs}, {d.name for d in new_defs}
    named_defs = [d for d in old_index.definitions if d.name in wanted and (d.line, d.end_line) not in seen_spans]
    old_blocks = [
        *_fitted_def_blocks(target.target_id, old_path, old_lines, del_defs, max_bytes,
                            context="old_definition", side="old"),
        *_fitted_def_blocks(target.target_id, old_path, old_lines, named_defs, max_bytes,
                            context="old_definition", side="old", skip_bodies=new_bodies),
    ]
    old_defs = [*del_defs, *named_defs]
    old_containers = _container_signature_blocks(
        target.target_id, old_path, old_index.definitions, old_defs, old_lines, side="old")
    return old_defs, old_blocks, old_containers, _make_import_blocks(
        target.target_id, old_path, old_index.import_ranges, old_lines, side="old")


def _container_signature_blocks(
    target_id: str, path: str, definitions: Sequence[Definition], inner_defs: Sequence[Definition],
    lines: list[str], *, side: Side = "new",
) -> list[Block]:
    seen, blocks = set[Span](), list[Block]()
    for inner in inner_defs:
        outers = [d for d in definitions if d.line < inner.line and d.end_line >= inner.end_line]
        if not outers:
            continue
        container = min(outers, key=lambda d: d.end_line - d.line)
        first_child = min((d.line for d in definitions if container.line < d.line <= container.end_line),
                          default=container.end_line + 1)
        sig_end = min(container.end_line, first_child - 1, container.line + _CONTAINER_HEADER_MAX_LINES - 1)
        if sig_end < container.line:
            continue
        fitted = fit_whole_lines(lines, container.line, sig_end, _CONTAINER_MAX_BYTES)
        if fitted is None or (container.line, fitted[0]) in seen:
            continue
        seen.add((container.line, fitted[0]))
        blocks.append(({"target_id": target_id, "context": "enclosing_container", "path": path, "side": side,
                        "source_range": {"start": container.line, "end": fitted[0]}}, fitted[1]))
    return blocks


def _slice_around_line(
    definitions: Sequence[Definition], lines: list[str], line_no: int, max_bytes: int,
) -> tuple[int, int, str] | None:
    if enclosing := [d for d in definitions if d.line <= line_no <= d.end_line]:
        defn = min(enclosing, key=lambda d: d.end_line - d.line)
        fitted = fit_whole_lines(lines, defn.line, defn.end_line, max_bytes)
        if fitted is not None and fitted[0] >= line_no:
            return defn.line, fitted[0], fitted[1]
    start, end = max(1, line_no - _CALLER_WINDOW_RADIUS), min(len(lines), line_no + _CALLER_WINDOW_RADIUS)
    fitted = fit_whole_lines(lines, start, end, max_bytes)
    if fitted is not None and fitted[0] >= line_no:
        return start, fitted[0], fitted[1]
    fitted = fit_whole_lines(lines, line_no, end, max_bytes)
    return (line_no, fitted[0], fitted[1]) if fitted is not None and fitted[0] >= line_no else None


def _caller_for_file(
    repo: Path, target_id: str, norm: str, sym: str, read_side: SideReader | None,
) -> Block | None:
    text = _read_text(repo, "new", norm, read_side)
    if text is None or not (lines := file_lines(text)):
        return None
    index = index_for_path(norm, text.encode("utf-8"))
    hit = None if index is None else first_call_line(index.tree.root_node, lines, sym)
    sliced = None if hit is None or index is None else _slice_around_line(
        index.definitions, lines, hit, _CALLER_BLOCK_MAX_BYTES)
    return None if sliced is None else (
        {"target_id": target_id, "context": "direct_caller", "path": norm, "side": "new",
         "source_range": {"start": sliced[0], "end": sliced[1]}}, sliced[2])


def _symbol_callers(repo: Path, path: str, matches: Sequence[str], deadline: float) -> Iterable[str]:
    seen: set[str] = {path}
    for rel in matches:
        if time.monotonic() > deadline:
            return
        if (Path(rel).suffix in LANGUAGE_BY_SUFFIX and (norm := safe_frozen_path(repo, rel))
                and norm not in seen and not is_test_path(norm)):
            seen.add(norm)
            yield norm


def _caller_candidates(
    repo: Path, path: str, symbols: Sequence[str], find_files: FileSearcher, deadline: float,
) -> Iterable[tuple[str, str]]:
    for sym in symbols:
        if time.monotonic() > deadline:
            return
        try:
            matches = find_files([sym])
        except (GitError, OSError):
            continue
        yield from ((norm, sym) for norm in _symbol_callers(repo, path, matches, deadline))


def _caller_blocks(  # noqa: PLR0913 -- bounded batch caller scan
    repo: Path, target_id: str, path: str, modified_names: Sequence[str],
    read_side: SideReader | None, find_files: FileSearcher | None, *, deadline: float,
) -> list[Block]:
    if find_files is None or is_test_path(path) or time.monotonic() > deadline:
        return []
    symbols, blocks = _non_trivial_symbols(modified_names, limit=4), dict[str, Block]()
    for norm, sym in _caller_candidates(repo, path, symbols, find_files, deadline):
        if len(blocks) >= _CALLER_MAX_BLOCKS or time.monotonic() > deadline:
            break
        if norm not in blocks and (block := _caller_for_file(repo, target_id, norm, sym, read_side)) is not None:
            blocks[norm] = block
    return list(blocks.values())


def _probe_test_candidate(repo: Path, candidate: str, read_side: SideReader | None) -> tuple[str, str | None] | None:
    if path_is_hard_denied(candidate) or read_side is None:
        return (candidate, None) if _confined_file(repo, candidate) is not None else None
    text = read_side("new", candidate)
    return None if text is None else (candidate, text)


def _find_matching_test(
    repo: Path, path: str, changed_files: Collection[str], read_side: SideReader | None,
) -> tuple[str, str | None] | None:
    for candidate in conventional_test_paths(path):
        if (candidate not in changed_files and git_observed_path_is_confined(repo, candidate)
                and (hit := _probe_test_candidate(repo, candidate, read_side)) is not None):
            return hit
    return None


def _matching_test_blocks(
    repo: Path, target_id: str, path: str, changed_files: Collection[str],
    modified_names: Sequence[str], read_side: SideReader | None,
) -> list[Block]:
    if (found := _find_matching_test(repo, path, changed_files, read_side)) is None:
        return []
    test, preloaded = found
    blocks: list[Block] = [({"target_id": target_id, "context": "matching_test_path"}, test)]
    if path_is_hard_denied(test):
        return blocks
    text = preloaded if preloaded is not None else _read_text(repo, "new", test, read_side)
    if text is None or not (lines := file_lines(text)):
        return blocks
    idx = index_for_path(test, text.encode("utf-8"))
    symbols = _non_trivial_symbols(modified_names)
    start, end = 1, min(len(lines), _TEST_HEAD_LINES)
    if idx is not None and idx.definitions:
        chosen = next((d for d in idx.definitions
                       if any(sym in "\n".join(lines[d.line - 1:d.end_line]) for sym in symbols)), idx.definitions[0])
        start, end = chosen.line, chosen.end_line
    if (fitted := fit_whole_lines(lines, start, end, _TEST_SNIPPET_MAX_BYTES)) is not None:
        blocks.append(({"target_id": target_id, "context": "matching_test_snippet", "path": test, "side": "new",
                        "source_range": {"start": start, "end": fitted[0]}}, fitted[1]))
    return blocks


def _target_blocks(  # noqa: PLR0913 -- orchestrates head/base/caller/test blocks for one target
    repo: Path, target: ReviewTarget, diff: str, changed_files: Collection[str], *,
    per_target: int, caller_deadline: float, read_side: SideReader | None, find_files: FileSearcher | None,
) -> list[Block]:
    path, def_cap = target.file, per_target // 2
    deleted_old, new_spans, delete_anchors = diff_hunk_lines(diff)
    text = _read_text(repo, "new", path, read_side) if Path(path).suffix in LANGUAGE_BY_SUFFIX else None
    index = None if text is None else index_for_path(path, text.encode("utf-8"))
    lines = [] if text is None else file_lines(text)
    inner_defs = _innermost_defs(index.definitions, new_spans) if index is not None else []
    new_blocks = _fitted_def_blocks(target.target_id, path, lines, inner_defs, def_cap) if inner_defs else []
    old_cap = min(def_cap, SUPPLIED_TARGET_CONTEXT_MAX_BYTES // 2)
    old_defs, old_blocks, old_containers, old_imports = _old_side_context(
        repo, target, diff, deleted_old, inner_defs, {body for _, body in new_blocks},
        max_bytes=old_cap, read_side=read_side)
    extra = _deletion_new_defs(
        index.definitions if index is not None else (), delete_anchors, {d.name for d in old_defs}, inner_defs)
    inner_defs.extend(extra)
    new_blocks.extend(_fitted_def_blocks(target.target_id, path, lines, extra, def_cap))
    if index is None and not (old_blocks or old_containers or old_imports):
        return []
    containers = (_container_signature_blocks(target.target_id, path, index.definitions, inner_defs, lines)
                  if index is not None else []) or old_containers
    imports = (_make_import_blocks(target.target_id, path, index.import_ranges, lines)
               if index is not None else old_imports)
    modified_names = [*(d.name for d in inner_defs), *(d.name for d in old_defs)]
    return [
        *new_blocks, *old_blocks, *containers, *imports,
        *_caller_blocks(repo, target.target_id, path, modified_names, read_side, find_files, deadline=caller_deadline),
        *_matching_test_blocks(repo, target.target_id, path, changed_files, modified_names, read_side),
    ]


def supplied_target_context(
    repo: Path, targets: Sequence[tuple[ReviewTarget, str]], changed_files: Collection[str], *,
    read_side: SideReader | None = None, find_files: FileSearcher | None = None,
) -> list[Block]:
    """Bounded context for ``(target, diff)`` pairs in target order, scaling per-target cap across the batch."""
    if not targets:
        return []
    per_target = min(SUPPLIED_TARGET_SINGLE_MAX_BYTES, max(1, SUPPLIED_CONTEXT_MESSAGE_MAX_BYTES // len(targets)))
    caller_deadline = time.monotonic() + CALLER_SCAN_WALL_BUDGET_S

    def key(target_id: str, meta: JsonObject) -> tuple[str, str]:
        return target_id, instruction_json([meta.get(k) for k in ("context", "path", "side", "source_range")])

    def blocks() -> Iterable[Block]:
        held: set[tuple[str, str]] = set()
        for target, diff in targets:
            raw = _target_blocks(repo, target, diff, changed_files, per_target=per_target,
                                 caller_deadline=caller_deadline, read_side=read_side, find_files=find_files)
            fresh = [(meta, body) for meta, body in raw if key(target.target_id, meta) not in held]
            kept = _budget_prefix(fresh, per_target)
            held.update(key(target.target_id, meta) for meta, _ in kept)
            yield from kept

    return _budget_prefix(blocks(), SUPPLIED_CONTEXT_MESSAGE_MAX_BYTES)
