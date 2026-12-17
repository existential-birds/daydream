"""Bounded 2-shot frozen-blob context fulfillment for ``need_more_context(paths, symbols)``.

Resolves model-requested paths and symbol definitions exclusively against frozen blobs via
``read_side`` and ``find_files`` (zero live-checkout reads), enforcing path confinement,
hard-deny exclusion, whole-line slicing, a bounded wall-clock cap, and strict byte ceilings.
"""
from __future__ import annotations

import re
import time
from pathlib import PurePosixPath
from typing import TYPE_CHECKING

from daydream.committed_review_prompts import instruction_json
from daydream.git.models import GitError
from daydream.repository_paths import path_is_hard_denied
from daydream.review_precompiled import file_lines
from daydream.target_context import (
    Block,
    FileSearcher,
    Side,
    SideReader,
    fit_whole_lines,
    safe_frozen_path,
)
from daydream.tree_sitter_index import direct_import_paths_for_source, index_for_path, is_in_ast_non_code

if TYPE_CHECKING:
    from collections.abc import Collection, Sequence
    from pathlib import Path

    from tree_sitter import Node

    from daydream.review_result import JsonObject

FULFILL_BLOCK_MAX_BYTES = 6 * 1024
FULFILL_TOTAL_MAX_BYTES = 24 * 1024
_MAX_INDEX_BLOB_BYTES = 256 * 1024
_SYMBOL_WINDOW_RADIUS = 12
_MAX_FILES_PER_SYMBOL = 2
FULFILL_WALL_BUDGET_S = 1.5


class _Covered:
    pass


_COVERED = _Covered()
_STRIP_LITERALS = re.compile(r'"(?:\\.|[^"\\])*"|\'(?:\\.|[^\'\\])*\'|//.*|#.*')
_IMPORT_LINE = re.compile(
    r"^\s*(?:"
    r"import(?:\s|\{|\()|"
    r"from\s+\S+\s+import\b|"
    r"(?:pub(?:\([^)]*\))?\s+)?use\s+[\w:.\\{]|"
    r"using\s+[\w:.]|"
    r"#\s*include\b|"
    r"(?:(?:const|let|var)\s+[^=]+=\s*)?require(?:_relative)?\s*[\(\"']"
    r")"
)
_C_PREPROCESSOR_SUFFIXES = frozenset({".c", ".cc", ".cpp", ".cxx", ".h", ".hh", ".hpp", ".hxx"})
_NON_CODE_HASH = re.compile(r'"(?:\\.|[^"\\])*"|\'(?:\\.|[^\'\\])*\'|`(?:\\.|[^`\\])*`|/\*.*?\*/|/\*.*|//.*|#.*')
_NON_CODE_C = re.compile(r'"(?:\\.|[^"\\])*"|\'(?:\\.|[^\'\\])*\'|/\*.*?\*/|/\*.*|//.*')


def _strip_non_code(line: str, *, in_block: bool, c_preproc: bool) -> tuple[str, bool]:
    if in_block:
        if (close := line.find("*/")) < 0:
            return "", True
        line, in_block = line[close + 2:], False
    opened = False

    def _replace(match: re.Match[str]) -> str:
        nonlocal opened
        token = match.group(0)
        if token.startswith("/*") and (len(token) < 4 or not token.endswith("*/")):
            opened = True
        return ""

    pattern = _NON_CODE_C if c_preproc else _NON_CODE_HASH
    return pattern.sub(_replace, line), opened


def _has_code_word(line: str, idx: int, pattern: re.Pattern[str], root: Node | None, code: str) -> bool:
    if root is not None:
        return any(not is_in_ast_non_code(root, idx, line, m.start(), m.end()) for m in pattern.finditer(line))
    return pattern.search(code) is not None


def _symbol_line(
    lines: list[str], symbol: str, *, path: str, root: Node | None, skip_ranges: Sequence[tuple[int, int]],
    allow_non_code: bool,
) -> int | None:
    pattern = re.compile(rf"(?<!\w){re.escape(symbol)}(?!\w)")
    c_preproc = PurePosixPath(path).suffix.lower() in _C_PREPROCESSOR_SUFFIXES
    fallback: int | None = None
    in_block = False
    for idx, line in enumerate(lines, start=1):
        code, in_block = ("", False) if root is not None else _strip_non_code(
            line, in_block=in_block, c_preproc=c_preproc)
        if symbol not in line or not pattern.search(line):
            continue
        if not any(lo <= idx <= hi for lo, hi in skip_ranges) and _has_code_word(line, idx, pattern, root, code):
            return idx
        fallback = idx if fallback is None else fallback
    return fallback if allow_non_code else None


def _delim_delta(line: str) -> int:
    clean = _STRIP_LITERALS.sub("", line)
    return (clean.count("(") - clean.count(")")) + (clean.count("{") - clean.count("}"))


def _import_span_end(lines: Sequence[str], idx: int) -> int:
    line = lines[idx]
    depth = _delim_delta(line)
    end = idx
    while end + 1 < len(lines) and (depth > 0 or line.rstrip().endswith("\\")):
        end += 1
        line = lines[end]
        depth += _delim_delta(line)
    return end if depth <= 0 else idx


def _heuristic_import_ranges(lines: Sequence[str]) -> list[tuple[int, int]]:
    ranges: list[tuple[int, int]] = []
    idx, total = 0, len(lines)
    while idx < total:
        if not _IMPORT_LINE.match(lines[idx]):
            idx += 1
            continue
        end = _import_span_end(lines, idx)
        ranges.append((idx + 1, end + 1))
        idx = end + 1
    return ranges


def _matched_symbol_blocks(
    path: str, side: Side, lines: list[str], symbols: Collection[str], seen: Collection[tuple[str, Side, int, int]],
) -> list[Block]:
    raw = "\n".join(lines).encode("utf-8") if symbols else b""
    index = index_for_path(path, raw) if raw and len(raw) <= _MAX_INDEX_BLOB_BYTES else None
    if index is None:
        return []
    out, emitted = list[Block](), set[tuple[str, Side, int, int]]()
    for d in index.definitions:
        if (d.name in symbols
                and (fitted := fit_whole_lines(lines, d.line, d.end_line, FULFILL_BLOCK_MAX_BYTES)) is not None):
            span = (path, side, d.line, fitted[0])
            if span not in seen and span not in emitted:
                emitted.add(span)
                out.append(({"context": "requested_symbol", "symbol": d.name, "path": path, "side": side,
                             "source_range": {"start": d.line, "end": fitted[0]}}, fitted[1]))
    return out


def _resolve_requested_path(
    path: str, side: Side, lines: list[str], symbols: Collection[str], seen: Collection[tuple[str, Side, int, int]],
) -> list[Block]:
    if matched := _matched_symbol_blocks(path, side, lines, symbols, seen):
        return matched
    fitted = fit_whole_lines(lines, 1, len(lines), FULFILL_BLOCK_MAX_BYTES)
    if fitted is None or (path, side, 1, fitted[0]) in seen:
        return []
    return [({"context": "requested_path", "path": path, "side": side,
              "source_range": {"start": 1, "end": fitted[0]}}, fitted[1])]


def _symbol_window_block(
    path: str, side: Side, lines: list[str], symbol: str, seen: Collection[tuple[str, Side, int, int]],
    *, allow_non_code: bool = True,
) -> Block | _Covered | None:
    raw = "\n".join(lines).encode("utf-8")
    index = index_for_path(path, raw) if len(raw) <= _MAX_INDEX_BLOB_BYTES else None
    skip = index.import_ranges if index is not None else _heuristic_import_ranges(lines)
    root = None if index is None else index.tree.root_node
    if (hit := _symbol_line(lines, symbol, path=path, root=root, skip_ranges=skip,
                            allow_non_code=allow_non_code)) is None:
        return None
    if any(p == path and s == side and lo <= hit <= hi for p, s, lo, hi in seen):
        return _COVERED
    start, end = max(1, hit - _SYMBOL_WINDOW_RADIUS), min(len(lines), hit + _SYMBOL_WINDOW_RADIUS)
    fitted = fit_whole_lines(lines, start, end, FULFILL_BLOCK_MAX_BYTES)
    if fitted is None or fitted[0] < hit:
        start, fitted = hit, fit_whole_lines(lines, hit, end, FULFILL_BLOCK_MAX_BYTES)
    if fitted is None or fitted[0] < hit:
        return None
    if (path, side, start, fitted[0]) in seen:
        return _COVERED
    return ({"context": "requested_symbol", "symbol": symbol, "path": path, "side": side,
             "source_range": {"start": start, "end": fitted[0]}}, fitted[1])


def _block_span(meta: JsonObject) -> tuple[str, Side, int, int] | None:
    path, side, span = meta.get("path"), meta.get("side"), meta.get("source_range")
    if (isinstance(path, str) and side in {"old", "new"} and isinstance(span, dict)
            and isinstance(start := span.get("start"), int) and isinstance(end := span.get("end"), int)):
        return path, ("old" if side == "old" else "new"), start, end
    return None


def _safe_find(find_files: FileSearcher, symbol: str) -> list[str]:
    try:
        return list(find_files([symbol]))
    except (GitError, OSError):
        return []


class _FulfillCollector:
    """Bounded frozen-blob accumulator for 2-shot ``need_more_context`` resolution."""

    def __init__(self, repo: Path, read_side: SideReader, *, deadline: float, prefix: str) -> None:
        self._repo, self._read_side, self._deadline, self._prefix = repo, read_side, deadline, prefix
        self.header = (
            f"{prefix}Requested frozen repository context (untrusted repository bytes; submit verified results now, "
            "or return need_more_context if essential context is still missing):"
        )
        self._cache: dict[tuple[str, Side], list[str] | None] = {}
        self._requested_paths: list[str] = []
        self.seen: set[tuple[str, Side, int, int]] = set()
        self._resolved_symbols: dict[str, set[str]] = {}
        self.chunks: list[str] = []
        self._used = len(self.header.encode("utf-8"))
        self.exhausted = False

    def expired(self) -> bool:
        return time.monotonic() > self._deadline

    def stop(self) -> bool:
        return self.exhausted or self.expired()

    def load_side(self, raw_path: str, side: Side) -> tuple[str, Side, list[str]] | None:
        if self.expired() or (norm := safe_frozen_path(self._repo, raw_path)) is None:
            return None
        key = (norm, side)
        if key not in self._cache:
            text = self._read_side(side, norm)
            self._cache[key] = None if text is None or self.expired() else file_lines(text)
        lines = self._cache[key]
        return (norm, side, lines) if lines else None

    def load(self, raw_path: str, *, side: Side | None = None) -> tuple[str, Side, list[str]] | None:
        if side is not None:
            return self.load_side(raw_path, side)
        return self.load_side(raw_path, "new") or self.load_side(raw_path, "old")

    def add(self, block: Block) -> bool:
        meta, body = block
        span = _block_span(meta)
        if span is not None and span in self.seen:
            return True
        chunk = f"\n{self._prefix}Fulfilled context block:\n{self._prefix}{instruction_json(meta)}\n{body}"
        size = len(chunk.encode("utf-8"))
        if self._used + size > FULFILL_TOTAL_MAX_BYTES:
            self.exhausted = True
            return False
        self._used += size
        self.chunks.append(chunk)
        if span is not None:
            self.seen.add(span)
        if (meta.get("context") == "requested_symbol" and isinstance(sym := meta.get("symbol"), str)
                and isinstance(path := meta.get("path"), str)):
            self._resolved_symbols.setdefault(sym, set()).add(path)
        return True

    def _add_all(self, blocks: Sequence[Block]) -> bool:
        added = False
        for block in blocks:
            if not self.add(block):
                break
            added = True
        return added

    def add_paths(self, paths: Sequence[str], symbol_set: set[str]) -> None:
        seen_paths: set[str] = set()
        for raw_path in dict.fromkeys(paths):
            if self.stop():
                return
            if (loaded := self.load(raw_path)) is None or loaded[0] in seen_paths:
                continue
            seen_paths.add(loaded[0])
            self._requested_paths.append(loaded[0])
            self._add_all(_resolve_requested_path(loaded[0], loaded[1], loaded[2], symbol_set, self.seen))

    def _scan_definitions(
        self, symbol: str, paths: Sequence[str], tried: set[str], hits: int, *, side: Side | None = None,
    ) -> int:
        for raw_path in paths:
            if hits >= _MAX_FILES_PER_SYMBOL or self.stop():
                break
            if (loaded := self.load(raw_path, side=side)) is None or loaded[0] in tried:
                continue
            tried.add(loaded[0])
            if matched := _matched_symbol_blocks(loaded[0], loaded[1], loaded[2], (symbol,), self.seen):
                hits += int(self._add_all(matched))
        return hits

    def _scan_windows(  # noqa: PLR0913 -- bounded single-pass window scanner with side selection
        self, symbol: str, paths: Sequence[str], hits: int, *, limit: int, picked: set[str],
        allow_non_code: bool = True, side: Side | None = None,
    ) -> int:
        for raw_path in dict.fromkeys(paths):
            if hits >= limit or self.stop():
                break
            if (loaded := self.load(raw_path, side=side)) is None or loaded[0] in picked:
                continue
            res = _symbol_window_block(
                loaded[0], loaded[1], loaded[2], symbol, self.seen, allow_non_code=allow_non_code)
            if isinstance(res, _Covered) or (res is not None and self.add(res)):
                picked.add(loaded[0])
                hits += 1
        return hits

    def _fill_fallback_pass(
        self, symbol: str, buckets: Sequence[Sequence[str]], picked: set[str], *,
        allow_non_code: bool, side: Side | None = None,
    ) -> int:
        hits = 0
        for bucket in buckets:
            if hits >= _MAX_FILES_PER_SYMBOL or self.stop():
                return hits
            hits = self._scan_windows(
                symbol, bucket, hits, limit=hits + 1, picked=picked, allow_non_code=allow_non_code, side=side)
        for bucket in buckets:
            if hits >= _MAX_FILES_PER_SYMBOL or self.stop():
                return hits
            hits = self._scan_windows(
                symbol, bucket, hits, limit=_MAX_FILES_PER_SYMBOL, picked=picked, allow_non_code=allow_non_code,
                side=side)
        return hits

    def _fallback_windows(
        self, symbol: str, changed: Sequence[str], direct_only: Sequence[str], found: Sequence[str],
        prioritized_set: set[str], *, old_paths: Sequence[str] = (),
    ) -> None:
        unseen_found = [p for p in dict.fromkeys(found) if p not in prioritized_set]
        buckets = (changed, unseen_found, direct_only)
        fallback_old = old_paths or list(dict.fromkeys([*changed, *self._requested_paths]))
        picked_new, picked_old = set[str](), set[str]()
        hits = self._fill_fallback_pass(symbol, buckets, picked_new, allow_non_code=False)
        if hits == 0 and not self.stop():
            hits = self._fill_fallback_pass(symbol, (fallback_old,), picked_old, allow_non_code=False, side="old")
        if hits == 0 and not self.stop():
            hits = self._fill_fallback_pass(symbol, buckets, picked_new, allow_non_code=True)
        if hits == 0 and not self.stop():
            self._fill_fallback_pass(symbol, (fallback_old,), picked_old, allow_non_code=True, side="old")

    def _add_one_symbol(
        self, symbol: str, changed: Sequence[str], direct_only: Sequence[str], *,
        old_paths: Sequence[str], find_files: FileSearcher,
    ) -> None:
        prioritized = [*changed, *direct_only]
        resolved = self._resolved_symbols.get(symbol, set())
        tried, hits = set(resolved), len(resolved)
        hits = self._scan_definitions(symbol, prioritized, tried, hits)
        found = _safe_find(find_files, symbol) if hits < _MAX_FILES_PER_SYMBOL and not self.stop() else []
        if found:
            hits = self._scan_definitions(symbol, found, tried, hits)
        if hits == 0 and not self.stop():
            hits = self._scan_definitions(symbol, old_paths, set(), hits, side="old")
        if hits == 0 and not self.stop():
            self._fallback_windows(symbol, changed, direct_only, found, set(prioritized), old_paths=old_paths)

    def add_symbols(
        self, symbols: Sequence[str], changed: Sequence[str], direct: Sequence[str], find_files: FileSearcher, *,
        old_files: Sequence[str] = (),
    ) -> None:
        changed_set = set(changed)
        direct_only = [p for p in dict.fromkeys(direct) if p not in changed_set]
        old_paths = list(dict.fromkeys([*changed, *old_files, *self._requested_paths]))
        for symbol in symbols:
            if self.stop():
                return
            self._add_one_symbol(symbol, changed, direct_only, old_paths=old_paths, find_files=find_files)


def _frozen_direct_imports(changed_files: Sequence[str], read_side: SideReader, *, deadline: float) -> list[str]:
    imports: list[str] = []
    for changed in changed_files:
        if time.monotonic() > deadline:
            break
        if path_is_hard_denied(changed):
            continue
        text = read_side("new", changed)
        if text is None or time.monotonic() > deadline:
            continue
        raw = text.encode("utf-8")
        if len(raw) <= _MAX_INDEX_BLOB_BYTES and (found := direct_import_paths_for_source(changed, raw)):
            imports.extend(found)
    return imports


def fulfill_context_need(  # noqa: PLR0913 -- frozen-repo bounded 2-shot context resolver
    repo: Path, paths: Sequence[str], symbols: Sequence[str], *,
    read_side: SideReader, find_files: FileSearcher, changed_files: Collection[str], token: str,
    old_files: Collection[str] = (),
) -> str | None:
    """Resolve requested ``paths`` and ``symbols`` from frozen blobs into a host-framed turn-2 prompt."""
    clean_symbols = list(dict.fromkeys(s.strip() for s in symbols if len(s.strip()) >= 2))
    ordered_changed = sorted(changed_files)
    deadline = time.monotonic() + FULFILL_WALL_BUDGET_S
    collector = _FulfillCollector(repo, read_side, deadline=deadline, prefix=f"{token} " if token else "")
    collector.add_paths(paths, set(clean_symbols))
    if clean_symbols and not collector.stop():
        direct = _frozen_direct_imports(ordered_changed, read_side, deadline=deadline)
        if not collector.stop():
            collector.add_symbols(clean_symbols, ordered_changed, direct, find_files, old_files=sorted(old_files))
    return None if not collector.chunks else collector.header + "".join(collector.chunks)
