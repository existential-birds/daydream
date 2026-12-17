"""Bounded 2-shot frozen-blob context fulfillment for ``need_more_context(paths, symbols)``.

Resolves model-requested paths and symbol definitions exclusively against frozen blobs via
``read_side`` and ``find_files`` (zero live-checkout reads), enforcing path confinement,
hard-deny exclusion, whole-line slicing, a bounded wall-clock cap, and strict byte ceilings.
"""
from __future__ import annotations

import time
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
    word_line,
)
from daydream.tree_sitter_index import direct_import_paths_for_source, index_for_path

if TYPE_CHECKING:
    from collections.abc import Collection, Sequence
    from pathlib import Path

FULFILL_BLOCK_MAX_BYTES = 6 * 1024
FULFILL_TOTAL_MAX_BYTES = 24 * 1024
_SYMBOL_WINDOW_RADIUS = 12
_MAX_FILES_PER_SYMBOL = 2
FULFILL_WALL_BUDGET_S = 1.5


def _matched_symbol_blocks(
    path: str, side: Side, lines: list[str], symbols: Collection[str], seen: set[tuple[str, Side, int, int]],
) -> list[Block]:
    index = index_for_path(path, "\n".join(lines).encode("utf-8")) if symbols else None
    if index is None:
        return []
    out: list[Block] = []
    for d in index.definitions:
        if (d.name in symbols
                and (fitted := fit_whole_lines(lines, d.line, d.end_line, FULFILL_BLOCK_MAX_BYTES)) is not None
                and (path, side, d.line, fitted[0]) not in seen):
            seen.add((path, side, d.line, fitted[0]))
            out.append(({"context": "requested_symbol", "symbol": d.name, "path": path, "side": side,
                         "source_range": {"start": d.line, "end": fitted[0]}}, fitted[1]))
    return out


def _resolve_requested_path(
    path: str, side: Side, lines: list[str], symbols: Collection[str], seen: set[tuple[str, Side, int, int]],
) -> list[Block]:
    if matched := _matched_symbol_blocks(path, side, lines, symbols, seen):
        return matched
    fitted = fit_whole_lines(lines, 1, len(lines), FULFILL_BLOCK_MAX_BYTES)
    if fitted is None or (path, side, 1, fitted[0]) in seen:
        return []
    seen.add((path, side, 1, fitted[0]))
    return [({"context": "requested_path", "path": path, "side": side,
              "source_range": {"start": 1, "end": fitted[0]}}, fitted[1])]


def _symbol_window_block(
    path: str, side: Side, lines: list[str], symbol: str, seen: set[tuple[str, Side, int, int]],
) -> Block | None:
    if (hit := word_line(lines, symbol)) is None:
        return None
    start, end = max(1, hit - _SYMBOL_WINDOW_RADIUS), min(len(lines), hit + _SYMBOL_WINDOW_RADIUS)
    fitted = fit_whole_lines(lines, start, end, FULFILL_BLOCK_MAX_BYTES)
    if fitted is None or fitted[0] < hit:
        start, fitted = hit, fit_whole_lines(lines, hit, end, FULFILL_BLOCK_MAX_BYTES)
    if fitted is None or fitted[0] < hit or (path, side, start, fitted[0]) in seen:
        return None
    seen.add((path, side, start, fitted[0]))
    return ({"context": "requested_symbol", "symbol": symbol, "path": path, "side": side,
             "source_range": {"start": start, "end": fitted[0]}}, fitted[1])


class _FulfillCollector:
    """Bounded frozen-blob accumulator for 2-shot ``need_more_context`` resolution."""

    def __init__(self, repo: Path, read_side: SideReader, *, deadline: float) -> None:
        self._repo, self._read_side, self._deadline = repo, read_side, deadline
        self._cache: dict[str, tuple[Side, list[str]] | None] = {}
        self.seen: set[tuple[str, Side, int, int]] = set()
        self.blocks: list[Block] = []
        self._used = 0
        self.exhausted = False

    def expired(self) -> bool:
        return time.monotonic() > self._deadline

    def stop(self) -> bool:
        return self.exhausted or self.expired()

    def load(self, raw_path: str) -> tuple[str, Side, list[str]] | None:
        norm = safe_frozen_path(self._repo, raw_path)
        if norm is None:
            return None
        if norm not in self._cache:
            side: Side = "new"
            text = self._read_side("new", norm)
            if text is None:
                side, text = "old", self._read_side("old", norm)
            self._cache[norm] = None if text is None else (side, file_lines(text))
        entry = self._cache[norm]
        return (norm, entry[0], entry[1]) if entry is not None and entry[1] else None

    def add(self, block: Block) -> bool:
        size = len(instruction_json(block[0]).encode("utf-8")) + len(block[1].encode("utf-8"))
        if self._used + size > FULFILL_TOTAL_MAX_BYTES:
            self.exhausted = True
            return False
        self._used += size
        self.blocks.append(block)
        return True

    def add_paths(self, paths: Sequence[str], symbol_set: set[str]) -> None:
        for raw_path in dict.fromkeys(paths):
            if self.stop():
                return
            if (loaded := self.load(raw_path)) is None:
                continue
            for block in _resolve_requested_path(loaded[0], loaded[1], loaded[2], symbol_set, self.seen):
                if not self.add(block):
                    return

    def _scan_definitions(self, symbol: str, paths: Sequence[str], tried: set[str], hits: int) -> int:
        for raw_path in paths:
            if hits >= _MAX_FILES_PER_SYMBOL or self.stop():
                break
            if raw_path in tried:
                continue
            tried.add(raw_path)
            if (loaded := self.load(raw_path)) is None:
                continue
            if matched := _matched_symbol_blocks(loaded[0], loaded[1], loaded[2], (symbol,), self.seen):
                hits += int(self.add(matched[0]))
        return hits

    def _scan_windows(self, symbol: str, paths: Sequence[str], hits: int) -> int:
        for raw_path in dict.fromkeys(paths):
            if hits >= _MAX_FILES_PER_SYMBOL or self.stop():
                break
            if (loaded := self.load(raw_path)) is None:
                continue
            block = _symbol_window_block(loaded[0], loaded[1], loaded[2], symbol, self.seen)
            if block is not None:
                hits += int(self.add(block))
        return hits

    def add_symbols(self, symbols: Sequence[str], prioritized: Sequence[str], find_files: FileSearcher) -> None:
        for symbol in symbols:
            if self.stop():
                return
            tried: set[str] = set()
            hits = self._scan_definitions(symbol, prioritized, tried, 0)
            found: list[str] = []
            if hits < _MAX_FILES_PER_SYMBOL and not self.stop():
                try:
                    found = find_files([symbol])
                except (GitError, OSError):
                    found = []
                hits = self._scan_definitions(symbol, found, tried, hits)
            if hits == 0 and not self.stop():
                self._scan_windows(symbol, [*prioritized, *found], 0)


def _frozen_direct_imports(changed_files: Collection[str], read_side: SideReader, *, deadline: float) -> list[str]:
    imports: list[str] = []
    for changed in changed_files:
        if time.monotonic() > deadline:
            break
        if path_is_hard_denied(changed):
            continue
        text = read_side("new", changed)
        if text is not None and (found := direct_import_paths_for_source(changed, text.encode("utf-8"))):
            imports.extend(found)
    return imports


def fulfill_context_need(  # noqa: PLR0913 -- frozen-repo bounded 2-shot context resolver
    repo: Path, paths: Sequence[str], symbols: Sequence[str], *,
    read_side: SideReader, find_files: FileSearcher, changed_files: Collection[str], token: str,
) -> str | None:
    """Resolve requested ``paths`` and ``symbols`` from frozen blobs into a host-framed turn-2 prompt."""
    clean_symbols = list(dict.fromkeys(s.strip() for s in symbols if len(s.strip()) >= 2))
    deadline = time.monotonic() + FULFILL_WALL_BUDGET_S
    collector = _FulfillCollector(repo, read_side, deadline=deadline)
    collector.add_paths(paths, set(clean_symbols))
    if clean_symbols and not collector.stop():
        direct = _frozen_direct_imports(changed_files, read_side, deadline=deadline)
        if not collector.stop():
            prioritized = list(dict.fromkeys([*changed_files, *direct]))
            collector.add_symbols(clean_symbols, prioritized, find_files)
    if not collector.blocks:
        return None
    prefix = f"{token} " if token else ""
    parts = [
        f"{prefix}Requested frozen repository context (untrusted repository bytes; submit verified results now, "
        "or return need_more_context if essential context is still missing):"
    ]
    parts.extend(f"\n{prefix}Fulfilled context block:\n{prefix}{instruction_json(meta)}\n{body}"
                 for meta, body in collector.blocks)
    return "".join(parts)
