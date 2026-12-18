"""Enriched first-message target context for committed-review discovery and follow-up.

Supplies bounded, confined frozen-blob context for discovery/follow-up targets: head-side
enclosing definitions, pre-change ``side="old"`` definitions, enclosing class/struct signatures,
imports, direct callers, and matching test snippets, scaling per-target caps across the batch.
"""
from __future__ import annotations

import re
import time
from itertools import pairwise
from pathlib import Path
from typing import TYPE_CHECKING, Literal

from daydream import repository_paths as rp, tree_sitter_index as tsi
from daydream.committed_review_prompts import instruction_json
from daydream.diff_parser import diff_hunk_lines, diff_old_paths, file_diff_for_path
from daydream.git.models import GitError
from daydream.review_precompiled import confined_file, file_lines, fit_whole_lines, read_confined_utf8

if TYPE_CHECKING:
    from collections.abc import Callable, Collection, Iterable, Mapping, Sequence

    from daydream.committed_review_model import ReviewTarget
    from daydream.review_result import JsonObject
    from daydream.tree_sitter_index import Definition

SUPPLIED_TARGET_SINGLE_MAX_BYTES, SUPPLIED_CONTEXT_MESSAGE_MAX_BYTES = 24 * 1024, 32 * 1024
_OLD_DEF_MAX_BYTES, _MAX_INDEX_BLOB_BYTES, CALLER_SCAN_WALL_BUDGET_S = 4 * 1024, 256 * 1024, 1.5
_CONTAINER_HEADER_MAX_LINES, _CONTAINER_MAX_BYTES, _IMPORT_BLOCK_MAX_BYTES = 20, 2048, 2048
_CALLER_MAX_BLOCKS, _CALLER_BLOCK_MAX_BYTES, _CALLER_WINDOW_RADIUS, _DEF_WINDOW_RADIUS = 2, 2048, 8, 20
_TEST_SNIPPET_MAX_BYTES, _TEST_HEAD_LINES = 2560, 40
_TRIVIAL_SYMBOLS = frozenset({
    "__init__", "__str__", "__repr__", "__eq__", "__hash__", "__enter__", "__exit__",
    "__new__", "__call__", "constructor", "toString", "valueOf", "main", "init", "setup", "teardown",
})

type Block = tuple[JsonObject, str]
type Span = tuple[int, int]
type Slice = tuple[int, int, str]
type Side = Literal["old", "new"]
type SideReader = Callable[[Side, str], str | None]
type FileSearcher = Callable[[Sequence[str], float], list[str]]


def _block_key(file_path: str, meta: JsonObject, body: str) -> tuple[str, str]:
    ident = ([meta.get(k) for k in ("context", "path", "side", "source_range")]
             if "path" in meta else [meta.get("context"), body])
    return file_path, instruction_json(ident)


def _read_text(
    repo: Path, side: Side, path: str, read_side: SideReader | None, *,
    max_bytes: int | None = None, reject_oversize: bool = False,
) -> str | None:
    return read_side(side, path) if read_side is not None else (
        read_confined_utf8(repo, path, max_bytes=max_bytes, reject_oversize=reject_oversize) if side == "new" else None)


def _bounded_text(
    repo: Path, side: Side, path: str, read_side: SideReader | None, *, max_bytes: int = _MAX_INDEX_BLOB_BYTES,
) -> tuple[str, bytes] | None:
    text = _read_text(repo, side, path, read_side, max_bytes=max_bytes, reject_oversize=True)
    return None if text is None or len(text) > max_bytes or len(raw := text.encode()) > max_bytes else (text, raw)


def _non_trivial_symbols(names: Sequence[str], *, limit: int | None = None) -> list[str]:
    return [name for name in dict.fromkeys(names) if len(name) >= 3 and name not in _TRIVIAL_SYMBOLS][:limit]


def _deletion_new_defs(
    definitions: Sequence[Definition], deleted: Sequence[Span], old_all: Sequence[Definition],
    del_defs: Sequence[Definition], existing: Sequence[Definition], *,
    owners: tuple[Mapping[tuple[str, int, int], str], Mapping[tuple[str, int, int], str]] = ({}, {}),
) -> list[Definition]:
    matched = ([m for m, _ in tsi.match_counterpart_definitions(
        definitions, old_all, del_defs, {(d.name, d.line, d.end_line) for d in existing},
        candidate_owners=owners[0], source_owners=owners[1])] if old_all else [])
    old_names, old_all_names, covered = {d.name for d in del_defs}, {d.name for d in old_all}, [*existing, *matched]
    skip = {(d.line, d.end_line) for d in definitions
            if d.name not in old_names and any(d.line <= e.line and e.end_line <= d.end_line for e in covered)}
    skip.update((d.line, d.end_line) for d in covered)
    innermost: dict[Span, Definition] = {(d.line, d.end_line): d for d in matched}
    for after_line in dict.fromkeys(after for _, after in deleted):
        if enclosing := [d for d in definitions if d.line <= after_line and after_line + 1 <= d.end_line]:
            best = min(enclosing, key=lambda d: d.end_line - d.line)
            if (best.line, best.end_line) not in skip and (
                    not old_all or best.name in old_names or best.name not in old_all_names):
                innermost.setdefault((best.line, best.end_line), best)
    return list(innermost.values())


def _innermost_defs(definitions: list[Definition], spans: list[Span]) -> list[Definition]:
    innermost: dict[Span, Definition] = {}
    for low, high in spans:
        if enclosing := [d for d in definitions if d.line <= low and high <= d.end_line]:
            best = min(enclosing, key=lambda d: d.end_line - d.line)
            innermost[(best.line, best.end_line)] = best
    return list(innermost.values())


def _import_blocks(ranges: list[Span], lines: list[str]) -> list[Span]:
    merged: list[Span] = []
    for start, end in ranges:
        if merged and all(not line.strip() for line in lines[merged[-1][1]:start - 1]):
            merged[-1] = (merged[-1][0], end)
        else:
            merged.append((start, end))
    return merged


def _fit_blocks(blocks: Iterable[Block], max_bytes: int) -> list[Block]:
    kept: list[Block] = []
    for meta, body in blocks:
        cost = len(instruction_json(meta).encode()) + len(body.encode())
        if cost <= max_bytes:
            max_bytes -= cost
            kept.append((meta, body))
    return kept


def _make_import_blocks(
    target_id: str, path: str, ranges: list[Span], lines: list[str], *, side: Side = "new",
) -> list[Block]:
    out: list[Block] = []
    for start, end in _import_blocks(ranges, lines):
        meta: JsonObject = {"target_id": target_id, "context": "imports", "path": path, "side": side,
                            "source_range": {"start": start, "end": end}}
        body_cap = _IMPORT_BLOCK_MAX_BYTES - len(instruction_json(meta).encode())
        if (fitted := fit_whole_lines(lines, start, end, body_cap)) is not None:
            out.append(({**meta, "source_range": {"start": start, "end": fitted[0]}}, fitted[1]))
    return out


def _matches_fitted_prefix(body: str, skip_fitted: Collection[str]) -> bool:
    return any(nb == body or nb.startswith(f"{body}\n") for nb in skip_fitted)


def _window_around(lines: list[str], anchor: int, lo: int, hi: int, radius: int, max_bytes: int) -> Slice | None:
    start, end = max(lo, anchor - radius), min(hi, anchor + radius)
    if (fitted := fit_whole_lines(lines, start, end, max_bytes)) is not None and fitted[0] >= anchor:
        return start, fitted[0], fitted[1]
    fitted = fit_whole_lines(lines, anchor, end, max_bytes)
    return (anchor, fitted[0], fitted[1]) if fitted is not None and fitted[0] >= anchor else None


def _covered_by(spans: Sequence[Span], lo: int, hi: int) -> bool:
    return any(s_lo <= lo and hi <= s_hi for s_lo, s_hi in spans)


def _window_def_hits(lines: list[str], defn: Definition, hits: Sequence[int], max_bytes: int, meta: int) -> list[Slice]:
    if not hits:
        return []
    clusters = 1 + sum(b - a > _DEF_WINDOW_RADIUS for a, b in pairwise(hits))
    per_win, out, rem = max(256, (max_bytes // clusters) - meta), list[Slice](), max_bytes
    for ln in hits:
        lo = max(defn.line, out[-1][1] + 1) if out else defn.line
        if ln < lo:
            continue
        if (win := _window_around(lines, ln, lo, defn.end_line, _DEF_WINDOW_RADIUS, min(rem - meta, per_win))):
            out.append(win)
            rem -= len(win[2].encode()) + meta
    return out


def _fit_def_spans(lines: list[str], defn: Definition, max_bytes: int, meta: int, focus: Sequence[int]) -> list[Slice]:
    if (body_cap := max_bytes - meta) <= 0:
        return []
    hits = sorted({ln for ln in focus if defn.line <= ln <= defn.end_line})
    fitted = fit_whole_lines(lines, defn.line, defn.end_line, body_cap)
    if fitted is not None and (not hits or fitted[0] >= hits[-1]):
        return [(defn.line, fitted[0], fitted[1])]
    return _window_def_hits(lines, defn, hits, max_bytes, meta)


def _fitted_def_blocks(  # noqa: PLR0913 -- shared head/base fitted definition block builder
    target_id: str, path: str, lines: list[str], defs: Sequence[Definition], max_bytes: int, *,
    context: str = "enclosing_definition", side: Side = "new", focus_lines: Sequence[int] = (),
    skip_full: Collection[str] = (), skip_fitted: Collection[str] = (), covered: list[Span] | None = None,
) -> list[Block]:
    out, spans, rem = list[Block](), list[Span]() if covered is None else covered, max_bytes
    for d in sorted(defs, key=lambda item: (item.line, -item.end_line)):
        if rem <= 0 or _covered_by(spans, d.line, d.end_line) or "\n".join(lines[d.line - 1:d.end_line]) in skip_full:
            continue
        meta: JsonObject = {"target_id": target_id, "context": context, "path": path, "side": side,
                            "source_range": {"start": d.end_line, "end": d.end_line}}
        for start, end, body in _fit_def_spans(lines, d, rem, len(instruction_json(meta).encode()), focus_lines):
            if _covered_by(spans, start, end) or (
                    (start > d.line or end < d.end_line) and _matches_fitted_prefix(body, skip_fitted)):
                continue
            b_meta: JsonObject = {**meta, "source_range": {"start": start, "end": end}}
            out.append((b_meta, body))
            spans.append((start, end))
            rem -= len(instruction_json(b_meta).encode()) + len(body.encode())
    return out


def _load_old_index(
    repo: Path, target: ReviewTarget, diff: str, read_side: SideReader | None,
) -> tuple[str, tsi.FileAstIndex, list[str]] | None:
    old_paths = sorted(diff_old_paths(diff)) if read_side is not None else []
    old_path = old_paths[0] if old_paths else target.file
    if (read_side is None or Path(old_path).suffix not in tsi.LANGUAGE_BY_SUFFIX
            or not rp.git_observed_path_is_confined(repo, old_path)
            or (bounded := _bounded_text(repo, "old", old_path, read_side)) is None
            or (old_index := tsi.index_for_path(old_path, bounded[1])) is None):
        return None
    return old_path, old_index, file_lines(bounded[0])


def _old_side_blocks(  # noqa: PLR0913 -- gathers old-side definitions, containers, and imports in one pass
    target_id: str, old_loaded: tuple[str, tsi.FileAstIndex, list[str]] | None,
    del_defs: Sequence[Definition], new_defs: Sequence[Definition],
    new_bodies: tuple[Collection[str], Collection[str]], *,
    new_all: Sequence[Definition], new_owners: Mapping[tuple[str, int, int], str] = {},
    focus: tuple[Sequence[int], Sequence[int]], max_bytes: int,
) -> tuple[list[Definition], list[Block], list[Block], list[Block]]:
    if old_loaded is None:
        return [], [], [], []
    old_path, old_index, old_lines = old_loaded
    old_all, old_covered = old_index.decorated_definitions, list[Span]()
    named_pairs = tsi.match_counterpart_definitions(
        old_all, new_all, new_defs, {(d.name, d.line, d.end_line) for d in del_defs},
        candidate_owners=old_index.definition_owners, source_owners=new_owners)
    named_defs, (skip_full, skip_fitted), (old_del_focus, new_focus) = [od for od, _ in named_pairs], new_bodies, focus
    named_focus = [*old_del_focus, *(min(od.end_line, od.line + max(0, ln - nd.line))
                                     for od, nd in named_pairs for ln in new_focus if nd.line <= ln <= nd.end_line)]
    del_blocks = _fitted_def_blocks(target_id, old_path, old_lines, del_defs, max_bytes, context="old_definition",
                                    side="old", focus_lines=old_del_focus, covered=old_covered)
    used_old = sum(len(instruction_json(m).encode()) + len(b.encode()) for m, b in del_blocks)
    named_blocks = _fitted_def_blocks(
        target_id, old_path, old_lines, named_defs, max(0, max_bytes - used_old), context="old_definition",
        side="old", focus_lines=named_focus, skip_full=skip_full, skip_fitted=skip_fitted, covered=old_covered)
    old_defs = [*del_defs, *named_defs]
    old_containers = _container_signature_blocks(target_id, old_path, old_all, old_defs, old_lines, side="old")
    return old_defs, [*del_blocks, *named_blocks], old_containers, _make_import_blocks(
        target_id, old_path, old_index.import_ranges, old_lines, side="old")


def _container_signature_blocks(
    target_id: str, path: str, definitions: Sequence[Definition], inner_defs: Sequence[Definition],
    lines: list[str], *, side: Side = "new",
) -> list[Block]:
    seen, blocks = set[Span](), list[Block]()
    for inner in inner_defs:
        if (container := tsi.enclosing_container(definitions, inner)) is None:
            continue
        first_child = min((d.line for d in definitions if container.line < d.line <= container.end_line),
                          default=container.end_line + 1)
        sig_end = min(container.end_line, first_child - 1, container.line + _CONTAINER_HEADER_MAX_LINES - 1)
        if sig_end < container.line:
            continue
        meta: JsonObject = {"target_id": target_id, "context": "enclosing_container", "path": path, "side": side,
                            "source_range": {"start": container.line, "end": sig_end}}
        body_cap = _CONTAINER_MAX_BYTES - len(instruction_json(meta).encode())
        fitted = None if body_cap <= 0 else fit_whole_lines(lines, container.line, sig_end, body_cap)
        if fitted is None or (container.line, fitted[0]) in seen:
            continue
        seen.add((container.line, fitted[0]))
        blocks.append(({**meta, "source_range": {"start": container.line, "end": fitted[0]}}, fitted[1]))
    return blocks


def _slice_around_line(defs: Sequence[Definition], lines: list[str], line_no: int, max_bytes: int) -> Slice | None:
    if enclosing := [d for d in defs if d.line <= line_no <= d.end_line]:
        defn = min(enclosing, key=lambda d: d.end_line - d.line)
        if (fitted := fit_whole_lines(lines, defn.line, defn.end_line, max_bytes)) is not None and fitted[0] >= line_no:
            return defn.line, fitted[0], fitted[1]
    return _window_around(lines, line_no, 1, len(lines), _CALLER_WINDOW_RADIUS, max_bytes)


def _caller_for_file(
    repo: Path, target_id: str, norm: str, sym: str, read_side: SideReader | None, *, deadline: float,
) -> Block | None:
    if time.monotonic() > deadline or (bounded := _bounded_text(repo, "new", norm, read_side)) is None:
        return None
    if time.monotonic() > deadline or not (lines := file_lines(bounded[0])):
        return None
    index = tsi.index_for_path(norm, bounded[1])
    hit = None if index is None else tsi.first_call_line(index.tree.root_node, lines, sym)
    sliced = None if hit is None or index is None else _slice_around_line(
        index.decorated_definitions, lines, hit, _CALLER_BLOCK_MAX_BYTES)
    return None if sliced is None else (
        {"target_id": target_id, "context": "direct_caller", "path": norm, "side": "new",
         "source_range": {"start": sliced[0], "end": sliced[1]}}, sliced[2])


def _symbol_callers(repo: Path, path: str, matches: Sequence[str], deadline: float) -> Iterable[str]:
    seen: set[str] = {path}
    for rel in matches:
        if time.monotonic() > deadline:
            return
        if (Path(rel).suffix in tsi.LANGUAGE_BY_SUFFIX and rel not in seen
                and rp.git_observed_path_is_confined(repo, rel)
                and not rp.path_is_hard_denied(rel) and not rp.is_test_path(rel)):
            seen.add(rel)
            yield rel


def _caller_candidates(
    repo: Path, path: str, symbols: Sequence[str], find_files: FileSearcher, deadline: float,
) -> Iterable[tuple[str, str]]:
    for sym in symbols:
        if (rem_s := deadline - time.monotonic()) <= 0.0:
            return
        try:
            yield from ((norm, sym) for norm in _symbol_callers(repo, path, find_files([sym], rem_s), deadline))
        except (GitError, OSError):
            continue


def _caller_blocks(  # noqa: PLR0913 -- bounded batch caller scan
    repo: Path, target_id: str, path: str, modified_names: Sequence[str],
    read_side: SideReader | None, find_files: FileSearcher | None, *, deadline: float,
) -> list[Block]:
    if find_files is None or rp.is_test_path(path) or time.monotonic() > deadline:
        return []
    blocks, syms = dict[str, Block](), _non_trivial_symbols(modified_names, limit=4)
    for norm, sym in _caller_candidates(repo, path, syms, find_files, deadline):
        if len(blocks) >= _CALLER_MAX_BLOCKS or time.monotonic() > deadline:
            break
        if norm not in blocks and (block := _caller_for_file(
                repo, target_id, norm, sym, read_side, deadline=deadline)) is not None:
            blocks[norm] = block
    return list(blocks.values())


def _find_matching_test(
    repo: Path, path: str, changed_files: Collection[str], read_side: SideReader | None,
) -> tuple[str, str | None] | None:
    for c in rp.conventional_test_paths(path):
        if c in changed_files or rp.path_is_hard_denied(c) or not rp.git_observed_path_is_confined(repo, c):
            continue
        if read_side is not None:
            if (text := read_side("new", c)) is not None:
                return c, text
        elif confined_file(repo, c) is not None:
            return c, None
    return None


def _is_test_def(defn: Definition) -> bool:
    low = defn.name.lower()
    return low.startswith(("test", "it_", "should_")) or low.endswith("_test")


def _fallback_test_def(defs: Sequence[Definition]) -> Definition:
    leaves = [d for d in defs if not any(o is not d and d.line <= o.line and o.end_line <= d.end_line for o in defs)]
    return next((d for d in leaves if _is_test_def(d)), None) or next((d for d in defs if _is_test_def(d)), defs[0])


def _choose_test_span(lines: list[str], defs: Sequence[Definition], symbols: Sequence[str]) -> Span:
    if not defs:
        return 1, min(len(lines), _TEST_HEAD_LINES)
    if symbols:
        joined = "|".join(re.escape(sym) for sym in symbols)
        body_pat = re.compile(rf"(?<!\w)(?:{joined})(?!\w)")
        matched = [d for d in defs if body_pat.search("\n".join(lines[d.line - 1:d.end_line])) is not None]
        if not matched:
            name_pat = re.compile(rf"(?:^|test_?|_)(?:{joined})(?:$|_|test)", re.IGNORECASE)
            matched = [d for d in defs if name_pat.search(d.name) is not None]
        if matched:
            chosen = min(matched, key=lambda d: (d.end_line - d.line, d.line))
            return chosen.line, chosen.end_line
    chosen = _fallback_test_def(defs)
    return chosen.line, chosen.end_line


def _matching_test_blocks(
    repo: Path, target_id: str, path: str, changed_files: Collection[str],
    modified_names: Sequence[str], read_side: SideReader | None,
) -> list[Block]:
    if (found := _find_matching_test(repo, path, changed_files, read_side)) is None:
        return []
    test, preloaded = found
    blocks: list[Block] = [({"target_id": target_id, "context": "matching_test_path"}, test)]
    text = preloaded if preloaded is not None else _read_text(
        repo, "new", test, read_side, max_bytes=_MAX_INDEX_BLOB_BYTES, reject_oversize=True)
    if (text is None or len(text) > _MAX_INDEX_BLOB_BYTES
            or len(raw := text.encode("utf-8")) > _MAX_INDEX_BLOB_BYTES or not (lines := file_lines(text))):
        return blocks
    defs = () if (idx := tsi.index_for_path(test, raw)) is None else idx.decorated_definitions
    start, end = _choose_test_span(lines, defs, _non_trivial_symbols(modified_names))
    if (fitted := fit_whole_lines(lines, start, end, _TEST_SNIPPET_MAX_BYTES)) is not None:
        blocks.append(({"target_id": target_id, "context": "matching_test_snippet", "path": test, "side": "new",
                        "source_range": {"start": start, "end": fitted[0]}}, fitted[1]))
    return blocks


def _target_blocks(  # noqa: PLR0913 -- orchestrates head/base/caller/test blocks for one target
    repo: Path, target: ReviewTarget, diff: str, changed_files: Collection[str], *,
    per_target: int, caller_deadline: float, read_side: SideReader | None, find_files: FileSearcher | None,
) -> list[Block]:
    path, def_cap, target_diff = target.file, per_target // 2, file_diff_for_path(diff, target.file)
    deleted, new_spans = diff_hunk_lines(target_diff)
    bounded = _bounded_text(repo, "new", path, read_side) if Path(path).suffix in tsi.LANGUAGE_BY_SUFFIX else None
    index = None if bounded is None else tsi.index_for_path(path, bounded[1])
    lines = [] if bounded is None else file_lines(bounded[0])
    new_defs, new_owners = (index.decorated_definitions, index.definition_owners) if index is not None else ([], {})
    inner_defs = _innermost_defs(new_defs, new_spans)
    old_loaded = _load_old_index(repo, target, target_diff, read_side) if (deleted or inner_defs) else None
    old_all, old_owners = ((old_loaded[1].decorated_definitions, old_loaded[1].definition_owners)
                           if old_loaded else ((), {}))
    del_defs = _innermost_defs(list(old_all), [(ln, ln) for ln, _ in deleted]) if old_all else []
    inner_defs.extend(_deletion_new_defs(new_defs, deleted, old_all, del_defs, inner_defs,
                                         owners=(new_owners, old_owners)))
    new_focus = [*(lo for lo, _ in new_spans), *(after + 1 for _, after in deleted), *(a for _, a in deleted if a > 0)]
    new_blocks = _fitted_def_blocks(target.target_id, path, lines, inner_defs, def_cap, focus_lines=new_focus)
    new_full = {"\n".join(lines[d.line - 1:d.end_line]) for d in inner_defs}
    old_defs, old_blocks, old_containers, old_imports = _old_side_blocks(
        target.target_id, old_loaded, del_defs, inner_defs, (new_full, {body for _, body in new_blocks}),
        new_all=new_defs, new_owners=new_owners, focus=([old_ln for old_ln, _ in deleted], new_focus),
        max_bytes=min(def_cap, _OLD_DEF_MAX_BYTES))
    if index is None and not (old_blocks or old_containers or old_imports):
        return []
    new_containers = _container_signature_blocks(target.target_id, path, new_defs, inner_defs, lines)
    containers = [*new_containers, *(b for b in old_containers if b[1] not in {x[1] for x in new_containers})]
    new_imports = _make_import_blocks(target.target_id, path, index.import_ranges if index is not None else [], lines)
    imports = [*new_imports, *(b for b in old_imports if b[1] not in {x[1] for x in new_imports})]
    modified_names = [*(d.name for d in inner_defs), *(d.name for d in old_defs)]
    return [*new_blocks, *old_blocks, *containers, *imports,
            *_caller_blocks(repo, target.target_id, path, modified_names, read_side, find_files,
                            deadline=caller_deadline),
            *_matching_test_blocks(repo, target.target_id, path, changed_files, modified_names, read_side)]


def supplied_target_context(
    repo: Path, targets: Sequence[tuple[ReviewTarget, str]], changed_files: Collection[str], *,
    read_side: SideReader | None = None, find_files: FileSearcher | None = None,
    caller_deadline: float | None = None,
) -> list[Block]:
    """Bounded context for ``(target, diff)`` pairs in target order, scaling per-target cap across the batch."""
    if not targets:
        return []
    per_target = min(SUPPLIED_TARGET_SINGLE_MAX_BYTES, max(1, SUPPLIED_CONTEXT_MESSAGE_MAX_BYTES // len(targets)))
    batch_deadline = time.monotonic() + CALLER_SCAN_WALL_BUDGET_S if caller_deadline is None else caller_deadline
    kept_all, held, remaining = list[Block](), set[tuple[str, str]](), SUPPLIED_CONTEXT_MESSAGE_MAX_BYTES
    for idx, (target, diff) in enumerate(targets):
        if remaining <= 0:
            break
        now, cap = time.monotonic(), min(per_target, remaining)
        share_s = max(0.0, batch_deadline - now) / (len(targets) - idx)
        raw = _target_blocks(repo, target, diff, changed_files, per_target=cap,
                             caller_deadline=min(batch_deadline, now + share_s),
                             read_side=read_side, find_files=find_files)
        kept = _fit_blocks([(m, b) for m, b in raw if _block_key(target.file, m, b) not in held], cap)
        held.update(_block_key(target.file, m, b) for m, b in kept)
        remaining -= sum(len(instruction_json(m).encode()) + len(b.encode()) for m, b in kept)
        kept_all.extend(kept)
    return kept_all
