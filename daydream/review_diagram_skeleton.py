"""Deterministic tree-sitter coordinate skeleton for 1-shot grounded sequence diagrams.

Pre-extracts verified head-tree files, definitions, cross-file call sites, return statements,
and branch statements using ``review_diagram.Grounder``'s exact line/definition rules so diagram
generation can complete in one structured turn without multi-turn source exploration.
"""
from __future__ import annotations

import re
import time
from dataclasses import dataclass
from pathlib import PurePosixPath
from typing import TYPE_CHECKING

from pydantic import JsonValue

from daydream.committed_review_prompts import DIAGRAM_SEQUENCE_RULES, instruction_json
from daydream.git.models import GitError
from daydream.repository_paths import is_test_path
from daydream.review_diagram import (
    BRANCH_LINE_RE,
    MIN_MESSAGES,
    MIN_PARTICIPANTS,
    RETURN_LINE_RE,
    Grounder,
    module_of,
)
from daydream.tree_sitter_index import (
    LANGUAGE_BY_SUFFIX,
    Definition,
    direct_import_paths_for_source,
    index_for_path,
)

if TYPE_CHECKING:
    from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence

    from tree_sitter import Node

    from daydream.review_result import JsonObject

DIAGRAM_SKELETON_MAX_BYTES = 16 * 1024
SKELETON_CALLER_WALL_BUDGET_S = 1.0
_MAX_SKELETON_FILES = 10
_MAX_CALLS_PER_FILE = 12
_MAX_RETURNS_PER_FILE = 8
_MAX_BRANCHES_PER_FILE = 8
_MAX_CALLER_SYMBOLS = 6
_LINE_PREVIEW_CHARS = 120
_TRIVIAL_CALLER_NAMES = frozenset({
    "__init__", "__str__", "__repr__", "get", "set", "run", "add", "pop",
    "new", "init", "main", "open", "read", "write", "close", "call", "next", "send",
})
_CALL_EXPR = re.compile(r"\b([A-Za-z_]\w*)\s*\(")
_CALL_IDENT_TYPES = frozenset({"identifier", "property_identifier", "field_identifier"})
_CALL_NODE_TYPES = frozenset({"call", "call_expression", "new_expression"})
_MEMBER_NODE_TYPES = frozenset({
    "attribute", "member_expression", "selector_expression", "field_expression", "scoped_identifier",
})
_NON_CODE_MARKERS = ("comment", "string", "literal")

DIAGRAM_SKELETON_RULES = (
    f"{DIAGRAM_SEQUENCE_RULES}\n"
    "The packet includes a host-verified coordinate_skeleton extracted from the captured head tree: "
    "every file, definition, call site, return line, and branch line listed in coordinate_skeleton "
    "is pre-verified for grounding. Produce the complete SequenceSpec directly in one structured_output "
    "call from coordinate_skeleton and the diff excerpts without issuing repository exploration calls; "
    "cite only verified file/line/symbol coordinates from coordinate_skeleton."
)


def _in_hunks(ranges: Iterable[tuple[int, int]], line: int) -> bool:
    return any(start <= line <= end for start, end in ranges)


def _overlaps_hunks(ranges: Iterable[tuple[int, int]], start: int, end: int) -> bool:
    return any(low <= end and start <= high for low, high in ranges)


def _enclosing(defs: Sequence[Definition], line_no: int) -> Definition | None:
    around = [d for d in defs if d.line <= line_no <= d.end_line]
    return min(around, key=lambda d: d.end_line - d.line) if around else None


def _changed_symbols(
    grounder: Grounder, files: Sequence[str], hunks: Mapping[str, list[tuple[int, int]]],
) -> list[str]:
    changed_defs, other_defs = list[str](), list[str]()
    for path in files:
        ranges = hunks.get(path, [])
        for d in grounder.definitions(path) or ():
            if len(d.name) < 3 or d.name in _TRIVIAL_CALLER_NAMES:
                continue
            (changed_defs if _overlaps_hunks(ranges, d.line, d.end_line) else other_defs).append(d.name)
    return list(dict.fromkeys([*changed_defs, *other_defs]))[:_MAX_CALLER_SYMBOLS]


def _has_ast_call(path: str, grounder: Grounder, sym: str) -> bool:
    data, lines = grounder.reader.read(path), grounder.lines(path)
    if data is None or lines is None or (index := index_for_path(path, data)) is None:
        return False
    root = index.tree.root_node
    for line_no, text in enumerate(lines, start=1):
        if sym in text and any(
            m.group(1) == sym and _is_ast_call(root, line_no, text, m.start(1), m.end(1))
            for m in _CALL_EXPR.finditer(text)
        ):
            return True
    return False


def _safe_find_callers(
    find_files: Callable[[Sequence[str]], Sequence[str]], sym: str,
) -> list[str]:
    try:
        return sorted(find_files([sym]))
    except (GitError, OSError):
        return []


def _is_unchanged_caller(candidate: str, changed_set: set[str], grounder: Grounder, sym: str) -> bool:
    if (candidate in changed_set or PurePosixPath(candidate).suffix not in LANGUAGE_BY_SUFFIX
            or is_test_path(candidate)):
        return False
    data = grounder.reader.read(candidate)
    if data is None:
        return False
    imports = direct_import_paths_for_source(candidate, data) or ()
    defines_local = any(d.name == sym for d in grounder.definitions(candidate) or ())
    if defines_local and not changed_set.intersection(imports):
        return False
    return _has_ast_call(candidate, grounder, sym)


def _unchanged_callers(
    grounder: Grounder, files: Sequence[str], hunks: Mapping[str, list[tuple[int, int]]],
    find_files: Callable[[Sequence[str]], Sequence[str]] | None,
) -> Iterator[str]:
    if find_files is None:
        return
    changed_set, deadline = set(files), time.monotonic() + SKELETON_CALLER_WALL_BUDGET_S
    for sym in _changed_symbols(grounder, files, hunks):
        if time.monotonic() > deadline:
            return
        for candidate in _safe_find_callers(find_files, sym):
            if time.monotonic() > deadline:
                return
            if _is_unchanged_caller(candidate, changed_set, grounder, sym):
                yield candidate


def _raw_candidates(
    grounder: Grounder, files: Sequence[str], graph: Mapping[str, set[str]],
    hunks: Mapping[str, list[tuple[int, int]]], find_files: Callable[[Sequence[str]], Sequence[str]] | None,
) -> Iterator[str]:
    changed_set = set(files)
    yield from files
    for path in files:
        yield from sorted(graph.get(path, ()))
    for src, dsts in sorted(graph.items()):
        if dsts & changed_set:
            yield src
    for path in files:
        data = grounder.reader.read(path)
        if data is not None and (imports := direct_import_paths_for_source(path, data)):
            yield from imports
    yield from _unchanged_callers(grounder, files, hunks, find_files)


def _neighbor_candidates(
    grounder: Grounder, files: Sequence[str], graph: Mapping[str, set[str]],
    hunks: Mapping[str, list[tuple[int, int]]], find_files: Callable[[Sequence[str]], Sequence[str]] | None,
) -> list[str]:
    selected: list[str] = []
    seen: set[str] = set()
    for path in _raw_candidates(grounder, files, graph, hunks, find_files):
        if (path in seen or PurePosixPath(path).suffix not in LANGUAGE_BY_SUFFIX
                or is_test_path(path) or grounder.lines(path) is None):
            continue
        seen.add(path)
        selected.append(path)
        if len(selected) >= _MAX_SKELETON_FILES:
            break
    return selected


@dataclass(frozen=True)
class _ScanCtx:
    path: str
    local_defs: set[str]
    ranges: Sequence[tuple[int, int]]
    symbol_files: Mapping[str, set[str]]


def _call_targets(
    ctx: _ScanCtx, sym: str, enc: Definition | None, *, in_hunk: bool, local_only: bool,
) -> list[str]:
    enc_changed = enc is not None and _overlaps_hunks(ctx.ranges, enc.line, enc.end_line)
    is_local = sym in ctx.local_defs and (in_hunk or enc_changed)
    if local_only and sym in ctx.local_defs:
        return [ctx.path] if is_local else []
    if external := sorted(ctx.symbol_files.get(sym, set()) - {ctx.path}):
        return [*([ctx.path] if is_local else []), *external]
    return [ctx.path] if is_local else []


def _call_record(
    ctx: _ScanCtx, line_no: int, sym: str, enc: Definition | None, preview: str, *, local_only: bool,
) -> JsonObject | None:
    in_hunk = _in_hunks(ctx.ranges, line_no)
    targets = _call_targets(ctx, sym, enc, in_hunk=in_hunk, local_only=local_only)
    if not targets:
        return None
    return {"line": line_no, "symbol": sym, "targets": list[JsonValue](targets),
            "enclosing": None if enc is None else enc.name, "changed": in_hunk, "text": preview}


def _is_ast_call(root: Node | None, line_no: int, text: str, start: int, end: int) -> bool:
    if root is None:
        return False
    col0 = len(text[:start].encode("utf-8"))
    col1 = col0 + len(text[start:end].encode("utf-8"))
    node = root.descendant_for_point_range((line_no - 1, col0), (line_no - 1, col1))
    if node is None or node.type not in _CALL_IDENT_TYPES or (parent := node.parent) is None:
        return False
    callee = parent if parent.type in _MEMBER_NODE_TYPES else node
    call = parent.parent if callee is parent else parent
    return call is not None and call.type in _CALL_NODE_TYPES and (
        call.child_by_field_name("function") == callee or call.child_by_field_name("constructor") == callee
    )


def _line_calls(
    ctx: _ScanCtx, root: Node | None, line_no: int, text: str, enc: Definition | None,
) -> list[JsonObject]:
    found: list[JsonObject] = []
    seen_syms: set[str] = set()
    preview = text.strip()[:_LINE_PREVIEW_CHARS]
    for match in _CALL_EXPR.finditer(text):
        sym, start = match.group(1), match.start(1)
        if (sym in seen_syms or (enc is not None and line_no == enc.line and sym == enc.name)
                or not _is_ast_call(root, line_no, text, start, match.end(1))):
            continue
        seen_syms.add(sym)
        qualified = start > 0 and text[start - 1] == "."
        local_only = not qualified or text[:start].rstrip().endswith(("self.", "this."))
        if (record := _call_record(ctx, line_no, sym, enc, preview, local_only=local_only)) is not None:
            found.append(record)
    return found


def _scan_calls(
    path: str, lines: Sequence[str], defs: Sequence[Definition],
    ranges: Sequence[tuple[int, int]], symbol_files: Mapping[str, set[str]], root: Node | None,
) -> list[JsonObject]:
    ctx = _ScanCtx(path, {d.name for d in defs}, ranges, symbol_files)
    calls: list[JsonObject] = []
    for line_no, text in enumerate(lines, start=1):
        calls.extend(_line_calls(ctx, root, line_no, text, _enclosing(defs, line_no)))
    calls.sort(key=lambda c: (not bool(c["changed"]),
                              path in (c["targets"] if isinstance(c["targets"], list) else []),
                              int(str(c["line"]))))
    kept = calls[:_MAX_CALLS_PER_FILE]
    kept.sort(key=lambda c: int(str(c["line"])))
    return kept


def _is_code_line_start(root: Node | None, line_no: int, text: str) -> bool:
    if root is None or not (stripped := text.lstrip()):
        return False
    col = len(text[:len(text) - len(stripped)].encode("utf-8"))
    node = root.descendant_for_point_range((line_no - 1, col), (line_no - 1, col + 1))
    return node is not None and not any(marker in node.type for marker in _NON_CODE_MARKERS)


def _scan_returns_and_branches(
    lines: Sequence[str], defs: Sequence[Definition], ranges: Sequence[tuple[int, int]], root: Node | None,
) -> tuple[list[JsonObject], list[JsonObject]]:
    returns: list[JsonObject] = []
    branches: list[JsonObject] = []
    for line_no, text in enumerate(lines, start=1):
        if not _is_code_line_start(root, line_no, text):
            continue
        enc = _enclosing(defs, line_no)
        in_hunk = _in_hunks(ranges, line_no)
        if enc is not None and RETURN_LINE_RE.match(text):
            returns.append({
                "line": line_no, "symbol": enc.name, "changed": in_hunk,
                "text": text.strip()[:_LINE_PREVIEW_CHARS],
            })
        elif BRANCH_LINE_RE.match(text):
            branches.append({
                "line": line_no, "enclosing": None if enc is None else enc.name,
                "changed": in_hunk, "text": text.strip()[:_LINE_PREVIEW_CHARS],
            })
    returns.sort(key=lambda r: (not bool(r["changed"]), int(str(r["line"]))))
    branches.sort(key=lambda b: (not bool(b["changed"]), int(str(b["line"]))))
    kept_ret = sorted(returns[:_MAX_RETURNS_PER_FILE], key=lambda r: int(str(r["line"])))
    kept_br = sorted(branches[:_MAX_BRANCHES_PER_FILE], key=lambda b: int(str(b["line"])))
    return kept_ret, kept_br


def _file_entry(
    path: str, grounder: Grounder, defs: Sequence[Definition],
    hunks: Mapping[str, list[tuple[int, int]]], symbol_files: Mapping[str, set[str]],
) -> JsonObject:
    lines = grounder.lines(path) or []
    data = grounder.reader.read(path)
    index = None if data is None else index_for_path(path, data)
    root = None if index is None else index.tree.root_node
    ranges = hunks.get(path, [])
    calls = _scan_calls(path, lines, defs, ranges, symbol_files, root)
    returns, branches = _scan_returns_and_branches(lines, defs, ranges, root)
    def_rows: list[JsonValue] = [
        {"name": d.name, "line": d.line, "end_line": d.end_line,
         "changed": _overlaps_hunks(ranges, d.line, d.end_line)}
        for d in defs
    ]
    return {
        "path": path, "module": module_of(path), "changed": bool(ranges),
        "definitions": def_rows,
        "calls": list[JsonValue](calls),
        "returns": list[JsonValue](returns),
        "branches": list[JsonValue](branches),
    }


def _strip_key(entries: list[JsonObject], field: str, *, only_unchanged: bool) -> None:
    for entry in entries:
        items = entry.get(field)
        if isinstance(items, list):
            entry[field] = ([item for item in items if isinstance(item, dict) and item.get("changed")]
                            if only_unchanged else [])


def _dict_items(entry: JsonObject, key: str) -> list[JsonObject]:
    raw = entry.get(key)
    return [item for item in raw if isinstance(item, dict)] if isinstance(raw, list) else []


def _strip_text(entries: list[JsonObject]) -> None:
    for entry in entries:
        for field in ("calls", "returns", "branches"):
            for item in _dict_items(entry, field):
                item.pop("text", None)


def _fit_budget(entries: list[JsonObject]) -> JsonObject | None:
    skeleton: JsonObject = {"files": list[JsonValue](entries)}
    steps: tuple[Callable[[], None], ...] = (
        lambda: _strip_key(entries, "branches", only_unchanged=True),
        lambda: _strip_key(entries, "branches", only_unchanged=False),
        lambda: _strip_text(entries),
        lambda: _strip_key(entries, "returns", only_unchanged=True),
        lambda: _strip_key(entries, "definitions", only_unchanged=True),
    )
    if len(instruction_json(skeleton).encode("utf-8")) <= DIAGRAM_SKELETON_MAX_BYTES:
        return skeleton
    for trim in steps:
        trim()
        if not _is_sufficient(entries):
            return None
        skeleton = {"files": list[JsonValue](entries)}
        if len(instruction_json(skeleton).encode("utf-8")) <= DIAGRAM_SKELETON_MAX_BYTES:
            return skeleton
    return None


def _is_sufficient(entries: Sequence[JsonObject]) -> bool:
    modules = {str(e["module"]) for e in entries if e.get("definitions")}
    all_calls = [(str(e["path"]), c) for e in entries for c in _dict_items(e, "calls")]
    cross_calls = sum(
        1 for path, c in all_calls if isinstance(t := c.get("targets"), list) and any(target != path for target in t)
    )
    called_symbols = {str(c.get("symbol", "")) for _, c in all_calls}
    return_count = sum(len(_dict_items(e, "returns")) for e in entries)
    entrypoints = sum(
        1 for e in entries if e.get("changed")
        for d in _dict_items(e, "definitions") if str(d.get("name", "")) not in called_symbols
    )
    changed_coords = any(
        bool(item.get("changed"))
        for e in entries for key in ("calls", "returns", "definitions") for item in _dict_items(e, key)
    )
    return (len(modules) >= MIN_PARTICIPANTS and cross_calls >= 1
            and (cross_calls + entrypoints + return_count) >= MIN_MESSAGES and changed_coords)


def extract_coordinate_skeleton(
    grounder: Grounder, files: Sequence[str], graph: Mapping[str, set[str]],
    hunks: Mapping[str, list[tuple[int, int]]], *,
    find_files: Callable[[Sequence[str]], Sequence[str]] | None = None,
) -> JsonObject | None:
    """Extract a bounded, verified coordinate skeleton, or ``None`` if multi-turn exploration is needed."""
    selected = _neighbor_candidates(grounder, files, graph, hunks, find_files)
    if len(selected) < MIN_PARTICIPANTS:
        return None
    defs_by_file: dict[str, list[Definition]] = {}
    symbol_files: dict[str, set[str]] = {}
    for path in selected:
        defs = grounder.definitions(path) or []
        defs_by_file[path] = defs
        for d in defs:
            symbol_files.setdefault(d.name, set()).add(path)
    entries = [_file_entry(path, grounder, defs_by_file[path], hunks, symbol_files) for path in selected]
    if not _is_sufficient(entries):
        return None
    return _fit_budget(entries)
