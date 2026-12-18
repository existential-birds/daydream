"""Deterministic tree-sitter coordinate skeleton for 1-shot grounded sequence diagrams.

Pre-extracts verified head-tree files, definitions, cross-file call sites, return statements,
and branch statements using ``review_diagram.Grounder``'s exact line/definition rules so diagram
generation can complete in one structured turn without multi-turn source exploration.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import PurePosixPath
from typing import TYPE_CHECKING

from pydantic import JsonValue

from daydream import clock
from daydream.committed_review_prompts import DIAGRAM_SEQUENCE_RULES, instruction_json
from daydream.git.models import GitError
from daydream.repository_paths import is_test_path, path_is_hard_denied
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
    CallSite,
    Definition,
    call_sites,
    direct_import_paths_for_source,
    first_call_line,
    index_for_path,
)

if TYPE_CHECKING:
    from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence

    from tree_sitter import Node

    from daydream.review_result import JsonObject

DIAGRAM_SKELETON_MAX_BYTES = 16 * 1024
SKELETON_CALLER_WALL_BUDGET_S = 1.0
_MAX_INDEX_BLOB_BYTES = 256 * 1024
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
_NON_CODE_MARKERS = ("comment", "string", "literal")
_MEMBER_QUAL_FIELDS: dict[str, tuple[str, str]] = {
    "attribute": ("attribute", "object"), "member_expression": ("property", "object"),
    "selector_expression": ("field", "operand"), "field_expression": ("field", "value"),
    "scoped_identifier": ("name", "path"),
}
_SELF_QUALIFIERS = frozenset({"self", "this", "cls", "Self", "super"})
_BUILTIN_CALLS = frozenset({
    "len", "str", "int", "float", "bool", "bytes", "list", "dict", "set", "frozenset", "tuple",
    "range", "enumerate", "zip", "min", "max", "sum", "any", "all", "sorted", "reversed", "abs",
    "isinstance", "issubclass", "hasattr", "getattr", "setattr", "type", "repr", "print", "super",
    "make", "append", "cap", "copy", "delete", "new", "panic", "recover",
    "Error", "String", "Number", "Boolean", "Array", "Object", "Promise", "Some", "None", "Ok", "Err",
})

DIAGRAM_SKELETON_RULES = (
    f"{DIAGRAM_SEQUENCE_RULES}\n"
    "The packet includes a host-verified coordinate_skeleton extracted from the captured head tree: "
    "every file, definition, call site (including outbound external-receiver calls marked external=true), "
    "return line, and branch line listed in coordinate_skeleton is pre-verified for grounding. Produce "
    "the complete SequenceSpec directly in one structured_output call from coordinate_skeleton and the "
    "diff excerpts without issuing repository exploration calls; cite only verified file/line/symbol "
    "coordinates from coordinate_skeleton."
)


def _in_hunks(ranges: Iterable[tuple[int, int]], line: int) -> bool:
    return any(start <= line <= end for start, end in ranges)


def _overlaps_hunks(ranges: Iterable[tuple[int, int]], start: int, end: int) -> bool:
    return any(low <= end and start <= high for low, high in ranges)


def _enclosing(defs: Sequence[Definition], line_no: int) -> Definition | None:
    around = [d for d in defs if d.line <= line_no <= d.end_line]
    return min(around, key=lambda d: d.end_line - d.line) if around else None


def _bounded_bytes(grounder: Grounder, path: str) -> bytes | None:
    data = grounder.reader.read(path)
    return None if data is None or len(data) > _MAX_INDEX_BLOB_BYTES else data


def _bounded_defs(grounder: Grounder, path: str) -> list[Definition]:
    return [] if _bounded_bytes(grounder, path) is None else (grounder.definitions(path) or [])


def _changed_symbols(
    grounder: Grounder, files: Sequence[str], hunks: Mapping[str, list[tuple[int, int]]],
) -> list[tuple[str, frozenset[str]]]:
    changed_defs, other_defs, sym_files = list[str](), list[str](), dict[str, set[str]]()
    for path in files:
        ranges = hunks.get(path, [])
        for d in _bounded_defs(grounder, path):
            if len(d.name) < 3 or d.name in _TRIVIAL_CALLER_NAMES:
                continue
            sym_files.setdefault(d.name, set()).add(path)
            (changed_defs if _overlaps_hunks(ranges, d.line, d.end_line) else other_defs).append(d.name)
    ordered = list(dict.fromkeys([*changed_defs, *other_defs]))[:_MAX_CALLER_SYMBOLS]
    return [(sym, frozenset(sym_files[sym])) for sym in ordered]


def _has_ast_call(path: str, grounder: Grounder, sym: str) -> bool:
    if (data := _bounded_bytes(grounder, path)) is None or (index := index_for_path(path, data)) is None:
        return False
    lines = grounder.lines(path)
    return lines is not None and first_call_line(index.tree.root_node, lines, sym) is not None


def _safe_find_callers(
    find_files: Callable[[Sequence[str]], Sequence[str]], sym: str,
) -> list[str]:
    try:
        return sorted(find_files([sym]))
    except (GitError, OSError):
        return []


def _is_unchanged_caller(
    candidate: str, changed_set: set[str], grounder: Grounder, sym: str, def_files: frozenset[str],
) -> bool:
    if (candidate in changed_set or path_is_hard_denied(candidate)
            or PurePosixPath(candidate).suffix not in LANGUAGE_BY_SUFFIX or is_test_path(candidate)):
        return False
    if (data := _bounded_bytes(grounder, candidate)) is None:
        return False
    imports = direct_import_paths_for_source(candidate, data)
    if not imports or not def_files.intersection(imports):
        return False
    return _has_ast_call(candidate, grounder, sym)


def _caller_deadline(caller_deadline: float | None) -> float:
    default = clock.monotonic() + SKELETON_CALLER_WALL_BUDGET_S
    return default if caller_deadline is None else min(default, caller_deadline)


def _unchanged_callers(
    grounder: Grounder, files: Sequence[str], hunks: Mapping[str, list[tuple[int, int]]],
    find_files: Callable[[Sequence[str]], Sequence[str]] | None, caller_deadline: float | None,
) -> Iterator[str]:
    if find_files is None:
        return
    changed_set, deadline = set(files), _caller_deadline(caller_deadline)
    for sym, def_files in _changed_symbols(grounder, files, hunks):
        if clock.monotonic() >= deadline:
            return
        for candidate in _safe_find_callers(find_files, sym):
            if clock.monotonic() >= deadline:
                return
            if _is_unchanged_caller(candidate, changed_set, grounder, sym, def_files):
                yield candidate


def _raw_candidates(
    grounder: Grounder, files: Sequence[str], graph: Mapping[str, set[str]],
    hunks: Mapping[str, list[tuple[int, int]]], find_files: Callable[[Sequence[str]], Sequence[str]] | None,
    caller_deadline: float | None,
) -> Iterator[str]:
    changed_set = set(files)
    yield from files
    for path in files:
        yield from sorted(graph.get(path, ()))
    for src, dsts in sorted(graph.items()):
        if dsts & changed_set:
            yield src
    for path in files:
        if (data := _bounded_bytes(grounder, path)) is not None and (
                imports := direct_import_paths_for_source(path, data)):
            yield from imports
    yield from _unchanged_callers(grounder, files, hunks, find_files, caller_deadline)


def _neighbor_candidates(
    grounder: Grounder, files: Sequence[str], graph: Mapping[str, set[str]],
    hunks: Mapping[str, list[tuple[int, int]]], find_files: Callable[[Sequence[str]], Sequence[str]] | None,
    caller_deadline: float | None,
) -> list[str]:
    selected: list[str] = []
    seen: set[str] = set()
    for path in _raw_candidates(grounder, files, graph, hunks, find_files, caller_deadline):
        if (path in seen or path_is_hard_denied(path) or PurePosixPath(path).suffix not in LANGUAGE_BY_SUFFIX
                or is_test_path(path) or _bounded_bytes(grounder, path) is None or grounder.lines(path) is None):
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
    changed_local_defs: set[str]
    ranges: Sequence[tuple[int, int]]
    symbol_files: Mapping[str, set[str]]


def _call_targets(
    ctx: _ScanCtx, sym: str, enc: Definition | None, *, in_hunk: bool, local_only: bool,
) -> list[str]:
    enc_changed = enc is not None and _overlaps_hunks(ctx.ranges, enc.line, enc.end_line)
    is_local = sym in ctx.local_defs and (in_hunk or enc_changed or sym in ctx.changed_local_defs)
    if local_only and sym in ctx.local_defs:
        return [ctx.path] if is_local else []
    if external := sorted(ctx.symbol_files.get(sym, set()) - {ctx.path}):
        return [*([ctx.path] if is_local else []), *external]
    return [ctx.path] if is_local else []


def _call_record(
    ctx: _ScanCtx, line_no: int, sym: str, enc: Definition | None, preview: str, *, local_only: bool,
) -> JsonObject | None:
    in_hunk = _in_hunks(ctx.ranges, line_no)
    enc_changed = enc is not None and _overlaps_hunks(ctx.ranges, enc.line, enc.end_line)
    targets = _call_targets(ctx, sym, enc, in_hunk=in_hunk, local_only=local_only)
    if targets:
        return {"line": line_no, "symbol": sym, "targets": list[JsonValue](targets),
                "enclosing": None if enc is None else enc.name, "changed": in_hunk, "text": preview}
    if (in_hunk or enc_changed) and (not local_only or (sym not in ctx.local_defs and sym not in _BUILTIN_CALLS)):
        return {"line": line_no, "symbol": sym, "targets": [], "external": True,
                "enclosing": None if enc is None else enc.name, "changed": in_hunk, "text": preview}
    return None


def _call_sort_key(path: str, call: JsonObject) -> tuple[bool, int, int]:
    targets = call["targets"] if isinstance(call["targets"], list) else []
    rank = 0 if any(target != path for target in targets) else (1 if call.get("external") else 2)
    return (not bool(call["changed"]), rank, int(str(call["line"])))


def _node_text(node: Node) -> str:
    return (node.text or b"").decode("utf-8", errors="replace").strip()


def _is_self_qualifier(qual: Node | None) -> bool:
    # Chained receivers (self.attr.method()) stay non-local because they dispatch on collaborators.
    if qual is None:
        return False
    if _node_text(qual) in _SELF_QUALIFIERS:
        return True
    fn = qual.child_by_field_name("function") if qual.type == "call" else None
    return fn is not None and _node_text(fn) == "super"


def is_local_only_call(root: Node | None, site: CallSite) -> bool:
    """Return whether *site* under *root* is unqualified or targets a local self/super receiver."""
    if root is None:
        return True
    leaf = root.descendant_for_point_range((site.line - 1, site.column), (site.line - 1, site.column))
    parent = None if leaf is None else leaf.parent
    if leaf is None or parent is None or parent.type not in _MEMBER_QUAL_FIELDS:
        return True
    leaf_f, qual_f = _MEMBER_QUAL_FIELDS[parent.type]
    if parent.child_by_field_name(leaf_f) != leaf:
        return True
    return _is_self_qualifier(parent.child_by_field_name(qual_f))


def _scan_calls(
    path: str, lines: Sequence[str], defs: Sequence[Definition],
    ranges: Sequence[tuple[int, int]], symbol_files: Mapping[str, set[str]], root: Node | None,
) -> list[JsonObject]:
    changed_local_defs = {d.name for d in defs if _overlaps_hunks(ranges, d.line, d.end_line)}
    ctx = _ScanCtx(path, {d.name for d in defs}, changed_local_defs, ranges, symbol_files)
    calls: list[JsonObject] = []
    seen: set[tuple[int, str, bool]] = set()
    for site in call_sites(root):
        local_only = is_local_only_call(root, site)
        key = (site.line, site.symbol, local_only)
        enc = _enclosing(defs, site.line)
        if key in seen or (enc is not None and site.line == enc.line and site.symbol == enc.name):
            continue
        seen.add(key)
        preview = lines[site.line - 1].strip()[:_LINE_PREVIEW_CHARS] if 1 <= site.line <= len(lines) else ""
        if (record := _call_record(ctx, site.line, site.symbol, enc, preview, local_only=local_only)) is not None:
            calls.append(record)
    calls.sort(key=lambda c: _call_sort_key(path, c))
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
        is_ret = RETURN_LINE_RE.match(text) is not None
        if not (is_ret or BRANCH_LINE_RE.match(text)) or not _is_code_line_start(root, line_no, text):
            continue
        enc = _enclosing(defs, line_no)
        in_hunk, preview = _in_hunks(ranges, line_no), text.strip()[:_LINE_PREVIEW_CHARS]
        if is_ret and enc is not None:
            returns.append({"line": line_no, "symbol": enc.name, "changed": in_hunk, "text": preview})
        elif not is_ret:
            branches.append({
                "line": line_no, "enclosing": None if enc is None else enc.name,
                "changed": in_hunk, "text": preview,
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
    data = _bounded_bytes(grounder, path)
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


def _strip_key(entries: list[JsonObject], field: str, *, keep_changed: bool) -> None:
    for entry in entries:
        items = entry.get(field)
        if isinstance(items, list):
            entry[field] = ([item for item in items if isinstance(item, dict) and item.get("changed")]
                            if keep_changed else [])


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
        lambda: _strip_key(entries, "branches", keep_changed=True),
        lambda: _strip_key(entries, "branches", keep_changed=False),
        lambda: _strip_text(entries),
        lambda: _strip_key(entries, "returns", keep_changed=True),
        lambda: _strip_key(entries, "definitions", keep_changed=True),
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
    capped_returns = min(return_count, cross_calls + entrypoints)
    return (len(modules) >= MIN_PARTICIPANTS and cross_calls >= 1
            and (cross_calls + entrypoints + capped_returns) >= MIN_MESSAGES and changed_coords)


def extract_coordinate_skeleton(
    grounder: Grounder, files: Sequence[str], graph: Mapping[str, set[str]],
    hunks: Mapping[str, list[tuple[int, int]]], *,
    find_files: Callable[[Sequence[str]], Sequence[str]] | None = None,
    caller_deadline: float | None = None,
) -> JsonObject | None:
    """Extract a bounded, verified coordinate skeleton, or ``None`` if multi-turn exploration is needed."""
    allowed = [path for path in files if not path_is_hard_denied(path)]
    selected = _neighbor_candidates(grounder, allowed, graph, hunks, find_files, caller_deadline)
    if len(selected) < MIN_PARTICIPANTS:
        return None
    defs_by_file: dict[str, list[Definition]] = {}
    symbol_files: dict[str, set[str]] = {}
    for path in selected:
        defs = _bounded_defs(grounder, path)
        defs_by_file[path] = defs
        for d in defs:
            symbol_files.setdefault(d.name, set()).add(path)
    entries = [_file_entry(path, grounder, defs_by_file[path], hunks, symbol_files) for path in selected]
    if not _is_sufficient(entries):
        return None
    return _fit_budget(entries)
