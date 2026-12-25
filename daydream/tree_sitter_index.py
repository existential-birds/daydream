"""Static imports, definitions and changed-file import graphs for Python, TS/JS, Go and Rust.

One cached parse per file. Unknown languages, unreadable files, parse or grammar failures and
timeouts yield empty results. Validate node names against real grammars before adding them:
an unknown name invalidates the whole query. JS uses the TS grammar and JSX uses TSX.
"""

from __future__ import annotations

import ast
import importlib
import time
from dataclasses import dataclass, field, replace
from functools import cache, cached_property, lru_cache
from pathlib import Path, PurePosixPath
from typing import TYPE_CHECKING, NamedTuple

from tree_sitter import Language, Parser, Query, QueryCursor

from daydream.import_resolution import CANDIDATE_TAILS, python_import_groups, resolve_import
from daydream.repository_paths import git_observed_path_is_confined

if TYPE_CHECKING:
    from collections.abc import Callable, Mapping, Sequence

    from tree_sitter import Node, Tree


def _grammar(module: str, factory: str) -> Callable[[], Language]:
    return lambda: Language(getattr(importlib.import_module(module), factory)())


@dataclass(frozen=True)
class LanguageSpec:
    grammar: Callable[[], Language]
    import_query: str
    definition_query: str


_TYPESCRIPT = LanguageSpec(
    grammar=_grammar("tree_sitter_typescript", "language_typescript"),
    import_query=(
        '(import_statement source: (string) @import) '
        '(import_statement (import_require_clause source: (string) @import)) '
        '(export_statement source: (string) @import) '
        '(call_expression function: (identifier) @fn arguments: (arguments (string) @import) (#eq? @fn "require")) '
        '(call_expression function: (import) arguments: (arguments (string) @import))'
    ),
    definition_query=(
        "(function_declaration name: (identifier)) @def (generator_function_declaration name: (identifier)) @def "
        "(function_signature name: (identifier)) @def (method_definition name: (property_identifier)) @def "
        "(method_signature name: (property_identifier)) @def (class_declaration name: (type_identifier)) @def "
        "(abstract_class_declaration name: (type_identifier)) @def "
        "(interface_declaration name: (type_identifier)) @def "
        "(type_alias_declaration name: (type_identifier)) @def (enum_declaration name: (identifier)) @def "
        "(variable_declarator name: (identifier) value: [(arrow_function) (function_expression)]) @def"
    ),
)
_TSX = replace(_TYPESCRIPT, grammar=_grammar("tree_sitter_typescript", "language_tsx"))
LANGUAGE_SPECS: Mapping[str, LanguageSpec] = {
    "python": LanguageSpec(
        grammar=_grammar("tree_sitter_python", "language"),
        import_query=(
            "(import_statement name: (dotted_name) @import) "
            "(import_statement name: (aliased_import name: (dotted_name) @import)) "
            "(import_from_statement module_name: (dotted_name) @import) "
            "(import_from_statement module_name: (relative_import)) @import"
        ),
        definition_query="(function_definition) @def (class_definition) @def",
    ),
    "typescript": _TYPESCRIPT,
    "tsx": _TSX,
    "javascript": _TYPESCRIPT,
    "jsx": _TSX,
    "go": LanguageSpec(
        grammar=_grammar("tree_sitter_go", "language"),
        import_query="(import_spec path: (interpreted_string_literal) @import)",
        definition_query=(
            "(function_declaration name: (identifier)) @def (method_declaration name: (field_identifier)) @def "
            "(type_spec name: (type_identifier)) @def (type_alias name: (type_identifier)) @def"
        ),
    ),
    "rust": LanguageSpec(
        grammar=_grammar("tree_sitter_rust", "language"),
        import_query="(use_declaration argument: (_) @import)",
        definition_query=" ".join(f"({kind}) @def" for kind in (
            "function_item", "function_signature_item", "struct_item", "enum_item", "trait_item", "union_item",
            "type_item", "mod_item")),
    ),
}
# The statement holding an import capture: import declarations, and the declaration or expression around ``require``.
_IMPORT_STATEMENT_NODES = frozenset({"import_statement", "import_from_statement", "import_declaration",
                                     "use_declaration", "lexical_declaration", "variable_declaration",
                                     "expression_statement"})
_IMPORT_SCOPE_BARRIERS = frozenset({"arrow_function", "function_expression", "function_declaration",
                                    "generator_function_declaration", "method_definition", "class_body",
                                    "statement_block"})
# Exact, case-sensitive file suffix -> language id.
LANGUAGE_BY_SUFFIX: Mapping[str, str] = {
    ".py": "python", ".ts": "typescript", ".tsx": "tsx", ".mts": "typescript", ".cts": "typescript",
    ".js": "javascript", ".jsx": "jsx", ".mjs": "javascript", ".cjs": "javascript",
    ".go": "go", ".rs": "rust",
}
IMPORT_PARSE_WALL_BUDGET_S = 5.0
_CALL_NODE_TYPES = frozenset({"call", "call_expression", "new_expression"})
_CALL_LEAF_TYPES = frozenset({"identifier", "property_identifier", "field_identifier", "type_identifier"})
_MEMBER_FIELDS: Mapping[str, str] = {
    "attribute": "attribute", "member_expression": "property",
    "selector_expression": "field", "field_expression": "field", "scoped_identifier": "name",
}
_DECORATOR_SIBLINGS = frozenset({"decorator", "attribute_item"})
_LEADING_COMMENTS = frozenset({"comment", "line_comment", "block_comment"})
_JS_TEST_CALLS = frozenset({"test", "it", "describe", "suite"})


def _decorated_start_line(node: Node) -> int:
    start, parent = node.start_point[0] + 1, node.parent
    if parent is not None and parent.type == "decorated_definition":
        return parent.start_point[0] + 1
    if parent is not None and parent.type == "export_statement":
        start = min((c.start_point[0] + 1 for c in parent.children if c.type == "decorator"), default=start)
    sib = node.prev_sibling
    while sib is not None and sib.type in (_DECORATOR_SIBLINGS | _LEADING_COMMENTS):
        if sib.type in _DECORATOR_SIBLINGS:
            start = min(start, sib.start_point[0] + 1)
        sib = sib.prev_sibling
    return start


class CallSite(NamedTuple):
    line: int
    column: int
    symbol: str


_CHAIN_WRAPPERS = frozenset({
    "non_null_expression", "instantiation_expression", "parenthesized_expression",
    "as_expression", "satisfies_expression",
})


def _unwrap_chain_step(cur: Node) -> Node | None:
    if cur.type in _CHAIN_WRAPPERS or cur.type == "type_assertion":
        non_comment = [child for child in cur.named_children if child.type != "comment"]
        return (non_comment[-1] if cur.type == "type_assertion" else non_comment[0]) if non_comment else None
    return cur.child_by_field_name("object") or cur.child_by_field_name("function")


def _in_optional_chain(node: Node) -> bool:
    cur: Node | None = node
    while cur is not None:
        if any(child.type == "optional_chain" for child in cur.children):
            return True
        cur = _unwrap_chain_step(cur)
    return False


def _is_ts_generic_tagged_template_missing_bang(node: Node) -> bool:
    if not (node.is_missing and node.type == "!"):
        return False
    parent = node.parent
    if parent is None or parent.type != "non_null_expression":
        return False
    grandparent = parent.parent
    if grandparent is None or grandparent.type != "call_expression":
        return False
    fn = grandparent.child_by_field_name("function")
    args = grandparent.child_by_field_name("arguments")
    non_comment = [child for child in parent.named_children if child.type != "comment"]
    if (fn != parent or args is None or args.type != "template_string"
            or len(non_comment) != 1 or non_comment[0].type != "instantiation_expression"):
        return False
    target = non_comment[0].named_children[0] if non_comment[0].named_children else None
    return target is not None and not _in_optional_chain(target)


def _has_real_python_error(source: bytes | None) -> bool:
    if source is None:
        return True
    try:
        ast.parse(source)
    except (SyntaxError, UnicodeDecodeError, ValueError, RecursionError):
        return True
    return False


def _has_real_ts_error(root: Node) -> bool:
    if not root.has_error:
        return False
    stack = [root]
    while stack:
        node = stack.pop()
        if node.is_error or (node.is_missing and not _is_ts_generic_tagged_template_missing_bang(node)):
            return True
        if node.has_error:
            stack.extend(node.children)
    return False


def _unwrap_callee(target: Node) -> Node | None:
    while target.type in {"generic_function", "non_null_expression", "instantiation_expression"}:
        nxt = (target.child_by_field_name("function") if target.type == "generic_function"
               else (target.named_children[0] if target.named_children else None))
        if nxt is None:
            return None
        target = nxt
    if target.type in _MEMBER_FIELDS:
        if (leaf := target.child_by_field_name(_MEMBER_FIELDS[target.type])) is None:
            return None
        target = leaf
    return target if target.type in _CALL_LEAF_TYPES else None


def call_sites(root: Node | None) -> list[CallSite]:
    """Return every AST-verified call site under *root* in source order."""
    if root is None:
        return []
    found, stack = list[CallSite](), [root]
    while stack:
        node = stack.pop()
        stack.extend(reversed(node.children))
        if (node.type in _CALL_NODE_TYPES
                and (target := node.child_by_field_name("function") or node.child_by_field_name("constructor"))
                is not None and (leaf := _unwrap_callee(target)) is not None):
            found.append(CallSite(leaf.start_point[0] + 1, leaf.start_point[1], _text(leaf)))
    found.sort(key=lambda c: (c.line, c.column))
    return found


def first_call_line(root: Node | None, lines: Sequence[str], symbol: str) -> int | None:
    """Return the first 1-based line containing an AST-verified call to *symbol*, or ``None``."""
    if root is None or not any(symbol in text for text in lines):
        return None
    return next((c.line for c in call_sites(root) if c.symbol == symbol), None)


def enclosing_container(
    definitions: Sequence[Definition], inner: Definition, *,
    owners: Mapping[tuple[str, int, int], str] = {},
    extra_containers: Sequence[Definition] = (),
) -> Definition | None:
    """Return the innermost container enclosing *inner* (or matching receiver type for Go methods)."""
    outers = [
        *[d for d in definitions if d.line < inner.line and d.end_line >= inner.end_line],
        *[d for d in extra_containers if d.line <= inner.line and d.end_line >= inner.end_line],
    ]
    if outers:
        return min(outers, key=lambda d: d.end_line - d.line)
    if base := owners.get((inner.name, inner.line, inner.end_line), "").split("[", 1)[0].strip():
        matches = [d for d in definitions if d.name == base and d != inner
                   and (d.name, d.line, d.end_line) not in owners]
        if matches:
            return min(matches, key=lambda d: abs(d.line - inner.line))
    return None


def _go_receiver_owner(node: Node) -> str:
    recv = node.child_by_field_name("receiver")
    if node.type != "method_declaration" or recv is None:
        return ""
    for child in recv.children:
        if child.type == "parameter_declaration" and (typ := child.child_by_field_name("type")) is not None:
            return _text(typ).strip().lstrip("*")
    return ""


def _rust_impl_header(impl_node: Node) -> str:
    tp = _text(t).strip() if (t := impl_node.child_by_field_name("type")) is not None else ""
    tr = _text(x).strip() if (x := impl_node.child_by_field_name("trait")) is not None else ""
    return f"{tr} for {tp}" if tr else tp


def _rust_impl_owner(node: Node) -> str:
    cur = node.parent
    while cur is not None and cur.type != "impl_item":
        cur = cur.parent
    return "" if cur is None else _rust_impl_header(cur)


def _js_test_call_def(node: Node) -> Definition | None:
    parent = node.parent
    if parent is not None and parent.type == "call_expression" and parent.child_by_field_name("function") == node:
        return None
    fn = node.child_by_field_name("function")
    while fn is not None and fn.type in {"member_expression", "call_expression"}:
        fn = fn.child_by_field_name("object" if fn.type == "member_expression" else "function")
    if fn is None or fn.type != "identifier" or (root := _text(fn)) not in _JS_TEST_CALLS:
        return None
    args = node.child_by_field_name("arguments")
    if args is None or len(args.named_children) < 2:
        return None
    first = args.named_children[0]
    label = _text(first).strip("\"'`") if first.type in {"string", "template_string"} else ""
    return Definition(f"{root}_{label}" if label else root, node.start_point[0] + 1, node.end_point[0] + 1)


def _node_owner(node: Node) -> str:
    """Normalized receiver/impl owner for Go methods and Rust impl items, else empty string."""
    return _go_receiver_owner(node) or _rust_impl_owner(node)


def _owner_chains(definitions: Sequence[Definition]) -> dict[tuple[str, int, int], tuple[str, ...]]:
    """Compute enclosing owner-name chain for every definition in O(N log N) via monotonic stack."""
    chains, stack = dict[tuple[str, int, int], tuple[str, ...]](), list[Definition]()
    for d in sorted(definitions, key=lambda item: (item.line, -item.end_line)):
        while stack and stack[-1].end_line < d.end_line:
            stack.pop()
        chains[(d.name, d.line, d.end_line)] = tuple(item.name for item in stack if item.line < d.line)
        stack.append(d)
    return chains


def match_counterpart_definitions(
    candidates: Sequence[Definition], source_all: Sequence[Definition], source_targets: Sequence[Definition],
    seen_keys: set[tuple[str, int, int]], *,
    candidate_owners: Mapping[tuple[str, int, int], str] = {},
    source_owners: Mapping[tuple[str, int, int], str] = {},
) -> list[tuple[Definition, Definition]]:
    """Match each target in *source_targets* to its closest unclaimed same-owner counterpart in *candidates*."""
    cand_chains, src_chains = _owner_chains(candidates), _owner_chains(source_all)
    by_bucket: dict[tuple[str, tuple[str, ...], str], list[Definition]] = {}
    for cand in candidates:
        k = (cand.name, cand.line, cand.end_line)
        by_bucket.setdefault((cand.name, cand_chains.get(k, ()), candidate_owners.get(k, "")), []).append(cand)
    matched, claimed = list[tuple[Definition, Definition]](), set[tuple[str, int, int]]()
    for target in source_targets:
        tk = (target.name, target.line, target.end_line)
        bucket = by_bucket.get((target.name, src_chains.get(tk, ()), source_owners.get(tk, "")), ())
        pool = [c for c in bucket if (c.name, c.line, c.end_line) not in claimed]
        if not pool:
            continue
        best = min(pool, key=lambda cand: abs(cand.line - target.line))
        bk = (best.name, best.line, best.end_line)
        claimed.add(bk)
        if bk not in seen_keys:
            seen_keys.add(bk)
            matched.append((best, target))
    return matched


@cache
def get_parser(language_id: str) -> Parser | None:
    """A cached ``Parser`` for *language_id*, or None when unknown or its grammar is unloadable."""
    spec = LANGUAGE_SPECS.get(language_id)
    try:
        return None if spec is None else Parser(spec.grammar())
    except Exception:  # noqa: BLE001 - a broken grammar install means "no parser"
        return None


@cache
def _query(language: Language, query: str) -> Query:
    return Query(language, query)


class Definition(NamedTuple):
    name: str
    line: int
    end_line: int


@dataclass(frozen=True)
class FileAstIndex:
    """One parsed file; each derived view is computed on first use and then reused."""

    language: Language
    spec: LanguageSpec
    tree: Tree
    source: bytes | None = field(default=None, repr=False)
    language_id: str = ""

    @cached_property
    def has_error(self) -> bool:
        """Whether tree-sitter reported a syntax error that is not a known grammar gap."""
        if not self.tree.root_node.has_error:
            return False
        if self.language_id == "python" or (not self.language_id and self.spec is LANGUAGE_SPECS["python"]):
            return _has_real_python_error(self.source)
        return _has_real_ts_error(self.tree.root_node) if self.language_id in {"typescript", "tsx"} else True

    def _captures(self, query: str, name: str) -> list[Node]:
        try:
            return QueryCursor(_query(self.language, query)).captures(self.tree.root_node).get(name, [])
        except Exception:  # noqa: BLE001 - a broken query or grammar yields no captures
            return []

    @cached_property
    def imports(self) -> tuple[str, ...]:
        """Decoded, unquoted import captures."""
        texts = (_text(node).strip().strip("\"'") for node in self._captures(self.spec.import_query, "import"))
        return tuple(text for text in texts if text)

    @cached_property
    def import_ranges(self) -> list[tuple[int, int]]:
        """Sorted 1-based inclusive ranges of top-level statements holding imports."""
        # The file's import block: imports nested in a body are that body's code.
        return sorted({
            (stmt.start_point[0] + 1, stmt.end_point[0] + 1)
            for node in self._captures(self.spec.import_query, "import")
            if (stmt := _top_level_import_statement(node)) is not None
        })

    @cached_property
    def definitions(self) -> list[Definition]:
        """Named definitions with 1-based ranges that include bodies but exclude decorators."""
        return [Definition(_text(name), node.start_point[0] + 1, node.end_point[0] + 1)
                for node in self._captures(self.spec.definition_query, "def")
                if (name := node.child_by_field_name("name")) is not None]

    @cached_property
    def decorated_definitions(self) -> list[Definition]:
        """Named definitions with 1-based ranges extending upward over attached decorators or attributes."""
        return [Definition(_text(name), _decorated_start_line(node), node.end_point[0] + 1)
                for node in self._captures(self.spec.definition_query, "def")
                if (name := node.child_by_field_name("name")) is not None]

    @cached_property
    def definition_owners(self) -> dict[tuple[str, int, int], str]:
        """Receiver or impl owner keyed by ``(name, decorated_line, end_line)`` for methods."""
        owners: dict[tuple[str, int, int], str] = {}
        for node in self._captures(self.spec.definition_query, "def"):
            if (name := node.child_by_field_name("name")) is not None and (owner := _node_owner(node)):
                owners[(_text(name), _decorated_start_line(node), node.end_point[0] + 1)] = owner
        return owners

    @cached_property
    def impl_containers(self) -> list[Definition]:
        """Enclosing Rust ``impl_item`` spans for container-header resolution."""
        if self.spec is not LANGUAGE_SPECS["rust"]:
            return []
        return [Definition(_rust_impl_header(node), _decorated_start_line(node), node.end_point[0] + 1)
                for node in self._captures("(impl_item) @impl", "impl")]

    @cached_property
    def test_definitions(self) -> list[Definition]:
        """Decorated definitions plus JS/TS call-style ``test``/``it``/``describe`` blocks."""
        defs = list(self.decorated_definitions)
        if self.spec.definition_query == _TYPESCRIPT.definition_query:
            defs.extend(d for node in self._captures("(call_expression) @call", "call")
                        if (d := _js_test_call_def(node)) is not None)
        return defs


def _top_level_import_statement(node: Node) -> Node | None:
    stmt: Node | None = node
    while stmt is not None and stmt.type not in _IMPORT_STATEMENT_NODES and stmt.type != "export_statement":
        if stmt.type in _IMPORT_SCOPE_BARRIERS:
            return None
        stmt = stmt.parent
    if stmt is not None and stmt.parent is not None and stmt.parent.type == "export_statement":
        stmt = stmt.parent
    return stmt if stmt is not None and stmt.parent is not None and stmt.parent.parent is None else None


def _text(node: Node) -> str:
    return (node.text or b"").decode("utf-8", errors="replace")


@lru_cache(maxsize=64)
def file_index(language_id: str | None, source: bytes) -> FileAstIndex | None:
    """Parse *source* once as *language_id*; None when unknown, unparsable or parse fails."""
    parser = get_parser(language_id or "")
    if parser is None or parser.language is None:
        return None
    try:
        return FileAstIndex(parser.language, LANGUAGE_SPECS[str(language_id)], parser.parse(source), source,
                            str(language_id))
    except Exception:  # noqa: BLE001 - a failed parse means "no index"
        return None


def index_for_path(path: str, source: bytes) -> FileAstIndex | None:
    """Index *source* as the language of *path*'s exact, case-sensitive suffix."""
    return file_index(LANGUAGE_BY_SUFFIX.get(Path(path).suffix), source)


def _source_import_groups(file: str, source: bytes) -> list[list[str]] | None:
    suffix = PurePosixPath(file).suffix.lower()
    if suffix == ".py":
        return python_import_groups(file, source)
    if suffix not in CANDIDATE_TAILS:
        return None
    index = file_index(LANGUAGE_BY_SUFFIX[suffix], source)
    if index is None or index.has_error:
        return None
    return [resolve_import(imp, file) for imp in index.imports]


def _file_import_groups(repo_root: Path, file: str) -> list[list[str]] | None:
    suffix = PurePosixPath(file).suffix.lower()
    try:
        source = (repo_root / file).read_bytes() if suffix == ".py" or suffix in CANDIDATE_TAILS else None
    except OSError:
        return None
    return None if source is None else _source_import_groups(file, source)


def _flatten_groups(groups: list[list[str]] | None) -> list[str] | None:
    return None if groups is None else list(dict.fromkeys(c for group in groups for c in group))


def direct_import_paths_for_source(file: str, source: bytes) -> list[str] | None:
    """Candidate repository paths for every direct import of frozen *source*, or None if unsupported/unparsable."""
    return _flatten_groups(_source_import_groups(file, source))


def direct_import_paths(repo: Path, changed_file: str) -> list[str]:
    """Candidate repository paths for every direct import of a confined *changed_file*."""
    groups = _file_import_groups(repo, changed_file) if git_observed_path_is_confined(repo, changed_file) else None
    return _flatten_groups(groups) or []


def build_import_graph_with_status(changed_files: list[str], repo_root: Path) -> tuple[dict[str, set[str]], bool]:
    """Return ``(graph, complete)``: the first changed candidate of each import, within a five-second wall budget.

    ``complete`` is ``True`` only when every file had a supported language (Python via ``ast.parse``, or a
    tree-sitter grammar with an available parser and query), readable bytes, no syntax errors, and finished
    within the wall budget.
    """
    changed, graph, complete = set(changed_files), dict[str, set[str]](), True
    deadline = time.monotonic() + IMPORT_PARSE_WALL_BUDGET_S
    for index, file in enumerate(changed_files):
        groups = None if time.monotonic() > deadline else _file_import_groups(repo_root, file)
        hits = (next((c for c in group if c in changed), None) for group in groups or ())
        graph[file] = {hit for hit in hits if hit is not None}
        complete = complete and groups is not None
        if time.monotonic() > deadline:
            return graph, complete and index + 1 == len(changed_files)
    return graph, complete
