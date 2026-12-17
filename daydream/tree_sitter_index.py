"""Static imports, definitions and changed-file import graphs for Python, TS/JS, Go and Rust.

One cached parse per file. Unknown languages, unreadable files, parse or grammar failures and
timeouts yield empty results. Validate node names against real grammars before adding them:
an unknown name invalidates the whole query. JS uses the TS grammar and JSX uses TSX.
"""

from __future__ import annotations

import importlib
import re
import time
from dataclasses import dataclass, replace
from functools import cache, cached_property, lru_cache
from pathlib import Path, PurePosixPath
from typing import TYPE_CHECKING, NamedTuple

from tree_sitter import Language, Parser, Query, QueryCursor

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
    import_query="""
(import_statement source: (string) @import)
(call_expression function: (identifier) @fn arguments: (arguments (string) @import) (#eq? @fn "require"))
""",
    definition_query="""
(function_declaration name: (identifier)) @def
(generator_function_declaration name: (identifier)) @def
(function_signature name: (identifier)) @def
(method_definition name: (property_identifier)) @def
(method_signature name: (property_identifier)) @def
(class_declaration name: (type_identifier)) @def
(abstract_class_declaration name: (type_identifier)) @def
(interface_declaration name: (type_identifier)) @def
(type_alias_declaration name: (type_identifier)) @def
(enum_declaration name: (identifier)) @def
(variable_declarator name: (identifier) value: [(arrow_function) (function_expression)]) @def
""",
)
LANGUAGE_SPECS: Mapping[str, LanguageSpec] = {
    "python": LanguageSpec(
        grammar=_grammar("tree_sitter_python", "language"),
        import_query="""
(import_statement name: (dotted_name) @import)
(import_from_statement module_name: (dotted_name) @import)
(import_from_statement module_name: (relative_import)) @import
""",
        definition_query="(function_definition) @def (class_definition) @def",
    ),
    "typescript": _TYPESCRIPT,
    "tsx": replace(_TYPESCRIPT, grammar=_grammar("tree_sitter_typescript", "language_tsx")),
    "javascript": _TYPESCRIPT,
    "go": LanguageSpec(
        grammar=_grammar("tree_sitter_go", "language"),
        import_query="(import_spec path: (interpreted_string_literal) @import)",
        definition_query="""
(function_declaration name: (identifier)) @def
(method_declaration name: (field_identifier)) @def
(type_spec name: (type_identifier)) @def
(type_alias name: (type_identifier)) @def
""",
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
# Exact, case-sensitive file suffix -> language id.
LANGUAGE_BY_SUFFIX: Mapping[str, str] = {".py": "python", ".ts": "typescript", ".tsx": "tsx", ".js": "javascript",
                                         ".jsx": "tsx", ".go": "go", ".rs": "rust"}
# Candidate module suffixes by importer suffix; JavaScript specifiers are not resolved, so ``.js`` adds no edges.
_CANDIDATES = {".py": (".py", "/__init__.py"), ".go": (".go",), ".rs": (".rs", "/mod.rs"),
               **dict.fromkeys((".ts", ".tsx", ".jsx"), (".ts", ".tsx", ".jsx", "/index.ts", "/index.tsx",
                                                         "/index.jsx"))}
_GRAPH_BUILD_WALL_BUDGET_S = 5.0
CALL_EXPR = re.compile(r"(?<![A-Za-z0-9_$])([A-Za-z_$][A-Za-z0-9_$]*)\s*\(")
_CALL_IDENT_TYPES = frozenset({"identifier", "property_identifier", "field_identifier"})
_CALL_NODE_TYPES = frozenset({"call", "call_expression", "new_expression"})
_MEMBER_NODE_TYPES = frozenset({
    "attribute", "member_expression", "selector_expression", "field_expression", "scoped_identifier",
})


def is_ast_call(root: Node | None, line_no: int, text: str, start: int, end: int) -> bool:
    """Return whether ``text[start:end]`` on 1-based *line_no* is an AST call callee (not comment/string/def)."""
    if root is None:
        return False
    row = line_no - 1
    col0 = len(text[:start].encode("utf-8"))
    col1 = col0 + len(text[start:end].encode("utf-8"))
    node = root.descendant_for_point_range((row, col0), (row, col1))
    if (node is None or node.type not in _CALL_IDENT_TYPES
            or node.start_point != (row, col0) or node.end_point != (row, col1)
            or (parent := node.parent) is None):
        return False
    callee = parent if parent.type in _MEMBER_NODE_TYPES else node
    call = parent.parent if callee is parent else parent
    return call is not None and call.type in _CALL_NODE_TYPES and (
        call.child_by_field_name("function") == callee or call.child_by_field_name("constructor") == callee
    )


def first_call_line(root: Node | None, lines: Sequence[str], symbol: str) -> int | None:
    """Return the first 1-based line containing an AST-verified call to *symbol*, or ``None``."""
    if root is None:
        return None
    for line_no, text in enumerate(lines, start=1):
        if symbol in text and any(
            m.group(1) == symbol and is_ast_call(root, line_no, text, m.start(1), m.end(1))
            for m in CALL_EXPR.finditer(text)
        ):
            return line_no
    return None


def enclosing_container(definitions: Sequence[Definition], inner: Definition) -> Definition | None:
    """Return the innermost definition starting before and enclosing *inner*, or ``None``."""
    outers = [d for d in definitions if d.line < inner.line and d.end_line >= inner.end_line]
    return min(outers, key=lambda d: d.end_line - d.line) if outers else None


def _owner_chain(definitions: Sequence[Definition], inner: Definition) -> tuple[str, ...]:
    outers = sorted(
        (d for d in definitions if d.line < inner.line and d.end_line >= inner.end_line),
        key=lambda d: (d.line, -d.end_line),
    )
    return tuple(d.name for d in outers)


def match_old_definitions(
    old_defs: Sequence[Definition], new_all: Sequence[Definition], new_targets: Sequence[Definition],
    seen_spans: set[tuple[int, int]],
) -> list[Definition]:
    """Match each target definition in *new_targets* to its closest same-owner counterpart in *old_defs*."""
    matched: list[Definition] = []
    for target in new_targets:
        owner = _owner_chain(new_all, target)
        cands = [od for od in old_defs if od.name == target.name and _owner_chain(old_defs, od) == owner]
        if cands:
            best = min(cands, key=lambda od: abs(od.line - target.line))
            if (span := (best.line, best.end_line)) not in seen_spans:
                seen_spans.add(span)
                matched.append(best)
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
        ranges: set[tuple[int, int]] = set()
        for node in self._captures(self.spec.import_query, "import"):
            statement: Node | None = node
            while statement is not None and statement.type not in _IMPORT_STATEMENT_NODES:
                statement = statement.parent
            # The file's import block: imports nested in a body are that body's code.
            if statement is not None and statement.parent is not None and statement.parent.parent is None:
                ranges.add((statement.start_point[0] + 1, statement.end_point[0] + 1))
        return sorted(ranges)

    @cached_property
    def definitions(self) -> list[Definition]:
        """Named definitions with 1-based ranges that include bodies but exclude decorators."""
        return [Definition(_text(name), node.start_point[0] + 1, node.end_point[0] + 1)
                for node in self._captures(self.spec.definition_query, "def")
                if (name := node.child_by_field_name("name")) is not None]


def _text(node: Node) -> str:
    return (node.text or b"").decode("utf-8", errors="replace")


@lru_cache(maxsize=64)
def file_index(language_id: str | None, source: bytes) -> FileAstIndex | None:
    """Parse *source* once as *language_id*; None when unknown, unparsable or parse fails."""
    parser = get_parser(language_id or "")
    if parser is None or parser.language is None:
        return None
    try:
        return FileAstIndex(parser.language, LANGUAGE_SPECS[str(language_id)], parser.parse(source))
    except Exception:  # noqa: BLE001 - a failed parse means "no index"
        return None


def index_for_path(path: str, source: bytes) -> FileAstIndex | None:
    """Index *source* as the language of *path*'s exact, case-sensitive suffix."""
    return file_index(LANGUAGE_BY_SUFFIX.get(Path(path).suffix), source)


def _resolve_import(import_str: str, file: str) -> list[str]:
    """Candidate repository paths of one import; Python relative dots resolve from the importer's package.

    Python dotted names include package ``__init__.py`` candidates, TypeScript sibling files and index
    modules, and Rust its first non-prefix module. Unresolvable imports return no candidates.
    """
    suffix = PurePosixPath(file).suffix.lower()
    text = import_str.strip()
    if text.startswith("from ") and " import " in text:  # A whole ``from .x import y`` statement.
        text = text[len("from "):text.index(" import ")].strip()
    module = text.lstrip(".")
    dots = len(text) - len(module)
    parts = [part for part in module.lstrip("/").replace("::", "/").split("." if suffix == ".py" else "/") if part]
    if suffix == ".rs":
        parts = [part for part in parts if part not in {"crate", "self", "super"}][:1]
    if not parts or suffix not in _CANDIDATES:
        return []
    base = [part for part in PurePosixPath(file).parent.parts if part != "."]
    stem = "/".join([*(base[:len(base) - max(0, dots - 1)] if dots else []), *parts])
    return [stem + candidate for candidate in _CANDIDATES[suffix]]


def _file_imports(repo_root: Path, file: str) -> tuple[str, ...] | None:
    suffix = PurePosixPath(file).suffix.lower()
    try:
        source = (repo_root / file).read_bytes() if suffix in _CANDIDATES else None
    except OSError:
        return None
    index = None if source is None else file_index(LANGUAGE_BY_SUFFIX[suffix], source)
    return None if index is None else index.imports


def direct_import_paths_for_source(file: str, source: bytes) -> list[str] | None:
    """Candidate repository paths for every direct import of frozen *source*, or None if unsupported/unparsable."""
    suffix = PurePosixPath(file).suffix.lower()
    if suffix not in _CANDIDATES:
        return None
    index = file_index(LANGUAGE_BY_SUFFIX[suffix], source)
    if index is None or index.tree.root_node.has_error:
        return None
    return [candidate for imp in index.imports for candidate in _resolve_import(imp, file)]


def direct_import_paths(repo: Path, changed_file: str) -> list[str]:
    """Candidate repository paths for every direct import of a confined *changed_file*."""
    imports = (_file_imports(repo, changed_file) if git_observed_path_is_confined(repo, changed_file) else None) or ()
    return [candidate for imp in imports for candidate in _resolve_import(imp, changed_file)]


def build_import_graph_with_status(changed_files: list[str], repo_root: Path) -> tuple[dict[str, set[str]], bool]:
    """Return ``(graph, complete)``: the first changed candidate of each import, within a five-second wall budget.

    ``complete`` is ``True`` only when every file had a supported grammar, an available parser and query,
    readable bytes, and finished within the wall budget.
    """
    changed, graph, complete = set(changed_files), dict[str, set[str]](), True
    deadline = time.monotonic() + _GRAPH_BUILD_WALL_BUDGET_S
    for index, file in enumerate(changed_files):
        imports = None if time.monotonic() > deadline else _file_imports(repo_root, file)
        hits = (next((c for c in _resolve_import(imp, file) if c in changed), None) for imp in imports or ())
        graph[file], complete = {hit for hit in hits if hit is not None}, complete and imports is not None
        if time.monotonic() > deadline:
            return graph, complete and index + 1 == len(changed_files)
    return graph, complete
