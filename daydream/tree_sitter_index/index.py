"""Single-parse per-file AST index answering imports, definitions and line queries.

Each ``(language, source)`` pair parses once; line classification walks the tree
once into ``frozenset`` line sets, so per-line queries are set lookups.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from functools import cached_property, lru_cache
from pathlib import Path
from typing import TYPE_CHECKING, NamedTuple

from tree_sitter import QueryCursor

from .languages import (
    DEFINITION_KINDS,
    IMPORT_STATEMENT_NODES,
    LANGUAGE_BY_SUFFIX,
    LANGUAGE_SPECS,
    TERMINAL_MACRO_NAMES,
    compiled_query,
    get_parser,
)

if TYPE_CHECKING:
    from collections.abc import Iterator

    from tree_sitter import Node, Tree

    from .languages import LanguageSpec

# Bodies between a switch-like container and its cases (python match, TS, rust).
_SWITCH_BODY_NODES = frozenset({"block", "switch_body", "match_block"})
# Crude text fallbacks, reached only without a grammar, parser or successful walk.
_BRANCH_KEYWORD_RE = re.compile(r"^\s*(if|elif|else|for|while|match|case|try|except|switch|catch|loop)\b")
_TERMINAL_KEYWORD_RE = re.compile(r"^\s*(return|raise|throw|panic|os\.Exit|std::process::exit|sys\.exit)\b")


class StatementLines(NamedTuple):
    """1-based line sets from one tree walk.

    ``branches`` holds every branch head, switch containers included;
    ``counted_branches`` drops containers that own cases so one decision counts once.
    """

    branches: frozenset[int]
    counted_branches: frozenset[int]
    terminals: frozenset[int]
    executables: frozenset[int]


def _text(node: Node | None) -> str | None:
    if node is None or node.text is None:
        return None
    return node.text.decode("utf-8", errors="replace")


def _walk(node: Node) -> Iterator[Node]:
    stack = [node]
    while stack:
        current = stack.pop()
        yield current
        stack.extend(current.children)


def _owns_cases(node: Node, cases: frozenset[str]) -> bool:
    """Find direct cases or cases through one body wrapper; nested switches do not count."""
    return any(
        child.type in cases
        or (child.type in _SWITCH_BODY_NODES and any(grand.type in cases for grand in child.children))
        for child in node.children
    )


def _is_terminal(node: Node, spec: LanguageSpec) -> bool:
    if node.type in spec.terminal_nodes:
        return True
    if node.type in spec.call_nodes:
        return (_text(node.child_by_field_name("function")) or "").strip() in spec.terminal_calls
    macro = node.child_by_field_name("macro") if node.type == "macro_invocation" else None
    return (_text(macro) or "").strip() in TERMINAL_MACRO_NAMES


def _is_executable(node: Node, spec: LanguageSpec) -> bool:
    if node.type not in spec.executable_nodes:
        return False
    contents = node.named_children
    # A bare string (docstring) cannot ground an action.
    return not (node.type == "expression_statement" and len(contents) == 1
                and contents[0].type in {"string", "string_literal"})


@dataclass(frozen=True)
class FileAstIndex:
    """One parsed file; each derived view is computed on first use and then reused."""

    language_id: str
    spec: LanguageSpec
    tree: Tree

    def _captures(self, query: str, name: str) -> list[Node]:
        captures = QueryCursor(compiled_query(self.language_id, query)).captures(self.tree.root_node)
        return captures.get(name, [])

    @cached_property
    def imports(self) -> tuple[str, ...]:
        """Decoded, unquoted import captures; query failures yield ()."""
        try:
            nodes = self._captures(self.spec.import_query, "import")
            texts = ((_text(node) or "").strip().strip("\"'") for node in nodes)
            return tuple(text for text in texts if text)
        except Exception:  # noqa: BLE001 - a failed query means "no imports"
            return ()

    @cached_property
    def import_ranges(self) -> tuple[tuple[int, int], ...]:
        """Sorted 1-based inclusive ranges of top-level statements holding imports."""
        try:
            ranges: set[tuple[int, int]] = set()
            for node in self._captures(self.spec.import_query, "import"):
                statement: Node | None = node
                while statement is not None and statement.type not in IMPORT_STATEMENT_NODES:
                    statement = statement.parent
                # The file's import block: imports nested in a body are that body's code.
                if statement is not None and statement.parent is not None and statement.parent.parent is None:
                    ranges.add((statement.start_point[0] + 1, statement.end_point[0] + 1))
            return tuple(sorted(ranges))
        except Exception:  # noqa: BLE001 - a failed query means "no import block"
            return ()

    @cached_property
    def definitions(self) -> tuple[dict[str, object], ...]:
        """Named ``{name, line, end_line, kind}`` definition records; failures yield ()."""
        try:
            return tuple(
                {"name": name, "line": node.start_point[0] + 1, "end_line": node.end_point[0] + 1,
                 "kind": DEFINITION_KINDS.get(node.type, "other")}
                for node in self._captures(self.spec.definition_query, "def")
                if (name := _text(node.child_by_field_name("name"))) is not None
            )
        except Exception:  # noqa: BLE001 - a failed query means "no definitions"
            return ()

    @cached_property
    def lines(self) -> StatementLines | None:
        """Branch, terminal and executable line sets from one walk, or None if it fails."""
        spec = self.spec
        branches: set[int] = set()
        counted: set[int] = set()
        terminals: set[int] = set()
        executables: set[int] = set()
        try:
            for node in _walk(self.tree.root_node):
                line = node.start_point[0] + 1
                if node.type in spec.branch_nodes:
                    branches.add(line)
                    if not (node.type in spec.switch_containers and _owns_cases(node, spec.switch_cases)):
                        counted.add(line)
                if _is_terminal(node, spec):
                    terminals.add(line)
                if _is_executable(node, spec):
                    executables.add(line)
        except Exception:  # noqa: BLE001 - callers fall back on a failed walk
            return None
        return StatementLines(frozenset(branches), frozenset(counted), frozenset(terminals), frozenset(executables))


@lru_cache(maxsize=64)
def file_index(language_id: str | None, source: bytes) -> FileAstIndex | None:
    """Parse *source* once as *language_id*; None when unknown, unparsable or parse fails."""
    spec = LANGUAGE_SPECS.get(language_id or "")
    if spec is None or language_id is None or (parser := get_parser(language_id)) is None:
        return None
    try:
        return FileAstIndex(language_id, spec, parser.parse(source))
    except Exception:  # noqa: BLE001 - a failed parse means "no index"
        return None


def language_for_path(path: str) -> str | None:
    """Return the language for an exact, case-sensitive suffix, or None."""
    return LANGUAGE_BY_SUFFIX.get(Path(path).suffix)


def definitions_in_source(path: str, source: bytes) -> list[dict[str, object]]:
    """Return definition records with 1-based ranges for *source* parsed as *path*'s language.

    Ranges include bodies but exclude decorators; distinct definitions can share a line;
    unnamed captures are skipped."""
    index = file_index(language_for_path(path), source)
    return [] if index is None else [dict(record) for record in index.definitions]


def definitions_in_file(repo_root: Path, path: str) -> list[dict[str, object]]:
    """Return :func:`definitions_in_source` for a repository file, or [] when unreadable."""
    if language_for_path(path) is None:
        return []
    try:
        source = (repo_root / path).read_bytes()
    except OSError:
        return []
    return definitions_in_source(path, source)


def import_line_ranges(path: str, source: bytes) -> list[tuple[int, int]]:
    """Return :attr:`FileAstIndex.import_ranges`, or [] when unavailable."""
    index = file_index(language_for_path(path), source)
    return [] if index is None else list(index.import_ranges)


def _keyword_line(pattern: re.Pattern[str], source: bytes, line: int) -> bool:
    rows = source.split(b"\n")
    return 1 <= line <= len(rows) and pattern.match(rows[line - 1].decode("utf-8", errors="replace")) is not None


def _statement_lines(language_id: str | None, source: bytes) -> StatementLines | None:
    index = file_index(language_id, source)
    return None if index is None else index.lines


def branch_statement_lines(language_id: str, source: bytes) -> list[int]:
    """Return sorted unique 1-based branch lines counting each decision once; [] if unavailable.

    Switch-like containers count only when they own no cases; otherwise their cases
    count. Nested containers apply this rule independently."""
    lines = _statement_lines(language_id, source)
    return [] if lines is None else sorted(lines.counted_branches)


def is_branch_line(language_id: str | None, source: bytes, line: int) -> bool:
    """Whether a 1-based line opens a branch, switch container heads included.

    Without a grammar, parser or successful walk, a keyword fallback answers."""
    lines = _statement_lines(language_id, source)
    return line in lines.branches if lines is not None else _keyword_line(_BRANCH_KEYWORD_RE, source, line)


def is_terminal_line(language_id: str | None, source: bytes, line: int) -> bool:
    """Whether a 1-based line returns, raises, or calls an exact exit/panic name.

    Without a grammar, parser or successful walk, a keyword fallback answers."""
    lines = _statement_lines(language_id, source)
    return line in lines.terminals if lines is not None else _keyword_line(_TERMINAL_KEYWORD_RE, source, line)


def is_executable_statement_line(language_id: str | None, source: bytes, line: int) -> bool:
    """Whether a 1-based line starts a non-docstring statement, function heads included.

    Unknown languages, unavailable parsers and failed walks return False."""
    lines = _statement_lines(language_id, source)
    return lines is not None and line in lines.executables
