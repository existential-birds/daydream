"""Single-parse per-file AST index answering import and definition queries.

Each ``(language, source)`` pair parses once.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import cached_property, lru_cache
from pathlib import Path
from typing import TYPE_CHECKING

from tree_sitter import QueryCursor

from .languages import (
    IMPORT_STATEMENT_NODES,
    LANGUAGE_BY_SUFFIX,
    LANGUAGE_SPECS,
    compiled_query,
    get_parser,
)

if TYPE_CHECKING:
    from tree_sitter import Node, Tree

    from .languages import LanguageSpec


def _text(node: Node | None) -> str | None:
    if node is None or node.text is None:
        return None
    return node.text.decode("utf-8", errors="replace")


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
        """Named ``{name, line, end_line}`` definition records; failures yield ()."""
        try:
            return tuple(
                {"name": name, "line": node.start_point[0] + 1, "end_line": node.end_point[0] + 1}
                for node in self._captures(self.spec.definition_query, "def")
                if (name := _text(node.child_by_field_name("name"))) is not None
            )
        except Exception:  # noqa: BLE001 - a failed query means "no definitions"
            return ()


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


def import_line_ranges(path: str, source: bytes) -> list[tuple[int, int]]:
    """Return :attr:`FileAstIndex.import_ranges`, or [] when unavailable."""
    index = file_index(language_for_path(path), source)
    return [] if index is None else list(index.import_ranges)
