"""Declarative per-language grammar, query and node-type tables, and cached parsers.

Validate node names against real grammars before adding them: an unknown name
invalidates the whole query. JS uses the TS grammar and JSX uses TSX.
"""

from __future__ import annotations

import importlib
from dataclasses import dataclass, replace
from functools import cache
from typing import TYPE_CHECKING

from tree_sitter import Language, Parser, Query

if TYPE_CHECKING:
    from collections.abc import Callable, Mapping


def _grammar(module: str, factory: str) -> Callable[[], Language]:
    """Defer importing a grammar package until its parser is first requested."""
    return lambda: Language(getattr(importlib.import_module(module), factory)())


@dataclass(frozen=True)
class LanguageSpec:
    """Everything one language contributes: its grammar and import/definition queries."""

    grammar: Callable[[], Language]
    import_query: str
    definition_query: str


_TYPESCRIPT = LanguageSpec(
    grammar=_grammar("tree_sitter_typescript", "language_typescript"),
    import_query="""
(import_statement source: (string) @import)
(call_expression
  function: (identifier) @fn
  arguments: (arguments (string) @import)
  (#eq? @fn "require"))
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
        definition_query=" ".join(
            f"({kind}) @def"
            for kind in ("function_item", "function_signature_item", "struct_item", "enum_item",
                         "trait_item", "union_item", "type_item", "mod_item")
        ),
    ),
}

# The statement holding an import capture: import declarations, and the declaration
# or expression statement around a ``require`` call.
IMPORT_STATEMENT_NODES: frozenset[str] = frozenset({
    "import_statement",
    "import_from_statement",
    "import_declaration",
    "use_declaration",
    "lexical_declaration",
    "variable_declaration",
    "expression_statement",
})

# Exact, case-sensitive file suffix -> language id.
LANGUAGE_BY_SUFFIX: Mapping[str, str] = {
    ".py": "python",
    ".ts": "typescript",
    ".tsx": "tsx",
    ".js": "javascript",
    ".jsx": "tsx",
    ".go": "go",
    ".rs": "rust",
}


@cache
def get_parser(language_id: str) -> Parser | None:
    """Return a cached ``Parser`` for *language_id*, or None when unknown or unloadable."""
    spec = LANGUAGE_SPECS.get(language_id)
    if spec is None:
        return None
    try:
        return Parser(spec.grammar())
    except Exception:  # noqa: BLE001 - a broken grammar install means "no parser"
        return None


@cache
def compiled_query(language_id: str, query: str) -> Query:
    """Compile *query* once for *language_id*; callers own the parser-availability check."""
    parser = get_parser(language_id)
    assert parser is not None
    assert parser.language is not None
    return Query(parser.language, query)
