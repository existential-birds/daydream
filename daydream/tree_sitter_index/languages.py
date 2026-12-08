"""Declarative per-language grammar, query and node-type tables, and cached parsers.

Validate node names against real grammars before adding them: an unknown name
invalidates the whole query. JS uses the TS grammar and JSX uses TSX.
"""

from __future__ import annotations

import importlib
from dataclasses import dataclass, replace
from functools import cache, cached_property
from typing import TYPE_CHECKING

from tree_sitter import Language, Parser, Query

if TYPE_CHECKING:
    from collections.abc import Callable, Mapping


def _nodes(names: str) -> frozenset[str]:
    return frozenset(names.split())


def _grammar(module: str, factory: str) -> Callable[[], Language]:
    """Defer importing a grammar package until its parser is first requested."""
    return lambda: Language(getattr(importlib.import_module(module), factory)())


@dataclass(frozen=True)
class LanguageSpec:
    """Everything one language contributes: grammar, queries and statement node types.

    ``branch_nodes`` are condition-bearing heads only: ``else`` adds no condition.
    Switch-like ``switch_containers`` count as a branch only when they own none
    of their ``switch_cases``. ``terminal_nodes`` end a path (jumps such as
    ``break`` do not); exit-like calls have no node kind, so they match the text of
    a ``call_nodes`` callee against ``terminal_calls``. ``statement_nodes`` plus the
    branch and terminal nodes start executable statements.
    """

    grammar: Callable[[], Language]
    import_query: str
    definition_query: str
    branch_nodes: frozenset[str]
    switch_containers: frozenset[str]
    switch_cases: frozenset[str]
    terminal_nodes: frozenset[str]
    terminal_calls: frozenset[str]
    statement_nodes: frozenset[str]
    call_nodes: frozenset[str] = frozenset({"call_expression"})

    @cached_property
    def executable_nodes(self) -> frozenset[str]:
        """Node types that start an executable statement."""
        return self.statement_nodes | self.branch_nodes | self.terminal_nodes


# Rust's panic family is a ``macro_invocation``, far too broad on its own
# (``assert!``, ``println!`` and ``vec!`` share it), so its name must match exactly.
TERMINAL_MACRO_NAMES: frozenset[str] = _nodes("panic unreachable todo unimplemented")

_TYPESCRIPT = LanguageSpec(
    grammar=_grammar("tree_sitter_typescript", "language_typescript"),
    import_query="""
(import_statement source: (string) @import)
(call_expression
  function: (identifier) @fn
  arguments: (arguments (string) @import)
  (#eq? @fn "require"))
""",
    # Diagram queries deliberately cover more definitions than the Python one.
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
    branch_nodes=_nodes(
        "if_statement switch_statement switch_case switch_default try_statement catch_clause"
        " finally_clause for_statement for_in_statement while_statement do_statement"
        " ternary_expression optional_chain"
    ),
    switch_containers=_nodes("switch_statement"),
    switch_cases=_nodes("switch_case switch_default"),
    terminal_nodes=_nodes("return_statement throw_statement"),
    terminal_calls=_nodes("process.exit"),
    statement_nodes=_nodes(
        "break_statement class_declaration continue_statement debugger_statement"
        " expression_statement function_declaration function_signature"
        " generator_function_declaration labeled_statement lexical_declaration"
        " method_definition method_signature variable_declaration with_statement"
    ),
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
        branch_nodes=_nodes(
            "if_statement elif_clause for_statement while_statement try_statement except_clause"
            " finally_clause with_statement match_statement case_clause conditional_expression"
            " boolean_operator assert_statement"
        ),
        switch_containers=_nodes("match_statement"),
        switch_cases=_nodes("case_clause"),
        terminal_nodes=_nodes("return_statement raise_statement"),
        terminal_calls=_nodes("sys.exit os._exit exit quit"),
        statement_nodes=_nodes(
            "assert_statement break_statement class_definition continue_statement"
            " delete_statement exec_statement expression_statement function_definition"
            " future_import_statement global_statement import_from_statement import_statement"
            " nonlocal_statement pass_statement print_statement type_alias_statement"
        ),
        call_nodes=_nodes("call"),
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
        branch_nodes=_nodes(
            "if_statement for_statement expression_switch_statement type_switch_statement"
            " select_statement expression_case default_case type_case communication_case"
        ),
        switch_containers=_nodes("expression_switch_statement type_switch_statement select_statement"),
        switch_cases=_nodes("expression_case default_case type_case communication_case"),
        terminal_nodes=_nodes("return_statement"),
        terminal_calls=_nodes("os.Exit panic log.Fatal log.Fatalf log.Panic t.Fatal t.Fatalf"),
        statement_nodes=_nodes(
            "assignment_statement break_statement const_declaration continue_statement"
            " dec_statement defer_statement expression_statement function_declaration"
            " go_statement goto_statement inc_statement labeled_statement method_declaration"
            " send_statement short_var_declaration var_declaration"
        ),
    ),
    "rust": LanguageSpec(
        grammar=_grammar("tree_sitter_rust", "language"),
        import_query="(use_declaration argument: (_) @import)",
        definition_query=" ".join(
            f"({kind}) @def"
            for kind in ("function_item", "function_signature_item", "struct_item", "enum_item",
                         "trait_item", "union_item", "type_item", "mod_item")
        ),
        branch_nodes=_nodes(
            "if_expression match_expression match_arm while_expression for_expression"
            " loop_expression let_condition try_expression"
        ),
        switch_containers=_nodes("match_expression"),
        switch_cases=_nodes("match_arm"),
        terminal_nodes=_nodes("return_expression"),
        terminal_calls=_nodes(
            "std::process::exit process::exit std::process::abort process::abort"
        ),
        statement_nodes=_nodes(
            "expression_statement function_item function_signature_item let_declaration"
        ),
    ),
}

# Definition node type -> diagram kind; unlisted captures are "other".
DEFINITION_KINDS: Mapping[str, str] = {
    **dict.fromkeys(_nodes(
        "function_definition function_declaration generator_function_declaration function_signature"
        " method_definition method_signature method_declaration variable_declarator function_item"
        " function_signature_item"
    ), "function"),
    **dict.fromkeys(_nodes(
        "class_definition class_declaration abstract_class_declaration interface_declaration"
        " enum_declaration struct_item enum_item trait_item union_item"
    ), "class"),
    **dict.fromkeys(_nodes("type_alias_declaration type_spec type_alias type_item"), "type"),
    "mod_item": "module",
}
# The statement holding an import capture: import declarations, and the declaration
# or expression statement around a ``require`` call.
IMPORT_STATEMENT_NODES: frozenset[str] = _nodes(
    "import_statement import_from_statement import_declaration use_declaration"
    " lexical_declaration variable_declaration expression_statement"
)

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
