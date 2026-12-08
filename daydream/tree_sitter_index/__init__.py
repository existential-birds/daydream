"""Static imports, definitions and statement classification for Python, TS/JS, Go, and Rust.

Unknown languages, unreadable files, and parse failures yield empty results."""

from .index import (
    FileAstIndex as FileAstIndex,
    StatementLines as StatementLines,
    branch_statement_lines as branch_statement_lines,
    definitions_in_file as definitions_in_file,
    definitions_in_source as definitions_in_source,
    file_index as file_index,
    import_line_ranges as import_line_ranges,
    is_branch_line as is_branch_line,
    is_executable_statement_line as is_executable_statement_line,
    is_terminal_line as is_terminal_line,
    language_for_path as language_for_path,
)
from .languages import (
    LANGUAGE_BY_SUFFIX as LANGUAGE_BY_SUFFIX,
    LANGUAGE_SPECS as LANGUAGE_SPECS,
    TERMINAL_MACRO_NAMES as TERMINAL_MACRO_NAMES,
    LanguageSpec as LanguageSpec,
    get_parser as get_parser,
)
