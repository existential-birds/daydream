"""Static imports, definitions and statement classification for Python, TS/JS, Go, and Rust.

Unknown languages, unreadable files, and parse failures yield empty results."""

from .runtime import (
    LANGUAGES as LANGUAGES,
    definitions_in_file as definitions_in_file,
    definitions_in_source as definitions_in_source,
    extract_imports as extract_imports,
    get_parser as get_parser,
    import_line_ranges as import_line_ranges,
    language_for_path as language_for_path,
)
from .statements import (
    TERMINAL_MACRO_NAMES as TERMINAL_MACRO_NAMES,
    branch_statement_lines as branch_statement_lines,
    is_branch_line as is_branch_line,
    is_executable_statement_line as is_executable_statement_line,
    is_terminal_line as is_terminal_line,
)
