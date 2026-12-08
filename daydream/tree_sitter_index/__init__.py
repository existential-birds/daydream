"""Static imports and definitions for Python, TS/JS, Go, and Rust.

Unknown languages, unreadable files, and parse failures yield empty results."""

from .index import (
    FileAstIndex as FileAstIndex,
    definitions_in_source as definitions_in_source,
    file_index as file_index,
    import_line_ranges as import_line_ranges,
    language_for_path as language_for_path,
)
from .languages import (
    LANGUAGE_BY_SUFFIX as LANGUAGE_BY_SUFFIX,
    LANGUAGE_SPECS as LANGUAGE_SPECS,
    LanguageSpec as LanguageSpec,
    get_parser as get_parser,
)
