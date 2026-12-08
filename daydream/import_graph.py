"""Changed-file import graphs for Python, TypeScript, Go and Rust.

Parsing/grammar failures and timeouts leave a file without edges. Callers also
guard unsafe tree-sitter installations.
"""

from __future__ import annotations

import time
from pathlib import Path, PurePosixPath

from daydream.repository_paths import git_observed_path_is_confined
from daydream.tree_sitter_index import LANGUAGE_BY_SUFFIX, file_index

# Candidate module suffixes by importer suffix; JavaScript specifiers are not resolved, so ``.js`` adds no edges.
_CANDIDATES = {".py": (".py", "/__init__.py"), ".go": (".go",), ".rs": (".rs", "/mod.rs"),
               **dict.fromkeys((".ts", ".tsx", ".jsx"), (".ts", ".tsx", ".jsx", "/index.ts", "/index.tsx",
                                                         "/index.jsx"))}
_GRAPH_BUILD_WALL_BUDGET_S = 5.0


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
    separator = "." if suffix == ".py" else "/"
    parts = [part for part in module.lstrip("/").replace("::", "/").split(separator) if part]
    if suffix == ".rs":
        parts = [part for part in parts if part not in {"crate", "self", "super"}][:1]
    if not parts or suffix not in _CANDIDATES:
        return []
    base = [part for part in PurePosixPath(file).parent.parts if part != "."]
    base = base[:len(base) - max(0, dots - 1)] if dots else []
    stem = "/".join([*base, *parts])
    return [stem + candidate for candidate in _CANDIDATES[suffix]]


def _file_imports(repo_root: Path, file: str) -> tuple[str, ...] | None:
    """Imports of a supported, readable *file*; None when it cannot be indexed."""
    suffix = PurePosixPath(file).suffix.lower()
    if suffix not in _CANDIDATES:
        return None
    try:
        source = (repo_root / file).read_bytes()
    except OSError:
        return None
    index = file_index(LANGUAGE_BY_SUFFIX[suffix], source)
    return None if index is None else index.imports


def direct_import_paths(repo: Path, changed_file: str) -> list[str]:
    """Candidate repository paths for every direct import of a confined *changed_file*."""
    if not git_observed_path_is_confined(repo, changed_file):
        return []
    imports = _file_imports(repo, changed_file) or ()
    return [candidate for imp in imports for candidate in _resolve_import(imp, changed_file)]


def _edges(repo_root: Path, file: str, changed: set[str]) -> set[str] | None:
    """The first changed candidate of each import of *file*; None when it cannot be indexed."""
    imports = _file_imports(repo_root, file)
    if imports is None:
        return None
    hits = (next((c for c in _resolve_import(imp, file) if c in changed), None) for imp in imports)
    return {hit for hit in hits if hit is not None}


def build_import_graph_with_status(changed_files: list[str], repo_root: Path) -> tuple[dict[str, set[str]], bool]:
    """Return ``(graph, complete)`` for changed files within a five-second wall budget.

    ``complete`` is ``True`` only when every file in *changed_files* had a supported grammar, an
    available parser and query, succeeded reading its bytes, and finished within the wall budget.
    """
    changed, graph, complete = set(changed_files), dict[str, set[str]](), True
    deadline = time.monotonic() + _GRAPH_BUILD_WALL_BUDGET_S
    for index, file in enumerate(changed_files):
        edges = None if time.monotonic() > deadline else _edges(repo_root, file, changed)
        graph[file], complete = edges or set(), complete and edges is not None
        if time.monotonic() > deadline:
            return graph, complete and index + 1 == len(changed_files)
    return graph, complete
