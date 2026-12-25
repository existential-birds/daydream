"""Pure stdlib import path resolution for Python, TS/JS, Go and Rust."""

from __future__ import annotations

import ast
import posixpath
from pathlib import PurePosixPath
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from collections.abc import Mapping

# Candidate tails by importer suffix, then by what a specifier names: an extension, "/" for a directory, else "".
_TS, _TSX = (".ts", ".tsx", ".d.ts", ".js", ".jsx"), (".tsx", ".ts", ".d.ts", ".jsx", ".js")
_MTS, _CTS = (".mts", ".d.mts", ".mjs"), (".cts", ".d.cts", ".cjs")
_INDEX = tuple(f"/index{ext}" for ext in (*_TS, ".mjs", ".cjs"))
_TS_TAILS: Mapping[str, tuple[str, ...]] = {
    **{ext: (ext,) for ext in (".ts", ".tsx", ".mts", ".cts")},
    ".js": _TS,
    ".jsx": _TSX,
    ".mjs": _MTS,
    ".cjs": _CTS,
    "/": _INDEX,
    "": (*_TS, *_INDEX),
}
CANDIDATE_TAILS: Mapping[str, Mapping[str, tuple[str, ...]]] = {
    ".py": {"": (".py", "/__init__.py")},
    ".go": {"": (".go",)},
    ".rs": {"": (".rs", "/mod.rs")},
    **dict.fromkeys((".ts", ".tsx", ".mts", ".cts", ".js", ".jsx", ".mjs", ".cjs"), _TS_TAILS),
}


def resolve_import(import_str: str, file: str) -> list[str]:
    """Candidate repository paths of one import; relative dots and ``..`` resolve from the importer's package.

    TypeScript/JavaScript specifiers follow TS extension substitution plus bundler ``index.{mjs,cjs}``;
    named ``.ts``/``.tsx``/``.d.ts`` stay exact; Rust resolves its first non-prefix module.
    """
    suffix, text = PurePosixPath(file).suffix.lower(), import_str.strip()
    if text.startswith("from ") and " import " in text:
        text = text[len("from "):text.index(" import ")].strip()
    module = text.lstrip(".")
    dots = len(text) - len(module)
    parts = [part for part in module.lstrip("/").replace("::", "/").split("." if suffix == ".py" else "/") if part]
    if suffix == ".rs":
        parts = [part for part in parts if part not in {"crate", "self", "super"}][:1]
    base = [part for part in PurePosixPath(file).parent.parts if part != "."]
    stem = posixpath.normpath("/".join([*(base if dots else []), *[".."] * max(0, dots - 1), *parts]))
    tails, last = CANDIDATE_TAILS.get(suffix, {}), text.rsplit("/", 1)[-1]
    named = "/" if text and last in {"", ".", ".."} else next((ext for ext in tails if ext and stem.endswith(ext)), "")
    if f"{stem}/".startswith("../") or not (parts or named == "/"):
        return []
    return [posixpath.normpath(stem.removesuffix(named) + tail) for tail in tails.get(named, ())]


def _py_candidates(parts: list[str]) -> list[str]:
    stem = "/".join(parts)
    return [f"{stem}.py", f"{stem}/__init__.py"]


def _import_from_candidates(node: ast.ImportFrom, base: tuple[str, ...]) -> list[str]:
    if node.level - 1 > len(base):
        return []
    anchor = list(base[:len(base) - (node.level - 1)]) if node.level > 0 else []
    prefix = [*anchor, *node.module.split(".")] if node.module else anchor
    subs = [path for alias in node.names if alias.name != "*" for path in _py_candidates([*prefix, alias.name])]
    if node.module:
        return [*_py_candidates(prefix), *subs]
    return [*subs, "/".join([*anchor, "__init__.py"])] if anchor else subs


def python_import_paths(file: str, source: bytes) -> list[str] | None:
    """Candidate repository paths for every import in Python *source*, or ``None`` on decode/syntax error."""
    try:
        tree = ast.parse(source.decode("utf-8"))
    except (SyntaxError, UnicodeDecodeError, ValueError):
        return None
    base = tuple(part for part in PurePosixPath(file).parent.parts if part != ".")
    candidates: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                candidates.extend(_py_candidates(alias.name.split(".")))
        elif isinstance(node, ast.ImportFrom):
            candidates.extend(_import_from_candidates(node, base))
    return list(dict.fromkeys(candidates))
