"""Bounded, local framework evidence for JavaScript/TypeScript review routing.

Only React has a built-in framework reviewer. All other, conflicting, unavailable,
or unsupported evidence deliberately selects the generic reviewer.
"""

from __future__ import annotations

import fnmatch
import json
import os
import re
from pathlib import Path, PurePosixPath
from typing import TYPE_CHECKING, Any

import yaml

from daydream.tree_sitter_index import file_index

if TYPE_CHECKING:
    from tree_sitter import Node

_MAX_SOURCE_FILES = 256
_MAX_SOURCE_BYTES = 256 * 1024
_MAX_METADATA_FILES = 128
_MAX_METADATA_BYTES = 64 * 1024
_MAX_TOTAL_BYTES = 4 * 1024 * 1024
JS_SOURCE_SUFFIXES = frozenset({".js", ".jsx", ".ts", ".tsx", ".mts", ".cts", ".mjs", ".cjs"})
_JSON_COMMENTS = re.compile(r'("(?:\\.|[^"\\])*")|//[^\n\r]*|/\*[\s\S]*?\*/')
_JSON_TRAILING_COMMAS = re.compile(r'("(?:\\.|[^"\\])*")|,\s*(?=[}\]])')
_JSX_PRAGMA = re.compile(r"@jsx(ImportSource|Runtime|Factory)?\s+([^\s*]+)")
_FRAMEWORKS: tuple[tuple[str, set[str], tuple[str, ...]], ...] = (
    ("react", {"react", "react-dom", "react-native"}, ("react/", "react-dom/")),
    ("angular", set(), ("@angular/",)),
    ("vue", {"vue"}, ("vue/", "@vue/")),
    ("svelte", {"svelte"}, ("svelte/",)),
    (
        "other-jsx",
        {"preact", "solid-js", "inferno", "@builder.io/qwik", "@stencil/core"},
        ("preact/", "solid-js/", "inferno/", "@builder.io/qwik/"),
    ),
)
_REACT_JSX_MODES = frozenset({"react", "react-jsx", "react-jsxdev", "react-native"})
_JSX_NODES = frozenset({"jsx_element", "jsx_self_closing_element", "jsx_fragment"})
_IMPORT_NODES = frozenset({"import_statement", "import_require_clause", "export_statement"})
_STRICT_JSON = frozenset({"pnpm-workspace.yaml", "package.json"})


def _framework(module: str) -> str | None:
    for name, exact, prefixes in _FRAMEWORKS:
        if module in exact or module.startswith(prefixes):
            return name
    return "other-jsx" if module.endswith(("/jsx-runtime", "/jsx-dev-runtime")) else None


def _runtime(module: str) -> str:
    return _framework(module) or "other-jsx"


def _factory(value: str) -> str:
    return "react" if value.split(".", maxsplit=1)[0] == "React" else "other-jsx"


def _parse_metadata(name: str, text: str) -> dict[str, Any] | None:
    if name not in _STRICT_JSON:
        # tsconfig accepts JSON comments/trailing commas; preserve quoted bytes.
        text = _JSON_COMMENTS.sub(lambda match: match.group(1) or " ", text)
        text = _JSON_TRAILING_COMMAS.sub(lambda match: match.group(1) or "", text)
    try:
        value = yaml.safe_load(text) if name == "pnpm-workspace.yaml" else json.loads(text)
    except yaml.YAMLError, ValueError, RecursionError:
        return None
    return value if isinstance(value, dict) else None


def _dependencies(package: dict[str, Any]) -> set[str] | None:
    keys = ("dependencies", "devDependencies", "peerDependencies", "optionalDependencies")
    groups = [package.get(key, {}) for key in keys]
    if not all(isinstance(group, dict) for group in groups):
        return None
    pairs = [pair for group in groups for pair in group.items()]
    if not all(isinstance(name, str) and isinstance(version, str) for name, version in pairs):
        return None
    return {framework for name, _ in pairs if (framework := _framework(name)) is not None}


def _jsx_options(options: dict[str, Any]) -> set[str] | None:
    source = options.get("jsxImportSource")
    factories = [options.get(key) for key in ("jsxFactory", "jsxFragmentFactory", "reactNamespace")]
    declared = [value for value in (source, *factories) if value is not None]
    if not all(isinstance(value, str) and value for value in declared):
        return None
    if options.get("jsx") not in {None, "preserve", *_REACT_JSX_MODES}:
        return None
    found = {_factory(factory) for factory in factories if factory is not None}
    found |= set() if source is None else {_runtime(source)}
    return found or ({"react"} if options.get("jsx") in _REACT_JSX_MODES else set())


def _workspace_pattern(pattern: object) -> str:
    """A safely evaluable workspace pattern, or empty text when fnmatch cannot honour it."""
    # fnmatch does not resolve workspace brace expansion, extglobs, or escapes.
    if not isinstance(pattern, str) or any(c in pattern for c in "{}\\") or re.search(r"[@?!+*]\(", pattern):
        return ""
    pattern = pattern.removeprefix("!").rstrip("/")
    pure = PurePosixPath(pattern)
    return "" if pure.is_absolute() or ".." in pure.parts else pattern


def _workspace_patterns(name: str, metadata: dict[str, Any]) -> object:
    if name == "pnpm-workspace.yaml":
        return metadata.get("packages")
    patterns = metadata.get("workspaces", [])
    return patterns.get("packages") if isinstance(patterns, dict) else patterns


def _workspace_claims(directory: Path, source_dir: Path, patterns: object) -> bool:
    """Whether a workspace declaration at *directory* covers *source_dir* or cannot be evaluated safely."""
    if not isinstance(patterns, list):
        return True
    cleaned = [_workspace_pattern(pattern) for pattern in patterns]
    nested = [
        path.relative_to(directory).as_posix()
        for path in (source_dir, *source_dir.parents)
        if directory in path.parents
    ]
    return "" in cleaned or any(fnmatch.fnmatchcase(rel, pattern) for pattern in cleaned for rel in nested)


def _call_module(node: Node) -> Node | None:
    function, arguments = node.child_by_field_name("function"), node.child_by_field_name("arguments")
    if function is None or function.text not in {b"require", b"import"} or arguments is None:
        return None
    named = arguments.named_children
    return named[0] if len(named) == 1 and named[0].type == "string" else None


def _pragma_framework(kind: str, value: str) -> str | None:
    if kind == "ImportSource":
        return _runtime(value)
    if kind in {"", "Factory"}:
        return _factory(value)
    # A runtime mode alone does not select an import source.
    return None if value in {"automatic", "classic"} else "other-jsx"


def _node_evidence(node: Node) -> set[str]:
    source = node.child_by_field_name("source") if node.type in _IMPORT_NODES else None
    source = _call_module(node) if node.type == "call_expression" else source
    found: set[str | None] = set()
    if source is not None and source.text is not None:
        found.add(_framework(source.text.decode("utf-8")[1:-1]))
    if node.type == "comment" and node.text is not None:
        found |= {_pragma_framework(kind, value) for kind, value in _JSX_PRAGMA.findall(node.text.decode("utf-8"))}
    return {framework for framework in found if framework is not None}


class FrameworkInspection:
    """Per-detection-run reads and budgets; callers inspect changed paths sorted."""

    def __init__(self, target_dir: Path | None) -> None:
        self.root = target_dir.resolve() if target_dir is not None else None
        self._source_count = 0
        self._metadata_count = 0
        self._bytes = 0
        self._metadata: dict[Path, dict[str, Any] | None] = {}
        self._sources: dict[str, str] = {}

    def _safe_path(self, path: Path) -> bool:
        if self.root is None:
            return False
        try:
            parts = path.relative_to(self.root).parts
            linked = any(self.root.joinpath(*parts[: index + 1]).is_symlink() for index in range(len(parts)))
        except OSError, ValueError:
            return False
        return ".." not in parts and not linked

    def _path(self, path: str) -> Path | None:
        relative = PurePosixPath(path)
        if self.root is None or relative.is_absolute() or ".." in relative.parts or "\\" in path:
            return None
        result = self.root.joinpath(*relative.parts)
        return result if self._safe_path(result) else None

    @staticmethod
    def _present(path: Path) -> bool:
        try:
            path.lstat()
        except FileNotFoundError:
            return False
        except OSError:
            pass  # An inaccessible candidate is a boundary, never permission to inherit.
        return True

    def _read(self, path: Path, limit: int) -> str | None:
        if not self._safe_path(path):
            return None
        try:
            # Open without following the final component; parent symlinks were rejected above.
            descriptor = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
            with os.fdopen(descriptor, "rb") as stream:
                before = os.fstat(stream.fileno())
                if not path.is_file() or before.st_size > min(limit, _MAX_TOTAL_BYTES - self._bytes):
                    return None
                content = stream.read(before.st_size)
                self._bytes += len(content)
                after = os.fstat(stream.fileno())
            stable = (len(content), before.st_size, before.st_mtime_ns) == (
                before.st_size,
                after.st_size,
                after.st_mtime_ns,
            )
            return content.decode("utf-8") if stable else None
        except OSError, UnicodeError:
            return None

    def _meta(self, path: Path) -> dict[str, Any] | None:
        if path not in self._metadata:
            text = None
            if self._metadata_count < _MAX_METADATA_FILES:
                self._metadata_count += 1
                text = self._read(path, _MAX_METADATA_BYTES)
            self._metadata[path] = None if text is None else _parse_metadata(path.name, text)
        return self._metadata[path]

    def _owner_at(self, current: Path, source_dir: Path) -> tuple[bool, dict[str, Any] | None]:
        """Whether *current* ends the owner search, and the package metadata it supplies."""
        for name in ("pnpm-workspace.yaml", "package.json"):
            candidate = current / name
            if not self._present(candidate):
                continue
            metadata = self._meta(candidate)
            if metadata is None or _workspace_claims(current, source_dir, _workspace_patterns(name, metadata)):
                return True, None
            if name == "package.json":
                return True, metadata
        return current == self.root, {}

    def _owner(self, directory: Path) -> tuple[Path, dict[str, Any] | None]:
        current = directory
        while not (found := self._owner_at(current, directory))[0]:
            current = current.parent
        return current, found[1]

    def _tsconfig(self, path: Path, seen: frozenset[Path] = frozenset()) -> dict[str, Any] | None:
        metadata = None if path in seen else self._meta(path)
        if metadata is None:
            return None
        extends = metadata.get("extends")
        inherited = {} if extends is None else self._inherited(path, extends, seen)
        local = metadata.get("compilerOptions", {})
        return None if inherited is None or not isinstance(local, dict) else {**inherited, **local}

    def _inherited(self, path: Path, extends: object, seen: frozenset[Path]) -> dict[str, Any] | None:
        # Package specifiers/arrays/remote configs need a resolver; fall back.
        if not isinstance(extends, str) or not extends.startswith("."):
            return None
        parent = Path(os.path.normpath(path.parent / extends))
        parent = parent if parent.suffix == ".json" else Path(f"{parent}.json")
        return self._tsconfig(parent, seen | {path}) if self._safe_path(parent) else None

    def _local_evidence(self, path: Path) -> set[str] | None:
        owner_dir, package = self._owner(path.parent)
        found = None if package is None else _dependencies(package)
        chain = [path.parent, *path.parent.parents]
        chain = chain[: chain.index(owner_dir) + 1] if owner_dir in chain else chain
        nearest = next((directory for directory in chain if self._present(directory / "tsconfig.json")), None)
        if found is None or nearest is None:
            return found
        options = self._tsconfig(nearest / "tsconfig.json")
        runtime = None if options is None else _jsx_options(options)
        return None if runtime is None else found | runtime

    def config_stack(self, path: str) -> str:
        """Use a package/config's own local ownership, never co-changed source."""
        target = self._path(path)
        evidence = None
        if target is not None and self._present(target):
            if target.name == "package.json":
                metadata = self._meta(target)
                evidence = None if metadata is None else _dependencies(metadata)
            elif target.name == "tsconfig.json":
                evidence = self._local_evidence(target)
        return "react" if evidence == {"react"} else "generic"

    def source_stack(self, path: str) -> str:
        """Direct source evidence wins; only actual JSX consults local metadata."""
        if path not in self._sources:
            target, text = self._path(path), None
            budget = self._source_count < _MAX_SOURCE_FILES
            if target is not None and target.suffix.lower() in JS_SOURCE_SUFFIXES and budget:
                self._source_count += 1
                text = self._read(target, _MAX_SOURCE_BYTES)
            evidence = "generic" if target is None or text is None else self._source_evidence(target, text)
            self._sources[path] = evidence
        return self._sources[path]

    def _source_evidence(self, path: Path, text: str) -> str:
        suffix = path.suffix.lower()
        lang = ("typescript" if suffix in {".ts", ".mts", ".cts"}
                else "javascript" if suffix in {".js", ".mjs", ".cjs"}
                else "tsx")
        idx = file_index(lang, text.encode("utf-8"))
        if idx is None or (idx.tree.root_node.has_error if suffix == ".jsx" else idx.has_error):
            return "generic"
        evidence: set[str] = set()
        jsx = False
        nodes = [idx.tree.root_node]
        while nodes:
            node = nodes.pop()
            nodes.extend(node.named_children)
            jsx = jsx or node.type in _JSX_NODES
            evidence |= _node_evidence(node)
        if not evidence and jsx:
            evidence = self._local_evidence(path) or set()
        return "react" if evidence == {"react"} else "generic"
