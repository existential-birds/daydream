"""Deterministic stack routing for changed files.

Order: bounded local JS/TS evidence, Markdown pinning, extension lookup, config
promotion, nearest ancestor, then generic on ambiguity.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path, PurePosixPath

from daydream_improve.framework_detection import JS_SOURCE_SUFFIXES, FrameworkInspection

# Extension -> stack-key (lowercase, matches the supported built-in stacks).
# This table is about review routing, not syntactic parsing
# (tree_sitter_index.LANGUAGE_BY_SUFFIX serves a different purpose).
_EXT_TO_STACK: dict[str, str] = {
    ".py": "python",
    ".pyi": "python",
    ".ex": "elixir",
    ".exs": "elixir",
    ".go": "go",
    ".rs": "rust",
    ".swift": "ios",
}

# Config files promoted only when a co-changed stack file signals ownership.
# filename -> stack-key
_CONFIG_OWNERSHIP_SIGNALS: dict[str, str] = {
    "pyproject.toml": "python",
    "setup.py": "python",
    "setup.cfg": "python",
    "mix.exs": "elixir",
    "go.mod": "go",
    "go.sum": "go",
    "Cargo.toml": "rust",
    "Cargo.lock": "rust",
    "Package.swift": "ios",
}

# Generic-fallback stack key. Not a built-in language stack — it is a synthetic
# bucket signalling "run the native generic review agent".
GENERIC_STACK = "generic"


@dataclass
class StackAssignment:
    """Nonempty file scope; only generic may mark an entirely docs-only diff."""

    stack_name: str
    files: list[str] = field(default_factory=list)
    is_docs_only: bool = False


def _ext(path: str) -> str:
    """Return lowercase suffix of ``path`` (empty string if none)."""
    return PurePosixPath(path).suffix.lower()


def _basename(path: str) -> str:
    """Return the final path component of ``path``."""
    return PurePosixPath(path).name


def _is_config_generic_default(path: str) -> bool:
    """Config / infra files that route to generic unless promoted (D-13).

    Root ``Makefile``/JSON is repository infrastructure; JS project configs use local evidence instead.
    """
    suffix, base = _ext(path), _basename(path)
    root_level = PurePosixPath(path).parent == PurePosixPath(".")
    return (
        suffix in {".yaml", ".yml", ".toml"}
        or base == "Dockerfile"
        or (root_level and (base == "Makefile" or suffix == ".json"))
        or (path.startswith("scripts/") and suffix in {".mjs", ".cjs"})
    )


def _nearest_ancestor_stack(path: str, assigned: dict[str, str]) -> str | None:
    """The non-generic stack of the deepest ancestor holding assigned siblings (D-12); ``None`` on ambiguity."""
    for parent in PurePosixPath(path).parents:
        ancestor = str(parent)
        prefix = ancestor + "/" if ancestor and ancestor != "." else ""
        stacks_here = {
            stack
            for file_path, stack in assigned.items()
            if file_path != path and stack != GENERIC_STACK and file_path.startswith(prefix)
        }
        if stacks_here:
            return next(iter(stacks_here)) if len(stacks_here) == 1 else None
    return None


def _direct_stack(path: str, inspection: FrameworkInspection) -> str | None:
    """Unambiguous routing: JS evidence, .md pinning (D-14), extension (D-11), config default (D-13)."""
    base, suffix = _basename(path), _ext(path)
    if suffix in JS_SOURCE_SUFFIXES:
        return inspection.source_stack(path)
    if base in {"package.json", "tsconfig.json"}:
        return inspection.config_stack(path)
    if suffix == ".md" or _is_config_generic_default(path) or base in _CONFIG_OWNERSHIP_SIGNALS:
        return GENERIC_STACK
    return _EXT_TO_STACK.get(suffix)


def _ambiguous_stack(path: str, present: set[str], assigned: dict[str, str]) -> str:
    """D-12: the single present stack, generic when none, else the nearest unambiguous ancestor."""
    if len(present) <= 1:
        return next(iter(present), GENERIC_STACK)
    return _nearest_ancestor_stack(path, assigned) or GENERIC_STACK


def detect_stacks(changed_files: list[str], *, target_dir: Path | None = None) -> list[StackAssignment]:
    """Route changed POSIX paths; return nonempty language scopes alphabetically, then generic."""
    inspection = FrameworkInspection(target_dir)
    assigned: dict[str, str] = {}
    ambiguous: list[str] = []
    for path in sorted(set(changed_files)):
        stack = _direct_stack(path, inspection)
        if stack is None:
            ambiguous.append(path)
        else:
            assigned[path] = stack
    # Promote config files whose owner stack is present in the diff (D-13).
    present = {stack for stack in assigned.values() if stack != GENERIC_STACK}
    for path in assigned:
        owner = _CONFIG_OWNERSHIP_SIGNALS.get(_basename(path), "")
        if owner in present:
            assigned[path] = owner
    for path in ambiguous:
        assigned[path] = _ambiguous_stack(path, present, assigned)
    groups: dict[str, list[str]] = {}
    for path, stack in assigned.items():
        groups.setdefault(stack, []).append(path)
    results = [
        StackAssignment(stack, sorted(files), all(_ext(f) == ".md" for f in files))
        for stack, files in sorted(groups.items())
        if stack != GENERIC_STACK
    ]
    if GENERIC_STACK in groups:
        # Only a wholly docs-only diff flags the generic bucket (D-20), never a mixed one.
        docs_only = not results and all(_ext(f) == ".md" for f in groups[GENERIC_STACK])
        results.append(StackAssignment(GENERIC_STACK, sorted(groups[GENERIC_STACK]), docs_only))
    return results
