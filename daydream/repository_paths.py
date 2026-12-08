"""Shared path grammar, filesystem confinement, and lexical test-path detection.

Model-produced paths are untrusted. Core review and improve share these rules;
Git-observed paths, including a finding's file from the captured change and a diagram
citation that exactly names a file Git observed, skip the grammar:
``git_observed_path_is_confined`` refuses only absolute, empty, dot, dot-dot or NUL
spellings and symlink crossings (a leaf symlink only without allow_leaf_symlink)."""

from __future__ import annotations

import posixpath
import re
from collections.abc import Sequence
from pathlib import Path, PurePosixPath
from typing import Any

# No shell or pathspec expansion characters ($, backtick, * ? [ ], braces) in a path no host observed.
_SEG_NONDOT = r"[\w #%~!&()+\-@]"               # non-dot segment char, no $/backtick
_SEG_CHAR   = r"[\w .#%~!&()+\-@]"              # segment char incl. dot
_PATH_SEGMENT = (
    rf"(?:{_SEG_NONDOT}{_SEG_CHAR}*"
    rf"|\.{_SEG_NONDOT}{_SEG_CHAR}*"            # single leading dot + non-dot body (.foo)
    rf"|\.\.{_SEG_CHAR}+)")            # two leading dots + >=1 char (..cache, ...)
# Anchor-free grammar core shared by every schema: one or more segments. Consumers layer
# ^/$ anchors and the optional "./" prefix per alternative, so a relative-only prefix cannot
# leak into an absolute alternative (e.g. WORKING_DIRECTORY_SCHEMA's "/…" form).
REPOSITORY_FILE_PATH_SEGMENTS = rf"{_PATH_SEGMENT}(?:/{_PATH_SEGMENT})*"
_FILE_PATTERN = rf"^(?:\./)?{REPOSITORY_FILE_PATH_SEGMENTS}$"
_SCOPE_PATTERN = rf"^(?:\./)?{REPOSITORY_FILE_PATH_SEGMENTS}/?$"

# POSIX PATH_MAX (4096) is a byte budget; the lexical gates measure UTF-8 bytes.
REPOSITORY_FILE_PATH_MAX_LENGTH = 4096

# Conventional test-directory names, matched case-insensitively against parent segments.
_TEST_DIRECTORY_NAMES = {"__tests__", "spec", "specs", "test", "tests"}

# \A/\Z are not ECMA-262-valid (Codex/OpenAI strict mode rejects them), so the schemas
# anchor with ^/$. Python's $ also matches before a trailing newline, so the fullmatch
# lexical gates below, not the schemas, are the enforcement point.
REPOSITORY_FILE_PATH_SCHEMA: dict[str, Any] = {
    "type": "string", "minLength": 1, "maxLength": REPOSITORY_FILE_PATH_MAX_LENGTH, "pattern": _FILE_PATTERN,
}
DIRECTORY_SCOPE_SCHEMA: dict[str, Any] = {
    "type": "string", "minLength": 1, "maxLength": REPOSITORY_FILE_PATH_MAX_LENGTH, "pattern": _SCOPE_PATTERN,
}
_REPOSITORY_FILE_PATH = re.compile(_FILE_PATTERN)
_DIRECTORY_SCOPE = re.compile(_SCOPE_PATTERN)


class InvalidRepositoryFilePath(ValueError):
    """Unsafe model-authored path; errors never reflect untrusted control characters."""


def _valid_lexical(value: str, pattern: re.Pattern[str]) -> bool:
    """Return whether ``value`` fits the byte budget and *pattern* grammar."""
    try:
        encoded = value.encode("utf-8")
    except UnicodeEncodeError:
        return False
    return len(encoded) <= REPOSITORY_FILE_PATH_MAX_LENGTH and bool(pattern.fullmatch(value))


def valid_repository_file_path(value: str) -> bool:
    """Return whether ``value`` has the safe repository-file grammar."""
    return _valid_lexical(value, _REPOSITORY_FILE_PATH)


def strip_dot_slash(value: str) -> str:
    """Normalize the one allowed ./ prefix to match reviewed paths and receipts."""
    return value[2:] if value.startswith("./") else value


def canonicalize_repository_file_path(repo: Path, value: object) -> str:
    """Validate a model path and strip only its optional ./ prefix.

    Reject absolute paths, traversal, malformed values, and current symlink crossings
    with a non-reflective error."""
    if not isinstance(value, str) or not valid_repository_file_path(value):
        raise InvalidRepositoryFilePath("invalid repository file path")
    canonical = strip_dot_slash(value)
    if not canonical or not path_is_confined(repo, canonical):
        raise InvalidRepositoryFilePath("invalid repository file path")
    return canonical


def valid_git_observed_path(value: object) -> bool:
    """Return whether ``value`` is a legal relative Git name: no absolute, NUL, empty, ``.`` or ``..`` part."""
    return (isinstance(value, str) and "\0" not in value and not value.startswith("/")
            and all(part not in {"", ".", ".."} for part in value.split("/")))


def valid_directory_scope_lexical(value: str) -> bool:
    """Return whether ``value`` is a safe file-or-directory scope."""
    return _valid_lexical(value, _DIRECTORY_SCOPE)


def _confined(repo: Path, parts: Sequence[str]) -> bool:
    """The one confinement check: walk *parts* below *repo*, then require resolved containment.

    The walk rejects a symlink component or an inspection failure and stops at the first
    nonexistent component, leaving the nonexistent suffix to the containment check."""
    root = repo.resolve()
    candidate = repo
    try:
        for part in parts:
            candidate /= part
            if candidate.is_symlink():
                return False
            if not candidate.exists():
                break
        return candidate.resolve(strict=False).is_relative_to(root)
    except OSError:
        return False


def _repo_relative_parts(parts: tuple[str, ...], repo: Path) -> tuple[str, ...] | None:
    """Strip the unresolved or resolved repo prefix; return None if neither matches."""
    for base in (PurePosixPath(repo).parts, PurePosixPath(str(repo.resolve())).parts):
        if parts[: len(base)] == base:
            return parts[len(base) :]
    return None


def git_observed_path_is_confined(repo: Path, value: str, *, allow_leaf_symlink: bool = False) -> bool:
    """Confine a Git-observed path without applying the narrower model-output grammar.

    Reject absolute/NUL/empty/dot/parent components and current symlink crossings.
    allow_leaf_symlink checks only parents for callers that inspect/replace the leaf."""
    if not valid_git_observed_path(value):
        return False
    parts = value.split("/")
    return _confined(repo, parts[:-1] if allow_leaf_symlink else parts)


def path_is_confined(repo: Path, value: str, *, directory_scope: bool = False, allow_absolute: bool = False) -> bool:
    """Check a model-authored path's grammar, component symlinks and final root containment.

    Allowed absolute paths skip the relative grammar and walk only components at/below
    the repo root: walking from ``/`` would reject symlinked ancestors such as macOS /tmp,
    which the final containment check adjudicates instead."""
    if value == ".":
        return _confined(repo, ())
    absolute = allow_absolute and value.startswith("/")
    lexical = valid_directory_scope_lexical if directory_scope else valid_repository_file_path
    if not absolute and not lexical(value):
        return False
    parts = PurePosixPath(value.rstrip("/")).parts
    stripped = _repo_relative_parts(parts, repo) if absolute else None
    return _confined(repo, parts if stripped is None else stripped)


def canonicalize_directory_scope(value: str) -> str:
    """Canonicalize the lossless scope spelling differences."""
    return strip_dot_slash(value.rstrip("/"))


def canonicalize_working_directory(repo: Path, value: str) -> str:
    """Normalize an already-confined absolute or relative directory to repo-relative POSIX.

    Confinement-checked ``..`` segments name in-repo directories, so they collapse
    lexically onto one dedup key; an absolute spelling outside the repo (unreachable
    for confined callers) is returned unchanged."""
    if not value.startswith("/"):
        return canonicalize_directory_scope(value)
    remainder = _repo_relative_parts(PurePosixPath(value.rstrip("/")).parts, repo)
    return value if remainder is None else posixpath.normpath("/".join(remainder)) or "."


def is_test_path(path: str) -> bool:
    """Classify tests lexically; never trust an exploration model’s role annotation.

    Match conventional test directories, test/tests stems, test_/_test names,
    Test/Tests camel-case suffixes, and .test./.spec. infixes. Only camel-case suffixes
    retain case sensitivity. Review and improve gates share this policy."""
    candidate = Path(path)
    parts = {part.casefold() for part in candidate.parts[:-1]}
    name = candidate.name.casefold()
    stem = candidate.stem.casefold()
    return bool(parts & _TEST_DIRECTORY_NAMES) or (
        stem in {"test", "tests"}
        or stem.startswith("test_")
        or stem.endswith("_test")
        or candidate.stem.endswith(("Test", "Tests"))
        or ".test." in name
        or ".spec." in name
    )

