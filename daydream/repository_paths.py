"""Shared path grammar, filesystem confinement, and lexical test-path detection.

Model-produced paths are untrusted. Core review and improve share these rules;
Git-observed paths, including a finding's file from the captured change, skip the grammar:
``git_observed_path_is_confined`` refuses only absolute, empty, dot, dot-dot or NUL
spellings and symlink crossings (a leaf symlink only without allow_leaf_symlink)."""

from __future__ import annotations

import posixpath
import re
from pathlib import Path, PurePosixPath
from typing import TYPE_CHECKING, Annotated

from pydantic import Field

if TYPE_CHECKING:
    from collections.abc import Sequence

# No shell or pathspec expansion characters ($, backtick, * ? [ ], braces) in a path no host observed.
_SEG_NONDOT = r"[\w #%~!&()+\-@]"
_SEG_CHAR = r"[\w .#%~!&()+\-@]"
# A segment is a non-dot start, a single dot plus a non-dot body (.foo), or two dots plus >=1 char (..cache).
_PATH_SEGMENT = rf"(?:{_SEG_NONDOT}{_SEG_CHAR}*|\.{_SEG_NONDOT}{_SEG_CHAR}*|\.\.{_SEG_CHAR}+)"
# Anchor-free grammar core: model schemas layer their own ^/$ anchors and optional "./" prefix
# (\A/\Z are not ECMA-262-valid), so the fullmatch gates below are the enforcement point.
REPOSITORY_FILE_PATH_SEGMENTS = rf"{_PATH_SEGMENT}(?:/{_PATH_SEGMENT})*"
_REPOSITORY_FILE_PATH = re.compile(rf"(?:\./)?{REPOSITORY_FILE_PATH_SEGMENTS}")
_DIRECTORY_SCOPE = re.compile(rf"(?:\./)?{REPOSITORY_FILE_PATH_SEGMENTS}/?")
# POSIX PATH_MAX (4096) is a byte budget; the lexical gates measure UTF-8 bytes.
REPOSITORY_FILE_PATH_MAX_LENGTH = 4096
type RepoPath = Annotated[str, Field(min_length=1, max_length=REPOSITORY_FILE_PATH_MAX_LENGTH)]
_TEST_DIRECTORY_NAMES = {"__tests__", "spec", "specs", "test", "tests"}
# Security- and deployment-critical paths that automated skippers must never pre-skip (matched lowercase).
HARD_DENY_GLOBS: tuple[str, ...] = (
    "**/auth/**", "**/authentication/**", "**/authorization/**", "**/oauth/**", "**/jwt/**", "**/rbac/**",
    "**/acl/**", "**/crypto/**", "**/cryptography/**", "**/security/**", "**/secret*", "**/secret/**",
    "**/secrets/**", "**/permission/**", "**/permissions/**", ".github/workflows/**", "**/dockerfile*",
    "**/migrations/**", "**/*.sql", "**/terraform/**", "**/*.tf", "**/k8s/**", "**/helm/**",
)
_HARD_DENY_STEM_TOKENS = frozenset({
    "auth", "authentication", "authorization", "oauth", "jwt", "rbac", "acl",
    "crypto", "cryptography", "security", "secret", "secrets", "permission", "permissions",
})
_NON_ALNUM_RE = re.compile(r"[^a-z0-9]+")


class InvalidRepositoryFilePath(ValueError):
    """Unsafe model-authored path; errors never reflect untrusted control characters."""


def _valid_lexical(value: str, pattern: re.Pattern[str]) -> bool:
    try:
        encoded = value.encode("utf-8")
    except UnicodeEncodeError:
        return False
    return len(encoded) <= REPOSITORY_FILE_PATH_MAX_LENGTH and bool(pattern.fullmatch(value))


def valid_repository_file_path(value: str) -> bool:
    return _valid_lexical(value, _REPOSITORY_FILE_PATH)


def strip_dot_slash(value: str) -> str:
    """Normalize the one allowed ./ prefix to match reviewed paths and receipts."""
    return value.removeprefix("./")


def canonicalize_repository_file_path(repo: Path, value: object) -> str:
    """Validate a model path and strip only its optional ./ prefix, with a non-reflective error."""
    if not isinstance(value, str) or not valid_repository_file_path(value) or not path_is_confined(repo, value):
        raise InvalidRepositoryFilePath("invalid repository file path")
    return strip_dot_slash(value)


def _confined(repo: Path, parts: Sequence[str]) -> bool:
    """The one confinement check: walk *parts* below *repo*, then require resolved containment.

    The walk rejects a symlink component or an inspection failure and stops at the first
    nonexistent component, leaving the nonexistent suffix to the containment check."""
    candidate = repo
    try:
        for part in parts:
            candidate /= part
            if candidate.is_symlink():
                return False
            if not candidate.exists():
                break
        return candidate.resolve(strict=False).is_relative_to(repo.resolve())
    except OSError:
        return False


def _repo_relative_parts(parts: tuple[str, ...], repo: Path) -> tuple[str, ...] | None:
    for base in (PurePosixPath(repo).parts, PurePosixPath(str(repo.resolve())).parts):
        if parts[: len(base)] == base:
            return parts[len(base) :]
    return None


def git_observed_path_is_confined(repo: Path, value: str, *, allow_leaf_symlink: bool = False) -> bool:
    """Confine a Git-observed path without the model-output grammar; allow_leaf_symlink checks only parents."""
    parts = value.split("/")
    if "\0" in value or value.startswith("/") or any(part in {"", ".", ".."} for part in parts):
        return False
    return _confined(repo, parts[:-1] if allow_leaf_symlink else parts)


def path_is_confined(repo: Path, value: str, *, directory_scope: bool = False, allow_absolute: bool = False) -> bool:
    """Check a model-authored path's grammar, component symlinks and final root containment.

    Allowed absolute paths skip the relative grammar and walk only components at/below
    the repo root: walking from ``/`` would reject symlinked ancestors such as macOS /tmp,
    which the final containment check adjudicates instead."""
    if value == ".":
        return _confined(repo, ())
    absolute = allow_absolute and value.startswith("/")
    if not absolute and not _valid_lexical(value, _DIRECTORY_SCOPE if directory_scope else _REPOSITORY_FILE_PATH):
        return False
    parts = PurePosixPath(value.rstrip("/")).parts
    stripped = _repo_relative_parts(parts, repo) if absolute else None
    return _confined(repo, parts if stripped is None else stripped)


def canonicalize_directory_scope(value: str) -> str:
    return strip_dot_slash(value.rstrip("/"))


def canonicalize_working_directory(repo: Path, value: str) -> str:
    """Normalize an already-confined absolute or relative directory to repo-relative POSIX.

    Confinement-checked ``..`` segments collapse lexically onto one dedup key; an absolute
    spelling outside the repo (unreachable for confined callers) is returned unchanged."""
    if not value.startswith("/"):
        return canonicalize_directory_scope(value)
    remainder = _repo_relative_parts(PurePosixPath(value.rstrip("/")).parts, repo)
    return value if remainder is None else posixpath.normpath("/".join(remainder)) or "."


def is_test_path(path: str) -> bool:
    """Classify tests lexically; never trust an exploration model's role annotation.

    Match conventional test directories, test/tests stems, test_/_test names, Test/Tests
    camel-case suffixes (the only case-sensitive rule), and .test./.spec. infixes."""
    candidate = Path(path)
    stem, name = candidate.stem.casefold(), candidate.name.casefold()
    return bool({part.casefold() for part in candidate.parts[:-1]} & _TEST_DIRECTORY_NAMES) or (
        stem in {"test", "tests"}
        or stem.startswith("test_")
        or stem.endswith("_test")
        or candidate.stem.endswith(("Test", "Tests"))
        or ".test." in name
        or ".spec." in name
    )


def path_is_hard_denied(path: str) -> bool:
    """Return True if *path* is empty or matches a security- or deployment-critical glob or path token."""
    normalized = PurePosixPath(path.replace("\\", "/").strip().lstrip("/").lower())
    segments = (*normalized.parts[:-1], normalized.stem)
    return (
        str(normalized) == "."
        or any(normalized.full_match(pattern) for pattern in HARD_DENY_GLOBS)
        or any(set(_NON_ALNUM_RE.split(segment)) & _HARD_DENY_STEM_TOKENS for segment in segments)
    )


def safe_frozen_path(repo: Path, raw_path: str) -> str | None:
    """Validate and confine a non-hard-denied repository path."""
    norm = strip_dot_slash(raw_path)
    ok = (valid_repository_file_path(norm) and not path_is_hard_denied(norm)
          and git_observed_path_is_confined(repo, norm))
    return norm if ok else None


def conventional_test_paths(file_path: str) -> tuple[str, ...]:
    """Generate conventional test-file counterpart paths for a changed source file."""
    posix = PurePosixPath(file_path)
    suffix, stem = posix.suffix.lower(), posix.stem
    parent = "" if str(posix.parent) == "." else f"{posix.parent}/"
    if suffix == ".py" and not stem.startswith("test_") and not stem.endswith("_test"):
        nested = [f"tests/{parent.split('/', 1)[1]}test_{stem}.py"] if parent.count("/") > 1 else []
        candidates = [f"tests/test_{stem}.py", f"{parent}test_{stem}.py", f"{parent}tests/test_{stem}.py", *nested]
    elif suffix in {".ts", ".tsx", ".mts", ".cts", ".js", ".jsx", ".mjs", ".cjs"} and not stem.endswith(
        (".test", ".spec")
    ):
        candidates = [f"{parent}{stem}.test{suffix}", f"{parent}{stem}.spec{suffix}",
                      f"{parent}__tests__/{stem}.test{suffix}"]
    elif suffix in {".go", ".rs"} and not stem.endswith("_test"):
        candidates = [f"{parent}{stem}_test.go"] if suffix == ".go" else [f"tests/{stem}_test.rs", f"tests/{stem}.rs"]
    else:
        return ()
    return tuple(dict.fromkeys(candidates))
