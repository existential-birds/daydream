"""Generated-file and lockfile policy shared by fix confinement and hook globs, and smart-quote scrubbing."""

from __future__ import annotations

import re
import stat
from fnmatch import fnmatchcase
from typing import TYPE_CHECKING

from daydream.diff_parser import parse_diff
from daydream.git.models import GitError
from daydream.git.repo import GitRepo, literal
from daydream.json_utils import atomic_write_bytes

if TYPE_CHECKING:
    from collections.abc import Iterable
    from pathlib import Path

# Lockfiles mapped to the dependency manifests that must stay in sync with them.
_LOCKFILE_MANIFESTS: dict[str, tuple[str, ...]] = {
    "Cargo.lock": ("Cargo.toml",),
    "package-lock.json": ("package.json",),
    "pnpm-lock.yaml": ("package.json",),
    "yarn.lock": ("package.json",),
    "uv.lock": ("pyproject.toml",),
    "poetry.lock": ("pyproject.toml",),
    "go.sum": ("go.mod",),
}
GENERATED_FILE_GLOBS: tuple[str, ...] = (
    *("migrations/*.sql", "*/migrations/*.sql", "alembic/versions/*.py", "migrations/*.py", "*/migrations/*.py"),
    *("*_generated.go", "*_generated.py", "*.pb.go", "*.pb.py"),
    *_LOCKFILE_MANIFESTS,
)
_GENERATED_MARKER = re.compile(r"@generated|Code generated.*DO NOT EDIT\.", re.IGNORECASE)
_HEADER_COMMENT_PREFIXES = ("#", "//", "/*", "*", "--", ";")
# U+201C/U+201D double and U+2018/U+2019 single quotation marks.
_SMART_QUOTES = str.maketrans({"\u201c": '"', "\u201d": '"', "\u2018": "'", "\u2019": "'"})

GENERATED_FILES_PROMPT_RULE = """
Never edit or rewrite an existing generated file. This includes SQL migrations under `migrations/`
(including sqlx, Alembic `versions/`, and Django-style migrations), generated code output (including files
marked `@generated` or `Code generated ... DO NOT EDIT.`), and lockfiles such as `Cargo.lock`,
`package-lock.json`, `pnpm-lock.yaml`, and `uv.lock` where applicable. When a finding legitimately targets
schema behavior, add a NEW migration file such as `migrations/<timestamp>_<name>.sql`; never modify an
existing migration. Do not add, remove, or change dependencies in package manifests, because those changes
require a synchronized lockfile update.
""".strip()


def match_suffix_glob(path: str, globs: tuple[str, ...]) -> str | None:
    """Return the first glob matching *path* or any of its trailing segments."""
    parts = path.replace("\\", "/").lstrip("/").split("/")
    suffixes = ["/".join(parts[index:]) for index in range(len(parts))]
    return next((pattern for pattern in globs if any(fnmatchcase(suffix, pattern) for suffix in suffixes)), None)


def is_generated_file(path: str, content: str | bytes | None = None) -> bool:
    """Match a generated path glob, else a generation marker within the leading comment header."""
    if match_suffix_glob(path, GENERATED_FILE_GLOBS) is not None:
        return True
    text = content.decode("utf-8", errors="replace") if isinstance(content, bytes) else content or ""
    for line in text.splitlines()[:20]:
        stripped = line.strip()
        comment = stripped.startswith(_HEADER_COMMENT_PREFIXES)
        if _GENERATED_MARKER.search(stripped) and (comment or _GENERATED_MARKER.fullmatch(stripped)):
            return True
        if stripped and not comment:
            return False
    return False


def related_manifest_paths(path: str) -> tuple[str, ...]:
    """Return dependency manifests that must stay in sync with *path*'s lockfile."""
    directory, _, filename = path.replace("\\", "/").lstrip("/").rpartition("/")
    prefix = f"{directory}/" if directory else ""
    return tuple(f"{prefix}{manifest}" for manifest in _LOCKFILE_MANIFESTS.get(filename, ()))


def _added_lines(repo: Path, ref: str, paths: list[str]) -> dict[str, set[int]]:
    """Attribute added lines from Git's own unified diff; undecodable output raises GitError."""
    if not paths:
        return {}
    try:
        diff = GitRepo(repo).diff(ref, paths=[literal(p) for p in paths], strict=True)
    except UnicodeDecodeError as exc:
        raise GitError(f"attribution diff against {ref} is not valid UTF-8: {exc}") from exc
    return {path: info.added_lines for path, info in parse_diff(diff).items()}


def _normalized(text: str, added: set[int] | None) -> str:
    """Normalize the 1-based added lines (or the whole text); preserve CRLF endings."""
    return "\n".join(part.translate(_SMART_QUOTES) if added is None or index in added else part
                     for index, part in enumerate(text.split("\n"), start=1))


def scrub_smart_quotes_changed_files(repo: Path, changed_files: Iterable[str], *, pre_fix_ref: str) -> list[str]:
    """Normalize four smart quotes on agent-added lines, returning rewritten paths in input order.

    Tracked additions come from the diff against pre_fix_ref; paths absent from it (untracked files)
    are normalized whole. Generated/.daydream files and per-file I/O or UTF-8
    failures are skipped. Writes are atomic and follow symlinks.
    """
    changed = list(changed_files)
    attributed = _added_lines(repo, pre_fix_ref, changed)
    scrubbed: list[str] = []
    for path in changed:
        try:
            file_path = (repo / path).resolve() if (repo / path).is_symlink() else repo / path
            decoded = file_path.read_bytes().decode("utf-8")
            if path.startswith(".daydream/") or is_generated_file(path, decoded):
                continue
            normalized = _normalized(decoded, attributed.get(path))
            if normalized != decoded:
                atomic_write_bytes(file_path, normalized.encode("utf-8"), fsync=True, dir_fsync=True,
                                   mode=stat.S_IMODE(file_path.stat().st_mode))
                scrubbed.append(path)
        except (OSError, UnicodeDecodeError):
            continue
    return scrubbed
