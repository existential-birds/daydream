"""Generated-file and lockfile policy shared by fix confinement, quote scrubbing and hook globs."""

import re
from fnmatch import fnmatchcase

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
