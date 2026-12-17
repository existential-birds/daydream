"""Independent fail-closed validation of caller-prepared immutable ``IsolatedRepo`` storage."""

from __future__ import annotations

import os
import stat
from contextlib import suppress
from pathlib import Path
from typing import TYPE_CHECKING, NoReturn

from daydream.git import blob_reader
from daydream.git.models import GitError, SourceTooLargeError

if TYPE_CHECKING:
    from daydream.git.repo import Entry, GitRepo

INERT_REQUIRED = {"GIT_CONFIG_NOSYSTEM": "1", "GIT_CONFIG_GLOBAL": os.devnull, "GIT_NO_REPLACE_OBJECTS": "1",
                  "GIT_TERMINAL_PROMPT": "0", "GIT_ATTR_NOSYSTEM": "1", "LC_ALL": "C"}
_PREPARED_ENV_KEYS = frozenset({"PATH", "HOME", "XDG_CONFIG_HOME", "GIT_DIR", "GIT_WORK_TREE", *INERT_REQUIRED})
_SAFE_CONFIG_KEYS = frozenset({
    "core.repositoryformatversion", "core.filemode", "core.bare", "core.logallrefupdates",
    "core.ignorecase", "core.precomposeunicode", "extensions.objectformat",
})
_FORBIDDEN_STORAGE_ENTRIES = ("commondir", "objects/info/alternates", "objects/info/http-alternates")
_NO_SYMLINK_STORAGE_PATHS = (
    "HEAD", "config", "info", "info/exclude", "index", "objects", "objects/info", "objects/pack",
)
_EXPECTED_EXCLUDE = b".daydream/\n.review-output.md\n"
_REGULAR = frozenset({"100644", "100755"})
_MAX_FILES = 100_000
_MAX_SOURCE_BYTES = 256 * 1024 * 1024
_MAX_OBJECT_BYTES = 2 * 1024 * 1024 * 1024
_HEAD_MAX_BYTES = 128
_CONFIG_MAX_BYTES = 64 * 1024
_EXCLUDE_MAX_BYTES = 1024
_OPEN_FLAGS = os.O_RDONLY | os.O_CLOEXEC | os.O_NOFOLLOW | os.O_NONBLOCK


def empty_git_marker(source: Path) -> bool:
    """Whether ``source/.git`` is a non-symlink empty directory."""
    marker = source / ".git"
    with suppress(OSError):
        return not marker.is_symlink() and marker.is_dir() and not any(marker.iterdir())
    return False


def _raise_os_error(exc: OSError) -> NoReturn:
    raise exc


def _read_bounded_regular(path: Path, limit: int) -> bytes:
    fd = os.open(path, _OPEN_FLAGS)
    with os.fdopen(fd, "rb") as stream:
        info = os.fstat(stream.fileno())
        if not stat.S_ISREG(info.st_mode) or info.st_size > limit:
            raise GitError("prepared immutable source storage metadata must be a bounded regular file")
        data = stream.read(limit + 1)
    if len(data) > limit:
        raise GitError("prepared immutable source storage metadata exceeds size limit")
    return data


def _check_prepared_confinement(
    storage_dir: Path, resolved_root: Path, resolved_source: Path, resolved_private: Path, *, bundled: bool,
) -> None:
    if not storage_dir.is_relative_to(resolved_private) or storage_dir == resolved_private:
        raise GitError("prepared immutable source storage is not confined to private_base")
    if not bundled:
        if not resolved_root.is_relative_to(resolved_private) or resolved_root == resolved_private:
            raise GitError("prepared immutable source root is not confined to private_base")
    elif resolved_root != resolved_source or not empty_git_marker(resolved_source):
        raise GitError("an in-place source must be the materialized head tree with an empty .git")


def validate_prepared_paths(
    git: GitRepo, root: Path, source: Path, private_base: Path, *, bundled: bool,
) -> Path:
    """Verify inert env, absolute paths, and confinement; return resolved ``storage_dir``."""
    env = git.env
    if (env is None or set(env) != _PREPARED_ENV_KEYS
            or any(env.get(key) != expected for key, expected in INERT_REQUIRED.items())):
        raise GitError("prepared immutable source environment is not inert")
    raw_paths = (root, git.root, env["GIT_DIR"], env["GIT_WORK_TREE"], env["HOME"], env["XDG_CONFIG_HOME"])
    if any(not Path(path).is_absolute() for path in raw_paths):
        raise GitError("prepared immutable source paths must be absolute")
    try:
        resolved_source, resolved_private = source.resolve(strict=True), private_base.resolve(strict=True)
        storage_dir = Path(env["GIT_DIR"]).resolve(strict=True)
        resolved_root = root.resolve(strict=True)
        work_tree, git_root = Path(env["GIT_WORK_TREE"]).resolve(strict=True), git.root.resolve(strict=True)
    except OSError as exc:
        raise GitError("prepared immutable source paths are unavailable") from exc
    _check_prepared_confinement(storage_dir, resolved_root, resolved_source, resolved_private, bundled=bundled)
    if (work_tree, git_root) != (resolved_root, resolved_root):
        raise GitError("prepared immutable source environment paths do not match storage")
    return storage_dir


def _stat_object_dir(root_path: Path, dirnames: list[str], filenames: list[str]) -> int:
    if any(not stat.S_ISDIR((root_path / name).lstat().st_mode) for name in dirnames):
        raise GitError("prepared immutable source object store cannot contain symlinks or non-regular files")
    total = 0
    for name in filenames:
        info = (root_path / name).lstat()
        if not stat.S_ISREG(info.st_mode):
            raise GitError("prepared immutable source object store cannot contain symlinks or non-regular files")
        total += info.st_size
    return total


def _check_objects_tree(objects_dir: Path) -> None:
    seen = total_bytes = 0
    for root_dir, dirnames, filenames in os.walk(objects_dir, followlinks=False, onerror=_raise_os_error):
        total_bytes += _stat_object_dir(Path(root_dir), dirnames, filenames)
        seen += len(dirnames) + len(filenames)
        if seen > _MAX_FILES or total_bytes > _MAX_OBJECT_BYTES:
            raise SourceTooLargeError("prepared immutable source object store exceeds the supported size or count")


def _check_object_store_confinement(storage_dir: Path) -> None:
    if any(os.path.lexists(storage_dir / rel) for rel in _FORBIDDEN_STORAGE_ENTRIES):
        raise GitError("prepared immutable source storage contains forbidden alternate or commondir reference")
    if any((storage_dir / rel).is_symlink() for rel in _NO_SYMLINK_STORAGE_PATHS):
        raise GitError("prepared immutable source storage metadata cannot be symlinks")
    info_dir = storage_dir / "info"
    if not info_dir.is_dir() or any(child.name != "exclude" for child in info_dir.iterdir()):
        raise GitError("prepared immutable source storage info directory contains disallowed entries")
    objects_dir = storage_dir / "objects"
    if not objects_dir.is_dir():
        raise GitError("prepared immutable source object directory is unavailable")
    _check_objects_tree(objects_dir)


def _parse_local_config(raw: bytes, head_sha: str) -> None:
    parsed: dict[str, str] = {}
    for record in filter(None, raw.split(b"\0")):
        key_b, sep, val_b = record.partition(b"\n")
        key = key_b.decode("ascii", "replace") if sep else ""
        if not sep or key not in _SAFE_CONFIG_KEYS or key in parsed:
            raise GitError(f"prepared immutable source Git config contains disallowed key {key!r}")
        parsed[key] = val_b.decode("utf-8", "replace")
    actual_format = parsed.get("extensions.objectformat")
    valid_format = actual_format == "sha256" if len(head_sha) == 64 else actual_format in {None, "sha1"}
    if parsed.get("core.bare") != "false" or not valid_format:
        raise GitError("prepared immutable source Git config failed safety checks")


def verify_prepared_storage(git: GitRepo, storage_dir: Path, head_sha: str) -> tuple[bytes, bytes, bytes]:
    """Independently verify object-store confinement, ``HEAD``, ``info/exclude``, ``index``, and ``config``."""
    try:
        _check_object_store_confinement(storage_dir)
        head_bytes = _read_bounded_regular(storage_dir / "HEAD", _HEAD_MAX_BYTES)
        config_bytes = _read_bounded_regular(storage_dir / "config", _CONFIG_MAX_BYTES)
        exclude_bytes = _read_bounded_regular(storage_dir / "info/exclude", _EXCLUDE_MAX_BYTES)
        index_info = (storage_dir / "index").lstat()
    except OSError as exc:
        raise GitError("prepared immutable source storage is unavailable") from exc
    if not stat.S_ISREG(index_info.st_mode):
        raise GitError("prepared immutable source index must be a regular file")
    if index_info.st_size > _MAX_SOURCE_BYTES:
        raise SourceTooLargeError("prepared immutable source index exceeds the supported size")
    if head_bytes != (head_sha + "\n").encode("ascii") or exclude_bytes != _EXPECTED_EXCLUDE:
        raise GitError("prepared immutable source storage metadata is invalid")
    raw_config = git.run("config", "--no-includes", "--local", "--list", "-z",
                         check="prepared immutable source config unavailable").stdout
    _parse_local_config(raw_config, head_sha)
    return head_bytes, config_bytes, exclude_bytes


def _bounded_tree(git: GitRepo, revision: str) -> list[Entry]:
    entries = git.entries("ls-tree", "-r", "-l", revision)
    max_blob = blob_reader.MAX_BLOB_BYTES
    if (len(entries) > _MAX_FILES or sum(e.size or 0 for e in entries) > _MAX_SOURCE_BYTES
            or any((e.size or 0) > max_blob for e in entries)):
        raise SourceTooLargeError("source files exceed the supported size or count")
    return entries


def verify_prepared_index(git: GitRepo, head_sha: str, comparison_base_sha: str, *, bundled: bool) -> bytes:
    """Verify index against bounded *head_sha* and *comparison_base_sha* trees, resetting cached readers."""
    flags = git.run("ls-files", "-t", "-v", "--stage", "-z", check="isolated index unavailable").stdout
    observed: dict[str, tuple[bytes, str, str]] = {}
    for record in filter(None, flags.split(b"\0")):
        meta, sep, raw_path = record.partition(b"\t")
        parts = meta.split(b" ")
        if not sep or len(parts) != 4 or parts[3] != b"0" or (path := os.fsdecode(raw_path)) in observed:
            raise GitError("prepared immutable source index does not match head tree")
        observed[path] = (parts[0], parts[1].decode("ascii"), parts[2].decode("ascii"))
    head_entries = _bounded_tree(git, head_sha)
    base_entries = head_entries if comparison_base_sha == head_sha else _bounded_tree(git, comparison_base_sha)
    expected = {
        entry.path: (b"H" if entry.mode in _REGULAR or (bundled and entry.mode == "120000") else b"S",
                     entry.mode, entry.oid)
        for entry in head_entries
    }
    if len(observed) != len(head_entries) or observed != expected:
        raise GitError("prepared immutable source index does not match head tree")
    blob_reader.close_reader(git)
    reader = blob_reader.reader_for(git)
    reader.seed_tree(head_sha, head_entries)
    reader.seed_tree(comparison_base_sha, base_entries)
    return flags
