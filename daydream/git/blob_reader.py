"""Thread-safe frozen Git blob reader backed by cached ``ls-tree`` maps and a persistent ``cat-file --batch`` worker."""

from __future__ import annotations

import atexit
import os
import subprocess
import threading
import weakref
from contextlib import suppress
from dataclasses import dataclass
from pathlib import Path
from typing import IO, TYPE_CHECKING

from daydream.git.models import (
    FULL_SHA_RE,
    BinarySource,
    CapturedFile,
    FrozenSourceRejected,
    GitError,
    MissingSource,
    TextSource,
    TooLargeSource,
)
from daydream.git.repo import Entry, GitRepo

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

MAX_BLOB_BYTES = 8 * 1024 * 1024
_REGULAR = frozenset({"100644", "100755"})
_MAX_ATTEMPTS = 3


class _WorkerRetry(Exception):
    """The persistent ``cat-file --batch`` worker exited or lost framing and must be restarted."""


@dataclass(frozen=True)
class _TreeIndex:
    entries: dict[str, Entry]
    dirs: frozenset[str]

    @classmethod
    def from_entries(cls, entries: Sequence[Entry]) -> _TreeIndex:
        by_path: dict[str, Entry] = {}
        dirs: set[str] = set()
        for entry in entries:
            by_path[entry.path] = entry
            parent, sep, _ = entry.path.rpartition("/")
            while sep:
                if parent in dirs:
                    break
                dirs.add(parent)
                parent, sep, _ = parent.rpartition("/")
        return cls(by_path, frozenset(dirs))


def _close_stream(stream: IO[bytes] | None) -> None:
    if stream is not None:
        with suppress(OSError):
            stream.close()


def _stop_proc(proc: subprocess.Popen[bytes], *, force: bool = False) -> None:
    _close_stream(proc.stdin)
    if proc.poll() is None:
        if force:
            with suppress(OSError):
                proc.kill()
        try:
            proc.wait(timeout=1.0)
        except subprocess.TimeoutExpired:
            with suppress(OSError):
                proc.kill()
            with suppress(subprocess.TimeoutExpired, OSError):
                proc.wait(timeout=1.0)
    _close_stream(proc.stdout)


def _read_exact(stream: IO[bytes], count: int) -> bytes | None:
    if count == 0:
        return b""
    chunks: list[bytes] = []
    remaining = count
    while remaining > 0:
        chunk = stream.read(remaining)
        if not chunk:
            return None
        chunks.append(chunk)
        remaining -= len(chunk)
    return chunks[0] if len(chunks) == 1 else b"".join(chunks)


def _validate_selector(revision: str, path: str) -> None:
    if not FULL_SHA_RE.fullmatch(revision):
        raise GitError("invalid frozen source revision")
    if not path or path.startswith("/") or "\\" in path or "\0" in path or {"", ".", ".."} & set(path.split("/")):
        raise FrozenSourceRejected("invalid frozen source selector")


def _parse_header(header: bytes, oid: str) -> tuple[bool, int]:
    """Parse one ``cat-file --batch`` header line; return ``(too_large, size)`` or raise."""
    if not header or not header.endswith(b"\n"):
        raise _WorkerRetry
    parts = header[:-1].split(b" ")
    if len(parts) != 3 or parts[0] != oid.encode("ascii") or parts[1] != b"blob" or not parts[2].isdigit():
        raise GitError("frozen source blob unavailable")
    size = int(parts[2])
    return size > MAX_BLOB_BYTES, size


def _decode_blob(oid: str, mode: str, fetched: bytes | TooLargeSource) -> CapturedFile:
    if isinstance(fetched, TooLargeSource):
        return fetched
    try:
        fetched.decode("utf-8")
    except UnicodeDecodeError:
        return BinarySource(oid=oid, content=fetched)
    return TextSource(oid=oid, content=fetched, mode=mode)


class BlobReader:
    """Thread-safe reader bound to one ``GitRepo``'s root and environment without retaining the ``GitRepo``."""

    def __init__(self, git: GitRepo) -> None:
        self._root: Path = git.root
        self._env: Mapping[str, str] | None = git.env
        self._lock = threading.Lock()
        self._trees: dict[str, _TreeIndex] = {}
        self._proc: subprocess.Popen[bytes] | None = None

    def seed_tree(self, revision: str, entries: Sequence[Entry]) -> None:
        """Cache a pre-fetched ``ls-tree -r -l`` listing for *revision*."""
        if not FULL_SHA_RE.fullmatch(revision):
            return
        index = _TreeIndex.from_entries(entries)
        with self._lock:
            self._trees.setdefault(revision, index)

    def _tree_locked(self, revision: str) -> _TreeIndex:
        cached = self._trees.get(revision)
        if cached is not None:
            return cached
        entries = GitRepo(self._root, self._env).entries("ls-tree", "-r", "-l", revision)
        index = _TreeIndex.from_entries(entries)
        self._trees[revision] = index
        return index

    def _reset_proc(self, *, force: bool) -> None:
        proc, self._proc = self._proc, None
        if proc is not None:
            _stop_proc(proc, force=force)

    def _ensure_proc(self) -> subprocess.Popen[bytes]:
        if self._proc is None or self._proc.poll() is not None:
            self._reset_proc(force=True)
            git_dir = self._env.get("GIT_DIR") if self._env is not None else None
            if git_dir and Path(git_dir).is_absolute():
                cwd: Path | str = os.sep
                env: Mapping[str, str] | None = {k: v for k, v in (self._env or {}).items() if k != "GIT_WORK_TREE"}
            else:
                cwd, env = self._root, self._env
            try:
                self._proc = subprocess.Popen(
                    ["git", "cat-file", "--batch"], cwd=cwd, env=env,
                    stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
                )
            except OSError as exc:
                raise _WorkerRetry from exc
        return self._proc

    def _read_once(self, oid: str) -> bytes | TooLargeSource:
        proc = self._ensure_proc()
        assert proc.stdin is not None
        assert proc.stdout is not None
        try:
            proc.stdin.write(f"{oid}\n".encode("ascii"))
            proc.stdin.flush()
            header = proc.stdout.readline()
            too_large, size = _parse_header(header, oid)
            if too_large:
                self._reset_proc(force=True)
                return TooLargeSource(oid=oid, size=size)
            body = _read_exact(proc.stdout, size)
            trailer = None if body is None else _read_exact(proc.stdout, 1)
        except OSError as exc:
            raise _WorkerRetry from exc
        if body is None or trailer != b"\n":
            raise _WorkerRetry
        return body

    def _fetch_blob(self, oid: str) -> bytes | TooLargeSource:
        if not FULL_SHA_RE.fullmatch(oid):
            raise GitError("frozen source blob unavailable")
        for attempt in range(_MAX_ATTEMPTS):
            try:
                return self._read_once(oid)
            except _WorkerRetry as exc:
                self._reset_proc(force=True)
                if attempt == _MAX_ATTEMPTS - 1:
                    raise GitError("frozen source blob unavailable") from exc
            except GitError:
                self._reset_proc(force=True)
                raise
        raise AssertionError("unreachable")

    def read_blob(self, revision: str, path: str) -> CapturedFile:
        """Classify one exact path at a full commit ID, reading bytes only for bounded regular blobs."""
        _validate_selector(revision, path)
        with self._lock:
            tree = self._tree_locked(revision)
            entry = tree.entries.get(path)
            if entry is None:
                return MissingSource(absent=path not in tree.dirs)
            if entry.mode not in _REGULAR:
                return MissingSource(absent=False)
            if (entry.size or 0) > MAX_BLOB_BYTES:
                return TooLargeSource(oid=entry.oid, size=entry.size or 0)
            fetched = self._fetch_blob(entry.oid)
        return _decode_blob(entry.oid, entry.mode, fetched)

    def close(self) -> None:
        """Terminate any active ``cat-file --batch`` worker and clear cached trees (idempotent)."""
        with self._lock:
            self._reset_proc(force=False)
            self._trees.clear()


_REGISTRY_LOCK = threading.RLock()
type _Finalizer = weakref.finalize[[int, BlobReader], GitRepo]
_READERS: dict[int, tuple[weakref.ref[GitRepo], BlobReader, _Finalizer]] = {}


def _evict_reader(key: int, reader: BlobReader) -> None:
    with _REGISTRY_LOCK:
        entry = _READERS.get(key)
        if entry is not None and entry[1] is reader:
            _READERS.pop(key, None)
    reader.close()


def _close_all_readers() -> None:
    with _REGISTRY_LOCK:
        entries = list(_READERS.values())
        _READERS.clear()
    for _, reader, finalizer in entries:
        finalizer.detach()
        reader.close()


atexit.register(_close_all_readers)


def reader_for(git: GitRepo) -> BlobReader:
    """Return the thread-safe ``BlobReader`` bound to *git*, creating one lazily."""
    key = id(git)
    stale: tuple[BlobReader, _Finalizer] | None = None
    with _REGISTRY_LOCK:
        entry = _READERS.get(key)
        if entry is not None:
            if entry[0]() is git:
                return entry[1]
            stale = (entry[1], entry[2])
        reader = BlobReader(git)
        finalizer = weakref.finalize(git, _evict_reader, key, reader)
        _READERS[key] = (weakref.ref(git), reader, finalizer)
    if stale is not None:
        stale[1].detach()
        stale[0].close()
    return reader


def close_reader(git: GitRepo) -> None:
    """Pop and close any ``BlobReader`` bound to *git*."""
    key = id(git)
    found: tuple[BlobReader, _Finalizer] | None = None
    with _REGISTRY_LOCK:
        entry = _READERS.get(key)
        if entry is not None and entry[0]() is git:
            _, reader, finalizer = _READERS.pop(key)
            found = (reader, finalizer)
    if found is not None:
        found[1].detach()
        found[0].close()
