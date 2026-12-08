"""Streaming run-record I/O: one bounded reader, JSONL writers, unpacking and the run-shard store.

A multi-line record holds the envelope on line 1 and one evidence document per following line; a store
shard at ``<root>/runs/<sha256(run_id)>.jsonl`` holds the whole record on one line. Writers stage locked
``*.tmp`` files and compare-or-publish under ``<root>/.lock``."""

from __future__ import annotations

import errno
import fcntl
import hashlib
import io
import json
import os
import re
import shutil
import stat
import tempfile
import time
from collections.abc import Callable, Generator, Iterable, Iterator, Mapping
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import IO, BinaryIO
from uuid import uuid4

from pydantic import JsonValue

from daydream.artifacts.fs import create_private_directory, projection_path
from daydream.artifacts.models import ArtifactVisibilityError
from daydream.evidence.models import DOCUMENT_SUFFIX, run_document_path, sibling_document_path, siblings_directory
from daydream.json_utils import _fsync_directory, _publish_staged, canonical_json
from daydream.run_record.model import (
    REJECTED,
    InvalidRecord,
    JsonObject,
    StoreError,
    TrajectoryChecks,
    invalid,
    validate_run,
)

type RawRecord = Mapping[str, JsonValue] | str | bytes | os.PathLike[str]
type Documents = Iterable[object]

DEFAULT_MAX_RECORD_BYTES = 64 * 1024 * 1024
STORE_DIRECTORIES = ("runs", "observations", "snapshots")
# Recovery removes a stage only once it is unlocked and untouched this long: on Docker Desktop's
# macOS bind mounts descriptors in one container can share a lock, so a live stage looks abandoned (#1883).
_STAGE_GRACE_SECONDS = 3600


def _bounded(size: int, limit: int | None) -> None:
    if limit is not None and size > limit:
        raise StoreError("record_too_large")


def _read_limit(limit: int | None, size: int) -> int:
    return -1 if limit is None else limit - size + 1


def _document_lines(handle: BinaryIO, *, size: int, limit: int | None) -> Generator[JsonValue]:
    """Yield lines 2..N as objects, enforcing the record size limit; the caller closes ``handle``."""
    saw_line = False
    while line := handle.readline(_read_limit(limit, size)):
        size += len(line)
        _bounded(size, limit)
        saw_line = True
        with invalid("RunRecord"):
            if not line.endswith(b"\n") or not line[:-1].strip():
                raise ValueError("record")
            document: JsonValue = json.loads(line[:-1])
            if not isinstance(document, dict):
                raise TypeError("record")
        yield document
    if not saw_line:
        raise InvalidRecord("invalid RunRecord: record")


class DocumentStream:  # lazy trajectory documents that own the handle they read from
    def __init__(self, handle: BinaryIO, *, size: int, limit: int | None) -> None:
        self._handle, self._lines = handle, _document_lines(handle, size=size, limit=limit)

    def __iter__(self) -> Iterator[JsonValue]:
        return self._lines

    def close(self) -> None:
        self._lines.close()
        self._handle.close()


def _open(raw: str | bytes | os.PathLike[str], limit: int | None) -> BinaryIO:
    if isinstance(raw, os.PathLike):
        return _open_file(Path(os.fspath(raw)), limit)
    try:
        data = raw.encode("utf-8") if isinstance(raw, str) else raw
    except UnicodeError:
        raise InvalidRecord("invalid RunRecord: record") from None
    _bounded(len(data), limit)
    return io.BytesIO(data)


def _open_file(path: Path, limit: int | None) -> BinaryIO:
    if not stat.S_ISREG(path.lstat().st_mode):
        raise StoreError("unsafe_storage_path")
    try:
        handle = os.fdopen(os.open(path, os.O_RDONLY | os.O_NOFOLLOW), "rb")
    except OSError as exc:
        if exc.errno == errno.ELOOP:  # the final component became a symlink
            raise StoreError("unsafe_storage_path") from None
        raise
    opened = os.fstat(handle.fileno())
    if not stat.S_ISREG(opened.st_mode) or (limit is not None and opened.st_size > limit):
        handle.close()
        raise StoreError("record_too_large" if stat.S_ISREG(opened.st_mode) else "unsafe_storage_path")
    return handle


def _trajectory(value: JsonObject) -> tuple[JsonObject, JsonObject] | None:
    section = value.get("trajectories")
    payload = section.get("value") if isinstance(section, dict) else None
    return (section, payload) if isinstance(section, dict) and isinstance(payload, dict) else None


def _decode(handle: BinaryIO, limit: int | None, *, stream: bool) -> tuple[JsonValue, DocumentStream | None]:
    """Decode line 1, or the whole input when line 1 alone is not JSON; a returned stream owns ``handle``."""
    line1 = handle.readline(_read_limit(limit, 0))
    _bounded(len(line1), limit)
    try:
        value: JsonValue = json.loads(line1)
    except ValueError:
        rest = handle.read(_read_limit(limit, len(line1)))
        _bounded(len(line1) + len(rest), limit)
        whole: JsonValue = json.loads(line1 + rest)
        return whole, None
    if not isinstance(value, dict):
        raise TypeError("schema_version")
    parts = _trajectory(value)
    if stream and line1.endswith(b"\n") and parts is not None and parts[0].get("status") == "available" and (
            "documents" not in parts[1]):
        return value, DocumentStream(handle, size=len(line1), limit=limit)
    if handle.read(1):
        raise ValueError("record")
    return value, None


def _split_documents(value: JsonValue, documents: Documents | None) -> Documents | None:
    if not isinstance(value, dict):
        raise TypeError("schema_version")
    parts = _trajectory(value)
    if parts is None:
        if documents is not None:
            raise ValueError("record")
        return None
    section, payload = parts
    if documents is not None and "documents" in payload:
        raise ValueError("record")
    embedded = payload.get("documents")
    if documents is None and isinstance(embedded, list):
        documents = embedded
    if documents is not None:  # each document is validated as it streams
        value["trajectories"] = {**section, "value": {**payload, "documents": [{}]}}
    return documents


def close_documents(documents: Documents | None) -> None:
    if isinstance(documents, DocumentStream):
        documents.close()


def _placeholder(envelope: JsonObject) -> JsonObject:
    parts = _trajectory(envelope)
    assert parts is not None  # an envelope with split documents has a trajectory value
    return parts[1]


def run_envelope(
    raw: RawRecord, documents: Documents | None = None, *, max_record_bytes: int | None = None,
) -> tuple[JsonObject, Documents | None]:
    """Validate a record, splitting its trajectory documents (given, embedded or JSONL lines 2..N) out for streaming.

    The envelope holds a unique placeholder where the documents go."""
    handle = None if isinstance(raw, Mapping) else _open(raw, max_record_bytes)
    try:
        with invalid("RunRecord"):
            value: JsonValue = dict(raw) if isinstance(raw, Mapping) else None
            if handle is not None:
                value, stream = _decode(handle, max_record_bytes, stream=documents is None)
                if stream is not None:
                    handle, documents = None, stream
            documents = _split_documents(value, documents)
            assert isinstance(value, dict)
        envelope = validate_run(value)
    except BaseException:
        close_documents(documents)
        raise
    finally:
        if handle is not None:
            handle.close()
    if documents is not None:
        _placeholder(envelope)["documents"] = f"documents-{uuid4().hex}"
    return envelope, documents


def checked_documents(envelope: JsonObject, documents: Documents | None) -> Iterator[tuple[JsonObject, str]]:
    """Admit each streamed document with its canonical text, then the run-level checks; close the stream."""
    try:
        if documents is not None:
            checks = TrajectoryChecks(str(envelope["run_id"]), str(_placeholder(envelope).get("root_trajectory_id")))
            for document in documents:
                text = checks.admit(document)
                assert isinstance(document, dict)
                yield document, text
                del document  # a loop variable would keep it alive while the next is read
            checks.finish()
    finally:
        close_documents(documents)


def write_run_text(envelope: JsonObject, documents: Documents | None, write: Callable[[str], None]) -> None:
    """Write the single-line canonical text of the whole record, splicing in each checked document."""
    text = canonical_json(envelope)
    if documents is None:
        write(text)
        return
    prefix, suffix = text.split(json.dumps(_placeholder(envelope)["documents"]))
    write(prefix + "[")
    for index, (document, document_text) in enumerate(checked_documents(envelope, documents)):
        write(("," if index else "") + document_text)
        del document, document_text  # loop variables would keep them alive while the next is read
    write("]" + suffix)


def parse_run(raw: RawRecord) -> JsonObject:
    """Validate a whole run record, documents included, and return its canonical value."""
    parts: list[str] = []
    write_run_text(*run_envelope(raw), parts.append)
    result: JsonObject = json.loads("".join(parts))
    return result


def write_run_record_stream(dst: Path, envelope: Mapping[str, JsonValue], documents: Documents | None = None) -> Path:
    """Validate and atomically stream a multi-line ``daydream.run.v6`` JSONL record."""
    validated, resolved = run_envelope(envelope, documents)
    line1 = dict(validated)
    if resolved is not None:
        section, payload = _trajectory(validated) or ({}, {})
        line1["trajectories"] = {**section, "value": {key: item for key, item in payload.items() if key != "documents"}}
    dst.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    fd, raw = tempfile.mkstemp(dir=dst.parent, suffix=".tmp")
    staged = Path(raw)
    try:
        with os.fdopen(fd, "wb") as handle:
            handle.write((canonical_json(line1) + "\n").encode())
            for _document, text in checked_documents(validated, resolved):
                handle.write((text + "\n").encode())
            handle.flush()
            os.fsync(handle.fileno())
        _publish_staged(dst, staged, dir_fsync=True, mode=0o600)
    finally:
        staged.unlink(missing_ok=True)
    return dst


def _fresh_destination(out_dir: Path) -> Path:
    """An absolute, empty or absent destination whose ancestry holds no symlink or non-directory."""
    dest = out_dir.expanduser().absolute()
    unsafe = dest.parent == dest or any(
        component.is_symlink() or (index and component.exists() and not component.is_dir())
        for index, component in enumerate((dest, *dest.parents)))
    try:
        projection_path(dest)
        if not unsafe and not dest.parent.exists():
            create_private_directory(dest.parent)
    except ArtifactVisibilityError:
        unsafe = True
    if unsafe:
        raise StoreError("unsafe_storage_path")
    if dest.exists() and (not dest.is_dir() or any(dest.iterdir())):
        raise ValueError("materialization destination is not empty")
    return dest


def _fork_filename(trajectory_id: str, run_id: str) -> str:
    slug = re.sub(r"-{2,}", "-", re.sub(r"[^a-z0-9-]+", "-", trajectory_id.removeprefix(f"{run_id}:").lower()))
    slug = slug.strip("-")[:80].rstrip("-") or "fork"
    return f"{slug}--{hashlib.sha256(trajectory_id.encode()).hexdigest()[:16]}{DOCUMENT_SUFFIX}"


def materialize_run_directory(source: RawRecord, out_dir: Path) -> Path:
    """Materialize a run record's verified evidence documents into a fresh private ``out_dir``."""
    dest = _fresh_destination(out_dir)
    envelope, documents = run_envelope(source)
    if documents is None:
        raise ValueError("run record has no trajectory documents")
    stage = Path(tempfile.mkdtemp(dir=dest.parent, prefix=f".{dest.name}.tmp-"))
    try:
        run_id, forks = str(envelope["run_id"]), siblings_directory(stage)
        for document, _text in checked_documents(envelope, documents):
            trajectory_id = str(document["trajectory_id"])
            target = run_document_path(stage) if trajectory_id == run_id else sibling_document_path(
                stage, _fork_filename(trajectory_id, run_id))
            target.parent.mkdir(mode=0o700, exist_ok=True)
            with os.fdopen(os.open(target, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600), "wb") as handle:
                handle.write(str(document["evidence_jsonl"]).encode("ascii"))
                os.fsync(handle.fileno())
        for directory in (forks, stage):
            if directory.exists():
                _fsync_directory(directory)
        if dest.is_symlink():
            raise StoreError("unsafe_storage_path")
        if dest.exists():
            try:
                dest.rmdir()
            except OSError:
                raise ValueError("materialization destination is not empty") from None
        stage.replace(dest)
        _fsync_directory(dest.parent)
        return dest
    finally:
        shutil.rmtree(stage, ignore_errors=True)


def record_name(identity: str) -> str:
    return hashlib.sha256(identity.encode()).hexdigest() + ".jsonl"


def _abandoned(staged: Path) -> bool:
    """Whether a regular staged temp is still linked, unlocked, and untouched for the grace period."""
    try:
        if not stat.S_ISREG(staged.lstat().st_mode):
            raise StoreError("unsafe_storage_path")
        handle = staged.open("rb")
    except FileNotFoundError:
        return False
    with handle:
        if time.time() - os.fstat(handle.fileno()).st_mtime <= _STAGE_GRACE_SECONDS:
            return False
        try:
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            return False
        return os.fstat(handle.fileno()).st_nlink > 0


@contextmanager
def store_lock(root: Path) -> Iterator[tuple[str, ...]]:
    """Hold the store lock after creating its private directories and recovering abandoned stages."""
    try:
        for path in (root, *(root / name for name in STORE_DIRECTORIES)):
            create_private_directory(projection_path(path))
        with os.fdopen(os.open(root / ".lock", os.O_CREAT | os.O_RDWR | os.O_NOFOLLOW, 0o600), "rb") as lock:
            os.fchmod(lock.fileno(), 0o600)
            fcntl.flock(lock, fcntl.LOCK_EX)
            recovered = [staged for name in STORE_DIRECTORIES for staged in (root / name).glob("*.tmp")
                         if _abandoned(staged)]
            for staged in recovered:
                staged.unlink(missing_ok=True)
            yield ("recovered_interrupted_write",) * len(recovered)
    except ArtifactVisibilityError:
        raise StoreError("unsafe_storage_path") from None
    except OSError:
        raise StoreError("persistence_failed") from None


@dataclass(frozen=True)
class CommitResult:
    identity: str
    digest: str
    committed: bool
    diagnostics: tuple[str, ...] = ()


def commit_run(
    root: Path, record: RawRecord, documents: Documents | None = None, *,
    max_record_bytes: int = DEFAULT_MAX_RECORD_BYTES,
) -> CommitResult:
    """Commit one immutable run shard; an identical retry is a no-op.

    Documents stream into a ``*.tmp`` stage its writer keeps locked, outside the store lock;
    only the compare-or-publish step holds the store lock."""
    root = Path(root).expanduser().absolute()
    try:
        envelope, documents = run_envelope(record, documents, max_record_bytes=max_record_bytes)
    except REJECTED:
        raise StoreError("invalid_or_unknown_record_schema") from None
    except OSError:
        raise StoreError("persistence_failed") from None
    identity = str(envelope["run_id"])
    path = root / "runs" / record_name(identity)
    try:
        with store_lock(root) as recovered:
            stage = tempfile.NamedTemporaryFile("wb", dir=path.parent, suffix=".tmp", delete=False)  # noqa: SIM115
            fcntl.flock(stage, fcntl.LOCK_EX)
    except BaseException:
        close_documents(documents)
        raise
    with stage:
        staged = Path(stage.name)
        try:
            size, digest, recorded = _write_stage(stage, envelope, documents, max_record_bytes)
            with store_lock(root) as also_recovered:
                result = CommitResult(identity, digest, not path.exists(), recovered + also_recovered)
                if not result.committed and not _holds(path, size, recorded):
                    raise StoreError("immutable_identity_conflict")
                if result.committed:
                    try:
                        _publish_staged(path, staged, dir_fsync=True, mode=0o600)
                    except OSError:
                        path.unlink(missing_ok=True)
                        raise
                return result
        finally:
            staged.unlink(missing_ok=True)  # before closing the stage releases its lock


def _write_stage(stage: IO[bytes], envelope: JsonObject, documents: Documents | None,
                 limit: int) -> tuple[int, str, str]:
    """Write the single-line shard; return its size and the SHA-256 of the record and of the shard."""
    digest, size = hashlib.sha256(), 0

    def write(text: str) -> None:
        nonlocal size
        chunk = text.encode("utf-8")
        size += len(chunk)
        if size >= limit:  # the trailing newline must still fit
            raise StoreError("record_too_large")
        digest.update(chunk)
        stage.write(chunk)

    try:
        write_run_text(envelope, documents, write)
        stage.write(b"\n")
        stage.flush()
        os.fsync(stage.fileno())
    except REJECTED:
        raise StoreError("invalid_or_unknown_record_schema") from None
    except OSError:
        raise StoreError("persistence_failed") from None
    recorded = digest.copy()
    recorded.update(b"\n")
    return size + 1, digest.hexdigest(), recorded.hexdigest()


def _holds(path: Path, size: int, sha256: str) -> bool:
    if not stat.S_ISREG(path.lstat().st_mode):
        raise StoreError("unsafe_storage_path")
    with path.open("rb") as shard:
        return os.fstat(shard.fileno()).st_size == size and hashlib.file_digest(shard, "sha256").hexdigest() == sha256
