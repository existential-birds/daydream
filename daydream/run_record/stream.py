"""Streaming run-record I/O: one bounded reader for text, bytes and files, JSONL writers and unpacking.

A multi-line record holds the envelope on line 1 and one evidence document per following line;
a store shard holds the whole record on one line. Both hash and validate identically.
"""

from __future__ import annotations

import errno
import hashlib
import io
import json
import os
import re
import shutil
import stat
import tempfile
from collections.abc import Callable, Generator, Iterable, Iterator, Mapping
from contextlib import contextmanager
from pathlib import Path
from typing import Any, BinaryIO, cast
from uuid import uuid4

from daydream.artifacts.fs import create_private_directory, projection_path
from daydream.artifacts.models import ArtifactVisibilityError
from daydream.evidence.models import DOCUMENT_SUFFIX, run_document_path, sibling_document_path, siblings_directory
from daydream.json_utils import _fsync_directory, _publish_staged, canonical_json
from daydream.run_record.model import InvalidRecord, Record, StoreError, TrajectoryChecks, invalid, validate_run


def _document_lines(handle: BinaryIO, *, size: int, limit: int | None) -> Generator[dict[str, Any]]:
    """Yield lines 2..N as objects, enforcing the record size limit; the caller closes ``handle``."""
    saw_line = False
    while line := handle.readline(-1 if limit is None else limit - size + 1):
        size += len(line)
        if limit is not None and size > limit:
            raise StoreError("record_too_large")
        saw_line = True
        with invalid("RunRecord"):
            if not line.endswith(b"\n") or not line[:-1].strip():
                raise ValueError("record")
            document = json.loads(line[:-1])
            if not isinstance(document, dict):
                raise TypeError("record")
        yield document
    if not saw_line:
        raise InvalidRecord("invalid RunRecord: record")


class DocumentStream:
    """Lazy trajectory documents that own the handle they read from."""

    def __init__(self, handle: BinaryIO, *, size: int, limit: int | None) -> None:
        self._handle, self._lines = handle, _document_lines(handle, size=size, limit=limit)

    def __iter__(self) -> Iterator[dict[str, Any]]:
        return self._lines

    def close(self) -> None:
        self._lines.close()
        self._handle.close()


def _bounded(size: int, limit: int | None) -> None:
    if limit is not None and size > limit:
        raise StoreError("record_too_large")


def _open(raw: str | bytes | os.PathLike[str], limit: int | None) -> BinaryIO:
    """Open bytes, text or a regular non-symlink file as one bounded binary stream."""
    if not isinstance(raw, os.PathLike):
        try:
            data = raw.encode("utf-8") if isinstance(raw, str) else raw
        except UnicodeError:
            raise InvalidRecord("invalid RunRecord: record") from None
        _bounded(len(data), limit)
        return io.BytesIO(data)
    path = Path(os.fspath(raw))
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
        raise StoreError("unsafe_storage_path" if not stat.S_ISREG(opened.st_mode) else "record_too_large")
    return handle


def _decode(handle: BinaryIO, limit: int | None, *, stream: bool) -> tuple[object, DocumentStream | None]:
    """Decode line 1, or the whole input when line 1 alone is not JSON; stream lines 2..N when allowed.

    A returned stream owns ``handle``.
    """
    line1 = handle.readline(-1 if limit is None else limit + 1)
    _bounded(len(line1), limit)
    try:
        value = json.loads(line1)
    except ValueError:
        rest = handle.read(-1 if limit is None else limit - len(line1) + 1)
        _bounded(len(line1) + len(rest), limit)
        return json.loads(line1 + rest), None
    if not isinstance(value, dict):
        raise TypeError("schema_version")
    if stream and line1.endswith(b"\n") and _streamable(value):
        return value, DocumentStream(handle, size=len(line1), limit=limit)
    if handle.read(1):
        raise ValueError("record")
    return value, None


def _streamable(value: dict[str, Any]) -> bool:
    section = value.get("trajectories")
    payload = section.get("value") if isinstance(section, dict) else None
    return (
        isinstance(section, dict)
        and section.get("status") == "available"
        and isinstance(payload, dict)
        and "documents" not in payload
    )


def _split_documents(value: object, documents: Iterable[Any] | None) -> Iterable[Any] | None:
    """Take the trajectory documents out of ``value`` (or check that streamed ones have a place there)."""
    if not isinstance(value, dict):
        raise TypeError("schema_version")
    section = value.get("trajectories")
    payload = section.get("value") if isinstance(section, dict) else None
    if not isinstance(section, dict) or not isinstance(payload, dict):
        if documents is not None:
            raise ValueError("record")
        return None
    if documents is None and isinstance(payload.get("documents"), list):
        documents = payload["documents"]
    elif documents is not None and "documents" in payload:
        raise ValueError("record")
    if documents is not None:  # each document is validated as it streams
        value["trajectories"] = {**section, "value": {**payload, "documents": [{}]}}
    return documents


def close_documents(documents: Iterable[Any] | None) -> None:
    if isinstance(documents, DocumentStream):
        documents.close()


def run_envelope(
    raw: Mapping[str, Any] | str | bytes | os.PathLike[str],
    documents: Iterable[Any] | None = None,
    *,
    max_record_bytes: int | None = None,
) -> tuple[Record, Iterable[Any] | None]:
    """Validate a run record with its trajectory documents split out for streaming.

    ``documents`` supplies them for a record whose trajectory value omits them; a multi-line
    JSONL input streams lines 2..N lazily. The envelope holds a unique placeholder for them.
    """
    if max_record_bytes is not None and max_record_bytes <= 0:
        raise ValueError("max_record_bytes must be positive")
    handle = None if isinstance(raw, Mapping) else _open(raw, max_record_bytes)
    try:
        with invalid("RunRecord"):
            value: object = dict(raw) if isinstance(raw, Mapping) else None
            if handle is not None:
                value, stream = _decode(handle, max_record_bytes, stream=documents is None)
                if stream is not None:
                    handle, documents = None, stream
            documents = _split_documents(value, documents)
        envelope = validate_run(cast("dict[str, Any]", value))
    except BaseException:
        close_documents(documents)
        raise
    finally:
        if handle is not None:
            handle.close()
    if documents is not None:
        envelope["trajectories"]["value"]["documents"] = f"documents-{uuid4().hex}"
    return envelope, documents


def checked_documents(envelope: Record, documents: Iterable[Any] | None) -> Iterator[tuple[Any, str]]:
    """Admit each streamed document with its canonical text, then the run-level checks; close the stream."""
    try:
        if documents is not None:
            checks = TrajectoryChecks(envelope)
            for document in documents:
                yield document, checks.admit(document)
                del document  # a loop variable would keep it alive while the next is read
            checks.finish()
    finally:
        close_documents(documents)


def write_run_text(envelope: Record, documents: Iterable[Any] | None, write: Callable[[str], None]) -> None:
    """Write the single-line canonical text of the whole record, splicing in each checked document."""
    text = canonical_json(envelope)
    if documents is None:
        write(text)
        return
    prefix, suffix = text.split(json.dumps(envelope["trajectories"]["value"]["documents"]))
    write(prefix + "[")
    for index, (document, document_text) in enumerate(checked_documents(envelope, documents)):
        write(("," if index else "") + document_text)
        del document, document_text  # loop variables would keep them alive while the next is read
    write("]" + suffix)


def parse_run(raw: Mapping[str, Any] | str | bytes | os.PathLike[str]) -> Record:
    """Validate a whole run record, documents included, and return its canonical value."""
    parts: list[str] = []
    write_run_text(*run_envelope(raw), parts.append)
    return dict(json.loads("".join(parts)))


@contextmanager
def _staged_file(directory: Path) -> Iterator[tuple[BinaryIO, Path]]:
    fd, raw = tempfile.mkstemp(dir=directory, suffix=".tmp")
    path = Path(raw)
    try:
        with os.fdopen(fd, "wb") as handle:
            yield handle, path
    finally:
        path.unlink(missing_ok=True)


def write_run_record_stream(
    dst: Path | os.PathLike[str],
    envelope: Mapping[str, Any],
    documents: Iterable[Mapping[str, Any]] | None = None,
) -> Path:
    """Validate and atomically stream a multi-line ``daydream.run.v6`` JSONL record."""
    validated, resolved = run_envelope(envelope, documents)
    line1 = dict(validated)
    if resolved is not None:
        line1["trajectories"] = {
            **line1["trajectories"],
            "value": {key: item for key, item in line1["trajectories"]["value"].items() if key != "documents"},
        }
    path = Path(os.fspath(dst))
    path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    with _staged_file(path.parent) as (handle, staged):
        handle.write((canonical_json(line1) + "\n").encode())
        for _document, text in checked_documents(validated, resolved):
            handle.write((text + "\n").encode())
        handle.flush()
        os.fsync(handle.fileno())
        handle.close()
        _publish_staged(path, staged, dir_fsync=True, mode=0o600)
    return path


def _fresh_destination(out_dir: Path | os.PathLike[str]) -> Path:
    """An absolute, empty or absent destination whose ancestry holds no symlink or non-directory."""
    dest = Path(os.fspath(out_dir)).expanduser().absolute()
    try:
        projection_path(dest)
    except ArtifactVisibilityError:
        raise StoreError("unsafe_storage_path") from None
    if dest.parent == dest or any(
        component.is_symlink() or (index and component.exists() and not component.is_dir())
        for index, component in enumerate((dest, *dest.parents))
    ):
        raise StoreError("unsafe_storage_path")
    if not dest.parent.exists():
        try:
            create_private_directory(dest.parent)
        except ArtifactVisibilityError:
            raise StoreError("unsafe_storage_path") from None
    if dest.exists() and (not dest.is_dir() or any(dest.iterdir())):
        raise ValueError("materialization destination is not empty")
    return dest


def _install(stage: Path, dest: Path) -> None:
    """Replace the empty or absent ``dest`` with the complete ``stage``."""
    if dest.is_symlink():
        raise StoreError("unsafe_storage_path")
    if dest.exists():
        try:
            dest.rmdir()
        except OSError:
            raise ValueError("materialization destination is not empty") from None
    stage.replace(dest)
    _fsync_directory(dest.parent)


def materialize_run_directory(
    source: os.PathLike[str] | Mapping[str, Any] | str | bytes,
    out_dir: Path | os.PathLike[str],
) -> Path:
    """Materialize a run record's verified evidence documents into a fresh private ``out_dir``."""
    dest = _fresh_destination(out_dir)
    envelope, documents = run_envelope(source)
    if documents is None:
        raise ValueError("run record has no trajectory documents")
    stage = Path(tempfile.mkdtemp(dir=dest.parent, prefix=f".{dest.name}.tmp-"))
    try:
        run_id, forks = envelope["run_id"], siblings_directory(stage)
        for document, _text in checked_documents(envelope, documents):
            if document["trajectory_id"] == run_id:
                target = run_document_path(stage)
            else:
                forks.mkdir(mode=0o700, exist_ok=True)
                target = sibling_document_path(stage, _fork_filename(document["trajectory_id"], run_id))
            with os.fdopen(os.open(target, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600), "wb") as handle:
                handle.write(document["evidence_jsonl"].encode("ascii"))
                os.fsync(handle.fileno())
        for directory in (forks, stage):
            if directory.exists():
                _fsync_directory(directory)
        _install(stage, dest)
        return dest
    finally:
        shutil.rmtree(stage, ignore_errors=True)


def _fork_filename(trajectory_id: str, run_id: str) -> str:
    slug = re.sub(r"-{2,}", "-", re.sub(r"[^a-z0-9-]+", "-", trajectory_id.removeprefix(f"{run_id}:").lower()))
    slug = slug.strip("-")[:80].rstrip("-") or "fork"
    return f"{slug}--{hashlib.sha256(trajectory_id.encode()).hexdigest()[:16]}{DOCUMENT_SUFFIX}"
