"""The run-shard store protocol shared with the research record store.

Records live at ``<root>/<kind>/<sha256(identity)>.jsonl``; writers stage locked ``*.tmp`` files
and compare-or-publish under ``<root>/.lock``.
"""

from __future__ import annotations

import fcntl
import hashlib
import os
import re
import stat
import tempfile
import time
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import IO, TYPE_CHECKING, Any

from daydream.artifacts.fs import create_private_directory, projection_path
from daydream.artifacts.models import ArtifactVisibilityError
from daydream.json_utils import _publish_staged

if TYPE_CHECKING:
    from collections.abc import Iterable, Iterator, Mapping

    pass
from daydream.run_record.model import REJECTED, Record, StoreError
from daydream.run_record.stream import close_documents, run_envelope, write_run_text

DEFAULT_MAX_RECORD_BYTES = 64 * 1024 * 1024


RECORD_NAME = re.compile(r"[0-9a-f]{64}\.jsonl")


STORE_DIRECTORIES = ("runs", "observations", "snapshots")


def record_name(identity: str) -> str:
    """The file name that holds the record with ``identity`` in its kind's store directory."""
    return hashlib.sha256(identity.encode()).hexdigest() + ".jsonl"


def default_store_path() -> Path:
    return Path.home() / ".daydream" / "dataset"


# Recovery removes a stage only once it is unlocked and untouched this long: on Docker Desktop's
# macOS bind mounts descriptors in one container can share a lock, so a live stage looks abandoned (#1883).
_STAGE_GRACE_SECONDS = 3600


def _abandoned(staged: Path) -> bool:
    """Whether a staged temp is still linked, unlocked, and untouched for the grace period."""
    try:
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
            diagnostics: list[str] = []
            for staged in (path for name in STORE_DIRECTORIES for path in (root / name).glob("*.tmp")):
                try:
                    if not stat.S_ISREG(staged.lstat().st_mode):
                        raise StoreError("unsafe_storage_path")
                except FileNotFoundError:
                    continue
                if _abandoned(staged):
                    staged.unlink(missing_ok=True)
                    diagnostics.append("recovered_interrupted_write")
            yield tuple(diagnostics)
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
    root: Path,
    record: Mapping[str, Any] | str | bytes | os.PathLike[str],
    documents: Iterable[Mapping[str, Any]] | None = None,
    *,
    max_record_bytes: int = DEFAULT_MAX_RECORD_BYTES,
) -> CommitResult:
    """Commit one immutable run shard; an identical retry is a no-op.

    Documents are validated and staged as they stream, outside the store lock, into a ``*.tmp``
    file its writer keeps locked; only the compare-or-publish step holds the store lock.
    """
    root = Path(root).expanduser().absolute()
    try:
        envelope, documents = run_envelope(record, documents, max_record_bytes=max_record_bytes)
    except REJECTED:
        raise StoreError("invalid_or_unknown_record_schema") from None
    except OSError:
        raise StoreError("persistence_failed") from None
    path = root / "runs" / record_name(envelope["run_id"])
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
                result = CommitResult(
                    envelope["run_id"], digest, committed=not path.exists(), diagnostics=recovered + also_recovered
                )
                if not result.committed:
                    if not _holds(path, size, recorded):
                        raise StoreError("immutable_identity_conflict")
                    return result
                try:
                    _publish_staged(path, staged, dir_fsync=True, mode=0o600)
                except OSError:
                    path.unlink(missing_ok=True)
                    raise
                return result
        finally:
            staged.unlink(missing_ok=True)  # before closing the stage releases its lock


def _write_stage(
    stage: IO[bytes],
    envelope: Record,
    documents: Iterable[Any] | None,
    limit: int,
) -> tuple[int, str, str]:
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
    """Whether the shard at *path* holds exactly *size* bytes with this SHA-256, read in chunks."""
    if not stat.S_ISREG(path.lstat().st_mode):
        raise StoreError("unsafe_storage_path")
    with path.open("rb") as shard:
        return os.fstat(shard.fileno()).st_size == size and hashlib.file_digest(shard, "sha256").hexdigest() == sha256
