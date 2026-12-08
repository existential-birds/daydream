"""Private, content-addressed HF JSONL publication from the local record store."""
from __future__ import annotations

import fcntl
import hashlib
import json
import os
import re
import stat
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Annotated, Literal, Self

from pydantic import Field, StringConstraints, model_validator

from daydream.artifacts.fs import create_private_directory, projection_path
from daydream.artifacts.models import ArtifactVisibilityError
from daydream.json_utils import atomic_write_bytes, canonical_json
from daydream.redaction import contains_blocking_secret
from daydream.repo_config import StrictModel
from daydream.run_record.model import RUN_SCHEMA_VERSION, Identity, JsonObject, Record, Sha256, StoreError
from daydream.run_record.store import record_name
from daydream.run_record.stream import parse_run
from daydream_research.hub import HfDatasetHub, HubConflict, HubError, pinned_revision
from daydream_research.observation import parse_observation, validate_record_targets
from daydream_research.store import LocalRecordStore

if TYPE_CHECKING:
    from collections.abc import Collection, Iterator, Mapping, Sequence
    from pathlib import Path

MANIFEST_PATH = "manifest.json"
_SCHEMAS = {"runs": [RUN_SCHEMA_VERSION], "observations": ["daydream.observation.v4"]}
_IDENTITY_FIELDS = {"runs": "run_id", "observations": "observation_id"}
_PARSERS = {"runs": parse_run, "observations": parse_observation}
_VERSION = "daydream.hub.v3"
_REPO = re.compile(r"[A-Za-z0-9_][A-Za-z0-9_.-]*/[A-Za-z0-9_][A-Za-z0-9_.-]*")
_MAX_BYTES = 64 * 1024 * 1024


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _json_bytes(value: object) -> bytes:
    return (canonical_json(value) + "\n").encode("utf-8")


def _empty_manifest() -> Record:
    return {"schema_version": _VERSION, "record_schemas": dict(_SCHEMAS),
            "shards": {kind: [] for kind in _SCHEMAS}}


def _validate_repo(repo_id: str) -> None:
    if not _REPO.fullmatch(repo_id) or ".." in repo_id:
        raise StoreError("invalid_repository")


class ManifestRecord(StrictModel):
    identity: Identity
    sha256: Sha256


class ManifestShard(StrictModel):
    path: str
    sha256: Sha256
    bytes: Annotated[int, Field(gt=0, le=_MAX_BYTES)]
    count: Annotated[int, Field(gt=0)]
    records: list[ManifestRecord]

    @model_validator(mode="after")
    def _counted(self) -> Self:
        if len(self.records) != self.count:
            raise ValueError("shard record count differs from its members")
        return self


class HubShards(StrictModel):
    runs: list[ManifestShard]
    observations: list[ManifestShard]


class HubManifest(StrictModel):
    """``daydream.hub.v3``: content-addressed shards with unique paths and logical identities per kind."""

    schema_version: Literal["daydream.hub.v3"]
    record_schemas: dict[str, list[str]]
    shards: HubShards

    @model_validator(mode="after")
    def _unique(self) -> Self:
        if self.record_schemas != _SCHEMAS:
            raise ValueError("unknown record schemas")
        for kind in _SCHEMAS:
            shards: list[ManifestShard] = getattr(self.shards, kind)
            identities = [record.identity for shard in shards for record in shard.records]
            if (
                any(shard.path != f"{kind}/{shard.sha256}.jsonl" for shard in shards)
                or len({shard.path for shard in shards}) != len(shards)
                or len(set(identities)) != len(identities)
            ):
                raise ValueError("manifest paths or identities are not unique")
        return self


def _manifest(raw: bytes) -> Record:
    """Validate paths, schema versions and unique logical identities before any fetch."""
    if len(raw) > _MAX_BYTES:
        raise StoreError("invalid_or_unknown_manifest")
    try:
        value = json.loads(raw)
        HubManifest.model_validate(value)
    except ValueError, TypeError, RecursionError:
        raise StoreError("invalid_or_unknown_manifest") from None
    return dict(value)


class _Receipt(StrictModel):
    """The last acknowledged manifest and remote revision, with a value-free error code."""

    manifest: JsonObject
    revision: Annotated[str, StringConstraints(pattern=r"^[0-9a-f]{40}$")] | None
    error: Annotated[str, StringConstraints(pattern=r"^[a-z_]+$")] | None


def _members(manifest: Record, kind: str) -> dict[str, str]:
    """Map each published record's local file name to its record digest."""
    return {record_name(record["identity"]): record["sha256"] for shard in manifest["shards"][kind]
            for record in shard["records"]}


def _scan(record: Record) -> None:
    """Decode JSON leaves for multiline secrets, and scan keys in serialized evidence too."""
    try:
        blocked = contains_blocking_secret(canonical_json(record))
    except ValueError, RecursionError:
        raise StoreError("secret_scan_failed") from None
    if blocked:
        raise StoreError("blocking_secret_findings")


def _identity(record: Record, kind: str) -> str:
    return str(record[_IDENTITY_FIELDS[kind]])


def _validate_shard(data: bytes, shard: Record, kind: str) -> Iterator[Record]:
    """Yield each record after checking it against its manifest entry, one line at a time."""
    if len(data) != shard["bytes"] or _sha(data) != shard["sha256"]:
        raise StoreError("shard_digest_mismatch")
    if data.count(b"\n") != shard["count"] or not data.endswith(b"\n"):
        raise StoreError("malformed_or_interrupted_shard")
    end = 0
    for member in shard["records"]:
        start, end = end, data.index(b"\n", end) + 1
        line = data[start:end]
        try:
            record = _PARSERS[kind](line)
        except (ValueError, TypeError, RecursionError, OverflowError):
            raise StoreError("invalid_or_unknown_record_schema") from None
        if (_identity(record, kind) != member["identity"] or _sha(line[:-1]) != member["sha256"]
                or _json_bytes(record) != line):
            raise StoreError("shard_record_identity_mismatch")
        yield record


@dataclass(frozen=True)
class SkippedRecord:
    """A pending record left out of publication: its kind, identity SHA-256 and error code."""
    kind: str
    identity_sha256: str
    error: str


@dataclass(frozen=True)
class UploadStatus:
    queued: int
    published: int
    failed: int = 0
    error: str | None = None
    revision: str | None = None
    skipped: tuple[SkippedRecord, ...] = ()


@dataclass
class _Packer:
    """Pack admitted records into content-addressed shards, one kind and at most the shard limits per shard."""

    max_records: int
    max_bytes: int
    shards: dict[str, list[Record]]
    files: dict[str, bytes] = field(default_factory=dict)
    kind: str = "runs"
    batch: list[bytes] = field(default_factory=list)
    members: list[Record] = field(default_factory=list)
    total: int = 0

    def add(self, kind: str, data: bytes, record: Record) -> None:
        if self.batch and (kind != self.kind or len(self.batch) >= self.max_records
                           or sum(map(len, self.batch)) + len(data) > self.max_bytes):
            self.seal()
        self.kind = kind
        self.batch.append(data)
        self.members.append({"identity": _identity(record, kind), "sha256": _sha(data[:-1])})
        self.total += len(data)

    def seal(self) -> None:
        if not self.batch:
            return
        data = b"".join(self.batch)
        digest = _sha(data)
        path = f"{self.kind}/{digest}.jsonl"
        self.shards[self.kind].append({"path": path, "sha256": digest, "bytes": len(data),
                                       "count": len(self.batch), "records": list(self.members)})
        self.files[path] = data
        self.batch.clear()
        self.members.clear()


class DatasetUploader:
    """Local records are the queue; receipts acknowledge only confirmed atomic HF commits.

    Pending records are those missing from the remote manifest, the only remote file read.
    Each commit carries at most ``max_commit_bytes`` of shards. A pending record that fails
    validation or the scanner is left out and reported; the rest still publish.
    """
    def __init__(
        self, store: LocalRecordStore, repo_id: str, *, backend: HfDatasetHub | None = None,
        max_shard_records: int = 100, max_shard_bytes: int = 16 * 1024 * 1024, max_commit_bytes: int = _MAX_BYTES,
    ) -> None:
        if max_shard_records <= 0 or not 0 < max_shard_bytes <= min(_MAX_BYTES, max_commit_bytes):
            raise ValueError("invalid shard limits")
        self.store, self.repo_id, self.backend = store, repo_id, backend
        self.max_shard_records, self.max_shard_bytes = max_shard_records, max_shard_bytes
        self.max_commit_bytes = max_commit_bytes
        self.queue = store.root / "uploads" / _sha(repo_id.encode())

    @contextmanager
    def _locked(self) -> Iterator[None]:
        try:
            create_private_directory(projection_path(self.queue))
            descriptor = os.open(self.queue / ".lock", os.O_CREAT | os.O_RDWR | os.O_NOFOLLOW, 0o600)
            with os.fdopen(descriptor, "rb") as lock:
                os.fchmod(lock.fileno(), 0o600)
                fcntl.flock(lock, fcntl.LOCK_EX)
                yield
        except ArtifactVisibilityError:
            raise StoreError("unsafe_storage_path") from None
        except OSError:
            raise StoreError("queue_persistence_failed") from None

    def _read(self, path: Path) -> bytes | None:
        if not path.exists() and not path.is_symlink():
            return None
        if not stat.S_ISREG(path.lstat().st_mode):
            raise StoreError("unsafe_storage_path")
        with os.fdopen(os.open(path, os.O_RDONLY | os.O_NOFOLLOW), "rb") as handle:
            data = handle.read(min(os.fstat(handle.fileno()).st_size, _MAX_BYTES) + 1)
        if len(data) > _MAX_BYTES:
            raise StoreError("queue_content_too_large")
        return data

    def _write(self, path: Path, data: bytes) -> None:
        if path.is_symlink() or (path.exists() and not path.is_file()):
            raise StoreError("unsafe_storage_path")
        atomic_write_bytes(path, data, fsync=True, dir_fsync=True, mode=0o600)

    def _receipt(self) -> tuple[Record, str | None, str | None]:
        raw = self._read(self.queue / "receipt.json")
        if raw is None:
            return _empty_manifest(), None, None
        try:
            receipt = _Receipt.model_validate_json(raw)
        except ValueError:
            raise StoreError("invalid_upload_receipt") from None
        return _manifest(_json_bytes(receipt.manifest)), receipt.revision, receipt.error

    def _status(self, index: Mapping[str, Sequence[str]], manifest: Record, revision: str | None,
                error: str | None = None, skipped: Mapping[tuple[str, str], str] | None = None) -> UploadStatus:
        known = {kind: _members(manifest, kind) for kind in _SCHEMAS}
        published = sum(name in known[kind] for kind in _SCHEMAS for name in index[kind])
        queued = sum(len(index[kind]) for kind in _SCHEMAS) - published
        refused = tuple(SkippedRecord(kind, name.removesuffix(".jsonl"), code)
                        for (kind, name), code in sorted((skipped or {}).items()))
        return UploadStatus(queued, published, queued if error else len(refused), error, revision, refused)

    def status(self) -> UploadStatus:
        """Offline receipt status; credentials do not activate an uploader."""
        with self._locked():
            manifest, revision, error = self._receipt()
            return self._status(self.store.record_index(), manifest, revision, error)

    def _seal(
        self, pending: Sequence[tuple[str, str]], skipped: dict[tuple[str, str], str], shards: dict[str, list[Record]],
        runs: Collection[str], published: Mapping[str, str],
    ) -> tuple[dict[str, bytes], bool]:
        """Seal the next commit's pending records into ``shards``, read one at a time, and say whether more remain.

        A refused record is left out and recorded in ``skipped``. Runs precede observations, so every
        other target run is published or sealed by the time an observation is admitted.
        """
        packer = _Packer(self.max_shard_records, self.max_shard_bytes, shards)
        copies: dict[str, str] = {}  # Digest of each published target run's local copy, read once per commit.
        for kind, name in pending:
            try:
                data, record = self._admit(kind, name, skipped, runs, published, copies)
            except StoreError as refusal:
                skipped[kind, name] = refusal.code
                continue
            if packer.total + len(data) > self.max_commit_bytes:
                packer.seal()
                return packer.files, True
            packer.add(kind, data, record)
        packer.seal()
        return packer.files, False

    def _admit(
        self, kind: str, name: str, skipped: Mapping[tuple[str, str], str], runs: Collection[str],
        published: Mapping[str, str], copies: dict[str, str],
    ) -> tuple[bytes, Record]:
        """Read and scan one pending record; refuse an observation whose run is not local, refused or republished.

        The store validated each observation's finding target against its local run when appending it,
        so only a local run that matches what was sent keeps it valid.
        """
        data, record = self.store.read_record(kind, name)
        _scan(record)
        if len(data) > self.max_shard_bytes:
            raise StoreError("record_exceeds_shard_limit")
        if kind == "observations":
            run = record_name(record["run_id"])
            if run not in runs or ("runs", run) in skipped:
                raise StoreError("unknown_run_reference")
            if run in published:
                if run not in copies:
                    copies[run] = _sha(self.store.read_record("runs", run)[0][:-1])
                if copies[run] != published[run]:
                    raise StoreError("run_differs_from_published")
        return data, record

    def _commit_next(
        self, backend: HfDatasetHub, index: Mapping[str, Sequence[str]], skipped: dict[tuple[str, str], str],
    ) -> tuple[Record, str, bool] | None:
        """Commit and confirm the next batch on the current head; ``None`` when the branch moved first."""
        head = backend.private_revision(self.repo_id)
        raw = backend.read_file(self.repo_id, MANIFEST_PATH, head)
        merged = _empty_manifest() if raw is None else _manifest(raw)
        known = {kind: _members(merged, kind) for kind in _SCHEMAS}
        pending = [(kind, name) for kind in _SCHEMAS for name in index[kind]
                   if name not in known[kind] and (kind, name) not in skipped]
        files, more = self._seal(pending, skipped, merged["shards"], set(index["runs"]), known["runs"])
        if files:
            files[MANIFEST_PATH] = _json_bytes(merged)
            _manifest(files[MANIFEST_PATH])
            try:
                head = backend.commit(self.repo_id, files, head)
            except HubConflict:
                return None
            raw = backend.read_file(self.repo_id, MANIFEST_PATH, head)
            if raw is None or _manifest(raw) != merged:
                raise StoreError("publication_not_confirmed")
        self._write(self.queue / "receipt.json", _json_bytes(
            {"manifest": merged, "revision": head, "error": "records_skipped" if skipped else None}))
        return merged, head, more

    def _publish(
        self, backend: HfDatasetHub, index: Mapping[str, Sequence[str]], skipped: dict[tuple[str, str], str],
    ) -> tuple[Record, str]:
        """Commit batches until none remain, retrying each one at most five times on a moved branch."""
        while True:
            committed = next(
                (result for _ in range(5) if (result := self._commit_next(backend, index, skipped)) is not None), None
            )
            if committed is None:
                raise StoreError("concurrent_update_retry_exhausted")
            manifest, head, more = committed
            if not more:
                return manifest, head

    def upload(self) -> UploadStatus:
        """Retry from current remote membership; retain local evidence after any failure."""
        index: dict[str, list[str]] = {kind: [] for kind in _SCHEMAS}
        skipped: dict[tuple[str, str], str] = {}
        try:
            with self._locked():
                for staged in self.queue.glob("*.jsonl"):  # Shard copies staged by earlier versions.
                    staged.unlink()
                index = self.store.record_index()
                _validate_repo(self.repo_id)
                manifest, revision = self._publish(self.backend or HfDatasetHub(), index, skipped)
                return self._status(index, manifest, revision, skipped=skipped)
        except (StoreError, HubError) as failure:
            error = failure.code
        except (OSError, ValueError):
            error = "upload_failed"
        # Persist a value-free failure without ever discarding a prior acknowledgement.
        manifest, revision = _empty_manifest(), None
        try:
            with self._locked():
                manifest, revision, _ = self._receipt()
                self._write(self.queue / "receipt.json", _json_bytes(
                    {"manifest": manifest, "revision": revision, "error": error}))
        except (StoreError, OSError):
            pass
        return self._status(index, manifest, revision, error, skipped)


def _fetch(client: HfDatasetHub, repo_id: str, revision: str, manifest: Record) -> dict[str, list[Record]]:
    """Fetch every manifest shard at ``revision`` and validate it record by record."""
    records: dict[str, list[Record]] = {kind: [] for kind in _SCHEMAS}
    for kind in _SCHEMAS:
        for shard in manifest["shards"][kind]:
            data = client.read_file(repo_id, shard["path"], revision)
            if data is None:
                raise StoreError("missing_shard")
            records[kind].extend(_validate_shard(data, shard, kind))
    validate_record_targets(records["runs"], records["observations"])
    return records


def _refuse_foreign_records(store: LocalRecordStore, records: Mapping[str, list[Record]]) -> None:
    """Do not contaminate a pinned download with unrelated local evidence on reuse."""
    if not store.root.exists():
        return
    existing = store.read_records()
    for kind in _SCHEMAS:
        desired = {_identity(record, kind): record for record in records[kind]}
        if any(desired.get(_identity(record, kind)) != record for record in existing[kind]):
            raise StoreError("download_destination_conflict")


def download_snapshot(
    repo_id: str, revision: str, destination: Path, *, backend: HfDatasetHub | None = None,
) -> LocalRecordStore:
    """Fetch exactly one private HF commit and check every shard against its manifest before exposing records."""
    _validate_repo(repo_id)
    try:
        pinned_revision(revision)
        client = backend or HfDatasetHub()
        client.private_revision(repo_id)
        raw = client.read_file(repo_id, MANIFEST_PATH, revision)
        if raw is None:
            raise StoreError("missing_manifest")
        manifest = _manifest(raw)
        records = _fetch(client, repo_id, revision, manifest)
        store = LocalRecordStore(destination)
        _refuse_foreign_records(store, records)
        for record in records["runs"]:
            store.commit_run(record)
        for record in records["observations"]:
            store.append_observation(record)
        # Store the transport provenance alongside records, never a per-run archive or index.
        store.record_download_source({
            "repository": repo_id, "revision": revision, "manifest_sha256": _sha(raw), "manifest": manifest,
        }, runs=records["runs"], observations=records["observations"])
    except HubError as error:
        raise StoreError(error.code) from None
    except (OSError, ArtifactVisibilityError):
        raise StoreError("download_persistence_failed") from None
    return store
