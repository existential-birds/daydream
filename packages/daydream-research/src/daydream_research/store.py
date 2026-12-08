"""The private local record store over core run shards, with observations and pinned snapshots."""

from __future__ import annotations

import hashlib
import json
import os
import re
import stat
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

from daydream.json_utils import atomic_write_bytes, canonical_json
from daydream.run_record.model import REJECTED, StoreError, timestamp
from daydream.run_record.store import (
    DEFAULT_MAX_RECORD_BYTES,
    CommitResult,
    commit_run,
    record_name,
    store_lock,
)
from daydream.run_record.stream import RawRecord, parse_run
from daydream_research.observation import (
    SNAPSHOT_SCHEMA_VERSION,
    SnapshotSource,
    parse_observation,
    parse_snapshot,
    validate_record_targets,
)
from daydream_research.run_shards import RECORD_NAME, Record

if TYPE_CHECKING:
    from collections.abc import Callable, Iterable, Mapping, Sequence

@dataclass(frozen=True)
class SnapshotRecords:
    snapshot: Record
    runs: tuple[Record, ...]
    observations: tuple[Record, ...]
    eligible_observations: tuple[Record, ...]
    diagnostics: tuple[str, ...] = ()

_REPOSITORY = re.compile(r"[A-Za-z0-9_][A-Za-z0-9_.-]*/[A-Za-z0-9_][A-Za-z0-9_.-]*")


def _sha(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


class LocalRecordStore:
    """Persist validated new records and read explicitly selected snapshots."""

    def __init__(self, root: Path, *, max_record_bytes: int = DEFAULT_MAX_RECORD_BYTES) -> None:
        if max_record_bytes <= 0:
            raise ValueError("max_record_bytes must be positive")
        self.root = Path(root).expanduser().absolute()
        self.max_record_bytes = max_record_bytes

    def commit_run(
        self,
        record: RawRecord,
        documents: Iterable[Mapping[str, object]] | None = None,
    ) -> CommitResult:
        """Commit one immutable run through the core shard protocol; an identical retry is a no-op."""
        self._check_size(record)
        return commit_run(self.root, record, documents, max_record_bytes=self.max_record_bytes)

    def append_observation(self, record: Mapping[str, object] | str | bytes) -> CommitResult:
        """Append history without overwriting prior decisions or source evidence."""
        parsed = self._parse(record, parse_observation)
        identity = parsed["observation_id"]
        data = self._payload(parsed)
        with store_lock(self.root) as diagnostics:
            path = self.root / "observations" / record_name(identity)
            if path.exists():
                previous = self._read_bytes(path)
                self._parse(previous, parse_observation)
                if previous == data:
                    return CommitResult(identity, _sha(data[:-1]), committed=False, diagnostics=diagnostics)
                raise StoreError("immutable_identity_conflict")
            self._validate_target(parsed)
            self._atomic_write(path, data)
            return CommitResult(identity, _sha(data[:-1]), committed=True, diagnostics=diagnostics)

    def read_records(self) -> dict[str, tuple[Record, ...]]:
        """Read all validated current history without applying a temporal cutoff."""
        with store_lock(self.root):
            runs = tuple(record for _member, record in self._members("runs"))
            observations = tuple(record for _member, record in self._members("observations"))
        validate_record_targets(runs, observations)
        return {"runs": runs, "observations": observations}

    def record_index(self) -> dict[str, list[str]]:
        """List each kind's record file names in name order without reading them.

        A listed name is fully published and never changes, so the lock is released on return.
        """
        with store_lock(self.root):
            return {kind: self._published(kind) for kind in ("runs", "observations")}

    def read_record(self, kind: str, name: str) -> tuple[bytes, Record]:
        """Read one listed record file's exact bytes and fully validated record outside the lock."""
        if kind not in ("runs", "observations") or not RECORD_NAME.fullmatch(name):
            raise StoreError("unknown_shard")
        try:
            return self._checked(kind, self.root / kind / name)
        except OSError:
            raise StoreError("persistence_failed") from None

    def record_download_source(
        self, source: Mapping[str, object], *, runs: Sequence[Record], observations: Sequence[Record]
    ) -> None:
        """Persist download provenance only while exact validated membership still matches."""
        with store_lock(self.root):
            current = {
                kind: tuple(record for _member, record in self._members(kind)) for kind in ("runs", "observations")
            }
            validate_record_targets(current["runs"], current["observations"])
            for kind, expected in (("runs", runs), ("observations", observations)):
                identity = "run_id" if kind == "runs" else "observation_id"
                if {record[identity]: record for record in current[kind]} != {
                    record[identity]: record for record in expected
                }:
                    raise StoreError("download_destination_conflict")
            path = self.root / "source.json"
            if path.is_symlink() or (path.exists() and not stat.S_ISREG(path.lstat().st_mode)):
                raise StoreError("unsafe_storage_path")
            self._atomic_write(path, self._payload(dict(source)))

    def _download_source(self) -> SnapshotSource | None:
        path = self.root / "source.json"
        if not path.exists() and not path.is_symlink():
            return None
        try:
            value = json.loads(self._read_bytes(path))
        except ValueError, RecursionError:
            raise StoreError("invalid_download_source") from None
        if not isinstance(value, dict) or not _REPOSITORY.fullmatch(str(value.get("repository"))):
            raise StoreError("invalid_download_source")
        try:
            return SnapshotSource.model_validate({key: value.get(key) for key in SnapshotSource.model_fields})
        except ValueError:
            raise StoreError("invalid_download_source") from None

    def _check_size(self, value: object) -> None:
        if isinstance(value, str):
            try:
                value = value.encode("utf-8")
            except UnicodeError:
                raise StoreError("invalid_or_unknown_record_schema") from None
        if isinstance(value, bytes) and len(value) > self.max_record_bytes:
            raise StoreError("record_too_large")

    def _parse[V: Mapping[str, object] | str | bytes](self, value: V, parse: Callable[[V], Record]) -> Record:
        self._check_size(value)
        try:
            return parse(value)
        except REJECTED:
            raise StoreError("invalid_or_unknown_record_schema") from None

    def _payload(self, record: Record) -> bytes:
        data = (canonical_json(record) + "\n").encode("utf-8")
        if len(data) > self.max_record_bytes:
            raise StoreError("record_too_large")
        return data

    def _atomic_write(self, path: Path, data: bytes) -> None:
        """Publish ``data``; on failure remove only a path this write created, never a prior file."""
        existed = path.exists()
        try:
            atomic_write_bytes(path, data, fsync=True, dir_fsync=True, mode=0o600)
        except OSError:
            if not existed:
                path.unlink(missing_ok=True)
            raise

    def _read_bytes(self, path: Path) -> bytes:
        metadata = path.lstat()
        if not stat.S_ISREG(metadata.st_mode):
            raise StoreError("unsafe_storage_path")
        if metadata.st_size > self.max_record_bytes:
            raise StoreError("record_too_large")
        with os.fdopen(os.open(path, os.O_RDONLY | os.O_NOFOLLOW), "rb") as handle:
            data = handle.read(min(os.fstat(handle.fileno()).st_size, self.max_record_bytes) + 1)
        if len(data) > self.max_record_bytes:
            raise StoreError("record_too_large")
        if not data.endswith(b"\n") or data.count(b"\n") != 1:
            raise StoreError("malformed_or_interrupted_record")
        return data

    def _validate_target(self, record: Record) -> None:
        path = self.root / "runs" / record_name(record["run_id"])
        if not path.exists():
            raise StoreError("unknown_run_reference")
        validate_record_targets((self._load("runs", path)[1],), (record,))

    def _checked(self, kind: str, path: Path, expected: Record | None = None) -> tuple[bytes, Record]:
        if not RECORD_NAME.fullmatch(path.name):
            raise StoreError("unknown_shard")
        data = self._read_bytes(path)
        if expected is not None and (
            _sha(data) != expected["shard_digest"] or _sha(data[:-1]) != expected["record_digest"]
        ):
            raise StoreError("snapshot_record_digest_mismatch")
        record = self._parse(data, parse_run if kind == "runs" else parse_observation)
        identity = record["run_id" if kind == "runs" else "observation_id"]
        if path.name != record_name(identity) or (expected is not None and identity != expected["identity"]):
            raise StoreError("conflicting_record_identity")
        if self._payload(record) != data:
            raise StoreError("noncanonical_record")
        return data, record

    def _load(self, kind: str, path: Path, expected: Record | None = None) -> tuple[Record, Record]:
        data, record = self._checked(kind, path, expected)
        member = {
            "identity": record["run_id" if kind == "runs" else "observation_id"],
            "record_digest": _sha(data[:-1]),
            "shard": path.name,
            "shard_digest": _sha(data),
        }
        return member, record

    def _published(self, kind: str) -> list[str]:
        # Called under the lock after recovery. A remaining stage is a live writer's or one
        # recovery hasn't reclaimed yet (younger than the grace period); never a record.
        names = []
        for path in sorted((self.root / kind).iterdir()):
            if path.suffix == ".tmp":
                continue
            if not RECORD_NAME.fullmatch(path.name):
                raise StoreError("unknown_shard")
            if not stat.S_ISREG(path.lstat().st_mode):
                raise StoreError("unsafe_storage_path")
            names.append(path.name)
        return names

    def _members(self, kind: str) -> list[tuple[Record, Record]]:
        return [self._load(kind, self.root / kind / name) for name in self._published(kind)]

    def select_snapshot(self, *, observed_before: str, valid_before: str | None = None) -> Record:
        """Pin observe-time membership; valid-time only controls eligible evidence."""
        observed_cutoff = timestamp(observed_before)
        if valid_before is not None:
            timestamp(valid_before)
        with store_lock(self.root) as diagnostics:
            all_runs = self._members("runs")
            runs = [member for member, record in all_runs if timestamp(record["captured_at"]) <= observed_cutoff]
            selected = {member["identity"] for member in runs}
            loaded = self._members("observations")
            validate_record_targets([record for _member, record in all_runs], [record for _member, record in loaded])
            observations = [
                member
                for member, record in loaded
                if record["run_id"] in selected and timestamp(record["observed_at"]) <= observed_cutoff
            ]
            source = self._download_source()
            value = {
                "schema_version": SNAPSHOT_SCHEMA_VERSION,
                "observed_before": observed_before,
                "valid_before": valid_before,
                "runs": runs,
                "observations": observations,
                "source": None if source is None else source.model_dump(mode="json"),
            }
            snapshot_id = _sha(canonical_json(value).encode())
            document = parse_snapshot({"snapshot_id": snapshot_id, **value})
            data = (canonical_json(document) + "\n").encode()
            path = self.root / "snapshots" / (snapshot_id + ".jsonl")
            if path.exists():
                if self._read_bytes(path) != data:
                    raise StoreError("snapshot_content_conflict")
            else:
                self._atomic_write(path, data)
            return {**document, "diagnostics": diagnostics}

    def read_snapshot(self, snapshot_id: str) -> SnapshotRecords:
        """Read only the immutable shards pinned by a saved snapshot."""
        raw_id: object = snapshot_id
        if not isinstance(raw_id, str) or not re.fullmatch(r"[0-9a-f]{64}", raw_id):
            raise StoreError("invalid_snapshot_identity")
        with store_lock(self.root) as diagnostics:
            pinned = self._pinned(snapshot_id)
            runs = tuple(
                self._load("runs", self.root / "runs" / member["shard"], member)[1] for member in pinned["runs"]
            )
            observations = tuple(
                self._load("observations", self.root / "observations" / member["shard"], member)[1]
                for member in pinned["observations"]
            )
        cutoff = timestamp(pinned["observed_before"])
        run_ids = {run["run_id"] for run in runs if timestamp(run["captured_at"]) <= cutoff}
        if len(run_ids) != len(runs) or any(timestamp(record["observed_at"]) > cutoff for record in observations):
            raise StoreError("snapshot_temporal_membership_conflict")
        if any(record["run_id"] not in run_ids for record in observations):
            raise StoreError("orphan_snapshot_observation")
        validate_record_targets(runs, observations)
        valid_cutoff = timestamp(pinned["valid_before"]) if pinned["valid_before"] else None
        eligible = tuple(
            record for record in observations if valid_cutoff is None or timestamp(record["valid_at"]) <= valid_cutoff
        )
        return SnapshotRecords({**pinned, "diagnostics": diagnostics}, runs, observations, eligible, diagnostics)

    def _pinned(self, snapshot_id: str) -> Record:
        """Load a saved snapshot whose content still hashes to ``snapshot_id``."""
        path = self.root / "snapshots" / (snapshot_id + ".jsonl")
        if not path.exists():
            raise StoreError("unknown_snapshot")
        try:
            value = json.loads(self._read_bytes(path))
        except StoreError:
            raise
        except ValueError, RecursionError:
            raise StoreError("malformed_snapshot") from None
        if not isinstance(value, dict) or "diagnostics" in value or not {"snapshot_id", "schema_version"} <= set(value):
            raise StoreError("malformed_snapshot")
        if value.pop("snapshot_id") != snapshot_id or _sha(canonical_json(value).encode()) != snapshot_id:
            raise StoreError("snapshot_digest_mismatch")
        if value["schema_version"] != SNAPSHOT_SCHEMA_VERSION:
            raise StoreError("unknown_snapshot_schema")
        try:
            return parse_snapshot({"snapshot_id": snapshot_id, **value})
        except REJECTED:
            raise StoreError("malformed_snapshot") from None
