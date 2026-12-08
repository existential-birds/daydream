"""Typed observation and snapshot records and the private local record store over core run shards."""

from __future__ import annotations

import hashlib
import json
import os
import re
import stat
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Annotated, Any, Literal, Self

from pydantic import Field, JsonValue, StringConstraints, model_validator

from daydream.json_utils import atomic_write_bytes, canonical_json
from daydream.repo_config import StrictModel
from daydream.run_record.model import (
    JSON,
    REJECTED,
    AbsentEvidence,
    AvailableEvidence,
    EvidenceSection,
    Identity,
    InvalidRecord,
    JsonObject,
    Omittable,
    Sha256,
    StoreError,
    invalid,
    timestamp,
)
from daydream.run_record.store import (
    DEFAULT_MAX_RECORD_BYTES,
    CommitResult,
    commit_run,
    record_name,
    store_lock,
)
from daydream.run_record.stream import parse_run
from daydream_research.run_shards import RECORD_NAME, Record

if TYPE_CHECKING:
    from collections.abc import Iterable, Mapping, Sequence

OBSERVATION_SCHEMA_VERSION = "daydream.observation.v4"
SNAPSHOT_SCHEMA_VERSION = "daydream.snapshot.v2"
MODEL_AUTHOR_RE = re.compile(
    r"(?i)(?:^|[-_/])(?:claude|gpt|llm|model|classifier|anthropic|openai|codex|gemini|deepseek|qwen|llama|mistral|grok|glm)"
    r"(?:$|[-_/.0-9])"
)
Availability = Literal["available", "unavailable", "unproduced", "withheld", "failed"]


def reply_evidence_digest(replies: list[dict[str, Any]]) -> str:
    """SHA-256 of canonical reply evidence sorted by stringified ``reply_id`` (else ``id``), body defaulting to ""."""
    normalized = [
        {**reply, "body": reply.get("body", "")}
        for reply in sorted(replies, key=lambda r: str(r.get("reply_id", r.get("id", ""))))
    ]
    return hashlib.sha256(json.dumps(normalized, sort_keys=True, default=str).encode("utf-8")).hexdigest()


def semantic_evidence_digest(value: Any) -> str:  # noqa: ANN401 - any JSON value
    JSON.validate_python(value)
    return hashlib.sha256(canonical_json(value).encode()).hexdigest()


class _Content(StrictModel):
    """Retained reply text: available content carries its verified digest, absent content carries none."""

    status: Availability
    source_reply_id: Identity
    text: str | None = None
    captured_sha256: Sha256 | None = None
    redaction_provenance: Omittable[JsonObject] = None
    reason: str | None = None

    @model_validator(mode="after")
    def _captured(self) -> Self:
        if self.status == "available":
            if self.text is None or hashlib.sha256(self.text.encode()).hexdigest() != self.captured_sha256:
                raise ValueError("invalid captured correction")
        elif self.text is not None or self.captured_sha256 is not None:
            raise ValueError("absent correction contains captured content")
        return self


class Correction(_Content):
    body_sha256: Sha256 | None = None


class ReplyCapture(_Content):
    body_sha256: Sha256
    created_at: Omittable[str] = None
    updated_at: Omittable[str] = None
    html_url: Omittable[str] = None
    in_reply_to_id: Omittable[Identity] = None


class RunLabelPayload(StrictModel):
    type: Literal["run-label"]
    label: Literal["accepted", "rejected", "contested", "unknown"]


class FindingJudgmentPayload(StrictModel):
    type: Literal["finding-judgment"]
    disposition: Literal["accepted", "rejected", "ambiguous", "unanswered", "missing", "unknown"]
    rationale: Identity
    record_id: Sha256 | None = None


class EnrichmentPayload(StrictModel):
    type: Literal["enrichment"]
    kind: Literal["pr", "base"]
    evidence: EvidenceSection[JsonValue]


class HarvestAnnotation(StrictModel):
    labels: list[str]
    pr_state: str | None
    valid_at: str | None
    evidence_sha: str | None
    rubric_json: str | None
    reply_classifier_version: str | None
    reply_evidence_digest: Sha256 | None


class HarvestAnnotationPayload(StrictModel):
    type: Literal["harvest-annotation"]
    annotation: HarvestAnnotation
    labeler_policy_version: Identity


type ObservationPayload = Annotated[
    RunLabelPayload | FindingJudgmentPayload | EnrichmentPayload | HarvestAnnotationPayload, Field(discriminator="type")
]


class Observation(StrictModel):
    """One immutable ``daydream.observation.v4`` judgment, annotation or enrichment of a captured run."""

    schema_version: Literal["daydream.observation.v4"]
    observation_id: Identity
    run_id: Identity
    item_uid: str | None = None
    valid_at: str
    observed_at: str
    source: Identity
    author: Identity
    role: Literal["rater", "adjudicator", "model-suggested", "automatic"]
    policy_version: Identity
    rubric_version: Identity
    classifier_version: str | None = None
    evidence_digest: Sha256
    semantic_evidence: JsonValue
    correction: Correction | None = None
    reply_captures: Omittable[list[ReplyCapture]] = None
    evidence_digest_scheme: Omittable[Literal["canonical-json-v1", "reply-evidence-v1"]] = None
    review_required: Omittable[bool] = None
    payload: ObservationPayload

    @model_validator(mode="after")
    def _bound(self) -> Self:
        timestamp(self.valid_at)
        timestamp(self.observed_at)
        captures = self.reply_captures or []
        contents: list[_Content] = [*([self.correction] if self.correction else []), *captures]
        if len({capture.source_reply_id for capture in captures}) != len(captures):
            raise ValueError("duplicate source reply capture")
        reply_bound = self.evidence_digest_scheme == "reply-evidence-v1"
        if captures and (self.payload.type != "finding-judgment" or not reply_bound):
            raise ValueError("reply captures require source-bound finding evidence")
        evidence = self.semantic_evidence
        if reply_bound:
            if not isinstance(evidence, list) or not all(isinstance(reply, dict) for reply in evidence):
                raise ValueError("reply semantic evidence must be a list of objects")
            replies: list[dict[str, Any]] = [reply for reply in evidence if isinstance(reply, dict)]
            expected = reply_evidence_digest(replies)
            for content in contents:
                matching = [
                    reply
                    for reply in replies
                    if str(reply.get("reply_id", reply.get("id", ""))) == content.source_reply_id
                ]
                if len(matching) != 1 or matching[0].get("body_sha256") != getattr(content, "body_sha256", None):
                    raise ValueError("correction conflicts with source evidence")
        else:
            expected = semantic_evidence_digest(evidence)
        if expected != self.evidence_digest:
            raise ValueError("semantic evidence digest mismatch")
        if self.payload.type == "finding-judgment":
            if evidence is None or not self.item_uid:
                raise ValueError("finding judgment requires evidence and an item target")
        elif self.item_uid is not None:
            raise ValueError("run-level observation cannot target a finding")
        if self.role in ("rater", "adjudicator") and MODEL_AUTHOR_RE.search(self.author):
            raise ValueError("model author cannot hold a human role")
        return self


class SnapshotMember(StrictModel):
    identity: Identity
    record_digest: Sha256
    shard: Annotated[str, StringConstraints(pattern=r"^[a-f0-9]{64}\.jsonl$")]
    shard_digest: Sha256


class SnapshotSource(StrictModel):
    repository: Identity
    revision: Annotated[str, StringConstraints(pattern=r"^[a-f0-9]{40}$")]
    manifest_sha256: Sha256 | None


class Snapshot(StrictModel):
    """Observe-time membership pinned by content digests; valid-time only controls eligibility."""

    schema_version: Literal["daydream.snapshot.v2"]
    snapshot_id: Sha256
    observed_before: str
    valid_before: str | None
    runs: list[SnapshotMember]
    observations: list[SnapshotMember]
    source: SnapshotSource | None

    @model_validator(mode="after")
    def _unique(self) -> Self:
        timestamp(self.observed_before)
        if self.valid_before is not None:
            timestamp(self.valid_before)
        for members in (self.runs, self.observations):
            if len({member.identity for member in members}) != len(members):
                raise ValueError("duplicate snapshot members")
        return self


def _parse_typed(
    raw: Mapping[str, Any] | str | bytes,
    model: type[Observation | Snapshot],
    version: str,
    name: str,
) -> Record:
    """Decode, version-gate and validate ``raw``, returning its canonical value."""
    with invalid(name):
        value = json.loads(raw) if isinstance(raw, (str, bytes)) else dict(raw)
    if not isinstance(value, dict) or value.get("schema_version") != version:
        raise InvalidRecord(f"invalid {name}: {'schema_version' if isinstance(value, dict) else 'record'}")
    with invalid(name):
        JSON.validate_python(value)
        model.model_validate(value)
        if value.get("role") == "model-suggested":
            value["review_required"] = True
        return dict(json.loads(canonical_json(value)))


def parse_observation(raw: Mapping[str, Any] | str | bytes) -> Record:
    return _parse_typed(raw, Observation, OBSERVATION_SCHEMA_VERSION, "ObservationRecord")


def parse_snapshot(raw: Mapping[str, Any] | str | bytes) -> Record:
    return _parse_typed(raw, Snapshot, SNAPSHOT_SCHEMA_VERSION, "Snapshot")


def validate_record_targets(runs: Sequence[Record], observations: Sequence[Record]) -> None:
    """Validate observation references against a complete collection of typed runs."""
    targets = {
        run["run_id"]: {item["item_uid"] for item in (run["findings"]["value"] or {}).get("items", [])} for run in runs
    }
    for record in observations:
        items = targets.get(record["run_id"])
        if items is None:
            raise StoreError("unknown_run_reference")
        if record.get("item_uid") is not None and record["item_uid"] not in items:
            raise StoreError("orphan_finding_reference")


@dataclass(frozen=True)
class SnapshotRecords:
    snapshot: Record
    runs: tuple[Record, ...]
    observations: tuple[Record, ...]
    eligible_observations: tuple[Record, ...]
    diagnostics: tuple[str, ...] = ()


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
        record: Mapping[str, Any] | str | bytes | os.PathLike[str],
        documents: Iterable[Mapping[str, Any]] | None = None,
    ) -> CommitResult:
        """Commit one immutable run through the core shard protocol; an identical retry is a no-op."""
        self._check_size(record)
        return commit_run(self.root, record, documents, max_record_bytes=self.max_record_bytes)

    def append_observation(self, record: Mapping[str, Any] | str | bytes) -> CommitResult:
        """Append history without overwriting prior decisions or source evidence."""
        parsed = self._parse(record, run=False)
        identity = parsed["observation_id"]
        data = self._payload(parsed)
        with store_lock(self.root) as diagnostics:
            path = self.root / "observations" / record_name(identity)
            if path.exists():
                previous = self._read_bytes(path)
                self._parse(previous, run=False)
                if previous == data:
                    return CommitResult(identity, _sha(data[:-1]), False, diagnostics)
                raise StoreError("immutable_identity_conflict")
            self._validate_target(parsed)
            self._atomic_write(path, data)
            return CommitResult(identity, _sha(data[:-1]), True, diagnostics)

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
        self, source: Mapping[str, Any], *, runs: Sequence[Record], observations: Sequence[Record]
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
            if not isinstance(value, dict) or not re.fullmatch(
                r"[A-Za-z0-9_][A-Za-z0-9_.-]*/[A-Za-z0-9_][A-Za-z0-9_.-]*", str(value.get("repository"))
            ):
                raise ValueError
            return SnapshotSource.model_validate({key: value.get(key) for key in SnapshotSource.model_fields})
        except ValueError, UnicodeError, RecursionError:
            raise StoreError("invalid_download_source") from None

    def _check_size(self, value: object) -> None:
        if isinstance(value, str):
            try:
                value = value.encode("utf-8")
            except UnicodeError:
                raise StoreError("invalid_or_unknown_record_schema") from None
        if isinstance(value, bytes) and len(value) > self.max_record_bytes:
            raise StoreError("record_too_large")

    def _parse(self, value: Any, *, run: bool) -> Record:  # noqa: ANN401 - untrusted input
        self._check_size(value)
        try:
            return parse_run(value) if run else parse_observation(value)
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
        record = self._parse(data, run=kind == "runs")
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
            path = self.root / "snapshots" / (snapshot_id + ".jsonl")
            if not path.exists():
                raise StoreError("unknown_snapshot")
            try:
                value = json.loads(self._read_bytes(path))
                if not isinstance(value, dict) or "diagnostics" in value:
                    raise StoreError("malformed_snapshot")
                if value.pop("snapshot_id") != snapshot_id or _sha(canonical_json(value).encode()) != snapshot_id:
                    raise StoreError("snapshot_digest_mismatch")
                if value["schema_version"] != SNAPSHOT_SCHEMA_VERSION:
                    raise StoreError("unknown_snapshot_schema")
                pinned = parse_snapshot({"snapshot_id": snapshot_id, **value})
            except (TypeError, KeyError, ValueError, RecursionError) as error:
                if isinstance(error, StoreError):
                    raise
                raise StoreError("malformed_snapshot") from None
            runs = tuple(
                self._load("runs", self.root / "runs" / member["shard"], member)[1] for member in pinned["runs"]
            )
            observations = tuple(
                self._load("observations", self.root / "observations" / member["shard"], member)[1]
                for member in pinned["observations"]
            )
        selected_runs = {run["run_id"]: run for run in runs}
        cutoff = timestamp(pinned["observed_before"])
        if any(timestamp(run["captured_at"]) > cutoff for run in runs):
            raise StoreError("snapshot_temporal_membership_conflict")
        for record in observations:
            if timestamp(record["observed_at"]) > cutoff:
                raise StoreError("snapshot_temporal_membership_conflict")
            if record["run_id"] not in selected_runs:
                raise StoreError("orphan_snapshot_observation")
        validate_record_targets(runs, observations)
        valid_cutoff = timestamp(pinned["valid_before"]) if pinned["valid_before"] else None
        eligible = tuple(
            record for record in observations if valid_cutoff is None or timestamp(record["valid_at"]) <= valid_cutoff
        )
        return SnapshotRecords({**pinned, "diagnostics": diagnostics}, runs, observations, eligible, diagnostics)


__all__ = [
    "AbsentEvidence",
    "AvailableEvidence",
    "CommitResult",
    "LocalRecordStore",
    "Observation",
    "Snapshot",
    "SnapshotRecords",
    "StoreError",
    "parse_observation",
    "parse_run",
    "parse_snapshot",
    "record_name",
    "reply_evidence_digest",
    "semantic_evidence_digest",
    "validate_record_targets",
]
