"""Project per-finding training examples from immutable record snapshots, offline.

Tiers come solely from disposition and human/developer evidence, so LLM self-scores never
promote a record to gold. Splits derive from record id and a pinned salt. Optional share caps
keep the lowest record ids until every capped dimension satisfies its limit. Every emitted
line validates against ``CorpusRecord`` before any output is written.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import TYPE_CHECKING, Any, cast

from pydantic import ValidationError

from daydream.json_utils import atomic_write_bytes, canonical_json
from daydream.run_record.model import evidence_document_view
from daydream_research.store import LocalRecordStore
from daydream_research.training.corpus_record import CorpusRecord, Split
from daydream_research.training.models import (
    EXCLUSION_PATH,
    LABELER_POLICY_VERSION,
    REPLY_CLASSIFIER_VERSION,
    RUBRIC_SCHEMA_VERSION,
    load_exclusion_list,
    normalize_repo_slug,
)
from daydream_research.training.projection import (
    SHARE_DIMENSION_NAMES,
    Record,
    ShareCapRangeError,
    apply_share_caps,
    assign_split,
    extract_profile,
    first_segment_trajectory,
    project_findings,
    refuse_posterior_evidence,
    share_caps_report,
)
from daydream_research.training.record_evidence import section_value, sessions_from_snapshot

if TYPE_CHECKING:
    from collections.abc import Sequence

    from daydream_research.store import SnapshotRecords

SOURCE_IDENTITY_VERSION = "record-snapshot-v2"
REASON_CODE_C5_EXCLUDED_REPO = "c5_excluded_repo"
REASON_CODE_REPO_IDENTITY_MISSING = "repo_identity_missing"
SEGMENT_ID = "seg-0"
"""Findings belong to the first trajectory segment in captured fork order."""

SPLIT_FILENAMES: dict[Split, str] = {
    "train": "train.jsonl",
    "validation": "validation.jsonl",
    "holdout": "holdout.jsonl",
}


@dataclass(frozen=True)
class BuildFrozenCorpusConfig:
    """Pinned input membership and projection settings; no network or repository checkout required."""

    out_dir: Path
    store_dir: Path
    snapshot_id: str
    as_of: str | None = None
    holdout_rate: float = 0.1
    val_rate: float = 0.1
    salt: str = "daydream-projection-salt"
    max_repo_share: float | None = None
    max_profile_share: float | None = None

    def __post_init__(self) -> None:
        for dimension in SHARE_DIMENSION_NAMES:
            share = getattr(self, f"max_{dimension}_share")
            if share is not None and not 0 < share <= 1:
                raise ShareCapRangeError(dimension, share)
        for name in ("out_dir", "store_dir"):
            object.__setattr__(self, name, Path(getattr(self, name)))
        output_root = self.out_dir.expanduser().resolve()
        store_root = self.store_dir.expanduser().resolve()
        if output_root.is_relative_to(store_root) or store_root.is_relative_to(output_root):
            raise ValueError("corpus output overlaps the record store namespace")
        if self.holdout_rate < 0 or self.val_rate < 0 or self.holdout_rate + self.val_rate > 1:
            raise ValueError("split rates must be nonnegative and sum to at most 1")
        if self.as_of is not None:
            object.__setattr__(self, "as_of", _utc_iso(self.as_of))


def _utc_iso(as_of: str) -> str:
    value = datetime.fromisoformat(as_of)
    if value.tzinfo is None or value.utcoffset() != timedelta(0):
        raise ValueError("as_of must be a UTC timestamp")
    return value.astimezone(UTC).isoformat()


def _max_valid_at(evidence: Sequence[object], base: str | None) -> str | None:
    result = base
    for item in evidence:
        if isinstance(item, Mapping) and item.get("valid_at"):
            candidate = str(item["valid_at"])
            if result is None or datetime.fromisoformat(candidate) > datetime.fromisoformat(result):
                result = candidate
    return result


def _slug(value: object) -> str:
    return normalize_repo_slug(value) if isinstance(value, str) else ""


def _repo_slugs(frozen: SnapshotRecords, run_ids: Sequence[str]) -> dict[str, str]:
    """Admit every run's repository identity, or refuse the whole projection (C5 exclusions included)."""
    runs = {run["run_id"]: run for run in frozen.runs}
    repo_slugs: dict[str, str] = {}
    refusals: list[tuple[str, str]] = []
    excluded = {slug.casefold() for slug in load_exclusion_list()}
    for run_id in run_ids:
        task = section_value(runs[run_id], "original_task") or {}
        slug = _slug(task.get("repository", {}).get("repo_slug"))
        if not slug:
            refusals.append((run_id, REASON_CODE_REPO_IDENTITY_MISSING))
        elif {slug.casefold(), _slug(task.get("pr", {}).get("repo")).casefold()} & excluded:
            refusals.append((run_id, REASON_CODE_C5_EXCLUDED_REPO))
        else:
            repo_slugs[run_id] = slug
    if refusals:
        details = "\n".join(f"{reason}: {run_id}" for run_id, reason in sorted(refusals))
        raise ValueError(f"repository identity gate: refusing to project; no output written\n{details}")
    return repo_slugs


@dataclass(frozen=True)
class _RunPins:
    """Per-run projection inputs shared by every emitted record of that run."""

    config: BuildFrozenCorpusConfig
    as_of: str | None
    hub_commit: str | None
    repo_slug: str
    run_digest: str
    content_digests: list[str]


def _validated(record: Record) -> Record:
    """Fail closed unless the emitted line is a valid ``CorpusRecord``; name the fields, never their values."""
    try:
        CorpusRecord.model_validate_json(canonical_json(record))
    except ValidationError as exc:
        fields = sorted({".".join(map(str, error["loc"])) for error in exc.errors()})
        raise ValueError(f"record {record['record_id']}: corpus record schema violation in {fields}") from None
    return record


def _emitted_record(
    record: Record, resolution: Mapping[str, Any], run: Mapping[str, Any], annotation: object, pins: _RunPins
) -> Record:
    """Attach profile, lineage, finding text and task identity to one decisive projected record."""
    run_id = str(record["session_id"])
    evidence = cast("list[Record]", record["evidence"])
    refuse_posterior_evidence(run_id, str(record["finding_fingerprint"]), evidence, pins.as_of)
    profile = extract_profile(resolution)
    record["profile"] = profile if any(profile.values()) else extract_profile(run["provenance"])
    config = pins.config
    lineage: dict[str, Any] = {
        "hub_commit": pins.hub_commit,
        "snapshot_id": config.snapshot_id,
        "source_identity_version": SOURCE_IDENTITY_VERSION,
        "content_digests": pins.content_digests,
        "labeler_policy_version": LABELER_POLICY_VERSION,
        "reply_classifier_version": REPLY_CLASSIFIER_VERSION,
        "rubric_schema_version": RUBRIC_SCHEMA_VERSION,
        "as_of": pins.as_of,
        "valid_at": _max_valid_at(evidence, pins.as_of),
        "split": assign_split(
            str(record["record_id"]), holdout_rate=config.holdout_rate, val_rate=config.val_rate, salt=config.salt
        ),
        "exclusion_reason": None,
        "repo_slug": pins.repo_slug,
    }
    findings = run["findings"]["value"]["items"] if run["findings"]["status"] == "available" else []
    text = next((item.get("body") for item in findings if item["item_uid"] == record["item_uid"]), None)
    if isinstance(text, str):
        record["finding_text"] = text
        record["finding_text_sha256"] = hashlib.sha256(text.encode()).hexdigest()
    task = run["original_task"]["value"] if run["original_task"]["status"] == "available" else {}
    revision = task.get("analyzed_revision", {})
    shas = {
        "base_sha": revision.get("pr_base_sha") or revision.get("merge_base_sha"),
        "head_sha": revision.get("head_sha"),
    }
    task_identity: dict[str, Any] = {"repo_slug": pins.repo_slug, **{name: sha for name, sha in shas.items() if sha}}
    if task.get("diff"):
        record["diff"] = task["diff"]
        diff = {
            "diff_digest": task["diff_sha256"],
            "diff_ref": {"run_id": run_id, "record_digest": pins.run_digest, "section": "original_task.diff"},
        }
        task_identity.update(diff)
        lineage.update(diff)
    record.update(lineage=lineage, task_identity=task_identity, schema_version="4")
    if annotation is not None:
        record["annotation"] = annotation
    return _validated(record)


def _project_run(frozen: SnapshotRecords, row: Mapping[str, Any], pins: _RunPins) -> tuple[list[Record], list[Record]]:
    """Project one run's findings into its first trajectory segment; task-only findings go to adjudication."""
    run_id = str(row["session_id"])
    run = next(run for run in frozen.runs if run["run_id"] == run_id)
    trajectory_section = run["trajectories"]
    if trajectory_section["status"] != "available":
        raise ValueError(f"run {run_id}: retained trajectories are required for corpus projection")
    root = next(
        document for document in trajectory_section["value"]["documents"] if document["trajectory_id"] == run_id
    )
    trajectory_id = first_segment_trajectory(evidence_document_view(root))
    projected, report = project_findings(
        {
            "session_id": run_id,
            "trajectory_id": trajectory_id,
            "segment_id": SEGMENT_ID,
            "resolutions": row["resolutions"],
        }
    )
    resolution_by_uid = {str(item["item_uid"]): item for item in row["resolutions"]}
    records = [
        _emitted_record(record, resolution_by_uid[str(record["item_uid"])], run, row.get("annotation"), pins)
        for record in projected
        if record["tier"] != "task-only"
    ]
    return records, [{"session_id": run_id, **entry} for entry in report]


def _pinned_as_of(frozen: SnapshotRecords, as_of: str | None) -> str | None:
    pin = frozen.snapshot["valid_before"]
    if as_of is not None and (pin is None or datetime.fromisoformat(pin) != datetime.fromisoformat(as_of)):
        raise ValueError("as_of must match the frozen snapshot valid_before pin")
    return as_of or pin


def _dump_jsonl(records: list[Record]) -> bytes:
    return "".join(canonical_json(record) + "\n" for record in records).encode("utf-8")


def _dump_json(value: object) -> bytes:
    return (json.dumps(value, sort_keys=True, indent=2, ensure_ascii=False) + "\n").encode("utf-8")


def _write_artifact(path: Path, data: bytes) -> None:
    atomic_write_bytes(path, data, fsync=False, dir_fsync=False, mode=None)


def _write_outputs(
    out_dir: Path,
    records: list[Record],
    splits: dict[Split, list[Record]],
    adjudication: list[Record],
    lineage: dict[str, Any],
) -> None:
    """Write every artifact, checksums, and finally ``_SUCCESS``, which consumers require."""
    _write_artifact(out_dir / "corpus.jsonl", _dump_jsonl(records))
    for split_name, filename in SPLIT_FILENAMES.items():
        _write_artifact(out_dir / filename, _dump_jsonl(splits[split_name]))
    _write_artifact(out_dir / "adjudication-report.json", _dump_json(adjudication))
    _write_artifact(out_dir / "schema.json", _dump_json(CorpusRecord.model_json_schema()))
    _write_artifact(out_dir / "lineage.json", _dump_json(lineage))
    output_names = (
        "corpus.jsonl",
        *SPLIT_FILENAMES.values(),
        "adjudication-report.json",
        "schema.json",
        "lineage.json",
    )
    sums = "".join(
        f"{hashlib.sha256((out_dir / name).read_bytes()).hexdigest()}  {name}\n" for name in sorted(output_names)
    )
    _write_artifact(out_dir / "SHA256SUMS", sums.encode("utf-8"))
    _write_artifact(out_dir / "_SUCCESS", b"ok\n")


def _project_snapshot(
    frozen: SnapshotRecords, config: BuildFrozenCorpusConfig, as_of: str | None
) -> tuple[list[Record], list[Record]]:
    """Project every run behind the repository identity gate, sorted by record id and fingerprint."""
    source = frozen.snapshot.get("source") or {}
    sessions = sessions_from_snapshot(frozen)
    repo_slugs = _repo_slugs(frozen, [row["session_id"] for row in sessions])
    run_digests = {member["identity"]: member["record_digest"] for member in frozen.snapshot["runs"]}
    records: list[Record] = []
    adjudication: list[Record] = []
    for row in sessions:
        run_id = row["session_id"]
        observation_ids = {obs["observation_id"] for obs in frozen.eligible_observations if obs["run_id"] == run_id}
        observation_digests = sorted(
            member["record_digest"] for member in frozen.snapshot["observations"]
            if member["identity"] in observation_ids
        )
        pins = _RunPins(
            config=config,
            as_of=as_of,
            hub_commit=source.get("revision"),
            repo_slug=repo_slugs[run_id],
            run_digest=run_digests[run_id],
            content_digests=[run_digests[run_id], *observation_digests],
        )
        run_records, run_adjudication = _project_run(frozen, row, pins)
        records.extend(run_records)
        adjudication.extend(run_adjudication)
    records.sort(key=lambda r: str(r["record_id"]))
    adjudication.sort(key=lambda r: str(r["fingerprint"]))
    return records, adjudication


def _lineage(
    frozen: SnapshotRecords, config: BuildFrozenCorpusConfig, as_of: str | None, records: list[Record],
    splits: Mapping[Split, list[Record]], extra: Mapping[str, Any],
) -> dict[str, Any]:
    source = frozen.snapshot.get("source") or {}
    return {
        "schema_version": "lineage",
        "source_identity_version": SOURCE_IDENTITY_VERSION,
        "snapshot_id": config.snapshot_id,
        "snapshot": {key: value for key, value in frozen.snapshot.items() if key != "diagnostics"},
        "hub_commit": source.get("revision"),
        "source_hub_commit": source.get("revision"),
        "source_repository": source.get("repository"),
        "content_digests": {
            f"{kind}/{member['identity']}": member["record_digest"]
            for kind in ("runs", "observations")
            for member in frozen.snapshot[kind]
        },
        "labeler_policy_version": LABELER_POLICY_VERSION,
        "reply_classifier_version": REPLY_CLASSIFIER_VERSION,
        "rubric_schema_version": RUBRIC_SCHEMA_VERSION,
        "as_of": as_of,
        # Aggregate only emitted evidence; capped-out records must not advance lineage valid_at.
        "valid_at": _max_valid_at([cast("Record", rec["lineage"]) for rec in records], as_of),
        "salt": config.salt,
        "holdout_rate": config.holdout_rate,
        "val_rate": config.val_rate,
        "trajectory_set_hash": hashlib.sha256(
            "\n".join(sorted({str(r["session_id"]) for r in records})).encode("utf-8")
        ).hexdigest(),
        "split_counts": {name: len(split) for name, split in splits.items()},
        **extra,
        "exclusion_list_digest": hashlib.sha256(EXCLUSION_PATH.read_bytes()).hexdigest(),
    }


def build_frozen_corpus(config: BuildFrozenCorpusConfig) -> dict[str, Any]:
    """Project verified snapshot evidence; gate all admission before writing any output.

    IDs use stable host UID identities; source lineage pins captured run/trajectory
    identity and immutable snapshot membership.
    """
    frozen = LocalRecordStore(config.store_dir).read_snapshot(config.snapshot_id)
    as_of = _pinned_as_of(frozen, config.as_of)
    records, adjudication = _project_snapshot(frozen, config, as_of)
    exclusions_by_reason = {"non-decisive-adjudication": len(adjudication)}
    extra: dict[str, Any] = {}
    share_limits = {name: getattr(config, f"max_{name}_share") for name in SHARE_DIMENSION_NAMES}
    if any(limit is not None for limit in share_limits.values()):
        records, share_exclusions = apply_share_caps(records, share_limits)
        exclusions_by_reason.update({f"share-cap:{k}": n for k, n in share_exclusions.items()})
        extra["share_caps"] = share_caps_report(records, share_exclusions, share_limits)
    extra.update(adjudication_count=len(adjudication), exclusions_by_reason=dict(sorted(exclusions_by_reason.items())))
    splits = {
        name: [r for r in records if cast("dict[str, Any]", r["lineage"])["split"] == name] for name in SPLIT_FILENAMES
    }
    lineage = _lineage(frozen, config, as_of, records, splits, extra)
    _write_outputs(config.out_dir, records, splits, adjudication, lineage)
    return {"emitted": len(records), "adjudication": len(adjudication)}
