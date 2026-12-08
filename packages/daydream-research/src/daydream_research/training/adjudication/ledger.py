"""The per-snapshot judgment ledger: queues, tiers, reports and disposable exports.

Every view reads one immutable record snapshot. Queues, preview ledgers, materialized
annotations and export rows are disposable projections; judgments live only in
``LocalRecordStore``. Pinned evidence digests never transfer silently to changed evidence.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from functools import cached_property
from pathlib import Path
from typing import TYPE_CHECKING, Any

from daydream.json_utils import atomic_write_bytes, canonical_json, umask_derived_mode
from daydream_research.store import LocalRecordStore, SnapshotRecords
from daydream_research.training.adjudication.judgments import (
    HUMAN_ROLES,
    prior_adjudications,
)
from daydream_research.training.adjudication.queue import (
    build_queue,
    evidence_after_as_of,
    resolve_finding_tiers,
)
from daydream_research.training.models import (
    ADJUDICATION_LABELER_VERSION,
    ANNOTATION_SNAPSHOT_SCHEMA_VERSION,
    DECISIVE_DISPOSITIONS,
    HUMAN_LABELER_VERSION,
    NON_DECISIVE_DISPOSITIONS,
    REPLY_CLASSIFIER_VERSION,
    record_finding_id,
    thaw_json,
)
from daydream_research.training.projection import extract_profile
from daydream_research.training.record_evidence import (
    finding_observations,
    sessions_from_snapshot,
    validate_output_path,
)

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

QUEUE_SCHEMA_VERSION = "daydream.annotation-queue.v3"
EXPORT_SCHEMA_VERSION = "daydream.annotation-export.v3"
PREVIEW_LEDGER_FILENAME = "preview-ledger.json"
MANIFEST_FILENAME = "preview-manifest.json"
ANNOTATIONS_FILENAME = "annotations.jsonl"
_EXPORT_ITEM_KEYS = (
    "record_id",
    "item_uid",
    "evidence_digest",
    "fingerprint",
    "disposition",
    "evidence",
    "reply_captures",
    "correction",
    "session_id",
    "trajectory_id",
    "segment_id",
    "tier",
    "posterior_eligible",
    "rubric_version",
)


class AnnotationDriftError(ValueError):
    def __init__(self, message: str, requeued_record_ids: list[str]) -> None:
        super().__init__(message)
        self.requeued_record_ids = requeued_record_ids


def canonical_record(
    session: Mapping[str, Any], resolution: Mapping[str, Any], *, evidence_observed_at: str, as_of: str | None
) -> dict[str, Any]:
    """Build the canonical per-finding annotation record for one resolution.

    ``record_id`` is always recomputed from the host finding identity, never trusted from a
    stored copy. Missing or invalid required fields fail closed naming the field.
    """
    for field, valid in (
        ("fingerprint", isinstance(resolution.get("fingerprint"), str) and resolution["fingerprint"]),
        ("disposition", resolution.get("disposition") in DECISIVE_DISPOSITIONS | NON_DECISIVE_DISPOSITIONS),
        ("evidence_digest", isinstance(resolution.get("evidence_digest"), str) and resolution["evidence_digest"]),
    ):
        if not valid:
            raise ValueError(
                f"canonical record for item {resolution.get('item_uid')!r}: missing or invalid required field {field!r}"
            )
    # Provenance comes from the session's one resolution row joined by fingerprint.
    rows = [row for row in session.get("resolutions") or [] if row.get("fingerprint") == resolution["fingerprint"]]
    if len(rows) != 1:
        raise ValueError(
            f"canonical record: session {session['session_id']!r} has {len(rows)} resolution rows "
            f"for fingerprint {resolution['fingerprint']!r}; expected exactly 1"
        )
    row = rows[0]
    record: dict[str, Any] = {
        "record_id": record_finding_id(
            session["session_id"], session["trajectory_id"], session["segment_id"], row["item_uid"]
        ),
        "item_uid": row["item_uid"],
        "fingerprint": resolution["fingerprint"],
        "disposition": resolution["disposition"],
        "evidence": thaw_json(resolution.get("evidence") or []),
        "reply_captures": thaw_json(resolution.get("reply_captures", [])),
        "correction": thaw_json(resolution.get("correction")),
        "evidence_digest": resolution["evidence_digest"],
        "session_id": session["session_id"],
        "trajectory_id": session["trajectory_id"],
        "segment_id": session["segment_id"],
        "profile": extract_profile(row),
        "rubric_version": ADJUDICATION_LABELER_VERSION,
        "classifier_version": REPLY_CLASSIFIER_VERSION,
        "labeler_version": HUMAN_LABELER_VERSION,
        "schema_version": f"annotation-snapshot/{ANNOTATION_SNAPSHOT_SCHEMA_VERSION}",
        "evidence_observed_at": evidence_observed_at,
        # A self-contained session view lets queue and projection consumers rebuild from
        # canonical records without a second shape.
        "resolutions": [thaw_json(row)],
    }
    if as_of is not None:
        record["as_of"] = as_of
    return record


def _write_json(path: Path, value: Any) -> None:  # noqa: ANN401 - any JSON value
    atomic_write_bytes(path, (canonical_json(value) + "\n").encode(), mode=0o600)


def _write_annotations(path: Path, records: Sequence[Mapping[str, Any]]) -> None:
    payload = "".join(canonical_json(r) + "\n" for r in records).encode()
    atomic_write_bytes(path, payload, mode=0o600, fsync=True, dir_fsync=True)


@dataclass(frozen=True)
class SnapshotLedger:
    """One frozen snapshot's judgment state and every disposable view derived from it.

    The snapshot is read on first use, after a view has refused an output that overlaps
    the authoritative record namespace.
    """

    store: LocalRecordStore
    snapshot_id: str

    @classmethod
    def from_state(cls, state_dir: Path) -> tuple[SnapshotLedger, list[dict[str, Any]]]:
        """Reopen a built queue, refusing one that differs from its frozen evidence."""
        reference = json.loads((state_dir / "reference.json").read_text())
        if reference.get("schema_version") != QUEUE_SCHEMA_VERSION:
            raise ValueError("invalid annotation queue reference")
        ledger = cls(LocalRecordStore(Path(reference["store"])), reference["snapshot_id"])
        queue = json.loads((state_dir / "queue.json").read_text())
        if queue != ledger.queue():
            raise ValueError("annotation queue differs from its frozen evidence; rebuild queue")
        return ledger, queue

    @cached_property
    def records(self) -> SnapshotRecords:
        return self.store.read_snapshot(self.snapshot_id)

    @cached_property
    def observations(self) -> list[dict[str, Any]]:
        return finding_observations(self.records)

    def _output(self, path: Path) -> None:
        validate_output_path(self.store.root, path)

    def queue(self, *, include_decisive: bool = False) -> list[dict[str, object]]:
        return build_queue(
            sessions_from_snapshot(self.records, overlay_judgments=False),
            prior_observations=prior_adjudications([o for o in self.observations if o["role"] != "automatic"]),
            include_decisive=include_decisive,
        )

    def build(self, state_dir: Path) -> list[dict[str, object]]:
        self._output(state_dir)
        queue = self.queue()
        _write_json(
            state_dir / "reference.json",
            {"schema_version": QUEUE_SCHEMA_VERSION, "store": str(self.store.root), "snapshot_id": self.snapshot_id},
        )
        _write_json(state_dir / "queue.json", queue)
        return queue

    def unresolved(self, queue: Sequence[Mapping[str, Any]]) -> list[Mapping[str, Any]]:
        """Queue items without a current, unconflicted, reviewed human judgment on their digest.

        Queue evidence stays frozen; only judgment history for the selected runs advances
        during labeling. This never reads mutable run or bundle evidence.
        """
        runs = {r["run_id"] for r in self.records.runs}
        history = tuple(o for o in self.store.read_records()["observations"] if o["run_id"] in runs)
        current = SnapshotRecords(self.records.snapshot, self.records.runs, history, history)
        prior = prior_adjudications(finding_observations(current))
        return [
            item
            for item in queue
            if (p := prior.get(str(item["record_id"]))) is None
            or p["role"] not in HUMAN_ROLES
            or p["evidence_digest"] != item["evidence_digest"]
            or p["conflict"]
            or p["review_required"]
        ]

    def resolved_items(self) -> list[dict[str, Any]]:
        """The complete finding population with tiers resolved at the snapshot's valid time."""
        return resolve_finding_tiers(
            self.queue(include_decisive=True), self.observations, as_of=self.records.snapshot["valid_before"]
        )

    def annotations(self) -> list[dict[str, Any]]:
        records = [
            canonical_record(
                session,
                resolution,
                evidence_observed_at=self.records.snapshot["observed_before"],
                as_of=self.records.snapshot["valid_before"],
            )
            for session in sessions_from_snapshot(self.records)
            for resolution in session["resolutions"]
        ]
        return sorted(records, key=lambda r: r["record_id"])

    def materialize(self, out_dir: Path, *, dry_run: bool = False) -> dict[str, Any]:
        self._output(out_dir)
        annotations = self.annotations()
        summary = {"snapshot_id": self.snapshot_id, "record_count": len(annotations)}
        if not dry_run:
            _write_annotations(out_dir / ANNOTATIONS_FILENAME, annotations)
            atomic_write_bytes(
                out_dir / MANIFEST_FILENAME,
                (canonical_json({"schema_version": EXPORT_SCHEMA_VERSION, **summary}) + "\n").encode(),
                mode=0o600,
                fsync=True,
                dir_fsync=True,
            )
        return summary

    def harvest_snapshot(self, materialize_dir: Path) -> dict[str, Any]:
        """Fail before export writes on changed evidence or an incomplete population.

        Materialization is a disposable projection, never a second authoritative annotation store.
        """
        self._output(materialize_dir)
        if json.loads((materialize_dir / MANIFEST_FILENAME).read_text()).get("schema_version") != EXPORT_SCHEMA_VERSION:
            raise ValueError("invalid annotation export schema")
        path = materialize_dir / ANNOTATIONS_FILENAME
        if not path.is_file():
            raise FileNotFoundError("annotation export missing")
        try:
            old = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
        except OSError, ValueError:
            raise ValueError("invalid annotation export") from None
        fresh = self.annotations()
        previous = {r["record_id"]: r for r in old}
        if len(previous) != len(old):
            raise ValueError("duplicate finding identities in annotation export")
        current = {r["record_id"]: r for r in fresh}
        drifted = sorted(
            set(previous).symmetric_difference(current)
            | {
                i
                for i in previous.keys() & current.keys()
                if previous[i]["evidence_digest"] != current[i]["evidence_digest"]
            }
        )
        if drifted:
            raise AnnotationDriftError("annotation evidence changed; rematerialize and adjudicate", drifted)
        _write_annotations(path, fresh)
        return {
            "snapshot_id": self.snapshot_id,
            "record_count": len(fresh),
            "evidence_after_as_of": [r["record_id"] for r in fresh if evidence_after_as_of(r, r.get("as_of"))],
        }

    def preview(self, state_dir: Path) -> dict[str, Any]:
        """Pin each queue item's evidence digest in a disposable preview ledger."""
        self._output(state_dir)
        items = self.queue()
        pinned = {
            "snapshot_id": self.snapshot_id,
            "items": [
                {k: item[k] for k in ("disposition", "evidence_digest", "fingerprint", "record_id", "status")}
                for item in items
            ],
        }
        ledger = {**pinned, "ledger_digest": hashlib.sha256(canonical_json(pinned).encode()).hexdigest()}
        path = state_dir / PREVIEW_LEDGER_FILENAME
        prior = {
            i["record_id"]: i["evidence_digest"]
            for i in (json.loads(path.read_text())["items"] if path.is_file() else [])
        }
        drifted = [
            i["record_id"] for i in items if i["record_id"] in prior and prior[i["record_id"]] != i["evidence_digest"]
        ]
        _write_json(path, ledger)
        return {
            "snapshot_id": self.snapshot_id,
            "ledger_digest": ledger["ledger_digest"],
            "item_count": len(items),
            "drifted_record_ids": drifted,
        }

    def export_rows(self, state_dir: Path) -> list[dict[str, Any]]:
        """Build record_id-sorted export rows against the preview ledger's pinned digests.

        Missing ledgers, unknown IDs and digest drift fail before writing; drifted evidence is
        never re-pinned. Rows use the projector adjudication shape plus record_id and evidence_digest.
        """
        path = state_dir / PREVIEW_LEDGER_FILENAME
        if not path.is_file():
            raise FileNotFoundError(
                f"preview ledger not found (run `daydream-research adjudicate preview` first): {path}"
            )
        try:
            pinned = json.loads(path.read_text(encoding="utf-8"))["items"]
        except (OSError, json.JSONDecodeError) as exc:
            raise ValueError("unreadable preview ledger") from exc
        items = self.queue()
        fresh = {str(item["record_id"]): str(item["evidence_digest"]) for item in items}
        unknown = [str(p["record_id"]) for p in pinned if str(p["record_id"]) not in fresh]
        if unknown:
            raise ValueError(
                f"preview ledger record_id {unknown[0]!r} is absent from the "
                "freshly built adjudication queue over the selected snapshot"
            )
        drifted = [str(p["record_id"]) for p in pinned if fresh[str(p["record_id"])] != str(p["evidence_digest"])]
        if drifted:
            raise AnnotationDriftError(
                f"evidence digests drifted from the preview ledger for "
                f"{len(drifted)} finding(s); re-run `daydream-research adjudicate preview` and re-adjudicate. "
                f"Requeued record_ids: {drifted}",
                drifted,
            )
        rows = [
            {
                **{key: item[key] for key in _EXPORT_ITEM_KEYS},
                "profile": str(item["profile"]),
                "exclusion_reason": (
                    f"non-decisive disposition {item['disposition']!r} — missing decisive human verdict "
                    "(evidence carried for the adjudication pass)"
                )
                if item["tier"] == "task-only"
                else None,
            }
            for item in resolve_finding_tiers(items, self.observations, as_of=self.records.snapshot["valid_before"])
        ]
        return sorted(rows, key=lambda row: str(row["record_id"]))

    def export(self, state_dir: Path, out: Path | None, *, dry_run: bool) -> list[dict[str, Any]]:
        """Write canonical export rows unless ``dry_run``, checked against the pinned preview ledger.

        A missing ledger is pinned first; an existing one is never re-pinned here, so evidence that drifted
        since ``preview`` raises AnnotationDriftError instead of exporting.
        """
        self._output(state_dir)
        if out is not None:
            self._output(out)
        if not (state_dir / PREVIEW_LEDGER_FILENAME).is_file():
            self.preview(state_dir)
        rows = self.export_rows(state_dir)
        if out is not None and not dry_run:
            payload = "".join(canonical_json(row) + "\n" for row in rows).encode("utf-8")
            atomic_write_bytes(out, payload, fsync=False, dir_fsync=False, mode=umask_derived_mode())
        return rows
