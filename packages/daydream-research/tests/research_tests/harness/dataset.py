"""Observation records and public snapshot reads shared by record-store tests."""

from typing import TYPE_CHECKING, Any

from daydream_research.observation import semantic_evidence_digest

if TYPE_CHECKING:
    from daydream_research.store import LocalRecordStore, SnapshotRecords


def observation(observation_id: str = "judgment-1", **overrides: object) -> dict[str, Any]:
    return {
        "schema_version": "daydream.observation.v4",
        "observation_id": observation_id,
        "run_id": "run-1",
        "item_uid": "item:1",
        "valid_at": "2026-10-04T11:00:00Z",
        "observed_at": "2026-10-04T12:00:00Z",
        "source": "manual",
        "author": "alice",
        "role": "rater",
        "policy_version": "policy-1",
        "rubric_version": "rubric-1",
        "evidence_digest": semantic_evidence_digest({"reply": "confirmed"}),
        "semantic_evidence": {"reply": "confirmed"},
        "payload": {"type": "finding-judgment", "disposition": "accepted", "rationale": "reproduced"},
        **overrides,
    }


def read_records(store: LocalRecordStore) -> SnapshotRecords:
    snapshot = store.select_snapshot(observed_before="2100-01-01T00:00:00Z")
    return store.read_snapshot(snapshot["snapshot_id"])
