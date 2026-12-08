"""Test fixture: encode a document view as real evidence lines, standard library only.

The encoding matches Daydream's journal (one canonical typed JSONL record per line,
a sequence number and a verified seal), so tests exercise evidence.py as it reads
actual captures.
"""

import hashlib
import json

_REDUCED = ("phase_events", "subtrajectories", "request_contexts", "run_ended_at", "snapshot_at", "partial",
            "active_dispatches")


def _line(seq, kind, fields):
    record = {"kind": kind, "seq": seq, "time_unix_nano": 1, **fields}
    return (json.dumps(record, ensure_ascii=True, separators=(",", ":"), allow_nan=False) + "\n").encode()


def evidence_bytes(view, session_id, *, sealed=True):
    """Encode one view: open record, steps, phase events, summaries and a verified seal."""
    extra = dict(view.get("extra") or {})
    records = [("open", {
        "session_id": view.get("session_id", session_id), "trajectory_id": view["trajectory_id"],
        "descriptor": "", "parent_trajectory_id": view.get("parent_trajectory_id"), "run_flow": "deep",
        "agent_version": "test", "agent_model_name": (view.get("agent") or {}).get("model_name", "codex"),
        "extra": {key: value for key, value in extra.items() if key not in _REDUCED}})]
    records += [("step", {"step": step}) for step in view.get("steps", [])]
    records += [("phase_event", event) for event in extra.get("phase_events", [])]
    records += [("subtrajectory", {"summary": summary}) for summary in extra.get("subtrajectories", [])]
    records += [("request_context", context) for context in (extra.get("request_contexts") or {}).values()]
    raw = b"".join(_line(seq, kind, fields) for seq, (kind, fields) in enumerate(records))
    if sealed:
        raw += _line(len(records), "seal", {
            "run_ended_at": extra.get("run_ended_at", "2026-10-17T00:00:00Z"), "aborted": False,
            "capture_complete": True, "failed_documents": [],
            "final_metrics": view.get("final_metrics") or {"total_steps": len(view.get("steps", []))},
            "record_count": len(records), "sha256": hashlib.sha256(raw).hexdigest()})
    return raw


def v6_record(record):
    """Encode a test record whose documents are written as views into a real ``daydream.run.v6`` record."""
    section = record.get("trajectories") or {}
    value = section.get("value") if isinstance(section, dict) else None
    if not isinstance(value, dict) or "documents" not in value:
        return record
    documents = []
    for view in value["documents"]:
        raw = evidence_bytes(view, record["run_id"])
        documents.append({"trajectory_id": view["trajectory_id"], "session_id": view.get("session_id", record["run_id"]),
                          "sha256": hashlib.sha256(raw).hexdigest(), "evidence_jsonl": raw.decode("ascii")})
    return {**record, "trajectories": {**section, "value": {**value, "documents": documents}}}
