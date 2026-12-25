"""Shared recorder, evidence document, and unified-diff test builders."""

from __future__ import annotations

import hashlib
import tempfile
from pathlib import Path
from typing import TYPE_CHECKING, Any, TypedDict, Unpack, cast

from pydantic import ValidationError

from daydream.backends import ResultEvent, TextEvent
from daydream.evidence.journal import JournalWriter, TrajectoryDocumentReference, read_document_view
from daydream.evidence.models import (
    PHASE_RECORD,
    RUN_DOCUMENT_NAME,
    DaydreamRunFlow,
    LegacyPhaseEvent,
    OpenRecord,
    SealRecord,
    SnapshotRecord,
    StepRecord,
    SummaryRecord,
    run_document_path,
    siblings_directory,
)
from daydream.evidence.recorder import EvidenceRecorder
from daydream.run_record.model import portable_evidence_document
from daydream.run_record.stream import write_run_record_stream
from tests.harness.dataset import run_record

if TYPE_CHECKING:
    from collections.abc import Iterable, Mapping

    from daydream.evidence.accumulator import AttemptAccumulator
    from daydream.evidence.recorder import TrajectoryDocumentWriter, TrajectoryWriteCallback


class RecorderOverrides(TypedDict, total=False):
    artifact_run_dir: Path | None
    document_writer: TrajectoryDocumentWriter | None
    explicit_path: bool
    identity: Mapping[str, object]


class DocumentFields(TypedDict, total=False):
    steps: tuple[dict[str, Any], ...]
    extra: dict[str, Any] | None
    subtrajectories: tuple[dict[str, Any], ...]
    parent: str | None
    sealed: bool


def make_recorder(tmp_path: Path, *, run_flow: DaydreamRunFlow = DaydreamRunFlow.NORMAL, agent_model_name: str = "opus",
    on_write: TrajectoryWriteCallback | None = None, path: Path | None = None, session_id: str = "test",
    **overrides: Unpack[RecorderOverrides],
) -> EvidenceRecorder:
    """Build a tmp_path recorder with explicit identity/path and field overrides."""
    return EvidenceRecorder(
        path=path if path is not None else tmp_path / ".daydream" / RUN_DOCUMENT_NAME, run_flow=run_flow,
        target_dir=tmp_path, agent_model_name=agent_model_name, session_id=session_id, on_write=on_write, **overrides,
    )


def read_trajectory(path: Path | TrajectoryDocumentReference) -> dict[str, Any]:
    """Reduce the evidence document at *path* (or a reference's prefix) to its view."""
    return read_document_view(path.read_bytes())


def _append_phase_event(writer: JournalWriter, event: object, *, allow_legacy: bool) -> None:
    cleaned = {k: v for k, v in event.items() if k != "trajectory_id"} if isinstance(event, dict) else event
    if isinstance(cleaned, dict) and (not isinstance(cleaned.get("timestamp"), str) or not cleaned["timestamp"]):
        raise ValueError("phase_event requires a non-empty timestamp string")
    if not allow_legacy:
        writer.append(PHASE_RECORD.validate_python(cleaned, strict=False))
        return
    try:
        writer.append(PHASE_RECORD.validate_python(cleaned, strict=False))
    except ValidationError:
        writer.append(cast("Any", LegacyPhaseEvent.model_validate(cleaned)))


def write_evidence(path: Path, payload: Mapping[str, Any], *, parent: str | None = None,
                   sealed: bool = True, allow_legacy_phase_events: bool = False) -> TrajectoryDocumentReference:
    """Write a document view as real evidence records; ``extra.snapshot_at`` leaves it unsealed behind a
    snapshot, ``extra.partial`` seals it aborted, and *sealed* false leaves it unsealed."""
    extra = dict(payload.get("extra") or {})
    ended = extra.pop("run_ended_at", "2026-01-01T00:00:01Z")
    snapshot_at = extra.pop("snapshot_at", None)
    phase_events = extra.pop("phase_events", [])
    subtrajectories = extra.pop("subtrajectories", [])
    aborted = bool(extra.pop("partial", False))
    metrics = dict(payload.get("final_metrics") or {})
    path.parent.mkdir(parents=True, exist_ok=True)
    writer = JournalWriter(path)
    writer.append(OpenRecord(
        session_id=payload["session_id"], trajectory_id=payload["trajectory_id"], parent_trajectory_id=parent,
        run_flow="normal", agent_version="test",
        agent_model_name=(payload.get("agent") or {}).get("model_name", ""), extra=extra))
    for index, step in enumerate(payload.get("steps") or [], start=1):
        writer.append(StepRecord(step={"step_id": index, **step}))
    for event in phase_events:
        _append_phase_event(writer, event, allow_legacy=allow_legacy_phase_events)
    for summary in subtrajectories:
        writer.append(SummaryRecord(summary=summary))
    if snapshot_at is not None:
        writer.append(SnapshotRecord(snapshot_at=snapshot_at, final_metrics=metrics))
    elif sealed:
        writer.seal(SealRecord(run_ended_at=ended, aborted=aborted, final_metrics=metrics))
    writer.close()
    size, sha256 = writer.reference()
    return TrajectoryDocumentReference(payload["trajectory_id"], path, path, size, sha256)


def written_reference(trajectory_id: str, path: Path, private_path: Path,
                      content: bytes) -> TrajectoryDocumentReference:
    """Reference the exact *content* just written at *private_path*."""
    return TrajectoryDocumentReference(trajectory_id, path, private_path, len(content),
                                       hashlib.sha256(content).hexdigest())


def evidence_document(
    trajectory_id: str, *, session_id: str = "11111111-2222-3333-4444-555555555555", **fields: Unpack[DocumentFields],
) -> bytes:
    """The bytes of one evidence document written through the real journal writer."""
    steps = fields.get("steps", ())
    with tempfile.TemporaryDirectory() as raw:
        path = Path(raw) / RUN_DOCUMENT_NAME
        write_evidence(path, {
            "session_id": session_id, "trajectory_id": trajectory_id, "agent": {"model_name": "opus"},
            "steps": list(steps), "final_metrics": {"total_steps": len(steps)},
            "extra": {"run_started_at": "2026-01-01T00:00:00Z", "run_ended_at": "2026-01-01T00:01:00Z",
                      **(fields.get("extra") or {}), "subtrajectories": list(fields.get("subtrajectories", ()))},
        }, parent=fields.get("parent"), sealed=fields.get("sealed", True))
        return path.read_bytes()


def portable_document(trajectory_id: str, *, session_id: str, **fields: Unpack[DocumentFields]) -> dict[str, Any]:
    """One evidence document as a dataset run record embeds it."""
    return portable_evidence_document(evidence_document(trajectory_id, session_id=session_id, **fields),
                                      trajectory_id=trajectory_id, session_id=session_id)


def run_dir_documents(run_dir: Path) -> list[bytes]:
    """The root and sibling evidence documents written under *run_dir*."""
    return [path.read_bytes() for path in (run_document_path(run_dir),
                                           *sorted(siblings_directory(run_dir).glob("*.jsonl")))]


def write_run_record(record_path: Path, session: str, documents: Iterable[bytes], *, status: str = "complete",
                     cutoff_at: str = "2026-10-04T12:01:00Z", **record: object) -> Path:
    """Write *documents* as one run record whose trajectories have *status*."""
    write_run_record_stream(record_path, run_record(run_id=session, trajectories={"status": "available", "value": {
        "root_trajectory_id": session, "status": status, "cutoff_at": cutoff_at}}, **record), [
        portable_evidence_document(raw, trajectory_id=str(read_document_view(raw)["trajectory_id"]),
                                   session_id=session) for raw in documents])
    return record_path


def root_trajectory(repo: Path) -> dict[str, Any]:
    """Reduce the single root evidence document written under ``repo/.daydream/runs``."""
    (path,) = (repo / ".daydream" / "runs").glob(f"*/{RUN_DOCUMENT_NAME}")
    return read_trajectory(path)


def observe_text_and_result(inv: AttemptAccumulator, text: str = "output") -> None:
    """Observe a TextEvent and ResultEvent: a minimal agent step."""
    inv.observe(TextEvent(text=text))
    inv.observe(ResultEvent(structured_output=None, continuation=None))


def diff_adding(line: str, *, file: str = "app.py") -> str:
    """One-hunk unified diff that adds ``line`` to ``file``."""
    return (f"diff --git a/{file} b/{file}\nindex 1111111..2222222 100644\n--- a/{file}\n+++ b/{file}\n"
            f"@@ -1,1 +1,2 @@\n existing\n+{line}\n")

