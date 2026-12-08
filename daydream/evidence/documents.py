"""Checked document references, the run-wide write cutoff and signal flushes, and on-disk run verification."""

from __future__ import annotations

import hashlib
import json
import os
import re
import stat
from contextlib import suppress
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal

from daydream import clock, ui
from daydream.evidence.journal import read_document_view, read_journal
from daydream.evidence.models import (
    DOCUMENT_SUFFIX,
    OpenRecord,
    SnapshotRecord,
    run_document_path,
    siblings_directory,
)

if TYPE_CHECKING:
    from collections.abc import Sequence

    from daydream.evidence.recorder import EvidenceRecorder

_console = ui.create_console()


class TrajectoryDocumentIntegrityError(ValueError):
    """A referenced evidence file is missing or no longer starts with its written bytes."""


@dataclass(frozen=True)
class TrajectoryDocumentReference:
    """The first ``size`` bytes of an append-only evidence file, named by SHA-256.

    ``path`` is the logical document path (it names bundle entries); ``private_path`` is the
    file written. A reference taken while a document grows stays valid; a changed prefix is an
    integrity error."""

    trajectory_id: str
    path: Path
    private_path: Path
    size: int
    sha256: str

    def validate(self, _session_id: str) -> None:
        """Check reference metadata without filesystem I/O."""
        path: object = self.path
        private_path: object = self.private_path
        if (type(self.trajectory_id) is not str or not self.trajectory_id
                or not isinstance(path, Path) or not isinstance(private_path, Path)
                or type(self.size) is not int or self.size < 0
                or type(self.sha256) is not str or not re.fullmatch(r"[0-9a-f]{64}", self.sha256)):
            raise ValueError("document reference is malformed")

    def read_bytes(self) -> bytes:
        """Re-read the referenced prefix of the regular file and verify its SHA-256."""
        try:
            fd = os.open(self.private_path, os.O_RDONLY | os.O_NONBLOCK | os.O_NOFOLLOW)
            with os.fdopen(fd, "rb") as stream:
                metadata = os.fstat(stream.fileno())
                if not stat.S_ISREG(metadata.st_mode) or metadata.st_size < self.size:
                    raise TrajectoryDocumentIntegrityError("referenced document changed")
                raw = stream.read(self.size)
        except OSError as exc:
            raise TrajectoryDocumentIntegrityError("referenced document is unavailable") from exc
        if len(raw) != self.size or hashlib.sha256(raw).hexdigest() != self.sha256:
            raise TrajectoryDocumentIntegrityError("referenced document changed")
        return raw

    def validated(self, session_id: str) -> tuple[bytes, dict[str, Any]]:
        """Return the exact evidence bytes and their reduced, identity-checked document view."""
        raw = self.read_bytes()
        try:
            payload = read_document_view(raw)
        except (KeyError, TypeError) as exc:
            raise ValueError("evidence is malformed") from exc
        if payload["trajectory_id"] != self.trajectory_id or payload["session_id"] != session_id:
            raise ValueError("identity is malformed")
        return raw, payload

    def validated_payload(self, session_id: str) -> dict[str, Any]:
        return self.validated(session_id)[1]


@dataclass(frozen=True)
class RunWriteSnapshot:
    """Immutable run-wide write cutoff handed to the write callback."""

    status: Literal["complete", "partial"]
    cutoff_at: str
    root_trajectory_id: str
    documents: tuple[TrajectoryDocumentReference, ...]

    def validate(self, session_id: str) -> None:
        if self.root_trajectory_id != session_id:
            raise ValueError("root identity does not match the run")
        if self.status not in ("complete", "partial") or type(self.cutoff_at) is not str or not self.cutoff_at:
            raise ValueError("metadata is malformed")
        identities: set[str] = set()
        for document in self.documents:
            document.validate(session_id)
            if document.trajectory_id in identities:
                raise ValueError("contains duplicate document identity")
            identities.add(document.trajectory_id)
        if session_id not in identities:
            raise ValueError("is missing its root document")


def verify_run_evidence(run_dir: Path) -> dict[str, Any]:
    """Verify the root document and its siblings without trusting any reference or index.

    The run is complete only when every document's seal verifies and the root reports complete capture.
    """
    root = run_document_path(run_dir)
    siblings = siblings_directory(run_dir)
    documents: list[dict[str, Any]] = []
    capture_complete: bool | None = None
    for path in [root, *(sorted(siblings.glob(f"*{DOCUMENT_SUFFIX}")) if siblings.is_dir() else [])]:
        try:
            raw = path.read_bytes()
        except OSError as exc:
            documents.append({"file": path.name, "trajectory_id": None, "records": 0, "size": 0, "sha256": "",
                              "complete": False, "problem": f"unreadable ({type(exc).__name__})"})
            continue
        contents = read_journal(raw)
        opened = contents.records[0] if contents.records else None
        documents.append({"file": path.name,
                          "trajectory_id": opened.trajectory_id if isinstance(opened, OpenRecord) else None,
                          "records": len(contents.records), "size": len(raw),
                          "sha256": hashlib.sha256(raw).hexdigest(), "complete": contents.complete,
                          "problem": contents.problem})
        if path == root and contents.seal is not None:
            capture_complete = contents.seal.capture_complete
    complete = bool(documents) and capture_complete is True and all(document["complete"] for document in documents)
    return {"complete": complete, "capture_complete": capture_complete, "documents": documents}


class SignalFlushRegistry:
    """Every active recorder of one run, and its completed children's sealed references."""

    def __init__(self) -> None:
        self.active: dict[int, EvidenceRecorder] = {}
        self.completed: dict[str, TrajectoryDocumentReference] = {}
        self.failed_documents: list[str] = []
        # The last partial snapshot and the state it covered; an unchanged flush republishes it.
        self._last_partial: tuple[str, RunWriteSnapshot] | None = None

    def register(self, recorder: EvidenceRecorder) -> None:
        self.active[id(recorder)] = recorder

    def unregister(self, recorder: EvidenceRecorder) -> None:
        if self.active.get(id(recorder)) is recorder:
            del self.active[id(recorder)]

    def publish(self, root: EvidenceRecorder, status: Literal["complete", "partial"], cutoff_at: str,
                live: Sequence[TrajectoryDocumentReference]) -> RunWriteSnapshot:
        documents = {**self.completed, **{document.trajectory_id: document for document in live}}
        ordered = tuple(sorted(documents.values(), key=lambda document: (
            document.trajectory_id != root.trajectory_id, document.trajectory_id)))
        snapshot = RunWriteSnapshot(status, cutoff_at, root.trajectory_id, ordered)
        if root.document_writer is not None:
            try:
                reference = next(document for document in ordered if document.trajectory_id == root.trajectory_id)
                root.document_writer(reference, status)
            except Exception as exc:  # a partial explicit copy never interrupts recording
                if status == "complete":
                    raise
                ui.print_warning(_console, f"Partial evidence output failed: {type(exc).__name__}")
        if root.on_write is not None:
            with suppress(Exception):  # a callback failure never affects recording
                root.on_write(root, snapshot)
        return snapshot

    def flush_active(self) -> None:
        """Append one common-cutoff snapshot to every live document, then publish their prefixes.

        A root that cannot take its snapshot publishes nothing, so no snapshot is disconnected
        from its root; a child that cannot keeps its last accepted prefix, if any. A repeated flush with
        no new evidence republishes the previous snapshot with its cutoff."""
        root = next((recorder for recorder in self.active.values() if recorder.parent is None), None)
        if root is None:
            return
        if (root_body := root.snapshot_body()) is None:
            return
        bodies = [(root, root_body), *((recorder, recorder.snapshot_body())
                                       for recorder in tuple(self.active.values()) if recorder is not root)]
        state = hashlib.sha256(json.dumps([
            *((recorder.trajectory_id, recorder.recorded, body) for recorder, body in bodies),
            *sorted((reference.trajectory_id, reference.size) for reference in self.completed.values()),
        ], sort_keys=True, default=str).encode()).hexdigest()
        if self._last_partial is not None and self._last_partial[0] == state:
            self.publish(root, "partial", self._last_partial[1].cutoff_at, self._last_partial[1].documents)
            return
        cutoff = clock.now_iso()
        live: list[TrajectoryDocumentReference] = []
        for recorder, body in bodies:
            appended = body is not None and recorder.journal.append(
                SnapshotRecord(snapshot_at=cutoff, **body), blocking=False)
            if not appended and recorder is root:
                return
            if appended:
                recorder.journal.sync()
            if (reference := recorder.reference()).size:  # a child that accepted nothing has no document yet
                live.append(reference)
        self._last_partial = (state, self.publish(root, "partial", cutoff, live))


# Independently nested roots select their own run registry; signal flushes use the innermost.
ACTIVE_SIGNAL_RUNS: list[SignalFlushRegistry] = []


def flush_active_signal_recorders() -> None:
    """Synchronously flush every active recorder in the selected run."""
    if ACTIVE_SIGNAL_RUNS:
        ACTIVE_SIGNAL_RUNS[-1].flush_active()
