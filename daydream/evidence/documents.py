"""Checked document references, the run-wide write cutoff and signal flushes, and on-disk run verification."""

from __future__ import annotations

import hashlib
import json
import os
import re
import stat
from contextlib import suppress
from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal, TypedDict

from daydream import clock, ui
from daydream.evidence.journal import read_document_view, read_journal
from daydream.evidence.models import (
    DOCUMENT_SUFFIX,
    JsonObject,
    OpenRecord,
    SnapshotRecord,
    run_document_path,
    siblings_directory,
)

if TYPE_CHECKING:
    from collections.abc import Sequence
    from pathlib import Path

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

    def validated(self, session_id: str) -> tuple[bytes, JsonObject]:
        """Return the exact evidence bytes and their reduced, identity-checked document view."""
        raw = self.read_bytes()
        try:
            payload = read_document_view(raw)
        except (KeyError, TypeError) as exc:
            raise ValueError("evidence is malformed") from exc
        if payload["trajectory_id"] != self.trajectory_id or payload["session_id"] != session_id:
            raise ValueError("identity is malformed")
        return raw, payload


@dataclass(frozen=True)
class RunWriteSnapshot:
    """Immutable run-wide write cutoff handed to the write callback."""

    status: Literal["complete", "partial"]
    cutoff_at: str
    root_trajectory_id: str
    documents: tuple[TrajectoryDocumentReference, ...]

    def validate(self, session_id: str) -> None:
        """Check snapshot metadata and each reference without filesystem I/O."""
        if self.root_trajectory_id != session_id:
            raise ValueError("root identity does not match the run")
        if self.status not in ("complete", "partial") or not self.cutoff_at:
            raise ValueError("metadata is malformed")
        identities = [document.trajectory_id for document in self.documents]
        if not all(document.trajectory_id and document.size >= 0 and re.fullmatch(r"[0-9a-f]{64}", document.sha256)
                   for document in self.documents):
            raise ValueError("document reference is malformed")
        if len(set(identities)) != len(identities):
            raise ValueError("contains duplicate document identity")
        if session_id not in identities:
            raise ValueError("is missing its root document")


class DocumentCheck(TypedDict):
    """One evidence file's verification: identity, record count, size, digest and completeness."""

    file: str
    trajectory_id: str | None
    records: int
    size: int
    sha256: str
    complete: bool
    problem: str | None


class RunCheck(TypedDict):
    """A run directory's verification report."""

    complete: bool
    capture_complete: bool | None
    documents: list[DocumentCheck]


def _verified(path: Path, root: Path) -> tuple[DocumentCheck, bool | None]:
    """One document's verification entry and, for a sealed root, its capture completeness."""
    try:
        raw = path.read_bytes()
    except OSError as exc:
        return {"file": path.name, "trajectory_id": None, "records": 0, "size": 0, "sha256": "",
                "complete": False, "problem": f"unreadable ({type(exc).__name__})"}, None
    contents = read_journal(raw)
    opened = contents.records[0] if contents.records else None
    entry: DocumentCheck = {
        "file": path.name, "trajectory_id": opened.trajectory_id if isinstance(opened, OpenRecord) else None,
        "records": len(contents.records), "size": len(raw), "sha256": hashlib.sha256(raw).hexdigest(),
        "complete": contents.complete, "problem": contents.problem}
    return entry, contents.seal.capture_complete if path == root and contents.seal is not None else None


def verify_run_evidence(run_dir: Path) -> RunCheck:
    """Verify the root document and its siblings without trusting any reference or index.

    The run is complete only when every document's seal verifies and the root reports complete capture.
    """
    root, siblings = run_document_path(run_dir), siblings_directory(run_dir)
    paths = [root, *(sorted(siblings.glob(f"*{DOCUMENT_SUFFIX}")) if siblings.is_dir() else [])]
    verified = [_verified(path, root) for path in paths]
    capture_complete = verified[0][1]
    documents = [entry for entry, _capture in verified]
    complete = capture_complete is True and all(entry["complete"] for entry in documents)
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
                root.document_writer(documents[root.trajectory_id], status)
            except Exception as exc:  # a partial explicit copy never interrupts recording
                if status == "complete":
                    raise
                ui.print_warning(_console, f"Partial evidence output failed: {type(exc).__name__}")
        if root.on_write is not None:
            with suppress(Exception):  # a callback failure never affects recording
                root.on_write(root, snapshot)
        return snapshot

    def _state(self, bodies: list[tuple[EvidenceRecorder, JsonObject | None]]) -> str:
        return hashlib.sha256(json.dumps([
            *((recorder.trajectory_id, recorder.recorded, body) for recorder, body in bodies),
            *sorted((reference.trajectory_id, reference.size) for reference in self.completed.values()),
        ], sort_keys=True, default=str).encode()).hexdigest()

    def flush_active(self) -> None:
        """Append one common-cutoff snapshot to every live document, then publish their prefixes.

        A root that cannot take its snapshot publishes nothing, so no snapshot is disconnected
        from its root; a child that cannot keeps its last accepted prefix, if any. A repeated flush with
        no new evidence republishes the previous snapshot with its cutoff."""
        root = next((recorder for recorder in self.active.values() if recorder.parent is None), None)
        if root is None or (root_body := root.snapshot_body()) is None:
            return
        bodies = [(root, root_body), *((recorder, recorder.snapshot_body())
                                       for recorder in tuple(self.active.values()) if recorder is not root)]
        state = self._state(bodies)
        if self._last_partial is not None and self._last_partial[0] == state:
            self.publish(root, "partial", self._last_partial[1].cutoff_at, self._last_partial[1].documents)
            return
        cutoff = clock.now_iso()
        live = self._snapshot(bodies, cutoff)
        if live is not None:
            self._last_partial = (state, self.publish(root, "partial", cutoff, live))

    @staticmethod
    def _snapshot(bodies: list[tuple[EvidenceRecorder, JsonObject | None]], cutoff: str,
                  ) -> list[TrajectoryDocumentReference] | None:
        """Append the cutoff snapshot to each document; ``None`` when the root (first) cannot take it."""
        live: list[TrajectoryDocumentReference] = []
        for index, (recorder, body) in enumerate(bodies):
            appended = body is not None and recorder.journal.append(
                SnapshotRecord.model_validate({"snapshot_at": cutoff, **body}), blocking=False)
            if not appended and index == 0:
                return None
            if appended:
                recorder.journal.sync()
            if (reference := recorder.reference()).size:  # a child that accepted nothing has no document yet
                live.append(reference)
        return live


# Independently nested roots select their own run registry; signal flushes use the innermost.
ACTIVE_SIGNAL_RUNS: list[SignalFlushRegistry] = []


def flush_active_signal_recorders() -> None:
    """Synchronously flush every active recorder in the selected run."""
    if ACTIVE_SIGNAL_RUNS:
        ACTIVE_SIGNAL_RUNS[-1].flush_active()
