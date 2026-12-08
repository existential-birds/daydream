"""Assemble the ``--dump-artifacts`` bundle from one frozen run tree and its evidence documents."""

from __future__ import annotations

import shutil
from typing import TYPE_CHECKING

from daydream.artifacts.session import OutputLabel
from daydream.artifacts.storage import ArtifactVisibilityError
from daydream.config import REVIEW_OUTPUT_FILE
from daydream.evidence.models import DOCUMENT_SUFFIX, run_document_path, sibling_document_path

if TYPE_CHECKING:
    from pathlib import Path

    from daydream.artifacts.session import ArtifactTreeSnapshot
    from daydream.evidence.documents import RunWriteSnapshot


def write_run_bundle(run_dir: Path, *, artifacts: ArtifactTreeSnapshot, trajectories: RunWriteSnapshot) -> None:
    """Copy checked evidence documents and frozen run outputs into ``run_dir``.

    The registered findings destination is read from its private write path; public output
    paths are never reconstructed. Missing optional outputs are skipped.
    """
    try:
        project_documents(trajectories, run_dir, session_id=artifacts.session_id)
    except (ValueError, UnicodeError) as exc:
        raise ArtifactVisibilityError("frozen trajectory projection failed") from exc
    findings = [route.write_path for route in artifacts.destinations if route.label is OutputLabel.FINDINGS_OUTPUT]
    if len(findings) > 1 or not all(path.is_relative_to(artifacts.root) for path in findings):
        raise ArtifactVisibilityError("frozen artifact destination is malformed")
    root = artifacts.root
    if (root / ".daydream/deep").is_dir():
        shutil.copytree(root / ".daydream/deep", run_dir / "deep", dirs_exist_ok=True)
    # Corpus harvest needs the findings fingerprints to join per-finding supervision.
    copies = [(root / ".daydream/diff.patch", "diff.patch"), (root / REVIEW_OUTPUT_FILE, "review-output.md"),
              (root / ".daydream/recommended.patch", "recommended.patch"),
              *((path, "findings.json") for path in findings)]
    for source, name in copies:
        if source.is_file():
            shutil.copy2(source, run_dir / name)


def project_documents(write_snapshot: RunWriteSnapshot, run_dir: Path, *, session_id: str) -> None:
    """Write each frozen evidence document's checked bytes under the run layout.

    Each document is read once and bound to ``session_id``; a changed referenced
    file, or two documents sharing one destination, fails the projection.
    """
    seen: set[Path] = set()
    for document in write_snapshot.documents:
        raw, _ = document.validated(session_id)
        name = document.path.name
        if document.trajectory_id == write_snapshot.root_trajectory_id:
            destination = run_document_path(run_dir)
        elif name.endswith(DOCUMENT_SUFFIX):
            destination = sibling_document_path(run_dir, name)
        else:
            raise ValueError("invalid frozen trajectory document path")
        if destination in seen:
            raise ValueError("duplicate frozen trajectory destination")
        seen.add(destination)
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_bytes(raw)
