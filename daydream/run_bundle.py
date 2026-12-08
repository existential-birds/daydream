"""Assemble the ``--dump-artifacts`` bundle from one frozen run tree and its evidence documents."""

from __future__ import annotations

import shutil
from typing import TYPE_CHECKING

from daydream.artifact_visibility import ArtifactVisibilityError, OutputLabel, manifest_tree
from daydream.config import REVIEW_OUTPUT_FILE
from daydream.trajectory import (
    DOCUMENT_SUFFIX,
    DaydreamRunFlow,
    run_document_path,
    sibling_document_path,
)

if TYPE_CHECKING:
    from pathlib import Path

    from daydream.artifact_visibility import ArtifactEvidenceProvenance, ArtifactTreeSnapshot
    from daydream.trajectory import RunWriteSnapshot

# DeepArtifact.DIAGRAM and DIAGRAM_MARKDOWN; deep imports this module's caller, so name them here.
_DIAGRAM_FILES = ("diagram.json", "diagram.md")


def validate_frozen_artifacts(artifacts: ArtifactTreeSnapshot) -> None:
    """Reject a frozen tree that changed before a strict host consumer."""
    try:
        actual = manifest_tree(artifacts.root)
    except (ArtifactVisibilityError, OSError) as exc:
        raise ArtifactVisibilityError("frozen artifact tree could not be validated") from exc
    if actual != artifacts.manifest:
        raise ArtifactVisibilityError("frozen artifact tree changed before finalization")


def write_run_bundle(
    run_dir: Path, *, artifacts: ArtifactTreeSnapshot, provenance: ArtifactEvidenceProvenance,
    trajectories: RunWriteSnapshot, run_flow: DaydreamRunFlow,
) -> None:
    """Copy checked evidence documents and frozen run outputs into ``run_dir``.

    The registered findings destination is relocated from its live write path
    into the frozen tree; public output paths are never reconstructed.
    """
    try:
        project_documents(trajectories, run_dir, session_id=artifacts.session_id)
    except (ValueError, UnicodeError) as exc:
        raise ArtifactVisibilityError("frozen trajectory projection failed") from exc
    findings = [route for route in artifacts.destinations if route.label is OutputLabel.FINDINGS_OUTPUT]
    findings_src: Path | None = None
    if findings:
        if len(findings) != 1 or findings[0].frozen_path is None:
            raise ArtifactVisibilityError("frozen artifact destination is malformed")
        try:
            findings_src = artifacts.root / findings[0].frozen_path.relative_to(provenance.live_root)
        except ValueError as exc:
            raise ArtifactVisibilityError("frozen artifact destination escaped its run") from exc
    _copy_run_artifacts(artifacts.root, run_dir, diagram_only=run_flow is DaydreamRunFlow.DIAGRAM,
                        findings_src=findings_src)


def project_documents(write_snapshot: RunWriteSnapshot, run_dir: Path, *, session_id: str) -> None:
    """Write each frozen evidence document's checked bytes under the run layout.

    Each document is read once and bound to ``session_id``; a changed referenced
    file, or two documents sharing one destination, fails the projection.
    """
    seen: set[Path] = set()
    for document in write_snapshot.documents:
        raw, _ = document.validated(session_id)
        if document.trajectory_id == write_snapshot.root_trajectory_id:
            destination = run_document_path(run_dir)
        else:
            name = document.path.name
            if not name.endswith(DOCUMENT_SUFFIX) or name in {".", ".."}:
                raise ValueError("invalid frozen trajectory document path")
            destination = sibling_document_path(run_dir, name)
        if destination in seen:
            raise ValueError("duplicate frozen trajectory destination")
        seen.add(destination)
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_bytes(raw)


def _copy_run_artifacts(target_dir: Path, run_dir: Path, *, diagram_only: bool, findings_src: Path | None) -> None:
    """Copy one run's non-trajectory outputs; missing files are skipped.

    Diagram-only runs retain prior deep-review state in the tree, so they bundle
    only the diagram files from it, and neither the review output nor the
    recommended patch.
    """
    daydream_dir = target_dir / ".daydream"
    deep_dir = daydream_dir / "deep"
    copies = [(daydream_dir / "diff.patch", run_dir / "diff.patch")]
    if diagram_only:
        copies += [(deep_dir / name, run_dir / "deep" / name) for name in _DIAGRAM_FILES]
    else:
        if deep_dir.is_dir():
            shutil.copytree(deep_dir, run_dir / "deep", dirs_exist_ok=True)
        copies += [(target_dir / REVIEW_OUTPUT_FILE, run_dir / "review-output.md"),
                   (daydream_dir / "recommended.patch", run_dir / "recommended.patch")]
    # Corpus harvest needs these fingerprints to join per-finding supervision.
    if findings_src is not None:
        copies.append((findings_src, run_dir / "findings.json"))
    for source, destination in copies:
        if source.is_file():
            destination.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(source, destination)
