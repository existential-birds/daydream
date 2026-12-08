"""Every reader resolves the same run documents (#1220) and holds one document at a time (#1714)."""
from __future__ import annotations

from typing import TYPE_CHECKING

import scripts.measure_finalization_memory as measure
from daydream.evidence.journal import RunWriteSnapshot
from daydream.evidence.models import (
    DAYDREAM_DIRNAME,
    DOCUMENT_SUFFIX,
    RUN_DOCUMENT_NAME,
    SIBLINGS_DIRNAME,
    collect_trajectory_paths,
    run_directory,
    run_document_path,
)
from daydream.run_artifacts import project_documents
from tests.harness.trajectory import evidence_document, written_reference

if TYPE_CHECKING:
    from pathlib import Path

SESSION = "11111111-2222-3333-4444-555555555555"
SIBLING = f"deep-python{DOCUMENT_SUFFIX}"


def test_every_reader_resolves_the_same_document_set(tmp_path: Path) -> None:
    """The run tree is written directly, so the readers are characterized independently of the layout surface."""
    daydream_dir = tmp_path / "proj" / DAYDREAM_DIRNAME
    root_path = run_document_path(run_directory(daydream_dir, SESSION))
    sibling = root_path.parent / SIBLINGS_DIRNAME / SIBLING
    sibling.parent.mkdir(parents=True)
    root_path.write_bytes(evidence_document(SESSION, session_id=SESSION))
    child = evidence_document("fork-1", session_id=SESSION)
    sibling.write_bytes(child)
    run_dir = root_path.parent
    canonical = {RUN_DOCUMENT_NAME, f"{SIBLINGS_DIRNAME}/{SIBLING}"}
    assert {p.relative_to(run_dir).as_posix() for p in collect_trajectory_paths(run_dir)} == canonical
    assert collect_trajectory_paths(daydream_dir)[0] == root_path
    assert {p.relative_to(run_dir).as_posix() for p in collect_trajectory_paths(daydream_dir)} == canonical

    # The bundle writes the same relative names, even for a child referenced at a differently named frozen copy.
    private_child = tmp_path / f"frozen-copy{DOCUMENT_SUFFIX}"
    private_child.write_bytes(child)
    snapshot = RunWriteSnapshot(status="complete", cutoff_at="2026-01-01T00:00:00Z", root_trajectory_id=SESSION,
                                documents=(written_reference(SESSION, root_path, root_path, root_path.read_bytes()),
                                           written_reference("fork-1", sibling, private_child, child)))
    bundle = tmp_path / "bundle"
    project_documents(snapshot, bundle, session_id=SESSION)
    assert {p.relative_to(bundle).as_posix() for p in bundle.rglob(f"*{DOCUMENT_SUFFIX}")} == canonical


def test_every_finalization_reader_holds_one_document_at_a_time() -> None:
    """CLI run info, the run bundle and capture keep a flat heap peak as forks are added; a reader that
    retains every document grows by about one decoded document per fork."""
    # The smaller run goes first, so one-time warm-up cannot inflate the larger one.
    few, many = [measure.scenario(forks, 32, 2, 1) for forks in (2, 8)]
    for stage in ("summarize", "bundle", "capture"):
        assert many[f"{stage}_peak"] - few[f"{stage}_peak"] < few["largest_mib"], (stage, few, many)
