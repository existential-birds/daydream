"""Project a run's evidence documents to Harbor-compatible ATIF v1.7 trajectories.

ATIF is a derived view: Daydream writes only its evidence during a run. The output files are
documented in docs/headless.md (Export as ATIF). The root embeds every fork by parentage, so a reader
that totals per-step usage counts each step once (dispatch steps carry no usage). A document with no
steps exports one ``system`` step marking a host-only or partial snapshot, because ATIF requires a
step; the evidence itself never contains it.
"""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass
from typing import TYPE_CHECKING

from daydream_atif.evidence import EvidenceError, read_document, run_directory_documents, run_record_views

if TYPE_CHECKING:
    from collections.abc import Sequence
    from pathlib import Path

    from pydantic import JsonValue

    from daydream_atif.evidence import DocumentView, JsonObject

ATIF_SCHEMA_VERSION = "ATIF-v1.7"
ROOT_FILE = "trajectory.json"


@dataclass(frozen=True)
class AtifExport:
    """The root trajectory and each flat subagent trajectory, keyed by file name."""

    root: JsonObject
    subagents: dict[str, JsonObject]


def subagent_file(trajectory_id: str, session_id: str) -> str:
    """The flat file name of a fork's trajectory."""
    slug = re.sub(r"-{2,}", "-", re.sub(r"[^a-z0-9-]+", "-", trajectory_id.removeprefix(f"{session_id}:").lower()))
    slug = slug.strip("-")[:80].rstrip("-") or "fork"
    return f"trajectory.subagent-{slug}--{hashlib.sha256(trajectory_id.encode()).hexdigest()[:16]}.json"


def _snapshot_step(view: DocumentView) -> JsonObject:
    partial = view.extra.get("partial") is True
    step: JsonObject = {
        "step_id": 1, "source": "system",
        "message": "Daydream run snapshot" if partial else "Daydream host-only run snapshot",
        "extra": {"daydream_run_flow": view.run_flow,
                  "host_event": "partial_snapshot" if partial else "host_only_final_snapshot"},
    }
    if timestamp := view.extra.get("snapshot_at") or view.extra.get("run_ended_at"):
        step["timestamp"] = timestamp
    return step


def _with_subagent_paths(step: JsonObject, files: dict[str, str]) -> JsonObject:
    """Point each subagent reference at its exported flat file."""
    observation = step.get("observation")
    results = observation.get("results") if isinstance(observation, dict) else None
    if not isinstance(observation, dict) or not isinstance(results, list):
        return step

    def pointed(result: JsonValue) -> JsonValue:
        refs = result.get("subagent_trajectory_ref") if isinstance(result, dict) else None
        if not isinstance(result, dict) or not isinstance(refs, list) or not refs:
            return result
        return {**result, "subagent_trajectory_ref": [
            {**ref, "trajectory_path": files.get(str(ref.get("trajectory_id")), ref.get("trajectory_path"))}
            if isinstance(ref, dict) else ref for ref in refs]}

    return {**step, "observation": {**observation, "results": [pointed(result) for result in results]}}


def _trajectory(view: DocumentView, files: dict[str, str], children: list[JsonValue]) -> JsonObject:
    steps: list[JsonValue] = ([_with_subagent_paths(step, files) for step in view.steps] if view.steps
                              else [_snapshot_step(view)])
    trajectory: JsonObject = {
        "schema_version": ATIF_SCHEMA_VERSION, "session_id": view.session_id,
        "trajectory_id": view.trajectory_id, "agent": view.agent, "steps": steps,
        "final_metrics": view.final_metrics, "extra": view.extra,
    }
    if children:
        trajectory["subagent_trajectories"] = children
    return trajectory


def export_views(views: Sequence[DocumentView]) -> AtifExport:
    """Map one run's document views (the root is the one whose trajectory id is the session id) to ATIF."""
    roots = [view for view in views if view.trajectory_id == view.session_id]
    if len(roots) != 1:
        raise EvidenceError("run evidence needs exactly one root document")
    (root,) = roots
    if any(view.session_id != root.session_id for view in views):
        raise EvidenceError("evidence document belongs to another run")
    forks = sorted((view for view in views if view is not root), key=lambda view: view.trajectory_id)
    files = {view.trajectory_id: subagent_file(view.trajectory_id, root.session_id) for view in forks}
    if len(files) != len(forks):
        raise EvidenceError("evidence documents need unique trajectory ids")
    by_parent: dict[str, list[DocumentView]] = {}
    for view in forks:  # a fork whose parent kept no document is embedded under the root, so it is metered once
        parent = view.parent_trajectory_id
        by_parent.setdefault(parent if parent in files else root.trajectory_id, []).append(view)

    def embedded(trajectory_id: str) -> list[JsonValue]:
        return [_trajectory(child, files, embedded(child.trajectory_id)) for child in by_parent.get(trajectory_id, [])]

    return AtifExport(_trajectory(root, files, embedded(root.trajectory_id)),
                      {files[view.trajectory_id]: _trajectory(view, files, []) for view in forks})


def export_path(path: Path) -> AtifExport:
    """Export a run directory holding ``evidence.jsonl``, or a ``daydream.run.v6`` run-record file."""
    if path.is_dir():
        return export_views([read_document(raw) for raw in run_directory_documents(path)])
    if path.is_file():
        return export_views(run_record_views(path.read_bytes()))
    raise EvidenceError(f"evidence path does not exist: {path}")


def write_export(export: AtifExport, out_dir: Path) -> Path:
    """Write the root and flat subagent files, refusing before writing any if one exists; return the root path."""
    files = {out_dir / name: trajectory for name, trajectory in ((ROOT_FILE, export.root), *export.subagents.items())}
    if existing := sorted(path.name for path in files if path.exists()):
        raise FileExistsError(f"refusing to replace {', '.join(existing)} in {out_dir}")
    out_dir.mkdir(parents=True, exist_ok=True)
    for path, trajectory in files.items():
        with path.open("x", encoding="utf-8") as handle:
            handle.write(json.dumps(trajectory, indent=2) + "\n")
    return out_dir / ROOT_FILE
