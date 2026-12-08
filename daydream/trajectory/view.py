"""Reduce one evidence journal to its document view.

The view is the compact, Daydream-owned reading of a document that summary,
dataset and corpus consumers share::

    {"session_id", "trajectory_id", "parent_trajectory_id", "run_flow",
     "agent": {"name", "version", "model_name"}, "steps": [...], "final_metrics": {...}, "extra": {...}}

``extra`` carries the run identity and lifecycle evidence (``phase_events``,
``subtrajectories``, profile and backend identity, ``run_started_at`` and
``run_ended_at`` or ``snapshot_at``). A document without a verified seal, or whose
seal reports incomplete capture, reads as ``extra.partial``. The view never invents
evidence: an unsealed document without a snapshot has no end time and no totals.
"""

from __future__ import annotations

import copy
from typing import Any

from daydream.trajectory.billing import GENERIC_MODEL_LABELS
from daydream.trajectory.journal import JournalContents, read_journal

OPEN_EVENT = "daydream.evidence.open"
STEP_EVENT = "daydream.transcript.step"
MODEL_EVENT = "daydream.agent.model"
PHASE_EVENT = "daydream.phase_event"
SUBTRAJECTORY_EVENT = "daydream.subtrajectory"
PROFILE_EVENT = "daydream.profile"
SNAPSHOT_EVENT = "daydream.evidence.snapshot"
REQUEST_CONTEXT_EVENT = "daydream.request.context"


def _upgrade(step: dict[str, Any], model_name: str) -> dict[str, Any]:
    if step.get("source") == "agent" and (step.get("model_name") or "") in GENERIC_MODEL_LABELS:
        return {**step, "model_name": model_name}
    return step


def _merge_request_context_extra(existing_extra: Any, incoming_extra: dict[str, Any]) -> dict[str, Any]:
    """Merge redaction provenance flags onto a content-addressed request context."""
    merged: dict[str, Any] = copy.deepcopy(existing_extra) if isinstance(existing_extra, dict) else {}
    for key, val in incoming_extra.items():
        if key not in ("redacted", "redacted_surfaces", "redaction_failed"):
            merged[key] = copy.deepcopy(val)
    if merged.get("redacted") is True or incoming_extra.get("redacted") is True:
        merged["redacted"] = True
    seen_surfaces: list[str] = []
    for source in (merged.get("redacted_surfaces"), incoming_extra.get("redacted_surfaces")):
        if isinstance(source, (list, tuple)):
            for item in source:
                if isinstance(item, str) and item not in seen_surfaces:
                    seen_surfaces.append(item)
    if seen_surfaces or "redacted_surfaces" in merged or "redacted_surfaces" in incoming_extra:
        canonical = [s for s in ("system_prompt", "tools") if s in seen_surfaces]
        extras = [s for s in seen_surfaces if s not in ("system_prompt", "tools")]
        merged["redacted_surfaces"] = [*canonical, *extras]
    if merged.get("redaction_failed") is True or incoming_extra.get("redaction_failed") is True:
        merged["redaction_failed"] = True
    return merged


def reduce_journal(contents: JournalContents) -> dict[str, Any]:
    """Reduce decoded, verified records to the document view."""
    records = contents.records
    if not records or records[0].event_name != OPEN_EVENT or not isinstance(records[0].body, dict):
        raise ValueError("evidence document has no open record")
    opened: dict[str, Any] = records[0].body
    model_name = opened.get("agent_model_name") or ""
    steps: dict[int, dict[str, Any]] = {}
    phase_events: list[dict[str, Any]] = []
    subtrajectories: list[dict[str, Any]] = []
    request_contexts: dict[str, dict[str, Any]] = {}
    profile: dict[str, Any] | None = None
    snapshot: dict[str, Any] | None = None
    finished_after_snapshot: set[str] = set()
    for record in records[1:]:
        body = record.body
        name = record.event_name
        if name == STEP_EVENT:
            steps[body["step_id"]] = body
        elif name == MODEL_EVENT:
            model_name = body["model_name"]
            steps = {step_id: _upgrade(step, model_name) for step_id, step in steps.items()}
        elif name == PHASE_EVENT:
            phase_events.append(body)
        elif name == SUBTRAJECTORY_EVENT:
            subtrajectories.append(body)
            if snapshot is not None and isinstance(body.get("invocation_id"), str):
                finished_after_snapshot.add(body["invocation_id"])
        elif name == REQUEST_CONTEXT_EVENT and isinstance(body, dict):
            context_sha256 = body.get("context_sha256")
            if isinstance(context_sha256, str) and context_sha256:
                incoming_extra = body.get("extra") if isinstance(body.get("extra"), dict) and body["extra"] else None
                existing = request_contexts.get(context_sha256)
                if existing is None:
                    context_entry: dict[str, Any] = {
                        "context_sha256": context_sha256,
                        "system_prompt_sha256": body.get("system_prompt_sha256"),
                        "tools_sha256": body.get("tools_sha256"),
                        "system_prompt": copy.deepcopy(body.get("system_prompt")),
                        "tools": copy.deepcopy(body.get("tools")),
                    }
                    if incoming_extra is not None:
                        context_entry["extra"] = _merge_request_context_extra(None, incoming_extra)
                    request_contexts[context_sha256] = context_entry
                elif incoming_extra is not None:
                    existing["extra"] = _merge_request_context_extra(existing.get("extra"), incoming_extra)
        elif name == PROFILE_EVENT:
            profile = body
        elif name == SNAPSHOT_EVENT:
            snapshot, finished_after_snapshot = body, set()
    seal = contents.seal.body if contents.seal is not None else None

    extra: dict[str, Any] = dict(opened.get("extra") or {})
    partial = seal is None or not contents.complete or bool(seal.get("aborted")) \
        or seal.get("capture_complete") is False
    active: list[dict[str, Any]] = []
    if seal is not None:
        extra["run_ended_at"] = seal["run_ended_at"]
        if seal.get("capture_complete") is False:
            extra["snapshot_at"] = seal["run_ended_at"]
        final_metrics = dict(seal["final_metrics"])
    elif snapshot is not None:
        extra["snapshot_at"] = snapshot["snapshot_at"]
        for invocation in snapshot.get("active_invocations", []):
            if invocation["summary"].get("invocation_id") in finished_after_snapshot:
                continue
            for step in invocation["steps"]:
                steps.setdefault(step["step_id"], step)
            active.append(invocation["summary"])
        active.extend(snapshot.get("active_forks", []))
        final_metrics = {**snapshot["final_metrics"], "total_steps": len(steps)}
        if snapshot.get("active_dispatches"):
            extra["active_dispatches"] = snapshot["active_dispatches"]
    else:
        final_metrics = {"total_steps": len(steps)}
    if profile is not None:
        extra.update(profile)
    if phase_events:
        extra["phase_events"] = phase_events
    if subtrajectories or active:
        extra["subtrajectories"] = [*subtrajectories, *active]
    if request_contexts:
        extra["request_contexts"] = request_contexts
    if partial:
        extra["partial"] = True
    return {
        "session_id": opened["session_id"],
        "trajectory_id": opened["trajectory_id"],
        "parent_trajectory_id": opened.get("parent_trajectory_id"),
        "run_flow": opened.get("run_flow"),
        "agent": {"name": "daydream", "version": opened["agent_version"], "model_name": model_name},
        "steps": [steps[step_id] for step_id in sorted(steps)],
        "final_metrics": final_metrics,
        "extra": extra,
    }


def compatible_invocation_summary(
    existing: tuple[dict[str, Any], bool] | None,
    incoming: tuple[dict[str, Any], bool],
) -> bool:
    """Return whether two summaries of one invocation agree across direct and fork-wrapper views.

    Direct summaries on the owning document retain ``generation_lifecycle``; parent fork wrappers
    may omit ``generation_lifecycle`` (deduplicated shards) or repeat it verbatim (legacy shards).
    """
    if existing is None:
        return True
    left, left_nested = existing
    right, right_nested = incoming
    if left == right:
        return True
    if left_nested == right_nested:
        return False
    direct, nested = (right, left) if left_nested else (left, right)
    return (
        "generation_lifecycle" not in nested
        and {key: value for key, value in direct.items() if key != "generation_lifecycle"} == nested
    )


def read_document_view(raw: bytes) -> dict[str, Any]:
    """Decode, verify and reduce one evidence document's bytes."""
    return reduce_journal(read_journal(raw))
