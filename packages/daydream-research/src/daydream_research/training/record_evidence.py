"""Pure annotation views over validated, frozen record evidence."""

from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import datetime
from typing import TYPE_CHECKING, Any

from daydream_research.observation import reply_evidence_digest
from daydream_research.training.adjudication.judgments import (
    effective_adjudication,
    observation_recency,
    retained_reply_content,
)
from daydream_research.training.models import record_finding_id

if TYPE_CHECKING:
    from collections.abc import Mapping
    from pathlib import Path

    from daydream_research.store import SnapshotRecords


_HUMAN_ROLES = frozenset({"rater", "adjudicator"})


def _recency(observation: Mapping[str, Any]) -> tuple[datetime, str, str]:
    return datetime.fromisoformat(observation["observed_at"]), observation["author"], observation["observation_id"]


def section_value(run: Mapping[str, Any], name: str) -> dict[str, Any] | None:
    """An available evidence section's object value, else None."""
    section = run[name]
    return section["value"] if section["status"] == "available" else None


def latest_annotation(records: SnapshotRecords, run_id: str) -> dict[str, Any] | None:
    """Resolve eligible run outcome labels with human precedence over automation."""
    return _latest_annotation([o for o in records.eligible_observations if o["run_id"] == run_id])


def _latest_annotation(observations: list[dict[str, Any]]) -> dict[str, Any] | None:
    automatic = [o for o in observations if o["payload"]["type"] == "harvest-annotation"]
    annotation = dict(max(automatic, key=_recency)["payload"]["annotation"]) if automatic else None
    labels = [o for o in observations if o["payload"]["type"] == "run-label"]
    if labels:
        winner = max(labels, key=lambda o: (o["role"] in _HUMAN_ROLES, *_recency(o)))
        if winner["role"] in {"rater", "adjudicator"} or annotation is None:
            annotation = annotation or {}
            annotation["labels"] = [] if winner["payload"]["label"] == "unknown" else [winner["payload"]["label"]]
            annotation["human_labeler"] = winner["author"] if winner["role"] in {"rater", "adjudicator"} else None
    return annotation


def finding_observations(records: SnapshotRecords) -> list[dict[str, Any]]:
    """Translate eligible typed judgments without reducing their retained evidence."""
    items = {
        run["run_id"]: {i["item_uid"]: i for i in (section_value(run, "findings") or {}).get("items", [])}
        for run in records.runs
    }
    rows = []
    for observation in records.eligible_observations:
        if observation["payload"]["type"] != "finding-judgment":
            continue
        run_id = observation["run_id"]
        item = items[run_id][observation["item_uid"]]
        rows.append(
            {
                **observation,
                **observation["payload"],
                "record_id": record_finding_id(run_id, run_id, run_id, item["item_uid"]),
                "labeler": observation["author"],
                "evidence": observation["semantic_evidence"],
            }
        )
    return rows


def _index_history(
    records: SnapshotRecords,
) -> tuple[dict[str, list[dict[str, Any]]], dict[tuple[str, str | None], list[dict[str, Any]]]]:
    """Group eligible history by run and judgments by (run, item) in one pass, not one scan per item."""
    by_run: dict[str, list[dict[str, Any]]] = {}
    judgments: dict[tuple[str, str | None], list[dict[str, Any]]] = {}
    for observation in records.eligible_observations:
        by_run.setdefault(observation["run_id"], []).append(observation)
        if observation["payload"]["type"] == "finding-judgment":
            judgments.setdefault((observation["run_id"], observation.get("item_uid")), []).append(observation)
    return by_run, judgments


@dataclass(frozen=True)
class _RunView:
    """One run's eligible history and its latest harvest rubric, shared by every captured finding."""

    run: Mapping[str, Any]
    judgments: Mapping[tuple[str, str | None], list[dict[str, Any]]]
    by_fingerprint: Mapping[str, dict[str, Any]]
    latest_harvest: Mapping[str, Any] | None
    pr_review: bool
    cutoff: datetime | None
    overlay: bool


def _evidence_basis(raw: Mapping[str, Any], history: list[dict[str, Any]]) -> tuple[Any, str, str, str]:
    """Return (evidence, disposition, digest, scheme) from the current evidence authority.

    Automatic history wins, then the harvest rubric, then any judgment; human judgments
    apply only to the same digest, so edited replies reopen prior labels.
    """
    evidence = raw.get("evidence") or []
    disposition = raw.get("disposition", "unanswered")
    automatic = [o for o in history if o["role"] == "automatic"]
    pool = automatic or ([] if raw else history)
    if not pool:
        return evidence, disposition, raw.get("evidence_digest") or reply_evidence_digest(evidence), "reply-evidence-v1"
    current = max(pool, key=observation_recency)
    if automatic:
        disposition = current["payload"]["disposition"]
    scheme = current.get("evidence_digest_scheme", "canonical-json-v1")
    return current["semantic_evidence"], disposition, current["evidence_digest"], scheme


def _adjudicated(history: list[dict[str, Any]], digest: str, item_uid: str) -> dict[str, Any] | None:
    matching = [
        {**o, **o["payload"], "record_id": item_uid, "labeler": o["author"], "evidence": o["semantic_evidence"]}
        for o in history
        if o["evidence_digest"] == digest
    ]
    return effective_adjudication(matching) if matching else None


def _automatic_conflict(history: list[dict[str, Any]], digest: str) -> bool:
    decisive = {
        o["payload"]["disposition"]
        for o in history
        if o["role"] == "automatic" and o["evidence_digest"] == digest
        and o["payload"]["disposition"] in {"accepted", "rejected"}
    }
    return len(decisive) > 1


def _resolution(view: _RunView, item: Mapping[str, Any]) -> dict[str, Any]:
    run = view.run
    raw = view.by_fingerprint.get(item["fingerprint"], {})
    history = view.judgments.get((run["run_id"], item["item_uid"]), [])
    evidence, disposition, digest, scheme = _evidence_basis(raw, history)
    resolved = _adjudicated(history, digest, item["item_uid"]) if view.overlay else None
    unresolved_conflict = _automatic_conflict(history, digest) and (
        resolved is None or resolved["role"] not in _HUMAN_ROLES
    )
    if resolved is not None:
        disposition = resolved["disposition"]
    if unresolved_conflict or disposition == "unknown":
        disposition = "ambiguous"
    provenance = run.get("provenance", {})
    resolution = {
        **provenance,
        **raw,
        "item_uid": item["item_uid"],
        "fingerprint": item["fingerprint"],
        "disposition": disposition,
        "evidence": evidence,
        "evidence_digest": digest,
        "evidence_digest_scheme": scheme,
        **retained_reply_content(_content_history(view, raw, history, digest)),
        "comment_id": raw.get("comment_id"),
        "profile": "pr_review" if view.pr_review else raw.get("profile", provenance.get("profile")),
    }
    _apply_judgment(resolution, resolved, unresolved_conflict=unresolved_conflict)
    resolution["evidence_after_as_of"] = view.cutoff is not None and any(
        e.get("created_at") and datetime.fromisoformat(e["created_at"]) > view.cutoff for e in evidence
    )
    if resolved is not None:
        resolution["valid_at"] = next(
            (o["valid_at"] for o in history if o["observation_id"] == resolved.get("observation_id")), None
        )
    return resolution


def _content_history(
    view: _RunView, raw: Mapping[str, Any], history: list[dict[str, Any]], digest: str
) -> list[dict[str, Any]]:
    """Judgments of the selected evidence generation, plus the latest harvest when its rubric matches."""
    content = [o for o in history if o["evidence_digest"] == digest]
    raw_digest = raw.get("evidence_digest") or reply_evidence_digest(raw.get("evidence") or [])
    if view.latest_harvest and raw and raw_digest == digest:
        content.append({**view.latest_harvest, **raw})
    return content


def _apply_judgment(
    resolution: dict[str, Any], resolved: Mapping[str, Any] | None, *, unresolved_conflict: bool
) -> None:
    if resolved is not None:
        resolution.update({key: resolved[key] for key in ("gold_eligible", "conflict", "review_required")})
        if resolved["conflict"] or resolved["review_required"]:
            resolution["disposition"] = "ambiguous"
    if unresolved_conflict:
        resolution.update(conflict=True, gold_eligible=False)


def sessions_from_snapshot(records: SnapshotRecords, *, overlay_judgments: bool = True) -> list[dict[str, Any]]:
    """Enumerate the complete host finding population, including unanswered evidence.

    Identity is run + host item_uid; fingerprints remain the external comment join.
    Missing judgments never drop a captured finding. Only eligible snapshot evidence
    participates, and human precedence is delegated to the existing reducer.
    """
    by_run, judgments = _index_history(records)
    cutoff = records.snapshot["valid_before"]
    sessions = []
    for run in records.runs:
        run_id = run["run_id"]
        history = by_run.get(run_id, [])
        annotation = _latest_annotation(history)
        rubric = json.loads(annotation["rubric_json"]) if annotation and annotation.get("rubric_json") else {}
        view = _RunView(
            run=run,
            judgments=judgments,
            by_fingerprint={r["fingerprint"]: r for r in rubric.get("per_finding_resolutions") or []},
            latest_harvest=max(
                (o for o in history if o["payload"]["type"] == "harvest-annotation"), key=_recency, default=None
            ),
            pr_review=rubric.get("posterior_source") == "pr_review",
            cutoff=datetime.fromisoformat(cutoff) if cutoff else None,
            overlay=overlay_judgments,
        )
        task = section_value(run, "original_task") or {}
        sessions.append(
            {
                "session_id": run_id,
                "trajectory_id": run_id,
                "segment_id": run_id,
                "repo_slug": (task.get("repository") or {}).get("repo_slug"),
                "annotation": annotation,
                "resolutions": [
                    _resolution(view, item) for item in (section_value(run, "findings") or {}).get("items", [])
                ],
            }
        )
    return sessions


def validate_output_path(store_dir: Path, output: Path) -> None:
    """Refuse derived output in or over the authoritative record namespace."""
    source = store_dir.expanduser().resolve()
    destination = output.expanduser().resolve()
    if source.is_relative_to(destination) or destination.is_relative_to(source):
        raise ValueError("annotation output overlaps the authoritative record store")
