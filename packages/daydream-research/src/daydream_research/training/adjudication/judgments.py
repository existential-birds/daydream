"""Append-only per-finding judgments and the one precedence reducer over their history.

Judgments retain rationale, labeler, role, timestamps, rubric version and evidence digest;
``LocalRecordStore`` validates them. Canonically identical observations are no-ops, so
interrupted labeling resumes without rewriting history. This module imports no projection
code because record evidence resolves its sessions through this reducer.
"""

from __future__ import annotations

import hashlib
from datetime import datetime
from typing import TYPE_CHECKING, Any

from daydream.json_utils import canonical_json
from daydream.run_record.model import StoreError
from daydream_research.store import MODEL_AUTHOR_RE, LocalRecordStore, SnapshotRecords
from daydream_research.training.models import DECISIVE_DISPOSITIONS, HUMAN_LABELER_VERSION

if TYPE_CHECKING:
    from collections.abc import Collection, Mapping, Sequence

HUMAN_ROLES = frozenset({"rater", "adjudicator"})


def _required(obs: Mapping[str, Any], field: str) -> Any:  # noqa: ANN401 - any JSON value
    value = obs.get(field)
    if value is None:
        raise ValueError(f"observation missing required field {field!r} for record_id {obs.get('record_id')!r}")
    return value


def append_observation(store: LocalRecordStore, obs: Mapping[str, Any], *, run_id: str, item_uid: str) -> bool:
    """Append one judgment to the canonical record store; the store's typed model validates it.

    A model or classifier identity never holds a human role: unreviewed model output is not a judgment.
    """
    if obs["role"] in HUMAN_ROLES and MODEL_AUTHOR_RE.search(obs["labeler"]):
        raise ValueError(f"labeler {obs['labeler']!r} matches a model/LLM labeler pattern and cannot hold a human role")
    value = {
        "schema_version": "daydream.observation.v4",
        "run_id": run_id,
        "item_uid": item_uid,
        "valid_at": obs["valid_at"],
        "observed_at": obs["observed_at"],
        "source": "adjudication",
        "author": obs["labeler"],
        "role": obs["role"],
        "policy_version": HUMAN_LABELER_VERSION,
        "rubric_version": obs["rubric_version"],
        "evidence_digest": obs["evidence_digest"],
        "evidence_digest_scheme": obs["evidence_digest_scheme"],
        "semantic_evidence": obs["evidence"],
        "review_required": obs["role"] == "model-suggested",
        "payload": {
            "type": "finding-judgment",
            "disposition": obs["disposition"],
            "rationale": obs["rationale"],
            "record_id": obs["record_id"],
        },
    }
    identity = hashlib.sha256(canonical_json(value).encode()).hexdigest()
    return bool(store.append_observation({"observation_id": identity, **value}).committed)


def group_by_record(
    observations: Sequence[Mapping[str, Any]], known_record_ids: Collection[str] | None = None
) -> dict[str, list[Mapping[str, Any]]]:
    """Group observations by ``record_id``; fail closed on an id outside ``known_record_ids``."""
    grouped: dict[str, list[Mapping[str, Any]]] = {}
    for obs in observations:
        record_id = str(obs["record_id"])
        if known_record_ids is not None and record_id not in known_record_ids:
            raise ValueError(
                f"observation references record_id {record_id!r} which is not in the adjudication queue "
                f"(observation evidence digest {obs.get('evidence_digest')!r})"
            )
        grouped.setdefault(record_id, []).append(obs)
    return grouped


def prior_adjudications(observations: Sequence[Mapping[str, Any]]) -> dict[str, dict[str, Any]]:
    """Resolve complete per-finding history for queue visibility and reopening."""
    return {record_id: effective_adjudication(rows) for record_id, rows in group_by_record(observations).items()}


def observation_recency(observation: Mapping[str, Any]) -> tuple[datetime, str]:
    """Order source generations by observation time and immutable identity."""
    return datetime.fromisoformat(str(_required(observation, "observed_at"))), str(observation["observation_id"])


def _sorted_by_recency(observations: Sequence[Mapping[str, Any]]) -> list[Mapping[str, Any]]:
    return sorted(
        observations,
        key=lambda o: (
            datetime.fromisoformat(str(_required(o, "observed_at"))),
            str(o.get("labeler", o.get("author", ""))),
            str(o.get("observation_id", "")),
            canonical_json(o),
        ),
    )


def retained_reply_content(observations: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Retain the latest envelope for every source reply in one evidence generation.

    Callers restrict observations to the selected semantic digest first. A judgment
    without captured text does not erase content acquired in an earlier observation.
    Capture-only enrichment replaces the retained representation deterministically.
    """
    captures: dict[tuple[str, str | None], Any] = {}
    correction = None
    for observation in _sorted_by_recency(observations):
        singular = observation.get("correction")
        if singular is not None:
            correction = singular
        for capture in [*(observation.get("reply_captures") or []), *([singular] if singular else [])]:
            captures[(capture["source_reply_id"], capture.get("body_sha256"))] = capture
    return {
        "reply_captures": [captures[key] for key in sorted(captures, key=lambda key: (key[0], key[1] or ""))],
        "correction": correction,
    }


def has_rater_conflict(observations: Sequence[Mapping[str, Any]]) -> bool:
    """Detect differing human dispositions for the same record_id/evidence_digest. Only a decisive
    adjudicator disposition clears that conflict.
    """
    rater_dispositions: dict[tuple[str, str], set[str]] = {}
    resolved: set[tuple[str, str]] = set()
    for obs in observations:
        if obs.get("role") not in HUMAN_ROLES:
            continue
        key = (str(_required(obs, "record_id")), str(_required(obs, "evidence_digest")))
        disposition = str(_required(obs, "disposition"))
        if obs.get("role") == "rater":
            rater_dispositions.setdefault(key, set()).add(disposition)
        elif disposition in DECISIVE_DISPOSITIONS:
            resolved.add(key)
        else:
            resolved.discard(key)
    return any(len(dispositions) > 1 and key not in resolved for key, dispositions in rater_dispositions.items())


def effective_adjudication(observations: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Resolve current automatic evidence by adjudicator, else human rater, else automatic entry.

    Source edits reopen judgments; capture-only changes retain matching human labels.
    Recency is observed_at, labeler, then observation identity. Empty input raises ValueError.

    Return the effective judgment and provenance plus conflict, review_required, and gold_eligible.
    Gold requires a decisive disposition, nonempty evidence, no unresolved rater conflict, and no
    review requirement.
    """
    if not observations:
        raise ValueError("effective_adjudication called with empty observation list for record_id")
    _required(observations[0], "record_id")
    ordered = _sorted_by_recency(observations)
    automatic = [o for o in ordered if o.get("role") == "automatic"]
    if automatic:
        current_digest = _required(max(automatic, key=observation_recency), "evidence_digest")
        ordered = [o for o in ordered if _required(o, "evidence_digest") == current_digest]

    adjudicators = [o for o in ordered if o.get("role") == "adjudicator"]
    human_raters = [o for o in ordered if o.get("role") == "rater"]
    effective = (adjudicators or human_raters or [o for o in ordered if o.get("role") not in HUMAN_ROLES])[-1]

    disposition = str(_required(effective, "disposition"))
    evidence_digest = str(_required(effective, "evidence_digest"))
    evidence = _required(effective, "evidence")
    conflict = has_rater_conflict(ordered)
    if conflict and adjudicators and adjudicators[-1].get("disposition") in DECISIVE_DISPOSITIONS:
        conflict = False

    # A fresh explicit adjudication can resolve a persisted judgment's
    # review requirement without deleting that immutable historical row.
    review_required = bool(effective.get("review_required", False))
    if not adjudicators:
        review_required = review_required or any(bool(o.get("review_required", False)) for o in human_raters)
    gold_eligible = disposition in DECISIVE_DISPOSITIONS and bool(evidence) and not conflict and not review_required

    return {
        **retained_reply_content([o for o in ordered if o["evidence_digest"] == evidence_digest]),
        "disposition": disposition,
        "labeler": str(_required(effective, "labeler")),
        "evidence": evidence,
        "evidence_digest": evidence_digest,
        "role": str(_required(effective, "role")),
        "conflict": conflict,
        "review_required": review_required,
        "gold_eligible": gold_eligible,
    }


def effective_judgment(records: SnapshotRecords, run_id: str, item_uid: str) -> dict[str, Any]:
    """Resolve a finding's eligible snapshot history with the precedence reducer."""
    history = [
        {
            **record,
            **record["payload"],
            "record_id": item_uid,
            "labeler": record["author"],
            "evidence": record["semantic_evidence"],
        }
        for record in records.eligible_observations
        if record["run_id"] == run_id
        and record.get("item_uid") == item_uid
        and record["payload"]["type"] == "finding-judgment"
    ]
    if not history:
        raise StoreError("missing_eligible_finding_judgment")
    return effective_adjudication(history)
