"""Adjudication views over one snapshot's findings: the queue, tier resolution and the coverage report."""

from __future__ import annotations

from collections import Counter
from collections.abc import Mapping, Sequence
from datetime import datetime
from typing import Any

from daydream_research.training.adjudication.judgments import (
    HUMAN_ROLES,
    effective_adjudication,
    group_by_record,
)
from daydream_research.training.models import (
    ADJUDICATION_LABELER_VERSION,
    DECISIVE_DISPOSITIONS,
    NON_DECISIVE_DISPOSITIONS,
    is_decisive,
    record_finding_id,
)
from daydream_research.training.projection import classify_tier, extract_profile, project_findings

_ADMISSION_GATE_VERSION = 2


def _profile_label(resolution: Mapping[str, object]) -> str | None:
    """Read canonical profile_name or flat/nested profile through extract_profile.

    Absent labels remain absent; never stringify None or a profile dictionary.
    """
    profile_name = extract_profile(resolution).get("profile_name")
    if profile_name is not None:
        return str(profile_name)
    flat = resolution.get("profile")
    if isinstance(flat, Mapping):
        nested_name = flat.get("profile_name")
        return None if nested_name is None else str(nested_name)
    return None if flat is None else str(flat)


def _per_finding_sessions(sessions: Sequence[Mapping[str, object]]) -> list[Mapping[str, object]]:
    """Split sessions whose resolutions all carry a host ``item_uid`` into one session per finding."""
    expanded: list[Mapping[str, object]] = []
    for session in sessions:
        resolutions = session.get("resolutions")
        if (
            isinstance(resolutions, list)
            and resolutions
            and all(isinstance(r, Mapping) and r.get("item_uid") for r in resolutions)
        ):
            expanded.extend({**session, "resolutions": [r]} for r in resolutions)
        else:
            expanded.append(session)
    return expanded


def _queue_entries(session: Mapping[str, object]) -> list[dict[str, object]]:
    """The projector's adjudication entries own the non-decisive set; decisive records follow."""
    records, adjudication = project_findings(session)
    for entry in adjudication:
        if entry["disposition"] not in NON_DECISIVE_DISPOSITIONS:
            raise ValueError(
                f"build_queue: adjudication entry for fingerprint "
                f"{entry.get('fingerprint') or entry.get('finding_fingerprint')!r} "
                f"has non-queue disposition {entry['disposition']!r}"
            )
    return adjudication + [r for r in records if is_decisive(str(r.get("disposition")))]


def _queue_item(session: Mapping[str, object], entry: Mapping[str, object], record_id: str) -> dict[str, object]:
    session_id = str(session.get("session_id"))
    fingerprint = str(entry.get("fingerprint") or entry.get("finding_fingerprint"))
    resolutions = session.get("resolutions")
    resolution = next(
        (
            raw
            for raw in reversed(resolutions if isinstance(resolutions, list) else [])
            if isinstance(raw, Mapping) and raw.get("fingerprint") and str(raw["fingerprint"]) == fingerprint
        ),
        None,
    )
    if resolution is None:
        raise ValueError(
            f"build_queue: adjudication entry fingerprint {fingerprint!r} not found "
            f"in session {session_id!r} resolutions"
        )
    fresh_digest = resolution.get("evidence_digest")
    if not isinstance(fresh_digest, str) or not fresh_digest:
        raise ValueError(
            f"build_queue: fresh evidence for fingerprint {fingerprint!r} in session "
            f"{session_id!r} is missing required field 'evidence_digest'"
        )
    return {
        "record_id": record_id,
        "item_uid": str(entry["item_uid"]),
        "fingerprint": fingerprint,
        "disposition": entry["disposition"],
        "evidence": entry["evidence"],
        "evidence_digest": fresh_digest,
        "evidence_digest_scheme": resolution["evidence_digest_scheme"],
        "reply_captures": resolution.get("reply_captures", []),
        "correction": resolution.get("correction"),
        "session_id": session_id,
        "trajectory_id": str(session.get("trajectory_id")),
        "segment_id": str(session.get("segment_id")),
        "profile": _profile_label(resolution),
        "status": "open",
        "rubric_version": ADJUDICATION_LABELER_VERSION,
        "prior_disposition": None,
        "review_required": False,
    }


def build_queue(
    sessions: Sequence[Mapping[str, object]],
    *,
    prior_observations: Mapping[str, Mapping[str, Any]] | None = None,
    include_decisive: bool = False,
) -> list[dict[str, object]]:
    """Rebuild a record_id-sorted queue with evidence-drift reopening.

    Normally consume the projector's non-decisive adjudication entries, asserting
    that disposition contract. Findings with prior observations also remain
    available for human review, even when automatically decisive. include_decisive
    adds the complete record set using the same item shape, status, and observation logic.

    A completed human judgment with an old evidence digest reopens with its prior
    disposition retained. Other items start open. Missing fresh digests or invalid
    dispositions raise ValueError naming the fingerprint. Identical inputs produce
    identical queues regardless of session order.
    """
    prior_by_record = prior_observations or {}
    items: list[dict[str, object]] = []
    for session in _per_finding_sessions(sessions):
        for entry in _queue_entries(session):
            record_id = record_finding_id(
                str(session.get("session_id")),
                str(session.get("trajectory_id")),
                str(session.get("segment_id")),
                str(entry["item_uid"]),
            )
            prior = prior_by_record.get(record_id)
            if not include_decisive and entry["disposition"] not in NON_DECISIVE_DISPOSITIONS and prior is None:
                continue
            item = _queue_item(session, entry, record_id)
            if prior is not None:
                # Propagate a stored review-required flag (e.g. model-suggested labels) so
                # `show` can render the item as needing review.
                item["review_required"] = bool(prior.get("review_required", False))
                # Judgments cannot transfer silently to changed evidence: reopen on any
                # exact digest difference, without normalization or fallback.
                if prior.get("role") in HUMAN_ROLES and str(prior["evidence_digest"]) != item["evidence_digest"]:
                    item.update(status="reopened", prior_disposition=str(prior["disposition"]))
            items.append(item)
    items.sort(key=lambda item: str(item["record_id"]))
    return items


def evidence_after_as_of(record: Mapping[str, Any], as_of: str | None) -> bool:
    if not as_of:
        return False
    pin = datetime.fromisoformat(as_of)
    return any(
        isinstance(e, Mapping) and e.get("created_at") and datetime.fromisoformat(str(e["created_at"])) > pin
        for e in record.get("evidence") or []
    )


def _apply_judgment(resolved: dict[str, Any]) -> bool:
    """Apply a fresh decisive human disposition to ``resolved``; return its gold eligibility."""
    if not resolved["observations"]:
        return False
    effective = effective_adjudication(resolved["observations"])
    if effective["evidence_digest"] != str(resolved["evidence_digest"]):
        return False
    if effective["role"] in HUMAN_ROLES and effective["disposition"] in DECISIVE_DISPOSITIONS:
        resolved["disposition"] = effective["disposition"]
    return bool(effective["gold_eligible"])


def resolve_finding_tiers(
    items: Sequence[Mapping[str, Any]], observations: Sequence[Mapping[str, Any]], *, as_of: str | None
) -> list[dict[str, Any]]:
    """Apply one observation, precedence and tier rule to every report and export row.

    Only a decisive human judgment matching the fresh evidence digest overrides the
    disposition or confers gold eligibility; automatic, stale-evidence, conflicting or
    review-required decisions stay out of gold. The temporal axis is stamped before tier
    classification, so evidence after as_of is never gold or posterior-eligible. Unknown
    observation record_ids raise ValueError rather than leaving the admission denominator.
    """
    grouped = group_by_record(observations, {str(item["record_id"]) for item in items})
    resolved_items: list[dict[str, Any]] = []
    for item in items:
        resolved = {**item, "observations": grouped.get(str(item["record_id"]), [])}
        gold_eligible = _apply_judgment(resolved)
        resolved["evidence_after_as_of"] = evidence_after_as_of(resolved, as_of)
        try:
            tier = classify_tier(resolved)
        except Exception as exc:
            raise ValueError(f"cannot classify tier for record_id {str(item['record_id'])!r}: {exc}") from exc
        resolved["tier"] = "task-only" if tier == "gold" and not gold_eligible else tier
        resolved["posterior_eligible"] = resolved["tier"] == "gold" and str(resolved["profile"]) == "pr_review"
        resolved_items.append(resolved)
    return resolved_items


def build_report(items: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Report coverage over decisive gold, posterior-eligible pr_review records, excluding
    evidence_after_as_of. This shared scope keeps ineligible records out of the outcome count;
    nondecisive records are counted separately.

    Include accepted/rejected balance, unresolved human decisions, profile-sorted counts, and
    sorted after-as_of IDs. Inter-rater items count disagreements; agreeing counts decisive
    adjudicator resolutions. The admission gate requires both outcome-bearing classes for
    class_balance_ok.
    """
    counts: Counter[str] = Counter()
    strata: Counter[str] = Counter()
    evidence_after_as_of: list[str] = []
    for item in items:
        if missing := [field for field in ("record_id", "disposition") if item.get(field) is None]:
            raise ValueError(f"adjudication item missing required field {missing[0]!r}")
        disposition = str(item["disposition"])
        profile = str(item.get("profile", ""))
        strata[profile] += 1
        observations: Sequence[Mapping[str, Any]] = item.get("observations") or []
        # Every role except automatic/model-suggested counts as a human decision.
        human = {
            str(obs["disposition"])
            for obs in observations
            if str(obs.get("role", "automatic")) not in {"automatic", "model-suggested"}
        }
        after_as_of = bool(item.get("evidence_after_as_of", False))
        if after_as_of:
            evidence_after_as_of.append(str(item["record_id"]))
        if disposition not in DECISIVE_DISPOSITIONS:
            counts["silver_task_only"] += 1
        elif (
            item.get("tier") == "gold" and item.get("posterior_eligible") and profile == "pr_review" and not after_as_of
        ):
            counts[disposition] += 1
            counts["unresolved"] += not human
        # Inter-rater agreement means a decisive adjudicator resolved disagreeing human observations.
        if len(human) > 1:
            counts["inter_rater_items"] += 1
            counts["inter_rater_agreeing"] += any(
                obs.get("role") == "adjudicator" and obs.get("disposition") in DECISIVE_DISPOSITIONS
                for obs in observations
            )
    return {
        "outcome_coverage": {"adjudicated": counts["accepted"] + counts["rejected"]},
        "silver_task_only_count": counts["silver_task_only"],
        "class_balance": {"accepted": counts["accepted"], "rejected": counts["rejected"]},
        "unresolved": counts["unresolved"],
        "inter_rater": {"items": counts["inter_rater_items"], "agreeing": counts["inter_rater_agreeing"]},
        "strata": [{"profile": key, "count": strata[key]} for key in sorted(strata)],
        "evidence_after_as_of": sorted(evidence_after_as_of),
        "admission_gate": {
            "class_balance_ok": counts["accepted"] > 0 and counts["rejected"] > 0,
            "gate_version": _ADMISSION_GATE_VERSION,
        },
    }
