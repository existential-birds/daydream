"""System 1 triage of Improve audit candidates before xhigh vetting (#1974).

Scores each candidate for speculative noise and concrete impact so vetting sees the strongest
signals first; with the opt-in prefilter, clear noise is recorded and never vetted. Reads only
bounded excerpts confined to the snapshot root and fails open to the original order.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import anyio

from daydream.evidence.models import DaydreamPhase
from daydream.first_message_context import extract_claim_enclosing_source
from daydream.system1 import (
    Decided,
    DecisionQuestion,
    NoulQuestion,
    ScoreQuestion,
    System1Client,
    usable,
    with_injection_guard,
)

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence
    from pathlib import Path

    from daydream.system1 import GateThresholds

IMPROVE_VET_TRIAGE_QUESTIONS: dict[str, DecisionQuestion] = with_injection_guard({
    "speculative_noise": NoulQuestion(
        "Is this audit candidate clearly speculative, purely stylistic/nitpicky, or unsupported "
        "by the cited source excerpt?",
        "Clearly speculative, stylistic preference without real failure mode, or contradicted "
        "by the cited source excerpt.",
        "Plausible, concrete maintainability, correctness, security, or performance issue "
        "warranting deep verification.",
    ),
    "concrete_impact": ScoreQuestion([
        "Noise or unsupported speculation",
        "Minimal/cosmetic impact only",
        "Moderate localized improvement",
        "Strong concrete issue with clear trigger",
        "High-leverage correctness, security, or architectural risk",
    ], "Rate the concrete engineering impact and trigger strength of this audit candidate."),
})
IMPROVE_PREFILTER_IMPACT_MAX = 1.0
# Unscored candidates (fallback, refusal, injection flag) are vetted first, ahead of every 0..4 impact.
_UNSCORED_IMPACT = 5.0


def _candidate_state(repo: Path, finding: Mapping[str, Any]) -> dict[str, Any]:
    path = str(finding.get("path") or "")
    line = finding.get("line") if isinstance(finding.get("line"), int) else None
    return {
        "category": finding.get("category"),
        "title": finding.get("title", ""),
        "path": finding.get("path", ""),
        "line": finding.get("line"),
        "severity": finding.get("severity"),
        "confidence": finding.get("confidence"),
        "summary": finding.get("summary") or finding.get("description") or finding.get("claim", ""),
        "evidence": finding.get("evidence", []),
        "source_excerpt": extract_claim_enclosing_source(repo, path, line, radius=20, max_bytes=3072) if path else "",
    }


def _prefilter_record(finding: Mapping[str, Any], decided: Decided, gates: GateThresholds) -> dict[str, Any] | None:
    """The prefilter audit record when the opt-in gate rejects *finding* as clear noise, else ``None``."""
    p_noise = decided.noul("speculative_noise")
    impact = decided.score("concrete_impact")
    threshold = gates.improve_reject_threshold
    if not gates.improve_prefilter or p_noise is None or impact is None or p_noise < threshold:
        return None
    if impact.score > IMPROVE_PREFILTER_IMPACT_MAX:
        return None
    model = decided.response.model
    return {
        "fingerprint": str(finding.get("fingerprint") or ""),
        "category": finding.get("category", "unknown"),
        "title": finding.get("title", ""),
        "path": finding.get("path", ""),
        "line": finding.get("line"),
        "p_noise": round(p_noise, 4),
        "concrete_impact": round(impact.score, 4),
        "threshold": threshold,
        "model": model,
        "reason": (
            f"system1_prefiltered: speculative/unsupported noise "
            f"(p={p_noise:.3f} >= {threshold:.2f}, impact={impact.score:.2f}, model={model})"
        ),
    }


def _sort_key(decided: Decided | None, index: int) -> tuple[float, float, int]:
    """Highest concrete impact first, then least noise, then original order."""
    if decided is None:
        return (-_UNSCORED_IMPACT, 0.0, index)
    impact = decided.score("concrete_impact")
    noise = decided.noul("speculative_noise")
    return (-(2.0 if impact is None else impact.score), 0.5 if noise is None else noise, index)


async def triage_improve_vet_candidates(
    candidates: Sequence[dict[str, Any]],
    *,
    client: System1Client,
    repo: Path,
    session_id: str | None = None,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Return ``(ordered_for_vet, prefiltered_audit_records)`` for Improve audit candidates."""
    ready = client.with_remaining_budget()
    if not candidates or ready is None:
        return list(candidates), []
    states = await anyio.to_thread.run_sync(lambda: [_candidate_state(repo, finding) for finding in candidates])
    outcomes = await ready.evaluate_many(
        [(state, IMPROVE_VET_TRIAGE_QUESTIONS) for state in states], phase=DaydreamPhase.VET, session_id=session_id,
    )
    kept: list[tuple[tuple[float, float, int], dict[str, Any]]] = []
    prefiltered: list[dict[str, Any]] = []
    for index, (finding, outcome) in enumerate(zip(candidates, outcomes, strict=True)):
        decided = usable(outcome)
        record = None if decided is None else _prefilter_record(finding, decided, ready.config.gates)
        if record is not None:
            prefiltered.append(record)
        else:
            kept.append((_sort_key(decided, index), finding))
    kept.sort(key=lambda item: item[0])
    return [finding for _, finding in kept], prefiltered
