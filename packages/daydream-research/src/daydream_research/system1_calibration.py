"""Offline shadow-calibration harness for Jev / System 1 review gates.

Replays :mod:`daydream_research.system1_cases` through :class:`~daydream.system1.System1Client`,
computes calibration error (ECE, Brier score) and threshold sweeps against confirmed findings,
and recommends safe abstain thresholds without altering live review behavior. Live triage and
shadow calibration share the rubrics in ``daydream.review_system1`` and ``daydream.system1_triage``.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from functools import partial
from typing import TYPE_CHECKING, Any

from daydream.repo_config import StrictModel
from daydream.review_system1 import SKIP_TIER_RISK_SCORE_MAX, TARGET_TRIAGE_QUESTIONS
from daydream.system1 import (
    Decided,
    DecisionOutcome,
    DecisionQuestion,
    FallbackError,
    System1Client,
    injection_detected,
)
from daydream.system1_triage import CLAIM_TRIAGE_QUESTIONS, CROSS_ASSIGNMENT_QUESTIONS
from daydream_research.system1_cases import Prediction

if TYPE_CHECKING:
    from collections.abc import Callable, Mapping, Sequence

    from daydream.system1 import GateThresholds
    from daydream_research.system1_cases import ShadowCase, ShadowDataset

TARGET_SKIP_THRESHOLDS: tuple[float, ...] = (0.70, 0.80, 0.85, 0.90, 0.95, 0.98, 0.99)
CLAIM_REJECT_THRESHOLDS: tuple[float, ...] = (0.70, 0.80, 0.85, 0.90, 0.95, 0.98, 0.99)
CROSS_NOOP_THRESHOLDS: tuple[float, ...] = (0.02, 0.05, 0.10, 0.15, 0.20, 0.30, 0.50)
_ECE_BINS = 10


class CalibrationPoint(StrictModel):
    threshold: float
    gated_count: int
    total_evaluated: int
    gated_fraction: float
    missed_positives: int
    total_positives: int
    recall: float | None
    gate_precision: float | None


class ScoreSummary(StrictModel):
    evaluated_cases: int
    evaluated_positives: int
    evaluated_negatives: int
    brier_score: float | None
    ece: float | None


class GateCalibration(ScoreSummary):
    """One gate's coverage, calibration error, threshold sweep, and recall-floored recommendation."""

    name: str
    total_cases: int
    hard_denied_cases: int
    injection_flagged_cases: int
    fallback_cases: int
    total_positives: int
    recall_floor: float
    recommended_threshold: float | None
    recommended_gated_fraction: float | None
    sweep: tuple[CalibrationPoint, ...]


class CalibrationReport(StrictModel):
    model: str
    runs_scanned: int
    total_calls: int
    fallback_calls: int
    total_input_tokens: int
    total_output_tokens: int
    total_cost_usd: float | None
    p50_latency_ms: float | None
    p95_latency_ms: float | None
    target_skip: GateCalibration
    claim_fast_reject: GateCalibration
    cross_assignment_noop: GateCalibration
    recorded: bool
    finding_outcomes: ScoreSummary


def compute_brier_and_ece(samples: Sequence[tuple[float, bool]]) -> tuple[float | None, float | None]:
    """Compute Brier score and 10-bin Expected Calibration Error over (p_positive, is_positive) pairs."""
    n = len(samples)
    if n == 0:
        return None, None
    brier = sum((prob - float(actual)) ** 2 for prob, actual in samples) / n
    bins: list[list[tuple[float, float]]] = [[] for _ in range(_ECE_BINS)]
    for prob, actual in samples:
        bins[min(_ECE_BINS - 1, max(0, int(prob * _ECE_BINS)))].append((prob, float(actual)))
    ece = sum(
        (len(bucket) / n) * abs(sum(y for _, y in bucket) / len(bucket) - sum(p for p, _ in bucket) / len(bucket))
        for bucket in bins
        if bucket
    )
    return round(brier, 6), round(ece, 6)


def _percentile_ms(latencies_s: Sequence[float], quantile: float) -> float | None:
    if not latencies_s:
        return None
    ordered = sorted(latencies_s)
    return round(ordered[min(len(ordered) - 1, max(0, math.ceil(quantile * len(ordered)) - 1))] * 1000.0, 2)


# (gate probability, model-side eligibility) from one decided outcome.
type _Signal = tuple[float, bool]
# (gate probability, positive, live gate eligibility) of one usable case.
type _Scored = tuple[float, bool, bool]


def _target_signal(outcome: Decided, gates: GateThresholds) -> _Signal | None:
    p_no_risk = outcome.noul("non_behavioral")
    p_cross = outcome.noul("cross_file_contract")
    if p_no_risk is None or p_cross is None:
        return None
    tier = outcome.choice("risk_tier")
    risk = outcome.score("defect_risk")
    risk_score = risk.score if risk is not None else (1.0 - p_no_risk) * 4.0
    eligible = (
        p_cross <= gates.cross_file_max
        and tier is not None
        and tier.choice == "mechanical"
        and risk_score <= SKIP_TIER_RISK_SCORE_MAX
    )
    return p_no_risk, eligible


def _claim_signal(outcome: Decided, gates: GateThresholds) -> _Signal | None:
    p_invalid = outcome.noul("obviously_invalid")
    if p_invalid is None:
        return None
    p_search = outcome.noul("needs_repo_search")
    return p_invalid, p_search is not None and p_search <= gates.local_challenge_search_max


def _cross_signal(outcome: Decided) -> _Signal | None:
    p_needed = outcome.noul("cross_boundary_needed")
    return None if p_needed is None else (p_needed, True)


@dataclass(frozen=True)
class _Gate:
    name: str
    cases: tuple[ShadowCase, ...]
    questions: Mapping[str, DecisionQuestion]
    thresholds: tuple[float, ...]
    recall_floor: float
    signal: Callable[[Decided], _Signal | None]
    hard_denied_cases: int = 0
    gate_when_below: bool = False


def _sweep_point(gate: _Gate, scored: Sequence[_Scored], threshold: float) -> CalibrationPoint:
    gated = [
        positive
        for value, positive, eligible in scored
        if eligible and (value < threshold if gate.gate_when_below else value >= threshold)
    ]
    missed, positives, total = sum(gated), sum(positive for _, positive, _ in scored), len(gate.cases)
    return CalibrationPoint(
        threshold=threshold,
        gated_count=len(gated),
        total_evaluated=len(scored),
        gated_fraction=round(len(gated) / total, 6) if total > 0 else 0.0,
        missed_positives=missed,
        total_positives=positives,
        recall=None if positives == 0 else round((positives - missed) / positives, 6),
        gate_precision=None if not gated else round((len(gated) - missed) / len(gated), 6),
    )


def _live_prediction(gate: _Gate, outcome: DecisionOutcome) -> Prediction | None:
    if not isinstance(outcome, Decided) or (signal := gate.signal(outcome)) is None:
        return None
    probability, eligible = signal
    return Prediction(model=outcome.response.model, probability=probability, eligible=eligible,
                      injection_flagged=injection_detected(outcome))


def _summary(samples: Sequence[tuple[float, bool]]) -> ScoreSummary:
    positives = sum(y for _, y in samples)
    brier, ece = compute_brier_and_ece(samples)
    return ScoreSummary(evaluated_cases=len(samples), evaluated_positives=positives,
                        evaluated_negatives=len(samples) - positives, brier_score=brier, ece=ece)


def _recommend(gate: _Gate, sweep: Sequence[CalibrationPoint], scored: Sequence[_Scored]) -> CalibrationPoint | None:
    """Pick the widest recall-floored point; ties break toward the more conservative threshold."""
    if not scored or len(scored) * 2 < len(gate.cases) or not any(p for _, p, _ in scored):
        return None
    return max(
        (p for p in sweep if p.recall is not None and p.recall >= gate.recall_floor and p.gated_count > 0),
        key=lambda p: (p.gated_fraction, p.recall or 0.0, -p.threshold if gate.gate_when_below else p.threshold),
        default=None,
    )


def _calibrate_gate(
    gate: _Gate, predictions: Sequence[Prediction | None], finding_samples: list[tuple[float, bool]],
) -> GateCalibration:
    """Score each prediction once against the reviewer and independently against eligible finding judgments."""
    scored: list[_Scored] = []
    samples: list[tuple[float, bool]] = []
    injections = 0
    for case, prediction in zip(gate.cases, predictions, strict=True):
        if prediction is None:
            continue
        p = prediction.probability
        injections += prediction.injection_flagged
        eligible = case.gateable and prediction.eligible and not prediction.injection_flagged
        scored.append((p, case.positive, eligible))
        positive_probability = p if gate.gate_when_below else 1.0 - p
        samples.append((positive_probability, case.positive))
        if case.outcome in ("accepted", "rejected"):
            finding_samples.append((positive_probability, case.outcome == "accepted"))
    total = len(gate.cases)
    sweep = tuple(_sweep_point(gate, scored, threshold) for threshold in gate.thresholds)
    best = _recommend(gate, sweep, scored)
    return GateCalibration(
        name=gate.name,
        total_cases=total,
        **_summary(samples).model_dump(),
        hard_denied_cases=gate.hard_denied_cases,
        injection_flagged_cases=injections,
        fallback_cases=total - len(scored),
        total_positives=sum(case.positive for case in gate.cases),
        recall_floor=gate.recall_floor,
        recommended_threshold=None if best is None else best.threshold,
        recommended_gated_fraction=None if best is None else best.gated_fraction,
        sweep=sweep,
    )


async def _predictions(
    client: System1Client, gate: _Gate, *, recorded: bool,
) -> tuple[list[Prediction | None], list[DecisionOutcome]]:
    """Read scores for the selected model or replay in bounded chunks, returning any calls for accounting."""
    if recorded:
        return [p if (p := c.recorded) and p.model == client.config.model else None for c in gate.cases], []
    items = [(case.state, gate.questions) for case in gate.cases]
    chunk_size = max(1, client.config.client.max_concurrency * 2)
    outcomes: list[DecisionOutcome] = []
    for start in range(0, len(items), chunk_size):
        outcomes.extend(await client.evaluate_many(items[start : start + chunk_size], record_usage=False))
    return [_live_prediction(gate, o) for o in outcomes], outcomes


def _usage_fields(outcomes: Sequence[DecisionOutcome]) -> dict[str, Any]:
    responses = [outcome.response for outcome in outcomes if not isinstance(outcome, FallbackError)]
    costs = [r.usage.cost_usd for r in responses if r.usage.cost_usd is not None]
    latencies = [r.latency_s for r in responses]
    return {
        "total_calls": len(outcomes),
        "fallback_calls": len(outcomes) - len(responses),
        "total_input_tokens": sum(r.usage.input_tokens for r in responses),
        "total_output_tokens": sum(r.usage.output_tokens for r in responses),
        "total_cost_usd": round(sum(costs), 8) if costs else None,
        "p50_latency_ms": _percentile_ms(latencies, 0.50),
        "p95_latency_ms": _percentile_ms(latencies, 0.95),
    }


async def run_shadow_calibration(
    dataset: ShadowDataset,
    client: System1Client,
    *,
    recorded: bool = False,
    target_recall_floor: float = 0.99,
    claim_recall_floor: float = 0.98,
    cross_recall_floor: float = 0.99,
) -> CalibrationReport:
    """Replay *dataset* through *client* in shadow mode and compute calibrated gate recommendations."""
    thresholds = client.config.gates
    gates = (
        _Gate(
            "target_skip",
            dataset.targets,
            TARGET_TRIAGE_QUESTIONS,
            TARGET_SKIP_THRESHOLDS,
            target_recall_floor,
            partial(_target_signal, gates=thresholds),
            hard_denied_cases=sum(not case.gateable for case in dataset.targets),
        ),
        _Gate(
            "claim_fast_reject",
            dataset.claims,
            CLAIM_TRIAGE_QUESTIONS,
            CLAIM_REJECT_THRESHOLDS,
            claim_recall_floor,
            partial(_claim_signal, gates=thresholds),
        ),
        _Gate(
            "cross_assignment_noop",
            dataset.cross_assignments,
            CROSS_ASSIGNMENT_QUESTIONS,
            CROSS_NOOP_THRESHOLDS,
            cross_recall_floor,
            _cross_signal,
            gate_when_below=True,
        ),
    )
    all_outcomes: list[DecisionOutcome] = []
    calibrations: list[GateCalibration] = []
    finding_samples: list[tuple[float, bool]] = []
    for gate in gates:
        predictions, outcomes = await _predictions(client, gate, recorded=recorded)
        all_outcomes.extend(outcomes)
        calibrations.append(_calibrate_gate(gate, predictions, finding_samples))
    target_skip, claim_fast_reject, cross_assignment_noop = calibrations
    return CalibrationReport(
        model=client.config.model,
        recorded=recorded,
        finding_outcomes=_summary(finding_samples),
        runs_scanned=len(dataset.run_ids),
        **_usage_fields(all_outcomes),
        target_skip=target_skip,
        claim_fast_reject=claim_fast_reject,
        cross_assignment_noop=cross_assignment_noop,
    )
