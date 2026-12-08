"""Offline shadow-calibration harness for Jev / System 1 review gates.

Replays historical targets, proposed claims, and decomposed cross-assignment
boundaries from archived Daydream runs or frozen ``LocalRecordStore`` snapshots
through :class:`~daydream.system1.System1Client`, computes calibration error
(ECE, Brier score) and threshold sweeps against confirmed findings, and
recommends safe abstain thresholds without altering live review behavior.
Live triage and shadow calibration share the rubrics in ``daydream.system1_questions``
and the wire states built by ``daydream.system1_triage`` / ``daydream.system1_cross``.
"""

from __future__ import annotations

import json
import math
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from functools import partial
from typing import TYPE_CHECKING, Any

from daydream.diff_parser import iter_diff_blocks
from daydream.prompt_budget import truncate_utf8_to_budget
from daydream.repo_config import StrictModel
from daydream.review_system1 import SKIP_TIER_RISK_SCORE_MAX
from daydream.system1 import (
    Decided,
    DecisionOutcome,
    DecisionQuestion,
    FallbackError,
    System1Client,
    injection_detected,
    path_is_hard_denied,
)
from daydream.system1_cross import CROSS_SUMMARY_DIFF_PER_BATCH_BYTES, build_cross_assignment_state
from daydream.system1_questions import CLAIM_TRIAGE_QUESTIONS, CROSS_ASSIGNMENT_QUESTIONS, TARGET_TRIAGE_QUESTIONS
from daydream.system1_triage import build_claim_triage_state
from daydream_research.store import LocalRecordStore

if TYPE_CHECKING:
    from pathlib import Path

    from daydream.system1_config import GateThresholds

TARGET_SKIP_THRESHOLDS: tuple[float, ...] = (0.70, 0.80, 0.85, 0.90, 0.95, 0.98, 0.99)
CLAIM_REJECT_THRESHOLDS: tuple[float, ...] = (0.70, 0.80, 0.85, 0.90, 0.95, 0.98, 0.99)
CROSS_NOOP_THRESHOLDS: tuple[float, ...] = (0.02, 0.05, 0.10, 0.15, 0.20, 0.30, 0.50)
_ECE_BINS = 10


class ShadowCase(StrictModel):
    """One replayable System 1 question: the live wire state, its ground truth, and data-side eligibility.

    ``gateable`` is False for hard-denied target paths and for cross-assignment boundaries with
    unfinished targets or recorded cross-batch import edges, which live gating never skips.
    """

    run_id: str
    state: dict[str, Any]
    positive: bool
    gateable: bool = True


class ShadowDataset(StrictModel):
    run_ids: tuple[str, ...] = ()
    targets: tuple[ShadowCase, ...] = ()
    claims: tuple[ShadowCase, ...] = ()
    cross_assignments: tuple[ShadowCase, ...] = ()

    @classmethod
    def merge(cls, datasets: Sequence[ShadowDataset]) -> ShadowDataset:
        return cls(
            run_ids=tuple(r for ds in datasets for r in ds.run_ids),
            targets=tuple(t for ds in datasets for t in ds.targets),
            claims=tuple(c for ds in datasets for c in ds.claims),
            cross_assignments=tuple(x for ds in datasets for x in ds.cross_assignments),
        )


def _records(value: object) -> list[Mapping[str, Any]]:
    """Mapping entries of an archived JSON list; anything else is ignored."""
    return [item for item in value if isinstance(item, Mapping)] if isinstance(value, list) else []


def _diff_blocks_by_file(diff_text: str) -> dict[str, str]:
    blocks: dict[str, list[str]] = {}
    for path, block in iter_diff_blocks(diff_text):
        blocks.setdefault(path, []).append(block)
    return {path: "".join(parts) for path, parts in blocks.items()}


def _target_cases(run_id: str, diff_by_file: Mapping[str, str], confirmed_files: set[str]) -> list[ShadowCase]:
    cases: list[ShadowCase] = []
    for path, block in sorted(diff_by_file.items()):
        lines = block.splitlines()
        if any(ln.startswith("Binary files ") for ln in lines) and not any(ln.startswith("@@ ") for ln in lines):
            continue
        cases.append(
            ShadowCase(
                run_id=run_id,
                state={"path": path, "diff": block},
                positive=path in confirmed_files,
                gateable=not path_is_hard_denied(path),
            )
        )
    return cases


def _claim_cases(run_id: str, claims: Sequence[Mapping[str, Any]], diff_by_file: Mapping[str, str]) -> list[ShadowCase]:
    cases: list[ShadowCase] = []
    for claim in claims:
        disposition = claim.get("disposition")
        if disposition not in ("confirmed", "rejected"):
            continue
        payload = claim.get("payload") or {}
        cited_diff = diff_by_file.get(str(payload.get("file") or ""), "")
        state = build_claim_triage_state({"title": claim.get("title"), "payload": payload}, cited_diff=cited_diff)
        cases.append(ShadowCase(run_id=run_id, state=state, positive=disposition == "confirmed"))
    return cases


def _cross_case(run_id: str, sealed: Mapping[str, Any], diff_by_file: Mapping[str, str]) -> ShadowCase:
    """Replay the decomposed run's discovery batches as the live PR-level cross-assignment state."""
    attempts = _records(sealed.get("attempts"))
    attempt_kind = {str(a.get("attempt_id")): str(a.get("kind")) for a in attempts}
    targets = _records(sealed.get("targets"))
    target_file = {str(t["target_id"]): str(t["file"]) for t in targets if t.get("target_id") and t.get("file")}
    batch_files = [
        list(dict.fromkeys(target_file.get(str(tid), str(tid)) for tid in (a.get("targets") or [])))
        for a in attempts
        if a.get("kind") == "discovery"
    ]
    batch_excerpts = [
        truncate_utf8_to_budget(
            "\n".join(diff_by_file[f] for f in files if f in diff_by_file), CROSS_SUMMARY_DIFF_PER_BATCH_BYTES
        )
        for files in batch_files
    ]
    local_claims = [
        c for c in _records(sealed.get("claims")) if attempt_kind.get(str(c.get("attempt_id"))) != "cross_assignment"
    ]
    decisions = sealed.get("decisions")
    unfinished = any(
        isinstance(d, Mapping) and d.get("status") == "not_reviewed"
        for d in (decisions.values() if isinstance(decisions, Mapping) else ())
    )
    cross_meta = (sealed.get("settings") or {}).get("system1_cross_assignment")
    edges = cross_meta.get("cross_batch_edges") if isinstance(cross_meta, Mapping) else None
    return ShadowCase(
        run_id=run_id,
        state=build_cross_assignment_state(batch_files, batch_excerpts, {}, local_claims),
        positive=any(
            attempt_kind.get(str(item.get("attempt_id"))) == "cross_assignment"
            for item in _records(sealed.get("findings"))
        ),
        gateable=not unfinished and not (type(edges) is int and edges > 0),
    )


def _find_existing(*candidates: Path) -> Path | None:
    return next((candidate for candidate in candidates if candidate.is_file()), None)


def _find_committed_review(run_dir: Path) -> Path | None:
    return _find_existing(run_dir / "deep" / "committed-review.json", run_dir / "committed-review.json")


def discover_run_dirs(paths: Sequence[Path]) -> list[Path]:
    """Resolve explicit run directories or archive roots into sorted, unique run directories."""
    found: dict[Path, None] = {}
    for root in paths:
        resolved = root.expanduser().resolve()
        if not resolved.is_dir():
            continue
        if _find_committed_review(resolved) is not None:
            found[resolved] = None
            continue
        for match in sorted(resolved.rglob("committed-review.json")):
            found[match.parent.parent if match.parent.name == "deep" else match.parent] = None
    return list(found)


def _load_run(run_dir: Path) -> ShadowDataset:
    review_path = _find_committed_review(run_dir)
    if review_path is None:
        return ShadowDataset()
    sealed = json.loads(review_path.read_text(encoding="utf-8"))
    run_id = str(sealed.get("run_id") or run_dir.name)
    diff_path = _find_existing(run_dir / "diff.patch", run_dir / "committed" / "diff.patch")
    diff_by_file = _diff_blocks_by_file(diff_path.read_text(encoding="utf-8")) if diff_path is not None else {}
    confirmed_files = {
        item["payload"]["file"]
        for item in _records(sealed.get("findings"))
        if isinstance(item.get("payload"), Mapping) and item["payload"].get("file")
    }
    decomposed = ((sealed.get("settings") or {}).get("assignment_policy") or {}).get("decomposed")
    return ShadowDataset(
        run_ids=(run_id,),
        targets=tuple(_target_cases(run_id, diff_by_file, confirmed_files)),
        claims=tuple(_claim_cases(run_id, _records(sealed.get("claims")), diff_by_file)),
        cross_assignments=(_cross_case(run_id, sealed, diff_by_file),) if decomposed else (),
    )


def load_shadow_cases_from_runs(paths: Sequence[Path]) -> ShadowDataset:
    """Extract target, claim, and cross-assignment calibration cases from archived review runs."""
    return ShadowDataset.merge([_load_run(run_dir) for run_dir in discover_run_dirs(paths)])


def load_shadow_cases_from_store(store_dir: Path, snapshot_id: str) -> ShadowDataset:
    """Extract target shadow cases from a frozen ``LocalRecordStore`` snapshot."""
    datasets: list[ShadowDataset] = []
    for run in LocalRecordStore(store_dir).read_snapshot(snapshot_id).runs:
        task_ev = run.get("original_task") or {}
        findings_ev = run.get("findings") or {}
        if task_ev.get("status") != "available" or findings_ev.get("status") != "available":
            continue
        diff_text = (task_ev.get("value") or {}).get("diff")
        if not isinstance(diff_text, str) or not diff_text.strip():
            continue
        run_id = str(run["run_id"])
        items = _records((findings_ev.get("value") or {}).get("items"))
        confirmed_files = {str(item["file"]) for item in items if item.get("file")}
        targets = _target_cases(run_id, _diff_blocks_by_file(diff_text), confirmed_files)
        datasets.append(ShadowDataset(run_ids=(run_id,), targets=tuple(targets)))
    return ShadowDataset.merge(datasets)


class CalibrationPoint(StrictModel):
    threshold: float
    gated_count: int
    total_evaluated: int
    gated_fraction: float
    missed_positives: int
    total_positives: int
    recall: float | None
    gate_precision: float | None


class GateCalibration(StrictModel):
    """One gate's coverage, calibration error, threshold sweep, and recall-floored recommendation."""

    name: str
    total_cases: int
    evaluated_cases: int
    hard_denied_cases: int
    injection_flagged_cases: int
    fallback_cases: int
    total_positives: int
    brier_score: float | None
    ece: float | None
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

    def to_dict(self) -> dict[str, Any]:
        return self.model_dump(mode="json")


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


# (gate probability, positive-class probability, model-side live eligibility) from one decided outcome.
type _Signal = tuple[float, float, bool]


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
    return p_no_risk, 1.0 - p_no_risk, eligible


def _claim_signal(outcome: Decided, gates: GateThresholds) -> _Signal | None:
    p_invalid = outcome.noul("obviously_invalid")
    if p_invalid is None:
        return None
    p_search = outcome.noul("needs_repo_search")
    return p_invalid, 1.0 - p_invalid, p_search is not None and p_search <= gates.local_challenge_search_max


def _cross_signal(outcome: Decided) -> _Signal | None:
    p_needed = outcome.noul("cross_boundary_needed")
    return None if p_needed is None else (p_needed, p_needed, True)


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


def _sweep_point(gate: _Gate, scored: Sequence[tuple[float, bool, bool]], threshold: float) -> CalibrationPoint:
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


def _calibrate_gate(gate: _Gate, outcomes: Sequence[DecisionOutcome]) -> GateCalibration:
    """Score usable outcomes, sweep thresholds, and recommend the recall-floored, most conservative best."""
    injections = 0
    scored: list[tuple[float, bool, bool]] = []
    brier_samples: list[tuple[float, bool]] = []
    for case, outcome in zip(gate.cases, outcomes, strict=True):
        signal = gate.signal(outcome) if isinstance(outcome, Decided) else None
        if signal is None:
            continue
        gate_prob, pos_prob, eligible = signal
        injected = injection_detected(outcome)
        injections += injected
        scored.append((gate_prob, case.positive, case.gateable and eligible and not injected))
        brier_samples.append((pos_prob, case.positive))
    total = len(gate.cases)
    sweep = tuple(_sweep_point(gate, scored, threshold) for threshold in gate.thresholds)
    sufficient_coverage = bool(scored) and len(scored) * 2 >= total and any(p for _, p, _ in scored)
    # Break ties toward the more conservative threshold (higher for >= gates, lower for < gates).
    best = max(
        (
            p
            for p in sweep
            if sufficient_coverage and p.recall is not None and p.recall >= gate.recall_floor and p.gated_count > 0
        ),
        key=lambda p: (p.gated_fraction, p.recall or 0.0, -p.threshold if gate.gate_when_below else p.threshold),
        default=None,
    )
    brier, ece = compute_brier_and_ece(brier_samples)
    return GateCalibration(
        name=gate.name,
        total_cases=total,
        evaluated_cases=len(scored),
        hard_denied_cases=gate.hard_denied_cases,
        injection_flagged_cases=injections,
        fallback_cases=total - len(scored),
        total_positives=sum(case.positive for case in gate.cases),
        brier_score=brier,
        ece=ece,
        recall_floor=gate.recall_floor,
        recommended_threshold=None if best is None else best.threshold,
        recommended_gated_fraction=None if best is None else best.gated_fraction,
        sweep=sweep,
    )


async def _evaluate_chunked(client: System1Client, gate: _Gate) -> list[DecisionOutcome]:
    """Replay *gate* cases in bounded chunks so large corpora do not share one batch deadline."""
    items = [(case.state, gate.questions) for case in gate.cases]
    chunk_size = max(1, client.config.client.max_concurrency * 2)
    outcomes: list[DecisionOutcome] = []
    for start in range(0, len(items), chunk_size):
        outcomes.extend(await client.evaluate_many(items[start : start + chunk_size], record_usage=False))
    return outcomes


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
    for gate in gates:
        outcomes = await _evaluate_chunked(client, gate)
        all_outcomes.extend(outcomes)
        calibrations.append(_calibrate_gate(gate, outcomes))
    target_skip, claim_fast_reject, cross_assignment_noop = calibrations
    return CalibrationReport(
        model=client.config.model,
        runs_scanned=len(dataset.run_ids),
        **_usage_fields(all_outcomes),
        target_skip=target_skip,
        claim_fast_reject=claim_fast_reject,
        cross_assignment_noop=cross_assignment_noop,
    )
