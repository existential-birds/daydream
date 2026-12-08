"""System 1 cross-assignment boundary gating and focused coupled-pair ranking (#1973).

Scores PR-level cross-batch defect risk and ranks coupled batch pairs in one pass. A host noop is
opt-in and fails closed: an incomplete import graph, unfinished targets, any cross-batch import edge,
an injection flag, or a fallback keeps the System 2 cross_assignment review.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from itertools import combinations, islice
from typing import TYPE_CHECKING, Any

from daydream.evidence.models import DaydreamPhase
from daydream.prompt_budget import truncate_utf8_to_budget
from daydream.system1 import Decided, DecisionOutcome, DecisionQuestion, FallbackError, injection_detected, usable
from daydream.system1_questions import BATCH_PAIR_COUPLING_QUESTIONS, CROSS_ASSIGNMENT_QUESTIONS

if TYPE_CHECKING:
    from collections.abc import Sequence

    from daydream.system1 import System1Client

MAX_BATCH_PAIR_CHECKS = 12
MAX_FOCUSED_CROSS_PAIRS = 4
CROSS_SUMMARY_DIFF_PER_BATCH_BYTES = 2048
CROSS_PAIR_COUPLING_THRESHOLD = 0.25


@dataclass(frozen=True)
class CoupledBatchPair:
    """One ranked cross-batch boundary candidate for focused cross_assignment review."""

    batch_a: int
    batch_b: int
    files_a: tuple[str, ...]
    files_b: tuple[str, ...]
    import_edges: tuple[tuple[str, str], ...]
    p_coupled: float
    excerpt_a: str
    excerpt_b: str

    def advisory_entry(self) -> dict[str, Any]:
        return {
            "batch_a": self.batch_a,
            "batch_b": self.batch_b,
            "files_a": list(self.files_a),
            "files_b": list(self.files_b),
            "import_edges": [list(edge) for edge in self.import_edges],
            "coupling_probability": round(self.p_coupled, 4),
        }


@dataclass(frozen=True)
class CrossAssignmentPlan:
    """Host System 1 cross-assignment risk gate and focused boundary-pair ranking."""

    p_cross_needed: float | None = None
    cross_batch_edge_count: int = 0
    import_graph_complete: bool = False
    focused_pairs: tuple[CoupledBatchPair, ...] = ()
    injection_flagged: bool = False
    fallback: bool = True
    model: str | None = None

    def qualifies_for_noop(self, *, gate_enabled: bool, threshold: float, unfinished_targets: int) -> bool:
        """Whether decomposed cross_assignment may safely record host noop=True."""
        blocked = unfinished_targets > 0 or self.cross_batch_edge_count > 0 or self.injection_flagged or self.fallback
        if not gate_enabled or not self.import_graph_complete or blocked or self.p_cross_needed is None:
            return False
        return self.p_cross_needed < threshold

    def work_advisory_hints(self) -> dict[str, Any] | None:
        if not self.focused_pairs:
            return None
        return {"coupled_batch_pairs": [pair.advisory_entry() for pair in self.focused_pairs]}


def find_cross_batch_edges(
    batch_files: Sequence[Sequence[str]], import_graph: Mapping[str, set[str]],
) -> dict[tuple[int, int], list[tuple[str, str]]]:
    """Return directed import edges crossing between distinct batches, keyed by ``(min_idx, max_idx)``."""
    batch_of: dict[str, int] = {}
    for idx, files in enumerate(batch_files):
        for path in files:
            batch_of.setdefault(path, idx)
    edges_by_pair: dict[tuple[int, int], list[tuple[str, str]]] = {}
    for src, dsts in sorted(import_graph.items()):
        for dst in sorted(dsts):
            a, b = batch_of.get(src), batch_of.get(dst)
            if a is not None and b is not None and a != b:
                edges_by_pair.setdefault((min(a, b), max(a, b)), []).append((src, dst))
    return edges_by_pair


def build_cross_assignment_state(
    batch_files: Sequence[Sequence[str]],
    batch_excerpts: Sequence[str],
    edges_by_pair: Mapping[tuple[int, int], Sequence[tuple[str, str]]],
    admitted_claims: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    """Build the canonical PR-level cross-assignment state shared by live gating and shadow calibration."""

    def _claim_field(claim: Mapping[str, Any], key: str) -> Any:  # noqa: ANN401 -- arbitrary JSON claim value
        payload = claim.get("payload")
        return payload.get(key) if isinstance(payload, Mapping) else claim.get(key)

    return {
        "batches": [
            {"batch": idx, "files": list(files), "diff_excerpt": batch_excerpts[idx]}
            for idx, files in enumerate(batch_files)
        ],
        "cross_batch_import_edges": [
            {"batch_a": a, "batch_b": b, "edges": [list(edge) for edge in edges]}
            for (a, b), edges in sorted(edges_by_pair.items())
        ],
        "admitted_local_claims": [
            {"file": _claim_field(c, "file"), "title": c.get("title") or "", "severity": _claim_field(c, "severity")}
            for c in admitted_claims[:24]
        ],
    }


def _candidate_pairs(edges_by_pair: Mapping[tuple[int, int], Sequence[object]], count: int) -> list[tuple[int, int]]:
    """Batch pairs with the most known import edges first, then other pairs, capped at MAX_BATCH_PAIR_CHECKS."""
    ranked = sorted(edges_by_pair, key=lambda pair: (-len(edges_by_pair[pair]), pair))
    rest = (pair for pair in combinations(range(count), 2) if pair not in edges_by_pair)
    return list(islice([*ranked, *rest], MAX_BATCH_PAIR_CHECKS))


def _pair_probability(outcome: DecisionOutcome, *, has_edges: bool) -> float | None:
    decided = usable(outcome)
    if decided is None:
        # Deterministic import edges stay visible even if a pair call failed open.
        return 1.0 if has_edges else None
    p = decided.noul("coupled_boundary")
    return p if p is not None and (has_edges or p >= CROSS_PAIR_COUPLING_THRESHOLD) else None


async def prepare_cross_assignment_plan(  # noqa: PLR0913 -- committed-review keyword contract
    *,
    client: System1Client,
    batches: Sequence[Sequence[str]],
    target_diffs: Mapping[str, tuple[str, str]],
    import_graph: Mapping[str, set[str]],
    import_graph_complete: bool = False,
    admitted_claims: Sequence[Mapping[str, Any]],
    session_id: str | None = None,
    remaining_s: float | None = None,
) -> CrossAssignmentPlan:
    """Score PR-level cross-batch defect risk and rank coupled batch pairs in one System 1 pass."""
    files = [tuple(dict.fromkeys(target_diffs[t][0] for t in batch if t in target_diffs)) for batch in batches]
    edges_by_pair = find_cross_batch_edges(files, import_graph)
    empty = CrossAssignmentPlan(
        cross_batch_edge_count=sum(map(len, edges_by_pair.values())), import_graph_complete=import_graph_complete,
    )
    ready = client.with_remaining_budget(remaining_s)
    if len(batches) < 2 or ready is None:
        return empty
    excerpts = [
        truncate_utf8_to_budget("\n".join(target_diffs[t][1] for t in batch if t in target_diffs),
                                CROSS_SUMMARY_DIFF_PER_BATCH_BYTES)
        for batch in batches
    ]
    pairs = _candidate_pairs(edges_by_pair, len(batches))
    items: list[tuple[object, Mapping[str, DecisionQuestion]]] = [
        (build_cross_assignment_state(files, excerpts, edges_by_pair, admitted_claims), CROSS_ASSIGNMENT_QUESTIONS),
        *(({"batch_a": {"index": a, "files": list(files[a]), "diff_excerpt": excerpts[a]},
            "batch_b": {"index": b, "files": list(files[b]), "diff_excerpt": excerpts[b]},
            "import_edges": [list(edge) for edge in edges_by_pair.get((a, b), ())]}, BATCH_PAIR_COUPLING_QUESTIONS)
          for a, b in pairs),
    ]
    pr_outcome, *pair_outcomes = await ready.evaluate_many(items, phase=DaydreamPhase.REVIEW, session_id=session_id)
    if isinstance(pr_outcome, FallbackError):
        return empty
    ranked: list[CoupledBatchPair] = []
    for (a, b), outcome in zip(pairs, pair_outcomes, strict=True):
        edges = tuple(edges_by_pair.get((a, b), ()))
        if (p := _pair_probability(outcome, has_edges=bool(edges))) is not None:
            ranked.append(CoupledBatchPair(a, b, files[a], files[b], edges, p, excerpts[a], excerpts[b]))
    ranked.sort(key=lambda pair: (not pair.import_edges, -pair.p_coupled, pair.batch_a, pair.batch_b))
    p_cross_needed = pr_outcome.noul("cross_boundary_needed") if isinstance(pr_outcome, Decided) else None
    return CrossAssignmentPlan(
        p_cross_needed=p_cross_needed,
        cross_batch_edge_count=empty.cross_batch_edge_count,
        import_graph_complete=import_graph_complete,
        focused_pairs=tuple(ranked[:MAX_FOCUSED_CROSS_PAIRS]),
        injection_flagged=injection_detected(pr_outcome),
        fallback=p_cross_needed is None,
        model=pr_outcome.response.model,
    )
