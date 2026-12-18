"""System 1 pre-challenge claim triage (#1972) and cross-assignment gating (#1973).

Claim triage scores pending claims and bounded same-file duplicate pairs; only an opt-in, self-contained,
clearly invalid claim may be host-rejected (never confirmed). The cross-assignment host noop is opt-in and
fails closed on an incomplete import graph, unfinished targets, any cross-batch import edge, an injection
flag, or a fallback. Rubric wording is calibrated: change it only with a fresh shadow calibration.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import asdict, dataclass, field
from itertools import combinations, islice, zip_longest
from typing import TYPE_CHECKING, Annotated, Literal

import anyio
from pydantic import BaseModel, BeforeValidator, ConfigDict, Field, JsonValue

from daydream.evidence.models import DaydreamPhase
from daydream.first_message_context import CLAIM_DIFF_EXCERPT_MAX_BYTES, claim_context
from daydream.prompt_budget import truncate_utf8_to_budget
from daydream.system1 import (
    ChoiceQuestion,
    DecisionItem,
    DecisionOutcome,
    DecisionQuestion,
    FallbackError,
    NoulQuestion,
    System1Client,
    TargetDiffs,
    injection_detected,
    usable,
    with_injection_guard,
)

if TYPE_CHECKING:
    from collections.abc import Collection, Sequence
    from pathlib import Path

    from daydream.committed_review_model import Claim
    from daydream.first_message_context import SideReader
    from daydream.system1 import GateThresholds

@dataclass(frozen=True)
class FastPath:
    """A gate's fast path is safe: the calibrated probability cleared its threshold."""

    model: str
    probability: float
    secondary: float
    threshold: float


@dataclass(frozen=True)
class Escalate:
    """System 2 handles the item; ``reasons`` names every failed gate condition."""

    reasons: tuple[str, ...]


def triage_decision(failed: Mapping[str, bool], *, model: str | None, probability: float | None,
                    secondary: float | None, threshold: float) -> FastPath | Escalate:
    """FastPath only when no named condition failed and every probability is present."""
    reasons = tuple(reason for reason, hit in failed.items() if hit)
    if reasons or model is None or probability is None or secondary is None:
        return Escalate(reasons or ("p_missing",))
    return FastPath(model, probability, secondary, threshold)


CLAIM_TRIAGE_QUESTIONS: dict[str, DecisionQuestion] = with_injection_guard({
    "obviously_invalid": NoulQuestion(
        "Is this proposed code-review claim clearly invalid, purely stylistic/speculative, lacking a concrete "
        "trigger/consequence, or directly contradicted by the cited diff?",
        "Clearly contradicted by the cited code, purely stylistic preference, speculative without concrete failure "
        "mode, or trivial noise.",
        "Plausible correctness, security, data-integrity, or contract bug that warrants independent verification.",
    ),
    "needs_repo_search": NoulQuestion(
        "Does verifying or refuting this claim require reading callers, definitions, or files outside the cited diff "
        "hunk and enclosing function?",
        "Requires checking external callers, callees, config, or cross-file invariants.",
        "Self-contained within the cited hunk and enclosing symbol.",
    ),
    "severity": ChoiceQuestion({
        "high": "Security vulnerability, data loss/corruption, crash, or broken critical contract.",
        "medium": "Real functional defect, edge-case bug, or degraded reliability under realistic inputs.",
        "low": "Minor edge case, localized non-critical bug, or low-impact defect.",
    }, "Classify the calibrated severity of this claim under Daydream's consequence rubric."),
})
CLAIM_DUPLICATE_QUESTIONS: dict[str, DecisionQuestion] = with_injection_guard({
    "is_duplicate": NoulQuestion(
        "Do these two proposed code-review claims describe the same underlying defect or root cause such that one "
        "challenge session should evaluate and deduplicate them together?",
        "Both claims target the same bug, failure mode, or overlapping root cause.",
        "The two claims describe independent defects with distinct failure modes.",
    ),
})
CROSS_ASSIGNMENT_QUESTIONS: dict[str, DecisionQuestion] = with_injection_guard({
    "cross_boundary_needed": NoulQuestion(
        "Could interactions across these separately reviewed file groups introduce a defect (broken interface, "
        "mismatched schema/config, shared state bug, or caller/callee drift) that would be invisible when reviewing "
        "each group in isolation?",
        "Multiple groups touch coupled interfaces, shared state, schemas, or contracts.",
        "Groups are independent mechanical, doc, or isolated module changes.",
    ),
})
BATCH_PAIR_COUPLING_QUESTIONS: dict[str, DecisionQuestion] = with_injection_guard({
    "coupled_boundary": NoulQuestion(
        "Do the changes in Batch A and Batch B share an interface, invariant, schema, configuration contract, or "
        "shared state boundary that should be cross-checked together?",
        "Batch A and Batch B modify interacting APIs, types, callers/callees, or shared state.",
        "Batch A and Batch B are independent changes with no meaningful cross-batch interaction.",
    ),
})
CLAIM_DUPLICATE_THRESHOLD, MAX_DUPLICATE_PAIRS, CROSS_SUMMARY_DIFF_PER_BATCH_BYTES = 0.80, 16, 2048
MAX_BATCH_PAIR_CHECKS, MAX_FOCUSED_CROSS_PAIRS, CROSS_PAIR_COUPLING_THRESHOLD = 12, 4, 0.25
type SeverityLevel = Literal["high", "medium", "low"]
_SEVERITIES: Mapping[str, SeverityLevel] = {"high": "high", "medium": "medium", "low": "low"}


type _Text = Annotated[str, BeforeValidator(lambda value: value or "")]


class _View(BaseModel):
    model_config = ConfigDict(frozen=True, extra="ignore")


class EvidenceRefView(_View):
    path: _Text = ""
    side: _Text = ""


class ClaimPayloadView(_View):
    file: _Text = ""
    line: int | None = None
    severity: str | None = None
    claim: _Text = ""
    trigger: _Text = ""
    consequence: _Text = ""
    grounds: _Text = ""
    evidence_refs: tuple[EvidenceRefView, ...] = ()


class ClaimView(_View):
    """The claim fields System 1 reads; live claims and archived sealed claims both validate."""

    uid: str = ""
    revision: int = 0
    title: _Text = ""
    payload: ClaimPayloadView = Field(default_factory=ClaimPayloadView)


def build_claim_triage_state(
    claim: Mapping[str, object], *, cited_diff: str, enclosing_source: str = "",
) -> dict[str, JsonValue]:
    """The claim-triage state shared by live triage and shadow calibration."""
    view = ClaimView.model_validate(claim)
    return {"title": view.title, **view.payload.model_dump(exclude={"evidence_refs"}),
            "cited_diff": truncate_utf8_to_budget(cited_diff, CLAIM_DIFF_EXCERPT_MAX_BYTES),
            "enclosing_source": enclosing_source}


@dataclass(frozen=True)
class ClaimTriage:
    """Calibrated pre-challenge triage of one pending claim revision."""

    revision: int
    p_invalid: float | None = None
    p_needs_repo_search: float | None = None
    calibrated_severity: SeverityLevel | None = None
    injection_flagged: bool = False
    fallback: bool = False
    model: str | None = None

    def qualifies_for_fast_challenge(self, *, search_max: float) -> bool:
        search = self.p_needs_repo_search
        return not (self.injection_flagged or self.fallback) and search is not None and search <= search_max

    def reject_decision(self, gates: GateThresholds) -> FastPath | Escalate:
        """Opt-in asymmetric host fast-rejection (never confirmation) of a clearly invalid local claim."""
        invalid, search = self.p_invalid, self.p_needs_repo_search
        return triage_decision({
            "gate_disabled": not gates.fast_reject_claims, "injection_flagged": self.injection_flagged,
            "fallback": self.fallback, "p_missing": invalid is None or search is None,
            "below_threshold": invalid is not None and invalid < gates.claim_reject_threshold,
            "needs_repo_search_above_max": search is not None and search > gates.local_challenge_search_max,
        }, model=self.model, probability=invalid, secondary=search, threshold=gates.claim_reject_threshold)


@dataclass(frozen=True)
class ChallengeTriagePlan:
    """Claim triages, duplicate clusters, and the 2-tier challenge routing they imply."""

    triages: Mapping[str, ClaimTriage] = field(default_factory=dict)
    duplicate_clusters: tuple[tuple[str, ...], ...] = ()
    search_max: float = 0.15
    duplicate_pairs: tuple[tuple[str, str], ...] = ()

    def matching(self, uid: str, revision: int) -> ClaimTriage | None:
        """The triage of *uid* when it scored exactly this claim revision."""
        triage = self.triages.get(uid)
        return triage if triage is not None and triage.revision == revision else None

    def is_fast_challenge_group(self, claim_revisions: Mapping[str, int]) -> bool:
        return bool(claim_revisions) and all(
            (triage := self.matching(uid, rev)) is not None
            and triage.qualifies_for_fast_challenge(search_max=self.search_max) for uid, rev in claim_revisions.items())

    def _units(self, available: Mapping[str, int]) -> list[tuple[str, ...]]:
        """Atomic routing units: each matching-revision duplicate cluster stays together; others are singletons."""
        cluster_of: dict[str, tuple[str, ...]] = {}
        for cluster in self.duplicate_clusters:
            present = tuple(uid for uid in cluster if uid in available and self.matching(uid, available[uid]))
            cluster_of |= dict.fromkeys(present, present) if len(present) >= 2 else {}
        return list(dict.fromkeys(cluster_of.get(uid, (uid,)) for uid in available))

    def plan_challenge_groups(self, available: Mapping[str, int], allowance_by_uid: Mapping[str, int],
                              size_by_uid: Mapping[str, int], *, max_bytes: int,
                              has_fast_backend: bool) -> list[dict[str, int]]:
        """Partition pending claims, keeping fitting duplicate clusters together and fast groups apart."""
        chunks: dict[tuple[bool, int], list[dict[str, int]]] = {}
        sizes: dict[tuple[bool, int], int] = {}
        for unit in self._units(available):
            revisions = {uid: available[uid] for uid in unit}
            bucket = (has_fast_backend and self.is_fast_challenge_group(revisions),
                      min(allowance_by_uid.get(uid, 0) for uid in unit))
            oversized = 1 + sum(size_by_uid[uid] for uid in unit) > max_bytes
            for sub in [(uid,) for uid in unit] if oversized else [unit]:
                sub_size = sum(size_by_uid[uid] for uid in sub)
                if bucket not in chunks or (chunks[bucket][-1] and sizes[bucket] + sub_size > max_bytes):
                    chunks.setdefault(bucket, []).append({})
                    sizes[bucket] = 1
                chunks[bucket][-1].update({uid: available[uid] for uid in sub})
                sizes[bucket] += sub_size
        return [group for bucket_groups in chunks.values() for group in bucket_groups]

    def work_advisory_hints(self, claim_revisions: Mapping[str, int]) -> dict[str, JsonValue] | None:
        matching = {uid: t for uid, rev in claim_revisions.items() if (t := self.matching(uid, rev)) is not None}
        severities = {uid: t.calibrated_severity for uid, t in matching.items() if t.calibrated_severity is not None}
        clusters: list[JsonValue] = [[*kept] for c in self.duplicate_clusters
                                     if len(kept := [uid for uid in c if uid in matching]) >= 2]
        hints: dict[str, JsonValue] = {"calibrated_severity": {**severities}, "possible_duplicate_clusters": clusters}
        return {key: value for key, value in hints.items() if value} or None

    def evidence(self, gates: GateThresholds) -> list[JsonValue]:
        """One JSON-safe fast-reject decision row per triaged claim (#2004)."""
        rows: list[JsonValue] = []
        for uid, triage in self.triages.items():
            decision = triage.reject_decision(gates)
            reasons: list[JsonValue] = list(decision.reasons) if isinstance(decision, Escalate) else []
            rows.append({"uid": uid, **{key: value for key, value in asdict(triage).items() if key != "model"},
                         "decision": "escalate" if reasons else "fast_reject", "reasons": reasons})
        return rows


def _claim_triage(revision: int, outcome: DecisionOutcome) -> ClaimTriage:
    if isinstance(outcome, FallbackError):
        return ClaimTriage(revision, fallback=True)
    if (decided := usable(outcome)) is None:
        return ClaimTriage(revision, injection_flagged=True, model=outcome.response.model)
    severity = decided.choice("severity")
    return ClaimTriage(revision, decided.noul("obviously_invalid"), decided.noul("needs_repo_search"),
                       None if severity is None else _SEVERITIES[severity.choice], model=decided.response.model)


def connected_clusters(pairs: Sequence[tuple[str, str]]) -> tuple[tuple[str, ...], ...]:
    parent: dict[str, str] = {}

    def root(node: str) -> str:
        while parent.setdefault(node, node) != node:
            node = parent[node]
        return node

    for left, right in pairs:
        parent[root(left)] = root(right)
    members: dict[str, list[str]] = {}
    for node in list(parent):
        members.setdefault(root(node), []).append(node)
    return tuple(sorted(tuple(sorted(group)) for group in members.values() if len(group) >= 2))


def _claim_brief(claim: Claim | ClaimView, allowed_paths: Collection[str] | None = None) -> dict[str, JsonValue]:
    brief: dict[str, JsonValue] = {"title": claim.title,
                                   **claim.payload.model_dump(include={"line", "claim", "trigger"})}
    if refs := [r for r in claim.payload.evidence_refs if r.side]:
        paths = {claim.payload.file} if allowed_paths is None else allowed_paths
        sides = sorted({r.side for r in refs if r.path in paths} or {r.side for r in refs})
        brief["evidence_sides"] = list(sides)
    return brief


def duplicate_pair_item(
    left: Claim | ClaimView, right: Claim | ClaimView, *, allowed_paths: Collection[str] | None = None,
) -> DecisionItem:
    """Build one System 1 duplicate-detection decision item shared by triage and confirmed-set dedup."""
    return ({"file": left.payload.file, "claim_a": _claim_brief(left, allowed_paths),
             "claim_b": _claim_brief(right, allowed_paths)}, CLAIM_DUPLICATE_QUESTIONS)


def _duplicate_pairs(claims: Sequence[ClaimView], prior: Sequence[ClaimView]) -> list[tuple[ClaimView, ClaimView]]:
    by_file: dict[str, list[ClaimView]] = {}
    for claim in claims:
        by_file.setdefault(claim.payload.file, []).append(claim)
    intra_s = [combinations(g, 2) for g in by_file.values() if len(g) >= 2]
    intra = (p for slot in zip_longest(*intra_s) for p in slot if p is not None)
    cross_s = [[(left, r) for r in by_file.get(left.payload.file, ()) if left.uid != r.uid] for left in prior]
    cross = (p for slot in zip_longest(*cross_s) for p in slot if p is not None)
    return list(islice((p for slot in zip_longest(intra, cross) for p in slot if p is not None), MAX_DUPLICATE_PAIRS))


async def prepare_challenge_triage(  # noqa: PLR0913 -- explicit keyword-only challenge triage inputs
    *, client: System1Client, repo: Path, pending_claims: Sequence[Mapping[str, object]],
    diff_by_file: Mapping[str, str], session_id: str | None = None, read_side: SideReader | None = None,
    prior_claims: Sequence[Mapping[str, object]] = (), file_paths: Mapping[str, Collection[str]] = {},
) -> ChallengeTriagePlan:
    """Evaluate pending claims and bounded intra/cross-wave same-file duplicate pairs in one parallel pass."""
    claims = [ClaimView.model_validate(claim) for claim in pending_claims]
    prior = [ClaimView.model_validate(claim) for claim in prior_claims]
    contexts = await anyio.to_thread.run_sync(lambda: [
        claim_context(repo, p if isinstance(p := raw.get("payload"), Mapping) else {},
                      diff_by_file, read_side=read_side)
        for raw in pending_claims])
    pairs = _duplicate_pairs(claims, prior)
    items: list[DecisionItem] = [
        *((build_claim_triage_state(raw, cited_diff=diff, enclosing_source=enclosing), CLAIM_TRIAGE_QUESTIONS)
          for raw, (diff, enclosing) in zip(pending_claims, contexts, strict=True)),
        *(duplicate_pair_item(left, right, allowed_paths=file_paths.get(left.payload.file)) for left, right in pairs),
    ]
    outcomes = iter(await client.evaluate_many(items, phase=DaydreamPhase.CHALLENGE, session_id=session_id))
    triages = {claim.uid: _claim_triage(claim.revision, next(outcomes)) for claim in claims}
    matched = [(left.uid, right.uid) for (left, right), outcome in zip(pairs, outcomes, strict=True)
               if (decided := usable(outcome)) is not None
               and (decided.noul("is_duplicate") or 0.0) >= CLAIM_DUPLICATE_THRESHOLD]
    edges = tuple(dict.fromkeys((min(a, b), max(a, b)) for a, b in matched))
    return ChallengeTriagePlan(triages, connected_clusters(edges),
                               client.config.gates.local_challenge_search_max, edges)


# --- Cross-assignment gating (#1973): the host noop fails closed on any doubt ---


def build_cross_assignment_state(
    batch_files: Sequence[Sequence[str]], batch_excerpts: Sequence[str],
    edges_by_pair: Mapping[tuple[int, int], Sequence[tuple[str, str]]], admitted_claims: Sequence[Mapping[str, object]],
) -> dict[str, JsonValue]:
    """The PR-level cross-assignment state shared by live gating and shadow calibration."""
    claims = [ClaimView.model_validate(claim) for claim in admitted_claims[:24]]
    return {
        "batches": [{"batch": idx, "files": list(files), "diff_excerpt": batch_excerpts[idx]}
                    for idx, files in enumerate(batch_files)],
        "cross_batch_import_edges": [{"batch_a": a, "batch_b": b, "edges": [list(edge) for edge in edges]}
                                     for (a, b), edges in sorted(edges_by_pair.items())],
        "admitted_local_claims": [{"title": c.title, **c.payload.model_dump(include={"file", "severity"})}
                                  for c in claims],
    }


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

    def advisory_entry(self) -> dict[str, JsonValue]:
        return {"batch_a": self.batch_a, "batch_b": self.batch_b, "files_a": list(self.files_a),
                "files_b": list(self.files_b), "import_edges": [list(edge) for edge in self.import_edges],
                "coupling_probability": round(self.p_coupled, 4)}


@dataclass(frozen=True)
class CrossAssignmentPlan:
    """PR-level cross-batch defect risk and the focused boundary pairs."""

    p_cross_needed: float | None = None
    cross_batch_edge_count: int = 0
    import_graph_complete: bool = False
    focused_pairs: tuple[CoupledBatchPair, ...] = ()
    injection_flagged: bool = False
    model: str | None = None

    def qualifies_for_noop(self, *, gate_enabled: bool, threshold: float, unfinished_targets: int) -> bool:
        blocked = unfinished_targets > 0 or self.cross_batch_edge_count > 0 or self.injection_flagged
        return (gate_enabled and self.import_graph_complete and not blocked
                and self.p_cross_needed is not None and self.p_cross_needed < threshold)


def find_cross_batch_edges(
    batch_files: Sequence[Sequence[str]], import_graph: Mapping[str, set[str]],
) -> dict[tuple[int, int], list[tuple[str, str]]]:
    """Directed import edges crossing between distinct batches, keyed by ``(min_idx, max_idx)``."""
    batch_sets = [set(files) for files in batch_files]
    batches_of: dict[str, list[int]] = {}
    for idx, files in enumerate(batch_files):
        for path in dict.fromkeys(files):
            batches_of.setdefault(path, []).append(idx)
    edges_by_pair: dict[tuple[int, int], list[tuple[str, str]]] = {}
    for src, dst in sorted((src, dst) for src, dsts in import_graph.items() for dst in dsts if src != dst):
        pairs = ((a, b) for a in batches_of.get(src, ()) for b in batches_of.get(dst, ())
                 if a != b and not (dst in batch_sets[a] and src in batch_sets[b]))
        for a, b in pairs:
            edges_by_pair.setdefault((min(a, b), max(a, b)), []).append((src, dst))
    return {pair: list(dict.fromkeys(edges)) for pair, edges in edges_by_pair.items()}


async def prepare_cross_assignment_plan(
    *, client: System1Client, batches: Sequence[TargetDiffs], import_graph: Mapping[str, set[str]],
    import_graph_complete: bool = False, admitted_claims: Sequence[Mapping[str, object]],
    session_id: str | None = None,
) -> CrossAssignmentPlan:
    """Score PR-level cross-batch risk and rank coupled batch pairs in one pass."""
    files = [tuple(dict.fromkeys(path for path, _ in batch.values())) for batch in batches]
    edges_by_pair = find_cross_batch_edges(files, import_graph)
    empty = CrossAssignmentPlan(cross_batch_edge_count=sum(map(len, edges_by_pair.values())),
                                import_graph_complete=import_graph_complete)
    if len(batches) < 2:
        return empty
    excerpts = [truncate_utf8_to_budget("\n".join(diff for _, diff in batch.values()),
                                        CROSS_SUMMARY_DIFF_PER_BATCH_BYTES) for batch in batches]
    ranked_edges = sorted(edges_by_pair, key=lambda pair: (-len(edges_by_pair[pair]), pair))
    rest = (pair for pair in combinations(range(len(batches)), 2) if pair not in edges_by_pair)
    pairs = list(islice([*ranked_edges, *rest], MAX_BATCH_PAIR_CHECKS))
    items: list[DecisionItem] = [
        (build_cross_assignment_state(files, excerpts, edges_by_pair, admitted_claims), CROSS_ASSIGNMENT_QUESTIONS),
        *(({"batch_a": {"index": a, "files": list(files[a]), "diff_excerpt": excerpts[a]},
            "batch_b": {"index": b, "files": list(files[b]), "diff_excerpt": excerpts[b]},
            "import_edges": [list(edge) for edge in edges_by_pair.get((a, b), ())]}, BATCH_PAIR_COUPLING_QUESTIONS)
          for a, b in pairs),
    ]
    pr_outcome, *pair_outcomes = await client.evaluate_many(items, phase=DaydreamPhase.REVIEW, session_id=session_id)
    if isinstance(pr_outcome, FallbackError):
        return empty
    ranked: list[CoupledBatchPair] = []
    for (a, b), outcome in zip(pairs, pair_outcomes, strict=True):
        edges = tuple(edges_by_pair.get((a, b), ()))
        # Deterministic import edges stay visible even if a pair call failed open.
        p = (1.0 if edges else None) if (decided := usable(outcome)) is None else decided.noul("coupled_boundary")
        if p is not None and (edges or p >= CROSS_PAIR_COUPLING_THRESHOLD):
            ranked.append(CoupledBatchPair(a, b, files[a], files[b], edges, p, excerpts[a], excerpts[b]))
    ranked.sort(key=lambda pair: (not pair.import_edges, -pair.p_coupled, pair.batch_a, pair.batch_b))
    return CrossAssignmentPlan(pr_outcome.noul("cross_boundary_needed"), empty.cross_batch_edge_count,
                               import_graph_complete, tuple(ranked[:MAX_FOCUSED_CROSS_PAIRS]),
                               injection_detected(pr_outcome), pr_outcome.response.model)
