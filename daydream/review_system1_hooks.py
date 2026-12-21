"""Optional, advisory System 1 work inside one committed review; inert and import-free when disabled.

The host acts on a calibrated fast path only for the opt-in gates (skip a non-behavioral target, reject an
invalid claim, record a decoupled cross-assignment as a noop). Every other result orders, routes or
annotates System 2 work, which still decides every remaining target and judges every remaining claim.
System 1 is gated by host-owned environment flags, never by repository policy; its client module loads
only when a flag enables it.
"""
from __future__ import annotations

import os
from dataclasses import asdict, dataclass, field
from itertools import islice, zip_longest
from typing import TYPE_CHECKING

from daydream.config import system1_flag_enabled
from daydream.evidence.lifecycle import phase_scope
from daydream.evidence.models import DaydreamPhase
from daydream.redaction import redact_value
from daydream.repository_paths import is_test_path, path_is_hard_denied
from daydream.severity import SEVERITY_RANK

if TYPE_CHECKING:
    from collections.abc import Collection, Iterator, Mapping, Sequence

    from pydantic import JsonValue

    from daydream.backends import Backend
    from daydream.committed_review_model import Claim
    from daydream.review_admission import Attempt
    from daydream.review_budget import BudgetLedger
    from daydream.review_engine import Review
    from daydream.review_stage_inputs import StageInputs
    from daydream.review_system1 import ReviewPrefetchHints, TargetTriage
    from daydream.system1 import DecisionOutcome, DecisionUsage, GateThresholds, System1Client, TargetDiffs
    from daydream.system1_triage import ChallengeTriagePlan, CoupledBatchPair, CrossAssignmentPlan, FastPath

ENABLED_FLAG = "DAYDREAM_SYSTEM1_ENABLED"
FAST_CHALLENGE_CALL_CAP = 6
_DEDUP_LINE_RADIUS, _DEDUP_S1_THRESHOLD, _DEDUP_S1_BUDGET_S = 2, 0.90, 0.9


def resolve_system1_client(env: Mapping[str, str] | None = None, *, flag: str = ENABLED_FLAG) -> System1Client | None:
    """A ready host-owned client when *flag* is set with ``OPENROUTER_API_KEY``, else ``None``.

    Any flag but ``DAYDREAM_SYSTEM1_ENABLED`` gates a standalone client that needs no other enablement.
    """
    source = os.environ if env is None else env
    if not system1_flag_enabled(source, flag):
        return None
    from daydream.system1 import System1Client, System1Config  # noqa: PLC0415 -- load only when enabled

    config = System1Config.from_environment(source)
    if flag != ENABLED_FLAG:
        config = config.model_copy(update={"client": config.client.model_copy(update={"enabled": True})})
    return System1Client(config) if config.client.enabled and config.client.api_key else None


async def triage_skips(inputs: StageInputs, env: Mapping[str, str] | None, run_id: str,
                       settings: dict[str, JsonValue], *, already_decided: Collection[str] = ()) -> System1Hooks:
    """Triage undecided non-binary targets before planning; opt-in fast-path targets are host-decided as skipped."""
    hooks = System1Hooks(client := resolve_system1_client(env))
    diffs = {t.target_id: (t.file, inputs.diffs[t.target_id]) for t in inputs.targets
             if not t.binary and t.target_id not in already_decided}
    if client is None or not diffs:
        return hooks
    from daydream.review_system1 import triage_targets  # noqa: PLC0415 -- load only when enabled
    from daydream.system1_triage import FastPath  # noqa: PLC0415

    hooks.triages, hooks.pending_usage = await triage_targets(client=client, target_diffs=diffs, session_id=run_id)
    gates = client.config.gates
    rows: list[JsonValue] = []
    for target_id, triage in sorted(hooks.triages.items()):
        decision = triage.skip_decision(gates)
        reasons: list[JsonValue] = []
        if isinstance(decision, FastPath):
            hooks.skipped[target_id] = decision
        else:
            reasons.extend(decision.reasons)
        rows.append({"target_id": target_id, **{k: v for k, v in asdict(triage).items() if k != "model"},
                     "decision": "escalate" if reasons else "skip", "reasons": reasons})
    if rows:
        evidence: dict[str, JsonValue] = {
            "mode": "fast_path" if gates.skip_non_behavioral else "shadow", "model": client.config.model,
            "threshold": gates.skip_threshold, "skipped_targets": list(hooks.skipped), "decisions": rows}
        settings["system1_triage"] = redact_value(evidence)
    return hooks


def _norm_text(claim: Claim) -> str:
    return " ".join(f"{claim.payload.claim} {claim.payload.trigger} {claim.payload.consequence}".lower().split())


def _target_paths(review: Review) -> dict[str, frozenset[str]]:
    by_file: dict[str, set[str]] = {}
    for target in review.targets.values():
        by_file.setdefault(target.file, {target.file}).update(opt.path for opt in target.source_options)
    return {file: frozenset(paths) for file, paths in by_file.items()}


def _claim_sides(claim: Claim, paths: Collection[str]) -> frozenset[str]:
    on_file = frozenset(r.side for r in claim.payload.evidence_refs if r.path in paths)
    return on_file or frozenset(r.side for r in claim.payload.evidence_refs)


def _sides_compatible(left: Claim, right: Claim, paths: Collection[str]) -> bool:
    ls, rs = _claim_sides(left, paths), _claim_sides(right, paths)
    return not (ls and rs) or bool(ls & rs)


def _ranges_overlap(left: Claim, right: Claim, paths: Collection[str]) -> bool:
    if not _sides_compatible(left, right, paths):
        return False
    if left.payload.line is not None and right.payload.line is not None:
        return abs(left.payload.line - right.payload.line) <= _DEDUP_LINE_RADIUS
    left_ranges = [(r.path, r.side, r.source_range) for r in left.payload.evidence_refs
                   if r.path in paths and r.source_range is not None]
    right_ranges = [(r.path, r.side, r.source_range) for r in right.payload.evidence_refs
                    if r.path in paths and r.source_range is not None]
    return any(lp == rp and ls == rs and a.start <= b.end and b.start <= a.end
               for lp, ls, a in left_ranges for rp, rs, b in right_ranges)


def _is_text_duplicate(keeper: Claim, candidate: Claim, paths: Collection[str]) -> bool:
    return (keeper.payload.file == candidate.payload.file and keeper.payload.rule_id == candidate.payload.rule_id
            and _ranges_overlap(keeper, candidate, paths) and _norm_text(keeper) == _norm_text(candidate))


def _confirmed_attempt(claim: Claim) -> str | None:
    return next((v.attempt_id for v in reversed(claim.verdicts)
                 if v.revision == claim.revision and v.verdict == "confirmed"), None)


def _attempt_tag(claim: Claim) -> str:
    return _confirmed_attempt(claim) or ""


def _same_group_pairs(
    group: Sequence[Claim], paths: Collection[str], attempts: Mapping[str, set[str]],
) -> Iterator[tuple[Claim, Claim]]:
    return ((group[i], group[i + gap]) for gap in range(1, len(group)) for i in range(len(group) - gap)
            if (_ranges_overlap(group[i], group[i + gap], paths)
                and not (attempts[group[i].uid] & attempts[group[i + gap].uid])))


def _cross_attempt_same_file_pairs(
    keepers: Sequence[Claim], limit: int, file_paths: Mapping[str, frozenset[str]],
    attempts: Mapping[str, set[str]],
) -> list[tuple[Claim, Claim]]:
    groups: dict[tuple[str, str | None], list[Claim]] = {}
    for claim in keepers:
        groups.setdefault((claim.payload.file, claim.payload.rule_id), []).append(claim)
    streams = [_same_group_pairs(g, file_paths.get(file, frozenset({file})), attempts)
               for (file, _), g in groups.items() if len(g) >= 2]
    return list(islice((p for slot in zip_longest(*streams) for p in slot if p is not None), limit))


def _uf_root(parent: dict[str, str], uid: str) -> str:
    while parent.get(uid, uid) != uid:
        parent[uid] = parent.get(parent[uid], parent[uid])
        uid = parent[uid]
    return uid


def _pair_overlaps(left: Claim, right: Claim, file_paths: Mapping[str, frozenset[str]]) -> bool:
    return _ranges_overlap(left, right, file_paths.get(left.payload.file, frozenset({left.payload.file})))


def _dup_prob(outcome: DecisionOutcome) -> float | None:
    from daydream.system1 import usable  # noqa: PLC0415

    decided = usable(outcome)
    prob = None if decided is None else decided.noul("is_duplicate")
    return prob if prob is not None and prob >= _DEDUP_S1_THRESHOLD else None


def _retained_duplicate_edges(prev: ChallengeTriagePlan | None, retriaged: set[str]) -> list[tuple[str, str]]:
    if prev is None:
        return []
    edges = prev.duplicate_pairs or tuple(
        (c[0], u) for c in prev.duplicate_clusters if not (retriaged & set(c)) for u in c[1:]
    )
    return [pair for pair in edges if pair[0] not in retriaged and pair[1] not in retriaged]


def _apply_semantic_dedup(
    review: Review, keepers: Sequence[Claim], pairs: Sequence[tuple[Claim, Claim]],
    outcomes: Sequence[DecisionOutcome], file_paths: Mapping[str, frozenset[str]],
    attempts: Mapping[str, set[str]],
) -> None:
    by_uid, rank = {c.uid: c for c in keepers}, {c.uid: idx for idx, c in enumerate(keepers)}
    parent, probs = dict[str, str](), dict[str, float]()
    comp_attempts = {c.uid: set(attempts[c.uid]) for c in keepers}
    for (keeper, candidate), outcome in zip(pairs, outcomes, strict=True):
        if (prob := _dup_prob(outcome)) is None:
            continue
        rk, rc = _uf_root(parent, keeper.uid), _uf_root(parent, candidate.uid)
        winner, loser = (rk, rc) if rank[rk] < rank[rc] else (rc, rk)
        if (rk != rc and not (comp_attempts[winner] & comp_attempts[loser])
                and _pair_overlaps(by_uid[winner], by_uid[loser], file_paths)):
            parent[loser], probs[loser] = winner, max(probs.get(loser, 0.0), prob)
            comp_attempts[winner] |= comp_attempts[loser]
    for claim in keepers:
        if ((canonical := _uf_root(parent, claim.uid)) != claim.uid
                and _pair_overlaps(by_uid[canonical], claim, file_paths)):
            review.mark_confirmed_duplicate(
                claim.uid, duplicate_of=canonical,
                grounds=f"confirmed_set_dedup: semantic duplicate of {canonical} (p={probs[claim.uid]:.3f})")


@dataclass
class System1Hooks:
    """One review's System 1 client and the advisory plans it produced."""

    client: System1Client | None
    import_graph: Mapping[str, set[str]] = field(default_factory=dict)
    graph_complete: bool = False
    triages: Mapping[str, TargetTriage] = field(default_factory=dict)
    pending_usage: Sequence[DecisionUsage] = ()
    skipped: dict[str, FastPath] = field(default_factory=dict)
    hints: ReviewPrefetchHints | None = None
    cross: CrossAssignmentPlan | None = None
    challenge: ChallengeTriagePlan | None = None
    routes: dict[str, str] = field(default_factory=dict)

    @property
    def routed(self) -> bool:
        return self.client is not None

    def _ready(self, ledger: BudgetLedger) -> System1Client | None:
        return None if self.client is None else self.client.with_remaining_budget(ledger.remaining_s())

    async def prefetch(self, review: Review, batches: Sequence[Sequence[str]], *, decompose: bool,
                       ledger: BudgetLedger) -> None:
        """Charge deferred triage usage, then compute advisory hints and risk ordering."""
        async with phase_scope(DaydreamPhase.REVIEW, stage="system1-prefetch"):
            if self.pending_usage:
                from daydream.system1 import charge_usage_to_recorder  # noqa: PLC0415

                for usage in self.pending_usage:
                    charge_usage_to_recorder(usage, phase=DaydreamPhase.REVIEW)
                self.pending_usage = ()
            if self.client is None or not batches:
                return
            from daydream.review_system1 import ReviewPrefetchHints, prepare_review_prefetch_hints  # noqa: PLC0415

            groups = batches if decompose else [[t for b in batches for t in b]]
            ready = self._ready(ledger)
            self.hints = ReviewPrefetchHints(target_triages=self.triages) if ready is None else (
                await prepare_review_prefetch_hints(
                    client=ready, repo=review.root, groups=[_diffs(review, group) for group in groups],
                    historical_fields=review.navigator.historical, session_id=review.run_id,
                    target_triages=self.triages))

    def order(self, targets: Sequence[str], review: Review) -> list[str]:
        if self.hints is None:
            return list(targets)
        return list(self.hints.order_targets(targets, {t: i for i, t in enumerate(review.targets)}))

    def order_batches(self, batches: Sequence[Sequence[str]], review: Review) -> list[list[str]]:
        """Order batches by risk tier, production before test-only batches, then LPT by diff bytes."""
        ordered = [self.order(batch, review) for batch in batches]
        sizes = [sum(len(review.inputs.diffs[t].encode()) for t in batch) for batch in ordered]
        test_only = [all(is_test_path(review.targets[t].file) for t in batch) for batch in ordered]
        if (hints := self.hints) is not None:
            return [batch for _, batch in sorted(
                enumerate(ordered),
                key=lambda p: hints.group_priority(p[1], p[0], diff_bytes=sizes[p[0]], is_test=test_only[p[0]]))]
        return [batch for _, batch in sorted(
            enumerate(ordered),
            key=lambda p: (0 if any(path_is_hard_denied(review.targets[t].file) for t in p[1]) else 1,
                           test_only[p[0]], -sizes[p[0]], p[0]))]

    async def cross_gate(self, review: Review, batches: Sequence[Sequence[str]], ledger: BudgetLedger,
                         settings: dict[str, JsonValue]) -> bool:
        """Whether the opt-in gate verified decoupled batches, so cross-assignment is a recorded host noop."""
        if (ready := self._ready(ledger)) is None:
            return False
        from daydream.system1 import purpose_scope  # noqa: PLC0415
        from daydream.system1_triage import prepare_cross_assignment_plan  # noqa: PLC0415

        gates = ready.config.gates
        async with phase_scope(DaydreamPhase.REVIEW, stage="system1-cross-gate"):
            with purpose_scope("cross_gate"):
                plan = self.cross = await prepare_cross_assignment_plan(
                    client=ready, batches=[_diffs(review, batch) for batch in batches], import_graph=self.import_graph,
                    import_graph_complete=self.graph_complete,
                    admitted_claims=[c.model_dump(mode="json") for c in review.claims.values()],
                    session_id=review.run_id)
        unfinished = review.unfinished_target_count()
        meta: dict[str, JsonValue] = {
            "model": redact_value(plan.model or ready.config.model), "p_cross_needed": plan.p_cross_needed,
            "requested_model": redact_value(ready.config.model),
            "threshold": gates.cross_assignment_threshold, "cross_batch_edges": plan.cross_batch_edge_count,
            "import_graph_complete": plan.import_graph_complete, "injection_flagged": plan.injection_flagged,
            "unfinished_targets": unfinished}
        if plan.qualifies_for_noop(gate_enabled=gates.gate_cross_assignment, threshold=gates.cross_assignment_threshold,
                                   unfinished_targets=unfinished):
            noop: dict[str, JsonValue] = {"action": "noop", **meta}
            settings["system1_cross_assignment"] = noop
            review.record_cross_noop(noop)
            return True
        if plan.p_cross_needed is not None or plan.focused_pairs:
            settings["system1_cross_assignment"] = {"action": "focused", **meta,
                                                    "focused_pairs": len(plan.focused_pairs)}
        return False

    def _apply_challenge_triage(
        self, review: Review, pending: Sequence[Claim], fresh: ChallengeTriagePlan,
        model: str, gates: GateThresholds, settings: dict[str, JsonValue],
    ) -> None:
        from daydream.system1_triage import ChallengeTriagePlan, FastPath, connected_clusters  # noqa: PLC0415

        prev = self.challenge
        retriaged = set(fresh.triages)
        merged_edges = tuple(dict.fromkeys((*_retained_duplicate_edges(prev, retriaged), *fresh.duplicate_pairs)))
        plan = self.challenge = ChallengeTriagePlan(
            {**(prev.triages if prev is not None else {}), **fresh.triages},
            connected_clusters(merged_edges), fresh.search_max, merged_edges)
        review.calibrated.update({(uid, t.revision): t.calibrated_severity for uid, t in fresh.triages.items()
                                  if t.calibrated_severity})
        prior_raw = settings.get("system1_challenge_triage")
        prior_rejected = prior_raw.get("fast_rejected") if isinstance(prior_raw, dict) else None
        rejected = ([uid for uid in prior_rejected if isinstance(uid, str) and uid not in retriaged]
                    if isinstance(prior_rejected, list) else [])
        for claim in pending:
            if ((triage := fresh.matching(claim.uid, claim.revision)) is not None
                    and isinstance(fast := triage.reject_decision(gates), FastPath)
                    and review.host_reject_claim(claim.uid, fast) and claim.uid not in rejected):
                rejected.append(claim.uid)
        if plan.triages:
            settings["system1_challenge_triage"] = {
                "model": redact_value(model), "triaged_claims": len(plan.triages), "fast_rejected": [*rejected],
                "duplicate_clusters": [[*c] for c in plan.duplicate_clusters], "decisions": plan.evidence(gates)}

    async def challenge_triage(self, review: Review, diff_by_file: Mapping[str, str], ledger: BudgetLedger,
                               settings: dict[str, JsonValue]) -> None:
        """Triage newly arrived unowned pending claims: calibrated severities, duplicate clusters and fast reject."""
        if (ready := self._ready(ledger)) is None:
            return
        from daydream.system1 import purpose_scope  # noqa: PLC0415
        from daydream.system1_triage import prepare_challenge_triage  # noqa: PLC0415

        prev = self.challenge
        all_pending = review.pending()
        unowned = [c for c in all_pending if f"{c.uid}@{c.revision}" not in review.owners]
        pending = [c for c in unowned if prev is None or prev.matching(c.uid, c.revision) is None]
        if not pending:
            return
        pending_uids = {c.uid for c in pending}
        prior = [c for c in all_pending if c.uid not in pending_uids]
        async with phase_scope(DaydreamPhase.CHALLENGE, stage="system1-challenge-triage"):
            with purpose_scope("challenge_triage"):
                plan = await prepare_challenge_triage(
                    client=ready, repo=review.root, pending_claims=[c.model_dump(mode="json") for c in pending],
                    prior_claims=[c.model_dump(mode="json") for c in prior],
                    diff_by_file=diff_by_file, session_id=review.run_id, read_side=review.source_text,
                    file_paths=_target_paths(review))
        self._apply_challenge_triage(review, pending, plan, ready.config.model, ready.config.gates, settings)

    async def dedup_confirmed_claims(self, review: Review, ledger: BudgetLedger) -> None:
        """Lightweight (<1s) deduplication over confirmed claims from distinct challenge attempts."""
        confirmed = sorted(review.findings(), key=lambda c: (SEVERITY_RANK[c.payload.severity], c.id))
        if len(confirmed) < 2:
            return
        file_paths, attempts = _target_paths(review), dict[str, set[str]]()
        keepers: list[Claim] = []
        for candidate in confirmed:
            cand_tag = _attempt_tag(candidate)
            paths = file_paths.get(candidate.payload.file, frozenset({candidate.payload.file}))
            dup_of = next((k for k in keepers if cand_tag not in attempts[k.uid]
                           and _is_text_duplicate(k, candidate, paths)), None)
            if dup_of is not None:
                attempts[dup_of.uid].add(cand_tag)
                review.mark_confirmed_duplicate(
                    candidate.uid, duplicate_of=dup_of.uid,
                    grounds=f"confirmed_set_dedup: restates confirmed finding {dup_of.uid}")
            else:
                keepers.append(candidate)
                attempts[candidate.uid] = {cand_tag}
        await self._dedup_confirmed_system1(review, ledger, keepers, file_paths, attempts)

    async def _dedup_confirmed_system1(
        self, review: Review, ledger: BudgetLedger, keepers: Sequence[Claim],
        file_paths: Mapping[str, frozenset[str]], attempts: Mapping[str, set[str]],
    ) -> None:
        """Optional sub-second System 1 semantic dedup for same-file pairs from distinct challenge attempts."""
        if self.client is None:
            return
        from daydream.system1_triage import MAX_DUPLICATE_PAIRS, duplicate_pair_item  # noqa: PLC0415

        if not (capped := _cross_attempt_same_file_pairs(keepers, MAX_DUPLICATE_PAIRS, file_paths, attempts)):
            return
        remaining_s = ledger.remaining_s()
        budget_s = _DEDUP_S1_BUDGET_S if remaining_s is None else min(_DEDUP_S1_BUDGET_S, remaining_s)
        if (ready := self.client.with_remaining_budget(budget_s)) is None:
            return
        items = [duplicate_pair_item(left, right, allowed_paths=file_paths.get(left.payload.file))
                 for left, right in capped]
        async with phase_scope(DaydreamPhase.CHALLENGE, stage="system1-confirmed-dedup"):
            outcomes = await ready.evaluate_many(items, phase=DaydreamPhase.CHALLENGE, session_id=review.run_id,
                                                 purpose="dedup")
        _apply_semantic_dedup(review, keepers, capped, outcomes, file_paths, attempts)

    def challenge_groups(self, allowances: Mapping[str, int], sizes: Mapping[str, int], *, has_fast: bool,
                         available: Mapping[str, int], max_bytes: int) -> list[dict[str, int]] | None:
        if self.challenge is None or not self.challenge.triages:
            return None
        return self.challenge.plan_challenge_groups(available, allowances, sizes, max_bytes=max_bytes,
                                                    has_fast_backend=has_fast)

    def route(self, attempt: Attempt, backends: Mapping[str, Backend], *,
              allow_fast: bool = True) -> tuple[str, Backend]:
        """Route to a dedicated cross-assignment or fast-tier backend when configured; else the default."""
        if attempt.kind == "challenge":
            base, fast = "challenge", self.challenge is not None and self.challenge.is_fast_challenge_group(
                attempt.claims)
        elif attempt.kind == "cross_assignment" and "cross_assignment" in backends:
            base, fast = "cross_assignment", False
        else:
            base, fast = "discovery", attempt.kind != "cross_assignment" and self.hints is not None and (
                self.hints.is_fast_tier_group(attempt.targets))
        route = f"{base}_fast" if allow_fast and fast and f"{base}_fast" in backends else base
        if self.routed:
            self.routes[attempt.attempt_id] = route
        return route, backends[route]

    @staticmethod
    def fast_challenge_allocation(base: int, floor: int) -> int:
        return min(base, max(floor, FAST_CHALLENGE_CALL_CAP))

    def advisory(self, attempt: Attempt) -> tuple[dict[str, JsonValue] | None, Sequence[CoupledBatchPair]]:
        """Bounded advisory hints for one dispatch, and focused cross-batch pairs for cross-assignment."""
        match attempt.kind:
            case "challenge":
                return (None if self.challenge is None else self.challenge.work_advisory_hints(attempt.claims)), ()
            case "cross_assignment":
                pairs = () if self.cross is None else self.cross.focused_pairs
                return ({"coupled_batch_pairs": [p.advisory_entry() for p in pairs]} if pairs else None), pairs
            case _:
                return (None if self.hints is None else self.hints.work_advisory_hints(attempt.targets)), ()


def _diffs(review: Review, targets: Sequence[str]) -> TargetDiffs:
    return {t: (review.targets[t].file, review.inputs.diffs[t]) for t in targets}
