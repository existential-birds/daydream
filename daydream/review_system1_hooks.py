"""Optional, advisory System 1 work inside one committed review; inert and import-free when disabled.

The host acts on a calibrated fast path only for the opt-in gates (skip a non-behavioral target, reject an
invalid claim, record a decoupled cross-assignment as a noop). Every other result orders, weights, routes or
annotates System 2 work, which still decides every remaining target and judges every remaining claim.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

from daydream.evidence.lifecycle import phase_scope
from daydream.evidence.models import DaydreamPhase
from daydream.system1_clients import resolve_system1_client

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

    from daydream.backends import Backend
    from daydream.review_admission import Attempt
    from daydream.review_budget import BudgetLedger
    from daydream.review_engine import Review
    from daydream.review_stage_inputs import StageInputs
    from daydream.review_system1 import ReviewPrefetchHints, TargetTriage
    from daydream.system1 import DecisionUsage, System1Client
    from daydream.system1_cross import CoupledBatchPair, CrossAssignmentPlan
    from daydream.system1_triage import ChallengeTriagePlan, FastPath


async def triage_skips(inputs: StageInputs, env: Mapping[str, str] | None, run_id: str,
                       settings: dict[str, Any]) -> System1Hooks:
    """Score every non-binary target before planning; strict fast-path targets are host-decided as skipped."""
    hooks = System1Hooks(resolve_system1_client(env))
    client = hooks.client
    diffs = {t.target_id: (t.file, inputs.diffs[t.target_id]) for t in inputs.targets if not t.binary}
    if client is None or not client.config.gates.skip_non_behavioral or not diffs:
        return hooks
    from daydream.review_system1 import triage_targets  # noqa: PLC0415 -- load only when enabled
    from daydream.system1_triage import FastPath  # noqa: PLC0415

    hooks.triages, hooks.pending_usage = await triage_targets(client=client, target_diffs=diffs, session_id=run_id)
    gates = client.config.gates
    for target_id, triage in hooks.triages.items():
        if isinstance(decision := triage.skip_decision(gates), FastPath):
            hooks.skipped[target_id] = decision
    if hooks.skipped:
        settings["system1_triage"] = {"mode": "fast_path", "model": client.config.model,
                                      "threshold": gates.skip_threshold, "skipped_targets": list(hooks.skipped)}
    return hooks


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
            from daydream.review_system1 import prepare_review_prefetch_hints  # noqa: PLC0415

            groups = [tuple(b) for b in batches] if decompose else [tuple(t for b in batches for t in b)]
            self.hints = await prepare_review_prefetch_hints(
                client=self.client, repo=review.root, target_diffs=_diffs(review, groups), groups=groups,
                historical_fields=review.navigator.historical, session_id=review.run_id,
                remaining_s=ledger.remaining_s(), precomputed_triages=self.triages)

    def order(self, targets: Sequence[str], review: Review) -> list[str]:
        if self.hints is None:
            return list(targets)
        return list(self.hints.order_targets(targets, {t: i for i, t in enumerate(review.targets)}))

    def order_batches(self, batches: Sequence[Sequence[str]], review: Review) -> list[list[str]]:
        ordered = [self.order(batch, review) for batch in batches]
        hints = self.hints
        if hints is None:
            return ordered
        return [batch for _, batch in sorted(enumerate(ordered), key=lambda p: hints.group_priority(p[1], p[0]))]

    def allocate(self, total: int, groups: Sequence[Sequence[str]], floor: int) -> list[int] | None:
        if self.hints is None:
            return None
        from daydream.review_system1 import allocate_weighted_calls  # noqa: PLC0415

        return allocate_weighted_calls(total, [self.hints.group_weight(g) for g in groups], floor=floor)

    async def cross_gate(self, review: Review, batches: Sequence[Sequence[str]], ledger: BudgetLedger,
                         settings: dict[str, Any]) -> bool:
        """Whether the opt-in gate verified decoupled batches, so cross-assignment is a recorded host noop."""
        if self.client is None:
            return False
        from daydream.system1_cross import prepare_cross_assignment_plan  # noqa: PLC0415

        gates, model = self.client.config.gates, self.client.config.model
        async with phase_scope(DaydreamPhase.REVIEW, stage="system1-cross-gate"):
            plan = self.cross = await prepare_cross_assignment_plan(
                client=self.client, batches=batches, target_diffs=_diffs(review, batches),
                import_graph=self.import_graph, import_graph_complete=self.graph_complete,
                admitted_claims=[c.model_dump(mode="json") for c in review.claims.values()],
                session_id=review.run_id, remaining_s=ledger.remaining_s())
        meta = {"model": plan.model or model, "p_cross_needed": plan.p_cross_needed,
                "threshold": gates.cross_assignment_threshold}
        if plan.qualifies_for_noop(gate_enabled=gates.gate_cross_assignment, threshold=gates.cross_assignment_threshold,
                                   unfinished_targets=len(review.undecided())):
            settings["system1_cross_assignment"] = {"action": "noop", **meta}
            review.record_cross_noop(settings["system1_cross_assignment"])
            return True
        if not plan.fallback or plan.focused_pairs:
            settings["system1_cross_assignment"] = {"action": "focused", **meta,
                                                    "cross_batch_edges": plan.cross_batch_edge_count,
                                                    "focused_pairs": len(plan.focused_pairs)}
        return False

    async def challenge_triage(self, review: Review, diff_by_file: Mapping[str, str], ledger: BudgetLedger,
                               settings: dict[str, Any]) -> None:
        """Triage pending claims: calibrated severities, duplicate clusters and opt-in fast rejection."""
        if self.client is None:
            return
        from daydream.system1_triage import FastPath, prepare_challenge_triage  # noqa: PLC0415

        pending = review.pending()
        async with phase_scope(DaydreamPhase.CHALLENGE, stage="system1-challenge-triage"):
            plan = self.challenge = await prepare_challenge_triage(
                client=self.client, repo=review.root, pending_claims=[c.model_dump(mode="json") for c in pending],
                diff_by_file=diff_by_file, session_id=review.run_id, remaining_s=ledger.remaining_s())
        review.calibrated.update(plan.calibrated_severities_by_revision())
        gates, rejected = self.client.config.gates, []
        for claim in pending:
            triage = plan.triages.get(claim.uid)
            if triage is not None and triage.revision == claim.revision and isinstance(
                    fast := triage.reject_decision(gates), FastPath):
                review.host_reject_claim(claim.uid, fast)
                rejected.append(claim.uid)
        if plan.triages:
            settings["system1_challenge_triage"] = {
                "model": self.client.config.model, "triaged_claims": len(plan.triages), "fast_rejected": rejected,
                "duplicate_clusters": [list(c) for c in plan.duplicate_clusters], "decisions": plan.evidence(gates)}

    def challenge_groups(self, allowances: Mapping[str, int], sizes: Mapping[str, int], *, has_fast: bool,
                         available: Mapping[str, int], max_bytes: int) -> list[dict[str, int]] | None:
        if self.client is None or self.challenge is None or not self.challenge.triages:
            return None
        return self.challenge.plan_challenge_groups(
            available, allowance_by_uid=allowances, size_by_uid=sizes, max_bytes=max_bytes,
            has_fast_backend=has_fast, search_max=self.client.config.gates.local_challenge_search_max)

    def route(self, attempt: Attempt, backends: Mapping[str, Backend]) -> tuple[str, Backend]:
        """The fast tier only for a group every target or claim of which qualifies; else the configured one."""
        base = "challenge" if attempt.kind == "challenge" else "discovery"
        fast = f"{base}_fast" in backends and self.client is not None and (
            self.challenge.is_fast_challenge_group(
                attempt.claims, search_max=self.client.config.gates.local_challenge_search_max)
            if base == "challenge" and self.challenge is not None
            else attempt.kind in {"discovery", "follow_up"} and self.hints is not None
            and self.hints.is_fast_tier_group(attempt.targets))
        route = f"{base}_fast" if fast else base
        if self.routed:
            self.routes[attempt.attempt_id] = route
        return route, backends[route]

    @staticmethod
    def fast_challenge_allocation(base: int, floor: int) -> int:
        from daydream.system1_triage import FAST_CHALLENGE_CALL_CAP  # noqa: PLC0415

        return min(base, max(floor, FAST_CHALLENGE_CALL_CAP))

    def advisory(self, attempt: Attempt) -> tuple[dict[str, Any] | None, Sequence[CoupledBatchPair]]:
        """Bounded advisory hints for one dispatch, and focused cross-batch pairs for cross-assignment."""
        match attempt.kind:
            case "challenge":
                return (None if self.challenge is None else self.challenge.work_advisory_hints(attempt.claims)), ()
            case "cross_assignment":
                cross = self.cross
                return (None, ()) if cross is None else (cross.work_advisory_hints(), cross.focused_pairs)
            case _:
                return (None if self.hints is None else self.hints.work_advisory_hints(attempt.targets)), ()


def _diffs(review: Review, groups: Sequence[Sequence[str]]) -> dict[str, tuple[str, str]]:
    return {t: (review.targets[t].file, review.inputs.diffs[t]) for group in groups for t in group}
