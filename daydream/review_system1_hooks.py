"""Optional, advisory System 1 work inside one committed review; inert and import-free when disabled.

The host acts on a calibrated fast path only for the opt-in gates (skip a non-behavioral target, reject an
invalid claim, record a decoupled cross-assignment as a noop). Every other result orders, weights, routes or
annotates System 2 work, which still decides every remaining target and judges every remaining claim.
System 1 is gated by host-owned environment flags, never by repository policy; its client module loads
only when a flag enables it.
"""
from __future__ import annotations

import os
from dataclasses import asdict, dataclass, field
from typing import TYPE_CHECKING

from daydream.config import system1_flag_enabled
from daydream.evidence.lifecycle import phase_scope
from daydream.evidence.models import DaydreamPhase
from daydream.redaction import redact_value

if TYPE_CHECKING:
    from collections.abc import Collection, Mapping, Sequence

    from pydantic import JsonValue

    from daydream.backends import Backend
    from daydream.review_admission import Attempt
    from daydream.review_budget import BudgetLedger
    from daydream.review_engine import Review
    from daydream.review_stage_inputs import StageInputs
    from daydream.review_system1 import ReviewPrefetchHints, TargetTriage
    from daydream.system1 import DecisionUsage, System1Client, TargetDiffs
    from daydream.system1_triage import ChallengeTriagePlan, CoupledBatchPair, CrossAssignmentPlan, FastPath

ENABLED_FLAG = "DAYDREAM_SYSTEM1_ENABLED"
FAST_CHALLENGE_CALL_CAP = 6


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


def allocate_weighted_calls(total: int, weights: Sequence[float], *, floor: int = 2) -> list[int]:
    """Split exactly *total* calls by *weights* (largest remainder, *floor* each); degenerate cases split evenly."""
    count = len(weights)
    if count <= 1:
        return [total] * count
    if total <= floor * count or min(weights) <= 0 or len(set(weights)) == 1:
        base, extra = divmod(total, count)
        return [base + (index < extra) for index in range(count)]
    exact = [(total - floor * count) * (w / sum(weights)) for w in weights]
    shares = [floor + int(value) for value in exact]
    order = sorted(range(count), key=lambda idx: (-(exact[idx] - int(exact[idx])), -weights[idx], idx))
    for idx in order[: total - sum(shares)]:
        shares[idx] += 1
    return shares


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
        ordered = [self.order(batch, review) for batch in batches]
        if (hints := self.hints) is None:
            return ordered
        return [batch for _, batch in sorted(enumerate(ordered), key=lambda p: hints.group_priority(p[1], p[0]))]

    def allocate(self, total: int, groups: Sequence[Sequence[str]], floor: int) -> list[int] | None:
        if self.hints is None:
            return None
        return allocate_weighted_calls(total, [self.hints.group_weight(g) for g in groups], floor=floor)

    async def cross_gate(self, review: Review, batches: Sequence[Sequence[str]], ledger: BudgetLedger,
                         settings: dict[str, JsonValue]) -> bool:
        """Whether the opt-in gate verified decoupled batches, so cross-assignment is a recorded host noop."""
        if (ready := self._ready(ledger)) is None:
            return False
        from daydream.system1_triage import prepare_cross_assignment_plan  # noqa: PLC0415

        gates = ready.config.gates
        async with phase_scope(DaydreamPhase.REVIEW, stage="system1-cross-gate"):
            plan = self.cross = await prepare_cross_assignment_plan(
                client=ready, batches=[_diffs(review, batch) for batch in batches], import_graph=self.import_graph,
                import_graph_complete=self.graph_complete,
                admitted_claims=[c.model_dump(mode="json") for c in review.claims.values()], session_id=review.run_id)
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

    async def challenge_triage(self, review: Review, diff_by_file: Mapping[str, str], ledger: BudgetLedger,
                               settings: dict[str, JsonValue]) -> None:
        """Triage pending claims: calibrated severities, duplicate clusters and opt-in fast rejection."""
        if (ready := self._ready(ledger)) is None:
            return
        from daydream.system1_triage import FastPath, prepare_challenge_triage  # noqa: PLC0415

        pending = review.pending()
        async with phase_scope(DaydreamPhase.CHALLENGE, stage="system1-challenge-triage"):
            plan = self.challenge = await prepare_challenge_triage(
                client=ready, repo=review.root, pending_claims=[c.model_dump(mode="json") for c in pending],
                diff_by_file=diff_by_file, session_id=review.run_id, read_side=review.source_text)
        review.calibrated.update({(uid, t.revision): t.calibrated_severity for uid, t in plan.triages.items()
                                  if t.calibrated_severity})
        gates, rejected = ready.config.gates, list[str]()
        for claim in pending:
            triage = plan.matching(claim.uid, claim.revision)
            if triage is not None and isinstance(fast := triage.reject_decision(gates), FastPath):
                review.host_reject_claim(claim.uid, fast)
                rejected.append(claim.uid)
        if plan.triages:
            settings["system1_challenge_triage"] = {
                "model": redact_value(ready.config.model), "triaged_claims": len(plan.triages),
                "fast_rejected": [*rejected],
                "duplicate_clusters": [[*c] for c in plan.duplicate_clusters],
                "decisions": plan.evidence(gates)}

    def challenge_groups(self, allowances: Mapping[str, int], sizes: Mapping[str, int], *, has_fast: bool,
                         available: Mapping[str, int], max_bytes: int) -> list[dict[str, int]] | None:
        if self.challenge is None or not self.challenge.triages:
            return None
        return self.challenge.plan_challenge_groups(available, allowances, sizes, max_bytes=max_bytes,
                                                    has_fast_backend=has_fast)

    def route(self, attempt: Attempt, backends: Mapping[str, Backend]) -> tuple[str, Backend]:
        """Route to a dedicated cross-assignment or fast-tier backend when configured; else the default."""
        if attempt.kind == "challenge":
            base, fast = "challenge", self.challenge is not None and self.challenge.is_fast_challenge_group(
                attempt.claims)
        elif attempt.kind == "cross_assignment" and "cross_assignment" in backends:
            base, fast = "cross_assignment", False
        else:
            base, fast = "discovery", attempt.kind != "cross_assignment" and self.hints is not None and (
                self.hints.is_fast_tier_group(attempt.targets))
        route = f"{base}_fast" if fast and f"{base}_fast" in backends else base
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
