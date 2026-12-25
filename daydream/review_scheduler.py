"""Host-dispatched review work on one cumulative ledger of tool calls and wall clock."""
from __future__ import annotations

import asyncio
import secrets
import time
from dataclasses import replace
from functools import cached_property, partial
from typing import TYPE_CHECKING

import anyio

from daydream import review_capacity as cap, review_oneshot as oneshot, review_streaming as streaming
from daydream.backends import fanout_concurrency_override
from daydream.backends.pi_hosted import UnsupportedHostedPolicy
from daydream.committed_review_model import section
from daydream.config import REVIEWER_BATCHES_PER_ALLOWANCE
from daydream.evidence.lifecycle import maybe_fork
from daydream.observability.spans import record_stop
from daydream.review_attempt_dispatch import AttemptDispatch
from daydream.review_budget import BudgetLedger, ReasonCode, StopRecord
from daydream.review_capacity import MIN_WORK_CALLS, DispatchSpec, Reserves, ReviewChange, ReviewPlan, Window
from daydream.review_enrichments import Enrichments

if TYPE_CHECKING:
    from collections.abc import Callable, Sequence
    from contextlib import AbstractAsyncContextManager

    from daydream.backends import Backend
    from daydream.committed_review_model import Settings
    from daydream.evidence.recorder import EvidenceRecorder
    from daydream.review_engine import Review
    from daydream.review_system1_hooks import System1Hooks
    from daydream.system1_triage import CoupledBatchPair

FANOUT_CEILING, FINALIZATION_S = 10, cap.FINALIZATION_S
_LANES = {"cross_assignment": cap.SlotPriority.CROSS}
__all__ = ["FINALIZATION_S", "ReviewChange", "ReviewPlan", "Schedule", "Window"]


class Schedule(AttemptDispatch):
    def __init__(self, review: Review, backends: dict[str, Backend], settings: Settings, plan: ReviewPlan,
                 system1: System1Hooks, window: Window) -> None:
        self.review, self.backends, self.settings, self.plan, self.system1 = review, backends, settings, plan, system1
        self.batches = window.batches
        self._budgets = cap.ScheduleBudgets.carve(started=window.started, deadline=window.deadline,
                                                  tool_calls=window.tool_calls, batch_count=len(self.batches))
        section(settings, "limits").update(self._budgets.limits_section)
        self.planned_assignments = len(self.batches) if self._budgets.decompose else min(len(self.batches), 1)
        settings["assignment_policy"] = {
            "name": "broad", "decomposed": self._budgets.decompose, "planned_assignments": self.planned_assignments,
            "cross_assignment": "required" if self._budgets.decompose else "not_applicable"}
        override = plan.fanout_ceiling
        if override is None and plan.system1_env is not None:
            override = fanout_concurrency_override(plan.system1_env)
        ceiling = FANOUT_CEILING if override is None else min(FANOUT_CEILING, max(1, override))
        self._gate, self._discovery_entered = cap.PriorityLimiter(ceiling), anyio.Event()
        self._unsupplied: set[str] = set()
        self._cross_pairs: tuple[CoupledBatchPair, ...] = ()
        self._one_shot = oneshot.OneShotPool(self.plan.prepared.one_shot, self.review, self.plan.system1_env)
    @property
    def finish(self) -> float:
        """When finalization must end: its allowance after the review ledger's deadline, which credited waits move."""
        deadline = self._budgets.ledger.deadline
        assert deadline is not None
        return deadline + FINALIZATION_S
    @cached_property
    def diff_by_file(self) -> dict[str, str]:
        by_file: dict[str, str] = {}
        for target in self.review.inputs.targets:
            by_file[target.file] = by_file.get(target.file, "") + self.review.inputs.diffs[target.target_id]
        return by_file

    async def _slot_dispatch(self, slot: AbstractAsyncContextManager[None], attempt_id: str, dispatch: DispatchSpec, *,
        recorder: EvidenceRecorder | None = None, on_enter: Callable[[], None] | None = None) -> bool:
        try:
            if self._refuse_if_expired(attempt_id, dispatch):
                return False
            async with slot:
                if on_enter is not None:
                    on_enter()
                if dispatch.ready is not None:
                    await dispatch.ready.wait()
                if self._refuse_if_expired(attempt_id, dispatch):
                    return False
                async with maybe_fork(recorder, f"committed-{attempt_id}"):
                    if not await self._try_one_shot(self.review.attempts[attempt_id], dispatch):
                        await self._dispatch_multi(attempt_id, dispatch)
        except asyncio.CancelledError:
            self._abort_attempt(attempt_id, dispatch, ReasonCode.INTERRUPTION)
            raise
        finally:
            if dispatch.budget is not None:
                dispatch.budget.release()
        return True

    async def _dispatch_challenge(self, slot: AbstractAsyncContextManager[None], attempt_id: str,
                                  dispatch: DispatchSpec, token: str, recorder: EvidenceRecorder | None) -> None:
        queued = time.monotonic_ns()
        state = self.review.attempts[attempt_id].dispatch
        state.framing_token = token
        await self._slot_dispatch(slot, attempt_id, dispatch, recorder=recorder,
                                  on_enter=lambda: setattr(state, "queue_wait_ns", time.monotonic_ns() - queued))

    async def _dispatch_cross(self, ordered_batches: Sequence[Sequence[str]]) -> None:
        """Dispatch one ``cross_assignment`` that inherits the undecided targets, after local work."""
        b, inv, s1, r = self._budgets, self._budgets.investigation, self.system1, self.review
        if not (await s1.cross_gate(r, ordered_batches, inv, self.settings)
                or self._refuse_if_spent("cross_assignment", inv)):
            await self._round(r.plan("cross_assignment", [r.undecided()]), None, inv, b.cross_reserves)

    def _plan_concurrent_cross(self, limit: int) -> list[str]:
        """Targetless ``cross_assignment`` work: one per ``REVIEWER_BATCHES_PER_ALLOWANCE`` batches, up to *limit*."""
        size = -(-len(self.batches) // min(limit, -(-len(self.batches) // REVIEWER_BATCHES_PER_ALLOWANCE)))
        shares = [self.batches[start:start + size] for start in range(0, len(self.batches), size)]
        attempt_ids = self.review.plan("cross_assignment", [()] * len(shares))
        if len(shares) > 1:
            for attempt_id, share in zip(attempt_ids, shares, strict=True):
                self.review.attempts[attempt_id].dispatch.cross_scope = tuple(
                    dict.fromkeys(self.review.targets[target].file for batch in share for target in batch))
        return attempt_ids

    async def _investigate_decomposed(self, ordered_batches: list[list[str]],
                                      recorder: EvidenceRecorder | None) -> None:
        """Local discovery with ``cross_assignment`` beside it, or after it when its calls cannot be protected."""
        b, s1, local_ids = self._budgets, self.system1.client, self.review.plan("discovery", ordered_batches)
        cross_backend = self.backends.get("cross_assignment", self.backends["discovery"])
        self._cross_pairs = streaming.analyze_cross_boundaries(ordered_batches, self.review, self.system1.import_graph)
        gated = s1 is not None and s1.config.gates.gate_cross_assignment and not self._cross_pairs
        limit = min(self._gate.limit(cross_backend) // 2, b.cross_calls // (2 * MIN_WORK_CALLS))
        if gated or not limit or not self._gate.can_share(self.backends["discovery"]):
            await self._local(local_ids, recorder)
            await self._dispatch_cross(ordered_batches)
            return
        focused, cross_ids = anyio.Event(), self._plan_concurrent_cross(limit)
        async def focus() -> None:  # Nothing is finished, so the gate only adds focus to the cross_assignment prompts.
            await self.system1.cross_gate(self.review, ordered_batches, b.investigation, self.settings)
            focused.set()
        # Local work is capped at I - X, so X carved here is cross_assignment's; it reserves slots and awaits focus.
        budget = b.investigation.carve("committed:cross_assignment", limit=b.cross_calls)
        await streaming.run_concurrently(
            lambda: self._round(cross_ids, recorder, budget, b.cross_reserves, ready=focused),
            lambda: self._local(local_ids, recorder), focus)
        await self._run_recovery(recorder)

    def _recovery_groups(self) -> list[tuple[list[str], bool]]:
        r = self.review
        latest = {t: a for a in r.attempts.values() if a.attempt_id in r.closed_attempts
                  and a.kind in {"discovery", "follow_up"} for t in a.targets}
        cap_solo = {t for t, a in latest.items() if len(a.targets) == 1 and cap.capacity_stopped(r, a.attempt_id)}
        left = [t for t in r.undecided() if not (t in self._unsupplied and t in cap_solo)]
        sup = self.system1.order_batches(
            r.inputs.batches([t for t in left if t not in cap_solo], self.system1.import_graph), r)
        return [*((batch, True) for batch in sup),
                *(([t], False) for t in self.system1.order([t for t in left if t in cap_solo], r))]

    async def _run_recovery(self, recorder: EvidenceRecorder | None) -> None:
        b, inv, r, groups = self._budgets, self._budgets.investigation, self.review, self._recovery_groups()
        while groups and not self._refuse_if_spent("follow_up", inv, min_calls=MIN_WORK_CALLS):
            slots = cap.remaining_calls(inv) // MIN_WORK_CALLS
            wave, deferred = groups[:slots], groups[slots:]
            self._unsupplied.update(t for targets, supply in wave if not supply for t in targets)
            ids = r.plan("follow_up", [targets for targets, _ in wave])
            await self._round(ids, recorder, inv, b.cross_reserves, supplies=[supply for _, supply in wave])
            nxt = cap.follow_up_groups(r, self.system1, self._unsupplied, attempt_ids=ids)
            groups = [*nxt, *((rem, s) for t, s in deferred if (rem := [x for x in t if x not in r.decisions]))]

    async def _investigate_single(self) -> None:
        b, discovery = self._budgets, self.backends["discovery"]
        ordered = self.system1.order([t for batch in self.batches for t in batch], self.review)
        (aid,) = self.review.plan("discovery", [ordered])
        await self._slot_dispatch(self._gate.slot(discovery, priority=cap.SlotPriority.DISCOVERY),
                                  aid, DispatchSpec(b.local, b.local_reserves), on_enter=self._discovery_entered.set)
        resolved = self.review.attempts[self.review.resolve_attempt(aid)]
        fatal = resolved.binding.fatal_error if resolved.binding is not None else None
        if (fatal is not None and fatal.code == "native_capacity"
                and (left := [t for t in ordered if t not in self.review.decisions])):
            progressed = bool(
                self.review.chain_progress(resolved.attempt_id) or resolved.admitted_claims or len(left) < len(ordered))
            retry_aid = self.review.plan("follow_up" if progressed else "discovery", [left])[0]
            await self._slot_dispatch(self._gate.slot(discovery, priority=cap.SlotPriority.DISCOVERY),
                                      retry_aid, DispatchSpec(b.local, b.local_reserves, supply=False))

    def _new_challenge_pool(
        self, recorder: EvidenceRecorder | None, ledger: BudgetLedger, *,
        batches: Sequence[Sequence[str]] | None = None, final_mode: bool = False,
    ) -> streaming.StreamingChallengePump:
        ctx = streaming.PumpContext(
            self.review, batches or self.batches, self.system1, self.settings, self._gate,
            self.backends["challenge"], ledger, self.diff_by_file,
            lambda: self.system1.fast_available("challenge_fast", self.backends))
        return streaming.StreamingChallengePump(
            ctx, recorder, lambda slot, aid, spec, tok: self._dispatch_challenge(slot, aid, spec, tok, recorder),
            final_mode=final_mode, discovery_backend=self.backends["discovery"])

    async def _investigate_streaming(self, recorder: EvidenceRecorder | None) -> None:
        b = self._budgets
        if b.decompose:
            ordered = self.system1.order_batches(self.batches, self.review)
            await streaming.run_streaming_stage(
                self.review, self._new_challenge_pool(recorder, b.challenge, batches=ordered),
                partial(self._investigate_decomposed, ordered, recorder), final_ledger=b.ledger)
        else:
            await streaming.run_streaming_stage(
                self.review, self._new_challenge_pool(recorder, b.challenge),
                self._investigate_single, final_ledger=b.ledger)
        await self.system1.dedup_confirmed_claims(self.review, b.ledger)

    async def _investigate_and_challenge(self, recorder: EvidenceRecorder | None) -> None:
        if self.batches:
            await self._investigate_streaming(recorder)
        else:
            await self._challenge(recorder)
        if self.system1.routes:
            self.settings["system1_routing"] = dict(self.system1.routes)

    async def run(self, recorder: EvidenceRecorder | None) -> None:
        b, discovery = self._budgets, self.backends["discovery"]
        cap.emit_review_plan(recorder, b, self.batches, len(self.review.targets), self._gate.limit(discovery))
        try:
            await self.system1.prefetch(self.review, self.batches, decompose=b.decompose, ledger=b.local)
            enrichments = Enrichments(self.review, self.backends, self.settings, b.ledger, self.plan.system1_env,
                                      self.plan.requested, self.diff_by_file, self.system1.import_graph,
                                      slot=self._gate.slot, one_shot_backend=self._one_shot.get())
            concurrent = ("change_summary" in self.plan.requested and bool(self.batches)
                          and self._gate.can_share(discovery, enrichments.summary_backend))
            async with cap.concurrent_summary(self._gate, enrichments.summary_backend, self._discovery_entered,
                                              enrichments, recorder, enabled=concurrent) as summary:
                await self._investigate_and_challenge(recorder)
                await enrichments.run(summary=summary)
        except asyncio.CancelledError:
            if not any(e.stop is not None and e.stop.code == ReasonCode.INTERRUPTION for e in self.review.log):
                self.refuse("schedule", b.ledger.stop(ReasonCode.INTERRUPTION))
            raise
        finally:
            await self._one_shot.aclose()

    def _refuse_if_spent(self, kind: str, ledger: BudgetLedger, *, min_calls: int | None = None) -> bool:
        avail = None if min_calls is None else cap.remaining_calls(ledger)
        if (code := ledger.refusal_code(avail=avail, start_floor=min_calls or 1)) is None:
            return False
        self.refuse(kind, ledger.stop(code))
        return True

    async def _challenge(self, recorder: EvidenceRecorder | None) -> None:
        """Run the continuous challenge pool in final mode and deduplicate confirmed claims."""
        ledger = self._budgets.ledger
        if self.review.pending():
            await self._new_challenge_pool(recorder, ledger, final_mode=True).run()
        await self.system1.dedup_confirmed_claims(self.review, ledger)

    async def _local(self, attempt_ids: list[str], recorder: EvidenceRecorder | None) -> None:
        """Local discovery, then follow-ups of closed local work that progressed, on the local ledger."""
        local, reserves = self._budgets.local, self._budgets.local_reserves
        await self._round(attempt_ids, recorder, local, reserves)
        while groups := cap.follow_up_groups(self.review, self.system1, self._unsupplied):
            if self._refuse_if_spent("follow_up", local, min_calls=MIN_WORK_CALLS * len(groups)):
                return
            self._unsupplied.update(t for targets, supply in groups if not supply for t in targets)
            await self._round(self.review.plan("follow_up", [targets for targets, _ in groups]), recorder, local,
                              reserves, supplies=[supply for _, supply in groups])

    def refuse(self, kind: str, stop: StopRecord) -> None:
        record_stop(stop)
        self.review.host_stop(kind, stop)

    def _assign_round_tokens(self, attempt_ids: list[str], kind: str) -> None:
        if kind != "follow_up":
            token = secrets.token_hex(16)
            for attempt_id in attempt_ids:
                self.review.attempts[attempt_id].dispatch.framing_token = token

    async def _run_batch(self, attempt_ids: list[str], dispatches: list[DispatchSpec], kind: str, backend: Backend,
                         recorder: EvidenceRecorder | None) -> None:
        unsupported: list[UnsupportedHostedPolicy] = []
        async def slot(lease: cap.SlotLease, attempt_id: str, dispatch: DispatchSpec) -> None:
            queued = time.monotonic_ns()
            state = self.review.attempts[attempt_id].dispatch
            try:
                if not await self._slot_dispatch(lease, attempt_id, dispatch, recorder=recorder, on_enter=lambda:
                        setattr(state, "queue_wait_ns", time.monotonic_ns() - queued)):
                    lease.cancel()
            except UnsupportedHostedPolicy as exc:
                unsupported.append(exc)
        self._assign_round_tokens(attempt_ids, kind)
        with self._gate.reserve(backend, len(attempt_ids),
                                priority=_LANES.get(kind, cap.SlotPriority.DISCOVERY)) as leases:
            if kind == "discovery":
                self._discovery_entered.set()
            async with anyio.create_task_group() as group:
                for lease, attempt_id, dispatch in zip(leases, attempt_ids, dispatches, strict=True):
                    group.start_soon(slot, lease, attempt_id, dispatch)
        if unsupported:
            raise unsupported[0]

    async def _round(self, attempt_ids: list[str], recorder: EvidenceRecorder | None, parent: BudgetLedger,
        reserves: Reserves, *, supplies: Sequence[bool] | None = None, ready: anyio.Event | None = None) -> None:
        kind = self.review.attempts[attempt_ids[0]].kind
        backend = (self.backends.get(kind, self.backends["discovery"])
                   if kind == "cross_assignment" else self.backends["discovery"])
        flags = list(supplies) if supplies is not None else [True] * len(attempt_ids)
        if len(attempt_ids) == 1 and ready is None:  # alone, it needs no evidence fork or carved share
            slot = self._gate.slot(backend, priority=_LANES.get(kind, cap.SlotPriority.DISCOVERY))
            await self._slot_dispatch(slot, attempt_ids[0], DispatchSpec(parent, reserves, supply=flags[0]))
            return
        dispatches = [replace(spec, supply=flag, ready=ready) for spec, flag in zip(cap.plan_round(
            attempt_ids, kind, self._gate.limit(backend), recorder, parent, reserves), flags, strict=True)]
        try:
            await self._run_batch(attempt_ids, dispatches, kind, backend, recorder)
        finally:
            for dispatch in dispatches:
                if dispatch.budget is not None:
                    dispatch.budget.release()
