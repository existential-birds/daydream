"""Host-dispatched review work on one cumulative ledger of tool calls and wall clock."""
from __future__ import annotations

import asyncio
import secrets
import time
from dataclasses import replace
from functools import cached_property, partial
from typing import TYPE_CHECKING

import anyio

from daydream import agent, review_capacity as cap, review_oneshot as oneshot, review_streaming as streaming
from daydream.backends.pi_hosted import UnsupportedHostedPolicy
from daydream.committed_review_model import AttemptRecord, section
from daydream.committed_review_prompts import instruction_json
from daydream.config import REVIEWER_BATCHES_PER_ALLOWANCE
from daydream.evidence.lifecycle import finish_phase_for_stop, maybe_fork, phase_scope
from daydream.evidence.models import DaydreamPhase
from daydream.evidence.recorder import get_current_recorder
from daydream.observability.spans import record_stop
from daydream.review_budget import BudgetLedger, ReasonCode, StopRecord
from daydream.review_capacity import MIN_WORK_CALLS, DispatchSpec, Reserves, ReviewChange, ReviewPlan, Window
from daydream.review_dispatch_prompt import VIRTUAL_WORKSPACE_ROOT, compose_first_message, prepare_one_shot_attempt
from daydream.review_enrichments import Enrichments

if TYPE_CHECKING:
    from collections.abc import Callable, Sequence
    from contextlib import AbstractAsyncContextManager

    from daydream.backends import Backend
    from daydream.committed_review_model import Settings
    from daydream.evidence.recorder import EvidenceRecorder
    from daydream.review_admission import Attempt
    from daydream.review_engine import Review
    from daydream.review_result import JsonObject
    from daydream.review_system1_hooks import System1Hooks
    from daydream.system1_triage import CoupledBatchPair

FANOUT_CEILING, FINALIZATION_S = 10, cap.FINALIZATION_S
_LANES = {"cross_assignment": cap.SlotPriority.CROSS}
__all__ = ["FINALIZATION_S", "ReviewChange", "ReviewPlan", "Schedule", "Window"]


class Schedule:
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
        self._gate, self._discovery_entered = cap.CapacityGate(FANOUT_CEILING), anyio.Event()
        self._followed, self._unsupplied = set[str](), set[str]()
        self._queued, self._round_tokens, self._escalated_to = dict[str, int](), dict[str, str](), dict[str, str]()
        self._cached_blocks: dict[
            str, tuple[list[tuple[JsonObject, str]] | None, list[tuple[JsonObject, str]] | None]] = {}
        self._cross_pairs: tuple[CoupledBatchPair, ...] = ()
        self._cross_scopes: dict[str, tuple[str, ...]] = {}  # each concurrent attempt's share of the changed files
        self._one_shot = oneshot.OneShotPool(self.plan.prepared.one_shot, self.review, self.plan.system1_env)
    def _resolved(self, attempt_id: str) -> str:
        while attempt_id in self._escalated_to:
            attempt_id = self._escalated_to[attempt_id]
        return attempt_id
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

    def _abort_attempt(self, attempt_id: str, dispatch: DispatchSpec, code: ReasonCode) -> None:
        if any(isinstance(e, AttemptRecord) and e.attempt_id == attempt_id for e in self.review.log):
            return
        owned = dispatch.budget or dispatch.parent.carve(
            f"committed:{self.review.attempts[attempt_id].kind}", limit=dispatch.allocation)
        self._settle(attempt_id, owned, owned.stop(code), settled=False, cleaned=True)
        if dispatch.budget is None:
            owned.release()

    def _refuse_if_expired(self, attempt_id: str, dispatch: DispatchSpec,
                           on_skip: Callable[[], None] | None = None) -> bool:
        if (code := (dispatch.budget or dispatch.parent).refusal_code()) is None:
            return False
        self._abort_attempt(attempt_id, dispatch, code)
        if on_skip is not None:
            on_skip()
        return True

    async def _slot_dispatch(self, slot: AbstractAsyncContextManager[None], attempt_id: str, dispatch: DispatchSpec, *,
        recorder: EvidenceRecorder | None = None, on_enter: Callable[[], None] | None = None,
        on_skip: Callable[[], None] | None = None) -> bool:
        try:
            if self._refuse_if_expired(attempt_id, dispatch, on_skip=on_skip):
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
        self._round_tokens[attempt_id] = token
        try:
            await self._slot_dispatch(slot, attempt_id, dispatch, recorder=recorder, on_enter=lambda:
                self._queued.__setitem__(attempt_id, time.monotonic_ns() - queued))
        finally:
            self._round_tokens.pop(attempt_id, None)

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
        self._cross_scopes = {
            attempt_id: tuple(dict.fromkeys(self.review.targets[target].file for batch in share for target in batch))
            for attempt_id, share in zip(attempt_ids, shares, strict=True) if len(shares) > 1}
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
            nxt = cap.follow_up_groups(r, self.system1, self._followed, self._unsupplied, attempt_ids=ids)
            groups = [*nxt, *((rem, s) for t, s in deferred if (rem := [x for x in t if x not in r.decisions]))]

    async def _investigate_single(self) -> None:
        b, discovery = self._budgets, self.backends["discovery"]
        ordered = self.system1.order([t for batch in self.batches for t in batch], self.review)
        (aid,) = self.review.plan("discovery", [ordered])
        await self._slot_dispatch(self._gate.priority_slot(discovery, priority=cap.SlotPriority.DISCOVERY),
                                  aid, DispatchSpec(b.local, b.local_reserves), on_enter=self._discovery_entered.set)
        if (cap.capacity_stopped(self.review, self._resolved(aid))
                and (left := [t for t in ordered if t not in self.review.decisions])):
            await self._slot_dispatch(self._gate.priority_slot(discovery, priority=cap.SlotPriority.DISCOVERY),
                self.review.plan("discovery", [left])[0], DispatchSpec(b.local, b.local_reserves, supply=False))

    def _new_challenge_pool(
        self, recorder: EvidenceRecorder | None, ledger: BudgetLedger, *,
        batches: Sequence[Sequence[str]] | None = None, final_mode: bool = False,
    ) -> streaming.StreamingChallengePump:
        ctx = streaming.PumpContext(
            self.review, batches or self.batches, self.system1, self.settings, self._gate,
            self.backends["challenge"], ledger, self.diff_by_file, "challenge_fast" in self.backends,
            resolve=self._resolved)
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
        if self._budgets.decompose or sum(len(batch) for batch in self.batches) > 16:
            await self._investigate_streaming(recorder)
        else:
            if self.batches:
                await self._investigate_single()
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
                                      slot=self._gate.priority_slot, one_shot_backend=self._one_shot.get())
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
        while groups := cap.follow_up_groups(self.review, self.system1, self._followed, self._unsupplied):
            if self._refuse_if_spent("follow_up", local, min_calls=MIN_WORK_CALLS * len(groups)):
                return
            self._unsupplied.update(t for targets, supply in groups if not supply for t in targets)
            await self._round(self.review.plan("follow_up", [targets for targets, _ in groups]), recorder, local,
                              reserves, supplies=[supply for _, supply in groups])

    def refuse(self, kind: str, stop: StopRecord) -> None:
        record_stop(stop)
        self.review.host_stop(kind, stop)

    async def _run_batch(self, attempt_ids: list[str], dispatches: list[DispatchSpec], kind: str, backend: Backend,
                         recorder: EvidenceRecorder | None) -> None:
        unsupported: list[UnsupportedHostedPolicy] = []
        async def slot(batch: cap.PriorityBatch, attempt_id: str, dispatch: DispatchSpec) -> None:
            queued = time.monotonic_ns()
            try:
                await self._slot_dispatch(batch.slot(), attempt_id, dispatch, recorder=recorder, on_enter=lambda:
                    self._queued.__setitem__(attempt_id, time.monotonic_ns() - queued), on_skip=batch.skip)
            except UnsupportedHostedPolicy as exc:
                unsupported.append(exc)
        with (self._gate.priority_batch(backend, len(attempt_ids),
                                         priority=_LANES.get(kind, cap.SlotPriority.DISCOVERY)) as batch,
              cap.shared_round_tokens(self._round_tokens, kind, attempt_ids)):
            if kind == "discovery":
                self._discovery_entered.set()
            async with anyio.create_task_group() as group:
                for attempt_id, dispatch in zip(attempt_ids, dispatches, strict=True):
                    group.start_soon(slot, batch, attempt_id, dispatch)
        if unsupported:
            raise unsupported[0]

    async def _round(self, attempt_ids: list[str], recorder: EvidenceRecorder | None, parent: BudgetLedger,
        reserves: Reserves, *, supplies: Sequence[bool] | None = None, ready: anyio.Event | None = None) -> None:
        kind = self.review.attempts[attempt_ids[0]].kind
        backend = (self.backends.get(kind, self.backends["discovery"])
                   if kind == "cross_assignment" else self.backends["discovery"])
        flags = list(supplies) if supplies is not None else [True] * len(attempt_ids)
        if len(attempt_ids) == 1 and ready is None:  # alone, it needs no evidence fork or carved share
            slot = self._gate.priority_slot(backend, priority=_LANES.get(kind, cap.SlotPriority.DISCOVERY))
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

    @staticmethod
    def _is_incremental(attempt: Attempt, *, supply: bool) -> bool:
        return not supply or len(attempt.claims if attempt.kind == "challenge" else attempt.targets) > 16

    async def _try_one_shot(self, attempt: Attempt, dispatch: DispatchSpec) -> bool:
        if ((cfg := self.plan.prepared.one_shot) is None or not self._one_shot.allow_attempt(kind := attempt.kind)
                or self._is_incremental(attempt, supply=dispatch.supply)):
            return False
        token = self._round_tokens.get(aid := attempt.attempt_id) or secrets.token_hex(16)
        if ((msg := await prepare_one_shot_attempt(cfg, self.review, attempt, self.diff_by_file,
                supply=dispatch.supply, cached_blocks=self._cached_blocks, budget_preview=dispatch.preview_calls(),
                compose=lambda p, s: self._first_message(attempt, token, supply=dispatch.supply,
                    incremental=False, preinlined=p, supplied=s))) is None or not self._one_shot.allow_attempt(kind)):
            return False
        self._round_tokens.pop(aid, None)
        budget = dispatch.budget or dispatch.parent.carve(f"committed:{kind}", limit=dispatch.allocation)
        self._announce(attempt, "one_shot", budget, supply=dispatch.supply, assignment_id=dispatch.assignment_id)
        outcome = await oneshot.run_one_shot_attempt(cfg, self.review, attempt, instructions=msg[0], prompt=msg[1],
            budget=budget, reserves=dispatch.reserves, env=self.plan.system1_env, backend=self._one_shot.get(),
            recorded_system_prompt=self.plan.guidance.recorded_for(attempt.repository_rules), keep_ownership=True)
        if self._one_shot.record_attempt(self.settings, cfg, outcome, kind):
            cap.emit_schedule_event(get_current_recorder(), kind, "one_shot_circuit_open", {"kind": kind})
        cont_budget: BudgetLedger | None = None
        try:
            if (fallback_id := oneshot.plan_one_shot_fallback(self.review, attempt, outcome)) is not None:
                self._escalated_to[aid], self._round_tokens[fallback_id] = fallback_id, token
                self._followed.add(aid)
                cont_budget = budget.transfer(f"committed:{kind}")
                await self._dispatch_multi(fallback_id, replace(dispatch, allocation=None, budget=cont_budget))
        finally:
            self.review.close(aid)
            if cont_budget is not None:
                cont_budget.release()
            budget.release()
        return True

    def _multi_budget(self, attempt: Attempt, route: str, dispatch: DispatchSpec) -> BudgetLedger:
        if (budget := dispatch.budget) is not None:
            if route == "challenge_fast":
                budget.cap_remaining(
                    self.system1.fast_challenge_allocation(cap.remaining_calls(budget), MIN_WORK_CALLS))
            return budget
        base_alloc = cap.remaining_calls(dispatch.parent) if dispatch.allocation is None else dispatch.allocation
        limit = (self.system1.fast_challenge_allocation(base_alloc, MIN_WORK_CALLS)
                 if route == "challenge_fast" else dispatch.allocation)
        return dispatch.parent.carve(f"committed:{attempt.kind}", limit=limit)

    async def _dispatch_multi(self, attempt_id: str, dispatch: DispatchSpec) -> None:
        if self._refuse_if_expired(attempt_id, dispatch):
            return
        review, attempt = self.review, self.review.attempts[attempt_id]
        token = self._round_tokens.pop(attempt_id, None) or secrets.token_hex(16)
        preinlined, supplied = self._cached_blocks.pop(attempt_id, (None, None))
        route, backend = self.system1.route(attempt, self.backends)
        budget = self._multi_budget(attempt, route, dispatch)
        incremental = self._announce(attempt, route, budget, supply=dispatch.supply,
                                     assignment_id=dispatch.assignment_id)
        binding, schema = review.open(attempt_id, budget=budget, reserves=dispatch.reserves, incremental=incremental)
        binding.retry_context = lambda: (f"\n{token} Admitted by earlier attempts of this work: "
                                         f"{instruction_json(review.admitted(attempt_id))}\n")
        stop: StopRecord | None = None
        settled = False
        try:
            await anyio.to_thread.run_sync(review.check)
            instructions, prompt = await self._first_message(attempt, token, supply=dispatch.supply,
                incremental=incremental, backend=backend, preinlined=preinlined, supplied=supplied)
            phase = {"challenge": DaydreamPhase.CHALLENGE}.get(attempt.kind, DaydreamPhase.REVIEW)
            async with phase_scope(phase, stage=f"committed-{attempt.kind.replace('_', '-')}") as scope:
                stop = agent.stop_of(await agent.run_agent(backend, review.root, prompt, phase=phase,
                    output_schema=schema, read_only=True, persist_session=False, budget=budget,
                    review_system_instructions=instructions, review_stage_scope_id=attempt_id, host_tools=binding,
                    recorded_system_prompt=self.plan.guidance.recorded_for(attempt.repository_rules)))
                stop = stop or (None if binding.accepted else budget.stop(ReasonCode.MISSING_OUTPUT))
                settled = stop is None and binding.native_settled
                finish_phase_for_stop(scope, stop, ok=settled and binding.cleanup_complete)
        except asyncio.CancelledError:
            stop = budget.stopped or budget.stop(ReasonCode.INTERRUPTION)
            raise
        except Exception as exc:
            stop = budget.stopped or budget.fail(exc)
            if isinstance(exc, UnsupportedHostedPolicy):
                raise
        finally:
            self._settle(attempt_id, budget, stop, settled=settled, cleaned=binding.cleanup_complete, route=route)
            budget.release()

    def _announce(self, attempt: Attempt, route: str, budget: BudgetLedger, *, supply: bool,
                  assignment_id: str | None = None) -> bool:
        """Emit the dispatch event; review_admit is exposed when one batch may not hold the work, or without supply."""
        incremental, recorder = self._is_incremental(attempt, supply=supply), get_current_recorder()
        if recorder is not None:
            # Host callbacks run outside the attempt's task context, so they read this captured recorder.
            attempt.origin = lambda: (recorder.trajectory_id, recorder.active_invocation_id)
        cap.emit_schedule_event(recorder, attempt.kind, "work_dispatch", {
            "attempt_id": attempt.attempt_id, "kind": attempt.kind, "route": route,
            "trajectory_id": None if recorder is None else recorder.trajectory_id, "allocation": budget.limit,
            "wall_remaining_s": cap.round_seconds(budget.remaining_s()),
            "queue_wait_ns": self._queued.pop(attempt.attempt_id, 0), "incremental_admission": incremental,
            **({} if assignment_id is None else {"assignment_id": assignment_id})})
        return incremental

    def _settle(self, attempt_id: str, budget: BudgetLedger, stop: StopRecord | None, *, settled: bool,
                cleaned: bool, route: str | None = None) -> None:
        # Close authority before recording; unsettled or uncleaned native work is a backend failure.
        self.review.close(attempt_id)
        if stop is None and not (settled and cleaned):
            stop = budget.stop(ReasonCode.BACKEND_FAILURE)
        self.review.finish(attempt_id, stop, settled=settled, allocation=budget.limit,
                           route=route if self.system1.routed else None)

    async def _first_message(self, attempt: Attempt, token: str, *, supply: bool, incremental: bool,  # noqa: PLR0913
        backend: Backend | None = None, preinlined: Sequence[tuple[JsonObject, str]] | None = None,
        supplied: Sequence[tuple[JsonObject, str]] | None = None) -> tuple[str, str]:
        captured_root = VIRTUAL_WORKSPACE_ROOT if backend is None or backend.capabilities.captured_source_reads else "."
        return await compose_first_message(self.review, self.settings, self.system1, attempt, token,
            self.diff_by_file, supply=supply, incremental=incremental, one_shot=backend is None,
            precompiled=self.plan.prepared.precompiled, operator=self.plan.guidance.operator,
            preinlined=preinlined, supplied=supplied, captured_root=captured_root,
            cross_pairs=self._cross_pairs, cross_scope=self._cross_scopes.get(attempt.attempt_id, ()))
