"""Host-dispatched review work on one cumulative ledger of tool calls and wall clock.

Later required work (cross-assignment, challenge, finalization) is protected by carving earlier
phases below it: investigation holds half the calls until half the window, and its local ledger
leaves the cross-assignment floor. Parallel discovery and follow-up rounds share the local surplus
while protecting each sibling's minimum starts and final submission; single dispatches,
cross-assignment and challenge keep fixed child ledgers. Unspent capacity carries forward and
denied starts are never charged.
"""
from __future__ import annotations

import asyncio
import secrets
import time
from contextlib import contextmanager
from dataclasses import replace
from functools import cached_property
from typing import TYPE_CHECKING

import anyio

from daydream import agent, review_capacity as cap, review_oneshot as oneshot
from daydream.backends.pi_hosted import UnsupportedHostedPolicy
from daydream.committed_review_model import AttemptRecord, section
from daydream.committed_review_prompts import instruction_json
from daydream.config import REVIEWER_BATCHES_PER_ALLOWANCE
from daydream.evidence.lifecycle import maybe_fork, phase_scope
from daydream.evidence.models import DaydreamPhase
from daydream.evidence.recorder import get_current_recorder
from daydream.json_utils import canonical_json
from daydream.observability.spans import record_stop
from daydream.review_budget import BudgetLedger, ReasonCode, StopRecord
from daydream.review_capacity import MIN_WORK_CALLS, DispatchSpec, Reserves, ReviewChange, ReviewPlan, Window
from daydream.review_dispatch_prompt import VIRTUAL_WORKSPACE_ROOT, compose_first_message
from daydream.review_engine import LARGEST_TOOL_RESULT_BYTES, Review
from daydream.review_enrichments import Enrichments

if TYPE_CHECKING:
    from collections.abc import Callable, Iterator, Sequence
    from contextlib import AbstractAsyncContextManager

    from daydream.backends import Backend
    from daydream.backends.openai_compat import OneShotHttpBackend
    from daydream.committed_review_model import Settings
    from daydream.evidence.recorder import EvidenceRecorder
    from daydream.review_admission import Attempt
    from daydream.review_result import JsonObject
    from daydream.review_system1_hooks import System1Hooks

FANOUT_CEILING = 10
FINALIZATION_S = cap.FINALIZATION_S
__all__ = ["FINALIZATION_S", "ReviewChange", "ReviewPlan", "Schedule", "Window"]


class Schedule:
    """Plans and dispatches every attempt of one review on the ledgers the module docstring describes."""

    def __init__(self, review: Review, backends: dict[str, Backend], settings: Settings, plan: ReviewPlan,
                 system1: System1Hooks, window: Window) -> None:
        self.review, self.backends, self.settings, self.plan, self.system1 = review, backends, settings, plan, system1
        self.batches = window.batches
        self._budgets = cap.ScheduleBudgets.carve(
            started=window.started, deadline=window.deadline, tool_calls=window.tool_calls,
            batch_count=len(self.batches))
        section(settings, "limits").update(self._budgets.limits_section)
        self.planned_assignments = len(self.batches) if self._budgets.decompose else min(len(self.batches), 1)
        settings["assignment_policy"] = {
            "name": "broad", "decomposed": self._budgets.decompose, "planned_assignments": self.planned_assignments,
            "cross_assignment": "required" if self._budgets.decompose else "not_applicable"}
        self._gate, self._discovery_entered = cap.CapacityGate(FANOUT_CEILING), anyio.Event()
        self._followed: set[str] = set()
        self._queued, self._round_tokens, self._escalated_to = dict[str, int](), dict[str, str](), dict[str, str]()
        self._preinlined: dict[str, list[tuple[JsonObject, str]]] = {}
        self._one_shot_backend: OneShotHttpBackend | None = None

    def _shared_one_shot_backend(self) -> OneShotHttpBackend | None:
        if (cfg := self.plan.prepared.one_shot) is not None and self._one_shot_backend is None:
            self._one_shot_backend = oneshot.create_one_shot_backend(cfg, self.review, env=self.plan.system1_env)
        return self._one_shot_backend

    def _resolved(self, attempt_id: str) -> str:
        while attempt_id in self._escalated_to:
            attempt_id = self._escalated_to[attempt_id]
        return attempt_id

    @cached_property
    def diff_by_file(self) -> dict[str, str]:
        by_file: dict[str, str] = {}
        for target in self.review.inputs.targets:
            by_file[target.file] = by_file.get(target.file, "") + self.review.inputs.diffs[target.target_id]
        return by_file

    async def _slot_dispatch(
        self, slot: AbstractAsyncContextManager[None], attempt_id: str, dispatch: DispatchSpec, *,
        recorder: EvidenceRecorder | None = None, on_enter: Callable[[], None] | None = None,
    ) -> None:
        try:
            async with slot, maybe_fork(recorder, f"committed-{attempt_id}"):
                if on_enter is not None:
                    on_enter()
                if not await self._try_one_shot(self.review.attempts[attempt_id], dispatch):
                    await self._dispatch_multi(attempt_id, dispatch)
        except asyncio.CancelledError:
            if not any(isinstance(e, AttemptRecord) and e.attempt_id == attempt_id for e in self.review.log):
                stop_ledger = dispatch.budget or dispatch.parent
                self.review.close(attempt_id)
                self.review.finish(attempt_id, stop_ledger.stop(ReasonCode.INTERRUPTION), settled=False,
                                   allocation=None if dispatch.budget is not None else dispatch.allocation)
            raise
        finally:
            if dispatch.budget is not None:
                dispatch.budget.release()

    async def _investigate_and_challenge(self, recorder: EvidenceRecorder | None) -> None:
        b = self._budgets
        if b.decompose:
            ordered_batches = self.system1.order_batches(self.batches, self.review)
            await self._local(self.review.plan("discovery", ordered_batches), recorder)
            if not await self.system1.cross_gate(self.review, ordered_batches, b.investigation, self.settings):
                (attempt_id,) = self.review.plan("cross_assignment", [self.review.undecided()])
                cross_backend = self.backends.get("cross_assignment", self.backends["discovery"])
                await self._slot_dispatch(self._gate.priority_slot(cross_backend), attempt_id,
                                          DispatchSpec(b.investigation, b.cross_reserves))
        elif self.batches:
            ordered = self.system1.order([t for batch in self.batches for t in batch], self.review)
            (attempt_id,) = self.review.plan("discovery", [ordered])
            discovery = self.backends["discovery"]
            await self._slot_dispatch(self._gate.priority_slot(discovery), attempt_id,
                                      DispatchSpec(b.local, b.local_reserves), on_enter=self._discovery_entered.set)
            if (self._capacity_stopped(self._resolved(attempt_id))
                    and (undecided := [t for t in ordered if t not in self.review.decisions])):
                # Supplied targets cannot fit the native model: once more without them, to navigate.
                (attempt_id,) = self.review.plan("discovery", [undecided])
                await self._slot_dispatch(self._gate.priority_slot(discovery), attempt_id,
                                          DispatchSpec(b.local, b.local_reserves, supply=False))
        await self._challenge(recorder)
        if self.system1.routes:
            self.settings["system1_routing"] = dict(self.system1.routes)

    async def run(self, recorder: EvidenceRecorder | None) -> None:
        b, discovery = self._budgets, self.backends["discovery"]
        cap.emit_schedule_event(recorder, "discovery", "review_plan", {
            "decomposed": b.decompose, "batch_count": len(self.batches), "total_targets": len(self.review.targets),
            "concurrency_limit": self._gate.limit(discovery),
            "budgets": {"investigation_s": round(b.span, 3), "finalization_s": FINALIZATION_S,
                        "tool_calls": b.ledger.limit, "local_calls": b.local.limit,
                        "cross_calls": b.cross_calls if b.decompose else 0},
            "work_items": [{"batch_index": i, "target_count": len(b_targets), "targets": list(b_targets)}
                           for i, b_targets in enumerate(self.batches)]})
        try:
            await self.system1.prefetch(self.review, self.batches, decompose=b.decompose, ledger=b.local)
            enrichments = Enrichments(self.review, self.backends, self.settings, b.ledger, self.plan.system1_env,
                                      self.plan.requested, self.diff_by_file, self.system1.import_graph,
                                      slot=self._gate.priority_slot)
            concurrent = ("change_summary" in self.plan.requested and bool(self.batches)
                          and self._gate.can_share(discovery, enrichments.summary_backend))
            async with cap.concurrent_summary(self._gate, enrichments.summary_backend, self._discovery_entered,
                                              enrichments, recorder, enabled=concurrent) as summary:
                await self._investigate_and_challenge(recorder)
                await enrichments.run(summary=summary)
        except asyncio.CancelledError:
            if not any(entry.stop is not None and entry.stop.code == ReasonCode.INTERRUPTION
                       for entry in self.review.log):
                self.refuse("schedule", b.ledger.stop(ReasonCode.INTERRUPTION))
            raise
        finally:
            if self._one_shot_backend is not None:
                with anyio.CancelScope(shield=True):
                    await self._one_shot_backend.cancel()

    async def _challenge(self, recorder: EvidenceRecorder | None) -> None:
        """Challenge pending revisions; re-dispatch only for new revisions, after progress, or once after a stop."""
        review, ledger = self.review, self._budgets.ledger
        attempted, last, retried = set[tuple[str, int]](), list[str](), False
        if review.pending():
            await self.system1.challenge_triage(review, self.diff_by_file, ledger, self.settings)
        while (pending := {(claim.uid, claim.revision) for claim in review.pending()}) and not self._spent():
            fresh = not pending <= attempted
            progressed = any(review.attempts[self._resolved(a)].progress for a in last)
            if not (fresh or progressed or (not retried and any(
                    review.stopped(self._resolved(a)) is not None for a in last))):
                return
            retried, attempted = not fresh and not progressed, attempted | pending
            last = review.plan("challenge", claims=self._challenge_groups())
            await self._round(last, recorder, ledger, {"finalization_s": FINALIZATION_S})

    def _spent(self) -> bool:
        """Refuse a challenge round, as a host stop, once the review's calls or time are spent."""
        ledger = self._budgets.ledger
        if (exhausted := cap.remaining_calls(ledger) < 1) or ledger.expired():
            self.refuse("challenge", ledger.stop(ReasonCode.HOST_TOOL_BUDGET_EXHAUSTION if exhausted
                                                 else ReasonCode.HOST_WALL_BUDGET_EXHAUSTION))
            return True
        return False

    def _challenge_groups(self) -> list[dict[str, int]]:
        """System 1's groups, else one challenge per allowance of batches split where it outgrows a tool result."""
        allowance = {self.review.targets[t].file: index // REVIEWER_BATCHES_PER_ALLOWANCE
                     for index, batch in reversed(list(enumerate(self.batches))) for t in batch}
        available = {c.uid: c for c in self.review.pending() if f"{c.uid}@{c.revision}" not in self.review.owners}
        allowances = {uid: allowance.get(c.payload.file, 0) for uid, c in available.items()}
        sizes = {c.uid: len(canonical_json(c.model_dump(mode="json")).encode()) + 1 for c in self.review.pending()}
        groups = self.system1.challenge_groups(allowances, sizes, has_fast="challenge_fast" in self.backends,
                                               available={uid: c.revision for uid, c in available.items()},
                                               max_bytes=LARGEST_TOOL_RESULT_BYTES)
        if groups:
            return groups
        chunks, used = dict[int, list[dict[str, int]]](), dict[int, int]()
        for uid, group in allowances.items():
            if group not in chunks or used[group] + sizes[uid] > LARGEST_TOOL_RESULT_BYTES:
                chunks.setdefault(group, []).append({})
                used[group] = 1
            chunks[group][-1][uid] = available[uid].revision
            used[group] += sizes[uid]
        return [chunk for group in chunks.values() for chunk in group]

    async def _local(self, attempt_ids: list[str], recorder: EvidenceRecorder | None) -> None:
        """Local discovery, then follow-ups of closed local work that progressed, on the local ledger."""
        local, reserves = self._budgets.local, self._budgets.local_reserves
        await self._round(attempt_ids, recorder, local, reserves)
        while groups := self._follow_ups():
            code = (ReasonCode.HOST_WALL_BUDGET_EXHAUSTION if local.expired() else
                    ReasonCode.HOST_TOOL_BUDGET_EXHAUSTION if cap.remaining_calls(local) < MIN_WORK_CALLS * len(groups)
                    else None)
            if code is not None:
                self.refuse("follow_up", local.stop(code))
                return
            await self._round(self.review.plan("follow_up", groups), recorder, local, reserves)

    def _follow_ups(self) -> list[list[str]]:
        groups: list[list[str]] = []
        for attempt in list(self.review.attempts.values()):
            if attempt.kind not in {"discovery", "follow_up"} or attempt.attempt_id in self._followed:
                continue
            self._followed.add(attempt.attempt_id)
            left = [t for t in attempt.targets if t not in self.review.decisions and t not in self.review.owners]
            if self._capacity_stopped(attempt.attempt_id) and len(left) > 1:
                groups.extend([left[:len(left) // 2], left[len(left) // 2:]])
            elif left and attempt.progress:
                groups.append(self.system1.order(left, self.review))
        return groups

    def _capacity_stopped(self, attempt_id: str) -> bool:
        attempt = self.review.attempts[attempt_id]
        fatal = attempt.binding.fatal_error if attempt.binding is not None else None
        return fatal is not None and fatal.code == "native_capacity" and not attempt.progress

    def refuse(self, kind: str, stop: StopRecord) -> None:
        record_stop(stop)
        self.review.host_stop(kind, stop)

    @contextmanager
    def _shared_round_tokens(self, kind: str, attempt_ids: Sequence[str]) -> Iterator[None]:
        if kind not in {"discovery", "challenge"}:
            yield
            return
        self._round_tokens.update(dict.fromkeys(attempt_ids, secrets.token_hex(16)))
        try:
            yield
        finally:
            for attempt_id in attempt_ids:
                self._round_tokens.pop(attempt_id, None)

    async def _run_batch(
        self, attempt_ids: list[str], dispatches: list[DispatchSpec], kind: str, backend: Backend,
        recorder: EvidenceRecorder | None,
    ) -> None:
        unsupported: list[UnsupportedHostedPolicy] = []

        async def slot(batch: cap.PriorityBatch, attempt_id: str, dispatch: DispatchSpec) -> None:
            queued = time.monotonic_ns()
            try:
                await self._slot_dispatch(
                    batch.slot(), attempt_id, dispatch, recorder=recorder,
                    on_enter=lambda: self._queued.__setitem__(attempt_id, time.monotonic_ns() - queued))
            except UnsupportedHostedPolicy as exc:
                unsupported.append(exc)

        with (self._gate.priority_batch(backend, len(attempt_ids)) as batch,
              self._shared_round_tokens(kind, attempt_ids)):
            if kind == "discovery":
                self._discovery_entered.set()
            async with anyio.create_task_group() as group:
                for attempt_id, dispatch in zip(attempt_ids, dispatches, strict=True):
                    group.start_soon(slot, batch, attempt_id, dispatch)
        if unsupported:
            raise unsupported[0]

    async def _round(self, attempt_ids: list[str], recorder: EvidenceRecorder | None, parent: BudgetLedger,
                     reserves: Reserves) -> None:
        kind = self.review.attempts[attempt_ids[0]].kind
        backend = self.backends["challenge" if kind == "challenge" else "discovery"]
        if len(attempt_ids) == 1:
            await self._slot_dispatch(self._gate.priority_slot(backend), attempt_ids[0], DispatchSpec(parent, reserves))
            return
        dispatches = self._plan_round(attempt_ids, kind, backend, recorder, parent, reserves)
        try:
            await self._run_batch(attempt_ids, dispatches, kind, backend, recorder)
        finally:
            for dispatch in dispatches:
                if dispatch.budget is not None:
                    dispatch.budget.release()

    def _plan_round(
        self, attempt_ids: list[str], kind: str, backend: Backend, recorder: EvidenceRecorder | None,
        parent: BudgetLedger, reserves: Reserves,
    ) -> list[DispatchSpec]:
        base_event: JsonObject = {
            "kind": kind, "attempt_ids": list(attempt_ids), "concurrency_limit": self._gate.limit(backend),
            "wall_remaining_s": cap.round_seconds(parent.remaining_s()),
        }
        if kind == "challenge":
            allocations = cap.split_calls(cap.remaining_calls(parent), len(attempt_ids))
            cap.emit_schedule_event(recorder, kind, "work_round", {**base_event, "allocations": list(allocations)})
            return [DispatchSpec(parent, reserves, allocation=alloc) for alloc in allocations]
        shared_calls = cap.remaining_calls(parent)
        pool = parent.carve_pool(f"committed:{kind}", len(attempt_ids), minimum=MIN_WORK_CALLS)
        assert pool is not None
        cap.emit_schedule_event(recorder, kind, "work_round", {
            **base_event, "allocations": [], "shared_calls": shared_calls, "minimum_per_assignment": MIN_WORK_CALLS})
        return [DispatchSpec(parent, reserves, budget=budget, assignment_id=attempt_id)
                for attempt_id, budget in zip(attempt_ids, pool, strict=True)]

    @staticmethod
    def _is_incremental(attempt: Attempt, *, supply: bool) -> bool:
        return not supply or len(attempt.claims if attempt.kind == "challenge" else attempt.targets) > 16

    async def _try_one_shot(self, attempt: Attempt, dispatch: DispatchSpec) -> bool:
        cfg, review = self.plan.prepared.one_shot, self.review
        if (cfg is None or self._is_incremental(attempt, supply=dispatch.supply)
                or attempt.kind not in {"discovery", "challenge"}
                or (attempt.kind == "challenge" and not (cfg.challenge and attempt.claims))):
            return False
        preinlined, has_omitted = await oneshot.preinlined_for_attempt(review, attempt, self.diff_by_file)
        if not oneshot.is_one_shot_eligible(cfg, attempt, review, supply=dispatch.supply, incremental=False,
                                            has_omitted_claims=has_omitted):
            if preinlined is not None:
                self._preinlined[attempt.attempt_id] = preinlined
            return False
        budget = dispatch.budget or dispatch.parent.carve(f"committed:{attempt.kind}", limit=dispatch.allocation)
        self._announce(attempt, "one_shot", budget, supply=dispatch.supply, assignment_id=dispatch.assignment_id)
        token = self._round_tokens.pop(attempt.attempt_id, None) or secrets.token_hex(16)
        instructions, prompt = await self._first_message(
            attempt, token, supply=dispatch.supply, incremental=False, preinlined=preinlined)
        outcome = await oneshot.run_one_shot_attempt(
            cfg, review, attempt, instructions=instructions, prompt=prompt, budget=budget, reserves=dispatch.reserves,
            recorded_system_prompt=self._recorded(attempt), env=self.plan.system1_env, keep_ownership=True,
            backend=self._shared_one_shot_backend())
        oneshot.record_one_shot_settings(self.settings, cfg, outcome, attempt.kind)
        cont_budget: BudgetLedger | None = None
        try:
            if (fallback_id := oneshot.plan_one_shot_fallback(review, attempt, outcome)) is not None:
                self._escalated_to[attempt.attempt_id] = fallback_id
                self._followed.add(attempt.attempt_id)
                self._round_tokens[fallback_id] = token
                cont_budget = budget.transfer(f"committed:{attempt.kind}")
                cont = replace(dispatch, allocation=None, budget=cont_budget)
                await self._dispatch_multi(fallback_id, cont)
        finally:
            review.close(attempt.attempt_id)
            if cont_budget is not None:
                cont_budget.release()
            budget.release()
        return True

    def _multi_budget(self, attempt: Attempt, route: str, dispatch: DispatchSpec) -> BudgetLedger:
        if (budget := dispatch.budget) is not None:
            if route == "challenge_fast":
                budget.cap_remaining(self.system1.fast_challenge_allocation(cap.remaining_calls(budget),
                                                                            MIN_WORK_CALLS))
            return budget
        base_alloc = cap.remaining_calls(dispatch.parent) if dispatch.allocation is None else dispatch.allocation
        limit = (self.system1.fast_challenge_allocation(base_alloc, MIN_WORK_CALLS)
                 if route == "challenge_fast" else dispatch.allocation)
        return dispatch.parent.carve(f"committed:{attempt.kind}", limit=limit)

    async def _dispatch_multi(self, attempt_id: str, dispatch: DispatchSpec) -> None:
        review, attempt = self.review, self.review.attempts[attempt_id]
        token = self._round_tokens.pop(attempt_id, None) or secrets.token_hex(16)
        preinlined = self._preinlined.pop(attempt_id, None)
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
            instructions, prompt = await self._first_message(
                attempt, token, supply=dispatch.supply, incremental=incremental, backend=backend, preinlined=preinlined)
            phase = DaydreamPhase.CHALLENGE if attempt.kind == "challenge" else DaydreamPhase.REVIEW
            async with phase_scope(phase, stage=f"committed-{attempt.kind.replace('_', '-')}"):
                stop = agent.stop_of(await agent.run_agent(
                    backend, review.root, prompt, phase=phase, output_schema=schema, read_only=True,
                    persist_session=False, budget=budget, review_system_instructions=instructions,
                    review_stage_scope_id=attempt_id, host_tools=binding,
                    recorded_system_prompt=self._recorded(attempt)))
            settled = stop is None and binding.native_settled
            stop = stop or (None if binding.accepted else budget.stop(ReasonCode.MISSING_OUTPUT))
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

    def _recorded(self, attempt: Attempt) -> Callable[[str], str] | None:
        return self.plan.guidance.recorded_for(attempt.repository_rules)

    def _announce(self, attempt: Attempt, route: str, budget: BudgetLedger, *, supply: bool,
                  assignment_id: str | None = None) -> bool:
        """Emit the dispatch event; review_admit is exposed when one batch may not hold the work, or without supply."""
        incremental, recorder = self._is_incremental(attempt, supply=supply), get_current_recorder()
        if recorder is not None:
            # Host callbacks run outside the attempt's task context, so they read this captured recorder.
            attempt.origin = lambda: (recorder.trajectory_id, recorder.active_invocation_id)
        metadata: JsonObject = {
            "attempt_id": attempt.attempt_id, "kind": attempt.kind, "route": route,
            "trajectory_id": None if recorder is None else recorder.trajectory_id, "allocation": budget.limit,
            "wall_remaining_s": cap.round_seconds(budget.remaining_s()),
            "queue_wait_ns": self._queued.pop(attempt.attempt_id, 0), "incremental_admission": incremental,
            **({} if assignment_id is None else {"assignment_id": assignment_id}),
        }
        cap.emit_schedule_event(recorder, attempt.kind, "work_dispatch", metadata)
        return incremental

    def _settle(self, attempt_id: str, budget: BudgetLedger, stop: StopRecord | None, *, settled: bool,
                cleaned: bool, route: str) -> None:
        # Close authority before recording; unsettled or uncleaned native work is a backend failure.
        self.review.close(attempt_id)
        if stop is None and not (settled and cleaned):
            stop = budget.stop(ReasonCode.BACKEND_FAILURE)
        self.review.finish(attempt_id, stop, settled=settled, allocation=budget.limit,
                           route=route if self.system1.routed else None)

    async def _first_message(self, attempt: Attempt, token: str, *, supply: bool, incremental: bool,
                             backend: Backend | None = None,
                             preinlined: Sequence[tuple[JsonObject, str]] | None = None) -> tuple[str, str]:
        captured_root = VIRTUAL_WORKSPACE_ROOT if backend is None or backend.capabilities.captured_source_reads else "."
        return await compose_first_message(
            self.review, self.settings, self.system1, attempt, token, self.diff_by_file, supply=supply,
            incremental=incremental, one_shot=backend is None, precompiled=self.plan.prepared.precompiled,
            operator=self.plan.guidance.operator, preinlined=preinlined, captured_root=captured_root)
