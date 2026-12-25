"""Single-attempt dispatch, one-shot/fast-tier escalation, and settlement for ``Schedule``."""
from __future__ import annotations

import asyncio
import secrets
from dataclasses import replace
from typing import TYPE_CHECKING

import anyio

from daydream import agent, review_capacity as cap, review_oneshot as oneshot
from daydream.backends.pi_hosted import UnsupportedHostedPolicy
from daydream.committed_review_model import INVESTIGATION_KINDS, AttemptRecord
from daydream.committed_review_prompts import instruction_json
from daydream.evidence.lifecycle import finish_phase_for_stop, phase_scope
from daydream.evidence.models import DaydreamPhase
from daydream.evidence.recorder import get_current_recorder
from daydream.host_tools import UnsubmittedTurn
from daydream.redaction import redact_value
from daydream.review_budget import BudgetLedger, ReasonCode, StopRecord
from daydream.review_capacity import MIN_WORK_CALLS, DispatchSpec, ReviewPlan
from daydream.review_dispatch_prompt import VIRTUAL_WORKSPACE_ROOT, compose_first_message, prepare_one_shot_attempt
from daydream.review_system1_hooks import FAST_MISSING_OUTPUT_THRESHOLD

if TYPE_CHECKING:
    from collections.abc import Callable, Sequence

    from daydream.backends import Backend
    from daydream.committed_review_model import Settings
    from daydream.review_admission import Attempt
    from daydream.review_engine import Review
    from daydream.review_result import JsonObject
    from daydream.review_system1_hooks import System1Hooks
    from daydream.system1_triage import CoupledBatchPair


def _record_fast_breaker(system1: System1Hooks, attempt: Attempt, route: str, backend: Backend) -> None:
    if system1.record_fast_missing_output(route, backend):
        cap.emit_schedule_event(get_current_recorder(), attempt.kind, "fast_route_disabled", {
            "route": route, "backend_type": type(backend).__name__,
            "model": redact_value(backend.model), "threshold": FAST_MISSING_OUTPUT_THRESHOLD})


def failover_fast_attempt(
    review: Review, attempt: Attempt, route: str, refund_point: int, orig_limit: tuple[int | None, BudgetLedger],
    exc: Exception,
) -> tuple[StopRecord | None, str | None]:
    """Refund and close a failed fast-tier turn, returning ``(None, cont_id_or_empty)`` or ``(stop, None)``."""
    binding = attempt.bound()
    budget = binding.budget
    if not route.endswith("_fast") or binding.possibly_accepted or binding.fatal_error is not None:
        return budget.stopped or budget.fail(exc), None
    if budget.expired():
        return budget.stop(ReasonCode.HOST_WALL_BUDGET_EXHAUSTION), None
    binding.close_authority()
    budget.refund(refund_point)
    review.finish(attempt.attempt_id, None, settled=False, allocation=budget.limit, route=f"{route}_escalated")
    rem_targets, rem_claims = oneshot.remaining_work(review, attempt)
    if not rem_targets and not rem_claims:
        review.close(attempt.attempt_id)
        return None, ""
    with budget.reserve.lock:
        budget.limit, budget.limit_owner = orig_limit
        budget._sync_reserved()  # noqa: SLF001 -- restore pooled reserve under lock before transfer
    return None, review.continue_attempt(attempt.attempt_id, targets=rem_targets, claims=rem_claims)


class AttemptDispatch:
    """Mixin implementing single-attempt dispatch, escalation, and settlement for ``Schedule``."""

    if TYPE_CHECKING:
        review: Review
        backends: dict[str, Backend]
        settings: Settings
        plan: ReviewPlan
        system1: System1Hooks
        _followed: set[str]
        _queued: dict[str, int]
        _round_tokens: dict[str, str]
        _escalated_to: dict[str, str]
        _cached_blocks: dict[
            str, tuple[list[tuple[JsonObject, str]] | None, list[tuple[JsonObject, str]] | None]]
        _cross_pairs: tuple[CoupledBatchPair, ...]
        _cross_scopes: dict[str, tuple[str, ...]]
        _one_shot: oneshot.OneShotPool

        @property
        def diff_by_file(self) -> dict[str, str]: ...

    @staticmethod
    def _requires_batching(attempt: Attempt, *, supply: bool) -> bool:
        return not supply or len(attempt.claims if attempt.kind == "challenge" else attempt.targets) > 16

    @staticmethod
    def _is_incremental(attempt: Attempt, *, supply: bool) -> bool:
        return attempt.kind in INVESTIGATION_KINDS or AttemptDispatch._requires_batching(attempt, supply=supply)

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

    async def _try_one_shot(self, attempt: Attempt, dispatch: DispatchSpec) -> bool:
        if ((cfg := self.plan.prepared.one_shot) is None or not self._one_shot.allow_attempt(kind := attempt.kind)
                or self._requires_batching(attempt, supply=dispatch.supply)):
            return False
        token = self._round_tokens.get(aid := attempt.attempt_id) or secrets.token_hex(16)
        if ((msg := await prepare_one_shot_attempt(cfg, self.review, attempt, self.diff_by_file,
                supply=dispatch.supply, cached_blocks=self._cached_blocks, budget_preview=dispatch.preview_calls(),
                compose=lambda p, s: self._first_message(attempt, token, supply=dispatch.supply,
                    incremental=False, preinlined=p, supplied=s))) is None or not self._one_shot.allow_attempt(kind)):
            return False
        self._round_tokens.pop(aid, None)
        budget = dispatch.budget or dispatch.parent.carve(f"committed:{kind}", limit=dispatch.allocation)
        self._announce(attempt, "one_shot", budget, incremental=False, assignment_id=dispatch.assignment_id)
        outcome = await oneshot.run_one_shot_attempt(cfg, self.review, attempt, instructions=msg[0], prompt=msg[1],
            budget=budget, reserves=dispatch.reserves, env=self.plan.system1_env, backend=self._one_shot.get(),
            recorded_system_prompt=self.plan.guidance.recorded_for(attempt.repository_rules), keep_ownership=True)
        if self._one_shot.record_attempt(self.settings, cfg, outcome, kind):
            cap.emit_schedule_event(get_current_recorder(), kind, "one_shot_circuit_open", {"kind": kind})
        try:
            if (fallback_id := oneshot.plan_one_shot_fallback(self.review, attempt, outcome)) is not None:
                await self._continue_multi(attempt, fallback_id, token, replace(dispatch, budget=budget))
        finally:
            self.review.close(aid)
            budget.release()
        return True

    async def _continue_multi(self, attempt: Attempt, fallback_id: str, token: str, dispatch: DispatchSpec, *,
                              allow_fast: bool = True) -> None:
        assert dispatch.budget is not None
        self._escalated_to[attempt.attempt_id], self._round_tokens[fallback_id] = fallback_id, token
        self._followed.add(attempt.attempt_id)
        cont_budget = dispatch.budget.transfer(f"committed:{attempt.kind}")
        try:
            await self._dispatch_multi(fallback_id, replace(dispatch, allocation=None, budget=cont_budget),
                                       allow_fast=allow_fast)
        finally:
            cont_budget.release()

    async def _invoke_multi(self, attempt: Attempt, dispatch: DispatchSpec, route: str,
                            token: str) -> tuple[StopRecord | None, bool]:
        review, backend, binding = self.review, self.backends[route], attempt.bound()
        preinlined, supplied = self._cached_blocks.pop(attempt.attempt_id, (None, None))
        incremental = self._is_incremental(attempt, supply=dispatch.supply)
        await anyio.to_thread.run_sync(review.check)
        instructions, prompt = await self._first_message(
            attempt, token, supply=dispatch.supply, incremental=incremental, backend=backend,
            preinlined=preinlined, supplied=supplied)
        phase = {"challenge": DaydreamPhase.CHALLENGE}.get(attempt.kind, DaydreamPhase.REVIEW)
        async with phase_scope(phase, stage=f"committed-{attempt.kind.replace('_', '-')}") as scope:
            stop = agent.stop_of(await agent.run_agent(
                backend, review.root, prompt, phase=phase, output_schema=binding.schema, read_only=True,
                persist_session=False, budget=binding.budget, review_system_instructions=instructions,
                review_stage_scope_id=attempt.attempt_id, host_tools=binding,
                recorded_system_prompt=self.plan.guidance.recorded_for(attempt.repository_rules)))
            stop = stop or (None if binding.accepted else binding.budget.stop(ReasonCode.MISSING_OUTPUT))
            settled = stop is None and binding.native_settled
            finish_phase_for_stop(scope, stop, ok=settled and binding.cleanup_complete)
            return stop, settled

    async def _run_multi_attempt(self, attempt: Attempt, dispatch: DispatchSpec, route: str, token: str,
                                 orig_limit: tuple[int | None, BudgetLedger]) -> str | None:
        review, binding, aid = self.review, attempt.bound(), attempt.attempt_id
        budget, refund_point = binding.budget, binding.budget.charged
        stop: StopRecord | None = None
        settled = escalated = False
        try:
            stop, settled = await self._invoke_multi(attempt, dispatch, route, token)
        except asyncio.CancelledError:
            stop = budget.stopped or budget.stop(ReasonCode.INTERRUPTION)
            raise
        except UnsubmittedTurn as exc:
            stop, cont_id = failover_fast_attempt(review, attempt, route, refund_point, orig_limit, exc)
            if escalated := stop is None:
                _record_fast_breaker(self.system1, attempt, route, self.backends[route])
                return cont_id
        except Exception as exc:
            stop = budget.stopped or budget.fail(exc)
            if isinstance(exc, UnsupportedHostedPolicy):
                raise
        finally:
            if not escalated:
                self._settle(aid, budget, stop, settled=settled, cleaned=binding.cleanup_complete, route=route)
        return None

    async def _dispatch_multi(self, attempt_id: str, dispatch: DispatchSpec, *, allow_fast: bool = True) -> None:
        if self._refuse_if_expired(attempt_id, dispatch):
            return
        review, attempt = self.review, self.review.attempts[attempt_id]
        token = self._round_tokens.pop(attempt_id, None) or secrets.token_hex(16)
        route, backend = (self.system1.route(attempt, self.backends) if allow_fast
                          else self.system1.route(attempt, self.backends, allow_fast=False))
        budget = dispatch.budget or dispatch.parent.carve(f"committed:{attempt.kind}", limit=dispatch.allocation)
        orig_limit = (budget.limit, budget.limit_owner)
        if route == "challenge_fast":
            budget.cap_remaining(self.system1.fast_challenge_allocation(cap.remaining_calls(budget), MIN_WORK_CALLS))
        incremental = self._is_incremental(attempt, supply=dispatch.supply)
        self._announce(attempt, route, budget, incremental=incremental, assignment_id=dispatch.assignment_id)
        binding, _ = review.open(attempt_id, budget=budget, reserves=dispatch.reserves, incremental=incremental)
        binding.retry_unsubmitted = not route.endswith("_fast")
        binding.retry_context = lambda: (f"\n{token} Admitted by earlier attempts of this work: "
                                         f"{instruction_json(review.admitted(attempt_id))}\n")
        try:
            if cont_id := await self._run_multi_attempt(attempt, dispatch, route, token, orig_limit):
                cap.emit_schedule_event(get_current_recorder(), attempt.kind, "fast_tier_failover", {
                    "attempt_id": attempt_id, "kind": attempt.kind, "route": route,
                    "backend_type": type(backend).__name__, "model": redact_value(backend.model),
                    "reason": ReasonCode.MISSING_OUTPUT.value})
                await self._continue_multi(attempt, cont_id, token, replace(dispatch, budget=budget), allow_fast=False)
        finally:
            review.close(attempt_id)
            budget.release()

    def _announce(self, attempt: Attempt, route: str, budget: BudgetLedger, *, incremental: bool,
                  assignment_id: str | None = None) -> None:
        """Emit the dispatch event for this attempt."""
        recorder = get_current_recorder()
        if recorder is not None:
            # Host callbacks run outside the attempt's task context, so they read this captured recorder.
            attempt.origin = lambda: (recorder.trajectory_id, recorder.active_invocation_id)
        cap.emit_schedule_event(recorder, attempt.kind, "work_dispatch", {
            "attempt_id": attempt.attempt_id, "kind": attempt.kind, "route": route,
            "trajectory_id": None if recorder is None else recorder.trajectory_id, "allocation": budget.limit,
            "wall_remaining_s": cap.round_seconds(budget.remaining_s()),
            "queue_wait_ns": self._queued.pop(attempt.attempt_id, 0), "incremental_admission": incremental,
            **({} if assignment_id is None else {"assignment_id": assignment_id})})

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
