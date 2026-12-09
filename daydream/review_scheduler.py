"""Host-dispatched review work on one cumulative ledger of tool calls and wall clock.

Later required work (cross-assignment, challenge, finalization) is protected by carving earlier
phases below it: investigation holds half the calls until half the window, and its local ledger
leaves the cross-assignment floor. Each dispatch charges its own child ledger; unspent capacity
carries forward and denied starts are never charged.
"""
from __future__ import annotations

import asyncio
import secrets
import time
from contextlib import contextmanager
from dataclasses import dataclass
from functools import cached_property
from typing import TYPE_CHECKING

import anyio

from daydream import agent
from daydream.backends import Backend, effective_fanout_concurrency
from daydream.backends.pi_hosted import UnsupportedHostedPolicy
from daydream.committed_review_model import Claim, section
from daydream.committed_review_prompts import (
    HISTORICAL_PREVIEW_LABEL,
    DispatchPromptOptions,
    build_dispatch_instructions,
    instruction_json,
)
from daydream.config import REVIEWER_BATCHES_PER_ALLOWANCE
from daydream.evidence.lifecycle import maybe_fork, phase_scope
from daydream.evidence.models import DaydreamPhase
from daydream.evidence.recorder import get_current_recorder
from daydream.first_message_context import historical_context_preview, preinlined_claim_blocks, supplied_target_context
from daydream.json_utils import canonical_json
from daydream.observability.spans import record_stop
from daydream.review_budget import BudgetLedger, ReasonCode, StopRecord
from daydream.review_engine import LARGEST_TOOL_RESULT_BYTES, Review
from daydream.review_enrichments import Enrichments

if TYPE_CHECKING:
    from collections.abc import Callable, Iterator, Mapping, Sequence
    from pathlib import Path

    from pydantic import JsonValue

    from daydream.committed_review_model import Settings
    from daydream.committed_review_prompts import OperatorInstructions
    from daydream.evidence.recorder import EvidenceRecorder
    from daydream.review_admission import Attempt
    from daydream.review_result import AnalyzedSubject, ImmutableReviewInput, JsonObject
    from daydream.review_system1_hooks import System1Hooks

FANOUT_CEILING = 10
MIN_WORK_CALLS = 2
FINALIZATION_S = 120
# Model-facing subset of settings sent in assignment.profile (omits duplicated strategies, native_contexts,
# hosted_policy and internal system1_* telemetry).
_ASSIGNMENT_PROFILE_KEYS = (
    "profile_name", "profile_digest", "profile_source", "permissions", "limits",
    "navigation", "assignment_policy", "historical_context", "operator_instructions",
)
type Reserves = Mapping[str, float]
type Block = tuple[str, JsonValue, str]


def emit_schedule_event(recorder: EvidenceRecorder | None, kind: str, name: str, metadata: JsonObject) -> None:
    """Emit one planner/scheduler event (``review_plan``, ``work_round``, ``work_dispatch``) on the root document."""
    while recorder is not None and recorder.parent is not None:
        recorder = recorder.parent
    if recorder is not None:
        recorder.emit_phase_event(DaydreamPhase.CHALLENGE if kind == "challenge" else DaydreamPhase.REVIEW, name,
                                  metadata=metadata)


def split(total: int, count: int) -> list[int]:
    base, extra = divmod(total, count)
    return [base + (index < extra) for index in range(count)]


def remaining(ledger: BudgetLedger) -> int:
    calls = ledger.remaining_tool_calls
    assert calls is not None
    return calls


@dataclass(frozen=True)
class Window:
    """The review's start, its investigation-and-challenge deadline, its tool calls and its planned batches."""

    started: float
    deadline: float
    tool_calls: int
    batches: list[tuple[str, ...]]


@dataclass(frozen=True)
class ReviewChange:
    """The captured diff and files, an import graph the caller built, and any commit freezing tracked edits."""

    diff_path: Path
    files: list[str]
    import_graph: tuple[Mapping[str, set[str]], bool] | None = None
    worktree_snapshot: str | None = None


@dataclass(frozen=True, kw_only=True)
class ReviewPlan:
    """What one review covers, with which authority, beyond the profile, workspace and backends."""

    run_id: str
    subject: AnalyzedSubject
    change: ReviewChange
    started: float
    allowed_tools: frozenset[str] | None = None
    immutable_input: ImmutableReviewInput | None = None
    historical_context: Mapping[str, str] | None = None
    system1_env: Mapping[str, str] | None = None
    requested: frozenset[str] = frozenset()
    operator: OperatorInstructions | None = None


class Schedule:
    """Plans and dispatches every attempt of one review on the ledgers the module docstring describes."""

    def __init__(self, review: Review, backends: dict[str, Backend], settings: Settings, plan: ReviewPlan,
                 system1: System1Hooks, window: Window) -> None:
        started, deadline, tool_calls = window.started, window.deadline, window.tool_calls
        self.review, self.backends, self.settings, self.plan, self.system1 = review, backends, settings, plan, system1
        self.ledger = BudgetLedger("committed", deadline=deadline, limit=tool_calls, start_floor=1)
        self.batches = window.batches
        investigation_calls = tool_calls // 2
        self.cross_calls = max(MIN_WORK_CALLS, investigation_calls // 4)
        self.decompose = len(self.batches) > REVIEWER_BATCHES_PER_ALLOWANCE and (
            investigation_calls - self.cross_calls >= MIN_WORK_CALLS * len(self.batches))
        self.span = deadline - started
        cross_deadline, local_deadline = started + self.span / 2, started + self.span * (3 / 8 if self.decompose
                                                                                           else 1 / 2)
        self.investigation = self.ledger.carve("committed:investigation", limit=investigation_calls,
                                               deadline=cross_deadline)
        self.local = self.investigation.carve("committed:local", deadline=local_deadline,
                                              limit=investigation_calls - (self.cross_calls if self.decompose else 0))
        self.cross_reserves: Reserves = {"challenge_tool_calls": tool_calls - investigation_calls,
                                         "challenge_s": round(deadline - cross_deadline, 3),
                                         "finalization_s": FINALIZATION_S}
        self.local_reserves: Reserves = ({"cross_assignment_tool_calls": self.cross_calls,
                                          "cross_assignment_s": round(cross_deadline - local_deadline, 3),
                                          **self.cross_reserves} if self.decompose else self.cross_reserves)
        section(settings, "limits").update(effective_investigation_s=self.span,
                                           protected_finalization_s=FINALIZATION_S,
                                           protected_challenge_s=deadline - cross_deadline,
                                           protected_challenge_tool_calls=tool_calls - investigation_calls)
        self.planned_assignments = len(self.batches) if self.decompose else min(len(self.batches), 1)
        settings["assignment_policy"] = {
            "name": "broad", "decomposed": self.decompose, "planned_assignments": self.planned_assignments,
            "cross_assignment": "required" if self.decompose else "not_applicable"}
        self._limiters: dict[int, anyio.CapacityLimiter] = {}
        self._followed: set[str] = set()
        self._queued: dict[str, int] = {}
        self._round_tokens: dict[str, str] = {}

    @cached_property
    def diff_by_file(self) -> dict[str, str]:
        by_file: dict[str, str] = {}
        for target in self.review.inputs.targets:
            by_file[target.file] = by_file.get(target.file, "") + self.review.inputs.diffs[target.target_id]
        return by_file

    async def run(self, recorder: EvidenceRecorder | None) -> None:
        emit_schedule_event(recorder, "discovery", "review_plan", {
            "decomposed": self.decompose, "batch_count": len(self.batches), "total_targets": len(self.review.targets),
            "concurrency_limit": int(self._limiter(self.backends["discovery"]).total_tokens),
            "budgets": {"investigation_s": round(self.span, 3), "finalization_s": FINALIZATION_S,
                        "tool_calls": self.ledger.limit, "local_calls": self.local.limit,
                        "cross_calls": self.cross_calls if self.decompose else 0},
            "work_items": [{"batch_index": i, "target_count": len(b), "targets": list(b)}
                           for i, b in enumerate(self.batches)]})
        await self.system1.prefetch(self.review, self.batches, decompose=self.decompose, ledger=self.local)
        if self.decompose:
            ordered_batches = self.system1.order_batches(self.batches, self.review)
            await self._local(self.review.plan("discovery", ordered_batches), recorder)
            if not await self.system1.cross_gate(self.review, ordered_batches, self.investigation, self.settings):
                (attempt_id,) = self.review.plan("cross_assignment", [self.review.undecided()])
                await self.dispatch(attempt_id, self.investigation, self.cross_reserves)
        elif self.batches:
            ordered = self.system1.order([t for batch in self.batches for t in batch], self.review)
            (attempt_id,) = self.review.plan("discovery", [ordered])
            await self.dispatch(attempt_id, self.local, self.local_reserves)
            if self._capacity_stopped(attempt_id):
                # Supplied targets cannot fit the native model: once more without them, to navigate.
                (attempt_id,) = self.review.plan("discovery", [ordered])
                await self.dispatch(attempt_id, self.local, self.local_reserves, supply=False)
        await self._challenge(recorder)
        if self.system1.routes:
            self.settings["system1_routing"] = dict(self.system1.routes)
        await Enrichments(self.review, self.backends, self.settings, self.ledger, self.plan.system1_env,
                          self.plan.requested, self.diff_by_file, self.system1.import_graph).run()

    async def _challenge(self, recorder: EvidenceRecorder | None) -> None:
        """Challenge pending revisions; re-dispatch only for new revisions, after progress, or once after a stop."""
        review, attempted, last, retried = self.review, set[tuple[str, int]](), list[str](), False
        if review.pending():
            await self.system1.challenge_triage(review, self.diff_by_file, self.ledger, self.settings)
        while (pending := {(claim.uid, claim.revision) for claim in review.pending()}) and not self._spent():
            fresh = not pending <= attempted
            progressed = any(review.attempts[a].progress for a in last)
            if not (fresh or progressed or (not retried and any(review.stopped(a) is not None for a in last))):
                return
            retried, attempted = not fresh and not progressed, attempted | pending
            last = review.plan("challenge", claims=self._challenge_groups())
            await self._round(last, recorder, self.ledger, {"finalization_s": FINALIZATION_S})

    def _spent(self) -> bool:
        """Refuse a challenge round, as a host stop, once the review's calls or time are spent."""
        if (exhausted := remaining(self.ledger) < 1) or self.ledger.expired():
            self.refuse("challenge", self.ledger.stop(ReasonCode.HOST_TOOL_BUDGET_EXHAUSTION if exhausted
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
        await self._round(attempt_ids, recorder, self.local, self.local_reserves)
        while groups := self._follow_ups():
            code = (ReasonCode.HOST_WALL_BUDGET_EXHAUSTION if self.local.expired() else
                    ReasonCode.HOST_TOOL_BUDGET_EXHAUSTION if remaining(self.local) < MIN_WORK_CALLS * len(groups)
                    else None)
            if code is not None:
                self.refuse("follow_up", self.local.stop(code))
                return
            await self._round(self.review.plan("follow_up", groups), recorder, self.local, self.local_reserves)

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

    def _limiter(self, backend: Backend) -> anyio.CapacityLimiter:
        if id(backend) not in self._limiters:
            self._limiters[id(backend)] = anyio.CapacityLimiter(effective_fanout_concurrency(FANOUT_CEILING, backend))
        return self._limiters[id(backend)]

    @contextmanager
    def _discovery_tokens(self, kind: str, attempt_ids: Sequence[str]) -> Iterator[None]:
        if kind != "discovery":
            yield
            return
        self._round_tokens.update(dict.fromkeys(attempt_ids, secrets.token_hex(16)))
        try:
            yield
        finally:
            for attempt_id in attempt_ids:
                self._round_tokens.pop(attempt_id, None)

    async def _round(self, attempt_ids: list[str], recorder: EvidenceRecorder | None, parent: BudgetLedger,
                     reserves: Reserves) -> None:
        if len(attempt_ids) == 1:
            await self.dispatch(attempt_ids[0], parent, reserves)
            return
        kind = self.review.attempts[attempt_ids[0]].kind
        limiter = self._limiter(self.backends["challenge" if kind == "challenge" else "discovery"])
        allocations = (self.system1.allocate(remaining(parent), [self.review.attempts[a].targets for a in attempt_ids],
                                             MIN_WORK_CALLS)
                       if kind != "challenge" else None) or split(remaining(parent), len(attempt_ids))
        unsupported: list[UnsupportedHostedPolicy] = []
        emit_schedule_event(recorder, kind, "work_round", {
            "kind": kind, "attempt_ids": list(attempt_ids), "allocations": list(allocations),
            "concurrency_limit": int(limiter.total_tokens), "wall_remaining_s": _seconds(parent.remaining_s())})

        async def slot(attempt_id: str, allocation: int) -> None:
            queued = time.monotonic_ns()
            async with limiter, maybe_fork(recorder, f"committed-{attempt_id}"):
                self._queued[attempt_id] = time.monotonic_ns() - queued
                try:
                    await self.dispatch(attempt_id, parent, reserves, allocation=allocation)
                except UnsupportedHostedPolicy as exc:
                    unsupported.append(exc)

        with self._discovery_tokens(kind, attempt_ids):
            async with anyio.create_task_group() as group:
                for attempt_id, allocation in zip(attempt_ids, allocations, strict=True):
                    group.start_soon(slot, attempt_id, allocation)
        if unsupported:
            raise unsupported[0]

    async def dispatch(self, attempt_id: str, parent: BudgetLedger, reserves: Reserves, *,
                       allocation: int | None = None, supply: bool = True) -> None:
        """Run one attempt on its own ledger carved from ``parent``; local work gets its targets supplied."""
        review, attempt = self.review, self.review.attempts[attempt_id]
        route, backend = self.system1.route(attempt, self.backends)
        budget = parent.carve(f"committed:{attempt.kind}", limit=self.system1.fast_challenge_allocation(
            allocation or remaining(parent), MIN_WORK_CALLS) if route == "challenge_fast" else allocation)
        incremental = self._announce(attempt, route, budget, supply=supply)
        binding, schema = review.open(attempt_id, budget=budget, reserves=reserves, incremental=incremental)
        token = self._round_tokens.pop(attempt_id, secrets.token_hex(16))
        binding.retry_context = lambda: (f"\n{token} Admitted by earlier attempts of this work: "
                                         f"{instruction_json(review.admitted(attempt_id))}\n")
        stop: StopRecord | None = None
        settled = False
        try:
            await anyio.to_thread.run_sync(review.check)
            instructions, prompt = await self._first_message(attempt, token, supply=supply, incremental=incremental)
            phase = DaydreamPhase.CHALLENGE if attempt.kind == "challenge" else DaydreamPhase.REVIEW
            async with phase_scope(phase, stage=f"committed-{attempt.kind.replace('_', '-')}"):
                stop = agent.stop_of(await agent.run_agent(
                    backend, review.root, prompt, phase=phase, output_schema=schema, read_only=True,
                    persist_session=False, budget=budget, review_system_instructions=instructions,
                    review_stage_scope_id=attempt_id, host_tools=binding, recorded_system_prompt=self._recorded))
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

    @property
    def _recorded(self) -> Callable[[str], str] | None:
        return None if self.plan.operator is None else self.plan.operator.recorded

    def _announce(self, attempt: Attempt, route: str, budget: BudgetLedger, *, supply: bool) -> bool:
        """Emit the dispatch event; review_admit is exposed when one batch may not hold the work, or without supply."""
        incremental = not supply or len(attempt.claims if attempt.kind == "challenge" else attempt.targets) > 16
        recorder = get_current_recorder()
        if recorder is not None:
            # Host callbacks run outside the attempt's task context, so they read this captured recorder.
            attempt.origin = lambda: (recorder.trajectory_id, recorder.active_invocation_id)
        emit_schedule_event(recorder, attempt.kind, "work_dispatch", {
            "attempt_id": attempt.attempt_id, "kind": attempt.kind, "route": route,
            "trajectory_id": None if recorder is None else recorder.trajectory_id, "allocation": budget.limit,
            "wall_remaining_s": _seconds(budget.remaining_s()),
            "queue_wait_ns": self._queued.pop(attempt.attempt_id, 0), "incremental_admission": incremental})
        return incremental

    def _settle(self, attempt_id: str, budget: BudgetLedger, stop: StopRecord | None, *, settled: bool,
                cleaned: bool, route: str) -> None:
        # Close authority before recording; unsettled or uncleaned native work is a backend failure.
        self.review.close(attempt_id)
        if stop is None and not (settled and cleaned):
            stop = budget.stop(ReasonCode.BACKEND_FAILURE)
        self.review.finish(attempt_id, stop, settled=settled, allocation=budget.limit,
                           route=route if self.system1.routed else None)

    async def _first_message(self, attempt: Attempt, token: str, *, supply: bool, incremental: bool) -> tuple[str, str]:
        """Constant standing instructions, and a first message of host-token lines plus untrusted bytes."""
        review, kind = self.review, attempt.kind
        supplied = supply and kind in {"discovery", "follow_up"}
        context = review.context(attempt.attempt_id)
        hints, pairs = self.system1.advisory(attempt)
        if hints is not None:
            context["advisory_hints"] = hints
        claims = [c for c in review.pending() if attempt.claims.get(c.uid) == c.revision]
        profile = self._assignment_profile(incremental=incremental)
        assignment: JsonValue = {
            "kind": kind, "run_id": review.run_id, "analyzed_revision": review.subject.model_dump(),
            "captured_root": str(review.root), "catalog": review.navigator.catalog(), "work": context,
            "claims": [c.model_dump(mode="json") for c in claims], "profile": profile}
        strategy = section(self.settings, "strategies")["challenge" if kind == "challenge" else "discovery"]
        instructions = build_dispatch_instructions(
            kind, str(strategy), token,
            DispatchPromptOptions(
                supplied=supplied, incremental_admission=incremental, focused_cross=bool(pairs),
                advisory_hints=hints is not None or (kind == "discovery" and self.system1.hints is not None),
                operator=self.plan.operator))
        admit = ", admit batches with review_admit" if incremental else ""
        prompt = (f"{token} Begin the committed review {kind} assignment. Navigate with review_source{admit} and "
                  f"finish with structured_output.\n"
                  f"{token} Committed review assignment: {instruction_json(assignment)}\n")
        if supply and (preview := historical_context_preview(review.navigator.historical)) is not None:
            prompt += f"{token} {HISTORICAL_PREVIEW_LABEL} {instruction_json(preview)}\n"
        blocks = await self._blocks(attempt.targets if supplied else (), claims)
        blocks.extend(("Focused cross-batch pair excerpt (untrusted repository bytes):", pair.advisory_entry(),
                       f"{pair.excerpt_a}\n{pair.excerpt_b}") for pair in pairs)
        for label, meta, body in blocks:
            prompt += f"\n{token} {label}\n{token} {instruction_json(meta)}\n{body}"
        return instructions, prompt

    def _assignment_profile(self, *, incremental: bool) -> dict[str, JsonValue]:
        """Model-facing profile slice: limits, navigation, policy and descriptors without host telemetry."""
        profile = {key: self.settings[key] for key in _ASSIGNMENT_PROFILE_KEYS if key in self.settings}
        if not incremental:
            profile["navigation"] = {**section(self.settings, "navigation"), "admission_tool": None}
        return profile

    async def _blocks(self, targets: Sequence[str], claims: list[Claim]) -> list[Block]:
        review, blocks = self.review, list[Block]()
        supplied = await anyio.to_thread.run_sync(
            supplied_target_context, review.root,
            [(review.targets[t], review.inputs.diffs[t]) for t in targets], self.diff_by_file.keys())
        for target in targets:
            returned = review.navigator.lookup({"target_id": target, "path": None, "historical_context": None,
                                                "cursor": None})
            blocks.append(("Supplied target, as review_source returns it:", returned, str(returned.pop("content"))))
            blocks.extend(("Supplied target context (untrusted repository bytes):", meta, body)
                          for meta, body in supplied if meta["target_id"] == target)
        preinlined = await anyio.to_thread.run_sync(
            lambda: preinlined_claim_blocks(review.root, [c.model_dump(mode="json") for c in claims],
                                            self.diff_by_file, read_side=review.source_text))
        blocks.extend(("Pre-inlined claim context (untrusted repository bytes):", meta, body)
                      for meta, body in preinlined)
        return blocks


def _seconds(value: float | None) -> float | None:
    return None if value is None else round(value, 3)
