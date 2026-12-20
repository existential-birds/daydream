"""Freeze, plan and seal one review on caller-owned backends.

A local review captures the working tree, or its committed head when the head is pinned; a PR comment or
findings export captures the committed PR head against its pinned merge base, held through artifact
finalization. Planning computes the complete target population and its schedule before any model work;
sealing records every target's decision once, the phase outcomes, the terminal result and the enrichments.
"""
from __future__ import annotations

import json
import math
import os
import shutil
import uuid
from contextlib import asynccontextmanager
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, Literal

import anyio
from pydantic import JsonValue, TypeAdapter

from daydream import committed_review_model as crm, review_enrichment_models as em
from daydream.agent import console
from daydream.artifacts.storage import operational_worktree_root
from daydream.backends import BackendExecutionInput, create_backend, pi_hosted
from daydream.backends.pi_hosted import UnsupportedHostedPolicy
from daydream.config import REVIEWER_BATCHES_PER_ALLOWANCE, system1_flag_enabled
from daydream.first_message_context import CATALOG_PAGE_MAX_BYTES, LOOKUP_PAGE_MAX_BYTES
from daydream.git.github import GitHubClient
from daydream.git.models import GitError
from daydream.git.repo import GitRepo
from daydream.git.snapshot import capture_source
from daydream.non_behavioral import detect_non_behavioral_targets
from daydream.review_budget import ReasonCode, StopRecord, review_scale_for_diff
from daydream.review_diagram import UnavailableDiagram
from daydream.review_engine import (
    SUBMISSION_MAX_BYTES,
    Review,
    unrecovered_challenge_attempt,
    unrecovered_discovery_attempt,
)
from daydream.review_oneshot import prepare_review_acceleration
from daydream.review_prior import build_import_graph
from daydream.review_profile import ResolvedProfile, build_default_profile
from daydream.review_publish import placement
from daydream.review_result import PhaseOutcome, TerminalResult
from daydream.review_scheduler import FINALIZATION_S, ReviewPlan, Schedule, Window
from daydream.review_sql_locks import migration_lock_context
from daydream.review_stage_inputs import SourceResolver, StageInputs
from daydream.review_system1_hooks import triage_skips
from daydream.run_context import resolve_run_context
from daydream.run_spec import FindingsExportMode, FixLoopMode, LocalReviewMode, PRCommentMode, RunSpec
from daydream.ui import print_info, print_warning

if TYPE_CHECKING:
    from collections.abc import AsyncIterator, Mapping
    from pathlib import Path

    from daydream import github_app
    from daydream.artifacts.storage import PrivateWorkspaceOwner
    from daydream.backends import Backend
    from daydream.evidence.recorder import EvidenceRecorder
    from daydream.git.snapshot import IsolatedRepo
    from daydream.review_diagram import DiagramResult
    from daydream.review_publish.models import PRInfo
    from daydream.review_result import JsonObject
    from daydream.run_session import GitHubTarget
    from daydream.run_spec import ModelPolicy
    from daydream.workspace import WorkContext

_JSON_OBJECT: TypeAdapter[dict[str, JsonValue]] = TypeAdapter(dict[str, JsonValue])
# Each required kind of work and the configuration phase that selects its backend.
REVIEW_PHASES = (("discovery", "review"), ("challenge", "arbiter"))
_FAST_PHASES: tuple[tuple[str, str, Literal["review", "arbiter"]], ...] = (
    ("discovery_fast", "review_fast", "review"), ("challenge_fast", "arbiter_fast", "arbiter"))
UNDECIDED_REASON = "unsubmitted: no admitted decision before this review ended; unfinished"
_PHASE_KINDS = {"discovery": ("discovery", "follow_up", "cross_assignment"), "cross_assignment": ("cross_assignment",),
                "challenge": ("challenge",)}
type Pipeline = Literal["completed", "failed", "cancelled"]


def remove_capture(capture: IsolatedRepo) -> None:
    """Remove a private capture, retaining it when its Git storage was replaced."""
    capture.close()
    try:
        if (storage := capture.root / ".git").is_symlink() or not storage.is_dir():
            raise OSError("captured source storage was replaced")  # noqa: TRY301 -- handled as an unremovable capture
        shutil.rmtree(capture.root)
    except OSError:
        print_warning(console, "Captured source cleanup skipped: storage ownership changed; source retained.")


@asynccontextmanager
async def capture_review_workspace(
    work: WorkContext, spec: RunSpec, owner: PrivateWorkspaceOwner,
    github: github_app.GitHubExecutionInput, target: GitHubTarget,
) -> AsyncIterator[WorkContext]:
    """Hold accepted review bytes through execution and artifact finalization; fixing reads the live checkout."""
    mode = spec.mode
    if not isinstance(mode, LocalReviewMode | PRCommentMode | FindingsExportMode):
        if isinstance(mode, FixLoopMode) and GitRepo(work.repo).has_worktree_edits():
            print_info(console, "Fixing reviews the checkout as is: its tracked uncommitted edits are reviewed "
                                "with the commits and committed with the fixes.")
        yield work
        return
    assert work.head_sha is not None
    pr = None if isinstance(mode, LocalReviewMode) else pinned_pr(work, spec, github, target)
    git, committed = GitRepo(work.repo), pr is not None or spec.review.approved_head_sha is not None
    head, base = (work.head_sha, git.resolve_diff_merge_base(work.base_branch, work.head_sha)) if pr is None else (
        pr.head_sha, pr.base_sha)
    if committed and GitRepo(work.source).status_porcelain().strip():
        print_info(console, "Committed review excludes local tracked and untracked edits.")
    destination = operational_worktree_root(owner) / f"review-capture-{uuid.uuid4().hex}"
    captured = capture_source(work.repo, destination, base_sha=base, head_sha=head, local=not committed,
                              exclude=list(spec.review.ignore_paths))
    try:
        captured.validate()
        if isinstance(mode, LocalReviewMode):
            resolve_run_context().outcome.accept_comparison(
                captured, git.sha(git.preferred_base(work.base_branch)) or base, spec.review.expected_diff_key)
        yield replace(work, repo=captured.root, captured_source=captured, review_pr=pr,
                      head_sha=head, base_sha=base, base_branch=base)
    finally:
        remove_capture(captured)


def pinned_pr(work: WorkContext, spec: RunSpec, github: github_app.GitHubExecutionInput,
              target: GitHubTarget) -> PRInfo:
    """The committed PR a comment or findings export reviews, with its base pinned to the merge base."""
    client = GitHubClient(github.auth)
    pr = (placement.find_open_pr(work.source, client=client, branch=spec.branch) if target.pr_number is None
          else placement.find_pr_by_number(work.source, target.pr_number, client=client))
    if pr is None:
        raise GitError("No target PR found; select the committed PR before rerunning the review.")
    tip = pr.pr_base_sha
    if isinstance(spec.mode, PRCommentMode) and tip is None:
        raise GitError("The target PR base could not be pinned; fetch its refs and rerun.")
    try:
        base = GitRepo(work.repo).resolve_diff_merge_base(spec.git.base or tip or pr.base_sha, pr.head_sha)
    except GitError as exc:
        raise GitError("The pinned PR comparison objects are unavailable; fetch its refs and rerun.") from exc
    return replace(pr, base_sha=base, pr_base_sha=tip)


def review_settings(profile: ResolvedProfile) -> crm.Settings:
    """Validate the resolved profile's allowances; return the recorded settings."""
    pipeline = profile.profile.pipeline
    if min(pipeline.reviewer_investigation_budget_s + FINALIZATION_S, pipeline.review_wall_budget_s) <= FINALIZATION_S:
        raise ValueError("profile investigation and wall allowances cannot preserve finalization capacity")
    if pipeline.reviewer_tool_call_budget < 2:
        raise ValueError("pipeline.reviewer_tool_call_budget must preserve both discovery and challenge "
                         "submission capacity")
    strategies = build_default_profile().strategies | profile.profile.strategies
    return {
        "profile_name": profile.name, "profile_digest": profile.digest, "profile_source": profile.source_kind,
        "permissions": "read_only",
        "limits": {"investigation_s": pipeline.reviewer_investigation_budget_s, "finalization_s": FINALIZATION_S,
                   "tool_calls": pipeline.reviewer_tool_call_budget},
        "native_contexts": {},
        "navigation": {"lookup_tool": crm.LOOKUP_TOOL, "admission_tool": crm.ADMIT_TOOL,
                       "catalog_page_max_bytes": CATALOG_PAGE_MAX_BYTES, "lookup_page_max_bytes": LOOKUP_PAGE_MAX_BYTES,
                       "submission_max_bytes": SUBMISSION_MAX_BYTES},
        "strategies": {"discovery": strategies["discovery.generic_fallback"].content,
                       "challenge": strategies["challenge"].content},
    }


def host_tools_refusal(kind: str, name: str) -> str:
    return (f"committed review {kind} requires a backend with native host tools (pi, claude, codex or antigravity); "
            f"{name!r} does not serve them")


def bind_native_context(settings: crm.Settings, kind: str, phase: str, name: str, backend: Backend,
                        source: Path) -> None:
    """Refuse a backend without host tools, else record its opaque native configuration identity."""
    if not backend.capabilities.host_tools:
        raise ValueError(host_tools_refusal(kind, name))
    identity = _JSON_OBJECT.validate_python(backend.bind_review_context(source))
    crm.section(settings, "native_contexts")[kind] = {"backend": name, **identity, "phase": phase}


async def validate_hosted(backend: Backend) -> None:
    """Hosted review is Pi-only: its backend must accept the operator policy before any source preparation."""
    from daydream.backends.pi import PiBackend  # noqa: PLC0415 -- adapters stay lazy

    if not isinstance(backend, PiBackend):
        raise UnsupportedHostedPolicy("Hosted review supports only Pi")
    await backend.validate_hosted_policy()


async def _bind_one_fast(target: tuple[str, str], spec: tuple[str, str | None, str | None], settings: crm.Settings,
                         source: Path, *, effective_env: Mapping[str, str],
                         hosted_inputs: Mapping[str, BackendExecutionInput] | None) -> Backend:
    kind, label = target
    name, model, effort = spec
    if hosted_inputs is not None:
        execution, resolved = pi_hosted.resolve_hosted_fast(hosted_inputs, model, kind, effort)
        effort = resolved.thinking
    else:
        resolved = None
        try:
            execution = BackendExecutionInput.from_environment(dict(effective_env), backend=name)
        except ValueError:
            raise ValueError(host_tools_refusal(kind, name)) from None
    backend = create_backend(name, model, reasoning_effort=effort, execution_input=execution, cwd=source)
    bind_native_context(settings, kind, label, name, backend, source)
    if resolved is not None:
        await validate_hosted(backend)
        pi_hosted.record_hosted_phase(settings, kind, resolved)
    return backend


async def bind_optional_fast_backends(models: ModelPolicy, settings: crm.Settings, backends: dict[str, Backend],
                                      source: Path, *, env: Mapping[str, str] | None = None,
                                      hosted_inputs: Mapping[str, BackendExecutionInput] | None = None) -> None:
    """Bind optional fast discovery/arbiter backends when System 1 tier routing is configured."""
    effective_env = os.environ if env is None else env
    if not system1_flag_enabled(effective_env):
        return
    from daydream.review_system1 import resolve_fast_phase_spec  # noqa: PLC0415 -- System 1 only
    from daydream.system1 import System1Config  # noqa: PLC0415

    config = System1Config.from_environment(effective_env)
    for kind, label, phase in _FAST_PHASES:
        if kind not in backends and (spec := resolve_fast_phase_spec(
                models, config, phase, hosted=hosted_inputs is not None)) is not None:
            backends[kind] = await _bind_one_fast(
                (kind, label), spec, settings, source, effective_env=effective_env, hosted_inputs=hosted_inputs)


@dataclass
class ReviewProgram:
    """Planned review work on a caller-owned workspace, artifact session, recorder and backends."""

    review: Review
    schedule: Schedule
    settings: crm.Settings
    backends: dict[str, Backend]
    finish: float
    immutable_input: JsonObject | None = None

    async def dispatch(self, recorder: EvidenceRecorder | None) -> None:
        if self.review.targets:
            await self.schedule.run(recorder)

    async def quiesce(self) -> None:
        """Stop every native context before sealing; a failed cleanup is retained as unfinished evidence."""
        for backend in self.backends.values():
            with anyio.CancelScope(shield=True):
                try:
                    await backend.cancel()
                except Exception:  # noqa: BLE001 -- retained as evidence, never raised past sealing
                    self.review.host_stop("cleanup", StopRecord(code=ReasonCode.BACKEND_FAILURE, owner="cleanup"),
                                          cleanup_complete=False)

    def fail(self, stop: StopRecord) -> None:
        """Retain a run-wide host failure; every phase it could affect stays unfinished."""
        self.review.host_stop(stop.owner, stop)

    def seal(self, *, projection_valid: bool = True) -> crm.SealedReview:
        """Freeze coverage once; a reviewed source that changed makes every phase unfinished."""
        try:
            if self.review.inputs.captured is not None:
                self.review.inputs.captured.validate()
        except (GitError, OSError):
            self.fail(StopRecord(code=ReasonCode.EVIDENCE_INCOMPLETE, owner="source_integrity"))
        return seal(self.review, self.settings, projection_valid=projection_valid,
                    requested=self.schedule.plan.requested, immutable_input=self.immutable_input)

    @property
    def integrity_failed(self) -> bool:
        return any(isinstance(entry, crm.HostStop) and entry.kind == "source_integrity" for entry in self.review.log)


async def plan_review(profile: ResolvedProfile, work: WorkContext, backends: dict[str, Backend],
                      settings: crm.Settings, plan: ReviewPlan) -> ReviewProgram:
    """Plan the complete target population, its allowances and its schedule before any model work."""
    pipeline, change = profile.profile.pipeline, plan.change
    graph, graph_complete = (change.import_graph if change.import_graph is not None
                             else await anyio.to_thread.run_sync(build_import_graph, change.files, work.repo))
    # Full captured-source checks run off-loop so host-tool timers are never starved.
    inputs = await anyio.to_thread.run_sync(StageInputs.capture, change.diff_path, change.files, work.captured_source)
    non_behavioral = await anyio.to_thread.run_sync(
        detect_non_behavioral_targets, inputs, work.repo, plan.subject, change.worktree_snapshot)
    if non_behavioral:
        settings["host_non_behavioral"] = {tid: dec.category for tid, dec in non_behavioral.items()}
    operator, rules = plan.guidance.operator, plan.guidance.repository_rules
    host_blocks = await anyio.to_thread.run_sync(migration_lock_context, inputs.targets, SourceResolver(
        plan.subject, work.repo, {}, captured=inputs.captured, worktree_snapshot=change.worktree_snapshot))
    cached, prepared = await anyio.to_thread.run_sync(lambda: prepare_review_acceleration(
        plan.acceleration, inputs=inputs, graph=graph, graph_complete=graph_complete, profile_digest=profile.digest,
        operator_sha256=None if operator is None else str(operator.descriptor["sha256"]),
        repository_rules_sha256=None if rules is None else rules.sha256, root=work.repo, subject=plan.subject,
        worktree_snapshot=change.worktree_snapshot, already_decided=non_behavioral.keys(), settings=settings,
        host_blocks=host_blocks))
    system1 = await triage_skips(
        inputs, plan.system1_env, plan.run_id, settings, already_decided=non_behavioral.keys() | cached.keys())
    system1.import_graph, system1.graph_complete = graph, graph_complete
    immutable: JsonObject | None = None if plan.immutable_input is None else json.loads(plan.immutable_input.json_text)
    review = Review(inputs, plan.run_id, plan.subject, root=work.repo, historical=plan.historical_context,
                    non_behavioral=non_behavioral, cached=cached, skipped=system1.skipped, repository_rules=rules,
                    immutable_input=immutable)
    review.allowed_tools, review.worktree_snapshot = plan.allowed_tools, change.worktree_snapshot
    undecided = review.undecided()
    batches = inputs.batches(undecided, graph)
    # Both allowances grow with the active change; only the default profile's wall grows, with the diff tier.
    tier = review_scale_for_diff("".join(inputs.diffs[t] for t in undecided)) if undecided else 1
    scale = max(tier, math.ceil(len(batches) / REVIEWER_BATCHES_PER_ALLOWANCE))
    tool_calls = pipeline.reviewer_tool_call_budget * scale
    crm.section(settings, "limits").update(scale=scale, effective_tool_calls=tool_calls)
    finish = plan.started + min(pipeline.reviewer_investigation_budget_s * scale + FINALIZATION_S,
                                pipeline.review_wall_budget_s * (tier if profile.source_kind == "default" else 1))
    if review.navigator.descriptor is not None:
        settings["historical_context"] = review.navigator.descriptor
    if operator is not None:
        settings["operator_instructions"] = dict(operator.descriptor)
    if rules is not None:
        settings["repository_rules"] = dict(rules.descriptor)
    schedule = Schedule(review, backends, settings, replace(plan, prepared=prepared), system1,
                        Window(plan.started, finish - FINALIZATION_S, tool_calls, batches))
    return ReviewProgram(review, schedule, settings, backends, finish, immutable)


def _outcome(*, complete: bool, stops: list[StopRecord]) -> PhaseOutcome:
    return (PhaseOutcome(status="complete") if complete else PhaseOutcome(
        status="incomplete",
        reason_codes=sorted({ReasonCode(stop.code) for stop in stops} or {ReasonCode.EVIDENCE_INCOMPLETE})))


def _phases(review: Review, *, decomposed: bool, global_stops: list[StopRecord]) -> dict[str, PhaseOutcome]:
    if not review.targets:
        return {"no_diff": PhaseOutcome(status="complete", noop=True)}
    covered = review.unfinished_target_count() == 0
    phases = {"discovery": _outcome(complete=covered and not unrecovered_discovery_attempt(review) and not global_stops,
                                    stops=[*review.phase_stops(_PHASE_KINDS["discovery"]), *global_stops]),
              "cross_assignment": PhaseOutcome(status="complete", noop=True)}
    if decomposed and review.cross_noop is None:
        accepted = any(isinstance(e, crm.AttemptRecord) and e.kind == "cross_assignment" and e.accepted
                       and e.stop is None for e in review.log)
        phases["cross_assignment"] = _outcome(complete=accepted and not global_stops,
                                              stops=[*review.phase_stops(("cross_assignment",)), *global_stops])
    upstream = [stop for name, outcome in phases.items() if outcome.status != "complete"
                for stop in review.phase_stops(_PHASE_KINDS[name])]
    settled = all(claim.judged_fresh() or claim.host_judged()
                  for claim in review.claims.values() if claim.disposition != "unresolved")
    challenged = "challenge" in review.executed() or all(claim.host_judged() for claim in review.claims.values())
    phases["challenge"] = _outcome(
        complete=all(o.status == "complete" for o in phases.values()) and not review.pending()
        and not unrecovered_challenge_attempt(review) and settled and challenged and not global_stops,
        stops=[*review.phase_stops(("challenge",)), *upstream, *global_stops])
    return phases


def _close(review: Review) -> list[StopRecord]:
    """Close every attempt's authority for good, record undecided targets, and return the run-wide stops."""
    if review.sealed:
        raise ValueError("Review is already sealed")
    for attempt in review.attempts.values():
        if attempt.binding is not None:
            attempt.binding.close_authority()
    review.sealed = True
    for target_id in review.undecided():
        review.decisions[target_id] = crm.NotReviewedDecision(reason=UNDECIDED_REASON)
    global_stops = [entry.stop for entry in review.log if isinstance(entry, crm.HostStop) and entry.kind not in
                    {"discovery", "follow_up", "cross_assignment", "challenge"}]
    if review.targets and not review.investigated() and not global_stops and any(
            d.status not in crm.HOST_STATUSES for d in review.decisions.values()):
        global_stops.append(StopRecord(code=ReasonCode.EVIDENCE_INCOMPLETE, owner="investigation"))
    return global_stops


def seal(review: Review, settings: crm.Settings, *, projection_valid: bool, requested: frozenset[str],
         immutable_input: JsonObject | None) -> crm.SealedReview:
    """Called after native contexts and host callbacks have quiesced; current evidence decides completion."""
    global_stops = _close(review)
    policy = settings.get("assignment_policy")
    phases = _phases(review, decomposed=isinstance(policy, dict) and policy.get("decomposed") is True,
                     global_stops=global_stops)
    stops = [entry.stop for entry in review.log if entry.stop is not None]
    pipeline: Pipeline = ("cancelled" if any(stop.code == ReasonCode.INTERRUPTION for stop in stops)
                          else "failed" if global_stops or any(o.status != "complete" for o in phases.values())
                          else "completed")
    terminal = _terminal(review, phases, pipeline, projection_valid=projection_valid,
                         cause=next(iter(stops), None) if pipeline != "completed" else None)
    confidence, risk, summary = _enrichments(review, terminal, requested)
    return crm.SealedReview(
        run_id=review.run_id, subject=review.subject, planned_work_id=review.planned_work_id(),
        targets=list(review.inputs.targets), decisions=dict(review.decisions), claims=list(review.claims.values()),
        findings=review.findings(), attempts=[e for e in review.log if isinstance(e, crm.AttemptRecord)],
        host_stops=[e for e in review.log if isinstance(e, crm.HostStop)], terminal_result=terminal,
        confidence=confidence, risk=risk, change_summary=summary, diagram=_diagram(review, terminal, requested),
        settings=settings, immutable_input=immutable_input)


def _terminal(review: Review, phases: dict[str, PhaseOutcome], pipeline: Pipeline, *, projection_valid: bool,
              cause: StopRecord | None) -> TerminalResult:
    """Aggregate state and reasons; failed when the projection is invalid or no validated evidence was retained."""
    decisions = review.decisions.values()
    usable = (not review.targets or bool(review.claims)
              or any(d.status == "reviewed" for d in decisions)
              or all(d.status in crm.HOST_STATUSES for d in decisions))
    reasons = {reason for outcome in phases.values() for reason in outcome.reason_codes}
    reasons |= {code for code, hit in ((ReasonCode.MALFORMED_ARTIFACT, not projection_valid),
                                       (ReasonCode.INTERRUPTION, pipeline == "cancelled"),
                                       (ReasonCode.COVERAGE_UNKNOWN, not usable)) if hit}
    if cause is not None:
        reasons.add(ReasonCode(cause.code))
    if pipeline == "failed" and not reasons:
        reasons.add(ReasonCode.UNEXPECTED_ANALYSIS_FAILURE)
    complete = pipeline == "completed" and not reasons and all(o.status == "complete" for o in phases.values())
    return TerminalResult(
        run_id=review.run_id, analyzed_revision=review.subject, pipeline_state=pipeline, reason_codes=sorted(reasons),
        analysis_state="failed" if not projection_valid or not usable else "complete" if complete else "incomplete",
        projection_valid=projection_valid, cause=cause, phases=phases,
        targets={status: sum(d.status == status for d in decisions)
                 for status in ("reviewed", "not_reviewed", *crm.HOST_STATUSES)})


def _enrichments(review: Review, terminal: TerminalResult,
                 requested: frozenset[str]) -> tuple[em.ConfidenceResult, em.RiskResult, em.ChangeSummaryResult]:
    """Scorers stand only on complete reviewed coverage; the summary only on an uninterrupted review of changes."""
    gate: Literal["incomplete_coverage", "nothing_reviewed"] | None = (
        "incomplete_coverage" if terminal.analysis_state != "complete"
        else None if review.investigated() else "nothing_reviewed")
    confidence = (em.UnscoredConfidence(reason=gate) if gate is not None else
                  review.confidence or em.UnscoredConfidence(reason="scorer_unavailable"))
    risk = (em.UnratedRisk(reason="not_requested") if "risk" not in requested else em.UnratedRisk(reason=gate)
            if gate is not None else review.risk or em.UnratedRisk(reason="scorer_unavailable"))
    return confidence, risk, _summary(review, terminal, requested)


def _interrupted(review: Review, terminal: TerminalResult) -> bool:
    """Cancelled, or its reviewed source failed integrity: no requested generation stands on it."""
    return terminal.pipeline_state == "cancelled" or any(
        isinstance(e, crm.HostStop) and e.kind == "source_integrity" for e in review.log)


def _summary(review: Review, terminal: TerminalResult, requested: frozenset[str]) -> em.ChangeSummaryResult:
    if "change_summary" not in requested or _interrupted(review, terminal) or not review.targets:
        return em.UnavailableChangeSummary(
            reason="not_requested" if "change_summary" not in requested
            else "incomplete_review" if _interrupted(review, terminal) else "no_changes")
    return review.change_summary or em.UnavailableChangeSummary(reason="generation_failed")


def _diagram(review: Review, terminal: TerminalResult, requested: frozenset[str]) -> DiagramResult:
    if "diagram" not in requested or _interrupted(review, terminal):
        return UnavailableDiagram(reason="not_requested" if "diagram" not in requested else "incomplete_review")
    return review.diagram or UnavailableDiagram(reason="generation_failed" if review.targets else "not_eligible")
