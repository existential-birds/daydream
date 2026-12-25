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

from daydream import committed_review_model as crm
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
from daydream.review_budget import ReasonCode, StopRecord
from daydream.review_engine import SUBMISSION_MAX_BYTES, Review
from daydream.review_oneshot import prepare_review_acceleration
from daydream.review_output import build_review_summary, write_committed_review_output
from daydream.review_prior import build_import_graph
from daydream.review_profile import ResolvedProfile, build_default_profile
from daydream.review_publish import placement
from daydream.review_scheduler import FINALIZATION_S, ReviewPlan, Schedule, Window
from daydream.review_sealing import seal
from daydream.review_stage_inputs import SourceResolver, StageInputs
from daydream.review_system1_hooks import triage_skips
from daydream.run_context import resolve_run_context
from daydream.run_session import resolve_backend
from daydream.run_spec import FindingsExportMode, FixLoopMode, LocalReviewMode, PRCommentMode, RunSpec
from daydream.ui import print_info, print_warning

if TYPE_CHECKING:
    from collections.abc import AsyncIterator, Callable, Mapping
    from pathlib import Path

    from daydream import github_app
    from daydream.artifacts.session import ArtifactSession
    from daydream.artifacts.storage import PrivateWorkspaceOwner
    from daydream.backends import Backend
    from daydream.evidence.recorder import EvidenceRecorder
    from daydream.git.snapshot import IsolatedRepo
    from daydream.review_output import ReviewSummary
    from daydream.review_precompiled import PrecompiledContextBlock
    from daydream.review_publish.models import PRInfo
    from daydream.review_result import JsonObject
    from daydream.run_session import BackendPool, GitHubTarget
    from daydream.run_spec import ModelPolicy
    from daydream.workspace import AuditWorkspace, WorkContext

_JSON_OBJECT: TypeAdapter[dict[str, JsonValue]] = TypeAdapter(dict[str, JsonValue])
__all__ = [
    "REVIEW_PHASES", "CommittedOutputPaths", "ReviewProgram", "bind_native_context", "bind_optional_fast_backends",
    "bind_standard_backends", "capture_review_workspace", "execute_committed_review", "host_tools_refusal",
    "pinned_pr", "plan_review", "remove_capture", "review_settings", "seal", "stage_committed_outputs",
    "validate_hosted",
]
# Each required kind of work and the configuration phase that selects its backend.
REVIEW_PHASES = (("discovery", "review"), ("challenge", "arbiter"))
_FAST_PHASES: tuple[tuple[str, str, Literal["review", "arbiter"]], ...] = (
    ("discovery_fast", "review_fast", "review"), ("challenge_fast", "arbiter_fast", "arbiter"))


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


async def bind_standard_backends(
    models: ModelPolicy, settings: crm.Settings, source: Path, *,
    pool: BackendPool | None = None, work_repo: Path | None = None, audit: AuditWorkspace | None = None,
) -> tuple[dict[str, Backend], dict[str, BackendExecutionInput]]:
    """Bind standard discovery/challenge and optional fast backends on *source*."""
    backends: dict[str, Backend] = {}
    inputs: dict[str, BackendExecutionInput] = {}
    for kind, phase in REVIEW_PHASES:
        name = models.backend(phase)
        if pool is not None:
            backend = pool.get(phase, cwd=work_repo or source, audit=audit)
        else:
            try:
                execution = inputs[kind] = BackendExecutionInput.from_environment(dict(os.environ), backend=name)
            except ValueError:
                raise ValueError(host_tools_refusal(kind, name)) from None
            backend = resolve_backend(models, phase, cwd=source, execution_input=execution)
        bind_native_context(settings, kind, phase, name, backend, source)
        backends[kind] = backend
    await bind_optional_fast_backends(models, settings, backends, source)
    return backends, inputs


@dataclass(frozen=True)
class CommittedOutputPaths:
    """Output destinations for a sealed committed review's report, result JSON, and summary JSON."""

    report: Path
    result: Path
    summary: Path


async def execute_committed_review(
    program: ReviewProgram, recorder: EvidenceRecorder | None, *,
    on_interrupted: Callable[[], None] | None = None,
) -> None:
    """Dispatch a planned committed review and always quiesce native contexts before returning or raising."""
    try:
        await program.dispatch(recorder)
    except BaseException:
        await program.quiesce()
        if on_interrupted is not None:
            on_interrupted()
        raise
    await program.quiesce()


def stage_committed_outputs(
    session: ArtifactSession | None, sealed: crm.SealedReview, paths: CommittedOutputPaths, *,
    models: ModelPolicy, recorder: EvidenceRecorder | None, delivered: int,
) -> ReviewSummary:
    """Build ``ReviewSummary`` and atomically stage report, sealed result, and summary."""
    summary = build_review_summary(sealed, models=models, recorder=recorder, delivered=delivered)
    write_committed_review_output(
        session, sealed, report_path=paths.report, result_path=paths.result,
        summary=summary, summary_path=paths.summary,
    )
    return summary


def _scale_for_diff(diff: str) -> int:
    """Give large changes room to finish without slowing modest reviews."""
    lines = diff.count("\n") + bool(diff and not diff.endswith("\n"))
    size_kib = len(diff.encode("utf-8")) / 1024
    return next((scale for scale, max_lines, max_kib in ((9, 10_000, 512), (6, 5_000, 256), (3, 1_000, 64))
                 if lines > max_lines or size_kib > max_kib), 1)


@dataclass
class ReviewProgram:
    """Planned review work on a caller-owned workspace, artifact session, recorder and backends."""

    review: Review
    schedule: Schedule
    settings: crm.Settings
    backends: dict[str, Backend]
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


async def _run_precompiled_analyzers(
    inputs: StageInputs, work: WorkContext, plan: ReviewPlan,
) -> list[PrecompiledContextBlock]:
    analyzers = resolve_run_context().hooks.precompiled_analyzers
    if not analyzers:
        return []
    resolver = SourceResolver(plan.subject, work.repo, {}, captured=inputs.captured,
                              worktree_snapshot=plan.change.worktree_snapshot)
    return await anyio.to_thread.run_sync(
        lambda: [block for analyze in analyzers for block in analyze(inputs.targets, resolver)])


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
    host_blocks = await _run_precompiled_analyzers(inputs, work, plan)
    cached, prepared = await anyio.to_thread.run_sync(lambda: prepare_review_acceleration(
        plan.acceleration, inputs=inputs, profile_digest=profile.digest,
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
    tier = _scale_for_diff("".join(inputs.diffs[t] for t in undecided)) if undecided else 1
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
    return ReviewProgram(review, schedule, settings, backends, immutable)
