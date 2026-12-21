"""Embedder entry: review captured source on its own workspace, session, recorder and backends.
Contract and limits: docs/runtime.md#committed-review-requestresult."""
from __future__ import annotations

import asyncio
import hashlib
import os
import uuid
from collections.abc import Mapping
from contextlib import AsyncExitStack
from copy import deepcopy
from dataclasses import dataclass, field, replace
from pathlib import Path
from types import MappingProxyType
from typing import TYPE_CHECKING, Literal

import anyio

from daydream import clock, review_planning, run_spec
from daydream.artifacts import storage
from daydream.artifacts.session import HostedOutputDir, PublicCheckoutTarget, open_artifact_session
from daydream.backends import BackendExecutionInput, create_backend, pi_hosted
from daydream.backends.pi_hosted import HOSTED_PI_TOOLS, HostedPhase, HostedPhaseOverride, UnsupportedHostedPolicy
from daydream.committed_review_model import CommittedReviewResult, SealedReview
from daydream.committed_review_prompts import bounded_author_description, validate_review_guidance
from daydream.evidence.models import RUN_DOCUMENT_NAME, DaydreamRunFlow, partial_document_path
from daydream.git import snapshot
from daydream.git.models import GitError
from daydream.json_utils import canonical_json
from daydream.observability.config import resolve_observability_config
from daydream.observability.spans import trace_run
from daydream.repo_config import PhaseSettings, RepoConfig, load_repo_config
from daydream.review_enrichments import RequestedOutputs
from daydream.review_oneshot import ReviewAcceleration, validate_acceleration
from daydream.review_output import build_review_summary, write_committed_review_output
from daydream.review_profile import ResolvedProfile, resolve_profile
from daydream.review_result import ImmutableReviewInput, analyzed_subject
from daydream.review_scheduler import ReviewChange, ReviewPlan
from daydream.run_artifacts import RunArtifacts, RunWriteCapture, open_recorder
from daydream.run_context import InteractionPolicy, RunContext, bind_run_context, resolve_run_context
from daydream.run_session import BackendPool, GitHubTarget, RunSession, resolve_backend
from daydream.run_spec import ModelChoice, ModelPolicy, RunSpec, RunTelemetryIdentity, effective_telemetry
from daydream.workspace import WorkContext, WorkspaceRequest, open_workspace

if TYPE_CHECKING:
    from collections.abc import Sequence

    from daydream.artifacts.session import ArtifactSession, ArtifactTreeSnapshot
    from daydream.artifacts.storage import PrivateWorkspaceOwner
    from daydream.backends import Backend
    from daydream.backends.openai_compat import OneShotConfig
    from daydream.committed_review_model import Settings
    from daydream.committed_review_prompts import ReviewGuidance
    from daydream.evidence.recorder import EvidenceRecorder
    from daydream.repository_rules import RepositoryRuleInput
    from daydream.review_precompiled import PrecompiledContextBlock
    from daydream.review_prior import PriorReviewDecisions
    from daydream.review_result import AnalyzedSubject

__all__ = ["CommittedReviewRequest", "HostedPhase", "HostedPhaseOverride", "HostedReviewPolicy", "run_committed_review"]


@dataclass(frozen=True, kw_only=True)
class _HostedPolicyOverrides:
    thinking: str | None = None
    phases: Mapping[HostedPhase, HostedPhaseOverride] = field(default_factory=dict)


@dataclass(frozen=True, kw_only=True)
class HostedReviewPolicy(_HostedPolicyOverrides):
    """Trusted operator Pi authority: isolated ``agent_dir`` config and the complete child ``environment``."""
    agent_dir: Path
    environment: Mapping[str, str] = field(repr=False, compare=False)
    output_dir: Path
    private_base: Path
    profile: ResolvedProfile
    trusted_prepared_source: bool = False
    backend: str = "pi"
    provider: str = "nous"
    model: str = "deepseek/deepseek-v4.1-flash-1214"
    telemetry: RunTelemetryIdentity | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "environment", MappingProxyType(dict(self.environment)))
        if isinstance(self.phases, Mapping):
            object.__setattr__(self, "phases", MappingProxyType(dict(self.phases)))

    def resolve(self, source: Path) -> tuple[str, dict[HostedPhase, pi_hosted.ResolvedHostedPhase]]:
        """Validate authority, roots, phase overrides and registry before source preparation."""
        pi_hosted.validate_hosted_policy(trusted_prepared_source=self.trusted_prepared_source, backend=self.backend,
                                         profile_valid=isinstance(self.profile, ResolvedProfile),
                                         telemetry_valid=isinstance(self.telemetry, RunTelemetryIdentity | None),
                                         roots=(source, self.agent_dir, self.output_dir, self.private_base))
        thinking = pi_hosted.resolve_hosted_thinking(self.thinking, self.environment)
        resolved = pi_hosted.resolve_hosted_phases(provider=self.provider, model=self.model, thinking=thinking,
                                                   overrides=self.phases)
        pi_hosted.check_hosted_registry(
            self.agent_dir, ((self.provider, self.model), *((s.provider, s.model) for s in resolved.values())))
        return thinking, resolved


@dataclass(frozen=True, kw_only=True)
class _CommittedAcceleration:
    precompiled_context: Sequence[PrecompiledContextBlock] = ()
    prior_decisions: PriorReviewDecisions | None = None
    one_shot: OneShotConfig | None = None


@dataclass(frozen=True)
class CommittedReviewRequest(RequestedOutputs, _CommittedAcceleration):
    """Select pinned committed or final working source; no edit or external posting authority."""
    source: Path
    base: str
    spec: RunSpec = field(default_factory=lambda: RunSpec(models=ModelChoice(backend="pi")))
    hosted_policy: HostedReviewPolicy | None = None
    immutable_input: ImmutableReviewInput | None = None
    immutable_bundle: Path | None = None
    local: bool = False
    operator_instructions: str | None = field(default=None, repr=False)
    repository_rules: Sequence[RepositoryRuleInput] | None = field(default=None, repr=False)
    prepared_source: snapshot.IsolatedRepo | None = field(default=None, kw_only=True)


async def run_committed_review(request: CommittedReviewRequest) -> CommittedReviewResult:
    """Review selected local/committed source or a validated trusted immutable envelope in its own traced run."""
    started = clock.monotonic()
    if type(request.local) is not bool:
        raise ValueError("committed review local must be a boolean")
    request.requested()
    if request.local and (request.immutable_input is not None or request.hosted_policy is not None):
        raise ValueError("local captured review requires ordinary local source, without hosted/immutable authority")
    guidance = validate_review_guidance(request.operator_instructions, request.repository_rules)
    acceleration = validate_acceleration(request.precompiled_context, request.prior_decisions, request.one_shot)
    hosted = request.hosted_policy
    if hosted is not None and not isinstance(hosted.telemetry, RunTelemetryIdentity | None):
        raise UnsupportedHostedPolicy("Hosted review telemetry must be a RunTelemetryIdentity or None")
    telemetry = effective_telemetry(None if hosted is None else hosted.telemetry, request.spec.evidence.telemetry)
    observability = request.spec.evidence.observability
    trace_config = resolve_observability_config() if observability is None else observability
    async with trace_run(trace_config, resolve_run_context().hooks.trace_exporters, flow="committed-review",
                         telemetry=telemetry) as run:
        result = await _review_request(request, started=started, guidance=guidance, acceleration=acceleration)
        # As the deep flow's exit: failed analysis or uninstalled output fails the run.
        failed = not result.output_installed or result.sealed.terminal_result.analysis_state == "failed"
        run.finish(int(failed), error_type=result.output_error or "DaydreamError")
        return result


async def _review_request(request: CommittedReviewRequest, *, started: float, guidance: ReviewGuidance,
                          acceleration: ReviewAcceleration) -> CommittedReviewResult:
    immutable, hosted = request.immutable_input, request.hosted_policy
    if immutable is None:
        if request.immutable_bundle is not None or request.prepared_source is not None:
            what = "immutable bundle" if request.immutable_bundle is not None else "prepared_source"
            raise ValueError(f"{what} requires a versioned immutable input")
        return await _Run(request, started, guidance, acceleration).review()
    if not isinstance(immutable, ImmutableReviewInput):
        raise ValueError("immutable_input requires a validated ImmutableReviewInput")  # noqa: TRY004 -- public contract
    if hosted is None:
        raise UnsupportedHostedPolicy("immutable review requires explicit HostedReviewPolicy authority")
    return await _review_immutable(request, immutable, hosted, started=started, guidance=guidance,
                                   acceleration=acceleration)


async def _review_immutable(request: CommittedReviewRequest, immutable: ImmutableReviewInput,
                            hosted: HostedReviewPolicy, *, started: float, guidance: ReviewGuidance,
                            acceleration: ReviewAcceleration) -> CommittedReviewResult:
    if request.prepared_source is not None and request.immutable_bundle is not None:
        raise ValueError("pass either immutable_bundle or prepared_source, not both")
    source = request.source.resolve(strict=True)
    hosted_resolved = hosted.resolve(source)  # Authority admission precedes all source preparation and native work.
    if request.base != immutable.to_dict()["materialization"]["requested_base_sha"]:
        raise ValueError("immutable request base differs from materialized requested base")
    if (prep := request.prepared_source) is not None:
        if not isinstance(prep, snapshot.IsolatedRepo):
            raise ValueError("prepared_source requires a validated IsolatedRepo")
        snapshot.validate_prepared_immutable_source(prep, source, immutable, private_base=hosted.private_base)
        return await _Run(request, started, guidance, acceleration, prep, hosted_resolved).review()
    dest = hosted.private_base / "immutable-inputs" / str(uuid.uuid4())
    with snapshot.prepare_immutable_source(source, immutable, dest, bundle=request.immutable_bundle,
                                           environment=hosted.environment) as prepared:
        return await _Run(request, started, guidance, acceleration, prepared, hosted_resolved).review()


@dataclass
class _Outputs:
    report: Path
    result: Path
    summary: Path
    findings: Path | None = None
    run_record: tuple[Path, Path] | None = None

    @classmethod
    def register(cls, session: ArtifactSession, hosted: HostedReviewPolicy | None, *, immutable: bool) -> _Outputs:
        if hosted is None:
            return cls(session.review_output, session.daydream_dir / "committed-review.json",
                       session.daydream_dir / "review-summary.json")
        paths = [session.register_destination(hosted.output_dir / name).write_path for name in (
            "review-output.md", "committed-review.json", "review-summary.json", "run-record.jsonl",
            partial_document_path(Path("run-record.jsonl")).name)]
        findings = session.register_destination(hosted.output_dir / "findings.json").write_path if immutable else None
        return cls(paths[0], paths[1], paths[2], findings, (paths[3], paths[4]))


@dataclass(frozen=True)
class _Staged:
    program: review_planning.ReviewProgram
    session: ArtifactSession
    outputs: _Outputs
    capture: RunWriteCapture
    run_session: RunSession
    recorder: EvidenceRecorder
    captured: snapshot.IsolatedRepo


class _Run:
    """One committed review on its own workspace, artifact session, recorder and backends."""

    def __init__(self, request: CommittedReviewRequest, started: float, guidance: ReviewGuidance,
                 acceleration: ReviewAcceleration, prepared: snapshot.IsolatedRepo | None = None,
                 hosted_resolved: tuple[str, dict[HostedPhase, pi_hosted.ResolvedHostedPhase]] | None = None) -> None:
        self.request, self.started, self.guidance = request, started, guidance
        self.acceleration, self.prepared = acceleration, prepared
        self.hosted, self.source = request.hosted_policy, request.source.resolve(strict=True)
        self._hosted_resolved = (hosted_resolved if hosted_resolved is not None
                                 else None if self.hosted is None else self.hosted.resolve(self.source))
        self.backends: dict[str, Backend] = {}
        self.inputs: dict[str, BackendExecutionInput] = {}
        self.raised: asyncio.CancelledError | UnsupportedHostedPolicy | None = None
        self.models: ModelPolicy

    def _configuration(self) -> tuple[RepoConfig, RunSpec, ResolvedProfile]:
        spec, hosted = self.request.spec, self.hosted
        if hosted is None:
            repo = load_repo_config(self.source)
            profile = spec.review.profile or resolve_profile(
                explicit_path=None if spec.review.profile_path is None else str(spec.review.profile_path),
                repo_path=repo.review_profile, repo_root=self.source)
            _refuse_external_routes(spec)
            return repo, spec, profile
        assert self._hosted_resolved is not None
        telemetry = effective_telemetry(hosted.telemetry, spec.evidence.telemetry)
        thinking, resolved = self._hosted_resolved
        discovery, challenge = resolved["discovery"], resolved["challenge"]
        repo = RepoConfig(backend=hosted.backend, model=hosted.model, reasoning_effort=thinking, phases={
            "review": PhaseSettings(model=discovery.model, reasoning_effort=discovery.thinking),
            "arbiter": PhaseSettings(model=challenge.model, reasoning_effort=challenge.thinking)})
        spec = RunSpec(models=ModelChoice(backend=hosted.backend),
                       evidence=run_spec.EvidenceOptions(telemetry=telemetry))
        return repo, spec, ResolvedProfile(deepcopy(hosted.profile.profile), "operator")

    async def _bind_hosted(self, hosted: HostedReviewPolicy, settings: Settings, finish: float) -> None:
        assert self._hosted_resolved is not None
        thinking, resolved = self._hosted_resolved
        settings["hosted_policy"] = pi_hosted.hosted_policy_settings(
            backend=hosted.backend, provider=hosted.provider, model=hosted.model, thinking=thinking, resolved=resolved)
        for kind, spec in resolved.items():
            execution = self.inputs[kind] = pi_hosted.hosted_phase_execution_input(
                hosted.environment, hosted.agent_dir, spec)
            backend = create_backend(hosted.backend, spec.model, reasoning_effort=spec.thinking,
                                     execution_input=execution, cwd=self.source)
            review_planning.bind_native_context(settings, kind, pi_hosted.HOSTED_PHASE_LABELS.get(kind, kind),
                                                hosted.backend, backend, self.source)
            self.backends[kind] = backend
            await review_planning.validate_hosted(backend, finish)

    async def _bind(self, models: ModelPolicy, settings: Settings, finish: float) -> None:
        hosted = self.hosted
        await (self._bind_standard(models, settings) if hosted is None else self._bind_hosted(hosted, settings, finish))
        await review_planning.bind_optional_fast_backends(
            models, settings, self.backends, self.source, env=None if hosted is None else hosted.environment,
            hosted=None if hosted is None else (self.inputs, finish))

    async def _bind_standard(self, models: ModelPolicy, settings: Settings) -> None:
        for kind, phase in review_planning.REVIEW_PHASES:
            name = models.backend(phase)
            try:
                self.inputs[kind] = BackendExecutionInput.from_environment(dict(os.environ), backend=name)
            except ValueError:
                raise ValueError(review_planning.host_tools_refusal(kind, name)) from None
            backend = resolve_backend(models, phase, cwd=self.source, execution_input=self.inputs[kind])
            review_planning.bind_native_context(settings, kind, phase, name, backend, self.source)
            self.backends[kind] = backend

    async def _work(self, lifetime: AsyncExitStack, spec: RunSpec, owner: PrivateWorkspaceOwner, run_id: str,
                    historical: dict[str, str] | None) -> tuple[WorkContext, WorkContext, dict[str, str] | None]:
        if self.prepared is not None:
            assert self.request.immutable_input is not None
            local, prep = self.request.immutable_input.to_dict()["materialization"], self.prepared
            work = WorkContext(repo=prep.root, source=prep.root, base_branch=local["requested_base_sha"],
                               base_sha=local["comparison_base_sha"], head_branch=None, head_sha=local["head_sha"],
                               run_id=run_id, captured_source=prep)
            return work, work, historical
        original = await lifetime.enter_async_context(open_workspace(
            self.source, WorkspaceRequest(base=self.request.base), private_owner=owner))
        assert original.head_sha is not None
        assert original.base_sha is not None
        author = spec.review.author  # Bounded before any source preparation.
        if author is not None and author.for_head(original.head_sha).strip():
            historical = {"context": author.description}  # Opaque author text, with no title/body split invented.
        root = storage.operational_worktree_root(owner) / run_id
        captured = snapshot.capture_source(self.source, root, base_sha=original.base_sha, head_sha=original.head_sha,
                                           local=self.request.local, exclude=list(spec.review.ignore_paths))
        lifetime.callback(review_planning.remove_capture, captured)
        return original, replace(original, repo=root, run_id=run_id, captured_source=captured), historical

    async def review(self) -> CommittedReviewResult:
        """Review a pinned detached worktree; retain concerns and interrupted coverage, then propagate cancellation."""
        repo, spec, profile = self._configuration()
        models = self.models = ModelPolicy(spec.models, repo)
        bounded_author_description(spec.review.author)
        settings = review_planning.review_settings(profile)
        await self._bind(models, settings, self.started + profile.profile.pipeline.review_wall_budget_s)
        async with AsyncExitStack() as lifetime:
            staged = await self._stage(lifetime, repo, spec, profile, settings)
            try:
                return self._finalize(staged)
            finally:
                # Successful publication precedes session teardown; a failed installation leaves prior bytes intact.
                if self.raised is not None:
                    raise self.raised

    async def _stage(self, lifetime: AsyncExitStack, repo: RepoConfig, spec: RunSpec, profile: ResolvedProfile,
                     settings: Settings) -> _Staged:
        request, hosted, prep = self.request, self.hosted, self.prepared
        target, historical = self._provenance(spec)
        owner = storage.resolve_private_workspace_owner(
            self.source if prep is None else prep.root, base=None if hosted is None else hosted.private_base,
            git=None if prep is None else prep.git)
        run_id = str(uuid.uuid4())
        original, work, historical = await self._work(lifetime, spec, owner, run_id, historical)
        lifetime.enter_context(bind_run_context(RunContext(
            InteractionPolicy(interactive=False, quiet=spec.presentation.quiet), hooks=resolve_run_context().hooks)))
        hosted_out = None if hosted is None else hosted.output_dir
        session = await lifetime.enter_async_context(open_artifact_session(
            work.checkout, session_id=run_id, owner=owner, retained_runs=repo.retained_runs,
            # A captured review's model works in its private capture, never in the checkout.
            publication=PublicCheckoutTarget(hide_during_run=False) if hosted_out is None
            else HostedOutputDir(hosted_out)))
        trajectory = session.register_trajectory_output(None if hosted_out is None else hosted_out / RUN_DOCUMENT_NAME)
        capture = RunWriteCapture(session_id=run_id)
        artifacts = RunArtifacts(session, owner, trajectory, capture, execution_input=self.inputs["discovery"])
        captured = work.captured_source
        assert captured is not None
        diff_path = session.write_review_input(work.repo, Path("committed/diff.patch"), captured.diff)
        imm, change = request.immutable_input, ReviewChange(diff_path, list(captured.files))
        run_session = RunSession(spec=spec, repo=repo, work=work, profile=profile, backends=BackendPool(self.models),
                                 target=target, artifacts=session, owner=owner)
        staged: _Staged | None = None
        try:
            async with open_recorder(run_session, artifacts, DaydreamRunFlow.COMMITTED_REVIEW,
                                     immutable_input=None if imm is None else imm.to_dict()) as recorder:
                program = await review_planning.plan_review(profile, work, self.backends, settings, ReviewPlan(
                    run_id=run_id, subject=self._subject(original, captured), change=change, started=self.started,
                    historical_context=historical, immutable_input=imm, requested=request.requested(),
                    allowed_tools=None if hosted is None else HOSTED_PI_TOOLS, guidance=self.guidance,
                    system1_env=None if hosted is None else hosted.environment, acceleration=self.acceleration))
                staged = _Staged(program, session, _Outputs.register(session, hosted, immutable=imm is not None),
                                 capture, run_session, recorder, captured)
                await program.dispatch(recorder)
        except (asyncio.CancelledError, UnsupportedHostedPolicy) as exc:
            # Retain interrupted evidence; finalize admitted work before propagating cancellation or blocker.
            self.raised = exc
        finally:
            if staged is not None:
                await staged.program.quiesce()
        if staged is None:
            assert self.raised is not None
            raise self.raised
        return staged

    def _provenance(self, spec: RunSpec) -> tuple[GitHubTarget, dict[str, str] | None]:
        if self.request.immutable_input is None:
            return (GitHubTarget(repo=spec.github.slug if isinstance(spec.github, run_spec.PinnedRepo) else None,
                                 pr_number=spec.pinned_pr), None)
        provenance = self.request.immutable_input.to_dict()["provenance"]
        return (GitHubTarget(repo=provenance["repository"], pr_number=provenance["pr_number"]),
                {key: provenance[key] for key in ("title", "body", "context")})

    def _subject(self, original: WorkContext, captured: snapshot.IsolatedRepo) -> AnalyzedSubject:
        assert original.head_sha is not None
        assert original.base_sha is not None
        immutable = self.request.immutable_input
        kind: Literal["immutable", "local", "committed"] = (
            "immutable" if immutable is not None else "local" if captured.source_id is not None else "committed")
        subject = analyzed_subject(kind, original.head_sha, original.base_sha,
                                   hashlib.sha256(captured.diff.encode()).hexdigest(), source_id=captured.source_id)
        if immutable is not None and subject.diff_key != immutable.to_dict()["materialization"]["review_diff_key"]:
            raise GitError("immutable source review diff changed during preparation")
        return subject

    def _finalize(self, staged: _Staged) -> CommittedReviewResult:
        program, session, outputs, capture = staged.program, staged.session, staged.outputs, staged.capture
        sealed, output_error, installed, summary = program.seal(), None, False, None
        capture_state = ("failed" if capture.validation_error is not None else "complete" if capture.final is not None
                         else "partial" if capture.partial is not None else "failed")
        try:
            with anyio.CancelScope(shield=True):
                _require_allowance(program, "output staging")
                # A cancelled or unsupported run raises instead of returning: it hands nothing over.
                built = build_review_summary(sealed, models=self.models, recorder=staged.recorder,
                                             delivered=len(sealed.findings) if self.raised is None else 0)
                write_committed_review_output(session, sealed, report_path=outputs.report, result_path=outputs.result,
                                              summary=built, summary_path=outputs.summary)
                summary = built.model_dump(mode="json")
                if outputs.findings is not None:
                    from daydream.findings import build_committed_findings_artifact, write_findings_artifact  # noqa: PLC0415
                    write_findings_artifact(outputs.findings, build_committed_findings_artifact(
                        staged.captured.git, sealed, snapshot_diff=staged.captured.diff))
                frozen = self._freeze(sealed, staged)
                _require_allowance(program, "installation")
                session.finalize(frozen, action="publish")
                installed = True
        except Exception as exc:  # noqa: BLE001 -- recorded as the result's output error
            output_error = type(exc).__name__
        return CommittedReviewResult(canonical_json(sealed.to_dict()), installed, capture_state,
                                     output_error=output_error, summary=summary)

    def _freeze(self, sealed: SealedReview, staged: _Staged) -> ArtifactTreeSnapshot:
        session, outputs, capture = staged.session, staged.outputs, staged.capture
        selected = capture.final or capture.partial
        if outputs.run_record is None:
            return session.freeze(selected) if selected is not None else session.freeze_unproduced()
        from daydream.run_record.capture import HostedRun, stage_hosted_run_record  # noqa: PLC0415
        run = HostedRun(sealed, staged.captured.diff, staged.run_session, capture.manifest_identity, selected,
                        self.request.immutable_input, staged.program.review.provenance,
                        cancelled=isinstance(self.raised, asyncio.CancelledError),
                        unsupported=isinstance(self.raised, UnsupportedHostedPolicy),
                        capture_failed=capture.validation_error is not None)
        used_snapshot = stage_hosted_run_record(outputs.run_record[run.is_partial], run)
        if selected is None or not used_snapshot:
            return session.freeze_unproduced()
        try:
            return session.freeze(selected)
        except storage.ArtifactVisibilityError:
            if not run.is_partial:
                raise
            return session.freeze_unproduced()


def _require_allowance(program: review_planning.ReviewProgram, step: str) -> None:
    if clock.monotonic() >= program.schedule.finish:
        raise TimeoutError(f"finalization allowance exhausted before {step}")


def _refuse_external_routes(spec: RunSpec) -> None:
    if not isinstance(spec.mode, run_spec.LocalReviewMode | run_spec.PRCommentMode):
        raise ValueError("committed review requires a review-only mode")  # noqa: TRY004 -- public contract
    if spec.evidence.capture or spec.evidence.trajectory_path or isinstance(spec.archive, run_spec.DumpBundle):
        raise ValueError("committed review owns its bundle; external export routes belong to entry integration")
