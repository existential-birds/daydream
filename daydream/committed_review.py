"""Review captured source with native host tools, revision-sensitive challenge and sealed coverage.

``run_committed_review`` is the embedder entry: it binds the review's own workspace, artifact session,
recorder and backends, then plans, dispatches and seals one review (``review_planning``). A
``HostedReviewPolicy`` is trusted operator model/tool authority for the bounded native Pi entry, not
infrastructure isolation. Limits: docs/runtime.md#committed-review-requestresult.
"""
from __future__ import annotations

import asyncio
import hashlib
import os
import uuid
from contextlib import AsyncExitStack
from copy import deepcopy
from dataclasses import dataclass, field, replace
from pathlib import Path
from types import MappingProxyType
from typing import TYPE_CHECKING, Literal

import anyio

from daydream import clock
from daydream.artifacts.models import ArtifactVisibilityError, HostedOutputDir, PublicCheckoutTarget
from daydream.artifacts.session import open_artifact_session
from daydream.artifacts.workspace_owner import operational_worktree_root, resolve_private_workspace_owner
from daydream.backends import BackendExecutionInput, PiSettings
from daydream.backends.pi_hosted import HOSTED_PI_TOOLS, UnsupportedHostedPolicy
from daydream.committed_review_model import CommittedReviewResult, SealedReview
from daydream.committed_review_prompts import bounded_author_description, validate_operator_instructions
from daydream.evidence.models import RUN_DOCUMENT_NAME, DaydreamRunFlow, partial_document_path
from daydream.git.models import GitError
from daydream.git.snapshot import capture_source, prepare_immutable_source
from daydream.json_utils import canonical_json
from daydream.observability.config import resolve_observability_config
from daydream.observability.spans import trace_run
from daydream.producer_provenance import RunTelemetryIdentity
from daydream.repo_config import RepoConfig, load_repo_config
from daydream.review_output import build_review_summary, write_committed_review_output
from daydream.review_planning import (
    REVIEW_PHASES,
    bind_native_context,
    bind_optional_fast_backends,
    host_tools_refusal,
    plan_review,
    remove_capture,
    review_settings,
    validate_hosted,
)
from daydream.review_profile import ResolvedProfile, resolve_profile
from daydream.review_result import ImmutableReviewInput, analyzed_subject
from daydream.review_scheduler import ReviewChange, ReviewPlan
from daydream.run_context import InteractionPolicy, RunContext, bind_run_context, resolve_run_context
from daydream.run_session import GitHubTarget, resolve_backend
from daydream.run_spec import (
    DumpBundle,
    EvidenceOptions,
    LocalReviewMode,
    ModelChoice,
    ModelPolicy,
    PinnedRepo,
    PRCommentMode,
    RunSpec,
)
from daydream.workspace import WorkContext, WorkspaceRequest, open_workspace

if TYPE_CHECKING:
    from collections.abc import Mapping

    from daydream.artifacts.models import ArtifactTreeSnapshot, PrivateWorkspaceOwner
    from daydream.artifacts.session import ArtifactSession
    from daydream.backends import Backend
    from daydream.committed_review_model import Settings
    from daydream.committed_review_prompts import OperatorInstructions
    from daydream.evidence.recorder import EvidenceRecorder
    from daydream.git.snapshot import IsolatedRepo
    from daydream.review_planning import ReviewProgram
    from daydream.review_result import AnalyzedSubject
    from daydream.run_artifacts import _RunWriteCapture
    from daydream.run_session import RunSession


@dataclass(frozen=True, kw_only=True)
class HostedReviewPolicy:
    """Operator-owned inputs; never derive these from reviewed content or ambient state.

    ``agent_dir`` is an isolated native configuration directory holding only approved provider/authentication
    configuration and inert settings; credentials remain live for native refresh. ``environment`` is the
    complete child environment, including its trusted PATH and credential variables. Host outputs and private
    diagnostics use disjoint operator-selected roots.
    """

    agent_dir: Path
    environment: Mapping[str, str] = field(repr=False, compare=False)
    output_dir: Path
    private_base: Path
    profile: ResolvedProfile
    trusted_prepared_source: bool = False
    backend: str = "pi"
    provider: str = "nous"
    model: str = "deepseek/deepseek-v4.1-flash-1017"
    telemetry: RunTelemetryIdentity | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "environment", MappingProxyType(dict(self.environment)))

    def _refusal(self, source: Path) -> str | None:
        roots = (source, self.agent_dir, self.output_dir, self.private_base)
        identity: tuple[object, ...] = (self.provider, self.model)
        checks = (
            (self.trusted_prepared_source is not True,
             "Hosted review requires trusted_prepared_source=True: the operator must prepare and audit source staging "
             "before invoking this API. Legacy requests additionally require audited Git configuration, checkout "
             "hooks and filters; immutable requests use the inert Git owner."),
            (self.backend != "pi",
             "Hosted review supports only Pi; select the supported operator policy without switching harnesses."),
            (any(not isinstance(value, str) or not value.strip() for value in identity),
             "Hosted review requires nonblank operator-selected provider and model strings"),
            (any(not path.is_absolute() or path.resolve() != path for path in roots),
             "Hosted source/configuration/output/private roots must be canonical absolute paths"),
            (any(a.is_relative_to(b) or b.is_relative_to(a) for i, a in enumerate(roots) for b in roots[i + 1:]),
             "Hosted source, configuration, output and private roots must be disjoint"),
            (not self.agent_dir.is_dir(), "Hosted agent_dir must be an existing directory; prepare isolated operator "
             "configuration before review"),
            (self.output_dir.exists() or self.output_dir.is_symlink(),
             "Hosted output_dir must be initially absent; select a unique run destination"),
            (not isinstance(self.profile, ResolvedProfile),
             "Hosted review requires an explicitly resolved operator profile"),
            (not isinstance(self.telemetry, RunTelemetryIdentity | None),
             "Hosted review telemetry must be a RunTelemetryIdentity or None"),
        )
        return next((message for failed, message in checks if failed), None)

    def execution_input(self, source: Path) -> BackendExecutionInput:
        """Validate authority before source preparation and freeze native dispatch inputs."""
        refusal = self._refusal(source)
        if refusal is not None:
            raise UnsupportedHostedPolicy(refusal)
        environment = {**self.environment, "HOME": str(self.agent_dir), "PI_CODING_AGENT_DIR": str(self.agent_dir),
                       "PI_PROVIDER": self.provider}
        execution = BackendExecutionInput.from_environment(environment, backend="pi")
        assert isinstance(execution.settings, PiSettings)
        return replace(execution, settings=replace(execution.settings, hosted_read_only=True))


@dataclass(frozen=True)
class CommittedReviewRequest:
    """Select pinned committed or final working source; no edit or external posting authority."""

    source: Path
    base: str
    spec: RunSpec = field(default_factory=lambda: RunSpec(models=ModelChoice(backend="pi")))
    hosted_policy: HostedReviewPolicy | None = None
    immutable_input: ImmutableReviewInput | None = None
    immutable_bundle: Path | None = None
    local: bool = False
    change_summary: bool = False
    risk: bool = False
    operator_instructions: str | None = field(default=None, repr=False)


async def run_committed_review(request: CommittedReviewRequest) -> CommittedReviewResult:
    """Review selected local/committed source or a validated trusted immutable envelope in its own traced run."""
    started = clock.monotonic()
    if any(type(flag) is not bool for flag in (request.local, request.change_summary, request.risk)):
        raise ValueError("committed review local, change_summary and risk must be booleans")
    if request.local and (request.immutable_input is not None or request.hosted_policy is not None):
        raise ValueError("local captured review requires ordinary local source, without hosted/immutable authority")
    operator = validate_operator_instructions(request.operator_instructions)
    observability = request.spec.evidence.observability
    async with trace_run(resolve_observability_config() if observability is None else observability,
                         resolve_run_context().hooks.trace_exporters, flow="committed-review") as run:
        result = await _review_request(request, started=started, operator=operator)
        # As the deep flow's exit: failed analysis or uninstalled output fails the run.
        failed = not result.output_installed or result.sealed.terminal_result.analysis_state == "failed"
        run.finish(int(failed), error_type=result.output_error or "DaydreamError")
        return result


async def _review_request(request: CommittedReviewRequest, *, started: float,
                          operator: OperatorInstructions | None) -> CommittedReviewResult:
    immutable, hosted = request.immutable_input, request.hosted_policy
    if immutable is None:
        if request.immutable_bundle is not None:
            raise ValueError("immutable bundle requires a versioned immutable input")
        return await _Run(request, started, operator).review()
    if not isinstance(immutable, ImmutableReviewInput):
        raise ValueError("immutable_input requires a validated ImmutableReviewInput")  # noqa: TRY004 -- public contract
    if hosted is None:
        raise UnsupportedHostedPolicy("immutable review requires explicit HostedReviewPolicy authority")
    source = request.source.resolve(strict=True)
    hosted.execution_input(source)  # Authority admission precedes all source preparation and native work.
    if request.base != immutable.to_dict()["materialization"]["requested_base_sha"]:
        raise ValueError("immutable request base differs from materialized requested base")
    # With a bundle, only Git storage is written here and the materialized source is reviewed in place.
    with prepare_immutable_source(source, immutable, hosted.private_base / "immutable-inputs" / str(uuid.uuid4()),
                                  bundle=request.immutable_bundle, environment=hosted.environment) as prepared:
        return await _Run(request, started, operator, prepared).review()


@dataclass
class _Outputs:
    """Where one run stages its report, sealed result, summary and hosted-only records."""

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
        # The session created the hosted directory; every output there is published at finalization.
        paths = [session.register_destination(hosted.output_dir / name).write_path for name in (
            "review-output.md", "committed-review.json", "review-summary.json", "run-record.jsonl",
            partial_document_path(Path("run-record.jsonl")).name)]
        findings = session.register_destination(hosted.output_dir / "findings.json").write_path if immutable else None
        return cls(paths[0], paths[1], paths[2], findings, (paths[3], paths[4]))


@dataclass(frozen=True)
class _Staged:
    program: ReviewProgram
    session: ArtifactSession
    outputs: _Outputs
    capture: _RunWriteCapture
    run_session: RunSession
    recorder: EvidenceRecorder
    diff: str


class _Run:
    """One committed review on its own workspace, artifact session, recorder and backends."""

    def __init__(self, request: CommittedReviewRequest, started: float, operator: OperatorInstructions | None,
                 prepared: IsolatedRepo | None = None) -> None:
        self.request, self.started, self.operator, self.prepared = request, started, operator, prepared
        self.hosted = request.hosted_policy
        self.source = request.source.resolve(strict=True)
        self.hosted_input = None if self.hosted is None else self.hosted.execution_input(self.source)
        self.backends: dict[str, Backend] = {}
        self.inputs: dict[str, BackendExecutionInput] = {}
        # The cancellation or hosted-policy refusal that ended dispatch, raised once output is finalized.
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
        assert self.hosted_input is not None
        if None not in (hosted.telemetry, spec.evidence.telemetry) and hosted.telemetry != spec.evidence.telemetry:
            raise ValueError("conflicting telemetry identities on hosted_policy and spec.evidence")
        settings = self.hosted_input.settings
        thinking = (settings.thinking if isinstance(settings, PiSettings) else None) or "high"
        spec = RunSpec(models=ModelChoice(backend=hosted.backend, model=hosted.model, reasoning_effort=thinking),
                       evidence=EvidenceOptions(telemetry=hosted.telemetry or spec.evidence.telemetry))
        return RepoConfig(), spec, ResolvedProfile(deepcopy(hosted.profile.profile), "operator")

    async def _bind(self, models: ModelPolicy, settings: Settings) -> None:
        hosted = self.hosted
        if hosted is not None:
            settings["hosted_policy"] = {"name": "pi-read-only-v2", "backend": hosted.backend,
                                         "provider": hosted.provider, "model": hosted.model,
                                         "tools": [*sorted(HOSTED_PI_TOOLS)], "trusted_prepared_source": True}
        for kind, phase in REVIEW_PHASES:
            name = models.backend(phase)
            try:
                self.inputs[kind] = self.hosted_input or BackendExecutionInput.from_environment(
                    dict(os.environ), backend=name)
            except ValueError:
                raise ValueError(host_tools_refusal(kind, name)) from None
            backend = resolve_backend(models, phase, cwd=self.source, execution_input=self.inputs[kind])
            bind_native_context(settings, kind, phase, name, backend, self.source)
            self.backends[kind] = backend
            if hosted is not None:
                await validate_hosted(backend)
        await bind_optional_fast_backends(models, settings, self.backends, self.source,
                                          env=None if hosted is None else hosted.environment,
                                          hosted_input=self.hosted_input)

    async def _work(self, lifetime: AsyncExitStack, spec: RunSpec, owner: PrivateWorkspaceOwner, run_id: str,
                    historical: dict[str, str] | None) -> tuple[WorkContext, WorkContext, dict[str, str] | None]:
        """The original checkout and the captured (or prepared immutable) work tree the model reads."""
        if self.prepared is not None:
            assert self.request.immutable_input is not None
            local = self.request.immutable_input.to_dict()["materialization"]
            work = WorkContext(repo=self.prepared.root, source=self.prepared.root,
                               base_branch=local["requested_base_sha"], base_sha=local["comparison_base_sha"],
                               head_branch=None, head_sha=local["head_sha"], run_id=run_id,
                               captured_source=self.prepared)
            return work, work, historical
        original = await lifetime.enter_async_context(open_workspace(
            self.source, WorkspaceRequest(base=self.request.base), private_owner=owner))
        assert original.head_sha is not None
        assert original.base_sha is not None
        author = spec.review.author  # Bounded before any source preparation.
        if author is not None and author.for_head(original.head_sha).strip():
            historical = {"context": author.description}  # Opaque author text, with no title/body split invented.
        root = operational_worktree_root(owner) / run_id
        captured = capture_source(self.source, root, base_sha=original.base_sha, head_sha=original.head_sha,
                                  local=self.request.local, exclude=list(spec.review.ignore_paths))
        lifetime.callback(remove_capture, captured)
        return original, replace(original, repo=root, run_id=run_id, captured_source=captured), historical

    async def review(self) -> CommittedReviewResult:
        """Review a pinned detached worktree; retain concerns and interrupted coverage, then propagate cancellation."""
        repo, spec, profile = self._configuration()
        models = self.models = ModelPolicy(spec.models, repo)
        bounded_author_description(spec.review.author)
        settings = review_settings(profile)
        await self._bind(models, settings)
        async with AsyncExitStack() as lifetime:
            staged = await self._stage(lifetime, repo, spec, profile, settings)
            try:
                async with staged.recorder:
                    await staged.program.dispatch(staged.recorder)
            except (asyncio.CancelledError, UnsupportedHostedPolicy) as exc:
                # Recorder exit retained interrupted native evidence; admitted work and independent output and
                # capture outcomes are finalized before the caller receives the cancellation or blocker.
                self.raised = exc
            finally:
                await staged.program.quiesce()
            try:
                return self._finalize(staged)
            finally:
                # Successful publication precedes session teardown; a failed installation leaves prior bytes intact.
                if self.raised is not None:
                    raise self.raised

    async def _stage(self, lifetime: AsyncExitStack, repo: RepoConfig, spec: RunSpec, profile: ResolvedProfile,
                     settings: Settings) -> _Staged:
        """Capture source, open the artifact session and recorder, and plan the review inside ``lifetime``."""
        from daydream.run_artifacts import _RunArtifacts, _RunWriteCapture, open_recorder  # noqa: PLC0415
        from daydream.run_session import BackendPool, RunSession  # noqa: PLC0415

        request, hosted = self.request, self.hosted
        target, historical = self._provenance(spec)
        owner = resolve_private_workspace_owner(self.source if self.prepared is None else self.prepared.root,
                                                base=None if hosted is None else hosted.private_base,
                                                git=None if self.prepared is None else self.prepared.git)
        run_id = str(uuid.uuid4())
        original, work, historical = await self._work(lifetime, spec, owner, run_id, historical)
        lifetime.enter_context(bind_run_context(RunContext(
            InteractionPolicy(interactive=False, quiet=spec.presentation.quiet), hooks=resolve_run_context().hooks)))
        session = await lifetime.enter_async_context(open_artifact_session(
            work.checkout, session_id=run_id, owner=owner, retained_runs=repo.retained_runs,
            # A captured review's model works in its private capture, never in the checkout.
            publication=PublicCheckoutTarget(hide_during_run=False) if hosted is None
            else HostedOutputDir(hosted.output_dir)))
        trajectory = session.register_trajectory_output(
            None if hosted is None else hosted.output_dir / RUN_DOCUMENT_NAME)
        capture = _RunWriteCapture(session_id=run_id)
        artifacts = _RunArtifacts(session, owner, trajectory, capture, execution_input=self.inputs["discovery"])
        subject, diff = self._subject(original, work)
        captured_files = work.captured_source.files if work.captured_source is not None else ()
        diff_path = session.write_review_input(work.repo, Path("committed/diff.patch"), diff)
        requested = frozenset(name for name, on in (("change_summary", request.change_summary),
                                                    ("risk", request.risk)) if on)
        program = await plan_review(profile, work, self.backends, settings, ReviewPlan(
            run_id=run_id, subject=subject, change=ReviewChange(diff_path, list(captured_files)),
            started=self.started, historical_context=historical, immutable_input=request.immutable_input,
            allowed_tools=None if hosted is None else HOSTED_PI_TOOLS, requested=requested,
            system1_env=None if hosted is None else hosted.environment, operator=self.operator))
        run_session = RunSession(spec=spec, repo=repo, work=work, profile=profile, backends=BackendPool(self.models),
                                 target=target, artifacts=session, owner=owner)
        recorder = open_recorder(run_session, artifacts, DaydreamRunFlow.COMMITTED_REVIEW,
                                 immutable_input=None if request.immutable_input is None
                                 else request.immutable_input.to_dict())
        outputs = _Outputs.register(session, hosted, immutable=request.immutable_input is not None)
        return _Staged(program, session, outputs, capture, run_session, recorder, diff)

    def _provenance(self, spec: RunSpec) -> tuple[GitHubTarget, dict[str, str] | None]:
        """The pull request a review names, and an immutable input's captured author text."""
        if self.request.immutable_input is None:
            pinned = spec.github.slug if isinstance(spec.github, PinnedRepo) else None
            return GitHubTarget(repo=pinned, pr_number=spec.pinned_pr), None
        provenance = self.request.immutable_input.to_dict()["provenance"]
        return (GitHubTarget(repo=provenance["repository"], pr_number=provenance["pr_number"]),
                {key: provenance[key] for key in ("title", "body", "context")})

    def _subject(self, original: WorkContext, work: WorkContext) -> tuple[AnalyzedSubject, str]:
        """The analyzed subject and its captured diff; an immutable source must still match its materialization."""
        captured = work.captured_source
        if original.head_sha is None or original.base_sha is None or captured is None:
            raise GitError("captured review source is missing its pinned revisions")
        immutable = self.request.immutable_input
        kind: Literal["immutable", "local", "committed"] = (
            "immutable" if immutable is not None else "local" if captured.source_id is not None else "committed")
        subject = analyzed_subject(kind, original.head_sha, original.base_sha,
                                   hashlib.sha256(captured.diff.encode()).hexdigest(), source_id=captured.source_id)
        if self.prepared is not None and immutable is not None and (
                subject.head_sha, subject.merge_base_sha, subject.diff_key) != tuple(
                immutable.to_dict()["materialization"][key] for key in ("head_sha", "comparison_base_sha",
                                                                        "review_diff_key")):
            raise GitError("immutable source review diff changed during preparation")
        return subject, captured.diff

    def _finalize(self, staged: _Staged) -> CommittedReviewResult:
        program, session, outputs, capture = staged.program, staged.session, staged.outputs, staged.capture
        sealed = program.seal()
        output_error, installed, summary = None, False, None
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
                if outputs.findings is not None and (captured := staged.run_session.work.captured_source) is not None:
                    from daydream.findings import build_committed_findings_artifact, write_findings_artifact  # noqa: PLC0415

                    write_findings_artifact(outputs.findings, build_committed_findings_artifact(
                        captured.git, sealed, snapshot_diff=staged.diff))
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
        from daydream.run_record.hosted import HostedRun, stage_hosted_run_record  # noqa: PLC0415

        run = HostedRun(sealed, staged.diff, staged.run_session, capture.manifest_identity, selected,
                        self.request.immutable_input, staged.program.review.provenance,
                        cancelled=isinstance(self.raised, asyncio.CancelledError),
                        unsupported=isinstance(self.raised, UnsupportedHostedPolicy),
                        capture_failed=capture.validation_error is not None)
        used_snapshot = stage_hosted_run_record(outputs.run_record[run.is_partial], run)
        if selected is None or not used_snapshot:
            return session.freeze_unproduced()
        try:
            return session.freeze(selected)
        except ArtifactVisibilityError:
            if not run.is_partial:
                raise
            return session.freeze_unproduced()


def _require_allowance(program: ReviewProgram, step: str) -> None:
    if clock.monotonic() >= program.finish:
        raise TimeoutError(f"finalization allowance exhausted before {step}")


def _refuse_external_routes(spec: RunSpec) -> None:
    """Committed review is review-only and owns its bundle; export routes belong to entry integration."""
    if not isinstance(spec.mode, LocalReviewMode | PRCommentMode):
        raise ValueError("committed review requires a review-only mode")  # noqa: TRY004 -- public contract
    evidence = spec.evidence
    if evidence.capture or evidence.trajectory_path or isinstance(spec.archive, DumpBundle):
        raise ValueError("committed review owns its bundle; external export routes belong to entry integration")
