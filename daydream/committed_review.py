"""Review captured source with native host tools, revision-sensitive challenge and sealed coverage.

``run_committed_review`` is the embedder entry: it binds the review's own workspace, artifact session,
recorder and backends, then plans (``review_planning``), dispatches (``review_scheduler``) and seals
(``review_seal``) one review. Limits: docs/runtime.md#committed-review-requestresult.
"""
from __future__ import annotations

import asyncio
import hashlib
import os
import shutil
import uuid
from contextlib import AsyncExitStack
from copy import deepcopy
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import TYPE_CHECKING, Literal

import anyio

from daydream import agent, clock
from daydream.artifacts.models import ArtifactVisibilityError, HostedOutputDir, PublicCheckoutTarget
from daydream.artifacts.session import open_artifact_session
from daydream.artifacts.workspace_owner import operational_worktree_root, resolve_private_workspace_owner
from daydream.backends import BackendExecutionInput
from daydream.committed_review_model import CommittedReviewResult, SealedReview
from daydream.committed_review_prompts import OperatorInstructions, validate_operator_instructions
from daydream.committed_review_telemetry import resolve_telemetry
from daydream.evidence.models import RUN_DOCUMENT_NAME, DaydreamRunFlow, partial_document_path
from daydream.git.models import GitError
from daydream.git.snapshot import IsolatedRepo, capture_source, prepare_immutable_source
from daydream.hosted_review import HOSTED_PI_TOOLS, HostedReviewPolicy, UnsupportedHostedPolicy, hosted_thinking
from daydream.immutable_review import HISTORICAL_CONTEXT_MAX_BYTES, ImmutableReviewInput
from daydream.json_utils import canonical_json
from daydream.observability.config import resolve_observability_config
from daydream.observability.spans import trace_run
from daydream.prompt_budget import truncate_utf8_to_budget
from daydream.repo_config import RepoConfig, load_repo_config
from daydream.review_output import build_review_summary, write_committed_review_output
from daydream.review_planning import (
    REVIEW_PHASES,
    bind_native_context,
    bind_optional_fast_backends,
    host_tools_refusal,
    plan_review,
    review_settings,
    validate_hosted,
)
from daydream.review_profile import ResolvedProfile, resolve_profile
from daydream.review_result import analyzed_subject
from daydream.review_scheduler import ReviewChange, ReviewPlan
from daydream.run_context import InteractionPolicy, RunContext, bind_run_context, resolve_run_context
from daydream.run_session import GitHubTarget, resolve_backend
from daydream.run_spec import (
    DumpBundle,
    EvidenceOptions,
    FrozenAuthorDescription,
    LocalReviewMode,
    ModelChoice,
    ModelPolicy,
    PinnedRepo,
    PRCommentMode,
    RunSpec,
)
from daydream.workspace import WorkContext, open_workspace

if TYPE_CHECKING:
    from daydream.artifacts.models import ArtifactTreeSnapshot, PrivateWorkspaceOwner
    from daydream.artifacts.session import ArtifactSession
    from daydream.backends import Backend
    from daydream.committed_review_model import Settings
    from daydream.evidence.recorder import EvidenceRecorder
    from daydream.review_planning import ReviewProgram
    from daydream.review_result import AnalyzedSubject
    from daydream.run_artifacts import _RunWriteCapture
    from daydream.run_session import RunSession

__all__ = ["CommittedReviewRequest", "CommittedReviewResult", "bounded_author_description", "fit_author_context",
           "run_committed_review"]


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

    @property
    def requested(self) -> frozenset[str]:
        return frozenset(name for name, on in (("change_summary", self.change_summary), ("risk", self.risk)) if on)


def bounded_author_description(author: FrozenAuthorDescription | None) -> FrozenAuthorDescription | None:
    """Refuse embedder-supplied author text over its UTF-8 bound before any source preparation."""
    if author is not None and len(author.description.encode()) > HISTORICAL_CONTEXT_MAX_BYTES:
        raise ValueError("frozen author description exceeds its encoded UTF-8 bound")
    return author


def fit_author_context(text: str) -> str:
    """Keep the longest prefix of host-fetched author text that fits the UTF-8 bound, saying what was kept.

    A pull request's author cannot avoid review with a long description: it is cut, never refused.
    """
    total, bound = len(text.encode()), HISTORICAL_CONTEXT_MAX_BYTES
    if total <= bound:
        return text
    marker = "\n[author description truncated by the host: first {} of " + f"{total} UTF-8 bytes]"
    # The kept count has the bound's digits, so the marker sized with the bound is the marker sent.
    prefix = truncate_utf8_to_budget(text, bound - len(marker.format(bound).encode()))
    return prefix + marker.format(len(prefix.encode()))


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
    if request.immutable_input is None:
        if request.immutable_bundle is not None:
            raise ValueError("immutable bundle requires a versioned immutable input")
        return await _Run(request, started, operator).review()
    if not isinstance(request.immutable_input, ImmutableReviewInput):
        raise ValueError("immutable_input requires a validated ImmutableReviewInput")  # noqa: TRY004 -- public contract
    if request.hosted_policy is None:
        raise UnsupportedHostedPolicy("immutable review requires explicit HostedReviewPolicy authority")
    source = request.source.resolve(strict=True)
    # Authority admission precedes all source preparation and native work.
    request.hosted_policy.execution_input(source)
    if request.base != request.immutable_input.to_dict()["materialization"]["requested_base_sha"]:
        raise ValueError("immutable request base differs from materialized requested base")
    destination = request.hosted_policy.private_base / "immutable-inputs" / str(uuid.uuid4())
    # With a bundle, only Git storage is written here and the materialized source is reviewed in place.
    with prepare_immutable_source(source, request.immutable_input, destination, bundle=request.immutable_bundle,
                                  environment=request.hosted_policy.environment) as prepared:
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
    """One review's opened session, recorder and plan, staged before dispatch."""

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
        self.cancellation: asyncio.CancelledError | None = None
        self.unsupported: UnsupportedHostedPolicy | None = None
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
        telemetry = EvidenceOptions(telemetry=resolve_telemetry(hosted.telemetry, spec.evidence.telemetry))
        spec = RunSpec(models=ModelChoice(backend=hosted.backend, model=hosted.model,
                                          reasoning_effort=hosted_thinking(self.hosted_input)), evidence=telemetry)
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
                               head_branch=None, head_sha=local["head_sha"], is_ephemeral=True, run_id=run_id,
                               captured_source=self.prepared)
            return work, work, historical
        original = await lifetime.enter_async_context(open_workspace(
            self.source, branch=None, base=self.request.base, force_ephemeral=False, skip_tests=True,
            private_owner=owner))
        assert original.head_sha is not None
        assert original.base_sha is not None
        author = bounded_author_description(spec.review.author)
        if author is not None and author.for_head(original.head_sha).strip():
            historical = {"context": author.description}  # Opaque author text, with no title/body split invented.
        root = operational_worktree_root(owner) / run_id
        captured = capture_source(self.source, root, base_sha=original.base_sha, head_sha=original.head_sha,
                                  local=self.request.local, exclude=list(spec.review.ignore_paths))
        lifetime.callback(_remove_capture, captured)
        return original, replace(original, repo=root, is_ephemeral=True, run_id=run_id,
                                 captured_source=captured), historical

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
            except asyncio.CancelledError as exc:
                # Recorder exit retains interrupted native evidence before finalization; the caller still
                # receives its cancellation.
                self.cancellation = exc
            except UnsupportedHostedPolicy as exc:
                # Preserve admitted work and independent output/capture outcomes before surfacing the blocker.
                self.unsupported = exc
            finally:
                await staged.program.quiesce()
            try:
                return self._finalize(staged)
            finally:
                # Successful publication precedes session teardown; a failed installation leaves prior bytes intact.
                if self.cancellation is not None:
                    raise self.cancellation
                if self.unsupported is not None:
                    raise self.unsupported

    async def _stage(self, lifetime: AsyncExitStack, repo: RepoConfig, spec: RunSpec, profile: ResolvedProfile,
                     settings: Settings) -> _Staged:
        """Capture source, open the artifact session and recorder, and plan the review inside ``lifetime``."""
        from daydream.run_artifacts import _RunArtifacts, _RunWriteCapture, open_recorder  # noqa: PLC0415
        from daydream.run_session import BackendPool, RunSession  # noqa: PLC0415

        request, hosted = self.request, self.hosted
        provenance = None if request.immutable_input is None else request.immutable_input.to_dict()["provenance"]
        pinned = spec.github.slug if isinstance(spec.github, PinnedRepo) else None
        target = (GitHubTarget(repo=pinned, pr_number=spec.pinned_pr) if provenance is None
                  else GitHubTarget(repo=provenance["repository"], pr_number=provenance["pr_number"]))
        historical = None if provenance is None else {key: provenance[key] for key in ("title", "body", "context")}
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
        program = await plan_review(profile, work, self.backends, settings, ReviewPlan(
            run_id=run_id, subject=subject, change=ReviewChange(diff_path, list(captured_files)),
            started=self.started, historical_context=historical, immutable_input=request.immutable_input,
            allowed_tools=None if hosted is None else HOSTED_PI_TOOLS, requested=request.requested,
            system1_env=None if hosted is None else hosted.environment, operator=self.operator))
        run_session = RunSession(spec=spec, repo=repo, work=work, profile=profile,
                                 backends=BackendPool(self.models), target=target,
                                 artifacts=session, owner=owner)
        recorder = open_recorder(run_session, artifacts, DaydreamRunFlow.COMMITTED_REVIEW,
                                  immutable_input=None if request.immutable_input is None
                                  else request.immutable_input.to_dict())
        outputs = _Outputs.register(session, hosted, immutable=request.immutable_input is not None)
        return _Staged(program, session, outputs, capture, run_session, recorder, diff)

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
        program, session, outputs = staged.program, staged.session, staged.outputs
        sealed = program.seal()
        output_error, installed, summary = None, False, None
        capture = staged.capture
        capture_state = ("failed" if capture.validation_error is not None else "complete" if capture.final is not None
                         else "partial" if capture.partial is not None else "failed")
        try:
            with anyio.CancelScope(shield=True):
                _require_allowance(program, "output staging")
                # A cancelled or unsupported run raises instead of returning: it hands nothing over.
                handed_over = self.cancellation is None and self.unsupported is None
                built = build_review_summary(sealed, models=self.models, recorder=staged.recorder,
                                             delivered=len(sealed.findings) if handed_over else 0)
                write_committed_review_output(session, sealed, report_path=outputs.report, result_path=outputs.result,
                                              summary=built, summary_path=outputs.summary)
                summary = built.model_dump(mode="json")
                self._write_hosted(sealed, outputs, staged.run_session.work, staged.diff)
                frozen = self._freeze(sealed, staged)
                _require_allowance(program, "installation")
                session.finalize(frozen, action="publish")
                installed = True
        except Exception as exc:  # noqa: BLE001 -- recorded as the result's output error
            output_error = type(exc).__name__
        return CommittedReviewResult(canonical_json(sealed.to_dict()), installed, capture_state,
                                     output_error=output_error, summary=summary)

    @staticmethod
    def _write_hosted(sealed: SealedReview, outputs: _Outputs, work: WorkContext, diff: str) -> None:
        if outputs.findings is None:
            return
        from daydream.findings import build_committed_findings_artifact, write_findings_artifact  # noqa: PLC0415

        assert work.captured_source is not None
        write_findings_artifact(outputs.findings,
                                build_committed_findings_artifact(work.captured_source.git, sealed, snapshot_diff=diff))

    def _freeze(self, sealed: SealedReview, staged: _Staged) -> ArtifactTreeSnapshot:
        session, outputs, capture, run_session = staged.session, staged.outputs, staged.capture, staged.run_session
        selected = capture.final or capture.partial
        if outputs.run_record is None:
            return session.freeze(selected) if selected is not None else session.freeze_unproduced()
        from daydream.run_record.hosted import stage_hosted_run_record  # noqa: PLC0415

        is_partial = (self.cancellation is not None or self.unsupported is not None or selected is None
                      or selected.status == "partial" or capture.validation_error is not None
                      or sealed.terminal_result.pipeline_state == "cancelled")
        used_snapshot = stage_hosted_run_record(
            outputs.run_record[1] if is_partial else outputs.run_record[0], run_id=sealed.run_id, sealed=sealed,
            diff=staged.diff, target_dir=run_session.work.repo, session=run_session, identity=capture.manifest_identity,
            selected=selected, capture_validation_error=capture.validation_error,
            immutable_input=self.request.immutable_input, cancellation=self.cancellation,
            unsupported=self.unsupported, is_partial=is_partial, claim_provenance=staged.program.review.provenance)
        if selected is None or not used_snapshot:
            return session.freeze_unproduced()
        try:
            return session.freeze(selected)
        except ArtifactVisibilityError:
            if not is_partial:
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


def _remove_capture(capture: IsolatedRepo) -> None:
    from daydream.ui import print_warning  # noqa: PLC0415

    storage = capture.root / ".git"
    try:
        if storage.is_symlink() or not storage.is_dir():
            raise OSError("captured source storage was replaced")  # noqa: TRY301 -- handled as an unremovable capture
        shutil.rmtree(capture.root)
    except OSError:
        print_warning(agent.console, "Captured source cleanup skipped: storage ownership changed; source retained.")
