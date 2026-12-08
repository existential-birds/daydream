"""Resolve one ``RunSpec`` into a ``RunSession`` and dispatch its typed orchestrator.

``run`` loads repository policy once, binds the interaction policy and hooks, opens
tracing, the private owner, the GitHub session, the workspace and the artifact
session, then calls ``run_review``, ``run_diagram`` or ``run_improve``. Finalization
freezes and publishes the run's evidence whatever the orchestrator returned.
"""

import asyncio
import os
import sys
import time
import uuid
from collections.abc import Callable
from dataclasses import dataclass, field, replace
from functools import partial
from pathlib import Path
from typing import assert_never

import anyio
from rich.console import Console

from daydream import github_app
from daydream.agent import console
from daydream.artifacts.models import (
    ArtifactVisibilityError,
    DumpBundle as BundleTo,
    NoBundle,
    PrivateWorkspaceOwner,
    PublicCheckoutTarget,
)
from daydream.artifacts.session import ArtifactSession, open_artifact_session
from daydream.artifacts.workspace_owner import resolve_private_workspace_owner
from daydream.backends import Backend, BackendExecutionInput, load_adapters
from daydream.committed_review import bounded_author_description
from daydream.config import BUDGET_CLEANUP_GRACE_S
from daydream.deep.orchestrator import run_diagram, run_review
from daydream.git.models import GitError, WrongBranchError
from daydream.hooks import Hooks, RuleBasedToolSupervisor
from daydream.hub import resolve_hub_repo
from daydream.improve.orchestrator import run_improve
from daydream.observability.config import ObservabilityError, resolve_observability_config
from daydream.observability.runtime import record_local_trace, trace_run
from daydream.observability.spans import step_scope
from daydream.repo_config import RepoConfig, load_repo_config
from daydream.review_capture import capture_review_workspace
from daydream.review_profile import ProfileError, ResolvedProfile, resolve_profile
from daydream.review_result import FinalizedReview
from daydream.run_artifacts import _finalize_run_artifacts, _RunArtifacts, _RunWriteCapture
from daydream.run_context import InteractionPolicy, RunContext, bind_run_context, resolve_gate, resolve_run_context
from daydream.run_session import (
    BackendInputs,
    BackendPool,
    GitHubTarget,
    RunSession,
    resolve_github_session,
    resolve_github_target,
)
from daydream.run_spec import (
    DiagramOnlyMode,
    DumpBundle,
    FindingsExportMode,
    FixLoopMode,
    ImproveAuditMode,
    ImprovePlanMode,
    Interactive,
    LocalCheckout,
    LocalReviewMode,
    ModelPolicy,
    PinnedPRTarget,
    PRCommentMode,
    RunSpec,
    flow_label,
    is_improve,
)
from daydream.trajectory import RunWriteSnapshot
from daydream.ui import (
    print_error,
    print_info,
    print_phase_hero,
    print_success,
)
from daydream.workspace import WorkContext, open_workspace


@dataclass(frozen=True)
class RunnerExecutionInput:
    """Runtime-only backend and GitHub capabilities for an embedded run; never persisted."""

    backends: BackendInputs = field(repr=False, compare=False)
    github: github_app.GitHubExecutionInput = field(repr=False, compare=False)


@dataclass(frozen=True)
class _Resolved:
    """Policy resolved before any workspace or GitHub work."""

    spec: RunSpec
    repo: RepoConfig
    profile: ResolvedProfile
    target_dir: Path
    execution: RunnerExecutionInput | None


def _interactive(spec: RunSpec) -> bool:
    """Prompt only when interactive, with a TTY stdin and no truthy CI."""
    if not isinstance(spec.interaction, Interactive):
        return False
    try:
        tty = sys.stdin.isatty()
    except (AttributeError, ValueError):
        tty = False
    return tty and os.environ.get("CI", "").strip().lower() in ("", "0", "false")


def _refusal(spec: RunSpec) -> tuple[str, str] | None:
    """Explain why the request cannot run, before any workspace or GitHub call."""
    if isinstance(spec.mode, FixLoopMode) and resolve_gate(
        assume=spec.interaction.assume, interactive=_interactive(spec), safe_default=False,
    ) is False:
        return "Fix Not Possible", ('The fix gate cannot be confirmed: the run is unattended or assumes "no". '
                                    "Pass --yes, or drop --fix to review only.")
    try:
        author = bounded_author_description(spec.review.author)
        if author is not None and spec.review.approved_head_sha is not None:
            author.for_head(spec.review.approved_head_sha)
    except ValueError as exc:
        return "Review Not Possible", f"The supplied author description cannot be used: {exc}."
    return None


def _resolve_evidence(spec: RunSpec) -> RunSpec:
    """An explicit or environment Hub destination enables capture unless capture was disabled."""
    evidence = spec.evidence
    if evidence.capture is False:
        return spec
    hub = resolve_hub_repo(evidence.hub_repo)
    if hub:
        evidence = replace(evidence, capture=True, hub_repo=hub)
    return replace(spec, evidence=evidence)


def _bind_hooks(hooks: Hooks, repo: RepoConfig) -> Hooks:
    supervisor = repo.fix.supervisor
    if supervisor.mode == "off":
        return hooks
    if hooks.tool_supervisor is not None:
        raise ValueError("tool supervisor conflict: [fix.supervisor] mode = \"rules\" cannot coexist "
                         "with a Hooks.tool_supervisor")
    rules = RuleBasedToolSupervisor(deny_globs=supervisor.deny_globs, bash_deny=supervisor.bash_deny)
    return replace(hooks, tool_supervisor=rules)


def _resolve(spec: RunSpec, execution: RunnerExecutionInput | None, context: RunContext) -> _Resolved:
    """Load repository policy and the review profile once from the target directory."""
    if spec.target is not None:
        target_dir = spec.target.resolve()
    else:
        target_dir = Path(context.choice("Enter target directory", default=".", safe_default=".")).resolve()
    if not target_dir.is_dir():
        raise ValueError(f"'{target_dir}' is not a valid directory")
    repo = load_repo_config(target_dir)
    profile = spec.review.profile or resolve_profile(
        explicit_path=None if spec.review.profile_path is None else str(spec.review.profile_path),
        repo_path=repo.review_profile, repo_root=target_dir,
    )
    return _Resolved(spec, repo, profile, target_dir, execution)


async def run(
    spec: RunSpec | None = None, *, private_base: Path | None = None,
    execution: RunnerExecutionInput | None = None,
    review_result_handler: Callable[[FinalizedReview], None] | None = None,
    hooks: Hooks | None = None,
) -> int:
    """Execute one run, delivering callback-owned review evidence before publication.

    Missing delivery is unavailable analysis; callback errors fail the run. Return the exit code.
    """
    spec = _resolve_evidence(spec or RunSpec())
    refusal = _refusal(spec)
    if refusal is not None:
        print_error(console, *refusal)
        return 1
    policy = InteractionPolicy(
        assume=spec.interaction.assume, interactive=_interactive(spec),
        quiet=spec.presentation.quiet, log_mode=spec.presentation.log_mode,
    )
    try:
        resolved = _resolve(spec, execution, RunContext(policy))
        hooks = _bind_hooks(hooks or Hooks(), resolved.repo)
    except (ValueError, ProfileError) as exc:
        print_error(console, "Configuration Error", str(exc))
        return 1
    models = ModelPolicy(spec.models, resolved.repo)
    load_adapters(models.selectable_backends())
    # Codex shell output is the signal, so a run with any Codex phase is never quiet.
    if any(models.backend(phase) == "codex" for phase in ("review", "fix", "test")):
        policy = replace(policy, quiet=False)
    context = RunContext(policy, review_result_handler=review_result_handler, hooks=hooks)
    with bind_run_context(context):
        try:
            return await _traced(resolved, private_base)
        except anyio.get_cancelled_exc_class():
            # Only the run owner may cancel every invocation of a shared backend.
            async def cancel_backend(backend: Backend) -> None:
                await backend.cancel()

            with anyio.move_on_after(BUDGET_CLEANUP_GRACE_S, shield=True):
                await asyncio.gather(*(cancel_backend(b) for b in context.used_backends()), return_exceptions=True)
            raise


async def _traced(resolved: _Resolved, private_base: Path | None) -> int:
    print_phase_hero(console, "DAYDREAM", "the mind wanders, the code improves")
    spec = resolved.spec
    try:
        observability = spec.evidence.observability or resolve_observability_config()
        async with trace_run(observability, resolve_run_context().hooks.trace_exporters,
                             flow=flow_label(spec.mode)) as observed:
            observed.attrs({"daydream.run_mode": type(spec.mode).__name__})
            result = await _owned(resolved, private_base)
            observed.finish(result)
            return result
    except ObservabilityError as exc:
        print_error(console, "Observability Error", str(exc))
        return 1


async def _owned(resolved: _Resolved, private_base: Path | None) -> int:
    try:
        owner = resolve_private_workspace_owner(resolved.target_dir, base=private_base)
    except ArtifactVisibilityError as exc:
        print_error(console, "Artifact Storage", str(exc))
        return 1
    try:
        github = None if resolved.execution is None else resolved.execution.github
        session = resolve_github_session(resolved.target_dir, resolved.spec, resolved.repo, github)
    except github_app.GitHubAppError as exc:
        print_error(console, "GitHub App", str(exc))
        return 1
    target = resolve_github_target(resolved.target_dir, resolved.spec, session)
    resolve_run_context().github_identity = session.identity
    try:
        return await _workspace(resolved, owner, session.execution, target)
    except WrongBranchError:
        raise
    except GitError as exc:
        print_error(console, "Workspace Error", str(exc))
        return 1
    except ArtifactVisibilityError as exc:
        print_error(console, "Artifact Storage", str(exc))
        return 1


async def _workspace(
    resolved: _Resolved, owner: PrivateWorkspaceOwner, github: github_app.GitHubExecutionInput, target: GitHubTarget,
) -> int:
    spec, repo = resolved.spec, resolved.repo
    git = spec.git
    async with (
        open_workspace(
            source=resolved.target_dir, branch=spec.branch, base=git.base,
            force_ephemeral=isinstance(git, LocalCheckout | PinnedPRTarget) and git.worktree,
            extra_copy=list(spec.mode.copy) if isinstance(spec.mode, FixLoopMode) else None,
            copy_paths=repo.workspace.copy_paths, skip_tests=not isinstance(spec.mode, FixLoopMode),
            allow_unborn=is_improve(spec.mode), private_owner=owner, auth=github.auth, repository=target.repo,
        ) as original,
        capture_review_workspace(original, spec, owner, github, target) as work,
    ):
        if work.review_pr is not None:
            target = replace(target, pr_number=work.review_pr.number,
                             repo=f"{work.review_pr.owner}/{work.review_pr.repo}")
        session_id = str(uuid.uuid4())
        dump = _absolute(spec.archive.directory) if isinstance(spec.archive, DumpBundle) else None
        async with open_artifact_session(
            work.checkout, session_id=session_id, owner=owner, retained_runs=repo.retained_runs,
            # Only a model working in the checkout itself must not see the public tree;
            # Improve's model turns all run in its audit snapshot.
            publication=PublicCheckoutTarget(hide_during_run=work.repo == work.source and not is_improve(spec.mode)),
            bundle=NoBundle() if dump is None else BundleTo(dump),
        ) as artifacts:
            record_local_trace(artifacts.otel_trace)
            models = ModelPolicy(spec.models, repo)
            inputs = None if resolved.execution is None else resolved.execution.backends
            review_input = None if inputs is None else inputs.for_backend(models.backend("review"))
            run_artifacts, spec = _route_outputs(spec, artifacts, owner, review_input)
            session = RunSession(
                spec=spec, repo=repo, work=work, profile=resolved.profile, backends=BackendPool(models, inputs),
                github=github, target=target, artifacts=artifacts, owner=owner,
            )
            return await _run_and_finalize(session, run_artifacts)


def _absolute(path: Path | None) -> Path | None:
    """Anchor a CLI-supplied relative output path on the invocation directory."""
    return None if path is None else Path(os.path.abspath(path))


def _route_outputs(
    spec: RunSpec, artifacts: ArtifactSession, owner: PrivateWorkspaceOwner,
    review_input: BackendExecutionInput | None,
) -> tuple[_RunArtifacts, RunSpec]:
    """Register explicit outputs before model work; the findings export moves to its write path."""
    trajectory = artifacts.register_trajectory_output(_absolute(spec.evidence.trajectory_path))
    requested = _absolute(spec.findings_out)
    findings = None if requested is None else artifacts.register_destination(requested)
    if findings is not None:
        mode = spec.mode
        if isinstance(mode, FindingsExportMode):
            spec = replace(spec, mode=replace(mode, path=findings.write_path))
        elif isinstance(mode, DiagramOnlyMode):
            spec = replace(spec, mode=replace(mode, findings_out=findings.write_path))
    capture = _RunWriteCapture(session_id=artifacts.session_id)
    return _RunArtifacts(artifacts, owner, trajectory, capture, execution_input=review_input), spec


async def _dispatch(session: RunSession, run_artifacts: _RunArtifacts) -> int:
    """Verify the approved head and call the run mode's orchestrator."""
    spec, work = session.spec, session.work
    # Only Improve opens an unborn checkout; it has no commit to approve.
    if work.is_unborn and spec.review.approved_head_sha is not None:
        raise GitError("unborn checkout cannot satisfy a commit-anchored review")
    approved = spec.review.approved_head_sha
    if approved is not None and work.head_sha != approved:
        print_error(console, "Head Mismatch", f"Approved PR head is {approved}, but the checked-out head is "
                                              f"{work.head_sha}. Re-approve the current head.")
        return 1
    match spec.mode:
        case FixLoopMode():
            _require_reviewable_branch(work, spec)
            return await run_review(session, run_artifacts)
        case LocalReviewMode() | PRCommentMode() | FindingsExportMode():
            return await run_review(session, run_artifacts)
        case DiagramOnlyMode():
            return await run_diagram(session, run_artifacts)
        case ImproveAuditMode() | ImprovePlanMode() as mode:
            return await run_improve(session, mode, run_artifacts)
        case unreachable:
            assert_never(unreachable)


async def _run_and_finalize(session: RunSession, run_artifacts: _RunArtifacts) -> int:
    """Run the orchestrator, then freeze and publish evidence whatever it returned or raised."""
    primary: BaseException | None = None
    result = 1
    try:
        result = await _dispatch(session, run_artifacts)
    except BaseException as exc:
        primary = exc
    capture = run_artifacts.capture
    selected = capture.final if capture.validation_error is None and capture.final is not None else capture.partial
    failure: Exception | None = capture.validation_error
    if selected is not None or session.spec.evidence.capture or failure is not None:
        successful = primary is None and result == 0 and failure is None
        interrupted = primary is not None and not isinstance(primary, Exception)
        await _finalize(session, run_artifacts, selected=selected, successful=successful,
                        interrupted=interrupted, primary=primary, failure=failure)
    if primary is not None:
        if isinstance(primary, SystemExit) and primary.code == 2 and failure is not None:
            print_error(console, "Artifact Finalization", str(failure))
            return 1
        if failure is not None:
            primary.add_note(f"artifact finalization retained a closed failure ({type(failure).__name__})")
        raise primary
    if failure is not None:
        print_error(console, "Artifact Finalization", str(failure))
        return 1
    return result


async def _finalize(
    session: RunSession, run_artifacts: _RunArtifacts, *, selected: RunWriteSnapshot | None, successful: bool,
    interrupted: bool, primary: BaseException | None, failure: Exception | None,
) -> None:
    # Durable stderr lines survive pipes and keep presentation apart from the frozen trajectory.
    progress_console = Console(stderr=True)
    started = time.monotonic()
    print_info(progress_console, "Finalization started.")

    def progress(stage: str) -> None:
        print_info(progress_console, f"Finalization: {stage}.")

    finalize = partial(_finalize_run_artifacts, run_artifacts, selected=selected, session=session,
                       successful=successful, interrupted=interrupted, progress=progress)
    try:
        with anyio.CancelScope(shield=True), step_scope("artifact-finalization") as observed:
            outcomes = await anyio.to_thread.run_sync(finalize)
            observed.finish()
    except BaseException as exc:
        elapsed = time.monotonic() - started
        print_error(progress_console, "Finalization",
                    f"Finalization failed after {elapsed:.1f}s ({type(exc).__name__}).")
        if primary is None:
            raise
        primary.add_note(f"artifact finalization retained a secondary base failure ({type(exc).__name__})")
    else:
        elapsed = time.monotonic() - started
        if failure is not None or not outcomes.successful:
            print_error(progress_console, "Finalization", f"Finalization finished with errors after {elapsed:.1f}s.")
        else:
            print_success(progress_console, f"Finalization complete after {elapsed:.1f}s.")
    finally:
        run_artifacts.outcomes.report(progress)


def _require_reviewable_branch(work: WorkContext, spec: RunSpec) -> None:
    """Raise WrongBranchError when a fixing run on the base branch would review itself."""
    git = spec.git
    if (spec.branch is None and not (isinstance(git, LocalCheckout | PinnedPRTarget) and git.worktree)
            and work.head_branch is not None and work.head_branch == work.base_branch):
        raise WrongBranchError(
            f"cwd is on the base branch {work.base_branch!r} -- there's nothing to review against itself.\n"
            "Either:\n"
            "  - check out a feature branch in this worktree and re-run, or\n"
            "  - run with --branch <feature-branch> to review the server's version, or\n"
            "  - run with --worktree to force ephemeral isolation."
        )
