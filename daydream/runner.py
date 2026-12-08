"""Resolve one ``RunSpec`` into a ``RunSession`` and dispatch its typed orchestrator.

``run`` loads repository policy once, binds the interaction policy and hooks, opens
tracing, the private owner, the GitHub session, the workspace and the artifact
session, then calls ``run_review`` or a flow mode's own orchestrator. Finalization
freezes and publishes the run's evidence whatever the orchestrator returned.
"""

from __future__ import annotations

import asyncio
import os
import sys
import time
import uuid
from dataclasses import dataclass, field, replace
from functools import partial
from pathlib import Path
from typing import TYPE_CHECKING, cast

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
from daydream.artifacts.session import open_artifact_session
from daydream.artifacts.workspace_owner import resolve_private_workspace_owner
from daydream.backends import load_adapters
from daydream.committed_review_prompts import bounded_author_description
from daydream.config import BUDGET_CLEANUP_GRACE_S
from daydream.deep.orchestrator import run_review
from daydream.git.models import GitError, WrongBranchError
from daydream.hooks import Hooks, RuleBasedToolSupervisor
from daydream.observability.config import ObservabilityError, resolve_observability_config
from daydream.observability.spans import step_scope, trace_run
from daydream.repo_config import RepoConfig, load_repo_config
from daydream.review_planning import capture_review_workspace
from daydream.review_profile import ProfileError, ResolvedProfile, resolve_profile
from daydream.run_artifacts import RunArtifacts, RunWriteCapture, finalize_run_artifacts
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
    DumpBundle,
    FindingsExportMode,
    FixLoopMode,
    FlowMode,
    Interactive,
    ModelPolicy,
    RunSpec,
    flow_label,
)
from daydream.ui import print_error, print_info, print_phase_hero, print_success
from daydream.workspace import WorkContext, WorkspaceRequest, open_workspace

if TYPE_CHECKING:
    from collections.abc import Awaitable, Callable

    from daydream.review_result import FinalizedReview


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


# Operator-facing failures rendered as one panel and exit 1; a wrong branch is the CLI's to render.
_REPORTED: tuple[tuple[type[Exception], str], ...] = (
    (ObservabilityError, "Observability Error"), (ArtifactVisibilityError, "Artifact Storage"),
    (github_app.GitHubAppError, "GitHub App"), (GitError, "Workspace Error"),
)


async def _reported(work: Awaitable[int]) -> int:
    try:
        return await work
    except WrongBranchError:
        raise
    except (ObservabilityError, ArtifactVisibilityError, github_app.GitHubAppError, GitError) as exc:
        print_error(console, next(title for kind, title in _REPORTED if isinstance(exc, kind)), str(exc))
        return 1


def _interactive(spec: RunSpec) -> bool:
    """Prompt only when interactive, with a TTY stdin and no truthy CI."""
    try:
        tty = isinstance(spec.interaction, Interactive) and sys.stdin.isatty()
    except (AttributeError, ValueError):
        tty = False
    return tty and os.environ.get("CI", "").strip().lower() in ("", "0", "false")


def _refusal(spec: RunSpec) -> tuple[str, str] | None:
    """Explain why the request cannot run, before any workspace or GitHub call."""
    gate = resolve_gate(assume=spec.interaction.assume, interactive=_interactive(spec), safe_default=False)
    if isinstance(spec.mode, FixLoopMode) and gate is False:
        return "Fix Not Possible", ('The fix gate cannot be confirmed: the run is unattended or assumes "no". '
                                    "Pass --yes, or drop --fix to review only.")
    try:
        author = bounded_author_description(spec.review.author)
        if author is not None and spec.review.approved_head_sha is not None:
            author.for_head(spec.review.approved_head_sha)
    except ValueError as exc:
        return "Review Not Possible", f"The supplied author description cannot be used: {exc}."
    return None


def _resolve(spec: RunSpec, execution: RunnerExecutionInput | None, hooks: Hooks, context: RunContext) -> _Resolved:
    """Load repository policy and the review profile once from the target directory; bind the rule supervisor."""
    chosen = spec.target or Path(context.choice("Enter target directory", default=".", safe_default=".",
                                                console=console))
    target_dir = chosen.resolve()
    if not target_dir.is_dir():
        raise ValueError(f"'{target_dir}' is not a valid directory")
    repo = load_repo_config(target_dir)
    supervisor = repo.fix.supervisor
    if supervisor.mode == "rules" and hooks.tool_supervisor is not None:
        raise ValueError('tool supervisor conflict: [fix.supervisor] mode = "rules" cannot coexist '
                         "with a Hooks.tool_supervisor")
    profile = spec.review.profile or resolve_profile(
        explicit_path=None if spec.review.profile_path is None else str(spec.review.profile_path),
        repo_path=repo.review_profile, repo_root=target_dir)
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
    spec, hooks = spec or RunSpec(), hooks or Hooks()
    if (refusal := _refusal(spec)) is not None:
        print_error(console, *refusal)
        return 1
    policy = InteractionPolicy(assume=spec.interaction.assume, interactive=_interactive(spec),
                               quiet=spec.presentation.quiet, log_mode=spec.presentation.log_mode)
    try:
        resolved = _resolve(spec, execution, hooks, RunContext(policy))
    except (ValueError, ProfileError) as exc:
        print_error(console, "Configuration Error", str(exc))
        return 1
    supervisor = resolved.repo.fix.supervisor
    if supervisor.mode == "rules":
        hooks = replace(hooks, tool_supervisor=RuleBasedToolSupervisor(
            deny_globs=supervisor.deny_globs, bash_deny=supervisor.bash_deny))
    models = ModelPolicy.for_run(spec, resolved.repo)
    load_adapters(models.selectable_backends())
    # Codex shell output is the signal, so a run with any Codex phase is never quiet.
    if any(models.backend(phase) == "codex" for phase in ("review", "fix", "test")):
        policy = replace(policy, quiet=False)
    context = RunContext(policy, review_result_handler=review_result_handler, hooks=hooks)
    with bind_run_context(context):
        try:
            return await _reported(_traced(resolved, private_base))
        except anyio.get_cancelled_exc_class():
            # Only the run owner may cancel every invocation of a shared backend.
            with anyio.move_on_after(BUDGET_CLEANUP_GRACE_S, shield=True):
                await asyncio.gather(*(backend.cancel() for backend in context.used_backends()),
                                     return_exceptions=True)
            raise


async def _traced(resolved: _Resolved, private_base: Path | None) -> int:
    print_phase_hero(console, "DAYDREAM", "the mind wanders, the code improves")
    spec = resolved.spec
    observability = spec.evidence.observability or resolve_observability_config()
    async with trace_run(observability, resolve_run_context().hooks.trace_exporters,
                         flow=flow_label(spec.mode)) as observed:
        observed.attrs({"daydream.run_mode": type(spec.mode).__name__})
        result = await _reported(_owned(resolved, private_base))
        observed.finish(result)
        return result


async def _owned(resolved: _Resolved, private_base: Path | None) -> int:
    spec, target_dir = resolved.spec, resolved.target_dir
    owner = resolve_private_workspace_owner(target_dir, base=private_base)
    execution = None if resolved.execution is None else resolved.execution.github
    session = resolve_github_session(target_dir, spec, resolved.repo, execution)
    target = resolve_github_target(target_dir, spec, session)
    resolve_run_context().github_identity = session.identity
    request = WorkspaceRequest(
        branch=spec.branch, base=spec.git.base, ephemeral=spec.worktree, copy=isinstance(spec.mode, FixLoopMode),
        copy_paths=resolved.repo.workspace.copy_paths, allow_unborn=isinstance(spec.mode, FlowMode) and (
            spec.mode.allow_unborn), extra_copy=spec.mode.copy if isinstance(spec.mode, FixLoopMode) else ())
    async with (
        open_workspace(target_dir, request, private_owner=owner, auth=session.execution.auth,
                       repository=target.repo) as original,
        capture_review_workspace(original, spec, owner, session.execution, target) as work,
    ):
        if (pr := work.review_pr) is not None:
            target = replace(target, pr_number=pr.number, repo=f"{pr.owner}/{pr.repo}")
        return await _with_artifacts(resolved, owner, session.execution, target, work)


async def _with_artifacts(
    resolved: _Resolved, owner: PrivateWorkspaceOwner, github: github_app.GitHubExecutionInput,
    target: GitHubTarget, work: WorkContext,
) -> int:
    spec, repo = resolved.spec, resolved.repo
    in_snapshot = isinstance(spec.mode, FlowMode) and spec.mode.models_in_snapshot
    dump = _absolute(spec.archive.directory) if isinstance(spec.archive, DumpBundle) else None
    async with open_artifact_session(
        work.checkout, session_id=str(uuid.uuid4()), owner=owner, retained_runs=repo.retained_runs,
        # Only a model working in the checkout itself must not see the public tree.
        publication=PublicCheckoutTarget(hide_during_run=work.repo == work.source and not in_snapshot),
        bundle=NoBundle() if dump is None else BundleTo(dump),
    ) as artifacts:
        models = ModelPolicy.for_run(spec, repo)
        inputs = None if resolved.execution is None else resolved.execution.backends
        trajectory = artifacts.register_trajectory_output(_absolute(spec.evidence.trajectory_path))
        # The findings export is registered before model work and moves to its private write path.
        if isinstance(spec.mode, FindingsExportMode):
            findings = artifacts.register_destination(Path(os.path.abspath(spec.mode.path)))  # noqa: PTH100
            spec = replace(spec, mode=replace(spec.mode, path=findings.write_path))
        run_artifacts = RunArtifacts(
            artifacts, owner, trajectory, RunWriteCapture(session_id=artifacts.session_id),
            execution_input=None if inputs is None else inputs.for_backend(models.backend("review")))
        session = RunSession(spec=spec, repo=repo, work=work, profile=resolved.profile,
                             backends=BackendPool(models, inputs), github=github, target=target,
                             artifacts=artifacts, owner=owner)
        return await _run_and_finalize(session, run_artifacts)


def _absolute(path: Path | None) -> Path | None:
    """Anchor a CLI-supplied relative output path on the invocation directory."""
    return None if path is None else Path(os.path.abspath(path))  # noqa: PTH100 - no symlink resolution


async def _dispatch(session: RunSession, run_artifacts: RunArtifacts) -> int:
    """Verify the approved head and call the run mode's orchestrator."""
    spec, work = session.spec, session.work
    approved = spec.review.approved_head_sha
    # Only a flow mode admits an unborn checkout; it has no commit to approve.
    if work.is_unborn and approved is not None:
        raise GitError("unborn checkout cannot satisfy a commit-anchored review")
    if approved is not None and work.head_sha != approved:
        print_error(console, "Head Mismatch", f"Approved PR head is {approved}, but the checked-out head is "
                                              f"{work.head_sha}. Re-approve the current head.")
        return 1
    if isinstance(spec.mode, FlowMode):
        flow = cast("FlowMode[RunSession, RunArtifacts]", spec.mode)
        return await flow.run(session, run_artifacts)
    if (isinstance(spec.mode, FixLoopMode) and spec.branch is None and not spec.worktree
            and work.head_branch is not None and work.head_branch == work.base_branch):
        raise WrongBranchError(
            f"cwd is on the base branch {work.base_branch!r} -- there's nothing to review against itself.\n"
            "Either:\n"
            "  - check out a feature branch in this worktree and re-run, or\n"
            "  - run with --branch <feature-branch> to review the server's version, or\n"
            "  - run with --worktree to force ephemeral isolation."
        )
    return await run_review(session, run_artifacts)


async def _run_and_finalize(session: RunSession, run_artifacts: RunArtifacts) -> int:
    """Run the orchestrator, then freeze and publish evidence whatever it returned or raised."""
    primary: BaseException | None = None
    result = 1
    try:
        result = await _dispatch(session, run_artifacts)
    except BaseException as exc:  # noqa: BLE001 - re-raised after finalization
        primary = exc
    capture = run_artifacts.capture
    failure = capture.validation_error
    if capture.selected is not None or session.spec.evidence.capture or failure is not None:
        await _finalize(session, run_artifacts, primary, successful=primary is None and result == 0 and not failure)
    usage_exit = isinstance(primary, SystemExit) and primary.code == 2
    if primary is not None and not (usage_exit and failure is not None):
        if failure is not None:
            primary.add_note(f"artifact finalization retained a closed failure ({type(failure).__name__})")
        raise primary
    if failure is not None:
        print_error(console, "Artifact Finalization", str(failure))
        return 1
    return result


async def _finalize(
    session: RunSession, run_artifacts: RunArtifacts, primary: BaseException | None, *, successful: bool,
) -> None:
    # Durable stderr lines survive pipes and keep presentation apart from the frozen trajectory.
    progress_console = Console(stderr=True)
    started = time.monotonic()
    print_info(progress_console, "Finalization started.")

    def progress(stage: str) -> None:
        print_info(progress_console, f"Finalization: {stage}.")

    failure = run_artifacts.capture.validation_error
    finalize = partial(finalize_run_artifacts, run_artifacts, selected=run_artifacts.capture.selected,
                       session=session, successful=successful, progress=progress,
                       interrupted=primary is not None and not isinstance(primary, Exception))
    try:
        with anyio.CancelScope(shield=True), step_scope("artifact-finalization") as observed:
            outcomes = await anyio.to_thread.run_sync(finalize)
            observed.finish()
    except BaseException as exc:
        print_error(progress_console, "Finalization",
                    f"Finalization failed after {time.monotonic() - started:.1f}s ({type(exc).__name__}).")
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
