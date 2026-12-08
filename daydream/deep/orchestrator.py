"""Typed review, fix-loop and diagram orchestrators over one captured diff.

``run_review`` covers report, PR comment, findings export and fixing; ``run_diagram``
draws grounded diagrams only. Both freeze the diff once, open the run recorder and
then call their steps in order. A step returns ``Stop`` to end the run, and the fix
round loop also ends on ``BreakLoop``. Step exceptions propagate unchanged.
"""

from __future__ import annotations

import shutil
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING

from daydream import clock
from daydream.agent import console
from daydream.artifacts.session import artifact_dir_for
from daydream.deep.artifacts import DeepArtifact, deep_dir, diff_key
from daydream.deep.dependency import build_import_graph_with_status
from daydream.deep.diagram_steps import _resolved_diagram_mode, _step_diagram, _step_post_diagram
from daydream.deep.fix_steps import (
    FIX_ROUNDS,
    _perform_cleanup,
    _step_commit,
    _step_fix,
    _step_fix_gate,
    _step_fix_verify,
    _step_test,
    _step_verify,
)
from daydream.deep.merge_steps import _step_post_review
from daydream.deep.remote_ci_steps import _step_remote_ci
from daydream.deep.review_state import DeepMode, DeepRun, ImportGraph, ReviewInput
from daydream.deep.review_terminal import (
    _step_committed_review,
    finalize_review,
    plan_committed_review,
    refresh_review_report,
)
from daydream.diff_parser import changed_files, write_hunk_index
from daydream.evidence.models import DaydreamRunFlow
from daydream.git.github import GitHubClient
from daydream.git.models import GitError, GitTimeoutError
from daydream.git.repo import GitRepo
from daydream.observability.spans import step_scope
from daydream.phases.inputs import _git_branch
from daydream.prompt_budget import SanctionedInputUnavailable
from daydream.review_budget import StopRecord, review_deadline_scope
from daydream.review_publish import placement
from daydream.review_result import AnalyzedRevision
from daydream.run_artifacts import _open_recorder
from daydream.run_session import BreakLoop, Stop
from daydream.run_spec import FixLoopMode, PRCommentMode
from daydream.test_execution import RecipeConfinementError, persist_test_recipe, resolve_test_recipe
from daydream.ui import print_error, print_info, print_warning

if TYPE_CHECKING:
    from pathlib import Path

    from daydream.review_publish.models import PRInfo
    from daydream.run_artifacts import _RunArtifacts
    from daydream.run_session import RunSession
    from daydream.workspace import WorkContext

type _Step = Callable[[DeepRun], Awaitable[Stop | BreakLoop | None]]


@dataclass(frozen=True, kw_only=True)
class _Captured:
    """The frozen diff and the revision identity it was taken from."""

    work: WorkContext
    diff: str
    head: str
    base: str
    pr: PRInfo | None
    pr_base_sha: str | None
    tracked_edits: bool = False
    dirty_snapshot: bool = False

    def revision(self) -> dict[str, object]:
        source = self.work.captured_source
        return AnalyzedRevision(
            self.head, self.base, diff_key(self.diff), self.pr_base_sha,
            source_id=None if source is None else source.source_id, tracked_worktree_edits=self.tracked_edits,
        ).to_dict()


def _git_failure(exc: GitError, title: str = "Git Error", prefix: str = "") -> int:
    if isinstance(exc, GitTimeoutError):
        print_error(console, "Git Timeout", f"git timed out under load: {exc}")
    else:
        print_error(console, title, f"{prefix}{exc}")
    return 1


def _findings_target(session: RunSession, head: str, base: str) -> tuple[PRInfo, None] | None:
    """Resolve the PR that owns a diagram findings export, rejecting a head that moved."""
    work, client = session.work, GitHubClient(session.github.auth)
    pr_number = session.target.pr_number
    pr = (placement.find_pr_by_number(work.repo, pr_number, client=client) if pr_number is not None
          else placement.find_open_pr(work.repo, client=client))
    if pr is None or pr.head_sha != head:
        detail = ("no pull request matches the analyzed checkout" if pr is None
                  else f"analyzed {head[:12]}, PR now points at {pr.head_sha[:12]}")
        print_error(console, "Findings Artifact",
                    f"Target PR does not match the analyzed checkout ({detail}); "
                    "re-run against the new head, or check out and review the superseded commit deliberately.")
        return None
    return replace(pr, base_sha=base), None


def _live_diff(session: RunSession, base: str, head: str, *, diagram: bool) -> tuple[WorkContext, str, bool]:
    """Diff the checkout; findings export reviews the committed head, other runs freeze tracked edits.

    Raises ``_FreezeError`` when tracked edits cannot be frozen, so ranges never measure moving lines.
    """
    work, git = session.work, GitRepo(session.work.repo)
    ignore = list(session.spec.review.ignore_paths)
    paths = [".", *(f":(exclude){p.rstrip('/')}" for p in ignore)]
    if session.spec.findings_out is not None and not diagram:
        return work, git.diff(f"{base}..{head}", paths=paths), False
    tracked = git.has_worktree_edits()
    if tracked and not diagram:
        try:
            work = replace(work, reviewed_worktree=git.stash_create())
        except GitError as exc:
            raise _FreezeError(str(exc)) from exc
    if work.reviewed_worktree is None:
        return work, git.branch_diff(work.base_branch, exclude=ignore), tracked
    return work, git.diff(f"{base}..{work.reviewed_worktree}", paths=paths), tracked


class _FreezeError(Exception):
    """Tracked working edits could not be frozen for review."""


def _capture(session: RunSession, *, diagram: bool) -> _Captured | int:
    """Freeze the endpoints and diff once, before any model work."""
    work = session.work
    source = work.captured_source
    try:
        if source is not None:
            source.validate()
            pr = work.review_pr
            return _Captured(work=work, diff=source.diff, head=source.head_sha, base=source.base_sha,
                             pr=pr, pr_base_sha=None if pr is None else pr.pr_base_sha)
        git = GitRepo(work.repo)
        head = git.head_sha()
        base = git.resolve_diff_merge_base(work.base_branch, head)
    except GitError as exc:
        return _git_failure(exc)
    pr, dirty = work.review_pr, False
    if session.spec.findings_out is not None:
        try:
            target = _findings_target(session, head, base)
        except GitError as exc:
            return _git_failure(exc, prefix="Unable to resolve pull request for findings export: ")
        if target is None:
            return 1
        pr, dirty = target[0], GitRepo(work.repo).has_worktree_edits(untracked=True)
    try:
        work, diff, tracked = _live_diff(session, base, head, diagram=diagram)
    except _FreezeError as exc:
        print_error(console, "Git Error", f"Reviewed working edits could not be frozen: {exc}")
        return 1
    except GitTimeoutError as exc:
        return _git_failure(exc)
    except GitError:
        print_error(console, "Git Error", "Unable to determine base branch for diff")
        return 1
    return _Captured(work=work, diff=diff, head=head, base=base, pr=pr, pr_base_sha=None,
                     tracked_edits=tracked, dirty_snapshot=dirty)


def _retain_task(session: RunSession, run_artifacts: _RunArtifacts, captured: _Captured) -> None:
    if not session.spec.evidence.capture:
        return
    from daydream.dataset_capture import retain_original_task

    try:
        retain_original_task(run_artifacts, session=replace(session, work=captured.work),
                             analyzed_revision=captured.revision(), diff=captured.diff)
    except Exception as exc:
        print_warning(console, f"Original run evidence could not be retained ({type(exc).__name__}).")


def _import_graph(changed: list[str], root: Path) -> ImportGraph:
    """One changed-file import graph for review batching and diagram eligibility; never fails the run."""
    if not changed:
        return ImportGraph(complete=True)
    try:
        edges, complete = build_import_graph_with_status(changed, root)
    except Exception:
        return ImportGraph()
    return ImportGraph(edges=edges, complete=complete)


def _review_input(session: RunSession, captured: _Captured, mode: DeepMode) -> tuple[ReviewInput, Path]:
    """Write the diff, hunk index and fresh deep directory."""
    root, artifacts = captured.work.repo, session.artifacts
    daydream_dir = artifact_dir_for(root, session=artifacts, allow_standalone=artifacts is None)
    daydream_dir.mkdir(exist_ok=True)
    diff_path = daydream_dir / "diff.patch"
    diff_path.write_text(captured.diff)
    # The hunk index is the run-time changed-range authority and never predates the patch.
    index_path = write_hunk_index(daydream_dir, captured.diff)
    dd = deep_dir(root, session=artifacts, allow_standalone=artifacts is None)
    # Diagram-only runs keep prior review artifacts and write no diff key they do not attest.
    if mode != "diagram":
        shutil.rmtree(dd, ignore_errors=True)
        dd.mkdir(parents=True, exist_ok=True)
        DeepArtifact.DIFF_KEY.at(dd).write_text(diff_key(captured.diff), encoding="utf-8")
    source = captured.work.captured_source
    changed = list(source.files) if source is not None else changed_files(captured.diff)
    return ReviewInput(
        mode=mode, snapshot_diff=captured.diff, diff_path=diff_path,
        changed_files=tuple(changed), graph=_import_graph(changed, root), dd=dd,
        analyzed_pr=captured.pr, findings_out=session.spec.findings_out,
    ), index_path


def _print_preamble(session: RunSession, work: WorkContext) -> None:
    console.print()
    print_info(console, f"Target directory: {work.repo}")
    print_info(console, f"Branch: {work.head_branch or _git_branch(work.repo)}")
    print_info(console, f"Default backend: {session.models.default_backend()}")
    print_info(console, f"GitHub identity: {session.target.identity}")
    console.print()


async def _step(run: DeepRun, name: str, step: _Step, phase: str | None = None) -> Stop | BreakLoop | None:
    """Run one step inside its observability span."""
    with step_scope(name, phase=phase or name, iteration=run.fix.iteration) as observed:
        result = await step(run)
        observed.finish(result.exit_code if isinstance(result, Stop) else 0)
        return result


async def _once(run: DeepRun, name: str, step: _Step, phase: str | None = None) -> Stop | None:
    """Run a step outside the fix rounds, where only ``Stop`` has meaning."""
    signal = await _step(run, name, step, phase)
    return signal if isinstance(signal, Stop) else None


async def _steps(run: DeepRun, steps: list[tuple[str, _Step]]) -> Stop | None:
    for name, step in steps:
        signal = await _once(run, name, step)
        if signal is not None:
            return signal
    return None


async def run_fix_loop(run: DeepRun) -> int:
    """Fix gate, verify, up to three fix/fix-verify rounds, test, commit, then remote CI after a push."""
    signal = await _steps(run, [("fix-gate", _step_fix_gate), ("verify", _step_verify)])
    if signal is not None:
        return signal.exit_code
    for iteration in range(1, FIX_ROUNDS + 1):
        run.fix.iteration = iteration
        for name, step in (("fix", _step_fix), ("fix-verify", _step_fix_verify)):
            round_signal = await _step(run, name, step)
            if isinstance(round_signal, Stop):
                return round_signal.exit_code
            if isinstance(round_signal, BreakLoop):
                break
        else:
            continue
        break
    signal = await _once(run, "test", _step_test)
    if signal is None:
        # The commit uses the fix backend.
        signal = await _once(run, "commit", _step_commit, phase="fix")
    if signal is None and run.fix.push_receipt is not None:
        signal = await _once(run, "remote-ci", _step_remote_ci)
    return 0 if signal is None else signal.exit_code


async def _review_steps(run: DeepRun) -> int:
    signal = await _once(run, "review", _step_committed_review)
    if signal is None and _resolved_diagram_mode(run) != "off":
        signal = await _once(run, "diagram", _step_diagram)
    if signal is not None:
        return signal.exit_code
    if run.input.findings_out is not None:
        # A findings export ends with the artifact: it never posts or fixes.
        return 0
    signal = await _once(run, "post-review", _step_post_review)
    if signal is not None:
        return signal.exit_code
    return await run_fix_loop(run) if run.input.mode == "loop" else 0


def _resolve_test_recipe(run: DeepRun) -> None:
    """Resolve and persist one test recipe; an unresolved command never dispatches a test agent."""
    try:
        recipe = resolve_test_recipe(run.session.test_policy, repo_root=run.session.work.repo)
    except (RecipeConfinementError, OSError) as exc:
        print_warning(console, f"Could not resolve the test recipe: {exc}")
        return
    try:
        persist_test_recipe(run.input.dd, recipe)
    except OSError as exc:
        print_warning(console, f"Could not persist the resolved test recipe: {exc}")
    run.fix.test_recipe = recipe


async def _plan(run: DeepRun, captured: _Captured, index_path: Path, recorder_id: str, started: float) -> bool:
    try:
        await plan_committed_review(
            run, run_id=recorder_id, revision=captured.revision(), index_path=index_path,
            files=list(run.input.changed_files), started=started,
        )
    except (ValueError, SanctionedInputUnavailable, GitError) as exc:
        print_error(console, "Review Plan", str(exc))
        return False
    assert run.review.program is not None
    planned = run.review.program.settings["assignment_policy"]["planned_assignments"]
    print_info(console, f"Review: {len(run.input.changed_files)} changed file(s) in {planned} discovery "
                        "assignment(s), then a fresh challenge of every claim.")
    if run.input.mode == "loop":
        print_info(console, "Fixing is selected: confirmed findings go to the fix gate.")
    return True


def _seal_interrupted(run: DeepRun, exc: BaseException) -> None:
    """Seal what the review admitted before a failure or cancellation escapes, or refresh a sealed report."""
    coverage = run.review.coverage
    if coverage is None:
        return
    try:
        if coverage.is_finalized:
            refresh_review_report(run)
        elif isinstance(exc, Exception):
            finalize_review(run, "failed", stop=StopRecord.of(exc, "pipeline"))
        else:
            finalize_review(run, "cancelled")
    except Exception as final_exc:
        exc.add_note(f"Terminal review finalization failed: {type(final_exc).__name__}")
        print_warning(console, f"Terminal review finalization failed: {type(final_exc).__name__}")


def _finish_review(run: DeepRun, exit_code: int) -> int:
    """Seal the review with the step outcome, or refresh a fixing run's report."""
    coverage = run.review.coverage
    if coverage is not None and not coverage.is_finalized:
        try:
            return finalize_review(run, "completed" if exit_code == 0 else "failed") or exit_code
        except (OSError, ValueError) as exc:
            print_error(console, "Findings Artifact", f"Terminal review finalization failed: {exc}")
            return 1
    if coverage is not None and run.input.mode == "loop":
        try:
            refresh_review_report(run)
        except (OSError, ValueError, TypeError, RecursionError) as exc:
            run.review.report_diagnostic = f"Review report unavailable: {type(exc).__name__}"
            print_warning(console, run.review.report_diagnostic)
    return exit_code


def _review_mode(session: RunSession) -> DeepMode:
    match session.spec.mode:
        case FixLoopMode():
            return "loop"
        case PRCommentMode():
            return "comment"
        case _:
            return "review"


async def _execute_review(run: DeepRun, captured: _Captured) -> int:
    pipeline = run.session.pipeline()
    profile = run.session.profile
    try:
        with review_deadline_scope(pipeline.review_wall_budget_s, diff=captured.diff,
                                   scale_deadline=profile.source_kind == "default"):
            exit_code = await _review_steps(run)
    except BaseException as exc:
        _seal_interrupted(run, exc)
        raise
    exit_code = _finish_review(run, exit_code)
    # Cleanup follows every success, including a declined gate; failures and findings exports keep evidence.
    if exit_code == 0 and run.input.findings_out is None:
        await _perform_cleanup(run)
    return exit_code


async def run_review(session: RunSession, run_artifacts: _RunArtifacts) -> int:
    """Review the frozen diff, then post, export or fix as the run mode selects; return the exit code."""
    started = clock.monotonic()
    mode = _review_mode(session)
    captured = _capture(session, diagram=False)
    if isinstance(captured, int):
        return captured
    _retain_task(session, run_artifacts, captured)
    session = replace(session, work=captured.work)
    no_diff = not captured.diff.strip()
    if no_diff:
        print_warning(console, "No diff found -- nothing to review")
    review_input, index_path = _review_input(session, captured, mode)
    flow = DaydreamRunFlow.DEEP if mode == "loop" else DaydreamRunFlow.TTT
    async with _open_recorder(session, run_artifacts, flow) as recorder:
        _print_preamble(session, captured.work)
        run = DeepRun(session=session, input=review_input)
        if not await _plan(run, captured, index_path, recorder.session_id, started):
            return 1
        _resolve_test_recipe(run)
        if no_diff:
            return finalize_review(run, "completed")
        return await _execute_review(run, captured)


async def run_diagram(session: RunSession, run_artifacts: _RunArtifacts) -> int:
    """Draw grounded diagrams for the frozen diff, then post or export them."""
    captured = _capture(session, diagram=True)
    if isinstance(captured, int):
        return captured
    _retain_task(session, run_artifacts, captured)
    if not captured.diff.strip():
        print_warning(console, "No diff found -- nothing to diagram")
        return 0
    review_input, _ = _review_input(session, captured, "diagram")
    async with _open_recorder(session, run_artifacts, DaydreamRunFlow.DIAGRAM):
        _print_preamble(session, captured.work)
        if captured.dirty_snapshot:
            print_error(console, "Findings Artifact", "Commit-bound export requires a clean analyzed checkout")
            return 1
        run = DeepRun(session=session, input=review_input)
        with review_deadline_scope(session.pipeline().review_wall_budget_s, diff=captured.diff,
                                   scale_deadline=session.profile.source_kind == "default"):
            signal = await _steps(run, [("diagram", _step_diagram), ("post-diagram", _step_post_diagram)])
        return 0 if signal is None else signal.exit_code
