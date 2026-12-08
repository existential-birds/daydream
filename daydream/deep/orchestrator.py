"""Typed review orchestrator over one captured diff.

``run_review`` covers report, PR comment, findings export and fixing. It freezes the
diff once, opens the run recorder and then calls its steps in order. A step returns
``Stop`` to end the run; fixing hands off to ``daydream.fix``. Step exceptions
propagate unchanged.
"""

from __future__ import annotations

import copy
import shutil
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, Literal

from daydream import clock
from daydream.agent import console
from daydream.artifacts.session import artifact_dir_for, review_output_path_for
from daydream.config import REVIEW_OUTPUT_FILE
from daydream.deep.review_state import DeepArtifact, DeepMode, DeepRun, ReviewInput, deep_dir, diff_key
from daydream.deep.review_terminal import (
    finalize_review,
    plan_committed_review,
    refresh_review_report,
    step_committed_review,
    step_post_review,
)
from daydream.diff_parser import changed_files
from daydream.evidence.models import DaydreamRunFlow
from daydream.fix.loop import run_fix_loop
from daydream.fix.run import FixRun
from daydream.git.github import GitHubClient
from daydream.git.models import GitError, GitTimeoutError
from daydream.git.repo import GitRepo
from daydream.import_graph import build_import_graph_with_status
from daydream.item_identity import stamp_item_uids
from daydream.observability.spans import step_scope
from daydream.prompt_budget import SanctionedInputUnavailable
from daydream.review_budget import StopRecord
from daydream.review_publish import placement
from daydream.review_result import AnalyzedSubject, analyzed_subject, capture_revision
from daydream.run_artifacts import open_recorder
from daydream.run_context import resolve_run_context
from daydream.run_record.capture import original_task_value
from daydream.run_session import Stop
from daydream.run_spec import FixLoopMode, PRCommentMode
from daydream.severity import severity_sorted
from daydream.ui import print_error, print_info, print_success, print_warning

if TYPE_CHECKING:
    from daydream.review_publish.models import PRInfo
    from daydream.run_artifacts import _RunArtifacts
    from daydream.run_session import RunSession
    from daydream.workspace import WorkContext

type _Step = Callable[[DeepRun], Awaitable[Stop | None]]


@dataclass(frozen=True, kw_only=True)
class _Captured:
    """The frozen diff and the revision identity it was taken from."""

    work: WorkContext
    diff: str
    head: str
    base: str
    pr: PRInfo | None
    pr_base_sha: str | None = None
    tracked_edits: bool = False

    def subject(self) -> AnalyzedSubject:
        source = self.work.captured_source
        source_id = None if source is None else source.source_id
        kind: Literal["local", "worktree", "committed"] = (
            "local" if source_id is not None else "worktree" if self.tracked_edits else "committed")
        return analyzed_subject(kind, self.head, self.base, diff_key(self.diff), pr_base_sha=self.pr_base_sha,
                                source_id=source_id)


def _git_failure(exc: GitError, title: str = "Git Error", prefix: str = "") -> int:
    if isinstance(exc, GitTimeoutError):
        print_error(console, "Git Timeout", f"git timed out under load: {exc}")
    else:
        print_error(console, title, f"{prefix}{exc}")
    return 1


def _export_target(session: RunSession, head: str, base: str) -> PRInfo | int:
    """Resolve the PR that owns a findings export, rejecting a head that moved."""
    work, client, pr_number = session.work, GitHubClient(session.github.auth), session.target.pr_number
    try:
        pr = (placement.find_pr_by_number(work.repo, pr_number, client=client) if pr_number is not None
              else placement.find_open_pr(work.repo, client=client))
    except GitError as exc:
        return _git_failure(exc, prefix="Unable to resolve pull request for findings export: ")
    if pr is None or pr.head_sha != head:
        detail = ("no pull request matches the analyzed checkout" if pr is None
                  else f"analyzed {head[:12]}, PR now points at {pr.head_sha[:12]}")
        print_error(console, "Findings Artifact",
                    f"Target PR does not match the analyzed checkout ({detail}); "
                    "re-run against the new head, or check out and review the superseded commit deliberately.")
        return 1
    return replace(pr, base_sha=base)


def _live_diff(session: RunSession, base: str, head: str) -> tuple[WorkContext, str, bool]:
    """Diff the checkout; findings export reviews the committed head, other runs freeze tracked edits."""
    work, git = session.work, GitRepo(session.work.repo)
    ignore = list(session.spec.review.ignore_paths)
    paths = [".", *(f":(exclude){p.rstrip('/')}" for p in ignore)]
    if session.spec.findings_out is not None:
        return work, git.diff(f"{base}..{head}", paths=paths), False
    tracked = git.has_worktree_edits()
    if tracked:
        try:
            work = replace(work, reviewed_worktree=git.stash_create())
        except GitError as exc:
            # Ranges must never measure moving lines.
            raise _FreezeError(str(exc)) from exc
    if work.reviewed_worktree is None:
        return work, git.branch_diff(work.base_branch, exclude=ignore), tracked
    return work, git.diff(f"{base}..{work.reviewed_worktree}", paths=paths), tracked


class _FreezeError(Exception):
    """Tracked working edits could not be frozen for review."""


def _capture(session: RunSession) -> _Captured | int:
    """Freeze the endpoints and diff once, before any model work."""
    work, pr = session.work, session.work.review_pr
    source = work.captured_source
    try:
        if source is not None:
            # The embedder-frozen source, validated before any model work.
            source.validate()
            return _Captured(work=work, diff=source.diff, head=source.head_sha, base=source.base_sha,
                             pr=pr, pr_base_sha=None if pr is None else pr.pr_base_sha)
        git = GitRepo(work.repo)
        head = git.head_sha()
        base = git.resolve_diff_merge_base(work.base_branch, head)
    except GitError as exc:
        return _git_failure(exc)
    if session.spec.findings_out is not None:
        target = _export_target(session, head, base)
        if isinstance(target, int):
            return target
        pr = target
    return _freeze_live(session, head, base, pr)


def _freeze_live(session: RunSession, head: str, base: str, pr: PRInfo | None) -> _Captured | int:
    try:
        work, diff, tracked = _live_diff(session, base, head)
    except _FreezeError as exc:
        print_error(console, "Git Error", f"Reviewed working edits could not be frozen: {exc}")
        return 1
    except GitTimeoutError as exc:
        return _git_failure(exc)
    except GitError:
        print_error(console, "Git Error", "Unable to determine base branch for diff")
        return 1
    return _Captured(work=work, diff=diff, head=head, base=base, pr=pr, tracked_edits=tracked)


def _retain_task(session: RunSession, run_artifacts: _RunArtifacts, captured: _Captured) -> None:
    if not session.spec.evidence.capture:
        return
    try:
        run_artifacts.capture.original_task = original_task_value(
            replace(session, work=captured.work), analyzed_revision=capture_revision(captured.subject()),
            diff=captured.diff)
    except Exception as exc:  # noqa: BLE001 - evidence retention is best effort and never fails the review
        print_warning(console, f"Original run evidence could not be retained ({type(exc).__name__}).")


def _review_input(session: RunSession, captured: _Captured, mode: DeepMode) -> ReviewInput:
    """Write the diff and a fresh deep directory, and build the changed-file import graph for batching."""
    root, artifacts = captured.work.repo, session.artifacts
    daydream_dir = artifact_dir_for(root, session=artifacts, allow_standalone=artifacts is None)
    daydream_dir.mkdir(exist_ok=True)
    diff_path = daydream_dir / "diff.patch"
    diff_path.write_text(captured.diff)
    dd = deep_dir(root, session=artifacts, allow_standalone=artifacts is None)
    shutil.rmtree(dd, ignore_errors=True)
    dd.mkdir(parents=True, exist_ok=True)
    DeepArtifact.DIFF_KEY.at(dd).write_text(diff_key(captured.diff), encoding="utf-8")
    source = captured.work.captured_source
    changed = list(source.files) if source is not None else changed_files(captured.diff)
    graph: tuple[dict[str, set[str]], bool] = ({}, True)
    if changed:
        try:
            graph = build_import_graph_with_status(changed, root)
        except Exception:  # noqa: BLE001 - batching falls back to an incomplete graph, never failing the run
            graph = ({}, False)
    return ReviewInput(mode=mode, snapshot_diff=captured.diff, diff_path=diff_path, changed_files=tuple(changed),
                       graph=graph, dd=dd, analyzed_pr=captured.pr, findings_out=session.spec.findings_out)


def _print_preamble(session: RunSession, work: WorkContext) -> None:
    branch = work.head_branch
    if not branch:
        try:
            branch = GitRepo(work.repo).current_branch() or ""
        except GitError:
            branch = ""
    console.print()
    print_info(console, f"Target directory: {work.repo}")
    print_info(console, f"Branch: {branch}")
    print_info(console, f"Default backend: {session.models.default_backend()}")
    print_info(console, f"GitHub identity: {session.target.identity}")
    console.print()


async def _once(run: DeepRun, name: str, step: _Step) -> int | None:
    """Run one step inside its observability span; return the exit code of a ``Stop``."""
    with step_scope(name, phase=name) as observed:
        signal = await step(run)
        observed.finish(signal.exit_code if signal is not None else 0)
        return None if signal is None else signal.exit_code


async def _review_steps(run: DeepRun) -> int:
    stopped = await _once(run, "review", step_committed_review)
    if stopped is not None:
        return stopped
    if run.input.findings_out is not None:
        # A findings export ends with the artifact: it never posts or fixes.
        return 0
    stopped = await _once(run, "post-review", step_post_review)
    if stopped is not None or run.input.mode != "loop":
        return stopped or 0
    assert run.review.terminal is not None, "the fix gate follows the sealed review"
    # The fix loop takes the sealed review's canonical items, uid-stamped and severity-ordered.
    items = copy.deepcopy(run.review.terminal.items)
    stamp_item_uids(items)
    ordered = severity_sorted(items)
    return await run_fix_loop(FixRun(session=run.session, dd=run.input.dd, reviewed=frozenset(run.input.changed_files),
                                     items=ordered))


async def _plan(run: DeepRun, captured: _Captured, recorder_id: str, started: float) -> bool:
    try:
        await plan_committed_review(run, run_id=recorder_id, subject=captured.subject(), started=started)
    except (ValueError, SanctionedInputUnavailable, GitError) as exc:
        print_error(console, "Review Plan", str(exc))
        return False
    assert run.review.program is not None
    planned = run.review.program.schedule.planned_assignments
    print_info(console, f"Review: {len(run.input.changed_files)} changed file(s) in {planned} discovery "
                        "assignment(s), then a fresh challenge of every claim.")
    if run.input.mode == "loop":
        print_info(console, "Fixing is selected: confirmed findings go to the fix gate.")
    return True


def _seal_interrupted(run: DeepRun, exc: BaseException) -> None:
    """Seal what the review admitted before a failure or cancellation escapes, or refresh a sealed report."""
    if not run.review.planned:
        return
    try:
        if run.review.sealed:
            refresh_review_report(run)
        elif isinstance(exc, Exception):
            finalize_review(run, "failed", stop=StopRecord.of(exc, "pipeline"))
        else:
            finalize_review(run, "cancelled")
    except Exception as final_exc:  # noqa: BLE001 - noted on the escaping failure, which still propagates
        exc.add_note(f"Terminal review finalization failed: {type(final_exc).__name__}")
        print_warning(console, f"Terminal review finalization failed: {type(final_exc).__name__}")


def _finish_review(run: DeepRun, exit_code: int) -> int:
    """Seal the review with the step outcome, or refresh a fixing run's report."""
    if run.review.planned and not run.review.sealed:
        try:
            return finalize_review(run, "completed" if exit_code == 0 else "failed") or exit_code
        except (OSError, ValueError) as exc:
            print_error(console, "Findings Artifact", f"Terminal review finalization failed: {exc}")
            return 1
    if run.review.planned and run.input.mode == "loop":
        try:
            refresh_review_report(run)
        except (OSError, ValueError, TypeError, RecursionError) as exc:
            run.review.report_diagnostic = f"Review report unavailable: {type(exc).__name__}"
            print_warning(console, run.review.report_diagnostic)
    return exit_code


async def _execute_review(run: DeepRun) -> int:
    try:
        exit_code = await _review_steps(run)
    except BaseException as exc:
        _seal_interrupted(run, exc)
        raise
    exit_code = _finish_review(run, exit_code)
    # Cleanup follows every success, including a declined gate; failures and findings exports keep evidence.
    if exit_code == 0 and run.input.findings_out is None:
        await perform_cleanup(run)
    return exit_code


async def perform_cleanup(run: DeepRun) -> None:
    """Remove review output on successful exits when cleanup is enabled.

    Explicit flags win; otherwise --yes accepts, unattended runs retain it, and interactive runs prompt.
    """
    session = run.session
    cleanup = session.spec.presentation.cleanup
    enabled = cleanup if cleanup is not None else resolve_run_context().confirm(
        safe_default=False, question="Cleanup review output after completion? [y/N]", default="n", console=console)
    if not enabled:
        return
    path = review_output_path_for(session.work.repo, session=session.artifacts,
                                  allow_standalone=session.allow_standalone_artifacts)
    if path.exists():
        path.unlink()
        print_success(console, f"Cleaned up {REVIEW_OUTPUT_FILE}")


async def run_review(session: RunSession, run_artifacts: _RunArtifacts) -> int:
    """Review the frozen diff, then post, export or fix as the run mode selects; return the exit code."""
    started = clock.monotonic()
    mode: DeepMode = ("loop" if isinstance(session.spec.mode, FixLoopMode)
                      else "comment" if isinstance(session.spec.mode, PRCommentMode) else "review")
    captured = _capture(session)
    if isinstance(captured, int):
        return captured
    _retain_task(session, run_artifacts, captured)
    session = replace(session, work=captured.work)
    no_diff = not captured.diff.strip()
    if no_diff:
        print_warning(console, "No diff found -- nothing to review")
    review_input = _review_input(session, captured, mode)
    flow = DaydreamRunFlow.DEEP if mode == "loop" else DaydreamRunFlow.TTT
    async with open_recorder(session, run_artifacts, flow) as recorder:
        _print_preamble(session, captured.work)
        run = DeepRun(session=session, input=review_input)
        if not await _plan(run, captured, recorder.session_id, started):
            return 1
        if no_diff:
            return finalize_review(run, "completed")
        return await _execute_review(run)
