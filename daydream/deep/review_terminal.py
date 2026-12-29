"""Plan, dispatch, seal and publish one review inside the recorder, before artifact publication."""

from __future__ import annotations

import copy
import json
import os
from dataclasses import replace
from functools import partial
from typing import TYPE_CHECKING, Annotated, Literal, NotRequired, TypedDict

from pydantic import AfterValidator, ConfigDict, Field, JsonValue, TypeAdapter, with_config

from daydream import review_planning
from daydream.agent import console
from daydream.artifacts.session import review_output_path_for
from daydream.artifacts.storage import ArtifactSourceUnavailableError
from daydream.backends import fanout_concurrency_override
from daydream.committed_review_prompts import bounded_author_description, fit_author_context
from daydream.deep.report import (
    REPORT_CONTEXT,
    collect_report_context,
    render_report,
    render_review_context,
    replace_section,
    retain_author_context,
)
from daydream.deep.review_state import UNPROJECTED, DeepArtifact, DeepRun, TerminalReview
from daydream.evidence.lifecycle import phase_scope
from daydream.evidence.models import DaydreamPhase
from daydream.evidence.recorder import get_current_recorder, root_usage
from daydream.findings import (
    FindingsValidationError,
    Handoff,
    build_findings_artifact,
    committed_finding_item,
    findings_from_items,
    write_findings_artifact,
)
from daydream.git.github import GitHubClient, pull_request
from daydream.git.models import GitError, RepoId
from daydream.git.repo import GitRepo
from daydream.json_utils import atomic_write_bytes, atomic_write_json
from daydream.repository_paths import (
    REPOSITORY_FILE_PATH_MAX_LENGTH,
    git_observed_path_is_confined,
    valid_repository_file_path,
)
from daydream.review_budget import ReasonCode, StopRecord
from daydream.review_output import (
    ReviewContext,
    allowance_sentence,
    confidence_sentence,
    render_change_summary_section,
    render_github_review_context,
    render_review_run_id,
    risk_sentence,
)
from daydream.review_publish import publish
from daydream.review_publish.models import (
    DEFAULT_RENDERERS,
    NoPullRequest,
    PRInfo,
    PublishFailed,
    ReviewFinding,
    render_run_info,
)
from daydream.review_result import FinalizedReview, render_review_warnings, review_warnings, validate_terminal_result
from daydream.review_scheduler import ReviewChange, ReviewPlan
from daydream.run_context import current_run_context, resolve_run_context
from daydream.run_session import Stop
from daydream.ui import print_error, print_info, print_success, print_warning

if TYPE_CHECKING:
    from collections.abc import Mapping
    from pathlib import Path

    from daydream.backends import Backend
    from daydream.committed_review_model import SealedReview
    from daydream.review_planning import ReviewProgram
    from daydream.review_result import AnalyzedSubject
    from daydream.run_session import RunSession
    from daydream.workspace import WorkContext


def _model_path(value: str) -> str:
    if not valid_repository_file_path(value):
        raise ValueError("invalid repository file path")
    return value


@with_config(ConfigDict(strict=True, extra="allow"))
class CanonicalItem(TypedDict):
    """A merged record as a filter_findings hook may rewrite it.

    A file is a path of the captured change: finalize_review confines it as Git-observed, never by
    grammar. Confidence and lens are optional because the reviewer asserts none, and severity
    because a hook may drop it, which withholds approval.
    """

    id: int
    description: str
    rationale: str
    file: Annotated[str, Field(min_length=1, max_length=REPOSITORY_FILE_PATH_MAX_LENGTH)]
    line: int | None
    confidence: NotRequired[Literal["HIGH", "MEDIUM", "LOW"]]
    evidence: NotRequired[str]
    lens: NotRequired[Literal["per-stack"]]
    severity: NotRequired[Literal["high", "medium", "low"]]
    related_files: NotRequired[list[Annotated[str, AfterValidator(_model_path)]] | None]
    source_uids: NotRequired[list[str] | None]
    rule_id: NotRequired[str | None]


@with_config(ConfigDict(strict=True, extra="allow"))
class _Items(TypedDict):
    items: list[CanonicalItem]


_ITEMS = TypeAdapter(_Items)


def _validate_canonical_items(repo: Path, raw_items: object) -> list[dict[str, JsonValue]]:
    """Validate projected items in memory; raise on any malformed, non-JSON, or unconfined record."""
    if raw_items is UNPROJECTED:
        raise ValueError("canonical items were not projected")
    payload = json.loads(json.dumps({"items": raw_items}, allow_nan=False))
    _ITEMS.validate_python(payload)
    items: list[dict[str, JsonValue]] = payload["items"]
    if not all(git_observed_path_is_confined(repo, str(item["file"]), allow_leaf_symlink=True) for item in items):
        raise ValueError("a finding path is not a confined repository path")
    return items


def refresh_review_report(ctx: DeepRun, *, no_diff: bool = False) -> ReviewContext:
    """Refresh presentation after authorized work without refreezing or republishing review authority."""
    terminal, dd = ctx.review.terminal, ctx.input.dd
    assert terminal is not None
    result, items = terminal.result, terminal.items
    context = collect_report_context(dd, author_unavailable=ctx.review.author_context_unavailable)
    atomic_write_json(dd / REPORT_CONTEXT, context.model_dump(mode="json"))
    deep_report = DeepArtifact.MERGED_REPORT.at(dd)
    # The current deep report is the only source of report sections; the routed canonical
    # path can still hold a previous run's detached public report.
    use_existing = not no_diff and result["projection_valid"] and deep_report.is_file()
    existing = deep_report.read_text(encoding="utf-8") if use_existing else render_report(items)
    # Supervision rendered before recording its own completion; replace only that stale host prefix.
    if existing.startswith("⚠️ **Review incomplete.** ") and "# Review\n" in existing:
        existing = "# Review\n" + existing.partition("# Review\n")[2]
    if terminal.change_summary is not None:
        summary = render_change_summary_section(terminal.change_summary)
        existing = replace_section(existing, "## Change summary", summary)
    if warning := render_review_warnings(review_warnings(result)):
        existing = warning + "\n\n" + existing
    rendered = replace_section(existing, "## Review outcome", render_review_context(
        context, result, findings_count=len(items), confidence=terminal.confidence, risk=terminal.risk)).encode()
    session = ctx.session
    output = review_output_path_for(session.work.repo, session=session.artifacts,
                                    allow_standalone=session.allow_standalone_artifacts)
    for report in {deep_report, output}:
        atomic_write_bytes(report, rendered)
    return context


def _open_pr_description(ctx: DeepRun, pr_number: int) -> tuple[str | None, str | None]:
    """The open PR's own body and head, when it is open at the analyzed head."""
    work, slug = ctx.session.work, ctx.session.target.repo
    try:
        view = None if slug is None else pull_request(GitHubClient(ctx.session.github.auth), RepoId.require(slug),
                                                      pr_number)
    except GitError as exc:
        print_warning(console, f"Could not load PR #{pr_number} description ({exc}); "
                               "continuing without PR description context")  # fmt: skip
        return None, work.head_sha
    if view is None:
        return None, work.head_sha
    head = view.head.sha or None
    if (view.state and view.state.upper() != "OPEN") or (head and work.head_sha and head != work.head_sha):
        print_warning(console, f"PR #{pr_number} is not open at the analyzed head; skipping its description")
        return None, head
    if view.body and (fitted := fit_author_context(view.body)) != view.body:
        print_warning(console, f"PR #{pr_number} description exceeds the reviewer's context "
                               "bound; the reviewer receives a truncated copy")  # fmt: skip
        return fitted, head
    return view.body or None, head


def _author_description(ctx: DeepRun) -> str | None:
    """The author's description of the analyzed head: embedder-frozen text, else the open PR's own body."""
    frozen = bounded_author_description(ctx.session.spec.review.author)
    pr_number, head = ctx.session.target.pr_number, ctx.session.work.head_sha
    description: str | None = None
    if frozen is not None:
        description = frozen.for_head(head)
    elif pr_number is not None:
        description, head = _open_pr_description(ctx, pr_number)
    try:
        retain_author_context(ctx.input.dd, description, head)
    except (OSError, ValueError, TypeError, RecursionError) as exc:
        ctx.review.author_context_unavailable = True
        print_warning(console, f"Author report context unavailable: {type(exc).__name__}")
    return description if description and description.strip() else None


def _fanout_ceiling(session: RunSession, backends: Mapping[str, Backend]) -> int | None:
    inputs = session.backends.inputs
    if inputs is None:
        return fanout_concurrency_override(os.environ)
    selected = [inputs.for_backend(session.models.backend(phase)) for _kind, phase in review_planning.REVIEW_PHASES]
    overrides = [inp.fanout_override for inp in selected if inp is not None and inp.fanout_override is not None]
    fast_bound = any(kind in backends for kind in ("discovery_fast", "challenge_fast"))
    if (any(inp is None for inp in selected) or fast_bound) and (
            env_override := fanout_concurrency_override(os.environ)) is not None:
        overrides.append(env_override)
    return min(overrides) if overrides else None


async def plan_committed_review(ctx: DeepRun, *, run_id: str, subject: AnalyzedSubject, started: float) -> None:
    """Plan the run's only reviewer on the flow's own workspace, session and backends, before any model work."""
    session = ctx.session
    settings = review_planning.review_settings(session.profile)
    description = _author_description(ctx)
    # A bound review context stays on its adapter instance, so the reviewer never shares one with a later phase.
    backends, _ = await review_planning.bind_standard_backends(
        session.models, settings, session.work.source,
        pool=session.backends.fresh(), work_repo=session.work.repo, audit=session.audit_workspace)
    requested = frozenset(name for name, on in (("change_summary", session.change_summary), ("risk", session.risk))
                          if on)
    change = ReviewChange(ctx.input.diff_path, list(ctx.input.changed_files), ctx.input.graph,
                          session.work.reviewed_worktree)  # fmt: skip
    # Captured untrusted author context: never authoritative over a claim.
    plan = ReviewPlan(run_id=run_id, subject=subject, started=started, requested=requested, change=change,
                      historical_context=None if description is None else {"context": description},
                      fanout_ceiling=_fanout_ceiling(session, backends))  # fmt: skip
    ctx.review.program = await review_planning.plan_review(session.profile, session.work, backends, settings, plan)


async def step_committed_review(ctx: DeepRun) -> None:
    """Dispatch the planned review; its confirmed findings become the canonical items, even when it ends early."""
    program = ctx.review.program
    assert program is not None, "the review is planned before its step runs"
    filter_findings = resolve_run_context().hooks.filter_findings

    def project_items() -> None:
        claims = program.review.claims.values()
        items = [committed_finding_item(finding, claims) for finding in program.review.findings()]
        ctx.review.projected_items = items if filter_findings is None else filter_findings(items)

    await review_planning.execute_committed_review(program, get_current_recorder(), on_interrupted=project_items)
    # The host projection is this flow's merge: it alone produces the canonical items.
    async with phase_scope(DaydreamPhase.MERGE, stage="committed-findings"):
        project_items()


def _print_outcome(sealed: SealedReview, delivered: int) -> None:
    result, confirmed = sealed.terminal_result, len(sealed.findings)
    outcome = (f"Review {result.analysis_state}: {delivered or 'no'} confirmed finding{'' if delivered == 1 else 's'}"
               + ("." if delivered == confirmed else f" delivered (the reviewer confirmed {confirmed})."))  # fmt: skip
    notes = " ".join(filter(None, (confidence_sentence(sealed.confidence, detail=False),
                                   risk_sentence(sealed.risk, detail=False))))
    if result.analysis_state == "complete":
        print_info(console, f"{outcome} {notes}")
        return
    reasons = [str(code) for code in result.reason_codes]
    unfinished = "; ".join(review_warnings(result.model_dump(mode="json"))) or ", ".join(reasons)
    allowance = allowance_sentence(reasons, str)
    print_warning(console, f"{outcome} Not finished: {unfinished}." + (f" {allowance}" if allowance else "")
                  + f" {notes}")


def _seal(ctx: DeepRun, program: ReviewProgram, pipeline_state: str,
          stop: StopRecord | None) -> tuple[SealedReview, list[dict[str, JsonValue]]]:
    """Seal coverage once; a failed pipeline is run-wide unfinished evidence, and unusable items fail analysis."""
    if pipeline_state == "failed":
        program.fail(stop or StopRecord(code=ReasonCode.UNEXPECTED_ANALYSIS_FAILURE, owner="pipeline"))
    items: list[dict[str, JsonValue]] = []
    projection_valid = not program.review.targets
    if not projection_valid:
        try:
            items = _validate_canonical_items(ctx.session.work.repo, ctx.review.projected_items)
            projection_valid = True
        # Undecodable, too deeply nested, unconfined or schema-invalid items.
        except (ValueError, TypeError, RecursionError) as exc:
            print_warning(console, f"Cannot validate terminal findings: {type(exc).__name__}")
    sealed = program.seal(projection_valid=projection_valid)
    if program.integrity_failed:
        print_warning(console, "Captured source integrity failed; rerun the review.")
    return sealed, items


def _write_derived_items(dd: Path, items: list[dict[str, JsonValue]], *, write: bool) -> None:
    """Write ``merged-items.json`` for run-record capture without letting a derived write fail sealing."""
    if not write:
        return
    try:
        atomic_write_json(DeepArtifact.MERGED_ITEMS.at(dd), {"items": items})
    except OSError as exc:
        print_warning(console, f"Merged items artifact unavailable: {type(exc).__name__}")


def finalize_review(ctx: DeepRun, pipeline_state: str, *, stop: StopRecord | None = None) -> int:
    """Seal validated coverage and findings once, without dispatching a model, then hand them over."""
    program = ctx.review.program
    assert program is not None
    sealed, items = _seal(ctx, program, pipeline_state, stop)
    dd, result = ctx.input.dd, sealed.terminal_result.model_dump(mode="json")
    atomic_write_json(DeepArtifact.REVIEW_COVERAGE.at(dd), result)
    _print_outcome(sealed, len(items))
    # A cancelled run hands nothing over, to its embedder or to a poster: the published files hold the sealed result.
    handed_over = pipeline_state != "cancelled"
    # Under ``deep/``, a registered public directory: a top-level file would be an unknown public
    # name that refuses the next run, on this build and on an earlier one, once its private proof is gone.
    paths = review_planning.CommittedOutputPaths(
        DeepArtifact.MERGED_REPORT.at(dd), dd / "committed-review.json", dd / "review-summary.json")
    summary = review_planning.stage_committed_outputs(
        ctx.session.artifacts, sealed, paths, models=ctx.session.models,
        recorder=get_current_recorder(), delivered=len(items) if handed_over else 0)
    ctx.review.terminal = TerminalReview(result=result, items=items, confidence=sealed.confidence, risk=sealed.risk,
                                         change_summary=sealed.change_summary)  # fmt: skip
    no_diff = result.get("phases", {}).get("no_diff", {}).get("status") == "complete"
    _write_derived_items(dd, items, write=bool(result["projection_valid"] and not no_diff))
    # The run outcome records every sealed state; embedded evaluation consumes the same validated result as
    # publication, before optional rendering.
    context = current_run_context()
    if context is not None:
        usage = {} if (ledger := root_usage()) is None else ledger.usage()
        finalized = FinalizedReview(result, items, usage, summary.model_dump(mode="json"))
        context.outcome.review = copy.deepcopy(finalized)
        if handed_over and context.review_result_handler is not None:
            validate_terminal_result(result)
            context.review_result_handler(copy.deepcopy(finalized))
    try:
        ctx.review.report_context = refresh_review_report(ctx, no_diff=not program.review.targets)
    except (OSError, ValueError, TypeError, RecursionError, ArtifactSourceUnavailableError) as exc:
        ctx.review.report_diagnostic = f"Review report unavailable: {type(exc).__name__}"
        print_warning(console, ctx.review.report_diagnostic)
    failed = int(result["analysis_state"] == "failed")
    return failed if ctx.input.findings_out is None or not handed_over else _export_findings(ctx, items) or failed


def _export_findings(ctx: DeepRun, items: list[dict[str, JsonValue]]) -> int:
    """Write the poster's artifact for the captured PR; without a captured PR the export fails."""
    out, pr, terminal = ctx.input.findings_out, ctx.input.analyzed_pr, ctx.review.terminal
    if pr is None or out is None or terminal is None:
        return 1
    context = ctx.review.report_context
    handoff = Handoff(terminal.result, ctx.input.snapshot_diff, run_info=render_run_info(root_usage()),
                      review_warnings=review_warnings(terminal.result),
                      review_context=None if context is None else context.model_dump(mode="json"))  # fmt: skip
    write = partial(write_findings_for, review_git(ctx.session.work), out, findings_from_items(items), captured_pr=pr)
    if ctx.session.artifacts is None:
        return write(handoff=handoff)
    try:
        return ctx.session.artifacts.code_workspace.run(partial(write, handoff=handoff))
    except ArtifactSourceUnavailableError:
        return write(handoff=replace(handoff, frozen_only=True))


def review_git(work: WorkContext) -> GitRepo:
    """Git for the reviewed tree: the captured source's own storage when there is one."""
    captured = work.captured_source
    return captured.git if captured is not None and captured.root == work.repo else GitRepo(work.repo)


def write_findings_for(git: GitRepo, out_path: Path, findings: list[ReviewFinding], *, captured_pr: PRInfo,
                       handoff: Handoff) -> int:
    """Write the artifact for the PR identity captured at run start; return the exit code.

    An artifact always declares the commit its analysis read; empty findings still produce one so
    Phase B can clear stale comments.
    """
    try:
        write_findings_artifact(out_path, build_findings_artifact(git, captured_pr, findings, handoff))
    except FindingsValidationError as exc:
        print_error(console, "Findings Artifact", str(exc))
        return 1
    print_success(console, "Findings artifact prepared.")
    return 0


async def step_post_review(ctx: DeepRun) -> Stop | None:
    """Offer to post in loop mode; ``--comment`` auto-posts.

    In comment mode posting is the run's deliverable, so a missing PR or a failed GitHub
    submission ends the run with exit code 1 instead of the default flow's warn-and-continue
    (#8). Report-only review mode never resolves a PR or posts.
    """
    if ctx.review.planned and not ctx.review.sealed:
        finalize_review(ctx, "completed")
    # A review without usable evidence still publishes its truthful notice, then fails the run.
    failed = ctx.review.analysis_failed
    if ctx.input.mode == "review":
        return Stop(1) if failed else None
    run, terminal, pinned = resolve_run_context(), ctx.review.terminal, ctx.input.analyzed_pr
    assert terminal is not None, "post-review runs after the review is sealed"
    result, work, comment = terminal.result, ctx.session.work, ctx.input.mode == "comment"
    if comment and pinned is None:
        print_warning(console, "Committed PR target was not captured; rerun the review before posting.")
        return Stop(1)
    warnings = review_warnings(result)
    review = publish.SealedReview(
        findings=tuple(findings_from_items(terminal.items)),
        run_info=render_run_info(root_usage()) + "\n\n" + render_review_run_id(result),
        renderers=run.hooks.comment_renderer or DEFAULT_RENDERERS, complete=result["analysis_state"] == "complete",
        findings_readable=result["projection_valid"] is True, approve_on_clean=ctx.session.spec.review.approve_on_clean,
        review_warnings=warnings, review_summary=render_github_review_context(result, review_warnings=warnings))
    # Loop mode asks before posting to the branch's PR; comment mode posts to the captured PR without asking.
    target = publish.LiveTarget(git=review_git(work), publication_dir=work.repo, pr_number=ctx.session.target.pr_number,
                                author=run.github_identity.login,
                                confirm=partial(run.confirm, safe_default=False, default="n", console=console))
    if comment:
        target = replace(target, publication_dir=work.source, pinned=pinned, snapshot_diff=ctx.input.snapshot_diff,
                         confirm=None)
    outcome = publish.publish_sealed_review(review, target, auth=ctx.session.github.auth, console=console)
    return Stop(1) if failed or (comment and isinstance(outcome, NoPullRequest | PublishFailed)) else None
