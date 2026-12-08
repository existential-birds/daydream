"""Finalize one review result inside the recorder, before artifact publication."""
from __future__ import annotations

import copy
import json
from dataclasses import replace
from functools import partial
from pathlib import Path
from typing import TYPE_CHECKING, Any

import jsonschema

from daydream.agent import console
from daydream.artifacts.models import ArtifactSourceUnavailableError
from daydream.committed_review_model import SealedReview, head_line
from daydream.deep.artifacts import DeepArtifact
from daydream.deep.review_state import DeepRun, TerminalReview
from daydream.evidence.lifecycle import phase_scope
from daydream.evidence.models import DaydreamPhase
from daydream.evidence.recorder import get_current_recorder, root_usage
from daydream.findings import (
    FindingsValidationError,
    build_findings_artifact,
    committed_finding_item,
    write_findings_artifact,
)
from daydream.git.github import GitHubClient, pull_request
from daydream.git.models import GitError, RepoId
from daydream.git.repo import GitRepo
from daydream.json_utils import atomic_write_bytes, atomic_write_json, validate_json_schema
from daydream.output_schema import result_array_schema, severity_enum_schema
from daydream.repository_paths import (
    REPOSITORY_FILE_PATH_MAX_LENGTH,
    REPOSITORY_FILE_PATH_SCHEMA,
    git_observed_path_is_confined,
)
from daydream.review_budget import ReasonCode, StopRecord
from daydream.review_publish.models import PRInfo, ReviewFinding, live_usage, render_run_info
from daydream.review_result import FinalizedReview, render_review_warnings, review_warnings, validate_terminal_result
from daydream.run_context import current_run_context, resolve_run_context
from daydream.ui import print_error, print_info, print_success, print_warning

if TYPE_CHECKING:
    from daydream.review_output import ReviewContext
    from daydream.review_result import AnalyzedSubject
    from daydream.workspace import WorkContext

# Canonical merged records, relaxed for what a filter_findings hook may rewrite. A file is a
# path of the captured change: finalize_review confines it as Git-observed, never by grammar.
_CANONICAL_ITEMS_SCHEMA = result_array_schema("items", {
    "id": {"type": "integer"}, "description": {"type": "string"}, "rationale": {"type": "string"},
    "file": {"type": "string", "minLength": 1, "maxLength": REPOSITORY_FILE_PATH_MAX_LENGTH},
    "line": {"type": ["integer", "null"]}, "confidence": {"enum": ["HIGH", "MEDIUM", "LOW"]},
    "evidence": {"type": "string"}, "lens": {"type": "string", "enum": ["per-stack"]},
    "severity": severity_enum_schema(),
    "related_files": {"type": ["array", "null"], "items": REPOSITORY_FILE_PATH_SCHEMA},
    "source_uids": {"type": ["array", "null"], "items": {"type": "string"}},
})
_CANONICAL_ITEMS_SCHEMA["additionalProperties"] = True
_CANONICAL_ITEMS_SCHEMA["properties"]["items"]["items"].update(
    additionalProperties=True, required=["id", "description", "file", "line", "rationale"])


def _load_canonical_items(repo: Path, path: Path) -> list[dict[str, Any]]:
    """Read merged items that a filter_findings hook may have rewritten; raise on any malformed record.

    Canonical items carry host identities and an integer display ``id``; confidence and lens are
    optional because the reviewer asserts none, and severity because a hook may drop it, which
    withholds approval. Never normalize malformed records away.
    """
    payload = json.loads(path.read_text(encoding="utf-8"))
    validate_json_schema(payload, _CANONICAL_ITEMS_SCHEMA)
    if not all(git_observed_path_is_confined(repo, item["file"], allow_leaf_symlink=True) for item in payload["items"]):
        raise ValueError("a finding path is not a confined repository path")
    items: list[dict[str, Any]] = payload["items"]
    return items


def refresh_review_report(ctx: DeepRun, *, no_diff: bool = False) -> ReviewContext:
    """Refresh presentation after authorized work without refreezing or republishing review authority."""
    from daydream.artifacts.session import review_output_path_for
    from daydream.deep.render import (
        insert_change_summary_section,
        insert_review_context,
        render_report,
    )
    from daydream.deep.report_context import REPORT_CONTEXT, collect_report_context
    from daydream.review_output import render_change_summary_section

    terminal, dd = ctx.review.terminal, ctx.input.dd
    assert terminal is not None
    result, items = terminal.result, terminal.items
    context = collect_report_context(dd, author_unavailable=ctx.review.author_context_unavailable)
    atomic_write_json(dd / REPORT_CONTEXT, context.model_dump(mode="json"))
    deep_report = DeepArtifact.MERGED_REPORT.at(dd)
    # The current deep report is the only source of report sections. The routed
    # canonical path can still contain a previous run's detached public report.
    if not no_diff and result['projection_valid'] and deep_report.is_file():
        existing = deep_report.read_text(encoding='utf-8')
    else:
        existing = render_report(items)
    # Supervision rendered before recording its own completion, so its generated
    # prefix may be stale. Replace only that host prefix with frozen evidence.
    if existing.startswith('⚠️ **Review incomplete.** '):
        _, anchor, body = existing.partition('# Review\n')
        if anchor:
            existing = anchor + body
    if (change_summary := terminal.change_summary) is not None:
        existing = insert_change_summary_section(existing, render_change_summary_section(change_summary))
    warning = render_review_warnings(review_warnings(result))
    if warning:
        existing = warning + '\n\n' + existing
    rendered = insert_review_context(
        existing, context, result, findings_count=len(items),
        confidence=terminal.confidence, risk=terminal.risk,
    ).encode('utf-8')
    output = review_output_path_for(ctx.session.work.repo, session=ctx.session.artifacts,
                                   allow_standalone=ctx.session.allow_standalone_artifacts)
    for report in {deep_report, output}:
        atomic_write_bytes(report, rendered)
    return context


def _author_description(ctx: DeepRun) -> str | None:
    """The author's description of the analyzed head: embedder-frozen text, else the open PR's own body."""
    from daydream.committed_review import bounded_author_description, fit_author_context
    from daydream.deep.report_context import retain_author_context

    work, pr_number = ctx.session.work, ctx.session.target.pr_number
    frozen = bounded_author_description(ctx.session.spec.review.author)
    description: str | None = None
    head = work.head_sha
    if frozen is not None:
        description = frozen.for_head(head)
    elif pr_number is not None:
        try:
            slug = ctx.session.target.repo
            view = (None if slug is None else
                    pull_request(GitHubClient(ctx.session.github.auth), RepoId.require(slug), pr_number))
        except GitError as exc:
            print_warning(console, f"Could not load PR #{pr_number} description ({exc}); "
                                   "continuing without PR description context")
            view = None
        if view is not None:
            state, head = view.state, view.head.sha or None
            if state and state.upper() != "OPEN" or head and work.head_sha and head != work.head_sha:
                print_warning(console, f"PR #{pr_number} is not open at the analyzed head; "
                                       "skipping its description")
            else:
                description = view.body or None
                if description is not None and (fitted := fit_author_context(description)) != description:
                    print_warning(console, f"PR #{pr_number} description exceeds the reviewer's context "
                                           "bound; the reviewer receives a truncated copy")
                    description = fitted
    ctx.review.author_context_unavailable = True
    try:
        retain_author_context(ctx.input.dd, description, head)
    except (OSError, ValueError, TypeError, RecursionError) as exc:
        print_warning(console, f'Author report context unavailable: {type(exc).__name__}')
    else:
        ctx.review.author_context_unavailable = False
    return description if description and description.strip() else None


async def plan_committed_review(ctx: DeepRun, *, run_id: str, subject: AnalyzedSubject, started: float) -> None:
    """Plan the run's only reviewer on the flow's own workspace, session and backends, before any model work."""
    from daydream import review_planning
    from daydream.review_scheduler import ReviewChange, ReviewPlan

    session = ctx.session
    settings = review_planning.review_settings(session.profile)
    description = _author_description(ctx)
    backends = {}
    # A bound review context stays on its adapter instance, so the reviewer never shares one with a later phase.
    reviewers = replace(session, backends=session.backends.fresh())
    for kind, phase in review_planning.REVIEW_PHASES:
        backends[kind] = reviewers.backend_for(phase)
        review_planning.bind_native_context(
            settings, kind, phase, session.models.backend(phase), backends[kind], session.work.source)
    await review_planning.bind_optional_fast_backends(session.models, settings, backends, session.work.source)
    requested = frozenset(name for name, on in (("change_summary", session.change_summary), ("risk", session.risk))
                          if on)
    ctx.review.program = await review_planning.plan_review(session.profile, session.work, backends, settings,
                                                           ReviewPlan(
        run_id=run_id, subject=subject, started=started, requested=requested, change=ReviewChange(
            ctx.input.diff_path, list(ctx.input.changed_files), (ctx.input.graph.edges, ctx.input.graph.complete),
            session.work.reviewed_worktree),
        # Captured untrusted author context: never authoritative over a claim.
        historical_context=None if description is None else {"context": description}))


async def _step_committed_review(ctx: DeepRun) -> None:
    """Dispatch the planned review; its confirmed findings become the canonical items, even when it ends early."""
    program = ctx.review.program
    assert program is not None, "the review is planned before its step runs"
    filter_findings = resolve_run_context().hooks.filter_findings

    def publish_items() -> None:
        # Every consumer reads the line as a head line, so a location only the old side has carries none.
        items = [{**committed_finding_item(finding), "line": head_line(finding)}
                 for finding in program.review.findings()]
        atomic_write_json(ctx.input.items_file, {"items": items if filter_findings is None else filter_findings(items)})

    try:
        await program.dispatch(get_current_recorder())
    except BaseException:
        await program.quiesce()
        publish_items()
        raise
    await program.quiesce()
    # The host projection is this flow's merge: it alone produces the canonical items.
    async with phase_scope(DaydreamPhase.MERGE, stage="committed-findings"):
        publish_items()


def _deliver_finalized_review(result: dict[str, Any], items: list[dict[str, Any]],
                              *, summary: dict[str, Any] | None = None) -> None:
    """Deliver frozen authority, with the run's usage, at the native terminal validation boundary."""
    context = current_run_context()
    handler = None if context is None else context.review_result_handler
    if handler is not None:
        validate_terminal_result(result)
        usage = {} if (ledger := root_usage()) is None else ledger.usage()
        handler(FinalizedReview(copy.deepcopy(result), copy.deepcopy(items), usage, copy.deepcopy(summary or {})))


def _print_outcome(sealed: SealedReview, delivered: int) -> None:
    from daydream.review_output import allowance_sentence, confidence_sentence, risk_sentence

    result, confirmed = sealed.terminal_result, len(sealed.findings)
    outcome = (f"Review {result.analysis_state}: {delivered or 'no'} confirmed "
               f"finding{'' if delivered == 1 else 's'}"
               + ("." if delivered == confirmed else f" delivered (the reviewer confirmed {confirmed})."))
    confidence_note = confidence_sentence(sealed.confidence, detail=False)
    risk_note = risk_sentence(sealed.risk, detail=False)
    notes = f"{confidence_note} {risk_note}" if risk_note else confidence_note
    if result.analysis_state == "complete":
        print_info(console, f"{outcome} {notes}")
        return
    reasons = [str(code) for code in result.reason_codes]
    unfinished = "; ".join(review_warnings(result.model_dump(mode="json"))) or ", ".join(reasons)
    allowance = allowance_sentence(reasons, str)
    print_warning(console, f"{outcome} Not finished: {unfinished}." + (f" {allowance}" if allowance else "")
                  + f" {notes}")


def finalize_review(ctx: DeepRun, pipeline_state: str, *, stop: StopRecord | None = None) -> int:
    """Seal validated coverage and findings once, without dispatching a model.

    A failed pipeline is retained as run-wide unfinished evidence. A filter_findings hook
    may have rewritten the canonical items; an unusable projection fails the analysis.
    """
    from daydream.review_output import build_review_summary, write_committed_review_output

    program, dd = ctx.review.program, ctx.input.dd
    assert program is not None
    no_diff = not program.review.targets
    if pipeline_state == "failed":
        program.fail(stop or StopRecord(code=ReasonCode.UNEXPECTED_ANALYSIS_FAILURE, owner="pipeline"))
    items: list[dict[str, Any]] = []
    projection_valid = no_diff
    path = ctx.input.items_file
    if not no_diff:
        try:
            items = _load_canonical_items(ctx.session.work.repo, path)
            projection_valid = True
        # Unreadable, undecodable, too deeply nested, unconfined or schema-invalid items.
        except (OSError, ValueError, RecursionError, jsonschema.ValidationError) as exc:
            print_warning(console, f"Cannot validate terminal findings: {type(exc).__name__}")
    sealed = program.seal(projection_valid=projection_valid)
    result = sealed.terminal_result.model_dump(mode="json")
    if program.integrity_failed:
        print_warning(console, 'Captured source integrity failed; rerun the review.')
    atomic_write_json(DeepArtifact.REVIEW_COVERAGE.at(dd), result)
    delivered = len(items)
    _print_outcome(sealed, delivered)
    # A cancelled run hands nothing over, to its embedder or to a poster: the published files hold the sealed result.
    handed_over = pipeline_state != "cancelled"
    summary = build_review_summary(sealed, models=ctx.session.models, recorder=get_current_recorder(),
                                   delivered=delivered if handed_over else 0)
    # Under ``deep/``, a registered public directory: a top-level file would be an unknown public
    # name that refuses the next run, on this build and on an earlier one, once its private proof is gone.
    write_committed_review_output(ctx.session.artifacts, sealed, report_path=DeepArtifact.MERGED_REPORT.at(dd),
                                  result_path=dd / "committed-review.json",
                                  summary=summary, summary_path=dd / "review-summary.json")
    ctx.review.terminal = TerminalReview(result=result, items=items, confidence=sealed.confidence,
                                         risk=sealed.risk, change_summary=sealed.change_summary)
    # Embedded evaluation consumes the same validated result as publication,
    # before optional rendering, without inventing a live GitHub PR target.
    if handed_over:
        _deliver_finalized_review(result, items, summary=summary.model_dump(mode="json"))
    try:
        context = refresh_review_report(ctx, no_diff=no_diff)
    except (OSError, ValueError, TypeError, RecursionError, ArtifactSourceUnavailableError) as exc:
        diagnostic = f'Review report unavailable: {type(exc).__name__}'
        ctx.review.report_diagnostic = diagnostic
        print_warning(console, diagnostic)
        context = None
    ctx.review.report_context = context
    failed = int(result["analysis_state"] == "failed")
    out, pr = ctx.input.findings_out, ctx.input.analyzed_pr
    if out is None or not handed_over:
        return failed
    if pr is None:
        return 1
    write_findings = partial(
        write_findings_for, review_git(ctx.session.work), out, findings_from_items(items),
        run_info=render_run_info(live_usage()),
        review_warnings=review_warnings(result),
        captured_pr=pr, terminal_result=result, snapshot_diff=ctx.input.snapshot_diff,
        review_context=None if context is None else context.model_dump(mode="json"),
    )
    if ctx.session.artifacts is None:
        return write_findings(frozen_only=False) or failed
    try:
        return ctx.session.artifacts.code_workspace.run(partial(write_findings, frozen_only=False)) or failed
    except ArtifactSourceUnavailableError:
        return write_findings(frozen_only=True) or failed


def review_git(work: WorkContext) -> GitRepo:
    """Git for the reviewed tree: the captured source's own storage when there is one."""
    captured = work.captured_source
    return captured.git if captured is not None and captured.root == work.repo else GitRepo(work.repo)


def findings_from_items(items: list[dict[str, Any]]) -> list[ReviewFinding]:
    """The postable findings of canonical items; an item without a file path has none."""
    return [finding for item in items if (finding := ReviewFinding.from_item(item)) is not None]


def write_findings_for(
    git: GitRepo, out_path: Path, findings: list[ReviewFinding], *, captured_pr: PRInfo,
    **options: Any,  # noqa: ANN401 -- build_findings_artifact keyword arguments
) -> int:
    """Write the artifact for the PR identity the caller captured at run start; return the exit code.

    The writer never resolves a target itself, so an artifact always declares the commit
    its analysis read. Empty findings still produce an artifact so Phase B can clear stale
    comments. ``options`` are ``build_findings_artifact``'s keyword arguments.
    """
    artifact = build_findings_artifact(git, captured_pr, findings, **options)
    try:
        write_findings_artifact(out_path, artifact)
    except FindingsValidationError as exc:
        print_error(console, "Findings Artifact", str(exc))
        return 1
    print_success(console, "Findings artifact prepared.")
    return 0
