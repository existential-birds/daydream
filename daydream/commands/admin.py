"""Admin commands and their argument parsing."""

import argparse
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

from rich.console import Console

from daydream.agent import console
from daydream.evidence.journal import read_document_view
from daydream.evidence.models import DOCUMENT_SUFFIX, RUN_DOCUMENT_NAME, SIBLINGS_DIRNAME, collect_trajectory_paths
from daydream.findings import FindingsArtifact, FindingsValidationError, load_findings_artifact
from daydream.git.github import GitHubClient
from daydream.git.models import GitError, GitHubAuth, RepoId
from daydream.pricing import effective_prices
from daydream.reconcile import fetch_prior_findings, partition, resolve_threads
from daydream.review_publish.models import (
    DEFAULT_RENDERERS,
    FALLBACK_RUN_INFO,
    PRInfo,
    PublishFailed,
    RunUsageSummary,
    render_run_info,
    usage_from_documents,
)
from daydream.review_publish.publish import (
    PublishPolicy,
    ReviewSubmission,
    bot_login,
    publish_review,
)
from daydream.review_reporting import render_github_review_context, render_review_run_id
from daydream.reviews.diagrams import (
    post_diagram_artifact,
    render_diagram_blocks_from_payload,
    validate_diagram_payload,
)
from daydream.ui import create_console, print_error, print_info, print_warning

if TYPE_CHECKING:
    from collections.abc import Iterator


def _build_summarize_parser() -> argparse.ArgumentParser:
    """Build the summarize parser before review parsing can consume its positional path."""
    parser = argparse.ArgumentParser(
        prog="daydream summarize",
        description=(
            "Print run-info markdown (rollup + per-phase breakdown table) "
            "for an evidence document or run directory."
        ),
    )
    parser.add_argument(
        "path",
        type=Path,
        metavar="PATH",
        help=(
            "Either an evidence document (.jsonl) or a run directory containing "
            "evidence.jsonl (and optional forks/ siblings)."
        ),
    )
    return parser


def _summary_paths(path: Path) -> list[Path] | str:
    """Return the evidence documents under *path*, or why it names none."""
    if not path.exists():
        return f"path does not exist: {path}"
    if path.is_file():
        if path.name.endswith(DOCUMENT_SUFFIX):
            return [path]
        return f"file must be a {DOCUMENT_SUFFIX} evidence document: {path}"
    if not path.is_dir():
        return f"path is not a file or directory: {path}"
    return collect_trajectory_paths(path) or f"no {RUN_DOCUMENT_NAME} or {SIBLINGS_DIRNAME}/ found under {path}"


def summarize(path: Path) -> int:
    """Print an evidence document or run directory as the PR-comment run-info block.

    A directory includes the root and sibling evidence documents. Return 1 for
    unresolved input and 2 when the renderer fell back: no document parsed into
    phase-tagged steps (unparseable, or parsed without any Daydream phase).
    """
    paths = _summary_paths(path)
    if isinstance(paths, str):
        # Errors go to stderr so stdout stays clean for the markdown summary.
        print_error(Console(stderr=True), "Invalid Path", paths)
        return 1
    try:
        output = render_run_info(usage_from_documents(_documents(paths), effective_prices()))
    except (KeyError, TypeError, ValueError):
        output = render_run_info(RunUsageSummary())
    print(output)
    return 2 if FALLBACK_RUN_INFO in output else 0


def _documents(paths: list[Path]) -> Iterator[dict[str, Any]]:
    """Read each evidence document independently, skipping unreadable ones so the rest still count."""
    for path in paths:
        try:
            yield read_document_view(path.read_bytes())
        except Exception:  # noqa: BLE001 - per-file resilience
            continue


def _handle_summarize_command(argv: list[str]) -> int:
    """Dispatch ``daydream summarize``."""
    return summarize(_build_summarize_parser().parse_args(argv).path)


def _handle_evidence_command(argv: list[str]) -> int:
    """Handle ``daydream evidence verify`` and ``daydream evidence unpack``."""
    import json

    from daydream.dataset import StoreError, materialize_run_directory
    from daydream.diagnostics import sanitize_verbose_message
    from daydream.evidence.documents import verify_run_evidence

    parser = argparse.ArgumentParser(
        prog="daydream evidence",
        description="Verify or unpack a run's local OpenTelemetry evidence: every document's seal, "
                    "record count and SHA-256.",
    )
    sub = parser.add_subparsers(dest="action", required=True)
    verify = sub.add_parser("verify", help="Verify one run directory (runs/<session_id>/).")
    verify.add_argument("run_dir", type=Path, metavar="RUN_DIR")
    unpack = sub.add_parser("unpack", help="Materialize a run-record.jsonl file into a run directory.")
    unpack.add_argument("run_record", type=Path, metavar="RUN_RECORD")
    unpack.add_argument("out_dir", type=Path, metavar="OUT_DIR")
    args = parser.parse_args(argv)
    if args.action == "unpack":
        try:
            materialized = materialize_run_directory(args.run_record, args.out_dir)
        except (StoreError, ValueError, OSError) as exc:
            detail = (
                exc.code
                if isinstance(exc, StoreError)
                else f"{type(exc).__name__}: {sanitize_verbose_message(exc)}"
            )
            print_error(console, "Evidence unpack failed", detail)
            return 1
        report = verify_run_evidence(materialized)
        summary = {"run_dir": str(args.out_dir), "complete": report["complete"], "documents": len(report["documents"])}
        print(json.dumps(summary, indent=2))
        return 0
    report = verify_run_evidence(args.run_dir)
    print(json.dumps(report, indent=2))
    return 0 if report["complete"] else 1


def _build_post_findings_parser() -> argparse.ArgumentParser:
    """Parse the unattended Phase B artifact and event-derived PR/head/repository target."""
    parser = argparse.ArgumentParser(
        prog="daydream post-findings",
        description=(
            "Validate a Phase A findings artifact against event-derived facts and "
            "post new findings to the PR (privileged Phase B poster; unattended)."
        ),
    )
    parser.add_argument(
        "artifact",
        type=Path,
        metavar="ARTIFACT",
        help="Path to the findings artifact written by --findings-out.",
    )
    parser.add_argument(
        "--target",
        type=Path,
        metavar="PATH",
        help="Checkout directory for diagram evidence and GitHub operations (default: cwd).",
    )
    parser.add_argument(
        "--pr",
        type=int,
        required=True,
        dest="pr_number",
        metavar="N",
        help="Event-derived target PR number.",
    )
    parser.add_argument(
        "--head-sha",
        required=True,
        metavar="SHA",
        help="Event-derived PR head SHA the artifact must declare.",
    )
    parser.add_argument(
        "--repo",
        required=True,
        metavar="OWNER/REPO",
        help="Event-derived repository slug the artifact must declare.",
    )
    parser.add_argument(
        "--base-sha",
        metavar="SHA",
        help="Independently trusted requested base tip (required for immutable findings).",
    )
    parser.add_argument(
        "--comparison-sha",
        metavar="SHA",
        help="Independently trusted original comparison base (required for immutable findings).",
    )
    parser.add_argument(
        "--bot-login",
        metavar="LOGIN",
        help="Bot login (App slug) for prior-finding author filtering. "
        "Defaults to $DAYDREAM_BOT_HANDLE.",
    )
    parser.add_argument(
        "--approve-on-clean",
        action="store_true",
        help="Approve the PR when the complete review posted has no findings "
        "that block approval (issue #343): post event: 'APPROVE' instead of "
        "'COMMENT'.",
    )
    return parser


def _handle_post_findings_command(argv: list[str]) -> int:
    """Validate the artifact before GitHub writes, then reconcile and post findings.

    Rejected diagrams warn and are dropped without failing valid findings. Return
    1 for validation, inventory, or posting failures; otherwise 0. No agent runs.
    """
    parser = _build_post_findings_parser()
    args = parser.parse_args(argv)
    if "/" not in args.repo:
        parser.error(f"--repo must be an OWNER/REPO slug, got {args.repo!r}")

    target_dir = (args.target if args.target is not None else Path.cwd()).resolve()
    if not target_dir.is_dir():
        parser.error(f"--target must be an existing directory: {target_dir}")

    event = ArtifactEvent(repo=args.repo, pr_number=args.pr_number, head_sha=args.head_sha, base_sha=args.base_sha,
                          comparison_sha=args.comparison_sha, bot_login=args.bot_login,
                          approve_on_clean=args.approve_on_clean)
    return publish_findings_artifact(target_dir, args.artifact, event, auth=None, console=create_console())


@dataclass(frozen=True)
class ArtifactEvent:
    """Event-derived facts a privileged poster trusts over anything the artifact declares."""

    repo: str
    pr_number: int
    head_sha: str
    base_sha: str | None = None
    comparison_sha: str | None = None
    bot_login: str | None = None
    approve_on_clean: bool = False


def publish_findings_artifact(target_dir: Path, artifact_path: Path, event: ArtifactEvent, *,
                              auth: GitHubAuth | None, console: Console) -> int:
    """Validate an artifact against event facts, reconcile prior bot comments, then publish.

    No agent work or prompting occurs. Every current finding, including ones already posted,
    takes part in the approval gate. An invalid optional diagram is dropped; a diagram-only
    artifact fails when its only deliverable is invalid. Return 0 for success or nothing new.
    """

    login = bot_login(event.bot_login, console)
    try:
        artifact = load_findings_artifact(
            artifact_path, expected_repo=event.repo, expected_pr_number=event.pr_number,
            expected_head_sha=event.head_sha, expected_base_sha=event.base_sha,
            expected_comparison_sha=event.comparison_sha)
    except FindingsValidationError as exc:
        print_error(console, "Findings Artifact Rejected", str(exc))
        return 1
    repo = RepoId.require(event.repo)
    pr = PRInfo(event.pr_number, event.head_sha, "", "", "", repo.owner, repo.name, "")
    # A diagram artifact carries no fingerprints: reconciling it would minimize every open finding.
    if artifact.kind == "diagram":
        return post_diagram_artifact(artifact.diagrams, pr, target_dir, console=console, bot_login=login, auth=auth)
    client = GitHubClient(auth)
    try:
        prior = fetch_prior_findings(client, event.repo, event.pr_number, bot_login=login, console=console)
    except GitError as exc:
        print_error(console, "Prior-Finding Inventory Failed", str(exc))
        return 1
    warnings = artifact.review_warnings + artifact.coverage_notice
    plan = partition([placement.finding.fingerprint for placement in artifact.findings], prior)
    if plan.stale and artifact.analysis_complete and not warnings:
        resolved, failed = resolve_threads(client, plan.stale, console=console)
        print_info(console, f"Stale findings minimized: {resolved} succeeded, {failed} failed.")
    run_id = render_review_run_id(artifact.terminal_result)
    run_info = (artifact.run_info if artifact.run_info is not None else render_run_info(RunUsageSummary()))
    submission = ReviewSubmission(
        pr=pr, placements=tuple(p for p in artifact.findings if p.finding.fingerprint in set(plan.new)),
        run_info=run_info + (f"\n\n{run_id}" if run_id else ""), renderers=DEFAULT_RENDERERS,
        approve=event.approve_on_clean and artifact.analysis_complete and not warnings
        and not any(placement.finding.blocks_approval for placement in artifact.findings),
        diagram_blocks=_artifact_diagrams(artifact, target_dir, pr, auth, console),
        review_warnings=artifact.review_warnings,
        review_summary=render_github_review_context(artifact.terminal_result,
                                                    review_warnings=artifact.review_warnings))
    policy = PublishPolicy(author=login, complete=artifact.analysis_complete, has_findings=bool(artifact.findings))
    result = publish_review(client, submission, policy, console=console)
    return int(isinstance(result, PublishFailed))


def _artifact_diagrams(artifact: FindingsArtifact, target_dir: Path, pr: PRInfo, auth: GitHubAuth | None,
                       console: Console) -> str | None:
    """Render optional diagrams that validate; a problem drops only the diagram, never the findings."""

    if not isinstance(artifact.diagrams, dict):
        return None
    problem = validate_diagram_payload(artifact.diagrams, target_dir=target_dir, head_sha=pr.head_sha,
                                       repo_slug=pr.slug, auth=auth)
    if problem is not None:
        print_warning(console, f"Diagram dropped (the findings are still posted): {problem}")
        return None
    return render_diagram_blocks_from_payload(artifact.diagrams) or None


def _build_setup_parser() -> argparse.ArgumentParser:
    """Parse setup or read-only --verify for exactly one repo/org scope; setup registers the App,
    deposits secrets, and proposes workflows.
    """
    parser = argparse.ArgumentParser(
        prog="daydream setup",
        description=(
            "Set up a self-hosted Daydream review bot: register the GitHub App, "
            "deposit credentials as Actions secrets, and land the workflows via a PR."
        ),
    )
    parser.add_argument(
        "target",
        type=Path,
        metavar="TARGET",
        help="Path to the repository working directory to set the bot up in.",
    )
    scope_group = parser.add_mutually_exclusive_group(required=True)
    scope_group.add_argument(
        "--repo",
        metavar="OWNER/REPO",
        help="Deposit secrets/variables and install at repository scope.",
    )
    scope_group.add_argument(
        "--org",
        metavar="NAME",
        help="Deposit secrets/variables and install at organization scope.",
    )
    parser.add_argument(
        "--verify",
        action="store_true",
        help="Run the read-only setup doctor instead of performing setup.",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Re-register the App even if credentials are already deposited.",
    )
    return parser


def _handle_setup_command(argv: list[str]) -> int:
    """Run setup or --verify without an agent trajectory; render GitHub errors as panels and return 1
    on failure.
    """
    from daydream import bot_setup
    from daydream.git.models import GitError
    from daydream.github_app import GitHubAppError

    parser = _build_setup_parser()
    args = parser.parse_args(argv)
    if args.repo is not None and "/" not in args.repo:
        parser.error(f"--repo must be an OWNER/REPO slug, got {args.repo!r}")

    scope = bot_setup.Scope(repo=args.repo, org=args.org)
    target = args.target

    try:
        if args.verify:
            result = bot_setup.run_verify(target, scope=scope)
            bot_setup.print_verify_result(result)
            return 0 if result.ok else 1
        return bot_setup.run_setup(target, scope=scope, force=args.force, anthropic_key=None)
    except (GitHubAppError, GitError) as exc:
        print_error(console, "Setup failed", str(exc))
        return 1
