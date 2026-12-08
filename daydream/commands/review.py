"""Review commands and their argument parsing."""

import argparse
import sys
from pathlib import Path
from typing import Any

from daydream.commands import common
from daydream.run_spec import (
    BranchTarget,
    DiagramOnlyMode,
    FindingsExportMode,
    FixLoopMode,
    GitTarget,
    LocalCheckout,
    LocalReviewMode,
    PinnedPRTarget,
    PRCommentMode,
    ReviewOptions,
    RunMode,
    RunSpec,
)


class _HelpAllAction(argparse.Action):
    """Rebuild and print full help while preserving the ordinary parser semantics."""

    def __call__(
        self,
        parser: argparse.ArgumentParser,
        _namespace: argparse.Namespace,
        _values: Any,
        _option_string: str | None = None,
    ) -> None:
        _build_main_parser(full_help=True).print_help()
        parser.exit()


def _build_main_parser(*, full_help: bool = False) -> argparse.ArgumentParser:
    """Build review arguments with identical parsing in both help modes; full_help affects visibility
    only.
    """
    parser = argparse.ArgumentParser(
        prog="daydream",
        description="Automated code review and fix loop.",
        epilog=(
            "Phase A emission: `daydream --review --findings-out PATH` writes a "
            "strict-schema findings artifact (fingerprints + comment placement) "
            "for the privileged `daydream post-findings` poster."
        ) if full_help else None,
    )

    parser.add_argument(
        "--help-all",
        action=_HelpAllAction,
        nargs=0,
        default=argparse.SUPPRESS,
        help="Show all flags, including advanced ones, then exit.",
    )

    parser.add_argument(
        "target",
        nargs="?",
        metavar="TARGET",
        help="Target directory (default: prompt interactively).",
    )

    # Output mode (mutually exclusive; default = report-only review)
    output_group = parser.add_mutually_exclusive_group()
    output_group.add_argument(
        "--fix",
        action="store_true",
        help="Review, then offer fixes, test, commit and push.",
    )
    output_group.add_argument(
        "--comment",
        action="store_true",
        help="Review and post inline PR comments, then exit (no fix, no test).",
    )
    output_group.add_argument(
        "--review",
        action="store_true",
        help="Review and write a report to terminal/markdown, then exit (the default).",
    )
    # Require the diagram kind so an optional value cannot consume the positional target path.
    output_group.add_argument(
        "--diagram-only",
        choices=["auto", "sequence", "flowchart", "both"],
        help="Run only the grounded-diagram flow and post a standalone PR comment, "
             "then exit (auto = whatever is eligible).",
    )
    parser.add_argument(
        "--diagram",
        choices=["auto", "sequence", "flowchart", "both", "off"],
        help="Control grounded diagrams in the review paths (default: off). "
             "Use auto to render every eligible kind, or --diagram-only for the diagram-only mode."
        if full_help else argparse.SUPPRESS,
    )

    # Selection
    parser.add_argument(
        "--branch",
        metavar="BRANCH",
        help="Branch to review (default: cwd's local HEAD).",
    )
    parser.add_argument(
        "--base",
        metavar="BASE",
        help="Base ref to compare against (default: the target PR's base with --comment, or "
             "with --findings-out unless --diagram-only; else the base of --branch's open PR, "
             "if any; otherwise origin/HEAD, else main, else master).",
    )

    # Modifiers
    parser.add_argument(
        "--worktree",
        action="store_true",
        dest="force_worktree",
        help="Force ephemeral worktree even when --branch is omitted." if full_help else argparse.SUPPRESS,
    )
    parser.add_argument(
        "--test-command",
        help="Canonical test command (issue #726), split with shell-style quoting "
             "and run without a shell from the repository root, so pipes, &&, "
             "globs and VAR=value prefixes are not interpreted; wrap them in a "
             "script. Its exit status is the pass/fail signal. Also "
             "settable via [test] command in .daydream.toml or "
             "[tool.daydream.test] in pyproject.toml. Missing or invalid commands "
             "stop actionable fix runs with configuration guidance before "
             "tests or repairs execute."
        if full_help else argparse.SUPPRESS,
    )
    parser.add_argument(
        "--approve-on-clean",
        action="store_true",
        help="Approve the PR when every finding of a complete review is low severity "
             "(issue #343): post event: 'APPROVE' instead of 'COMMENT'."
        if full_help else argparse.SUPPRESS,
    )
    parser.add_argument(
        "--file-scope-issues",
        action="store_true",
        help="Opt in to filing out-of-scope findings and reverted edits as GitHub "
             "issues (issue #1056; default off). Also settable via [fix] "
             "scope_issue_filing in a config file."
        if full_help else argparse.SUPPRESS,
    )
    parser.add_argument(
        "--copy",
        action="append",
        default=[],
        metavar="PATH",
        dest="extra_copy",
        type=Path,
        help="Extra path to copy into ephemeral worktree (repeatable)." if full_help else argparse.SUPPRESS,
    )
    parser.add_argument(
        "--findings-out",
        metavar="PATH",
        help="Write a strict-schema findings artifact (Phase A emission for "
             "`daydream post-findings`; works with the default deep review flow or --review)."
        if full_help else argparse.SUPPRESS,
    )
    parser.add_argument(
        "--pr-number",
        type=int,
        metavar="N",
        help="Pin the target PR number (trajectory metadata and the --findings-out "
             "artifact target; default: auto-detect from the current branch)."
        if full_help else argparse.SUPPRESS,
    )
    parser.add_argument(
        "--approved-head-sha",
        help="Pin the maintainer-approved PR head SHA."
        if full_help else argparse.SUPPRESS,
    )

    # Change summary (opt-in)
    summary_group = parser.add_mutually_exclusive_group()
    summary_group.add_argument(
        "--summary",
        action="store_true",
        default=None,
        dest="change_summary",
        help="Generate a bounded change summary in the sealed review and report (opt-in; "
             "also settable via [tool.daydream] change_summary).",
    )
    summary_group.add_argument(
        "--no-summary",
        action="store_false",
        dest="change_summary",
        help="Disable change summary generation, overriding a config-file default."
        if full_help else argparse.SUPPRESS,
    )

    # Review risk level (opt-in)
    risk_group = parser.add_mutually_exclusive_group()
    risk_group.add_argument(
        "--risk",
        action="store_true",
        default=None,
        dest="risk",
        help="Rate the inherent risk level of the reviewed change in the sealed review and report (opt-in; "
             "also settable via [tool.daydream] risk).",
    )
    risk_group.add_argument(
        "--no-risk",
        action="store_false",
        dest="risk",
        help="Disable review risk rating, overriding a config-file default."
        if full_help else argparse.SUPPRESS,
    )

    # Cleanup
    cleanup_group = parser.add_mutually_exclusive_group()
    cleanup_group.add_argument(
        "--cleanup",
        action="store_true",
        default=None,
        help="Cleanup review output after completion" if full_help else argparse.SUPPRESS,
    )
    cleanup_group.add_argument(
        "--no-cleanup",
        action="store_false",
        dest="cleanup",
        help="Keep review output after completion" if full_help else argparse.SUPPRESS,
    )

    parser.add_argument(
        "--ignore-path",
        action="append",
        default=[],
        metavar="PATH",
        dest="ignore_paths",
        help="Exclude path from diff (repeatable, e.g. --ignore-path .planning --ignore-path vendor)"
        if full_help else argparse.SUPPRESS,
    )

    common._add_shared_arguments(parser, full_help=full_help)

    return parser


def _review_mode(args: argparse.Namespace) -> RunMode:
    if args.fix:
        return FixLoopMode(test_command=args.test_command, copy=tuple(args.extra_copy))
    if args.comment:
        return PRCommentMode()
    findings_out = Path(args.findings_out) if args.findings_out is not None else None
    if args.diagram_only is not None:
        return DiagramOnlyMode(kind=args.diagram_only, findings_out=findings_out)
    return LocalReviewMode() if findings_out is None else FindingsExportMode(findings_out)


def _git_target(args: argparse.Namespace) -> GitTarget:
    if args.pr_number is not None:
        return PinnedPRTarget(number=args.pr_number, branch=args.branch, base=args.base, worktree=args.force_worktree)
    if args.branch is not None:
        return BranchTarget(branch=args.branch, base=args.base)
    return LocalCheckout(base=args.base, worktree=args.force_worktree)


def _review_only_flag(args: argparse.Namespace) -> str | None:
    """The review-only flag a stray ``--yes`` would be paired with, if any."""
    flags = (("--comment", args.comment), ("--review", args.review),
             ("--diagram-only", args.diagram_only is not None), ("--findings-out", args.findings_out is not None))
    return next((flag for flag, selected in flags if selected), None)


def _refuse_conflicts(parser: argparse.ArgumentParser, args: argparse.Namespace) -> None:
    """Reject the flag combinations argparse groups cannot express; each message names accepted flags."""
    if args.diagram_only is not None:
        for flag, value in (("--diagram", args.diagram is not None), ("--summary", args.change_summary),
                            ("--risk", args.risk)):
            if value:
                parser.error(f"{flag} cannot be combined with --diagram-only")
    # ``--yes`` answers the gates of a fixing run; it never selects fixing.
    if args.assume == "yes" and not args.fix:
        review_only = _review_only_flag(args)
        hint = f"it does not apply to {review_only}" if review_only is not None else "add --fix"
        parser.error(f"--yes only answers the gates of a fixing run; {hint}")
    # Unattended, the fix gate declines: a requested fix would end as a successful review.
    if args.fix and args.non_interactive and args.assume != "yes":
        parser.error("--fix --non-interactive cannot confirm the fix gate; add --yes")
    if args.findings_out is not None and (args.fix or args.comment):
        parser.error("--findings-out exports review or --diagram-only findings; it cannot follow --comment or --fix")


def _parse_args(argv: list[str] | None = None) -> RunSpec:
    """Parse target, run mode, branch/worktree selection and modifiers into one run request."""
    raw_argv = sys.argv[1:] if argv is None else list(argv)
    # Strip explicit review so it parses identically to the default verb.
    if raw_argv and raw_argv[0] == "review":
        raw_argv = raw_argv[1:]
    parser = _build_main_parser()
    args = parser.parse_args(raw_argv)
    _refuse_conflicts(parser, args)
    review = ReviewOptions(
        ignore_paths=tuple(args.ignore_paths), approved_head_sha=args.approved_head_sha, diagram=args.diagram,
        change_summary=args.change_summary, risk=args.risk, approve_on_clean=args.approve_on_clean,
        file_scope_issues=True if args.file_scope_issues else None,
    )
    return common.spec_from_args(parser, args, _review_mode(args), git=_git_target(args), review=review)
