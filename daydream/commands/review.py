"""Review commands and their argument parsing."""

from __future__ import annotations

import argparse
from pathlib import Path

from daydream.commands import common
from daydream.run_spec import (
    BranchTarget,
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

    def __call__(self, parser: argparse.ArgumentParser, *_args: object) -> None:
        _build_main_parser(full_help=True).print_help()
        parser.exit()


def _build_main_parser(*, full_help: bool = False) -> argparse.ArgumentParser:
    """Build review arguments with identical parsing in both help modes; full_help affects visibility only."""
    parser = argparse.ArgumentParser(
        prog="daydream", description="Automated code review and fix loop.",
        epilog="Phase A emission: `daydream --review --findings-out PATH` writes a strict-schema findings "
               "artifact (fingerprints + comment placement) for the privileged `daydream post-findings` poster."
        if full_help else None,
    )
    parser.add_argument("--help-all", action=_HelpAllAction, nargs=0, default=argparse.SUPPRESS,
                        help="Show all flags, including advanced ones, then exit.")
    parser.add_argument("target", nargs="?", metavar="TARGET", help="Target directory (default: prompt interactively).")
    output = parser.add_mutually_exclusive_group()
    output.add_argument("--fix", action="store_true", help="Review, then offer fixes, test, commit and push.")
    output.add_argument("--comment", action="store_true",
                        help="Review and post inline PR comments, then exit (no fix, no test).")
    output.add_argument("--review", action="store_true",
                        help="Review and write a report to terminal/markdown, then exit (the default).")
    parser.add_argument("--branch", metavar="BRANCH", help="Branch to review (default: cwd's local HEAD).")
    parser.add_argument("--base", metavar="BASE", help=(
        "Base ref to compare against (default: the target PR's base with --comment, or with --findings-out; "
        "else the base of --branch's open PR, if any; otherwise origin/HEAD, else main, else master)."))
    _add_review_modifiers(parser, common.helper(full_help))
    common.add_shared_arguments(parser, full_help=full_help)
    return parser


def _add_review_modifiers(parser: argparse.ArgumentParser, advanced: common.Helper) -> None:
    """Selection modifiers and opt-in switches; advanced ones are hidden until --help-all."""
    parser.add_argument("--worktree", action="store_true", dest="force_worktree",
                        help=advanced("Force ephemeral worktree even when --branch is omitted."))
    parser.add_argument("--test-command", help=advanced(
        "Canonical test command (issue #726), split with shell-style quoting and run without a shell from the "
        "repository root, so pipes, &&, globs and VAR=value prefixes are not interpreted; wrap them in a script. "
        "Its exit status is the pass/fail signal. Also settable via [test] command in .daydream.toml or "
        "[tool.daydream.test] in pyproject.toml. Missing or invalid commands stop actionable fix runs with "
        "configuration guidance before tests or repairs execute."))
    parser.add_argument("--approve-on-clean", action="store_true", help=advanced(
        "Approve the PR when every finding of a complete review is low severity (issue #343): "
        "post event: 'APPROVE' instead of 'COMMENT'."))
    parser.add_argument("--copy", action="append", default=[], metavar="PATH", dest="extra_copy", type=Path,
                        help=advanced("Extra path to copy into ephemeral worktree (repeatable)."))
    parser.add_argument("--findings-out", metavar="PATH", help=advanced(
        "Write a strict-schema findings artifact (Phase A emission for `daydream post-findings`; "
        "works with the default deep review flow or --review)."))
    parser.add_argument("--pr-number", type=int, metavar="N", help=advanced(
        "Pin the target PR number (trajectory metadata and the --findings-out artifact target; "
        "default: auto-detect from the current branch)."))
    parser.add_argument("--approved-head-sha", help=advanced("Pin the maintainer-approved PR head SHA."))
    for name, dest, on_help, off_help in (
        ("summary", "change_summary", "Generate a bounded change summary in the sealed review and report (opt-in; "
         "also settable via [tool.daydream] change_summary).",
         advanced("Disable change summary generation, overriding a config-file default.")),
        ("risk", "risk", "Rate the inherent risk level of the reviewed change in the sealed review and report "
         "(opt-in; also settable via [tool.daydream] risk).",
         advanced("Disable review risk rating, overriding a config-file default.")),
        ("cleanup", "cleanup", advanced("Cleanup review output after completion"),
         advanced("Keep review output after completion")),
    ):
        switch = parser.add_mutually_exclusive_group()
        switch.add_argument(f"--{name}", action="store_true", default=None, dest=dest, help=on_help)
        switch.add_argument(f"--no-{name}", action="store_false", dest=dest, help=off_help)
    parser.add_argument("--ignore-path", action="append", default=[], metavar="PATH", dest="ignore_paths",
                        help=advanced("Exclude path from diff (repeatable, e.g. --ignore-path .planning "
                                      "--ignore-path vendor)"))


def _review_mode(args: argparse.Namespace) -> RunMode:
    if args.fix:
        return FixLoopMode(test_command=args.test_command, copy=tuple(args.extra_copy))
    if args.comment:
        return PRCommentMode()
    return LocalReviewMode() if args.findings_out is None else FindingsExportMode(Path(args.findings_out))


def _git_target(args: argparse.Namespace) -> GitTarget:
    if args.pr_number is not None:
        return PinnedPRTarget(number=args.pr_number, branch=args.branch, base=args.base, worktree=args.force_worktree)
    if args.branch is not None:
        return BranchTarget(branch=args.branch, base=args.base)
    return LocalCheckout(base=args.base, worktree=args.force_worktree)


def _refuse_conflicts(parser: argparse.ArgumentParser, args: argparse.Namespace) -> None:
    """Reject the flag combinations argparse groups cannot express; each message names accepted flags."""
    # ``--yes`` answers the gates of a fixing run; it never selects fixing.
    if args.assume == "yes" and not args.fix:
        flags = (("--comment", args.comment), ("--review", args.review), ("--findings-out", args.findings_out))
        review_only = next((flag for flag, selected in flags if selected), None)
        hint = "add --fix" if review_only is None else f"it does not apply to {review_only}"
        parser.error(f"--yes only answers the gates of a fixing run; {hint}")
    # Unattended, the fix gate declines: a requested fix would end as a successful review.
    if args.fix and args.non_interactive and args.assume != "yes":
        parser.error("--fix --non-interactive cannot confirm the fix gate; add --yes")
    if args.findings_out is not None and (args.fix or args.comment):
        parser.error("--findings-out exports review findings; it cannot follow --comment or --fix")


def parse_args(argv: list[str]) -> RunSpec:
    """Parse target, run mode, branch/worktree selection and modifiers into one run request.

    An explicit leading ``review`` verb parses identically to the default.
    """
    parser = _build_main_parser()
    args = parser.parse_args(argv[1:] if argv[:1] == ["review"] else argv)
    _refuse_conflicts(parser, args)
    review = ReviewOptions(
        ignore_paths=tuple(args.ignore_paths), approved_head_sha=args.approved_head_sha,
        change_summary=args.change_summary, risk=args.risk, approve_on_clean=args.approve_on_clean,
    )
    return common.spec_from_args(parser, args, _review_mode(args), git=_git_target(args), review=review)
