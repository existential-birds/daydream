"""The review command's parser plus the run flags it shares with plugin run commands."""

from __future__ import annotations

import argparse
import hashlib
from dataclasses import replace
from pathlib import Path
from typing import TYPE_CHECKING

from daydream.evidence.models import RUN_DOCUMENT_NAME, RUNS_DIRNAME
from daydream.observability.config import ObservabilityConfig, ObservabilityError, resolve_observability_config
from daydream.run_spec import (
    BranchTarget,
    DiscoverRepo,
    DumpBundle,
    EvidenceOptions,
    FindingsExportMode,
    FixLoopMode,
    FrozenAuthorDescription,
    GitTarget,
    Interactive,
    LocalCheckout,
    LocalRepo,
    LocalReviewMode,
    ModelChoice,
    NoArchive,
    PinnedPRTarget,
    PRCommentMode,
    Presentation,
    ReviewOptions,
    RunMode,
    RunSpec,
    Unattended,
)

if TYPE_CHECKING:
    from collections.abc import Callable

type Helper = Callable[[str], str]


def helper(full_help: bool) -> Helper:  # noqa: FBT001 - one switch selects the help tier
    """Show advanced help text only in full help; the flag parses identically either way."""
    return (lambda text: text) if full_help else (lambda _text: argparse.SUPPRESS)


def add_shared_arguments(parser: argparse.ArgumentParser, *, full_help: bool = True) -> None:
    """Add flags shared by review and plugin run commands.

    CLI globals outrank file phase overrides, file globals, and backend defaults; per-phase
    settings live in [tool.daydream.phases.<phase>]. With full_help=False, advanced flags
    still parse but hide their help until --help-all.
    """
    advanced = helper(full_help)
    tracing = parser.add_mutually_exclusive_group()
    tracing.add_argument("--trace-to", action="append", default=None, metavar="NAME", help=advanced(
        "Export OpenLLMetry traces to a destination (langsmith, honeyhive, otlp, or a Hooks exporter); repeatable"))
    tracing.add_argument("--no-tracing", action="store_true",
                         help=advanced("Disable tracing, including DAYDREAM_TRACE_TO"))
    parser.add_argument("--trace-content", choices=("full", "metadata"), default=None, help=advanced(
        "Trace content: full captures redacted messages and tools; metadata omits content"))
    parser.add_argument("--trajectory", metavar="PATH", type=Path, dest="trajectory_path", help=advanced(
        "Copy the run's root evidence document (typed JSONL records) to PATH (default: publish "
        f"<target>/.daydream/{RUNS_DIRNAME}/<session_id>/{RUN_DOCUMENT_NAME} with its sibling documents after "
        "finalization; explicit external paths receive live updates)"))
    parser.add_argument("--capture-data", action="store_true", dest="dataset_capture", help=advanced(
        "Capture validated run evidence in the private local JSONL store (opt-in)"))
    parser.add_argument("--no-capture-data", action="store_true", dest="dataset_capture_disabled",
                        help=advanced("Disable local JSONL run-record capture"))
    parser.add_argument("--dataset-store", type=Path, dest="dataset_store_path", metavar="DIR", help=advanced(
        "Local JSONL store directory (default: ~/.daydream/dataset); enables data capture"))
    parser.add_argument("--dump-artifacts", metavar="DIR", help=advanced(
        "Merge the finalized run bundle (evidence documents, review output, deep artifacts, diffs, findings) "
        "into DIR for CI upload. Preserves unrelated destination files. Always copies exact assembled bytes, "
        "including credentials and binary files, without scanning or sanitizing. Works on every flow."))
    _add_agent_arguments(parser, advanced)


def _add_agent_arguments(parser: argparse.ArgumentParser, advanced: Helper) -> None:
    parser.add_argument("--review-profile", metavar="PATH", dest="review_profile_path", help=(
        "Explicit review-profile TOML path (highest-precedence source; beats DAYDREAM_REVIEW_PROFILE, "
        "the repo-committed review_profile setting, and the packaged default)"))
    parser.add_argument("--backend", "-b", choices=["claude", "codex", "pi", "antigravity"], help=(
        "Agent backend: claude, codex, pi, or antigravity (default: config file, then claude)"))
    parser.add_argument("--model", "-m", metavar="MODEL", help=(
        "Global default model across phases (default: config file, then the per-backend table). "
        "This global --model takes precedence over any per-phase config-file override."))
    parser.add_argument("--reasoning-effort", metavar="EFFORT", help=(
        "Global reasoning-effort override (e.g. low, medium, high). Consumed by every backend through its "
        "native knob: Codex as -c model_reasoning_effort=<EFFORT>, Claude as --effort, Pi as --thinking, "
        "Antigravity as --effort. Takes precedence over any per-phase config-file override."))
    parser.add_argument("--non-interactive", action="store_true", help=advanced(
        "Run without prompting; take each prompt's safe default (decline a fix gate, exit the test/heal loop)."))
    parser.add_argument("--verbose", action="store_true", dest="log_mode", help=advanced(
        "Bypass Rich UI and emit redacted agent events as plain text to stdout; on unexpected fatal errors, "
        "additionally write redacted chained diagnostics to stderr."))
    parser.add_argument("--yes", action="store_const", const="yes", dest="assume", help=(
        "Auto-answer every yes/no gate with yes (apply fixes, commit). Orthogonal to --non-interactive: "
        "--yes pre-decides the answer, --non-interactive controls whether we may block on stdin."))


def _resolve_cli_observability(parser: argparse.ArgumentParser, args: argparse.Namespace) -> ObservabilityConfig:
    """Turn invalid operator settings into the same actionable CLI errors as invalid flags."""
    try:
        return resolve_observability_config(
            destinations=args.trace_to, disabled=args.no_tracing, content=args.trace_content)
    except ObservabilityError as exc:
        parser.error(str(exc))


def spec_from_args(
    parser: argparse.ArgumentParser, args: argparse.Namespace, mode: RunMode, *,
    git: GitTarget | None = None, review: ReviewOptions | None = None, result_path: Path | None = None,
) -> RunSpec:
    """Build the run request from shared flags; repository policy loads in the runner after target resolution."""
    capture = not args.dataset_capture_disabled and (args.dataset_capture or args.dataset_store_path is not None)
    git, review = git or LocalCheckout(), review or ReviewOptions()
    pinned = (isinstance(mode, LocalReviewMode) and isinstance(git, LocalCheckout) and not git.worktree
              and review.approved_head_sha)
    return RunSpec(
        mode=mode,
        target=Path(args.target) if args.target else None,
        git=git,
        interaction=Unattended(args.assume) if args.non_interactive else Interactive(args.assume),
        models=ModelChoice(backend=args.backend, model=args.model, reasoning_effort=args.reasoning_effort),
        review=replace(review, profile_path=(
            Path(args.review_profile_path) if args.review_profile_path else None)),
        evidence=EvidenceOptions(observability=_resolve_cli_observability(parser, args),
                                 trajectory_path=args.trajectory_path, result_path=result_path,
                                 capture=capture, store_path=args.dataset_store_path),
        archive=DumpBundle(Path(args.dump_artifacts)) if args.dump_artifacts else NoArchive(),
        presentation=Presentation(log_mode=args.log_mode, cleanup=getattr(args, "cleanup", None)),
        github=LocalRepo() if pinned else DiscoverRepo(),
    )


class _HelpAllAction(argparse.Action):
    def __call__(self, parser: argparse.ArgumentParser, *_args: object) -> None:
        self.const().print_help()
        parser.exit()


def add_help_all(parser: argparse.ArgumentParser, full_parser: Callable[[], argparse.ArgumentParser]) -> None:
    """Offer ``--help-all``, which prints the full-help build of the same parser."""
    parser.add_argument("--help-all", action=_HelpAllAction, nargs=0, const=full_parser, default=argparse.SUPPRESS,
                        help="Show all flags, including advanced ones, then exit.")


def _build_main_parser(*, full_help: bool = False, commands: str = "") -> argparse.ArgumentParser:
    """Build review arguments with identical parsing in both help modes; full_help affects visibility only."""
    parser = argparse.ArgumentParser(
        prog="daydream", description=f"Automated code review and fix loop.\n\n{commands}".rstrip(),
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="Phase A emission: `daydream --review --findings-out PATH` writes a strict-schema findings\n"
               "artifact (fingerprints + comment placement) for the privileged `daydream post-findings` poster."
        if full_help else None,
    )
    add_help_all(parser, lambda: _build_main_parser(full_help=True, commands=commands))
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
    _add_review_modifiers(parser, helper(full_help))
    add_shared_arguments(parser, full_help=full_help)
    return parser


def _add_review_modifiers(parser: argparse.ArgumentParser, advanced: Helper) -> None:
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
    parser.add_argument("--approved-head-sha", help=advanced(
        "Pin the head commit to review; a local review then reviews that commit offline (docs/headless.md)."))
    parser.add_argument("--author-description-file", metavar="PATH", type=Path, help=advanced(
        "Frozen author description for the pinned head (UTF-8 text; requires --approved-head-sha)."))
    parser.add_argument("--expected-diff", metavar="PATH", type=Path, help=advanced(
        "Refuse to review unless the analysed diff is byte-identical to this file (requires --approved-head-sha)."))
    parser.add_argument("--result-out", metavar="PATH", type=Path, help=advanced(
        "Write the versioned local review result file (daydream.review-result.v1; see docs/headless.md)."))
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
    _refuse_unpinned(parser, args)


def _refuse_unpinned(parser: argparse.ArgumentParser, args: argparse.Namespace) -> None:
    """Headless inputs describe a local review; the diff and author description bind to a pinned head."""
    local = [flag for flag, value in (("--result-out", args.result_out), ("--expected-diff", args.expected_diff))
             if value is not None]
    if local and (args.fix or args.comment or args.findings_out is not None):
        parser.error(f"{local[0]} applies to a local review; it cannot follow --comment, --fix or --findings-out")
    pinned = [flag for flag, value in (("--author-description-file", args.author_description_file),
                                       ("--expected-diff", args.expected_diff)) if value is not None]
    if pinned and args.approved_head_sha is None:
        parser.error(f"{pinned[0]} is bound to a pinned head; add --approved-head-sha")


def parse_args(argv: list[str], *, commands: str = "") -> RunSpec:
    """Parse target, run mode, branch/worktree selection and modifiers into one run request.

    An explicit leading ``review`` verb parses identically to the default; ``commands`` lists the CLI's verbs in help.
    """
    parser = _build_main_parser(commands=commands)
    args = parser.parse_args(argv[1:] if argv[:1] == ["review"] else argv)
    _refuse_conflicts(parser, args)
    approved = args.approved_head_sha
    review = ReviewOptions(
        ignore_paths=tuple(args.ignore_paths), approved_head_sha=approved,
        expected_diff_key=_read(parser, args.expected_diff, lambda data: hashlib.sha256(data).hexdigest()),
        author=_read(parser, args.author_description_file,
                     lambda data: FrozenAuthorDescription(approved, data.decode("utf-8"))),
        change_summary=args.change_summary, risk=args.risk, approve_on_clean=args.approve_on_clean,
    )
    return spec_from_args(parser, args, _review_mode(args), git=_git_target(args), review=review,
                          result_path=args.result_out)


def _read[T](parser: argparse.ArgumentParser, path: Path | None, convert: Callable[[bytes], T]) -> T | None:
    """Read a pinned input once at parse time, so the run reviews exactly what was supplied."""
    if path is None:
        return None
    try:
        return convert(path.read_bytes())
    except (OSError, UnicodeDecodeError) as exc:
        parser.error(f"cannot read {path}: {exc}")
