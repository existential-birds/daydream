"""Common commands and their argument parsing."""

import argparse
from collections.abc import Callable
from dataclasses import replace
from pathlib import Path

from rich.console import Console

from daydream.evidence.models import RUN_DOCUMENT_NAME, RUNS_DIRNAME
from daydream.observability.config import ObservabilityConfig, ObservabilityError, resolve_observability_config
from daydream.run_spec import (
    DiscoverRepo,
    DumpBundle,
    EvidenceOptions,
    GitTarget,
    Interactive,
    LocalCheckout,
    ModelChoice,
    NoArchive,
    Presentation,
    ReviewOptions,
    RunMode,
    RunSpec,
    Unattended,
)


def add_shared_arguments(parser: argparse.ArgumentParser, *, full_help: bool = True) -> None:
    """Add flags shared by review and plugin run commands.

    CLI globals outrank file phase overrides, file globals, and backend defaults.
    Per-phase settings live in [tool.daydream.phases.<phase>]; review's pre-parse
    scan rejects their removed flags with a config pointer. With full_help=False,
    advanced flags still parse but hide their help until --help-all.
    """
    _add_tracing_arguments(parser, full_help=full_help)
    _add_capture_arguments(parser, full_help=full_help)
    _add_agent_arguments(parser, full_help=full_help)


def _add_tracing_arguments(parser: argparse.ArgumentParser, *, full_help: bool) -> None:
    """Tracing and trajectory flags."""
    tracing = parser.add_mutually_exclusive_group()
    tracing.add_argument(
        "--trace-to", action="append", default=None, metavar="NAME",
        help="Export OpenLLMetry traces to a destination (langsmith, honeyhive, otlp, or a Hooks exporter); "
        "repeatable" if full_help else argparse.SUPPRESS,
    )
    tracing.add_argument(
        "--no-tracing", action="store_true",
        help="Disable tracing, including DAYDREAM_TRACE_TO" if full_help else argparse.SUPPRESS,
    )
    parser.add_argument(
        "--trace-content", choices=("full", "metadata"), default=None,
        help="Trace content: full captures redacted messages and tools; metadata omits content"
        if full_help else argparse.SUPPRESS,
    )
    parser.add_argument(
        "--trajectory",
        metavar="PATH",
        type=Path,
        dest="trajectory_path",
        help=(
            "Copy the run's root evidence document (typed JSONL records) to PATH "
            f"(default: publish <target>/.daydream/{RUNS_DIRNAME}/<session_id>/{RUN_DOCUMENT_NAME} "
            "with its sibling documents after finalization; explicit external paths receive live updates)"
        ) if full_help else argparse.SUPPRESS,
    )


def _add_capture_arguments(parser: argparse.ArgumentParser, *, full_help: bool) -> None:
    """Dataset capture, upload and artifact-bundle flags."""
    parser.add_argument(
        "--capture-data", action="store_true", dest="dataset_capture",
        help="Capture validated run evidence in the private local JSONL store (opt-in)"
        if full_help else argparse.SUPPRESS,
    )
    parser.add_argument(
        "--no-capture-data", action="store_true", dest="dataset_capture_disabled",
        help="Disable JSONL collection and upload, including an explicitly configured Hub destination"
        if full_help else argparse.SUPPRESS,
    )
    parser.add_argument(
        "--dataset-store", type=Path, dest="dataset_store_path", metavar="DIR",
        help="Local JSONL store directory (default: ~/.daydream/dataset); enables data capture"
        if full_help else argparse.SUPPRESS,
    )
    parser.add_argument(
        "--dump-artifacts",
        metavar="DIR",
        help="Merge the finalized run bundle (evidence documents, review output, deep artifacts, diffs, "
             "findings) into DIR for CI upload. Preserves unrelated destination "
             "files. Always copies exact assembled bytes, including credentials and binary files, "
             "without scanning or sanitizing. "
             "Works on every flow."
        if full_help else argparse.SUPPRESS,
    )
    parser.add_argument(
        "--trajectory-hub-repo",
        metavar="REPO",
        help="Capture and upload immutable JSONL evidence to this private Hugging Face dataset repo "
             "(owner/repo). Requires HF credentials; rejects public destinations. "
             "Always refuses blocking credentials and scanner failures. Advisory findings are allowed. "
             "Unpublished evidence remains in the local retry queue."
        if full_help else argparse.SUPPRESS,
    )


def _add_agent_arguments(parser: argparse.ArgumentParser, *, full_help: bool) -> None:
    """Review profile, backend/model selection and interaction flags."""
    parser.add_argument(
        "--review-profile",
        metavar="PATH",
        dest="review_profile_path",
        help=(
            "Explicit review-profile TOML path (highest-precedence source; "
            "beats DAYDREAM_REVIEW_PROFILE, the repo-committed "
            "review_profile setting, and the packaged default)"
        ),
    )
    parser.add_argument(
        "--backend", "-b",
        choices=["claude", "codex", "pi", "antigravity"],
        help="Agent backend: claude, codex, pi, or antigravity "
             "(default: config file, then claude)",
    )
    parser.add_argument(
        "--model", "-m",
        metavar="MODEL",
        help="Global default model across phases "
             "(default: config file, then the per-backend table). "
             "This global --model takes precedence over any per-phase config-file override.",
    )
    parser.add_argument(
        "--reasoning-effort",
        metavar="EFFORT",
        help="Global reasoning-effort override (e.g. low, medium, high). "
             "Consumed by every backend through its native knob: Codex as "
             "-c model_reasoning_effort=<EFFORT>, Claude as --effort, Pi as "
             "--thinking, Antigravity as --effort. Takes precedence over any per-phase config-file override.",
    )
    parser.add_argument(
        "--non-interactive",
        action="store_true",
        help="Run without prompting; take each prompt's safe default "
             "(decline a fix gate, exit the test/heal loop)."
        if full_help else argparse.SUPPRESS,
    )
    parser.add_argument(
        "--verbose",
        action="store_true",
        dest="log_mode",
        help="Bypass Rich UI and emit redacted agent events as plain text to stdout; "
             "on unexpected fatal errors, additionally write redacted chained "
             "diagnostics to stderr."
        if full_help else argparse.SUPPRESS,
    )
    parser.add_argument(
        "--yes",
        action="store_const",
        const="yes",
        dest="assume",
        help="Auto-answer every yes/no gate with yes (apply fixes, commit). "
             "Orthogonal to --non-interactive: --yes pre-decides the answer, "
             "--non-interactive controls whether we may block on stdin.",
    )


def _resolve_cli_observability(parser: argparse.ArgumentParser, args: argparse.Namespace) -> ObservabilityConfig:
    """Turn invalid operator settings into the same actionable CLI errors as invalid flags."""
    try:
        return resolve_observability_config(
            destinations=args.trace_to, disabled=args.no_tracing, content=args.trace_content,
        )
    except ObservabilityError as exc:
        parser.error(str(exc))


def _print_namespace_help(usage: str, *, error: bool = False) -> None:
    """Print usage to stderr for errors, otherwise stdout."""


    Console(stderr=error).print(usage)


def _dispatch_namespace(argv: list[str], subverbs: dict[str, Callable[[list[str]], int]], usage: str) -> int:
    """Dispatch sub-handlers unchanged; bare/unknown verbs return 2 with usage on stdout/stderr
    respectively.
    """
    if not argv:
        _print_namespace_help(usage)
        return 2
    handler = subverbs.get(argv[0])
    if handler is None:
        _print_namespace_help(usage, error=True)
        return 2
    return int(handler(argv[1:]))


def spec_from_args(
    parser: argparse.ArgumentParser, args: argparse.Namespace, mode: RunMode, *,
    git: GitTarget | None = None, review: ReviewOptions | None = None,
) -> RunSpec:
    """Build the run request from shared flags; repository policy loads in the runner after target resolution."""
    capture = (False if args.dataset_capture_disabled
               else True if args.dataset_capture or args.dataset_store_path is not None else None)
    return RunSpec(
        mode=mode,
        target=Path(args.target) if args.target else None,
        git=git or LocalCheckout(),
        interaction=Unattended(args.assume) if args.non_interactive else Interactive(args.assume),
        models=ModelChoice(backend=args.backend, model=args.model, reasoning_effort=args.reasoning_effort),
        review=replace(review or ReviewOptions(), profile_path=(
            Path(args.review_profile_path) if args.review_profile_path else None)),
        evidence=EvidenceOptions(
            observability=_resolve_cli_observability(parser, args), trajectory_path=args.trajectory_path,
            capture=capture, store_path=args.dataset_store_path, hub_repo=args.trajectory_hub_repo,
        ),
        archive=DumpBundle(Path(args.dump_artifacts)) if args.dump_artifacts else NoArchive(),
        presentation=Presentation(log_mode=args.log_mode, cleanup=getattr(args, "cleanup", None)),
        github=DiscoverRepo(),
    )
