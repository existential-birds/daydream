"""CLI lifecycle and verb dispatch. Command parsers and handlers live in commands/.

Installed packages add verbs under the ``daydream.commands`` entry-point group. A plugin
handler receives the arguments after its verb and returns an exit code, or a ``RunSpec``
that this module runs with the same signal handling and error rendering as review.
"""

from __future__ import annotations

import signal
import sys
from contextlib import contextmanager
from importlib.metadata import entry_points
from typing import TYPE_CHECKING

import anyio

from daydream.agent import console
from daydream.commands import admin, review, search
from daydream.diagnostics import format_verbose_exception, sanitize_verbose_message
from daydream.evidence.recorder import flush_active_signal_recorders
from daydream.git.models import WrongBranchError
from daydream.run_context import active_backends
from daydream.run_result import EXIT_CANCELLED
from daydream.run_spec import RunSpec
from daydream.runner import run
from daydream.ui import print_error, print_warning

if TYPE_CHECKING:
    from collections.abc import Callable, Iterator

COMMAND_ENTRY_POINTS = "daydream.commands"
_SHUTDOWN_SIGNALS = (signal.SIGINT, signal.SIGTERM)


def _signal_handler(signum: int, _frame: object) -> None:
    """Flush every active sibling trajectory as partial, then request shutdown.

    Later signals are ignored (only dispositions this handler owns): a second SIGINT/SIGTERM, such as
    uv forwarding a group interrupt, would abort the event loop's close before the root task finishes.
    """
    for sig in _SHUTDOWN_SIGNALS:
        if signal.getsignal(sig) is _signal_handler:
            signal.signal(sig, signal.SIG_IGN)
    flush_active_signal_recorders()
    print_warning(console, f"Received {signal.Signals(signum).name}, shutting down")
    if active_backends():
        print_warning(console, "Terminating running agent(s)...")
    raise KeyboardInterrupt


@contextmanager
def _signal_handlers() -> Iterator[None]:
    previous = {sig: signal.signal(sig, _signal_handler) for sig in _SHUTDOWN_SIGNALS}
    try:
        yield
    finally:
        for sig, handler in previous.items():
            if signal.getsignal(sig) is _signal_handler:
                signal.signal(sig, handler)


# Core verbs with their one-line help; a verb without help still runs but stays out of ``daydream --help``.
_VERBS: dict[str, tuple[Callable[[list[str]], int], str | None]] = {
    "setup": (admin.handle_setup_command, "Set up a self-hosted Daydream review bot"),
    "post-findings": (admin.handle_post_findings_command, "Post a findings artifact to its pull request"),
    "evidence": (admin.handle_evidence_command, "Verify, unpack or summarize a run's evidence"),
    "search": (search.handle_search_command, None),  # the review agent's bounded search helper
    "summarize": (lambda argv: admin.handle_evidence_command(["summarize", *argv]), None),
}
# Verbs that are never review targets: a plugin verb whose plugin is absent, or a removed command.
_UNAVAILABLE = {
    "improve": "needs the daydream-improve plugin; from a daydream checkout, run "
               "`uv tool install --editable . --with-editable packages/daydream-improve`",
    **dict.fromkeys(("bench", "benchmark"), "is no longer a command; benchmarks run from "
                    "https://github.com/existential-birds/code-review-benchmarks"),
}


def _command_help() -> str:
    """One line per visible verb, installed plugin verbs included, for ``daydream --help``."""
    lines = [("review", "Review a change (the default when no command is given)"),
             *((verb, text) for verb, (_handler, text) in _VERBS.items() if text),
             *((entry.name, entry.dist.metadata.get("Summary", "") if entry.dist else "")
               for entry in entry_points(group=COMMAND_ENTRY_POINTS))]
    return "commands:\n" + "\n".join(f"  {verb:<15} {text}".rstrip() for verb, text in lines) + \
        "\n\nRun `daydream COMMAND --help` for a command's options."


def _request(argv: list[str]) -> int | RunSpec:
    """Dispatch a synchronous verb or plugin; bare targets and leading flags select review."""
    verb = argv[0] if argv else "review"
    if verb in _VERBS:
        return _VERBS[verb][0](argv[1:])
    plugins = () if verb == "review" else entry_points(group=COMMAND_ENTRY_POINTS, name=verb)
    for entry in plugins:  # loading only the selected verb keeps other plugins unimported
        plugin: Callable[[list[str]], int | RunSpec] = entry.load()
        return plugin(argv[1:])
    if message := _UNAVAILABLE.get(verb):
        print(f"error: '{verb}' {message}", file=sys.stderr)
        return 2
    return review.parse_args(argv, commands=_command_help())


def _run(spec: RunSpec) -> int:
    try:
        return anyio.run(run, spec)
    except BaseExceptionGroup as exc:
        # A signal inside a task-group body can be wrapped by AnyIO; keep the ordinary
        # interrupt path without hiding an unrelated failure beside it.
        interrupts, remainder = exc.split(KeyboardInterrupt)
        if interrupts is not None and remainder is None:
            raise KeyboardInterrupt from None
        raise


def main(argv: list[str] | None = None) -> None:
    """Run the verb-first CLI: each verb owns its exit code; ``EXIT_CANCELLED`` on interrupt, 1 on a fatal error.

    Only an exact bare ``--verbose`` before any ``--`` adds redacted diagnostics, read before configuration.
    """
    argv = list(argv) if argv is not None else sys.argv[1:]
    verbose = "--verbose" in argv[:argv.index("--")] if "--" in argv else "--verbose" in argv
    with _signal_handlers():
        try:
            request = _request(argv)
            sys.exit(_run(request) if isinstance(request, RunSpec) else request)
        except KeyboardInterrupt:
            sys.exit(EXIT_CANCELLED)
        except WrongBranchError as exc:
            # The runner re-raises so this entry point owns the base-branch refusal's rendering.
            console.print()
            print_error(console, "Wrong Branch", str(exc))
            sys.exit(1)
        except Exception as exc:  # noqa: BLE001 - every unexpected failure renders one fatal panel
            # Redacted and control-neutralized: a hostile exception message cannot paint the terminal.
            console.print()
            print_error(console, "Fatal Error", sanitize_verbose_message(exc))
            if verbose:
                print(format_verbose_exception(exc), file=sys.stderr)
            sys.exit(1)
