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


def _request(argv: list[str]) -> int | RunSpec:
    """Dispatch a synchronous verb or plugin; bare targets and leading flags select review."""
    verb = argv[0] if argv else "review"
    handlers: dict[str, Callable[[list[str]], int]] = {
        "search": search.handle_search_command, "summarize": admin.handle_summarize_command,
        "evidence": admin.handle_evidence_command, "post-findings": admin.handle_post_findings_command,
        "setup": admin.handle_setup_command,
    }
    if handler := handlers.get(verb):
        return handler(argv[1:])
    plugins = () if verb == "review" else entry_points(group=COMMAND_ENTRY_POINTS, name=verb)
    for entry in plugins:  # loading only the selected verb keeps other plugins unimported
        plugin: Callable[[list[str]], int | RunSpec] = entry.load()
        return plugin(argv[1:])
    return review.parse_args(argv)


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
    # Removed benchmark commands would otherwise become review targets.
    if argv[:1] in (["bench"], ["benchmark"]):
        print(f"error: '{argv[0]}' is no longer a command; benchmarks run from "
              "https://github.com/existential-birds/code-review-benchmarks", file=sys.stderr)
        sys.exit(2)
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
