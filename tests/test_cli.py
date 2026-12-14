"""Tests for CLI argument parsing."""

from __future__ import annotations

import re
import signal
from operator import attrgetter
from pathlib import Path
from typing import TYPE_CHECKING, Any, NoReturn

import anyio
import pytest

from daydream import cli
from daydream.commands.review import parse_args
from daydream.observability.config import ObservabilityConfig
from daydream.repo_config import RepoConfig
from daydream.run_spec import (
    FindingsExportMode,
    FixLoopMode,
    Interactive,
    PinnedPRTarget,
    Unattended,
)
from tests.harness.specs import make_session

if TYPE_CHECKING:
    from collections.abc import Callable

    from daydream.workspace import WorkContext


def test_signal_handler_flushes_before_backend_registry_snapshot(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path,
) -> None:
    """A shutdown signal during a run flushes recorders before the backend snapshot, then exits 130."""
    events: list[str] = []
    monkeypatch.setattr(cli, "flush_active_signal_recorders", lambda: events.append("flush"))

    def snapshot() -> tuple[object, ...]:
        events.append("snapshot")
        return (object(),)

    monkeypatch.setattr(cli, "active_backends", snapshot)
    monkeypatch.setattr(cli, "print_warning", lambda _console, message: events.append(message))
    monkeypatch.setattr(anyio, "run", lambda *_args: signal.raise_signal(signal.SIGTERM))
    previous = signal.getsignal(signal.SIGTERM)
    with pytest.raises(SystemExit) as caught:
        cli.main([str(tmp_path), "--non-interactive"])
    assert caught.value.code == 130
    assert signal.getsignal(signal.SIGTERM) is signal.SIG_IGN
    signal.signal(signal.SIGTERM, previous)
    assert events == ["flush", "Received SIGTERM, shutting down", "snapshot", "Terminating running agent(s)..."]


@pytest.mark.parametrize(
    ("argv", "expected"),
    [
        ([
            "--review", "--approved-head-sha", "a" * 40, "--pr-number", "42",
            "--findings-out", "findings/out.json", "--capture-data", "--dataset-store", "/tmp/records",
            "--non-interactive", "--branch", "feat/x", "--base", "develop", "--no-tracing",
            "--reasoning-effort", "high",
            "--ignore-path", ".planning", "--ignore-path", "vendor", "--summary", "--no-risk", "/tmp/project",
        ], {
            "mode": FindingsExportMode(Path("findings/out.json")), "target": Path("/tmp/project"),
            "git": PinnedPRTarget(number=42, branch="feat/x", base="develop"),
            "interaction": Unattended(None), "review.approved_head_sha": "a" * 40,
            "review.ignore_paths": (".planning", "vendor"), "review.change_summary": True, "review.risk": False,
            "evidence.capture": True, "evidence.store_path": Path("/tmp/records"),
            "evidence.observability": ObservabilityConfig(), "models.reasoning_effort": "high",
        }),
        (["--non-interactive", "--pr-number", "42", "--approved-head-sha", "a" * 40,
          "--findings-out", "findings/findings.json", "--base", "origin/main", "/tmp/project"],
         {"mode": FindingsExportMode(Path("findings/findings.json")), "interaction": Unattended(None),
          "git": PinnedPRTarget(number=42, base="origin/main"), "review.change_summary": None, "review.risk": None}),
        (["--fix", "--yes", "--no-summary", "--risk", "--capture-data", "/tmp/store", "/tmp/project"],
         {"mode": FixLoopMode(), "interaction": Interactive("yes"), "target": Path("/tmp/project"),
          "review.change_summary": False, "review.risk": True,
          "evidence.capture": True, "evidence.store_path": Path("/tmp/store")}),
    ],
    ids=["configured-review", "packaged-single-workflow-export", "selected-fixing"],
)
def test_compatible_cli_vectors_resolve_coherent_configuration(
    capsys: pytest.CaptureFixture[str], make_work: Callable[..., WorkContext], argv: list[str],
    expected: dict[str, Any],
) -> None:
    """Compatible options compose in one real parse, including defaults and repeatable flags."""
    spec = parse_args(["review", *argv])
    for field, value in expected.items():
        assert (attrgetter(field)(spec), type(attrgetter(field)(spec))) == (value, type(value)), field
    # The two-tier help: --help-all shows --verbose but never the removed --log.
    with pytest.raises(SystemExit):
        parse_args(["--help-all"])
    help_out = capsys.readouterr().out
    assert "--verbose" in help_out
    assert "--log" not in help_out
    # A CLI switch overrides repository policy; an unset switch defers to it.
    cli_summary, cli_risk = spec.review.change_summary, spec.review.risk
    for summary_file, risk_file in ((True, False), (False, True)):
        session = make_session(make_work(Path("/tmp/project")), spec=spec,
                               repo=RepoConfig(change_summary=summary_file, risk=risk_file))
        assert session.change_summary is (cli_summary if cli_summary is not None else summary_file)
        assert session.risk is (cli_risk if cli_risk is not None else risk_file)


def test_incompatible_cli_flags_are_rejected_with_the_offending_flag(
    capsys: pytest.CaptureFixture[str], tmp_path: Path,
) -> None:
    """Each conflicting or misspelled option exits 2 and names what to fix."""
    rejected = [
        (["--yes", "/tmp/repo"], "--yes only answers the gates of a fixing run; add --fix"),
        (["--comment", "--yes", "/tmp/repo"], "it does not apply to --comment"),
        (["--fix", "--non-interactive", "/tmp/repo"], "cannot confirm the fix gate; add --yes"),
        (["--fix", "--yes", "--findings-out", "f.json", "/tmp/repo"], "--findings-out exports"),
        (["--comment", "--result-out", "r.json", "/tmp/repo"], "--result-out applies to a local review"),
        (["--expected-diff", "d.patch", "/tmp/repo"], "--expected-diff is bound to a pinned head"),
        (["--author-description-file", "a.txt", "/tmp/repo"], "--author-description-file is bound to a pinned head"),
        (["--approved-head-sha", "a" * 40, "--expected-diff", str(tmp_path / "missing.patch"), "/tmp/repo"],
         "cannot read"),
        # Removed flags of earlier releases are ordinary unknown options, and no current option extends one.
        *(([f"{flag}=x", str(tmp_path)], f"unrecognized arguments: {flag}=x") for flag in (
            "--review-backend", "--fix-backend", "--test-backend", "--exploration-model", "--review-model",
            "--arbiter-model", "--fix-model", "--test-model", "--trace-content", "--copy", "--worktree",
            "--cleanup", "--no-cleanup")),
    ]
    for argv, expected in rejected:
        with pytest.raises(SystemExit) as exc_info:
            parse_args(argv)
        assert exc_info.value.code == 2, argv
        assert expected in capsys.readouterr().err, argv


def test_help_lists_visible_verbs_and_unavailable_verbs_never_become_review_targets(
    capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Both help tiers name each visible verb, installed plugin verbs included; hidden helpers stay unlisted.

    Review has one documented spelling, `daydream review`: the accepted --review switch and the compatibility
    spellings automation still passes are in neither tier; tuning flags appear only in --help-all."""
    for flag in ("--help", "--help-all"):
        with pytest.raises(SystemExit):
            cli.main([flag])
        out = capsys.readouterr().out
        listing = out.split("commands:\n")[1].split("\n\n")[0]
        assert [line.split()[0] for line in listing.splitlines()] == [
            "review", "setup", "post-findings", "evidence", "improve"]
        assert (out.startswith("usage: daydream review "), re.search(r"--review(?![\w-])", out)) == (True, None)
        assert [hidden for hidden in ("--no-tracing", "--no-capture-data", "--dataset-store") if hidden in out] == []
        assert [tuning for tuning in ("--review-profile", "--reasoning-effort", "--capture-data [DIR]")
                if tuning in out] == ([] if flag == "--help" else ["--review-profile", "--reasoning-effort",
                                                                     "--capture-data [DIR]"])
    # Without its plugin, a plugin verb exits with an install hint, like a removed command, instead of a review.
    monkeypatch.setattr(cli, "entry_points", lambda **_kwargs: ())
    for verb, hint in (("improve", "needs the daydream-improve plugin"), ("bench", "is no longer a command")):
        with pytest.raises(SystemExit) as caught:
            cli.main([verb, "/tmp/project"])
        assert (caught.value.code, hint in capsys.readouterr().err) == (2, True), verb


def test_cli_maps_only_a_purely_grouped_interrupt_to_shutdown_exit(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path,
) -> None:
    """Nested interrupts exit 130; a sibling failure beside an interrupt is preserved."""
    failure = BaseExceptionGroup("task group", [KeyboardInterrupt(), RuntimeError("sibling failed")])
    raised: list[BaseException] = [
        BaseExceptionGroup("task group", [BaseExceptionGroup("nested", [KeyboardInterrupt()])]), failure]

    def interrupted(*_args: object) -> NoReturn:
        raise raised.pop(0)
    monkeypatch.setattr(anyio, "run", interrupted)
    with pytest.raises(SystemExit) as caught:
        cli.main([str(tmp_path), "--non-interactive"])
    assert caught.value.code == 130
    with pytest.raises(BaseExceptionGroup) as grouped:
        cli.main([str(tmp_path), "--non-interactive"])
    assert grouped.value is failure
