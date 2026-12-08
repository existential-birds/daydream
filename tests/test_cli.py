"""Tests for CLI argument parsing."""

from __future__ import annotations

import signal
import sys
from operator import attrgetter
from pathlib import Path
from typing import TYPE_CHECKING, Any

import anyio
import pytest

from daydream import cli
from daydream.commands.improve import _parse_improve_args
from daydream.commands.review import _parse_args
from daydream.repo_config import RepoConfig
from daydream.run_spec import (
    FindingsExportMode,
    FixLoopMode,
    ImprovePlanMode,
    Interactive,
    PinnedPRTarget,
    Unattended,
)
from tests.harness.specs import make_session

if TYPE_CHECKING:
    from collections.abc import Callable

    from daydream.workspace import WorkContext


def test_signal_handler_flushes_before_backend_registry_snapshot(monkeypatch: pytest.MonkeyPatch,) -> None:

    events: list[str] = []
    monkeypatch.setattr(cli, "flush_active_signal_recorders", lambda: events.append("flush"),)
    def snapshot() -> tuple[object, ...]:
        events.append("snapshot")
        return (object(),)
    monkeypatch.setattr(cli, "active_backends", snapshot)
    monkeypatch.setattr(cli, "print_warning", lambda _console, message: events.append(message))
    with pytest.raises(KeyboardInterrupt):
        cli._signal_handler(signal.SIGTERM, None)

    assert events == ["flush", "Received SIGTERM, shutting down", "snapshot", "Terminating running agent(s)..."]


@pytest.mark.parametrize(
    ("argv", "expected"),
    [
        (
            [
                "--review", "--approved-head-sha", "a" * 40, "--pr-number", "42",
                "--findings-out", "findings/out.json", "--capture-data", "--dataset-store", "/tmp/records",
                "--worktree", "--non-interactive", "--branch", "feat/x", "--base", "develop",
                "--ignore-path", ".planning", "--ignore-path", "vendor", "--summary", "--no-risk", "/tmp/project",
            ],
            {
                "mode": FindingsExportMode(Path("findings/out.json")),
                "target": Path("/tmp/project"),
                "git": PinnedPRTarget(number=42, branch="feat/x", base="develop", worktree=True),
                "interaction": Unattended(None),
                "review.approved_head_sha": "a" * 40,
                "review.ignore_paths": (".planning", "vendor"),
                "review.change_summary": True,
                "review.risk": False,
                "evidence.capture": True,
                "evidence.store_path": Path("/tmp/records"),
            },
        ),
        (
            ["--non-interactive", "--pr-number", "42", "--approved-head-sha", "a" * 40,
             "--findings-out", "findings/findings.json", "--base", "origin/main", "/tmp/project"],
            {"mode": FindingsExportMode(Path("findings/findings.json")), "interaction": Unattended(None),
             "git": PinnedPRTarget(number=42, base="origin/main"),
             "review.change_summary": None, "review.risk": None},
        ),
        (
            ["--fix", "--yes", "--no-summary", "--risk", "--copy", "a.env", "--copy", "b.env", "/tmp/project"],
            {"mode": FixLoopMode(copy=(Path("a.env"), Path("b.env"))), "interaction": Interactive("yes"),
             "review.change_summary": False, "review.risk": True},
        ),
    ],
    ids=["configured-review", "packaged-single-workflow-export", "selected-fixing"],
)
def test_compatible_cli_vectors_resolve_coherent_configuration(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], make_work: Callable[..., WorkContext],
    argv: list[str],
    expected: dict[str, Any],
) -> None:
    """Compatible options compose in one real parse, including defaults and repeatable flags."""
    monkeypatch.setattr(sys, "argv", ["daydream", *argv])
    spec = _parse_args()
    for field, value in expected.items():
        actual = attrgetter(field)(spec)
        if value is None or isinstance(value, bool):
            assert actual is value, field
        else:
            assert actual == value, field
    improve = _parse_improve_args(["improve", "plan", "add rate limiting", "/tmp/x"])
    assert improve.mode == ImprovePlanMode(description="add rate limiting")
    # The two-tier help: --help-all shows --verbose but never the removed --log.
    with pytest.raises(SystemExit):
        _parse_args(["--help-all"])
    help_out = capsys.readouterr().out
    assert "--verbose" in help_out and "--log" not in help_out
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
        (["--diagram", "both", "--diagram-only", "sequence", "/tmp/repo"], "--diagram-only"),
        (["--diagram-only", "sequence", "--yes", "/tmp/repo"], "it does not apply to --diagram-only"),
        (["--summary", "--diagram-only", "sequence", "/tmp/repo"], "--summary cannot be combined with --diagram-only"),
        (["--risk", "--diagram-only", "sequence", "/tmp/repo"], "--risk cannot be combined with --diagram-only"),
        # Per-phase flags of earlier releases are ordinary unknown options, and no current option extends one.
        *(([f"{flag}=x", str(tmp_path)], f"unrecognized arguments: {flag}=x") for flag in (
            "--review-backend", "--fix-backend", "--test-backend", "--exploration-model", "--review-model",
            "--arbiter-model", "--fix-model", "--test-model")),
    ]
    for argv, expected in rejected:
        with pytest.raises(SystemExit) as exc_info:
            _parse_args(argv)
        assert exc_info.value.code == 2, argv
        assert expected in capsys.readouterr().err, argv
    for improve_flag in ("--verbose=true", "--log=true", "--latency-profile=fast"):
        with pytest.raises(SystemExit):
            _parse_improve_args(["improve", "/tmp/x", improve_flag])


def test_cli_maps_only_a_purely_grouped_interrupt_to_shutdown_exit(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path,
) -> None:
    """Nested interrupts exit 130; a sibling failure beside an interrupt is preserved."""
    failure = BaseExceptionGroup("task group", [KeyboardInterrupt(), RuntimeError("sibling failed")])
    raised: list[BaseException] = [
        BaseExceptionGroup("task group", [BaseExceptionGroup("nested", [KeyboardInterrupt()])]), failure]

    def interrupted(*args: Any, **kwargs: Any) -> Any:
        raise raised.pop(0)
    monkeypatch.setattr(anyio, "run", interrupted)
    with pytest.raises(SystemExit) as caught:
        cli.main([str(tmp_path), "--non-interactive"])
    assert caught.value.code == 130
    with pytest.raises(BaseExceptionGroup) as grouped:
        cli.main([str(tmp_path), "--non-interactive"])
    assert grouped.value is failure
