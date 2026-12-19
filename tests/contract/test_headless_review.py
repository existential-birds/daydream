from __future__ import annotations

import signal
from typing import TYPE_CHECKING

import pytest
from daydream_atif.cli import main as atif_main

from daydream import cli
from daydream.backends import TokenUsage
from daydream.evidence import journal, recorder
from daydream.github_app import APP_ID_ENV
from daydream.run_result import EXIT_CANCELLED, ReviewResult
from tests.harness.fake_clock import FakeClock
from tests.harness.git_helpers import git
from tests.harness.stub_backend import StubBackend, install_stub_backend

if TYPE_CHECKING:
    from collections.abc import Iterator
    from pathlib import Path

USAGE = TokenUsage(input_tokens=100, output_tokens=7, cached_tokens=40)


@pytest.fixture
def offline(tiny_diff_target: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[StubBackend]:
    monkeypatch.setenv(APP_ID_ENV, "1")
    stub = install_stub_backend(monkeypatch, tiny_diff_target)
    stub.hosted_usage = USAGE
    old = {sig: signal.getsignal(sig) for sig in (signal.SIGINT, signal.SIGTERM)}
    yield stub
    for sig, handler in old.items():
        signal.signal(sig, handler)


def _headless(repo: Path, out: Path, *extra: str, head: str | None = None) -> tuple[object, ReviewResult]:
    argv = [str(repo), "--review", "--non-interactive", "--base", "main",
            "--approved-head-sha", head or git(repo, "rev-parse", "HEAD"), "--result-out", str(out / "result.json"),
            *extra]
    with pytest.raises(SystemExit) as exc:
        cli.main(argv)
    result = ReviewResult.model_validate_json((out / "result.json").read_text())
    assert result.exit_code == exc.value.code
    return exc.value.code, result


def _usage(turns: int) -> dict[str, int]:
    prompt, completion, cached = (turns * n for n in (100, 7, 40))
    return {"prompt_tokens": prompt, "completion_tokens": completion, "cached_tokens": cached,
            "total_tokens": prompt + completion}


def _sealed_evidence(repo: Path, result: ReviewResult, atif: Path) -> None:
    assert result.session_id is not None
    run_dir = repo / ".daydream" / "runs" / result.session_id
    assert journal.verify_run_evidence(run_dir)["complete"]
    assert atif_main(["export", str(run_dir), str(atif)]) == 0


def test_pinned_local_review_is_offline_and_reports_what_it_analysed(
    tiny_diff_target: Path, tmp_path: Path, offline: StubBackend,
) -> None:
    repo = tiny_diff_target
    head, base, merge_base = (git(repo, "rev-parse", "HEAD"), git(repo, "rev-parse", "main"),
                              git(repo, "merge-base", "main", "HEAD"))
    author = tmp_path / "author.txt"
    author.write_text("Adds a greeting.\n")
    code, result = _headless(repo, tmp_path / "out", "--author-description-file", str(author))
    assert (code, result.state, result.exit_code, result.evidence) == (0, "complete", 0, "complete")
    assert result.analyzed is not None
    assert (result.analyzed.base_sha, result.analyzed.head_sha, result.analyzed.merge_base_sha) == (
        base, head, merge_base)
    assert offline.calls


@pytest.mark.parametrize("mismatch", ["head", "diff"])
def test_a_pinned_comparison_mismatch_fails_before_model_work(
    tiny_diff_target: Path, tmp_path: Path, offline: StubBackend, monkeypatch: pytest.MonkeyPatch, mismatch: str,
) -> None:
    repo, other = tiny_diff_target, tmp_path / "other.diff"
    other.write_text("diff --git a/x b/x\n")
    extra = ("--expected-diff", str(other)) if mismatch == "diff" else ()
    code, result = _headless(repo, tmp_path / "out", *extra,
                             head=git(repo, "rev-parse", "main") if mismatch == "head" else None)
    assert (code, result.state, result.exit_code, result.findings, offline.calls) == (1, "failed", 1, [], [])
    assert result.analyzed is not None
    assert result.analyzed.head_sha == git(repo, "rev-parse", "HEAD")
    write_final = recorder.EvidenceRecorder.write_final
    monkeypatch.setattr(recorder.EvidenceRecorder, "write_final",
                        lambda target: write_final(target) if target.parent is not None
                        else (_ for _ in ()).throw(OSError("disk full")))
    code, result = _headless(tiny_diff_target, tmp_path / "out", "--trajectory", str(tmp_path / "evidence.jsonl"))
    assert (code, result.state, bool(offline.calls)) == (2, "failed", True)


@pytest.mark.parametrize("stop", ["deadline", "sigterm"])
def test_an_unfinished_review_seals_its_evidence_and_reports_why(
    tiny_diff_target: Path, tmp_path: Path, offline: StubBackend, monkeypatch: pytest.MonkeyPatch, stop: str,
) -> None:
    state, exit_code = ("incomplete", 0) if stop == "deadline" else ("cancelled", EXIT_CANCELLED)
    if stop == "deadline":
        clock = FakeClock().install(monkeypatch)
        offline.review_after_acceptance = lambda kind: clock.advance(10**6) if kind == "discovery" else None
    else:
        offline.review_after_acceptance = lambda _kind: signal.raise_signal(signal.SIGTERM)
    code, result = _headless(tiny_diff_target, tmp_path / "out")
    assert (code, result.state, result.exit_code, result.evidence, bool(result.reason_codes),
            result.usage == _usage(len(offline.calls))) == (exit_code, state, exit_code, "complete", True, True)
    _sealed_evidence(tiny_diff_target, result, tmp_path / "atif")
