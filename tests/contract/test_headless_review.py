"""The supported headless review contract (docs/headless.md), end to end through the real CLI.

A pinned local review runs on the stub backend at the backend boundary while the autouse guard fails any
GitHub request or ``gh`` run: it needs no credentials, makes no GitHub call, posts and fixes nothing and
leaves the checkout's tracked state alone. Daydream checks the pinned comparison itself, writes the
versioned result file after sealing evidence, and ends each terminal state with its documented exit code.
Every sealed run exports as ATIF (``daydream-atif export``) that Harbor validates and meters at the reported usage.
"""

from __future__ import annotations

import hashlib
import json
import signal
import subprocess
from typing import TYPE_CHECKING, Any

import pytest
from daydream_atif.cli import main as atif_main
from harbor.utils.trajectory_utils import load_model_usage_from_trajectory
from harbor.utils.trajectory_validator import TrajectoryValidator

from daydream import cli
from daydream.backends import TokenUsage
from daydream.evidence.journal import verify_run_evidence
from daydream.evidence.recorder import EvidenceRecorder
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
    """The stub backend and partial App configuration that any credential resolution would refuse; the autouse
    GitHub guard fails the test on any GitHub request or ``gh`` run. Signal dispositions the CLI leaves are
    restored."""
    monkeypatch.setenv(APP_ID_ENV, "1")
    stub = install_stub_backend(monkeypatch, tiny_diff_target)
    stub.hosted_usage = USAGE
    dispositions = {sig: signal.getsignal(sig) for sig in (signal.SIGINT, signal.SIGTERM)}
    yield stub
    for sig, handler in dispositions.items():
        signal.signal(sig, handler)


def _headless(repo: Path, out: Path, *extra: str, head: str | None = None) -> tuple[object, ReviewResult]:
    argv = [str(repo), "--review", "--non-interactive", "--base", "main",
            "--approved-head-sha", head or git(repo, "rev-parse", "HEAD"), "--result-out", str(out / "result.json"),
            *extra]
    with pytest.raises(SystemExit) as exc:
        cli.main(argv)
    result = ReviewResult.model_validate_json((out / "result.json").read_text())
    assert result.exit_code == exc.value.code  # the result file reports the process exit code
    return exc.value.code, result


def _usage(turns: int) -> dict[str, int]:
    prompt, completion, cached = (turns * n for n in (100, 7, 40))
    return {"prompt_tokens": prompt, "completion_tokens": completion, "cached_tokens": cached,
            "total_tokens": prompt + completion}


_HARBOR_USAGE = {"prompt_tokens": "n_input_tokens", "completion_tokens": "n_output_tokens",
                 "cached_tokens": "n_cache_tokens"}


def _sealed_evidence(repo: Path, result: ReviewResult, atif: Path) -> list[dict[str, Any]]:
    """The published run's verified root document records, whose sealed totals are the reported usage. The run
    exports as ATIF that Harbor's own validator accepts and whose usage Harbor reads back unchanged."""
    assert result.session_id is not None
    run_dir = repo / ".daydream" / "runs" / result.session_id
    assert verify_run_evidence(run_dir)["complete"]
    records = [json.loads(line) for line in (run_dir / "evidence.jsonl").read_text().splitlines()]
    metrics = records[-1]["final_metrics"]
    assert {key: metrics[f"total_{key}"] for key in _HARBOR_USAGE} == {key: result.usage[key] for key in _HARBOR_USAGE}
    assert atif_main(["export", str(run_dir), str(atif)]) == 0
    for path in atif.glob("trajectory*.json"):
        validator = TrajectoryValidator()
        assert validator.validate(path), validator.get_errors()
    exported = json.loads((atif / "trajectory.json").read_text())
    assert exported["extra"].get("partial", False) is (result.state != "complete")  # an unfinished run is partial
    usage = load_model_usage_from_trajectory(atif / "trajectory.json")
    assert usage is not None
    assert {key: sum(getattr(model, field) for model in usage.values()) for key, field in _HARBOR_USAGE.items()} == {
        key: result.usage[key] for key in _HARBOR_USAGE}
    return records


def test_pinned_local_review_is_offline_and_reports_what_it_analysed(
    tiny_diff_target: Path, tmp_path: Path, offline: StubBackend, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The committed head is reviewed against the pinned base, never the checkout's uncommitted edits; a
    credential quoted in a finding is redacted in the result file as in evidence."""
    stub = offline
    monkeypatch.setenv("REVIEW_SERVICE_TOKEN", "env-credential-4711")
    stub.review_claims = [{"title": "Sample issue", "file": "App.tsx", "line": None,
                           "claim": "Logs env-credential-4711 to stdout."}]
    repo = tiny_diff_target
    head, base, merge_base = (git(repo, "rev-parse", "HEAD"), git(repo, "rev-parse", "main"),
                              git(repo, "merge-base", "main", "HEAD"))
    expected = tmp_path / "expected.diff"
    expected.write_bytes(subprocess.run(["git", "diff", "--no-color", merge_base, head], cwd=repo,
                                        capture_output=True, check=True).stdout)
    author = tmp_path / "author.txt"
    author.write_text("Adds a greeting.\n")
    (repo / "api.py").write_text("uncommitted edit\n")
    (repo / "scratch.txt").write_text("untracked\n")

    code, result = _headless(repo, tmp_path / "out", "--expected-diff", str(expected),
                             "--author-description-file", str(author), "--dump-artifacts", str(tmp_path / "bundle"))

    assert (code, result.state, result.exit_code, result.reason_codes, result.evidence) == (
        0, "complete", 0, [], "complete")
    assert result.analyzed is not None
    assert result.analyzed.model_dump() == {
        "base_sha": base, "head_sha": head, "merge_base_sha": merge_base,
        "diff_key": hashlib.sha256(expected.read_bytes()).hexdigest(), "source_id": None}
    assert (tmp_path / "bundle" / "diff.patch").read_bytes() == expected.read_bytes()
    assert [finding["description"] for finding in result.findings] == ["Sample issue"]
    assert "env-credential-4711" not in (tmp_path / "out" / "result.json").read_text()
    assert "[REDACTED" in str(result.findings[0]["rationale"])
    # Only host-tool review turns ran: no fix, verify or test turn, and each reviewer read the frozen description.
    assert all(call["review_instructions"] is not None for call in stub.calls)
    assert [call["historical_context"] for call in stub.calls if "historical_context" in call] == [
        {"context": "Adds a greeting.\n"}] * 2
    assert result.usage == _usage(len(stub.calls))
    assert _sealed_evidence(repo, result, tmp_path / "atif")[0]["schema_version"] == "daydream.evidence.v1"
    # Only the documented outputs join the checkout's own edits; HEAD and the index are untouched.
    status = subprocess.run(["git", "status", "--porcelain"], cwd=repo, capture_output=True, text=True, check=True)
    assert (git(repo, "rev-parse", "HEAD"), status.stdout.splitlines()) == (
        head, [" M api.py", "?? .daydream/", "?? .review-output.md", "?? scratch.txt"])


@pytest.mark.parametrize("mismatch", ["head", "diff"])
def test_a_pinned_comparison_mismatch_fails_before_model_work(
    tiny_diff_target: Path, tmp_path: Path, offline: StubBackend, mismatch: str,
) -> None:
    """A head other than the approved one, or a diff other than the expected one, is refused unreviewed."""
    stub = offline
    repo, other = tiny_diff_target, tmp_path / "other.diff"
    other.write_text("diff --git a/x b/x\n")
    extra = ("--expected-diff", str(other)) if mismatch == "diff" else ()
    code, result = _headless(repo, tmp_path / "out", *extra,
                             head=git(repo, "rev-parse", "main") if mismatch == "head" else None)
    assert (code, result.state, result.exit_code, result.findings, stub.calls) == (1, "failed", 1, [], [])
    assert result.analyzed is not None
    assert result.analyzed.head_sha == git(repo, "rev-parse", "HEAD")


@pytest.mark.parametrize("stop", ["deadline", "sigterm"])
def test_an_unfinished_review_seals_its_evidence_and_reports_why(
    tiny_diff_target: Path, tmp_path: Path, offline: StubBackend, monkeypatch: pytest.MonkeyPatch,
    stop: str,
) -> None:
    """An exhausted allowance ends incomplete with exit 0; SIGTERM ends cancelled with the cancellation code."""
    stub = offline
    state, exit_code = ("incomplete", 0) if stop == "deadline" else ("cancelled", EXIT_CANCELLED)
    if stop == "deadline":
        clock = FakeClock().install(monkeypatch)
        stub.review_after_acceptance = lambda kind: clock.advance(10**6) if kind == "discovery" else None
    else:
        stub.review_after_acceptance = lambda _kind: signal.raise_signal(signal.SIGTERM)
    code, result = _headless(tiny_diff_target, tmp_path / "out")
    assert (code, result.state, result.exit_code, result.evidence) == (exit_code, state, exit_code, "complete")
    assert result.reason_codes
    assert result.usage == _usage(len(stub.calls))
    _sealed_evidence(tiny_diff_target, result, tmp_path / "atif")


def test_a_requested_evidence_output_that_cannot_be_written_reports_exit_code_2(
    tiny_diff_target: Path, tmp_path: Path, offline: StubBackend, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A ``--trajectory`` file that cannot be written when the run ends fails it with exit code 2, and the result
    file reports that code rather than a generic failure."""
    write_final = EvidenceRecorder.write_final

    def fail_root_write(recorder: EvidenceRecorder) -> None:
        if recorder.parent is None:
            raise OSError("disk full")
        write_final(recorder)

    monkeypatch.setattr(EvidenceRecorder, "write_final", fail_root_write)
    code, result = _headless(tiny_diff_target, tmp_path / "out", "--trajectory", str(tmp_path / "evidence.jsonl"))
    assert (code, result.state) == (2, "failed")
    assert offline.calls
