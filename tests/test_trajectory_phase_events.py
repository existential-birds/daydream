"""Phase timing events: interval union, terminal decisions, and a real fix run's scopes and invocations."""

from __future__ import annotations

from collections import Counter
from pathlib import Path
from typing import TYPE_CHECKING, Any

import anyio
import pytest

from daydream.evidence.lifecycle import finish_phase_for_stop, phase_scope
from daydream.evidence.models import DaydreamPhase, LifecycleReasonCode, LifecycleStatus
from daydream.host_tools import HostToolFatal
from daydream.remote_ci import Limits
from daydream.review_budget import BudgetExhausted, ReasonCode, StopRecord
from daydream.review_output import phase_wall_seconds
from daydream.run_spec import FixLoopMode, PinnedPRTarget, PinnedRepo, RunSpec
from daydream.runner import run
from tests.harness.git_helpers import bare_remote, git
from tests.harness.specs import host_test_command
from tests.harness.stub_backend import install_stub_backend
from tests.harness.trajectory import make_recorder, observe_text_and_result, read_trajectory, root_trajectory

if TYPE_CHECKING:
    from collections.abc import Callable

    from tests.harness.remote_ci import NoCIRemote


def test_phase_wall_seconds_unions_identified_intervals_and_skips_malformed_ones() -> None:
    """Overlapping scopes count once; duplicate, orphaned, backward, unscoped and unparsable intervals never count:
    review [-1s, 4s], [3, 6], [5, 7] and [9, 11] union to [-1, 7] + [9, 11], 10s; fix [6, 8] is its own 2s."""
    def event(kind: str, scope: str | None, timestamp: object, phase: str = "review",
              session: str | None = "s", **extra: object) -> dict[str, Any]:
        return {"phase": phase, "event": kind, "session_id": session, "scope_id": scope,
                "timestamp": timestamp, **extra}
    def at(seconds: float) -> str:
        return f"2026-01-01T00:00:{seconds:09.6f}Z"
    def interval(scope: str | None, start: object, end: object, phase: str = "review",
                 session: str | None = "s") -> list[dict[str, Any]]:
        return [event("phase_start", scope, start, phase, session),
                event("phase_end", scope, end, phase, session, status="succeeded")]
    events = [
        *interval("early", "2025-12-31T23:59:59Z", at(4)), *interval("a", at(3), at(6)),
        *interval("b", at(5), at(7)), *interval("late", at(9), "2026-01-01T00:00:11Z"),
        *interval("fix", at(6), at(8), "fix"),
        *interval("duplicate", at(0), at(10)), event("phase_start", "duplicate", at(0)),
        event("phase_start", "orphan", at(0)), *interval("backward", at(10), at(0)), *interval(None, at(0), at(10)),
        *interval("no-session", at(0), at(20), session=""), *interval("none-session", at(0), at(20), session=None),
        *interval("invalid-time", "not-a-time", at(10)), *interval("non-text-time", 0, at(10)),
        event("phase_start", "bad-status", at(0)), event("phase_end", "bad-status", at(10), status="unknown"),
        "not an event",
    ]
    assert [phase_wall_seconds(events, phase) for phase in ("review", "fix", "verify")] == [10.0, 2.0, None]


async def test_phase_scope_id_rejects_second_or_post_close_decision(tmp_path: Path) -> None:
    rec = make_recorder(tmp_path)
    async with rec:
        async with phase_scope(DaydreamPhase.REVIEW) as handle:
            handle.finish(LifecycleStatus.PARTIAL, LifecycleReasonCode.SOME_CHILDREN_FAILED)
            with pytest.raises(RuntimeError, match="terminal decision"):
                handle.finish(LifecycleStatus.FAILED)
        with pytest.raises(RuntimeError, match="closed"):
            handle.finish(LifecycleStatus.FAILED)
        async with rec.invocation(phase=DaydreamPhase.REVIEW) as inv:
            observe_text_and_result(inv, "seed")
    terminal = read_trajectory(rec.path)["extra"]["phase_events"][1]
    assert (terminal["status"], terminal["reason_code"]) == ("partial", "some_children_failed")


async def test_phase_scope_exception_terminal_and_finish_for_stop_ok() -> None:
    """Escaping wall exhaustion maps to TIMED_OUT; finish_phase_for_stop(..., ok=False) maps None to DOMAIN_FAILURE."""
    async with phase_scope(DaydreamPhase.REVIEW) as ok_handle:
        finish_phase_for_stop(ok_handle, None)
    assert (ok_handle.status, ok_handle.reason_code) == (LifecycleStatus.SUCCEEDED, None)

    async with phase_scope(DaydreamPhase.REVIEW) as fail_handle:
        finish_phase_for_stop(fail_handle, None, ok=False)
    assert (fail_handle.status, fail_handle.reason_code) == (
        LifecycleStatus.FAILED, LifecycleReasonCode.DOMAIN_FAILURE)

    async with phase_scope(DaydreamPhase.REVIEW) as wall_stop_handle:
        finish_phase_for_stop(
            wall_stop_handle, StopRecord(code=ReasonCode.HOST_WALL_BUDGET_EXHAUSTION, owner="t"), ok=False)
    assert (wall_stop_handle.status, wall_stop_handle.reason_code) == (
        LifecycleStatus.TIMED_OUT, LifecycleReasonCode.TIMED_OUT)

    for exc, expected in (
        (anyio.get_cancelled_exc_class()(), (LifecycleStatus.CANCELLED, LifecycleReasonCode.CANCELLED)),
        (BudgetExhausted("wall"), (LifecycleStatus.TIMED_OUT, LifecycleReasonCode.TIMED_OUT)),
        (HostToolFatal("deadline", code="deadline_expired"),
         (LifecycleStatus.TIMED_OUT, LifecycleReasonCode.TIMED_OUT)),
        (RuntimeError("boom"), (LifecycleStatus.FAILED, LifecycleReasonCode.UNCAUGHT_EXCEPTION)),
    ):
        with pytest.raises(type(exc)):
            async with phase_scope(DaydreamPhase.REVIEW) as exc_handle:
                raise exc
        assert (exc_handle.status, exc_handle.reason_code) == expected


def _assert_api_fix_child(root: dict[str, Any], target: Path) -> list[dict[str, Any]]:
    """One succeeded FIX dispatch whose api.py child holds all four invocations; returns them."""
    (dispatch,) = [step for step in root["steps"] if step.get("extra", {}).get("daydream_phase") == "fix"
                   and "dispatch_id" in step.get("extra", {})]
    extra = dispatch["extra"]
    assert (extra["dispatch_status"], extra["planned_count"], extra["attempted_count"], extra["completed_count"]) == (
        "succeeded", 2, 2, 2)
    assert [result["content"] for result in dispatch["observation"]["results"]] == [
        "Dispatched to fix-api.py", "Dispatched to fix-App.tsx"]
    api_ref, = dispatch["observation"]["results"][0]["subagent_trajectory_ref"]
    assert Path(api_ref["trajectory_path"]).name.startswith("fix-api-py--")
    api_child = read_trajectory(target / ".daydream" / api_ref["trajectory_path"])
    assert (api_child["trajectory_id"], api_child["session_id"]) == (api_ref["trajectory_id"], root["session_id"])
    api_summary, = [summary for summary in root["extra"]["subtrajectories"]
                    if summary.get("dispatch_id") == dispatch["extra"]["dispatch_id"]
                    and summary.get("descriptor") == "fix-api.py"]
    assert "invocation_id" not in api_summary
    assert (api_summary["trajectory_id"], api_summary["sibling_trajectory_ref"]) == (
        api_ref["trajectory_id"], api_ref["trajectory_path"])
    assert api_summary["invocations"] == api_child["extra"]["subtrajectories"]
    api_invocations: list[dict[str, Any]] = api_summary["invocations"]
    assert {(invocation["phase"], invocation["trajectory_id"]) for invocation in api_invocations} == {
        ("fix", api_child["trajectory_id"])}
    assert len({invocation["invocation_id"] for invocation in api_invocations}) == 4
    assert all(api_child["extra"]["run_started_at"] <= invocation["started_at"] <= invocation["ended_at"]
               <= api_child["extra"]["run_ended_at"] for invocation in api_invocations)
    assert extra["dispatch_started_at"] <= api_child["extra"]["run_started_at"]
    assert api_child["extra"]["run_ended_at"] <= extra["dispatch_completed_at"]
    return api_invocations


def _qualified_invocation_counts(root: dict[str, Any], target: Path, calls: int) -> Counter[tuple[str, str]]:
    """Walk every sibling document once; each backend call is one invocation, counted by descriptor and phase."""
    documents, pending = {root["trajectory_id"]: ("root", root)}, [root]
    while pending:
        for entry in pending.pop()["extra"].get("subtrajectories", []):
            if sibling_path := entry.get("sibling_trajectory_ref"):
                child = read_trajectory(target / ".daydream" / sibling_path)
                assert child["trajectory_id"] not in documents
                documents[child["trajectory_id"]] = (Path(sibling_path).name.split("--", 1)[0], child)
                pending.append(child)
    invocations = [(descriptor, invocation) for descriptor, document in documents.values()
                   for invocation in document["extra"].get("subtrajectories", []) if "invocation_id" in invocation]
    assert len({invocation["invocation_id"] for _, invocation in invocations}) == calls
    return Counter((descriptor, invocation["phase"]) for descriptor, invocation in invocations)


def _assert_host_test_and_verify_scopes(root: dict[str, Any]) -> None:
    """The suite is a host operation inside the TEST scope; each verify invocation sits in its own scope."""
    events = root["extra"]["phase_events"]
    host_events = [event for event in events if event["phase"] == "test-execution"]
    test_events = [event for event in events if event["phase"] == "test"]
    assert [event["event"] for event in host_events] == [event["event"] for event in test_events] == [
        "phase_start", "phase_end"]
    assert host_events[0]["scope_id"] == host_events[1]["scope_id"] != test_events[0]["scope_id"]
    assert host_events[1]["metadata"]["duration_ms"] >= 0
    assert host_events[1]["metadata"]["stop_reason"] == "completed"
    assert test_events[0]["timestamp"] <= host_events[0]["timestamp"]
    assert host_events[0]["timestamp"] <= host_events[1]["timestamp"] <= test_events[1]["timestamp"]

    verify_invocations = [invocation for invocation in root["extra"]["subtrajectories"]
                          if invocation.get("phase") == "verify" and "invocation_id" in invocation]
    verify_events = [event for event in events if event["phase"] == "verify"]
    assert len(verify_invocations) == 2
    assert [event["event"] for event in verify_events] == ["phase_start", "phase_end"] * 2
    for start, end, invocation in zip(verify_events[::2], verify_events[1::2], verify_invocations, strict=True):
        assert (start["scope_id"], end["status"]) == (end["scope_id"], "succeeded")
        assert start["timestamp"] <= invocation["started_at"] <= invocation["ended_at"] <= end["timestamp"]


async def test_real_fix_fallback_records_multiple_invocations_in_one_fork(
    multi_stack_target: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, make_spec: Callable[..., RunSpec],
    no_ci_remote: NoCIRemote,
) -> None:
    """A failed batch plus serial fallback stays one exact FIX child document."""
    target = multi_stack_target
    origin = bare_remote(tmp_path / "origin.git")
    no_ci_remote.connect(target, origin)
    backend = install_stub_backend(monkeypatch, target)
    backend.fail_batched_fix_file = "api.py"
    backend.fix_edit_line = "\n"
    backend.review_claims = [
        *({"title": f"Greeting defect {number}", "file": "api.py", "line": 1} for number in (1, 2, 3)),
        {"title": "Caller defect", "file": "App.tsx", "line": 1}]
    suite_dir = tmp_path / "suite"
    # Allow discovery/operation time beyond the independently bounded CI wait.
    with anyio.fail_after(30 + Limits().completion_s):
        exit_code = await run(make_spec(
            target, FixLoopMode(test_command=host_test_command(suite_dir)),
            git=PinnedPRTarget(number=no_ci_remote.pr_number), github=PinnedRepo(no_ci_remote.base_repository),
        ))

    assert (exit_code, (suite_dir / "suite-count.txt").read_text()) == (0, "1")
    assert git(origin, "rev-parse", "refs/heads/feature") == git(target, "rev-parse", "HEAD")
    api_fixes = Counter(call["prompt"].split(":", 1)[0] for call in backend.calls if call["prompt"].startswith(
        "Fix these") and next(Path(line.split("File: ", 1)[1]).name for line in call["prompt"].splitlines()
                          if line.strip().startswith("File: ")) == "api.py")
    assert api_fixes == {"Fix these 3 issue(s)": 1, "Fix these 1 issue(s)": 3}

    root = root_trajectory(target)
    commit_end, = [event for event in root["extra"]["phase_events"]
                   if event["phase"] == "commit" and event["event"] == "phase_end"]
    assert (commit_end["metadata"]["stop_reason"], commit_end["metadata"]["duration_ms"] >= 0) == ("completed", True)

    fix_summaries = [summary for summary in root["extra"]["subtrajectories"] if summary["phase"] == "fix"]
    assert len(fix_summaries) == 2
    assert all(summary["descriptor"].startswith("fix-") and summary["started_at"] and summary["ended_at"]
               and summary["sibling_trajectory_ref"] and "step_ids" not in summary for summary in fix_summaries)
    api_invocations = _assert_api_fix_child(root, target)

    fix_events = [event for event in root["extra"]["phase_events"] if event["phase"] == "fix"]
    assert [event["event"] for event in fix_events] == ["phase_start", "phase_end"]
    assert (fix_events[0]["scope_id"], fix_events[1]["status"]) == (fix_events[1]["scope_id"], "succeeded")
    assert all(fix_events[0]["timestamp"] <= invocation["started_at"] <= invocation["ended_at"]
               <= fix_events[1]["timestamp"] for invocation in api_invocations)
    # Discovery is one invocation; the 4 claims fan out into two 1-3 claim micro-challenge forks,
    # while the reviewer-model confidence judge, recommendation verifier, and post-fix verifier stay on root.
    assert _qualified_invocation_counts(root, target, len(backend.calls)) == {
        ("root", "review"): 1, ("root", "challenge"): 1, ("root", "verify"): 2,
        ("committed-attempt-2.jsonl", "challenge"): 1, ("committed-attempt-3.jsonl", "challenge"): 1,
        ("fix-api-py", "fix"): 4, ("fix-app-tsx", "fix"): 1}
    _assert_host_test_and_verify_scopes(root)
