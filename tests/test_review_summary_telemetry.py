"""ReviewSummary v2 runtime telemetry, bounded diagnostics, accumulator retention and one-shot reasons."""

from __future__ import annotations

import json
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any, cast

import pytest
from pydantic import ValidationError

import daydream.agent as review_agent
from daydream import clock, review_enrichments, system1 as s1
from daydream.backends import DiagnosticEvent, TextEvent, TokenUsage, TurnEndEvent, UsageEvent
from daydream.backends.openai_compat import OneShotConfig
from daydream.committed_review_model import SealedReview
from daydream.evidence.accumulator import accumulate
from daydream.evidence.journal import read_journal
from daydream.evidence.lifecycle import TRACE_EVENT
from daydream.evidence.models import (
    PHASE_RECORD,
    Compaction,
    CompactionMetadata,
    DaydreamPhase,
    DaydreamRunFlow,
    LegacyPhaseEvent,
    LifecycleStatus,
    PhaseBoundary,
    RetryBackoff,
    RetryBackoffMetadata,
    System1Call,
    System1CallMetadata,
    parse_phase_record,
)
from daydream.repo_config import RepoConfig
from daydream.review_budget import BudgetLedger, ReasonCode, StopRecord
from daydream.review_enrichment_models import SummaryAnswer
from daydream.review_enrichment_warnings import emit_warning
from daydream.review_oneshot import OneShotOutcome, record_one_shot_settings
from daydream.review_output import ReviewSummary, build_review_summary
from daydream.review_result import analyzed_subject
from daydream.review_telemetry import RuntimeTelemetry
from daydream.run_spec import ModelChoice, ModelPolicy
from tests.harness.review_result import terminal_result
from tests.harness.trajectory import make_recorder

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence
    from pathlib import Path

    from daydream.backends import Backend
    from daydream.evidence.recorder import EvidenceRecorder
    from daydream.review_engine import Review

_MODELS = ModelPolicy(ModelChoice(backend="pi"), RepoConfig())
_REF = {"role": "assigned", "source_id": "source:1", "target_id": "t1", "path": "t1.py", "side": "diff",
        "source_range": None, "basis": "supplied_diff"}


def _claim(uid: str, *, item: int, disposition: str = "unresolved") -> dict[str, Any]:
    return {"uid": uid, "item_uid": f"item:{item}", "id": item, "revision": 1, "title": f"Finding {item}",
            "attempt_id": "attempt:1", "revised_by": "attempt:1", "disposition": disposition,
            "payload": {"claim": "Broken.", "trigger": "Called.", "consequence": "Fails.", "grounds": "Diff.",
                        "file": "t1.py", "line": 1, "severity": "medium", "evidence_refs": [_REF]}}


def _sealed_review(
    *, decisions: dict[str, dict[str, Any]] | None = None, claims: Sequence[dict[str, Any]] = (),
    findings: Sequence[dict[str, Any]] = (), settings: dict[str, Any] | None = None,
) -> SealedReview:
    decisions = {"t1": {"status": "reviewed", "reason": "", "evidence_refs": [], "attempt_id": "attempt:1"}} \
        if decisions is None else decisions
    return SealedReview.model_validate({
        "schema_version": 3, "run_id": "run-1",
        "subject": analyzed_subject("committed", "h" * 40, "b" * 40, "diff-1").model_dump(mode="json"),
        "planned_work_id": "a" * 64,
        "targets": [{"kind": "file", "target_id": target_id, "file": f"{target_id}.py", "source_options": []}
                    for target_id in decisions],
        "decisions": decisions, "claims": list(claims), "findings": list(findings),
        "attempts": [], "host_stops": [], "terminal_result": terminal_result("complete"),
        "confidence": {"kind": "unscored", "reason": "scorer_unavailable"},
        "risk": {"kind": "unrated", "reason": "not_requested"},
        "change_summary": {"kind": "unavailable", "reason": "not_requested"},
        "diagram": {"kind": "unavailable", "reason": "not_requested"},
        "settings": settings or {},
    }, strict=False)


def _event(recorder: EvidenceRecorder, phase: DaydreamPhase, event: str, metadata: Mapping[str, object]) -> None:
    recorder.emit_phase_event(PHASE_RECORD.validate_python(
        {"phase": phase, "event": event, "scope_id": recorder.next_id("event"), "metadata": dict(metadata)},
        strict=False))


def _assert_v2_telemetry(summary: ReviewSummary) -> None:
    counts = cast("dict[str, Any]", summary.counts)
    assert summary.schema_version == 2
    assert summary.result_schema_version == 3
    assert counts["targets"] == {
        "planned": 6, "reviewed": 1, "not_reviewed": 1, "host_binary": 1, "host_non_behavioral": 1,
        "host_cached_unchanged": 1, "system1_skipped": 1}
    assert counts["claims"] == {"proposed": 4, "confirmed": 1, "rejected": 1, "unresolved": 1, "duplicate": 1}
    assert counts["assignments"] == 4
    review, arbiter = summary.phases["review"], summary.phases["arbiter"]
    assert (review.prompt_tokens, review.cached_tokens, review.completion_tokens, review.reasoning_tokens,
            review.cache_write_tokens, review.cost_usd) == (100, 10, 40, 7, 5, 0.25)
    assert (arbiter.prompt_tokens, arbiter.cached_tokens, arbiter.completion_tokens, arbiter.reasoning_tokens,
            arbiter.cache_write_tokens, arbiter.cost_usd) == (5, 0, 0, 0, 0, 0.5)
    telemetry = summary.runtime_telemetry
    assert telemetry.tokens.model_dump() == {
        "prompt_tokens": 105, "completion_tokens": 40, "cached_tokens": 10, "cache_write_tokens": 5,
        "reasoning_tokens": 7}
    assert (telemetry.cost_usd, telemetry.cost_source) == (0.75, "mixed")
    assert telemetry.timing.total_seconds == 10.5
    assert (review.wall_seconds, arbiter.wall_seconds) == (2.5, 4.0)
    assert (telemetry.timing.phases.review, telemetry.timing.phases.arbiter) == (2.5, 4.0)
    assert telemetry.timing.retry_backoff_seconds == 1.75
    assert telemetry.timing.ttft_ns.model_dump() == {"median": 250.0, "max": 500.0}
    assert telemetry.timing.compactions == 2
    assert telemetry.one_shot.model_dump() == {
        "attempts": 3, "settled": 1, "escalations": 2, "by_reason": {"http_429": 1, "need_more_context": 1}}
    assert telemetry.system1.model_dump() == {
        "calls": 5, "errors": {"http_error": 1, "timeout": 1}, "latency_s": {"median": 0.25, "max": 0.5},
        "triage_skips": 1, "prefetch": 2, "cross_gate": 1, "challenge_triage": 1}
    assert telemetry.warnings == {
        "change_summary": {"judge_failed": 1}, "diagram": {"stage_error": 1}, "system1": {"system1_timeout": 2}}
    dumped = summary.model_dump(mode="json")
    assert set(dumped) == {
        "schema_version", "run_id", "result_schema_version", "daydream_version", "profile", "terminal", "counts",
        "budget_stops", "retries", "phases", "hosted_phases", "runtime_telemetry"}
    assert "sk-secret-canary" not in json.dumps(dumped)
    assert ReviewSummary.model_validate(dumped, strict=False).model_dump(mode="json") == dumped


async def test_review_summary_v2_serializes_runtime_telemetry_and_counts(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Schema v2 retains bounded usage, cost provenance, timing, one-shot, System 1 and warning telemetry."""
    decisions: dict[str, dict[str, Any]] = {
        "t1": {"status": "reviewed", "reason": "", "evidence_refs": [], "attempt_id": "attempt:1"},
        "t2": {"status": "not_reviewed", "reason": "Unfinished.", "attempt_id": None},
        "t3": {"status": "host_binary", "evidence_refs": []},
        "t4": {"status": "host_non_behavioral", "category": "documentation", "reason": "Docs only.",
               "evidence_refs": []},
        "t5": {"status": "host_cached_unchanged", "prior_run_id": "prior-run", "target_diff_sha256": "1" * 64,
               "neighborhood_sha256": "2" * 64, "profile_digest": "3" * 64, "evidence_refs": []},
        "t6": {"status": "system1_skipped", "model": "m", "p_non_behavioral": 0.99, "p_cross_file": 0.01,
               "threshold": 0.98, "evidence_refs": []},
    }
    confirmed = _claim("c1", item=1, disposition="confirmed")
    claims = [confirmed, _claim("c2", item=2, disposition="rejected"),
              _claim("c3", item=3), _claim("c4", item=4, disposition="duplicate")]
    sealed = _sealed_review(decisions=decisions, claims=claims, findings=[confirmed], settings={
        "profile_name": "review", "profile_source": "default", "profile_digest": "d" * 64,
        "assignment_policy": {"planned_assignments": 4},
        "one_shot": {"attempts": 3, "settled": 1, "escalations": 2,
                     "by_reason": {"need_more_context": 1, "http_429": 1}},
    })
    recorder = make_recorder(tmp_path, run_flow=DaydreamRunFlow.COMMITTED_REVIEW, session_id="run-1")
    async with recorder:
        recorder.run_started_at, recorder.run_ended_at = "2026-01-01T00:00:00Z", "2026-01-01T00:00:10.500Z"
        recorder.usage.charge(DaydreamPhase.REVIEW.value, prompt=100, completion=40, cached=10, reasoning=7,
                              cache_creation=5, cost=0.25, cost_source="reported")
        recorder.usage.charge(DaydreamPhase.CHALLENGE.value, prompt=5, completion=0, cached=0, reasoning=0,
                              cache_creation=0, cost=0.5, cost_source="estimated")
        with monkeypatch.context() as mp:
            stamps = iter(("2026-01-01T00:00:01Z", "2026-01-01T00:00:03.500Z",
                           "2026-01-01T00:00:04Z", "2026-01-01T00:00:08Z"))
            mp.setattr(clock, "now_iso", lambda: next(stamps))
            for phase in (DaydreamPhase.REVIEW, DaydreamPhase.CHALLENGE):
                scope = recorder.next_id("phase")
                recorder.emit_phase_event(PhaseBoundary(
                    phase=phase, event="phase_start", scope_id=scope,
                    metadata={"note": "Bearer sk-secret-canary"}))
                recorder.emit_phase_event(PhaseBoundary(phase=phase, event="phase_end", scope_id=scope,
                                                        status=LifecycleStatus.SUCCEEDED))
        recorder.emit_phase_event(RetryBackoff(
            phase=DaydreamPhase.REVIEW, scope_id=recorder.next_id("event"),
            metadata=RetryBackoffMetadata(delay_s=0.5, failure_class="Bearer sk-secret-canary")))
        recorder.emit_phase_event(RetryBackoff(phase=DaydreamPhase.REVIEW, scope_id=recorder.next_id("event"),
                                               metadata=RetryBackoffMetadata(delay_s=1.25)))
        async with accumulate(recorder, DaydreamPhase.REVIEW) as acc:
            compaction_inv_id = acc.invocation_id
            acc.observe(DiagnosticEvent("pi_compaction", "compaction", {
                "phase": "end", "reason": "Bearer sk-secret-canary", "aborted": "no", "willRetry": "0",
                "providerNote": "Bearer sk-secret-canary"}))
            acc.observe(DiagnosticEvent("pi_compaction", "compaction", {
                "phase": "end", "aborted": "unknown", "willRetry": "Bearer sk-secret-canary"}))
            acc.observe(DiagnosticEvent("pi_compaction", "compaction", {
                "phase": "weird", "reason": 123, "aborted": "   ", "willRetry": 9,
                "tokensBefore": -1, "estimatedTokensAfter": 2**63}))
            acc.observe(DiagnosticEvent("pi_compaction", "compaction", {
                "phase": "start", "reason": True, "aborted": "no", "willRetry": "0"}))
        recorder.emit_phase_event(Compaction(
            phase=DaydreamPhase.REVIEW, scope_id=recorder.next_id("event"),
            metadata=CompactionMetadata(phase="start", invocation_id="Bearer sk-secret-canary")))
        recorder.emit_phase_event(Compaction(
            phase=DaydreamPhase.REVIEW, scope_id=recorder.next_id("event"),
            metadata=CompactionMetadata(phase="end", aborted="false", willRetry="0")))
        for metadata in (
            {"purpose": "prefetch", "outcome": "decided", "latency_s": 0.2},
            {"purpose": "prefetch", "outcome": "fallback", "reason": "http_error", "latency_s": 0.1},
            {"purpose": "cross_gate", "outcome": "decided", "latency_s": 0.5},
            {"purpose": "challenge_triage", "outcome": "fallback", "reason": "timeout"},
            {"purpose": "score", "outcome": "decided", "latency_s": 0.3},
        ):
            _event(recorder, DaydreamPhase.CHALLENGE, "system1_call", metadata)
        for component, code in (("change_summary", "judge_failed"), ("diagram", "stage_error"),
                                ("system1", "system1_timeout")):
            _event(recorder, DaydreamPhase.CHALLENGE, "diagnostic_warning",
                   {"component": component, "code": code})
        recorder.append_summary({"invocation_id": "inv-1", "phase": "review", "ttft_ns": [100, 300, 200]})
        recorder.append_summary({"trajectory_id": "fork-1", "phase_events": [
            {"phase": "challenge", "event": "diagnostic_warning", "timestamp": "2026-01-01T00:00:00Z",
             "metadata": {"component": "sk-secret-canary", "code": "stage_error"}},
            {"phase": "challenge", "event": "diagnostic_warning", "timestamp": "2026-01-01T00:00:00Z",
             "trajectory_id": "fork-1", "metadata": {"component": "system1", "code": "system1_timeout"}}],
            "invocations": [{"invocation_id": "inv-2", "phase": "review", "ttft_ns": [500, True, -5, "bad"]}]})
        summary = build_review_summary(sealed, models=_MODELS, recorder=recorder, delivered=1)
        fork_warnings = [e for e in recorder.typed_phase_events()
                         if e.event == "diagnostic_warning" and e.metadata.component == "system1"]
        assert len(fork_warnings) == 2

    _assert_v2_telemetry(summary)
    journal_text = recorder.path.read_text(encoding="utf-8")
    phase_rows = [row for line in journal_text.splitlines()
                  if (row := json.loads(line)).get("kind") == "phase_event"]
    assert phase_rows
    assert "sk-secret-canary" not in journal_text
    assert all(all(v is not None for v in meta.values())
               for row in phase_rows if isinstance(meta := row.get("metadata"), dict))
    _assert_compaction_rows(phase_rows, compaction_inv_id)


def _assert_compaction_rows(phase_rows: list[dict[str, Any]], compaction_inv_id: str) -> None:
    assert CompactionMetadata(aborted=False, willRetry=False).model_dump() == {"aborted": False, "willRetry": False}
    compaction_start = next(
        row["metadata"] for row in phase_rows
        if row.get("event") == "compaction" and row.get("metadata", {}).get("phase") == "start"
        and row.get("metadata", {}).get("reason") is True)
    assert compaction_start == {"invocation_id": compaction_inv_id, "phase": "start",
                                "reason": True, "aborted": False, "willRetry": False}
    compaction_inv_redacted = next(
        row["metadata"] for row in phase_rows
        if row.get("event") == "compaction" and row.get("metadata", {}).get("reason") is None
        and row.get("metadata", {}).get("phase") == "start")
    assert compaction_inv_redacted["invocation_id"] == "Bearer [REDACTED_API_KEY]"
    compaction_end = next(
        row["metadata"] for row in phase_rows
        if row.get("event") == "compaction" and row.get("metadata", {}).get("phase") == "end"
        and row.get("metadata", {}).get("aborted") is False)
    assert compaction_end["reason"] == "Bearer [REDACTED_API_KEY]"
    assert compaction_end["providerNote"] == "Bearer [REDACTED_API_KEY]"
    compaction_unknown = next(
        row["metadata"] for row in phase_rows
        if row.get("event") == "compaction" and row.get("metadata", {}).get("aborted") == "unknown")
    assert compaction_unknown["willRetry"] == "Bearer [REDACTED_API_KEY]"
    assert any(
        row.get("event") == "compaction" and row.get("metadata") == {
            "invocation_id": compaction_inv_id, "phase": "weird", "aborted": True, "willRetry": True}
        for row in phase_rows)
    assert any(
        row.get("event") == "compaction" and row.get("metadata") == {
            "phase": "end", "aborted": "false", "willRetry": "0"}
        for row in phase_rows)
    assert any(
        row.get("event") == "phase_start" and (row.get("metadata") or {}).get("note") == "Bearer [REDACTED_API_KEY]"
        for row in phase_rows)


def test_review_summary_and_runtime_telemetry_reject_invalid_schema_v2_payloads(tmp_path: Path) -> None:
    """Only schema v2 and bounded RuntimeTelemetry shapes validate."""
    summary = build_review_summary(_sealed_review(), models=_MODELS, recorder=None, delivered=0)
    dumped = summary.model_dump(mode="json")
    with pytest.raises(ValidationError):
        ReviewSummary.model_validate({**dumped, "schema_version": 1}, strict=False)
    telemetry = cast("dict[str, Any]", dumped["runtime_telemetry"])
    for invalid in (
        {**telemetry, "cost_source": "free"},
        {**telemetry, "tokens": {**cast("dict[str, Any]", telemetry["tokens"]), "prompt_tokens": -1}},
        {**telemetry, "warnings": {"raw sk-secret-canary": {"judge_failed": 1}}},
        {**telemetry, "warnings": {"diagram": {"raw sk-secret-canary": 1}}},
    ):
        with pytest.raises(ValidationError):
            RuntimeTelemetry.model_validate(invalid, strict=False)
        with pytest.raises(ValidationError):
            ReviewSummary.model_validate({**dumped, "runtime_telemetry": invalid}, strict=False)
    for bad_event in (
        {"phase": "review", "event": "retry_backoff", "metadata": {}},
        {"phase": "review", "event": "retry_backoff", "metadata": {"delay_s": "not-a-number"}},
        {"phase": "review", "event": "retry_backoff", "metadata": {"delay_s": 1.0, "attempt": 2**63}},
        {"phase": "review", "event": "retry_backoff", "metadata": {"delay_s": 10**400}},
        {"phase": "review", "event": "compaction", "metadata": {"tokensBefore": 2**63}},
        {"phase": "review", "event": "system1_call", "metadata": {"outcome": "decided"}},
        {"phase": "review", "event": "system1_call", "metadata": {"purpose": "prefetch"}},
        {"phase": "review", "event": "system1_call", "metadata": {"purpose": "bogus", "outcome": "decided"}},
        {"phase": "review", "event": "system1_call", "metadata": {"purpose": "prefetch", "outcome": "bogus"}},
        {"phase": "review", "event": "system1_call",
         "metadata": {"purpose": "prefetch", "outcome": "decided", "latency_s": 10**400}},
        {"phase": "review", "event": "system1_call",
         "metadata": {"purpose": "prefetch", "outcome": "fallback", "reason": "bogus"}},
        {"phase": "review", "event": "system1_call",
         "metadata": {"purpose": "prefetch", "outcome": "fallback"}},
        {"phase": "challenge", "event": "diagnostic_warning",
         "metadata": {"component": "sk-secret-canary", "code": "stage_error"}},
        {"phase": "challenge", "event": "diagnostic_warning",
         "metadata": {"component": "diagram", "code": "raw sk-secret-canary"}},
        {"phase": "review", "event": "unknown_event", "metadata": {}},
    ):
        with pytest.raises(ValidationError):
            PHASE_RECORD.validate_python(bad_event, strict=False)
    ts = "2026-01-01T00:00:00Z"
    assert parse_phase_record({"phase": "review", "event": "retry_backoff", "timestamp": ts,
                               "metadata": {"delay_s": "1.5"}}) is None
    assert parse_phase_record({"phase": "review", "event": "retry_backoff", "timestamp": ts,
                               "metadata": {"delay_s": True}}) is None
    parsed_extra = parse_phase_record({"phase": "review", "event": "retry_backoff", "timestamp": ts,
                                       "metadata": {"delay_s": 1.5, "extra_v1": 1}})
    assert parsed_extra is not None
    assert parsed_extra.model_dump(mode="json")["metadata"]["extra_v1"] == 1
    no_ts_line = (json.dumps({"kind": "phase_event", "seq": 0, "phase": "review", "event": "compaction",
                              "metadata": {"reason": True}}) + "\n").encode()
    assert read_journal(no_ts_line).problem == "malformed record"
    empty_ts_line = (json.dumps({"kind": "phase_event", "seq": 0, "phase": "review", "event": "compaction",
                                 "timestamp": "", "metadata": {"reason": True}}) + "\n").encode()
    assert read_journal(empty_ts_line).problem == "malformed record"
    legacy_line = (json.dumps({
        "kind": "phase_event", "seq": 0, "phase": "review", "event": "compaction",
        "timestamp": "2026-01-01T00:00:00Z",
        "metadata": {"aborted": 123, "willRetry": "true", "reason": True, "extra_v1": 1}}) + "\n").encode()
    contents = read_journal(legacy_line)
    assert isinstance(contents.records[0], LegacyPhaseEvent)
    assert contents.problem == "journal is not sealed"
    from tests.harness.trajectory import write_evidence  # noqa: PLC0415
    legacy_events: list[dict[str, Any]] = [
        {"phase": "review", "event": "legacy_ev", "timestamp": "2026-01-01T00:00:00Z", "metadata": {"k": 1}},
        {"phase": "review", "event": "compaction", "timestamp": "2026-01-01T00:00:00Z",
         "metadata": {"aborted": 123, "willRetry": "true", "reason": True}},
    ]
    legacy_doc: dict[str, Any] = {"session_id": "s", "trajectory_id": "t", "extra": {"phase_events": legacy_events}}
    for idx, bad_ev in enumerate(legacy_events):
        with pytest.raises(ValidationError):
            write_evidence(tmp_path / f"strict_{idx}.jsonl", {"session_id": "s", "trajectory_id": "t",
                                                               "extra": {"phase_events": [bad_ev]}})
    with pytest.raises(ValueError, match="timestamp"):
        write_evidence(tmp_path / "no_ts.jsonl", {"session_id": "s", "trajectory_id": "t", "extra": {
            "phase_events": [{"phase": "review", "event": "retry_backoff", "metadata": {"delay_s": 1.0}}]}})
    _assert_empty_phase_timestamps(tmp_path)
    write_evidence(tmp_path / "legacy.jsonl", legacy_doc, allow_legacy_phase_events=True)
    decoded = read_journal((tmp_path / "legacy.jsonl").read_bytes())
    assert decoded.problem is None
    assert any(isinstance(r, LegacyPhaseEvent) and r.event == "legacy_ev" for r in decoded.records)
    assert any(isinstance(r, LegacyPhaseEvent) and r.event == "compaction" for r in decoded.records)


def _assert_empty_phase_timestamps(tmp_path: Path) -> None:
    from daydream.evidence.journal import EvidenceEncodingError, encode  # noqa: PLC0415
    from daydream.json_utils import nonneg_int  # noqa: PLC0415
    from tests.harness.trajectory import write_evidence  # noqa: PLC0415

    bare_event = PhaseBoundary(phase=DaydreamPhase.REVIEW, event="phase_start")
    with pytest.raises(ValueError, match="timestamp"):
        write_evidence(tmp_path / "bare_ts.jsonl", {"session_id": "s", "trajectory_id": "t",
                                                    "extra": {"phase_events": [bare_event]}})
    with pytest.raises(EvidenceEncodingError, match="timestamp"):
        encode(bare_event)
    with pytest.raises(ValueError, match="timestamp"):
        make_recorder(tmp_path / "rec_bare").record(bare_event)
    assert (nonneg_int(2**63 - 1), nonneg_int(2**63)) == (2**63 - 1, None)
    assert RetryBackoffMetadata(delay_s=1.0, attempt=2**63 - 1).attempt == 2**63 - 1
    assert CompactionMetadata(tokensBefore=2**63 - 1).tokensBefore == 2**63 - 1
    write_evidence(tmp_path / "fork_strip.jsonl", {"session_id": "s", "trajectory_id": "t", "extra": {
        "phase_events": [{"phase": "review", "event": "retry_backoff", "timestamp": "2026-01-01T00:00:00Z",
                          "trajectory_id": "fork-1", "metadata": {"delay_s": 1.0}}]}})
    decoded = read_journal((tmp_path / "fork_strip.jsonl").read_bytes())
    assert decoded.problem is None
    assert any(isinstance(r, RetryBackoff) for r in decoded.records)
    assert isinstance(parse_phase_record({
        "phase": "review", "event": "retry_backoff", "timestamp": "2026-01-01T00:00:00Z",
        "trajectory_id": "fork-1", "metadata": {"delay_s": 1.0}}), RetryBackoff)
    from daydream.evidence.journal import read_document_view  # noqa: PLC0415
    for bad_payload in (
        {"kind": "phase_event", "seq": 0, "phase": "review", "event": "compaction",
         "timestamp": 123, "metadata": {"reason": True}},
        {"kind": "phase_event", "seq": 0, "phase": "review", "event": "compaction",
         "timestamp": None, "metadata": {"reason": True}},
        {"kind": "phase_event", "seq": 0, "phase": "review", "event": 123,
         "timestamp": "2026-01-01T00:00:00Z", "metadata": {}},
    ):
        assert read_journal((json.dumps(bad_payload) + "\n").encode()).problem == "malformed record"
    write_evidence(tmp_path / "legacy_view.jsonl", {"session_id": "s", "trajectory_id": "t", "extra": {
        "phase_events": [{"phase": "review", "event": "legacy_ev", "timestamp": "2026-01-01T00:00:00Z",
                          "metadata": {"k": 1}}]}}, allow_legacy_phase_events=True)
    view = cast("dict[str, Any]", read_document_view((tmp_path / "legacy_view.jsonl").read_bytes()))
    assert [e["event"] for e in view["extra"]["phase_events"]] == ["legacy_ev"]
    nested: dict[str, object] = {}
    leaf = nested
    for _ in range(1500):
        nxt: dict[str, object] = {}
        leaf["x"] = nxt
        leaf = nxt
    assert parse_phase_record({"phase": "review", "event": "retry_backoff", "timestamp": "2026-01-01T00:00:00Z",
                               "metadata": {"delay_s": 1.0, "deep": nested}}) is None
    assert parse_phase_record({"phase": "review", "event": "retry_backoff", "metadata": {"delay_s": 1.5}}) is None
    assert parse_phase_record({"phase": "review", "event": "retry_backoff", "timestamp": "",
                               "metadata": {"delay_s": 1.5}}) is None
    assert parse_phase_record(bare_event) is None


async def test_review_summary_reads_root_ledger_with_folded_fork_usage(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A child/fork recorder summary reads the root ledger's folded fork usage and phase shares."""
    root = make_recorder(tmp_path, run_flow=DaydreamRunFlow.COMMITTED_REVIEW, path=tmp_path / "root.jsonl")
    fork = make_recorder(tmp_path, run_flow=DaydreamRunFlow.COMMITTED_REVIEW, path=tmp_path / "fork.jsonl")
    fork.parent = root
    async with root, fork:
        root.usage.charge(DaydreamPhase.REVIEW.value, prompt=100, completion=40, cached=10, reasoning=7,
                          cache_creation=5, cost=0.25, cost_source="reported")
        root.usage.charge(DaydreamPhase.CHALLENGE.value, prompt=5, completion=0, cached=0, reasoning=0,
                          cache_creation=0, cost=0.5, cost_source="estimated")
        fork.usage.charge(DaydreamPhase.REVIEW.value, prompt=20, completion=5, cached=0, reasoning=0,
                          cache_creation=0, cost=0.1, cost_source="estimated")
        root.usage.fold(fork.usage)
        with monkeypatch.context() as mp:
            stamps = iter(("2026-01-01T00:00:01Z", "2026-01-01T00:00:02.500Z",
                           "2026-01-01T00:00:03Z", "2026-01-01T00:00:05.250Z"))
            mp.setattr(clock, "now_iso", lambda: next(stamps))
            for phase in (DaydreamPhase.REVIEW, DaydreamPhase.CHALLENGE):
                scope = fork.next_id("phase")
                fork.emit_phase_event(PhaseBoundary(phase=phase, event="phase_start", scope_id=scope))
                fork.emit_phase_event(PhaseBoundary(phase=phase, event="phase_end", scope_id=scope,
                                                    status=LifecycleStatus.SUCCEEDED))
        child_summary = build_review_summary(_sealed_review(), models=_MODELS, recorder=fork, delivered=0)
        root_summary = build_review_summary(_sealed_review(), models=_MODELS, recorder=root, delivered=0)
    telemetry = child_summary.runtime_telemetry
    assert telemetry.tokens.model_dump() == {
        "prompt_tokens": 125, "completion_tokens": 45, "cached_tokens": 10, "cache_write_tokens": 5,
        "reasoning_tokens": 7}
    assert (telemetry.cost_usd, telemetry.cost_source) == (0.85, "mixed")
    assert (telemetry.timing.phases.review, telemetry.timing.phases.arbiter) == (1.5, 2.25)
    child_review, child_arbiter = child_summary.phases["review"], child_summary.phases["arbiter"]
    assert (child_review.prompt_tokens, child_review.completion_tokens, child_review.cached_tokens,
            child_review.reasoning_tokens, child_review.cache_write_tokens, child_review.cost_usd) == (
        120, 45, 10, 7, 5, 0.35)
    assert (child_arbiter.prompt_tokens, child_arbiter.completion_tokens, child_arbiter.cached_tokens,
            child_arbiter.reasoning_tokens, child_arbiter.cache_write_tokens, child_arbiter.cost_usd) == (
        5, 0, 0, 0, 0, 0.5)
    assert (child_review.wall_seconds, child_arbiter.wall_seconds) == (
        telemetry.timing.phases.review, telemetry.timing.phases.arbiter) == (1.5, 2.25)
    phase_usage = [phase.model_dump() for phase in (child_review, child_arbiter)]
    assert {key: sum(usage[key] for usage in phase_usage) for key in (
        "prompt_tokens", "completion_tokens", "cached_tokens", "reasoning_tokens",
        "cache_write_tokens")} == telemetry.tokens.model_dump()
    assert sum(usage["cost_usd"] for usage in phase_usage) == pytest.approx(telemetry.cost_usd)
    review, arbiter = root_summary.phases["review"], root_summary.phases["arbiter"]
    assert (review.prompt_tokens, review.completion_tokens, review.cached_tokens, review.reasoning_tokens,
            review.cache_write_tokens, review.cost_usd) == (120, 45, 10, 7, 5, 0.35)
    assert (arbiter.prompt_tokens, arbiter.cost_usd) == (5, 0.5)


@pytest.mark.parametrize("broken", ["recorder", "trace"])
async def test_warning_and_system1_emission_are_fail_open_when_callbacks_raise(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, broken: str,
) -> None:
    """A raising recorder or trace sink never escapes warning or System 1 call emission."""
    recorder = make_recorder(tmp_path, run_flow=DaydreamRunFlow.COMMITTED_REVIEW)
    trace_calls: list[str] = []

    def broken_record(*_args: object, **_kwargs: object) -> None:
        raise RuntimeError("recording failed")

    def healthy_trace(name: str, _attrs: Mapping[str, object]) -> None:
        trace_calls.append(name)

    token = TRACE_EVENT.set(healthy_trace if broken == "recorder" else broken_record)
    if broken == "recorder":
        monkeypatch.setattr(recorder, "emit_phase_event", broken_record)
    try:
        async with recorder:
            emit_warning(DaydreamPhase.REVIEW, "diagram", "stage_error")
            outcomes = await s1.System1Client(
                s1.System1Config(client=s1.ClientConfig(enabled=False))
            ).evaluate_many([({"state": "x"}, {"question": s1.NoulQuestion()})])
    finally:
        TRACE_EVENT.reset(token)
    assert outcomes == [s1.FallbackError("disabled")]
    if broken == "recorder":
        assert trace_calls == ["daydream.diagnostic_warning", "daydream.system1.call"]
    else:
        events = [cast("dict[str, Any]", event) for event in recorder.phase_event_summaries()]
        assert [(event["event"], event["metadata"]) for event in events] == [
            ("diagnostic_warning", {"component": "diagram", "code": "stage_error"}),
            ("system1_call", {"purpose": "decision", "outcome": "fallback", "reason": "disabled"}),
        ]


def test_review_summary_without_recorder_nulls_evidence_values_and_sanitizes_one_shot() -> None:
    decisions = {"t1": {"status": "system1_skipped", "model": "m", "p_non_behavioral": 0.99, "p_cross_file": 0.01,
                        "threshold": 0.98, "evidence_refs": []}}
    sealed = _sealed_review(decisions=decisions, settings={
        "one_shot": {"attempts": True, "settled": -1, "escalations": 2,
                     "by_reason": {"foreign reason": 2, "timeout": -1}}})
    summary = build_review_summary(sealed, models=_MODELS, recorder=None, delivered=0)
    telemetry = summary.runtime_telemetry
    assert summary.schema_version == 2
    assert cast("dict[str, Any]", summary.counts)["targets"]["system1_skipped"] == 1
    assert telemetry.tokens.model_dump() == dict.fromkeys(
        ("prompt_tokens", "completion_tokens", "cached_tokens", "cache_write_tokens", "reasoning_tokens"))
    assert (telemetry.cost_usd, telemetry.cost_source) == (None, "none")
    assert telemetry.timing.model_dump() == {
        "total_seconds": None, "phases": {"review": None, "arbiter": None}, "retry_backoff_seconds": None,
        "ttft_ns": {"median": None, "max": None}, "compactions": None}
    assert telemetry.one_shot.model_dump() == {
        "attempts": None, "settled": None, "escalations": 2, "by_reason": {"other": 2}}
    assert telemetry.system1.model_dump() == {
        "calls": None, "errors": None, "latency_s": {"median": None, "max": None}, "triage_skips": 1,
        "prefetch": None, "cross_gate": None, "challenge_triage": None}
    assert telemetry.warnings is None
    assert all(getattr(summary.phases[name], field) is None for name in ("review", "arbiter") for field in (
        "prompt_tokens", "cached_tokens", "completion_tokens", "reasoning_tokens", "cache_write_tokens", "cost_usd",
        "wall_seconds"))
    unscored = build_review_summary(_sealed_review(), models=_MODELS, recorder=None, delivered=0)
    assert unscored.runtime_telemetry.one_shot.model_dump() == {
        "attempts": None, "settled": None, "escalations": None, "by_reason": {}}
    overflowed = build_review_summary(_sealed_review(settings={
        "one_shot": {"by_reason": {"foreign_a": 2**63 - 1, "foreign_b": 1, "foreign_c": 5, "timeout": 1}}}),
        models=_MODELS, recorder=None, delivered=0)
    assert overflowed.runtime_telemetry.one_shot.by_reason == {"timeout": 1}


async def test_runtime_telemetry_sanitizes_overflowing_evidence_numbers(tmp_path: Path) -> None:
    """Out-of-range JSON integers drop invalid phase events and sanitize usage/ttft to null/zero."""
    huge = 10**400
    huge_events: list[Any] = [
        {"phase": "review", "event": "retry_backoff", "timestamp": "2026-01-01T00:00:00Z",
         "metadata": {"delay_s": huge}},
        {"phase": "review", "event": "system1_call", "timestamp": "2026-01-01T00:00:00Z",
         "metadata": {"purpose": "prefetch", "outcome": "decided", "latency_s": huge}},
    ]
    assert all(parse_phase_record(ev) is None for ev in huge_events)
    recorder = make_recorder(tmp_path, run_flow=DaydreamRunFlow.COMMITTED_REVIEW)
    async with recorder:
        recorder.usage.charge(DaydreamPhase.REVIEW.value, prompt=1, cost=huge, cost_source="reported")
        recorder.emit_phase_event(System1Call(
            phase=DaydreamPhase.REVIEW, scope_id=recorder.next_id("event"),
            metadata=System1CallMetadata(purpose="prefetch", outcome="decided")))
        recorder.append_summary({"trajectory_id": "fork-huge", "phase_events": huge_events})
        recorder.append_summary({"invocation_id": "inv-huge", "phase": "review", "ttft_ns": [huge]})
        summary = build_review_summary(_sealed_review(), models=_MODELS, recorder=recorder, delivered=0)
    telemetry = summary.runtime_telemetry
    assert (telemetry.cost_usd, telemetry.cost_source) == (None, "none")
    assert telemetry.timing.retry_backoff_seconds == 0.0
    assert telemetry.timing.ttft_ns.model_dump() == {"median": None, "max": None}
    assert telemetry.system1.calls == 1
    assert telemetry.system1.latency_s.model_dump() == {"median": None, "max": None}


async def test_runtime_telemetry_sanitizes_overflowing_retry_backoff_total(tmp_path: Path) -> None:
    recorder = make_recorder(tmp_path, run_flow=DaydreamRunFlow.COMMITTED_REVIEW)
    async with recorder:
        _event(recorder, DaydreamPhase.REVIEW, "retry_backoff", {"delay_s": 1e308})
        _event(recorder, DaydreamPhase.REVIEW, "retry_backoff", {"delay_s": 1e308})
        summary = build_review_summary(_sealed_review(), models=_MODELS, recorder=recorder, delivered=0)
    assert summary.runtime_telemetry.timing.retry_backoff_seconds is None


async def test_runtime_telemetry_keeps_finite_medians_for_large_finite_observations(tmp_path: Path) -> None:
    recorder = make_recorder(tmp_path, run_flow=DaydreamRunFlow.COMMITTED_REVIEW)
    async with recorder:
        for _ in range(2):
            _event(recorder, DaydreamPhase.REVIEW, "system1_call",
                   {"purpose": "prefetch", "outcome": "decided", "latency_s": 1e308})
        recorder.append_summary({"invocation_id": "inv-large", "phase": "review", "ttft_ns": [1e308, 1e308]})
        summary = build_review_summary(_sealed_review(), models=_MODELS, recorder=recorder, delivered=0)
    telemetry = summary.runtime_telemetry
    assert telemetry.system1.latency_s.model_dump() == {"median": 1e308, "max": 1e308}
    assert telemetry.timing.ttft_ns.model_dump() == {"median": 1e308, "max": 1e308}


def test_runtime_telemetry_timing_open_recorder_defaults_and_unparseable(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    recorder = make_recorder(tmp_path, run_flow=DaydreamRunFlow.COMMITTED_REVIEW)
    recorder.run_started_at = "2026-01-01T00:00:00Z"
    monkeypatch.setattr(clock, "now_iso", lambda: "2026-01-01T00:00:04.250Z")
    summary = build_review_summary(_sealed_review(), models=_MODELS, recorder=recorder, delivered=0)
    timing = summary.runtime_telemetry.timing
    assert timing.total_seconds == 4.25
    assert (timing.retry_backoff_seconds, timing.compactions) == (0.0, 0)
    assert timing.ttft_ns.model_dump() == {"median": None, "max": None}
    assert summary.runtime_telemetry.warnings == {}
    assert summary.runtime_telemetry.system1.model_dump() == {
        "calls": 0, "errors": {}, "latency_s": {"median": None, "max": None}, "triage_skips": 0,
        "prefetch": 0, "cross_gate": 0, "challenge_triage": 0}
    recorder.run_ended_at = "not-a-timestamp"
    bad = build_review_summary(_sealed_review(), models=_MODELS, recorder=recorder, delivered=0)
    assert bad.runtime_telemetry.timing.total_seconds is None


@pytest.mark.parametrize(("metadata_events", "expected"), [
    (({"phase": "start"}, {"phase": "end"}), 1),
    (({"phase": "start"}, {"phase": "end", "aborted": False, "willRetry": False}), 1),
    (({"phase": "start"}, {"phase": "end", "aborted": True}), 0),
    (({"phase": "start"}, {"phase": "end", "willRetry": True}), 0),
    (({"phase": "start"}, {"phase": "end", "aborted": "true"}), 0),
    (({"phase": "start"}, {"phase": "end", "willRetry": "true"}), 0),
    (({"phase": "start"}, {"phase": "end", "aborted": "false", "willRetry": "false"}), 1),
    (({"phase": "start"}, {"phase": "end", "aborted": True},
      {"phase": "start"}, {"phase": "end", "willRetry": True},
      {"phase": "start"}, {"phase": "end"}), 1),
    (({},), 1),
    (({"phase": "weird"}, {"phase": 123}, {"phase": "end", "aborted": "   "}, {"phase": "end", "willRetry": 9}), 0),
    (({"phase": "start"}, {"phase": "end"}, {"phase": "start"}, {"phase": "end"}), 2),
], ids=["start-end-pair", "successful-end-false-flags", "aborted-end", "will-retry-end", "aborted-str-true",
        "will-retry-str-true", "false-str-flags", "mixed-cycles", "legacy-no-phase", "malformed-excluded",
        "two-cycles"])
async def test_runtime_telemetry_counts_completed_compaction_cycles(
    tmp_path: Path, metadata_events: Sequence[Mapping[str, Any]], expected: int,
) -> None:
    """Paired Pi start/end diagnostics count once per completed cycle; aborted/retrying and legacy events differ."""
    recorder = make_recorder(tmp_path, run_flow=DaydreamRunFlow.COMMITTED_REVIEW)
    async with recorder:
        async with recorder.invocation(phase=DaydreamPhase.REVIEW) as inv:
            for metadata in metadata_events:
                inv.observe(DiagnosticEvent(code="pi_compaction", message="Pi native compaction",
                                            metadata=dict(metadata)))
        compaction_events = [event for event in recorder.phase_event_summaries()
                             if event.get("event") == "compaction"]
        assert len(compaction_events) == len(metadata_events)
        summary = build_review_summary(_sealed_review(), models=_MODELS, recorder=recorder, delivered=0)
    assert summary.runtime_telemetry.timing.compactions == expected


@pytest.mark.parametrize(("charges", "expected_source", "expected_cost"), [
    ((("reported", 0.5),), "reported", 0.5),
    ((("estimated", 0.25),), "estimated", 0.25),
    ((("reported", 0.5), ("estimated", 0.25)), "mixed", 0.75),
    ((), "none", None),
    (((None, 0.4),), "none", 0.4),
], ids=["reported", "estimated", "mixed", "no-cost", "cost-without-source"])
async def test_runtime_telemetry_cost_source(
    charges: Sequence[tuple[str | None, float]], expected_source: str, expected_cost: float | None, tmp_path: Path,
) -> None:
    recorder = make_recorder(tmp_path, run_flow=DaydreamRunFlow.COMMITTED_REVIEW)
    async with recorder:
        for source, amount in charges:
            extra: dict[str, object] = {} if source is None else {"cost_source": source}
            recorder.usage.charge(DaydreamPhase.REVIEW.value, prompt=1, cost=amount, **extra)  # type: ignore[arg-type]
        summary = build_review_summary(_sealed_review(), models=_MODELS, recorder=recorder, delivered=0)
    assert (summary.runtime_telemetry.cost_source, summary.runtime_telemetry.cost_usd) == (
        expected_source, expected_cost)


async def test_accumulator_retains_ttft_compaction_and_cost_source(tmp_path: Path) -> None:
    """TurnEnd generation ttft is retained when valid; compaction is summary-visible; cost provenance is charged."""
    recorder = make_recorder(tmp_path, run_flow=DaydreamRunFlow.COMMITTED_REVIEW)
    async with recorder:
        async with recorder.invocation(phase=DaydreamPhase.REVIEW) as inv:
            inv.observe(DiagnosticEvent(code="pi_compaction", message="Pi native compaction_end",
                                        metadata={"phase": "end", "tokensBefore": 1200, "invocation_id": "forged"}))
            inv.observe(UsageEvent("turn", TokenUsage(input_tokens=10, output_tokens=5, reasoning_tokens=2,
                                                      cache_creation_tokens=3), cost_usd=0.1, cost_source="reported",
                                   message_id="m1"))
            inv.observe(TextEvent("first"))
            for value in (1500, 2500, 500.0, -1, -0.4, -0.5, True, "bad", float("nan"), float("inf")):
                inv.observe(TurnEndEvent(generation={"ttft_ns": value}))
        async with recorder.invocation(phase=DaydreamPhase.CHALLENGE) as inv:
            inv.observe(TextEvent("no generation"))
            inv.observe(TurnEndEvent())
        summaries = recorder.invocation_summaries()
        assert summaries[0]["ttft_ns"] == [1500, 2500, 500]
        assert "ttft_ns" not in summaries[1]
        assert recorder.usage.cost_sources == {"reported"}
        compactions = [cast("dict[str, Any]", event) for event in recorder.phase_event_summaries()
                       if event.get("event") == "compaction"]
        assert len(compactions) == 1
        assert compactions[0]["scope_id"]
        assert compactions[0]["metadata"]["invocation_id"] == summaries[0]["invocation_id"] != "forged"
        summary = build_review_summary(_sealed_review(), models=_MODELS, recorder=recorder, delivered=0)
    assert summary.runtime_telemetry.timing.compactions == 1
    assert summary.runtime_telemetry.timing.ttft_ns.model_dump() == {"median": 1500.0, "max": 2500.0}
    assert summary.runtime_telemetry.cost_source == "reported"
    assert (summary.runtime_telemetry.tokens.reasoning_tokens, summary.runtime_telemetry.tokens.cache_write_tokens) == (
        2, 3)


_ENRICHMENT_LABELS = (
    ("summary", "change_summary", DaydreamPhase.REVIEW), ("risk", "risk", DaydreamPhase.CHALLENGE),
    ("confidence", "confidence", DaydreamPhase.CHALLENGE), ("diagram", "diagram", DaydreamPhase.REVIEW),
    ("diagram-oneshot", "diagram", DaydreamPhase.REVIEW), ("diagram-repair", "diagram", DaydreamPhase.REVIEW))


def _judge(
    label: str, phase: DaydreamPhase, backend: Backend | None = None,
) -> review_enrichments._Judge[SummaryAnswer, object]:
    return review_enrichments._Judge(  # noqa: SLF001
        label, SummaryAnswer, "rules", {}, lambda _answer, _scorer: object(), backend, phase=phase)


def _assert_enrichment_warnings(
    recorder: EvidenceRecorder, traces: list[tuple[str, dict[str, object]]],
    caplog: pytest.LogCaptureFixture, secret: str,
) -> None:
    assert secret not in caplog.text
    assert "x" * 600 not in caplog.text
    records = [record for record in caplog.records if record.name == "daydream.review_enrichments"]
    assert all(record.levelname == "WARNING" for record in records)
    messages = [record.getMessage() for record in records]
    stage_failures = [message for message in messages
                      if " failed (" in message and "judge failed (" not in message]
    judge_failures = [message for message in messages if "judge failed (" in message]
    no_usable = [message for message in messages if "returned no usable answer" in message]
    assert (len(messages), len(stage_failures), len(judge_failures), len(no_usable)) == (11, 3, 6, 2)
    assert all("enrichment failed TOKEN=[REDACTED_ENV_VAR]" in message for message in stage_failures)
    assert all("judge failed TOKEN=[REDACTED_ENV_VAR]" in message for message in judge_failures)
    assert all(len(message) < 600 for message in stage_failures + judge_failures)
    events = [cast("dict[str, Any]", event) for event in recorder.phase_event_summaries()
              if event["event"] == "diagnostic_warning"]
    expected = [
        (DaydreamPhase.CHALLENGE.value, "risk", "stage_error"),
        (DaydreamPhase.REVIEW.value, "change_summary", "stage_error"),
        (DaydreamPhase.REVIEW.value, "diagram", "stage_error"),
        *[(phase.value, component, "judge_failed") for _, component, phase in _ENRICHMENT_LABELS],
        (DaydreamPhase.REVIEW.value, "change_summary", "no_usable_answer"),
        (DaydreamPhase.REVIEW.value, "change_summary", "budget_exhausted"),
        (DaydreamPhase.REVIEW.value, "change_summary", "budget_exhausted"),
    ]
    assert [(e["phase"], e["metadata"]["component"], e["metadata"]["code"]) for e in events] == expected
    assert all(set(e["metadata"]) == {"component", "code"} for e in events)
    assert secret not in json.dumps(events)
    warning_traces = [(name, attrs) for name, attrs in traces if name == "daydream.diagnostic_warning"]
    assert len(warning_traces) == len(events)
    assert [attrs for _, attrs in warning_traces] == [event["metadata"] for event in events]


async def test_enrichment_warnings_are_bounded_redacted_and_emitted(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture,
) -> None:
    """Enrichment failures log redacted bounded text and emit component/code warnings in evidence and spans."""
    recorder = make_recorder(tmp_path, run_flow=DaydreamRunFlow.COMMITTED_REVIEW)
    traces: list[tuple[str, dict[str, object]]] = []
    token = TRACE_EVENT.set(lambda name, attrs: traces.append((name, dict(attrs))))
    review = cast("Review", SimpleNamespace(root=tmp_path, run_id="run-1"))
    enrichments = review_enrichments.Enrichments(
        review, {}, {}, BudgetLedger("test", deadline=None, limit=20), {}, frozenset(), {}, {})
    secret = "sk-secret123456789"

    async def fail(*_args: object, **_kwargs: object) -> None:
        raise RuntimeError(f"enrichment failed TOKEN={secret} " + "x" * 2000)

    async def run_agent(*_args: object, **_kwargs: object) -> object:
        if raise_agent[0]:
            raise RuntimeError(f"judge failed TOKEN={secret} " + "x" * 2000)
        return object()

    raise_agent = [True]
    stop_record: list[StopRecord | None] = [None]
    deadline = clock.monotonic() + 60.0
    judge_method = review_enrichments.Enrichments._judge  # noqa: SLF001
    monkeypatch.setattr(review_enrichments.Enrichments, "_judge", fail)
    monkeypatch.setattr(review_enrichments.Enrichments, "_resolve_summary", fail)
    monkeypatch.setattr(review_enrichments.Enrichments, "_diagram", fail)
    monkeypatch.setattr(
        review_enrichments.Enrichments, "_risk_judge",
        lambda _self: review_enrichments._Judge(  # noqa: SLF001
            "risk", SummaryAnswer, "rules", {}, lambda _answer, _scorer: None, None))
    monkeypatch.setattr(review_agent, "run_agent", run_agent)
    monkeypatch.setattr(review_agent, "stop_of", lambda _outcome: stop_record[0])
    try:
        async with recorder:
            with caplog.at_level("WARNING", logger="daydream.review_enrichments"):
                for name in ("risk", "summary", "diagram"):
                    await enrichments._run_stage(name, None, None, None)  # noqa: SLF001
                for label, _, phase in _ENRICHMENT_LABELS:
                    assert await enrichments._ask(  # noqa: SLF001
                        _judge(label, phase), SimpleNamespace(model="m"),
                        budget=BudgetLedger("judge", deadline=deadline, limit=5)) is None
                raise_agent[0] = False
                assert await enrichments._ask(  # noqa: SLF001
                    _judge("summary", DaydreamPhase.REVIEW), SimpleNamespace(model="m"),
                    budget=BudgetLedger("judge2", deadline=deadline, limit=5)) is None
                stop_record[0] = StopRecord(code=ReasonCode.HOST_TOOL_BUDGET_EXHAUSTION, owner="judge")
                assert await enrichments._ask(  # noqa: SLF001
                    _judge("summary", DaydreamPhase.REVIEW), SimpleNamespace(model="m"),
                    budget=BudgetLedger("judge3", deadline=deadline, limit=5)) is None
                stop_record[0] = None
                exhausted = review_enrichments.Enrichments(
                    review, {}, {}, BudgetLedger("exhausted", deadline=deadline, limit=0), {}, frozenset(), {}, {})
                failed = object()
                assert await judge_method(
                    exhausted,
                    _judge("summary", DaydreamPhase.REVIEW, cast("Backend", SimpleNamespace(model="m"))),
                    failed) is failed
    finally:
        TRACE_EVENT.reset(token)
    _assert_enrichment_warnings(recorder, traces, caplog, secret)


def test_one_shot_settings_break_down_escalations_by_bounded_reason() -> None:
    """Settled outcomes keep the legacy shape; escalations add bounded top-level and per-kind reason counts."""
    config = OneShotConfig(endpoint_url="https://api.example.test/v1", model="m")
    settings: dict[str, Any] = {}
    record_one_shot_settings(settings, config, OneShotOutcome(settled=True, escalate=False, reason=None, stop=None),
                             "discovery")
    assert settings["one_shot"] == {
        "endpoint_url": "https://api.example.test/v1", "provider": "openai-compatible", "model": "m",
        "attempts": 1, "settled": 1, "escalations": 0,
        "by_kind": {"discovery": {"attempts": 1, "settled": 1, "escalations": 0}},
    }
    for reason, kind in (("need_more_context", "discovery"), ("escalated", "discovery"), ("timeout", "challenge"),
                         (None, "challenge")):
        record_one_shot_settings(
            settings, config, OneShotOutcome(settled=False, escalate=True, reason=reason, stop=None), kind)
    record_one_shot_settings(
        settings, config, OneShotOutcome(settled=False, escalate=False, reason="host_wall_budget_exhaustion",
                                         stop=None), "discovery")
    entry = settings["one_shot"]
    assert (entry["attempts"], entry["settled"], entry["escalations"]) == (6, 1, 4)
    assert entry["by_reason"] == {"need_more_context": 1, "other": 2, "timeout": 1}
    assert entry["by_kind"] == {
        "discovery": {"attempts": 4, "settled": 1, "escalations": 2,
                      "by_reason": {"need_more_context": 1, "other": 1}},
        "challenge": {"attempts": 2, "settled": 0, "escalations": 2, "by_reason": {"timeout": 1, "other": 1}},
    }
