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
from daydream.evidence.lifecycle import TRACE_EVENT
from daydream.evidence.models import DaydreamPhase, DaydreamRunFlow, LifecycleStatus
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
_SECRET = "sk-secret123456789"
_REF = {"role": "assigned", "source_id": "source:1", "target_id": "t1", "path": "t1.py", "side": "diff",
        "source_range": None, "basis": "supplied_diff"}
_REVIEW_CHARGE: dict[str, Any] = {"phase": DaydreamPhase.REVIEW.value, "prompt": 100, "completion": 40, "cached": 10,
                                  "reasoning": 7, "cache_creation": 5, "cost": 0.25, "cost_source": "reported"}
_CHALLENGE_CHARGE: dict[str, Any] = {"phase": DaydreamPhase.CHALLENGE.value, "prompt": 5, "completion": 0, "cached": 0,
                                     "reasoning": 0, "cache_creation": 0, "cost": 0.5, "cost_source": "estimated"}
def _claim(uid: str, *, item: int, disposition: str = "unresolved") -> dict[str, Any]:
    return {"uid": uid, "item_uid": f"item:{item}", "id": item, "revision": 1, "title": f"Finding {item}",
            "attempt_id": "attempt:1", "revised_by": "attempt:1", "disposition": disposition,
            "payload": {"claim": "Broken.", "trigger": "Called.", "consequence": "Fails.", "grounds": "Diff.",
                        "file": "t1.py", "line": 1, "severity": "medium", "evidence_refs": [_REF]}}
def _sealed_review(*, decisions: dict[str, dict[str, Any]] | None = None, claims: Sequence[dict[str, Any]] = (),
    findings: Sequence[dict[str, Any]] = (), settings: dict[str, Any] | None = None,) -> SealedReview:
    decisions = {"t1": {"status": "reviewed", "reason": "", "evidence_refs": [], "attempt_id": "attempt:1"}} \
        if decisions is None else decisions
    return SealedReview.model_validate({"schema_version": 3, "run_id": "run-1", "planned_work_id": "a" * 64,
        "subject": analyzed_subject("committed", "h" * 40, "b" * 40, "diff-1").model_dump(mode="json"),
        "targets": [{"kind": "file", "target_id": tid, "file": f"{tid}.py", "source_options": []} for tid in decisions],
        "decisions": decisions, "claims": list(claims), "findings": list(findings), "attempts": [], "host_stops": [],
        "terminal_result": terminal_result("complete"),
        "confidence": {"kind": "unscored", "reason": "scorer_unavailable"},
        "risk": {"kind": "unrated", "reason": "not_requested"},
        "change_summary": {"kind": "unavailable", "reason": "not_requested"},
        "diagram": {"kind": "unavailable", "reason": "not_requested"}, "settings": settings or {},}, strict=False)
def _event(recorder: EvidenceRecorder, phase: DaydreamPhase, event: str, metadata: Mapping[str, object]) -> None:
    recorder.emit_phase_event(phase, event, scope_id=recorder.next_id("event"), metadata=dict(metadata))
def _summary(recorder: EvidenceRecorder | None) -> ReviewSummary:
    return build_review_summary(_sealed_review(), models=_MODELS, recorder=recorder, delivered=0)
def _emit_phases(recorder: EvidenceRecorder, monkeypatch: pytest.MonkeyPatch, stamps: tuple[str, ...]) -> None:
    with monkeypatch.context() as mp:
        values = iter(stamps)
        mp.setattr(clock, "now_iso", lambda: next(values))
        for phase in (DaydreamPhase.REVIEW, DaydreamPhase.CHALLENGE):
            scope = recorder.next_id("phase")
            recorder.emit_phase_event(phase, "phase_start", scope_id=scope)
            recorder.emit_phase_event(phase, "phase_end", scope_id=scope, status=LifecycleStatus.SUCCEEDED)
async def test_review_summary_v2_serializes_runtime_telemetry_and_counts(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,) -> None:
    confirmed = _claim("c1", item=1, disposition="confirmed")
    sealed = _sealed_review(claims=[confirmed], findings=[confirmed], settings={
        "one_shot": {"attempts": 3, "by_reason": {"need_more_context": 1, "http_429": 1}}})
    recorder = make_recorder(tmp_path, run_flow=DaydreamRunFlow.COMMITTED_REVIEW, session_id="run-1")
    async with recorder:
        recorder.run_started_at, recorder.run_ended_at = "2026-01-01T00:00:00Z", "2026-01-01T00:00:10.500Z"
        recorder.usage.charge(**_REVIEW_CHARGE)
        recorder.usage.charge(**_CHALLENGE_CHARGE)
        _emit_phases(recorder, monkeypatch, ("2026-01-01T00:00:01Z", "2026-01-01T00:00:03.500Z",
                                            "2026-01-01T00:00:04Z", "2026-01-01T00:00:08Z"))
        _event(recorder, DaydreamPhase.REVIEW, "compaction", {"invocation_id": "inv-1"})
        for metadata in ({"component": "change_summary", "code": "judge_failed"},
                         {"component": "sk-secret-canary", "code": "raw sk-secret-canary"},
                         {"component": "diagram", "code": "raw sk-secret-canary"}):
            _event(recorder, DaydreamPhase.CHALLENGE, "diagnostic_warning", metadata)
        summary = build_review_summary(sealed, models=_MODELS, recorder=recorder, delivered=1)
    telemetry = summary.runtime_telemetry
    assert (sealed.schema_version, summary.schema_version, telemetry.tokens.prompt_tokens, telemetry.cost_usd,
            telemetry.cost_source, telemetry.timing.total_seconds, telemetry.timing.compactions,
            telemetry.warnings) == (3, 2, 105, 0.75, "mixed", 10.5, 1, {"change_summary": {"judge_failed": 1}})
def test_review_summary_and_runtime_telemetry_reject_invalid_schema_v2_payloads() -> None:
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


async def test_review_summary_reads_root_ledger_with_folded_fork_usage(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,) -> None:
    root = make_recorder(tmp_path, run_flow=DaydreamRunFlow.COMMITTED_REVIEW, path=tmp_path / "root.jsonl")
    fork = make_recorder(tmp_path, run_flow=DaydreamRunFlow.COMMITTED_REVIEW, path=tmp_path / "fork.jsonl")
    fork.parent = root
    async with root, fork:
        root.usage.charge(**_REVIEW_CHARGE)
        root.usage.charge(**_CHALLENGE_CHARGE)
        fork.usage.charge(phase=DaydreamPhase.REVIEW.value, prompt=20, completion=5, cost=0.1, cost_source="estimated")
        root.usage.fold(fork.usage)
        _emit_phases(fork, monkeypatch, ("2026-01-01T00:00:01Z", "2026-01-01T00:00:02.500Z",
                                         "2026-01-01T00:00:03Z", "2026-01-01T00:00:05.250Z"))
        child_summary, root_summary = _summary(fork), _summary(root)
    telemetry = child_summary.runtime_telemetry
    assert (telemetry.tokens.prompt_tokens, telemetry.cost_usd, telemetry.cost_source,
            telemetry.timing.phases.review, child_summary.phases["review"].prompt_tokens,
            root_summary.phases["review"].cost_usd) == (125, 0.85, "mixed", 1.5, 120, 0.35)
@pytest.mark.parametrize("broken", ["recorder", "trace"])
async def test_warning_and_system1_emission_are_fail_open_when_callbacks_raise(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, broken: str,
) -> None:
    """A raising recorder or trace sink never escapes warning or System 1 calls."""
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
    sealed = _sealed_review(settings={"one_shot": {"attempts": True, "settled": -1, "escalations": 2,
                                                   "by_reason": {"foreign reason": 2, "timeout": -1}}})
    telemetry = build_review_summary(sealed, models=_MODELS, recorder=None, delivered=0).runtime_telemetry
    assert (telemetry.cost_usd, telemetry.cost_source, telemetry.warnings, telemetry.one_shot.by_reason,
            telemetry.one_shot.attempts) == (None, "none", None, {"other": 2}, None)
async def test_runtime_telemetry_sanitizes_overflowing_evidence_numbers_and_retry_totals(tmp_path: Path) -> None:
    huge = 10**400
    recorder = make_recorder(tmp_path, run_flow=DaydreamRunFlow.COMMITTED_REVIEW)
    async with recorder:
        recorder.usage.charge(DaydreamPhase.REVIEW.value, prompt=1, cost=huge, cost_source="reported")
        _event(recorder, DaydreamPhase.REVIEW, "retry_backoff", {"delay_s": huge})
        _event(recorder, DaydreamPhase.REVIEW, "system1_call",
               {"purpose": "prefetch", "outcome": "decided", "latency_s": huge})
        _event(recorder, DaydreamPhase.REVIEW, "system1_call",
               {"purpose": "prefetch", "outcome": "fallback", "reason": "timeout", "latency_s": 0.2})
        recorder.append_summary({"invocation_id": "inv-huge", "phase": "review", "ttft_ns": [huge]})
        summary = _summary(recorder)
    telemetry = summary.runtime_telemetry
    assert (telemetry.cost_usd, telemetry.cost_source, telemetry.timing.retry_backoff_seconds,
            telemetry.timing.ttft_ns.median, telemetry.system1.latency_s.max,
            telemetry.system1.errors) == (None, "none", 0.0, None, 0.2, {"timeout": 1})
    recorder = make_recorder(tmp_path / "retry", run_flow=DaydreamRunFlow.COMMITTED_REVIEW)
    async with recorder:
        for _ in range(2):
            _event(recorder, DaydreamPhase.REVIEW, "retry_backoff", {"delay_s": 1e308})
        assert _summary(recorder).runtime_telemetry.timing.retry_backoff_seconds is None
def test_runtime_telemetry_timing_open_recorder_defaults_and_unparseable(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,) -> None:
    recorder = make_recorder(tmp_path, run_flow=DaydreamRunFlow.COMMITTED_REVIEW)
    recorder.run_started_at = "2026-01-01T00:00:00Z"
    monkeypatch.setattr(clock, "now_iso", lambda: "2026-01-01T00:00:04.250Z")
    telemetry = _summary(recorder).runtime_telemetry
    assert (telemetry.timing.total_seconds, telemetry.timing.retry_backoff_seconds, telemetry.warnings) == (
        4.25, 0.0, {})
    recorder.run_ended_at = "not-a-timestamp"
    assert _summary(recorder).runtime_telemetry.timing.total_seconds is None
@pytest.mark.parametrize(("metadata_events", "expected"), [(({"phase": "start"}, {"phase": "end"}), 1),
    (({"phase": "start"}, {"phase": "end", "aborted": False, "willRetry": False}), 1),
    (({"phase": "start"}, {"phase": "end", "aborted": True}), 0),
    (({"phase": "start"}, {"phase": "end", "willRetry": True}), 0),
    (({"phase": "start"}, {"phase": "end", "aborted": True}, {"phase": "start"},
      {"phase": "end", "willRetry": True}, {"phase": "start"}, {"phase": "end"}), 1),
    (({},), 1), (({"phase": "start"}, {"phase": "end"}, {"phase": "start"}, {"phase": "end"}), 2)])
async def test_runtime_telemetry_counts_completed_compaction_cycles(
    tmp_path: Path, metadata_events: Sequence[Mapping[str, Any]], expected: int,) -> None:
    recorder = make_recorder(tmp_path, run_flow=DaydreamRunFlow.COMMITTED_REVIEW)
    async with recorder:
        async with recorder.invocation(phase=DaydreamPhase.REVIEW) as inv:
            for metadata in metadata_events:
                inv.observe(DiagnosticEvent(code="pi_compaction", message="compaction", metadata=dict(metadata)))
        summary = _summary(recorder)
    assert summary.runtime_telemetry.timing.compactions == expected
@pytest.mark.parametrize(("charges", "expected_source", "expected_cost"), [
    ((("reported", 0.5),), "reported", 0.5), ((("estimated", 0.25),), "estimated", 0.25),
    ((("reported", 0.5), ("estimated", 0.25)), "mixed", 0.75), ((), "none", None), (((None, 0.4),), "none", 0.4)])
async def test_runtime_telemetry_cost_source(
    charges: Sequence[tuple[str | None, float]], expected_source: str, expected_cost: float | None, tmp_path: Path,
) -> None:
    recorder = make_recorder(tmp_path, run_flow=DaydreamRunFlow.COMMITTED_REVIEW)
    async with recorder:
        for source, amount in charges:
            extra: dict[str, object] = {} if source is None else {"cost_source": source}
            recorder.usage.charge(DaydreamPhase.REVIEW.value, prompt=1, cost=amount, **extra)  # type: ignore[arg-type]
        summary = _summary(recorder)
    assert (summary.runtime_telemetry.cost_source, summary.runtime_telemetry.cost_usd) == (
        expected_source, expected_cost)
async def test_accumulator_retains_ttft_compaction_and_cost_source(tmp_path: Path) -> None:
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
        assert (summaries[0]["ttft_ns"], "ttft_ns" in summaries[1]) == ([1500, 2500, 500], False)
        summary = _summary(recorder)
    assert (summary.runtime_telemetry.timing.compactions, summary.runtime_telemetry.cost_source,
            summary.runtime_telemetry.timing.ttft_ns.model_dump()) == (
        1, "reported", {"median": 1500.0, "max": 2500.0})
    assert (summary.runtime_telemetry.tokens.reasoning_tokens,
            summary.runtime_telemetry.tokens.cache_write_tokens) == (2, 3)
_ENRICHMENT_LABELS = (("summary", "change_summary", DaydreamPhase.REVIEW), ("risk", "risk", DaydreamPhase.CHALLENGE),
                      ("confidence", "confidence", DaydreamPhase.CHALLENGE),
                      ("diagram", "diagram", DaydreamPhase.REVIEW),
                      ("diagram-oneshot", "diagram", DaydreamPhase.REVIEW),
                      ("diagram-repair", "diagram", DaydreamPhase.REVIEW))
def _judge(label: str, phase: DaydreamPhase, backend: Backend | None = None,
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
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture,) -> None:
    recorder = make_recorder(tmp_path, run_flow=DaydreamRunFlow.COMMITTED_REVIEW)
    traces: list[tuple[str, dict[str, object]]] = []
    token = TRACE_EVENT.set(lambda name, attrs: traces.append((name, dict(attrs))))
    review = cast("Review", SimpleNamespace(root=tmp_path, run_id="run-1"))
    enrichments = review_enrichments.Enrichments(
        review, {}, {}, BudgetLedger("test", deadline=None, limit=20), {}, frozenset(), {}, {})
    async def fail(*_args: object, **_kwargs: object) -> None:
        raise RuntimeError(f"enrichment failed TOKEN={_SECRET} " + "x" * 2000)
    async def run_agent(*_args: object, **_kwargs: object) -> object:
        if raise_agent[0]:
            raise RuntimeError(f"judge failed TOKEN={_SECRET} " + "x" * 2000)
        return object()
    raise_agent = [True]
    stop_record: list[StopRecord | None] = [None]
    deadline = clock.monotonic() + 60.0
    judge_method = review_enrichments.Enrichments._judge  # noqa: SLF001
    async def ask(label: str, ledger: str) -> None:
        assert await enrichments._ask(  # noqa: SLF001
            _judge(label, DaydreamPhase.REVIEW), SimpleNamespace(model="m"),
            budget=BudgetLedger(ledger, deadline=deadline, limit=5)) is None
    for name in ("_judge", "_resolve_summary", "_diagram"):
        monkeypatch.setattr(review_enrichments.Enrichments, name, fail)
    monkeypatch.setattr(review_enrichments.Enrichments, "_risk_judge",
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
                await ask("summary", "judge2")
                stop_record[0] = StopRecord(code=ReasonCode.HOST_TOOL_BUDGET_EXHAUSTION, owner="judge")
                await ask("summary", "judge3")
                stop_record[0] = None
                exhausted = review_enrichments.Enrichments(
                    review, {}, {}, BudgetLedger("exhausted", deadline=deadline, limit=0), {}, frozenset(), {}, {})
                failed = object()
                assert await judge_method(exhausted, _judge(
                    "summary", DaydreamPhase.REVIEW, cast("Backend", SimpleNamespace(model="m"))), failed) is failed
    finally:
        TRACE_EVENT.reset(token)
    _assert_enrichment_warnings(recorder, traces, caplog, _SECRET)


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
