"""Agent retry/backoff behavior, retry hints and settings validation."""
from __future__ import annotations

import asyncio
import json
import os
from dataclasses import replace
from typing import TYPE_CHECKING, cast
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

from daydream import clock, retry
from daydream.agent import run_agent
from daydream.agent_stream import stop_of
from daydream.backends import AgentEvent, Backend, BackendExecutionInput, ResultEvent, TextEvent
from daydream.backends.driver import StreamStalledError
from daydream.backends.pi import PiBackend, PiError
from daydream.evidence.lifecycle import TRACE_EVENT
from daydream.evidence.models import DaydreamPhase
from daydream.host_tools import HostToolCallBudgetExceeded, UnsubmittedTurn
from daydream.observability.config import ObservabilityConfig
from daydream.observability.spans import trace_run
from daydream.retry import RetryPolicy
from daydream.review_budget import BudgetExhausted, BudgetLedger, ReasonCode, StopRecord
from tests.harness.backend import ScriptedBackend
from tests.harness.fake_cli_process import (
    PI_FIXTURES,
    ImmediateStdout,
    make_mock_process,
    make_mock_process_from_fixture,
)
from tests.harness.fake_clock import FakeClock, patch_retry_sleep
from tests.harness.trajectory import make_recorder, read_trajectory

if TYPE_CHECKING:
    from pathlib import Path


# The sanitized provider 429, replayed through the real Pi transport by the hint proof below.
_ERROR_MESSAGE = ('429: {"message":"Temporary admission failure","code":429,'
                  '"metadata":{"headers":{"Retry-After":"-5"," RETRY-AFTER ":10.5}}} retry-after: 99')
_ERROR_LINES = (
    '{"type":"session","sessionId":"pi_ses_429"}', '{"type":"agent_start"}', '{"type":"turn_start"}',
    # The provider response Pi observed: its status and Retry-After become the error's fields.
    '{"type":"daydream_provider_response","status":429,"headers":{"retry-after":"12"}}',
    json.dumps({"type": "turn_end", "message": {"role": "assistant", "content": [], "stopReason": "error",
                                                "errorMessage": _ERROR_MESSAGE}}),
    '{"type":"agent_end","willRetry":false}',
)


class _RetryableError(RuntimeError):
    retryable = True


async def test_run_agent_stops_on_a_server_hint_longer_than_the_deadline(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path,
) -> None:
    """An unfittable hint (12 s > the 5 s deadline) stops after one attempt with its error intact.

    The exception path still records its one stop on the agent span.
    """
    notices: list[str] = []
    slept = patch_retry_sleep(monkeypatch, FakeClock(monotonic_value=0.0).install(monkeypatch))
    spawned: list[int] = []

    async def _spawn(*_args: object, **_kwargs: object) -> MagicMock:
        spawned.append(1)
        return make_mock_process(list(_ERROR_LINES))

    monkeypatch.setattr("daydream.backends.driver.asyncio.create_subprocess_exec", _spawn)
    backend = PiBackend(model="glm-5.2", execution_input=replace(
        BackendExecutionInput.from_environment(os.environ, backend="pi"), retry_policy=RetryPolicy(1, 1.0, 4.0)))
    ledger = BudgetLedger("fix", wall_s=5.0)
    exporter = InMemorySpanExporter()
    async with trace_run(ObservabilityConfig(destinations=("memory",)), {"memory": lambda _: exporter},
                         flow="review") as run:
        with pytest.raises(PiError) as failure:
            await run_agent(cast("Backend", backend), tmp_path, "p", phase=DaydreamPhase.FIX, budget=ledger,
                            progress_callback=lambda text: notices.append(text.plain.strip()))
        run.finish(1)
    agent_span = next(span for span in exporter.get_finished_spans()
                      if (span.attributes or {}).get("daydream.span.kind") == "agent")
    # The deadline that refused the hinted wait is the stop; the provider failure stays on it.
    assert ledger.stopped == StopRecord(
        code=ReasonCode.HOST_WALL_BUDGET_EXHAUSTION, owner="fix", bound="fix", limit=5.0, spent=0.0, attempts=1,
        error={"type": "PiError", "failure_class": "RATE_LIMIT", "category": "RATE_LIMIT", "status": 429,
               "retryable": True}, progress={"idle_s": 0.0, "active_tools": 0},
        returncode=0, stdout_eof=False, lines=6, elapsed_s=0.0)
    assert {key: value for key, value in (agent_span.attributes or {}).items()
            if key.startswith("daydream.stop.")} == ledger.stopped.attributes()
    # One dispatch, the header outranks message text, and no shortened wait replaces the hint.
    assert (len(spawned), failure.value.status, failure.value.retry_after, failure.value.category) == (
        1, 429, 12.0, "RATE_LIMIT")
    assert (slept, [notice for notice in notices if notice.startswith("[retry]")]) == ([], [])


async def test_retry_settings_and_hints_refuse_invalid_evidence(tmp_path: Path) -> None:
    """Contradictory settings refuse before dispatch; invalid waits are refused and a structured header wins."""
    backend = ScriptedBackend(events=[_RetryableError("503")], retry_attempts=3, retry_base_delay_s=120.0,
                              retry_max_delay_s=2.0)
    with pytest.raises(ValueError, match="retry_base_delay_s"):
        await run_agent(backend, tmp_path, "go", phase=DaydreamPhase.FIX)
    assert backend.call_count == 0
    for raw in (True, "nonsense", None, "inf", -1):
        assert retry.decode_retry_seconds(raw) is None
    for message in ('429: {"metadata":{"headers":{"Other":"5","Retry-After":-1}}}',
                    '429: {"metadata":{"headers":"nope"}}', '429: {"metadata":{"headers":{"Retry-After":"10"}'):
        assert retry.parse_message_retry_hint(message) is None
    assert retry.parse_message_retry_hint('{"metadata":{"headers":{"retry-after":"3"}}} retry-after: 9') == 3.0
    assert retry.parse_message_retry_hint("slow down; Retry-After: 2.5") == 2.5
    # The real sampler is full jitter within the cap, and a nonpositive cap never sleeps.
    assert (retry.sample_retry_delay(0.0), 0.0 <= retry.sample_retry_delay(1.0) <= 1.0) == (0.0, True)
    # A fitting hint is the floor of the capped exponential jitter, never the whole wait: the provider's 1 s keeps
    # backing off. A hint above the cap is waited in full, and a hostile sample is clamped to the cap.
    for sample, delays in ((0.0, [30.0, 1.0, None, 0.0]), (1e9, [30.0, 4.0, None, 4.0])):
        with patch.object(retry, "sample_retry_delay", return_value=sample):
            assert [retry.plan_retry_delay(RetryPolicy(3, 1.0, 4.0), attempt=5, deadline_remaining_s=left, hint=hint)
                    for left, hint in ((None, 30.0), (5.0, 1.0), (5.0, 6.0), (None, None))] == delays
    # The wait-credit allowance is finite nonnegative seconds; unset or malformed leaves the credit uncapped.
    assert [retry.retry_policy_from_environment(env, backend="pi").wait_credit_s for env in (
        {}, *({"DAYDREAM_RETRY_WAIT_CREDIT_S": raw} for raw in ("90", "0", "-1", "inf", "soon")))] == [
        None, 90.0, 0.0, None, None, None]
    with pytest.raises(ValueError, match="wait credit"):
        RetryPolicy(1, 1.0, 4.0, wait_credit_s=-1.0)


async def test_every_retryable_failure_keeps_its_ladder_and_backoff_evidence_is_bounded(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path,
) -> None:
    """Consecutive failures never refuse a retry; planned waits are bounded evidence/span events, never timestamps."""
    fake_clock = FakeClock(monotonic_value=1_000.0).install(monkeypatch)
    observed_clock: set[float] = set()
    monotonic = fake_clock.monotonic

    def recording_monotonic() -> float:
        value = monotonic()
        observed_clock.add(value)
        return value

    monkeypatch.setattr(clock, "monotonic", recording_monotonic)
    patch_retry_sleep(monkeypatch, fake_clock)
    monkeypatch.setattr(retry, "sample_retry_delay", lambda cap: cap)
    recorder = make_recorder(tmp_path)
    exporter = InMemorySpanExporter()
    failing = ScriptedBackend(events=[_RetryableError("transient")], model="mock-model",
                              retry_policy=RetryPolicy(attempts=4, base_delay_s=1.0, max_delay_s=4.0))
    budget = BudgetLedger("fix")
    async with trace_run(ObservabilityConfig(destinations=("memory",)), {"memory": lambda _: exporter},
                         flow="review") as run:
        async with recorder:
            with pytest.raises(_RetryableError):
                await run_agent(failing, tmp_path, "go", phase=DaydreamPhase.FIX, budget=budget)
        run.finish(1)
    assert budget.stopped is not None
    assert (failing.call_count, budget.stopped.attempts, budget.stopped.retry_suppressed) == (5, 5, None)
    assert {1_000.0, 1_001.0, 1_003.0, 1_007.0, 1_011.0} <= observed_clock
    backoffs = [event["metadata"] for event in read_trajectory(recorder.path)["extra"]["phase_events"]
                if event["event"] == "retry_backoff"]
    assert backoffs == [{"delay_s": delay, "attempt": attempt, "failure_class": "SERVER_ERROR"}
                        for delay, attempt in ((1.0, 1), (2.0, 2), (4.0, 3), (4.0, 4))]
    backoff_spans = [dict(event.attributes or {}) for span in exporter.get_finished_spans() for event in span.events
                     if event.name == "daydream.retry.backoff"]
    assert backoff_spans == [{f"daydream.retry.{key}": value for key, value in meta.items()} for meta in backoffs]
    encoded = json.dumps([backoffs, backoff_spans])
    assert all(str(value) not in encoded for value in observed_clock)


async def test_backoff_waits_are_credited_to_the_ledger_tree_once_and_within_the_allowance(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path,
) -> None:
    """A backoff is not the review running: its wait moves every deadline of the ledger tree out.

    Overlapping waits count once, so a sibling that waits inside a longer wait loses nothing and the tree gains
    the union, never the sum. A policy allowance caps the total, and zero credits nothing.
    """
    fake_clock = FakeClock(monotonic_value=1_000.0).install(monkeypatch)
    slept = patch_retry_sleep(monkeypatch, fake_clock)
    monkeypatch.setattr(retry, "sample_retry_delay", lambda cap: cap)
    left: dict[float | None, float | None] = {}
    notices: list[str] = []
    for allowance in (None, 5.0, 0.0):
        root = BudgetLedger("committed", deadline=fake_clock.monotonic_value + 20.0)
        sibling = root.carve("committed:challenge")
        backend = ScriptedBackend(model="mock-model", retry_policy=RetryPolicy(2, 4.0, 4.0, allowance), script=[
            [_RetryableError("429 retry-after: 1")], [_RetryableError("429 retry-after: 4")],
            [TextEvent("ok"), ResultEvent(None, None)]])
        outcome = await run_agent(backend, tmp_path, "go", phase=DaydreamPhase.FIX, budget=root.carve("local"),
                                  progress_callback=lambda text: notices.append(text.plain))
        assert outcome.output == "ok"
        left[allowance] = sibling.remaining_s()
    # Two 4 s waits pass each time, the first above the provider's 1 s hint and so not reported as its wait:
    # uncapped, a sibling keeps its whole 20 s; 5 s of allowance returns 5 s.
    assert (slept, left) == ([4.0] * 6, {None: 20.0, 5.0: 17.0, 0.0: 12.0})
    assert ["server-advertised" in notice for notice in notices if "retrying" in notice] == [False, True] * 3
    root = BudgetLedger("committed", deadline=fake_clock.monotonic_value + 20.0)
    long_wait, short_wait = root.carve("committed:local"), root.carve("committed:local")
    with long_wait.wait_credit.wait(clock.monotonic, None):
        fake_clock.advance(90.0)
        with short_wait.wait_credit.wait(clock.monotonic, None):
            fake_clock.advance(5.0)
        regained = short_wait.remaining_s()  # the shorter wait ends first and already has everything waited so far
        fake_clock.advance(5.0)
    # A deadline set afterwards is not moved by the 100 s already credited, only by later waits within the allowance.
    later = root.carve("committed:challenge", deadline=fake_clock.monotonic_value + 10.0)
    assert (regained, root.remaining_s(), long_wait.remaining_s(), later.remaining_s()) == (20.0, 20.0, 20.0, 10.0)
    with later.wait_credit.wait(clock.monotonic, 103.0):
        fake_clock.advance(10.0)
    assert (root.remaining_s(), later.remaining_s()) == (13.0, 3.0)
    # Retry backoff keys on pre_call across all combinations with stage.
    for stall, expected_waits in (
        (StreamStalledError("pi", 7.0, stage="launch_first_line", pre_call=True), []),
        (StreamStalledError("pi", 7.0, stage=None, pre_call=True), []),
        (StreamStalledError("pi", 7.0, stage="launch_first_line", pre_call=False), [4.0]),
    ):
        waits: list[float] = []
        monkeypatch.setattr("daydream.agent_attempt.anyio.sleep", lambda d, _w=waits: _sleep_record(_w, d))
        stalled_backend = ScriptedBackend(
            model="mock-model", retry_policy=RetryPolicy(1, 4.0, 4.0),
            script=[[stall], [TextEvent("ok"), ResultEvent(None, None)]])
        result = await run_agent(stalled_backend, tmp_path, "go", phase=DaydreamPhase.FIX)
        assert (result.output, waits) == ("ok", expected_waits)


async def _sleep_record(waits: list[float], delay: float) -> None:
    waits.append(delay)


@pytest.mark.parametrize("broken", ["recorder", "trace"])
@pytest.mark.parametrize("outcome", ["recovers", "re_raises"])
async def test_retry_backoff_recording_failure_never_interrupts_recovery(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, broken: str, outcome: str,
) -> None:
    """A raising evidence or trace callback cannot replace retry recovery or its eventual outcome."""
    fake_clock = FakeClock(monotonic_value=1_000.0).install(monkeypatch)
    patch_retry_sleep(monkeypatch, fake_clock)
    recorder = make_recorder(tmp_path)

    calls: list[str] = []
    healthy_calls: list[str] = []

    def broken_record(*args: object, **_kwargs: object) -> None:
        calls.append(str(args[1 if broken == "recorder" else 0]))
        raise RuntimeError("journal I/O failed")

    def healthy_record(*args: object, **_kwargs: object) -> None:
        healthy_calls.append(str(args[0]))

    token = TRACE_EVENT.set(healthy_record if broken == "recorder" else broken_record)
    if broken == "recorder":
        monkeypatch.setattr(recorder, "emit_phase_event", broken_record)
    script: list[list[AgentEvent | BaseException]] = (
        [[_RetryableError("transient")]] if outcome == "re_raises" else
        [[_RetryableError("transient")], [TextEvent("ok"), ResultEvent(None, None)]])
    backend = ScriptedBackend(script=script, model="mock-model", retry_policy=RetryPolicy(1, 0.0, 0.0))
    try:
        async with recorder:
            if outcome == "recovers":
                result = await run_agent(backend, tmp_path, "go", phase=DaydreamPhase.FIX)
                assert (result.output, backend.call_count) == ("ok", 2)
            else:
                with pytest.raises(_RetryableError, match="transient"):
                    await run_agent(backend, tmp_path, "go", phase=DaydreamPhase.FIX)
                assert backend.call_count == 2
    finally:
        TRACE_EVENT.reset(token)
    assert calls.count("retry_backoff" if broken == "recorder" else "daydream.retry.backoff") == 1
    if broken == "recorder":
        assert healthy_calls.count("daydream.retry.backoff") == 1
    else:
        assert len([event for event in recorder.phase_event_summaries()
                    if event.get("event") == "retry_backoff"]) == 1


class _TimedHangStdout:
    def __init__(self, fake_clock: FakeClock) -> None:
        self._fake_clock, self.reads = fake_clock, 0

    async def readline(self) -> bytes:
        self.reads += 1
        if self.reads == 1:
            return b'{"type":"session","sessionId":"pi_stall_1"}\n'
        if self.reads == 2:
            self._fake_clock.advance(5.0)
            return b'{"type":"agent_start"}\n'
        await asyncio.Event().wait()
        return b""


async def _assert_first_error_cases(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, fake_clock: FakeClock) -> None:
    patch_retry_sleep(monkeypatch, fake_clock)
    cases: list[tuple[list[BaseException], ReasonCode, str, int | None]] = [
        ([PiError("503", category="SERVER_ERROR", status=503, retryable=True),
          StreamStalledError("pi", 7.0)], ReasonCode.BACKEND_FAILURE, "PiError", 503),
        ([StreamStalledError("pi", 180.0),
          BudgetExhausted("deadline")], ReasonCode.HOST_WALL_BUDGET_EXHAUSTION, "StreamStalledError", None),
        ([PiError("503", category="SERVER_ERROR", status=503, retryable=True),
          PiError("403", category="AUTH_CONFIG", status=403, retryable=False)],
         ReasonCode.AUTHENTICATION_FAILURE, "PiError", 403),
        ([PiError("503", category="SERVER_ERROR", status=503, retryable=True),
          UnsubmittedTurn("prose")], ReasonCode.MISSING_OUTPUT, "PiError", 503),
        ([PiError("503", category="SERVER_ERROR", status=503, retryable=True),
          HostToolCallBudgetExceeded("spent", preacceptance=False)],
         ReasonCode.HOST_TOOL_BUDGET_EXHAUSTION, "PiError", 503),
    ]
    for errors, expected_code, expected_type, expected_status in cases:
        script: list[list[AgentEvent | BaseException]] = [[err] for err in errors]
        backend = ScriptedBackend(script=script, model="mock-model", retry_policy=RetryPolicy(1, 0.0, 0.0))
        ledger = BudgetLedger("review", wall_s=400.0)
        if isinstance(errors[-1], BudgetExhausted):
            outcome = await run_agent(backend, tmp_path, "go", phase=DaydreamPhase.REVIEW, budget=ledger)
            assert stop_of(outcome) is not None
        else:
            with pytest.raises(type(errors[-1])):
                await run_agent(backend, tmp_path, "go", phase=DaydreamPhase.REVIEW, budget=ledger)
        stop = ledger.stopped
        assert stop is not None
        assert stop.error is not None
        assert (stop.code, stop.error["type"], stop.error["status"]) == (
            expected_code, expected_type, expected_status)


async def test_stalled_pi_stream_retries_within_idle_window_and_reports_first_error(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path,
) -> None:
    """Pi retries a hung stream inside the 180s idle window, records max_stdout_gap_s, and keeps the first error."""
    fake_clock = FakeClock(monotonic_value=1_000.0).install(monkeypatch)
    monkeypatch.setenv("PI_CODING_AGENT_DIR", str(tmp_path / "settings"))
    env = {k: v for k, v in os.environ.items() if k != "DAYDREAM_STREAM_IDLE_TIMEOUT_S"}
    backend = PiBackend(model="glm-5.2", execution_input=replace(
        BackendExecutionInput.from_environment(env, backend="pi"), retry_policy=RetryPolicy(2, 0.0, 0.0)))
    seen_timeouts: list[float] = []
    orig_timeout = asyncio.timeout
    hanging = _TimedHangStdout(fake_clock)
    spawns = 0

    def _timeout(delay: float | None) -> asyncio.Timeout:
        if delay is not None and delay >= 180.0 and spawns == 1 and hanging.reads == 2:
            seen_timeouts.append(delay)
            fake_clock.advance(delay)
            return orig_timeout(0.0)
        return orig_timeout(delay)

    async def _spawn(*_args: object, **_kwargs: object) -> MagicMock:
        nonlocal spawns
        spawns += 1
        if spawns == 1:
            proc = MagicMock(stdout=hanging, stderr=ImmediateStdout([]), returncode=0)
            proc.wait = AsyncMock(return_value=0)
            return proc
        return make_mock_process_from_fixture("simple_text.jsonl", PI_FIXTURES)

    monkeypatch.setattr("daydream.backends.driver.asyncio.timeout", _timeout)
    monkeypatch.setattr("daydream.backends.driver.asyncio.create_subprocess_exec", _spawn)
    recorder = make_recorder(tmp_path)
    async with recorder:
        outcome = await run_agent(cast("Backend", backend), tmp_path, "go", phase=DaydreamPhase.REVIEW,
                                  budget=BudgetLedger("review", wall_s=400.0))
    lifecycle = recorder.invocation_summaries()[0]["backend_lifecycle"]
    assert isinstance(lifecycle, dict)
    assert seen_timeouts[-1] == pytest.approx(180.0, abs=0.5)
    assert (stop_of(outcome), bool(outcome.output), spawns, lifecycle["max_stdout_gap_s"]) == (
        None, True, 2, 180.0)
    await _assert_first_error_cases(tmp_path, monkeypatch, fake_clock)
