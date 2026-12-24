"""Agent retry/backoff behavior, retry hints and settings validation."""
from __future__ import annotations

import json
import os
import threading
from contextvars import ContextVar
from dataclasses import replace
from typing import TYPE_CHECKING, cast
from unittest.mock import patch

import pytest
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

from daydream import clock, config, retry
from daydream.agent import run_agent
from daydream.backends import AgentEvent, Backend, BackendExecutionInput, ResultEvent, TextEvent
from daydream.backends.pi import PiBackend, PiError
from daydream.evidence.lifecycle import TRACE_EVENT
from daydream.evidence.models import DaydreamPhase
from daydream.observability.config import ObservabilityConfig
from daydream.observability.spans import trace_run
from daydream.retry import RetryPolicy
from daydream.review_budget import BudgetLedger, ReasonCode, StopRecord
from daydream.run_context import InteractionPolicy, RunContext, bind_run_context
from tests.harness.backend import ScriptedBackend
from tests.harness.fake_cli_process import make_mock_process
from tests.harness.fake_clock import FakeClock, patch_retry_sleep
from tests.harness.trajectory import make_recorder, read_trajectory

if TYPE_CHECKING:
    from collections.abc import Callable, Mapping, Sequence
    from pathlib import Path
    from unittest.mock import MagicMock

    from daydream.evidence.recorder import EvidenceRecorder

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


_CIRCUIT_SHAPES = {"opened": {"transition", "failures"}, "probe": {"transition"},
                   "closed": {"transition"}, "suppressed": {"transition", "state"}}


def _record_with_marker(marker: ContextVar[str], value: str, action: Callable[[], object]) -> None:
    token = marker.set(value)
    try:
        action()
    finally:
        marker.reset(token)


def _assert_bounded_retry_telemetry(
    recorder: EvidenceRecorder, exporter: InMemorySpanExporter, observed_clock: set[float],
    expected_circuit_phases: Sequence[str] = ("fix", "fix", "challenge", "challenge", "challenge", "fix"),
) -> None:
    """Retry and circuit evidence carry only their documented keys and phases and no observed clock value."""
    events = read_trajectory(recorder.path)["extra"]["phase_events"]
    backoffs = [event["metadata"] for event in events if event["event"] == "retry_backoff"]
    assert [(meta["delay_s"], meta["attempt"], meta["failure_class"]) for meta in backoffs] == [
        (1.0, 1, "SERVER_ERROR"), (2.0, 2, "SERVER_ERROR"), (4.0, 3, "SERVER_ERROR"), (1.0, 1, "SERVER_ERROR")]
    assert all(set(meta) == {"delay_s", "attempt", "failure_class"} for meta in backoffs)
    circuit_records = [event for event in events if event["event"] == "outage_circuit"]
    circuit_events = [event["metadata"] for event in circuit_records]
    transitions = ["opened", "suppressed", "probe", "suppressed", "opened", "closed"]
    assert [meta["transition"] for meta in circuit_events] == transitions
    assert [event["phase"] for event in circuit_records] == list(expected_circuit_phases)
    assert all(set(meta) == _CIRCUIT_SHAPES[meta["transition"]] for meta in circuit_events)
    span_events = [(event.name, dict(event.attributes or {})) for span in exporter.get_finished_spans()
                   for event in span.events]
    circuit_spans = [attrs for name, attrs in span_events if name == "daydream.outage_circuit"]
    assert [attrs["daydream.outage_circuit.transition"] for attrs in circuit_spans] == transitions
    assert all(set(attrs) == {f"daydream.outage_circuit.{key}"
                              for key in _CIRCUIT_SHAPES[str(attrs["daydream.outage_circuit.transition"])]}
               for attrs in circuit_spans)
    backoff_spans = [attrs for name, attrs in span_events if name == "daydream.retry.backoff"]
    assert [(attrs["daydream.retry.delay_s"], attrs["daydream.retry.attempt"], attrs["daydream.retry.failure_class"])
            for attrs in backoff_spans] == [
        (meta["delay_s"], meta["attempt"], meta["failure_class"]) for meta in backoffs]
    assert all(set(attrs) == {"daydream.retry.delay_s", "daydream.retry.attempt", "daydream.retry.failure_class"}
               for attrs in backoff_spans)
    encoded = json.dumps([circuit_events, backoffs, circuit_spans, backoff_spans])
    assert "opened_at" not in encoded
    assert all(str(value) not in encoded for value in observed_clock)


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


def test_outage_circuit_observer_reports_bounded_transitions() -> None:
    """Transitions are bounded events with no timestamp; observer failures never change circuit decisions."""
    events: list[retry.CircuitEvent] = []
    circuit = retry.OutageCircuit(failure_threshold=2, probe_interval_s=5.0, observer=events.append)
    assert (circuit.record_failure(10.0), events) == (False, [])
    assert circuit.record_failure(20.0) is True
    assert [event.metadata() for event in events] == [
        {"transition": "opened", "failures": 2}]
    assert circuit.admit_retry(21.0) == (False, retry.Open(20.0))
    assert circuit.admit_retry(25.0)[0] is True
    assert isinstance(circuit.state(), retry.HalfOpen)
    assert circuit.admit_retry(26.0)[0] is False
    assert circuit.record_failure(27.0) is True  # a failed half-open probe reopens the circuit
    circuit.record_success()
    circuit.record_success()  # steady-state closed success emits nothing
    assert [event.metadata() for event in events] == [
        {"transition": "opened", "failures": 2},
        {"transition": "suppressed", "state": "open"},
        {"transition": "probe"},
        {"transition": "suppressed", "state": "half_open"},
        {"transition": "opened", "failures": 2},
        {"transition": "closed"},
    ]

    reset_events: list[retry.CircuitEvent] = []
    reset = retry.OutageCircuit(failure_threshold=2, probe_interval_s=5.0, observer=reset_events.append)
    assert reset.record_failure(0.0) is False
    reset.record_success()  # resets consecutive failures within Closed without emitting a transition
    assert (reset_events, reset.record_failure(1.0), reset.state()) == ([], False, retry.Closed(1))

    def broken(_event: retry.CircuitEvent) -> None:
        raise RuntimeError("observer failure")

    resilient = retry.OutageCircuit(failure_threshold=1, probe_interval_s=0.0, observer=broken)
    assert resilient.record_failure(0.0) is True
    assert isinstance(resilient.state(), retry.Open)

    observed_states: list[tuple[str, retry.CircuitState]] = []
    reentrant = retry.OutageCircuit(
        failure_threshold=1, probe_interval_s=0.0,
        observer=lambda event: observed_states.append((event.transition, reentrant.state())))
    assert reentrant.record_failure(0.0) is True
    assert reentrant.admit_retry(0.0)[0] is True
    reentrant.record_success()
    assert observed_states == [
        ("opened", retry.Open(0.0)), ("probe", retry.HalfOpen()), ("closed", retry.Closed())]

    reentrant_trace: list[str] = []
    mutating: retry.OutageCircuit

    def mutating_observer(event: retry.CircuitEvent) -> None:
        reentrant_trace.append(f"{event.transition}:enter")
        if event.transition == "opened":
            mutating.record_success()
        reentrant_trace.append(f"{event.transition}:exit")

    mutating = retry.OutageCircuit(failure_threshold=1, probe_interval_s=5.0, observer=mutating_observer)
    assert mutating.record_failure(0.0) is True
    assert (mutating.state(), reentrant_trace) == (
        retry.Closed(), ["opened:enter", "opened:exit", "closed:enter", "closed:exit"])


def test_outage_circuit_observer_runs_without_holding_the_state_lock() -> None:
    """A concurrent reader observes committed state while the observer callback is blocked."""
    reader_states: list[retry.CircuitState] = []
    observer_entered, reader_done = threading.Event(), threading.Event()
    observer_released: list[tuple[str, bool]] = []
    circuit: retry.OutageCircuit

    def observer(event: retry.CircuitEvent) -> None:
        observer_entered.set()
        observer_released.append((event.transition, reader_done.wait(timeout=5.0)))

    def read_state() -> None:
        if observer_entered.wait(timeout=5.0):
            reader_states.append(circuit.state())
            reader_done.set()

    circuit = retry.OutageCircuit(failure_threshold=1, probe_interval_s=5.0, observer=observer)
    reader = threading.Thread(target=read_state, daemon=True)
    reader.start()
    try:
        assert circuit.record_failure(10.0) is True
    finally:
        reader_done.set()
        reader.join(timeout=5.0)
    assert (reader.is_alive(), observer_released, reader_states) == (
        False, [("opened", True)], [retry.Open(10.0)])


def test_outage_circuit_concurrent_transitions_preserve_event_order() -> None:
    """State updates never wait on observers, and queued transitions run serially in state order."""
    trace: list[str] = []
    first_entered, release_first, second_returned = threading.Event(), threading.Event(), threading.Event()
    active = max_active = 0
    circuit: retry.OutageCircuit

    def observer(event: retry.CircuitEvent) -> None:
        nonlocal active, max_active
        active += 1
        max_active = max(max_active, active)
        trace.append(f"{event.transition}:enter")
        if event.transition == "opened":
            first_entered.set()
            if not release_first.wait(timeout=5.0):
                trace.append("timeout")
        trace.append(f"{event.transition}:exit")
        active -= 1

    def close_circuit() -> None:
        circuit.record_success()
        second_returned.set()

    circuit = retry.OutageCircuit(failure_threshold=1, probe_interval_s=5.0, observer=observer)
    first = threading.Thread(target=circuit.record_failure, args=(10.0,), daemon=True)
    first.start()
    assert first_entered.wait(timeout=5.0)
    second = threading.Thread(target=close_circuit, daemon=True)
    second.start()
    try:
        assert second_returned.wait(timeout=5.0)
        assert trace == ["opened:enter"]
        assert circuit.state() == retry.Closed()
    finally:
        release_first.set()
        first.join(timeout=5.0)
        second.join(timeout=5.0)
    assert (first.is_alive(), second.is_alive()) == (False, False)
    assert trace == ["opened:enter", "opened:exit", "closed:enter", "closed:exit"]
    assert max_active == 1


def test_outage_circuit_queued_events_observe_their_recording_context() -> None:
    """Queued transitions run in the recording caller's ContextVars, not the draining thread's."""
    marker: ContextVar[str] = ContextVar("outage_circuit_test_marker", default="unset")
    observed: list[tuple[str, str]] = []
    first_entered, release_first, second_queued = threading.Event(), threading.Event(), threading.Event()
    circuit: retry.OutageCircuit

    def observer(event: retry.CircuitEvent) -> None:
        first_entered.set()
        release_first.wait(timeout=5.0)
        observed.append((event.transition, marker.get()))

    def close_circuit() -> None:
        if not first_entered.wait(timeout=5.0):
            return
        _record_with_marker(marker, "second", circuit.record_success)
        second_queued.set()

    circuit = retry.OutageCircuit(failure_threshold=1, probe_interval_s=5.0, observer=observer)
    first = threading.Thread(
        target=_record_with_marker, args=(marker, "first", lambda: circuit.record_failure(10.0)), daemon=True)
    second = threading.Thread(target=close_circuit, daemon=True)
    first.start()
    second.start()
    try:
        assert first_entered.wait(timeout=5.0)
        assert second_queued.wait(timeout=5.0)
    finally:
        release_first.set()
        first.join(timeout=5.0)
        second.join(timeout=5.0)
    assert (first.is_alive(), second.is_alive()) == (False, False)
    assert observed == [("opened", "first"), ("closed", "second")]


async def test_retry_backoff_and_outage_circuit_evidence_and_span_events(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path,
) -> None:
    """Circuit transitions and planned waits are bounded evidence/span events, never raw timestamps."""
    fake_clock = FakeClock(monotonic_value=1_000.0).install(monkeypatch)
    observed_clock: list[float] = []
    monotonic = fake_clock.monotonic

    def recording_monotonic() -> float:
        value = monotonic()
        observed_clock.append(value)
        return value

    monkeypatch.setattr(clock, "monotonic", recording_monotonic)
    patch_retry_sleep(monkeypatch, fake_clock)
    monkeypatch.setattr(retry, "sample_retry_delay", lambda cap: cap)
    run_context = RunContext(InteractionPolicy(interactive=False))
    recorder = make_recorder(tmp_path)
    exporter = InMemorySpanExporter()
    policy = RetryPolicy(attempts=4, base_delay_s=1.0, max_delay_s=4.0)
    failing = ScriptedBackend(events=[_RetryableError("transient")], model="mock-model", retry_policy=policy)
    success = ScriptedBackend(events=[TextEvent("ok"), ResultEvent(None, None)], model="mock-model")
    first_budget = BudgetLedger("fix")
    async with trace_run(ObservabilityConfig(destinations=("memory",)), {"memory": lambda _: exporter},
                         flow="review") as run:
        async with recorder:
            with bind_run_context(run_context):
                with pytest.raises(_RetryableError):
                    await run_agent(failing, tmp_path, "go", phase=DaydreamPhase.FIX, budget=first_budget)
                assert first_budget.stopped is not None
                assert first_budget.stopped.retry_suppressed == "outage_circuit"
                assert isinstance(run_context.outage_circuit.state(), retry.Open)
                fake_clock.advance(30.0)
                with pytest.raises(_RetryableError):
                    await run_agent(failing, tmp_path, "go", phase=DaydreamPhase.CHALLENGE,
                                    budget=BudgetLedger("challenge"))
                outcome = await run_agent(success, tmp_path, "go", phase=DaydreamPhase.FIX, budget=BudgetLedger("fix"))
                assert outcome.output == "ok"
        run.finish(1)
    observed = set(observed_clock)
    assert {1_000.0, 1_001.0, 1_003.0, 1_007.0, 1_037.0, 1_038.0} <= observed
    _assert_bounded_retry_telemetry(recorder, exporter, observed)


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


@pytest.mark.parametrize("broken", ["recorder", "trace"])
async def test_outage_circuit_observation_isolates_recorder_and_trace_failures(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, broken: str,
) -> None:
    """A failing recorder or trace callback never suppresses the other circuit observer."""
    recorder = make_recorder(tmp_path)
    run_context = RunContext(InteractionPolicy(interactive=False))
    trace_events: list[tuple[str, dict[str, object]]] = []

    def broken_record(*_args: object, **_kwargs: object) -> None:
        raise RuntimeError("observation sink failed")

    def healthy_trace(name: str, attrs: Mapping[str, object]) -> None:
        trace_events.append((name, dict(attrs)))

    token = TRACE_EVENT.set(healthy_trace if broken == "recorder" else broken_record)
    if broken == "recorder":
        monkeypatch.setattr(recorder, "emit_phase_event", broken_record)
    try:
        async with recorder:
            threshold = config.RETRY_CIRCUIT_FAILURE_THRESHOLD
            assert not any(run_context.outage_circuit.record_failure(float(now))
                           for now in range(threshold - 1))
            assert run_context.outage_circuit.record_failure(float(threshold)) is True
    finally:
        TRACE_EVENT.reset(token)
    expected = {"transition": "opened", "failures": config.RETRY_CIRCUIT_FAILURE_THRESHOLD}
    circuit_events = [event for event in recorder.phase_event_summaries()
                      if event.get("event") == "outage_circuit"]
    if broken == "recorder":
        assert trace_events == [("daydream.outage_circuit", {
            f"daydream.outage_circuit.{key}": value for key, value in expected.items()})]
        assert circuit_events == []
    else:
        assert trace_events == []
        assert [event["metadata"] for event in circuit_events] == [expected]
        assert [event["phase"] for event in circuit_events] == [DaydreamPhase.REVIEW.value]
