"""Agent retry/backoff behavior, retry hints and settings validation."""

import json
import os
from dataclasses import replace
from typing import TYPE_CHECKING, cast
from unittest.mock import patch

import pytest

from daydream import retry, run_context as rc
from daydream.agent import run_agent
from daydream.backends import AgentEvent, Backend, BackendExecutionInput, ResultEvent, TextEvent
from daydream.backends.pi import PiBackend, PiError
from daydream.evidence.lifecycle import TRACE_EVENT
from daydream.evidence.models import DaydreamPhase
from daydream.observability.spans import trace_run
from daydream.retry import RetryPolicy
from daydream.review_budget import BudgetLedger, ReasonCode, StopRecord
from tests.harness.backend import ScriptedBackend
from tests.harness.fake_cli_process import make_mock_process
from tests.harness.fake_clock import FakeClock, patch_retry_sleep
from tests.harness.observability_helpers import MEMORY, memory, memory_kind
from tests.harness.trajectory import make_recorder

if TYPE_CHECKING:
    from pathlib import Path
    from unittest.mock import MagicMock
_ERROR_MESSAGE = ('429: {"message":"Temporary admission failure","code":429,'
                  '"metadata":{"headers":{"Retry-After":"-5"," RETRY-AFTER ":10.5}}} retry-after: 99')
_ERROR_LINES = (
    '{"type":"session","sessionId":"pi_ses_429"}', '{"type":"agent_start"}', '{"type":"turn_start"}',
    '{"type":"daydream_provider_response","status":429,"headers":{"retry-after":"12"}}',
    json.dumps({"type": "turn_end", "message": {"role": "assistant", "content": [], "stopReason": "error",
                                                "errorMessage": _ERROR_MESSAGE}}),
)
class _RetryableError(RuntimeError):
    retryable = True
async def test_run_agent_stops_on_a_server_hint_longer_than_the_deadline(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path,
) -> None:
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
    exporter, registry = memory()
    async with trace_run(MEMORY, registry, flow="review") as run:
        with pytest.raises(PiError) as failure:
            await run_agent(cast("Backend", backend), tmp_path, "p", phase=DaydreamPhase.FIX, budget=ledger,
                            progress_callback=lambda text: notices.append(text.plain.strip()))
        run.finish(1)
    (agent_span,) = memory_kind(exporter, "agent")
    assert ledger.stopped == StopRecord(
        code=ReasonCode.HOST_WALL_BUDGET_EXHAUSTION, owner="fix", bound="fix", limit=5.0, spent=0.0, attempts=1,
        error={"type": "PiError", "failure_class": "RATE_LIMIT", "category": "RATE_LIMIT", "status": 429,
               "retryable": True}, progress={"idle_s": 0.0, "active_tools": 0},
        returncode=0, stdout_eof=False, lines=5, elapsed_s=0.0)
    assert {k: v for k, v in (agent_span.attributes or {}).items()
            if k.startswith("daydream.stop.")} == ledger.stopped.attributes()
    assert (len(spawned), failure.value.status, failure.value.retry_after, failure.value.category,
            slept, [n for n in notices if n.startswith("[retry]")]) == (1, 429, 12.0, "RATE_LIMIT", [], [])
async def test_retry_settings_and_hints_refuse_invalid_evidence(tmp_path: Path) -> None:
    backend = ScriptedBackend(events=[_RetryableError("503")], retry_attempts=3, retry_base_delay_s=120.0,
                              retry_max_delay_s=2.0)
    with pytest.raises(ValueError, match="retry_base_delay_s"):
        await run_agent(backend, tmp_path, "go", phase=DaydreamPhase.FIX)
    assert backend.call_count == 0
    assert all(retry.decode_retry_seconds(raw) is None for raw in (True, "nonsense", None, "inf", -1))
    for message in ('429: {"metadata":{"headers":{"Other":"5","Retry-After":-1}}}',
                    '429: {"metadata":{"headers":"nope"}}', '429: {"metadata":{"headers":{"Retry-After":"10"}'):
        assert retry.parse_message_retry_hint(message) is None
    assert retry.parse_message_retry_hint('{"metadata":{"headers":{"retry-after":"3"}}} retry-after: 9') == 3.0
    assert retry.parse_message_retry_hint("slow down; Retry-After: 2.5") == 2.5
    assert (retry.sample_retry_delay(0.0), 0.0 <= retry.sample_retry_delay(1.0) <= 1.0) == (0.0, True)
    with patch.object(retry, "sample_retry_delay", return_value=1e9):
        assert [retry.plan_retry_delay(RetryPolicy(3, 1.0, 4.0), attempt=5, deadline_remaining_s=left, hint=hint)
                for left, hint in ((None, 30.0), (5.0, 0.0), (5.0, 6.0), (None, None))] == [30.0, 0.0, None, 4.0]
@pytest.mark.parametrize("broken", ["recorder", "trace"])
@pytest.mark.parametrize("outcome", ["recovers", "re_raises"])
async def test_retry_backoff_recording_failure_never_interrupts_recovery(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, broken: str, outcome: str,
) -> None:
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
        assert [e.get("event") for e in recorder.phase_event_summaries()].count("retry_backoff") == 1


def test_outage_circuit_probe_and_unobserved_success() -> None:
    circuit = retry.OutageCircuit(failure_threshold=1, probe_interval_s=5.0)
    assert circuit.record_failure(0.0) is True
    assert circuit.admit_retry(5.0) == (True, retry.HalfOpen())
    assert circuit.admit_retry(5.0)[0] is False
    circuit.record_failure(6.0)
    circuit.record_success()
    assert circuit.state() == retry.Closed()


async def test_run_context_observes_circuit_to_recorder_and_trace(tmp_path: Path) -> None:
    recorder, seen = make_recorder(tmp_path), list[tuple[str, dict[str, object]]]()
    token = TRACE_EVENT.set(lambda name, attrs: seen.append((name, dict(attrs))))
    try:
        async with recorder:
            with rc.bind_attempt_phase(DaydreamPhase.FIX):
                rc.RunContext(rc.InteractionPolicy())._observe_circuit(  # noqa: SLF001
                    retry.CircuitEvent("opened", failures=2))
    finally:
        TRACE_EVENT.reset(token)
    assert ([e["event"] for e in recorder.phase_event_summaries()][-1],
            seen[-1][0], seen[-1][1]["daydream.outage_circuit.transition"]) == (
        "outage_circuit", "daydream.outage_circuit", "opened")
