"""Agent retry/backoff behavior, retry hints and settings validation."""
from __future__ import annotations

import json
import os
from dataclasses import replace
from typing import TYPE_CHECKING, cast

import pytest
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

from daydream import retry
from daydream.agent import run_agent
from daydream.backends import Backend, BackendExecutionInput
from daydream.backends.pi import PiBackend, PiError
from daydream.evidence.models import DaydreamPhase
from daydream.observability.config import ObservabilityConfig
from daydream.observability.spans import trace_run
from daydream.retry import RetryPolicy
from daydream.review_budget import BudgetLedger, ReasonCode, StopRecord
from daydream.run_context import InteractionPolicy, RunContext, bind_run_context
from tests.harness.backend import ScriptedBackend
from tests.harness.fake_cli_process import make_mock_process
from tests.harness.fake_clock import FakeClock, patch_retry_sleep
from tests.harness.specs import capture_agent_console

if TYPE_CHECKING:
    from collections.abc import Callable
    from pathlib import Path
    from unittest.mock import MagicMock

# The sanitized provider 429, replayed through the real Pi transport by the hint proof below.
_ERROR_MESSAGE = ('429: {"message":"Temporary admission failure","code":429,'
                  '"metadata":{"headers":{"Retry-After":"-5"," RETRY-AFTER ":10.5}}} retry-after: 99')
_ERROR_LINES = (
    '{"type":"session","sessionId":"pi_ses_429"}', '{"type":"agent_start"}', '{"type":"turn_start"}',
    # The provider response Pi observed: its status and Retry-After become the error's fields.
    '{"type":"daydream_provider_response","status":429,"headers":{"retry-after":"12"}}',
    json.dumps({"type": "turn_end", "message": {"role": "assistant", "content": [], "stopReason": "error",
                                                "errorMessage": _ERROR_MESSAGE}}),
)


class _HintError(RuntimeError):
    """A retryable transport failure that can carry a server-provided hint."""

    retryable = True

    def __init__(self, message: str, retry_after: object = None) -> None:
        super().__init__(message)
        self.retry_after = retry_after


class _HostileHint(_HintError):
    def __str__(self) -> str:
        raise RuntimeError("no string for you")


@pytest.mark.parametrize(("error", "sampler", "expected"), [
    # A hostile message and an oversized jitter sample still reach one capped retry.
    pytest.param(_HostileHint("503 Service Unavailable"), lambda cap: cap * 10, 30.0, id="hostile-sample"),
    # An explicit zero server wait takes precedence over the nonzero jitter cap.
    pytest.param(_HintError("503", retry_after=0.0), lambda cap: cap, 0.0, id="zero-hint"),
    # A hint above the jitter cap and maximum delay is still waited in full.
    pytest.param(_HintError("503", retry_after=90.0), lambda cap: cap, 90.0, id="hint-over-cap"),
    # A present-but-invalid retry_after is ignored, never coerced to a delay.
    pytest.param(_HintError("503", retry_after="30"), lambda cap: cap, 30.0, id="string-hint"),
    pytest.param(_HintError("503", retry_after=float("nan")), lambda cap: cap, 30.0, id="nan-hint"),
])
async def test_retry_delay_honours_valid_hints_and_caps_jitter(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, error: _HintError, sampler: Callable[[float], float],
    expected: float,
) -> None:
    """One retry waits a valid server hint in full, otherwise jitter within the cap."""
    slept = patch_retry_sleep(monkeypatch, FakeClock(monotonic_value=0.0).install(monkeypatch))
    monkeypatch.setattr("daydream.retry.sample_retry_delay", sampler)
    backend = ScriptedBackend(events=[error], retry_attempts=1, retry_base_delay_s=30.0, retry_max_delay_s=60.0)
    with pytest.raises(type(error)):
        await run_agent(backend, tmp_path, "go", phase=DaydreamPhase.FIX)
    assert slept == [pytest.approx(expected)]
    assert backend.call_count == 2
    monkeypatch.undo()
    # The real sampler is full jitter within the cap, and a nonpositive cap never sleeps.
    assert (retry.sample_retry_delay(0.0), 0.0 <= retry.sample_retry_delay(1.0) <= 1.0) == (0.0, True)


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
               "retryable": True}, progress={"idle_s": 0.0, "active_tools": 0})
    assert {key: value for key, value in (agent_span.attributes or {}).items()
            if key.startswith("daydream.stop.")} == ledger.stopped.attributes()
    # One dispatch, the header outranks message text, and no shortened wait replaces the hint.
    assert (len(spawned), failure.value.status, failure.value.retry_after, failure.value.category) == (
        1, 429, 12.0, "RATE_LIMIT")
    assert (slept, [notice for notice in notices if notice.startswith("[retry]")]) == ([], [])


async def test_backend_error_reaches_the_console_redacted(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """A categoryless backend failure surfaces its message with embedded credentials redacted."""
    recording, _ = capture_agent_console(monkeypatch, record=True, force_terminal=True, width=200)
    backend = ScriptedBackend(events=[RuntimeError("overloaded-502 ZAI_API_KEY=leaked-secret-abc123")],
                              retry_attempts=0)
    context = RunContext(InteractionPolicy())
    with bind_run_context(context), pytest.raises(RuntimeError, match="overloaded-502"):
        await run_agent(backend, tmp_path, "review", phase=DaydreamPhase.REVIEW)
    out = recording.export_text()
    assert all(text in out for text in ("Backend Execution Error", "overloaded-502", "[REDACTED_ENV_VAR]"))
    assert "leaked-secret-abc123" not in out
    assert context.active_backends() == ()


async def test_retry_settings_and_hints_refuse_invalid_evidence(tmp_path: Path) -> None:
    """Contradictory settings refuse before dispatch; invalid waits are refused and a structured header wins."""
    backend = ScriptedBackend(events=[_HintError("503")], retry_attempts=3, retry_base_delay_s=120.0,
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
