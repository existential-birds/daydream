"""Agent wall/tool budgets close only the current stream, record aborts, and retain partial output."""

from __future__ import annotations

import asyncio
import contextlib
import json
import os
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any

import anyio
import httpx
import pytest
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

from daydream import clock
from daydream.agent import InvalidStructuredOutput, run_agent, stop_of
from daydream.backends import (
    AgentEvent,
    AgentRequest,
    BackendExecutionInput,
    RequestControls,
    RequestEvent,
    ResultEvent,
    TextEvent,
    ToolStartEvent,
    TurnEndEvent,
)
from daydream.backends.codex import CodexBackend
from daydream.backends.driver import current_lifecycle
from daydream.backends.host_endpoint import McpHostEndpoint
from daydream.backends.pi import PiBackend, PiError
from daydream.config import BUDGET_CLEANUP_GRACE_S, RETRY_CIRCUIT_FAILURE_THRESHOLD
from daydream.evidence.models import DaydreamPhase
from daydream.evidence.recorder import flush_active_signal_recorders
from daydream.hooks import RuleBasedToolSupervisor
from daydream.host_tools import HostToolBinding, HostToolEndpoint, HostToolFatal, UnsubmittedTurn
from daydream.observability.config import ObservabilityConfig
from daydream.observability.spans import trace_run
from daydream.prompt_budget import prepare_sanctioned_inputs
from daydream.retry import Closed, FailureClass, HalfOpen, Open, RetryPolicy, classify_failure
from daydream.review_budget import AttemptLifecycle, BudgetLedger, ReasonCode, StopRecord
from daydream.run_context import InteractionPolicy, RunContext, bind_run_context
from tests.harness.backend import ScriptedBackend
from tests.harness.fake_cli_process import (
    PI_FIXTURES,
    FakeCliScript,
    install_fake_cli_process,
    make_mock_process,
    make_mock_process_from_fixture,
)
from tests.harness.fake_clock import ControlledCancelScopes, FakeClock, patch_retry_sleep
from tests.harness.trajectory import make_recorder, read_trajectory

if TYPE_CHECKING:
    from collections.abc import AsyncGenerator, AsyncIterator, Callable
    from unittest.mock import MagicMock

    from pydantic import JsonValue

    from daydream.evidence.journal import RunWriteSnapshot
    from daydream.evidence.recorder import EvidenceRecorder
    from daydream.prompt_budget import PreparedSanctionedInputs

WALL, TOOL = ReasonCode.HOST_WALL_BUDGET_EXHAUSTION, ReasonCode.HOST_TOOL_BUDGET_EXHAUSTION


class _RetryableBackendError(RuntimeError):
    retryable = True


def _retryable_failing_backend(*, advance: Callable[[float], None], advance_s: float,
                               retry_policy: RetryPolicy | None = None) -> ScriptedBackend:
    """A ScriptedBackend that advances an injected clock per attempt, then fails retryably."""
    async def responder(*_args: object, **_kwargs: object) -> list[AgentEvent | Exception]:
        advance(advance_s)
        return [_RetryableBackendError("transient")]
    return ScriptedBackend(
        responder=responder, model="mock-model", fanout_concurrency=4,
        retry_policy=retry_policy or RetryPolicy(attempts=20, base_delay_s=0.0, max_delay_s=0.0),
    )


def _host_backend(monkeypatch: pytest.MonkeyPatch, stream: Callable[..., AsyncIterator[AgentEvent]], *,
                  attempts: int, delay_s: float = 0.0) -> ScriptedBackend:
    backend = ScriptedBackend(model="mock-model", supports_host_tools=True,
                              retry_policy=RetryPolicy(attempts=attempts, base_delay_s=delay_s, max_delay_s=delay_s))
    monkeypatch.setattr(backend, "execute", stream)
    return backend


def _budget_stop(recorder: EvidenceRecorder) -> tuple[dict[str, Any], dict[str, Any]]:
    """Recorded trajectory plus its single ``stop`` record."""
    traj = read_trajectory(recorder.path)
    stops = [e for e in traj["extra"]["phase_events"] if e["event"] == "stop"]
    assert len(stops) == 1
    return traj, stops[0]["metadata"]


async def test_run_agent_abort_records_reason_and_turn_end(tmp_path: Path) -> None:
    snapshots: list[RunWriteSnapshot] = []
    recorder = make_recorder(tmp_path, on_write=lambda _recorder, snapshot: snapshots.append(snapshot))

    async def stream(*_args: object, **_kwargs: object) -> AsyncIterator[AgentEvent]:
        try:  # A native result received in the turn the budget then cuts is discarded with the turn.
            yield RequestEvent(prompt="go", controls=RequestControls("pi", read_only=True, native_schema=True),
                               output_schema={"type": "object"})
            yield ResultEvent(structured_output={"submitted": "before the cut"}, continuation=None)
            yield ToolStartEvent(id="tool-0", name="Bash", input={"command": "ls"})
        finally:
            flush_active_signal_recorders()
            raise RuntimeError("stream close exploded")  # a close fault never replaces the budget stop

    backend = ScriptedBackend(responder=stream, model="mock-model")
    async with recorder:
        outcome = await run_agent(
            backend, tmp_path, "go", phase=DaydreamPhase.FIX, budget=BudgetLedger("fix", limit=0),
            progress_callback=lambda _: None, output_schema={"type": "object"},
        )
        reason = stop_of(outcome)
    assert (reason.code if reason else None, outcome.output) == (TOOL, "")
    partial = next(snapshot for snapshot in snapshots if snapshot.status == "partial")
    cleanup_document: dict[str, Any] = partial.documents[0].validated(recorder.session_id)[1]
    final_document = read_trajectory(recorder.path)
    for document in (cleanup_document, final_document):
        step: dict[str, Any] = next(s for s in document["steps"] if s.get("extra", {}).get("stop_reason"))
        assert (step["source"], step["extra"]["stop_reason"]) == ("agent", "host_tool_budget_exhaustion")
        assert "partial_step" not in step["extra"]
        assert [tool["tool_call_id"] for tool in step["tool_calls"]] == ["tool-0"]
        interruption, = step["observation"]["results"]
        assert interruption["extra"] == {"is_error": True, "status": "interrupted"}
        assert document["extra"]["partial"] is True


@pytest.fixture(autouse=True)
def fake_clock(monkeypatch: pytest.MonkeyPatch) -> FakeClock:
    return FakeClock(monotonic_value=1_000.0).install(monkeypatch)


def test_stop_record_optional_lifecycle_and_suppression_fields_serialize_only_when_observed() -> None:
    """Unset lifecycle and suppression fields are omitted, keeping ordinary stop JSON unchanged."""
    plain = StopRecord(code=ReasonCode.BACKEND_FAILURE, owner="fix")
    assert plain.to_dict() == {
        "code": "backend_failure", "owner": "fix", "bound": None, "limit": None, "spent": None,
        "attempts": 0, "error": None, "progress": None}
    assert plain.model_dump_json() == (
        '{"code":"backend_failure","owner":"fix","bound":null,"limit":null,"spent":null,'
        '"attempts":0,"error":null,"progress":null}')
    assert StopRecord.model_json_schema(mode="serialization")["required"] == [
        "code", "owner", "bound", "limit", "spent", "attempts", "error", "progress"]
    assert plain.attributes() == {
        "daydream.stop.code": "backend_failure", "daydream.stop.owner": "fix", "daydream.stop.attempts": 0}
    lifecycle = AttemptLifecycle(attempt=1, elapsed_s=0.25, lines=7, stdout_eof=True, returncode=-9,
                                 expired="terminal_drain")
    stop = BudgetLedger("fix").stop(ReasonCode.HOST_WALL_BUDGET_EXHAUSTION, progress=lifecycle,
                                    retry_suppressed="outage_circuit")
    assert (stop.expired_stage, stop.returncode, stop.stdout_eof, stop.lines, stop.elapsed_s,
            stop.retry_suppressed) == ("terminal_drain", -9, True, 7, 0.25, "outage_circuit")
    assert stop.to_dict() == {
        "code": "host_wall_budget_exhaustion", "owner": "fix", "bound": None, "limit": None, "spent": None,
        "attempts": 0, "error": None, "progress": {"idle_s": None, "active_tools": 0},
        "expired_stage": "terminal_drain", "returncode": -9, "stdout_eof": True, "lines": 7,
        "elapsed_s": 0.25, "retry_suppressed": "outage_circuit"}
    assert stop.attributes() == {
        "daydream.stop.code": "host_wall_budget_exhaustion", "daydream.stop.owner": "fix",
        "daydream.stop.attempts": 0, "daydream.stop.progress.active_tools": 0,
        "daydream.stop.expired_stage": "terminal_drain", "daydream.stop.returncode": -9,
        "daydream.stop.stdout_eof": True, "daydream.stop.lines": 7, "daydream.stop.elapsed_s": 0.25,
        "daydream.stop.retry_suppressed": "outage_circuit"}
    with pytest.raises(ValueError, match="retry_suppressed"):
        StopRecord.model_validate(
            {"code": ReasonCode.BACKEND_FAILURE, "owner": "fix", "retry_suppressed": "bogus"})
    crash = AttemptLifecycle(attempt=1, returncode=0xC0000005)
    windows_stop = BudgetLedger("fix").stop(ReasonCode.BACKEND_FAILURE, progress=crash)
    assert windows_stop.returncode == 3_221_225_477
    assert windows_stop.to_dict()["returncode"] == 3_221_225_477
    assert windows_stop.attributes()["daydream.stop.returncode"] == 3_221_225_477
    assert StopRecord.model_validate_json(windows_stop.model_dump_json()) == windows_stop


@pytest.mark.parametrize("backstop", [False, True], ids=["deadline-read", "wall-backstop"])
async def test_expiry_cleanup_is_shielded_and_bounded_by_the_grace(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, fake_clock: FakeClock,
    backstop: bool,  # noqa: FBT001 - pytest parametrization
) -> None:
    """Expiry is a wall stop whether an event reads the deadline or the real-time backstop cancels the stream."""
    controlled = ControlledCancelScopes()

    async def stream(*_args: object, **_kwargs: object) -> AsyncGenerator[AgentEvent]:
        try:
            yield TextEvent(text="partial-output-sentinel")
            yield ToolStartEvent(id="t", name="Bash", input={"command": "ls"})
            fake_clock.advance(10.0)  # push the next event past the deadline
            if backstop:  # the stream hangs until the attempt's wall scope fires
                controlled.scopes[0].cancel()
                await anyio.sleep_forever()
            yield ToolStartEvent(id="t2", name="Bash", input={"command": "ls"})
        finally:
            for scope in controlled.scopes[1:]:
                scope.cancel()
            await anyio.sleep_forever()

    backend = ScriptedBackend(model="mock-model")
    monkeypatch.setattr(backend, "execute", stream)
    for module in ("daydream.agent_attempt", "daydream.agent_stream"):
        monkeypatch.setattr(f"{module}.anyio",
                            SimpleNamespace(move_on_after=controlled.move_on_after, sleep=anyio.sleep))
    ledger = BudgetLedger("fix", wall_s=5.0)
    with anyio.fail_after(5):
        outcome = await run_agent(backend, tmp_path, "go", phase=DaydreamPhase.FIX, budget=ledger)
        output, reason = outcome.output, stop_of(outcome)
    assert reason == ledger.stopped == StopRecord(
        code=WALL, owner="fix", bound="fix", limit=5.0, spent=10.0, attempts=1)
    assert isinstance(output, str)
    assert "partial-output-sentinel" in output
    assert len(controlled.scopes) >= 2
    assert all(d == BUDGET_CLEANUP_GRACE_S for d in controlled.delays[1:])
    assert all(s.shield for s in controlled.scopes[1:])


async def test_stop_record_and_span_use_finalized_lifecycle_after_abort_cleanup(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, fake_clock: FakeClock,
) -> None:
    """Cleanup grace expiry and post-stop lifecycle observations reach both the StopRecord and its span attrs."""
    exporter = InMemorySpanExporter()
    controlled = ControlledCancelScopes()

    async def stream(*_args: object, **_kwargs: object) -> AsyncGenerator[AgentEvent]:
        lifecycle = current_lifecycle()
        assert lifecycle is not None
        lifecycle.activate("pi")
        lifecycle.line()
        try:
            yield ToolStartEvent(id="t", name="Bash", input={"command": "ls"})
        finally:
            fake_clock.advance(0.75)
            lifecycle.line()
            lifecycle.eof()
            lifecycle.exited(-9)
            controlled.scopes[-1].cancel()  # EventStreamScope.aclose's shielded cleanup grace times out
            await anyio.sleep_forever()

    backend = ScriptedBackend(model="mock-model")
    monkeypatch.setattr(backend, "execute", stream)
    for module in ("daydream.agent_attempt", "daydream.agent_stream"):
        monkeypatch.setattr(f"{module}.anyio",
                            SimpleNamespace(move_on_after=controlled.move_on_after, sleep=anyio.sleep))
    ledger = BudgetLedger("fix", deadline=fake_clock.monotonic_value + 60.0, limit=0)
    with anyio.fail_after(5):
        async with trace_run(ObservabilityConfig(destinations=("memory",)), {"memory": lambda _: exporter},
                             flow="review") as run:
            outcome = await run_agent(backend, tmp_path, "go", phase=DaydreamPhase.FIX, budget=ledger)
            run.finish(1)
    assert controlled.delays[:1] == [60.0]
    assert controlled.delays[1:] == [BUDGET_CLEANUP_GRACE_S, BUDGET_CLEANUP_GRACE_S]
    assert all(scope.shield for scope in controlled.scopes[1:])
    assert controlled.scopes[-1].cancel_called
    stop = stop_of(outcome)
    assert stop == ledger.stopped == StopRecord(
        code=TOOL, owner="fix", bound="fix", limit=0, spent=0, attempts=1,
        progress={"idle_s": 0.0, "active_tools": 0}, expired_stage="cleanup",
        returncode=-9, stdout_eof=True, lines=2, elapsed_s=0.75)
    spans = exporter.get_finished_spans()
    agent_span = next(span for span in spans if (span.attributes or {}).get("daydream.span.kind") == "agent")
    agent_attrs = dict(agent_span.attributes or {})
    assert {key: value for key, value in agent_attrs.items() if key.startswith("daydream.stop.")} == stop.attributes()
    assert agent_attrs["daydream.stop.expired_stage"] == "cleanup"
    attempt_span = next(span for span in spans if (span.attributes or {}).get("daydream.span.kind") == "attempt")
    attempt_attrs = dict(attempt_span.attributes or {})
    assert (attempt_attrs["daydream.backend_lifecycle.expired"],
            attempt_attrs["daydream.backend_lifecycle.returncode"],
            attempt_attrs["daydream.backend_lifecycle.stdout_eof"],
            attempt_attrs["daydream.backend_lifecycle.lines"],
            attempt_attrs["daydream.backend_lifecycle.elapsed_s"]) == ("cleanup", -9, True, 2, 0.75)


@pytest.mark.parametrize("consumer", ["ordinary", "host-tools"])
async def test_cancelling_a_consumer_wait_closes_only_its_invocation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, consumer: str,
) -> None:
    """Cancellation while the consumer waits closes host authority before the stream's cleanup is joined."""
    entered, cleanup_started, release_cleanup = asyncio.Event(), asyncio.Event(), asyncio.Event()
    cleanup_state: list[tuple[bool, bool] | None] = []
    binding = HostToolBinding(deadline=1_060.0, accept=lambda payload: payload) if consumer == "host-tools" else None

    async def stream(*_args: object, **_kwargs: object) -> AsyncGenerator[AgentEvent]:
        async with binding.attempt(HostToolEndpoint) if binding is not None else contextlib.nullcontext():
            try:
                if binding is not None:
                    binding.admit("read-1", "read", {"path": "assigned.py"})
                yield ToolStartEvent(id="read-1", name="read", input={"path": "assigned.py"})
            finally:
                cleanup_state.append(None if binding is None else (binding.authority_open, binding.closed))
                cleanup_started.set()
                await release_cleanup.wait()

    async def progress(_text: object) -> None:
        entered.set()
        await anyio.sleep_forever()

    backend = _host_backend(monkeypatch, stream, attempts=1, delay_s=30)
    with anyio.fail_after(5):
        task = asyncio.create_task(run_agent(backend, tmp_path, "hi", phase=DaydreamPhase.REVIEW, host_tools=binding,
                                             progress_callback=progress))
        await entered.wait()
        task.cancel()
        await cleanup_started.wait()
        release_cleanup.set()
        with pytest.raises(asyncio.CancelledError):
            await task
    assert (cleanup_state, backend.cancel_calls) == ([None if binding is None else (False, True)], 0)
    if binding is not None:
        with pytest.raises(HostToolFatal, match="authority is closed"):
            async with binding.attempt(HostToolEndpoint):
                pytest.fail("cancelled authority reopened")


async def test_host_admitted_starts_stay_charged_unless_a_retry_refunds_them(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """HTTP admission charges the ledger even when the native start is lost with the stream.

    A retry after a retryable failure regains that attempt's calls, and its evidence records the
    failure class that admitted it; a failure that is not retried keeps them charged against the
    scope, so later work cannot spend them again.
    Without a host submission, schema-valid assistant prose never becomes the result.
    """
    scope = BudgetLedger("stage:scope", deadline=1_060.0, limit=2, start_floor=1)
    schema: dict[str, JsonValue] = {"type": "object"}
    bindings: list[HostToolBinding] = []
    residual: list[int | None] = []

    async def stream(_cwd: Path, request: AgentRequest) -> AsyncGenerator[AgentEvent]:
        host_tools = request.host_tools
        assert host_tools is not None
        host_tools.configure_schema(schema)
        yield RequestEvent(prompt="review", controls=RequestControls("pi"), output_schema=schema)
        async with host_tools.attempt(lambda binding: McpHostEndpoint(binding, native_owner="Pi")) as server:
            residual.append(host_tools.budget.remaining_tool_calls)
            async with httpx.AsyncClient(base_url=server.url, headers={"Authorization": f"Bearer {server.token}"},
                                         timeout=15) as client:
                assert (await client.post("/ready", json={"schemas": server.schemas()})).json()["ready"]
                assert (await client.post("/admit", json={"id": "read-1", "name": "read"})).json()["allowed"]
            if host_tools is bindings[0]:
                raise _RetryableBackendError("native stream ended before the admitted start")
            yield ToolStartEvent(id="read-1", name="read", input={"path": "assigned.py"})
            yield TextEvent(text='{"findings": []}')
            yield ResultEvent(structured_output=None, continuation=None)

    backend = _host_backend(monkeypatch, stream, attempts=1)
    recorder = make_recorder(tmp_path)
    with anyio.fail_after(10):
        async with recorder:
            for index in range(3):
                ledger = scope.carve(f"stage:scope/{index}")
                bindings.append(HostToolBinding(budget=ledger, accept=lambda payload: payload))
                with pytest.raises(_RetryableBackendError) if index == 0 else contextlib.nullcontext():
                    outcome = await run_agent(
                        backend, tmp_path, "review", phase=DaydreamPhase.REVIEW, budget=ledger,
                        output_schema=schema, host_tools=bindings[-1], review_system_instructions="Assignment",
                    )
                    reason = stop_of(outcome)
                    assert (reason.code if reason else None) == (TOOL if index == 2 else None)
                    if index == 1:
                        assert isinstance(outcome, InvalidStructuredOutput)
                        assert outcome.reason == "missing_output"
    # The retry regained the failed attempt's call.
    assert (residual, [binding.calls for binding in bindings], backend.cancel_calls, scope.charged) == (
        [2, 2, 1], [2, 1, 0], 0, 2)
    calls = [call for step in read_trajectory(recorder.path)["steps"] for call in step.get("tool_calls") or []]
    assert [call["tool_call_id"] for call in calls] == ["read-1"]
    # Only the retried attempt's evidence records the failure class that admitted it.
    assert [summary.get("retry_failure_class") for summary in recorder.invocation_summaries()] == [
        None, "SERVER_ERROR", None]
    await _assert_pooled_retry_and_exhaustion(tmp_path, monkeypatch)


async def _assert_pooled_retry_and_exhaustion(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Pooled retries restore only their own charges and reservation; exhaustion attributes to the pool."""
    pool = BudgetLedger("stage:pool", deadline=1_060.0, limit=5, start_floor=1)
    assert pool.carve_pool("stage:pool/sub", 3, minimum=2) is None
    led_a, led_b = pool.carve_pool("stage:pool/sub", 2, minimum=2) or []
    schema: dict[str, JsonValue] = {"type": "object"}
    prompts: list[str] = []
    first_try = True

    async def stream(_cwd: Path, request: AgentRequest) -> AsyncGenerator[AgentEvent]:
        nonlocal first_try
        host_tools = request.host_tools
        assert host_tools is not None
        prompts.append(request.prompt)
        host_tools.configure_schema(schema)
        async with host_tools.attempt(HostToolEndpoint):
            host_tools.admit("r1", "read", None)
            host_tools.admit("r2", "read", None)
            if first_try:
                first_try = False
                raise _RetryableBackendError("transient pooled stream drop")
            host_tools.admit("sub", "structured_output", {"ok": True}, terminal=True)
            host_tools.submit("sub", {"ok": True})
            host_tools.native_settled = True
            yield ResultEvent(structured_output={"ok": True}, continuation=None)

    backend = _host_backend(monkeypatch, stream, attempts=1)
    bind_a = HostToolBinding(budget=led_a, accept=lambda payload: payload, protected_submission=True)
    outcome = await run_agent(
        backend, tmp_path, "review", phase=DaydreamPhase.REVIEW, budget=led_a, output_schema=schema,
        host_tools=bind_a, review_system_instructions="Assignment",
    )
    led_a.release()
    assert (stop_of(outcome), "current spendable balance: 3 tool calls (shared pool" in prompts[0],
            "Retry dispatch-time snapshot" in prompts[1], "current spendable balance: 3 tool calls" in prompts[1],
            pool.charged, led_b.remaining_tool_calls) == (None, True, True, True, 3, 2)
    # Drain B's two protected starts to exhaust the pool; StopRecord on the pooled child names the parent pool.
    assert (led_b.charge(), led_b.charge(terminal=True)) == (True, True)
    pooled_stop = led_b.stop(TOOL)
    led_b.release()
    capped = BudgetLedger("stage:cap", deadline=1_060.0, limit=12, start_floor=1).carve("child")
    assert capped.charge()
    capped.cap_remaining(4)
    exhausted_ledger = pool.carve("stage:pool/late")
    late = await run_agent(
        backend, tmp_path, "late", phase=DaydreamPhase.REVIEW, budget=exhausted_ledger, output_schema=schema,
        host_tools=HostToolBinding(budget=exhausted_ledger, accept=lambda payload: payload, protected_submission=True),
        review_system_instructions="Assignment",
    )
    stop = stop_of(late)
    assert stop is not None
    assert ((pooled_stop.bound, pooled_stop.limit, pooled_stop.spent), (pool.charged, pool.remaining_tool_calls),
            (capped.limit, capped.remaining_tool_calls), (stop.code, stop.bound, stop.limit, stop.spent)) == (
        ("stage:pool", 5, 5), (5, 0), (5, 4), (TOOL, "stage:pool", 5, 5))


async def _expect_retryable_failure(backend: ScriptedBackend, tmp_path: Path) -> None:
    """Drive one invocation to its circuit-suppressed failure."""
    with pytest.raises(_RetryableBackendError):
        await run_agent(backend, tmp_path, "go", phase=DaydreamPhase.FIX)


async def test_concurrent_invocations_share_one_run_scoped_circuit(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, fake_clock: FakeClock,
) -> None:
    """Failing siblings coordinate on one circuit instead of one ladder each.

    A turn that completes without its submission is the provider answering: it closes the
    circuit as any completed turn does and never counts toward the threshold.
    """
    slept: list[float] = []
    all_sleeping = anyio.Event()

    async def barrier_sleeper(delay: float) -> None:
        slept.append(delay)
        fake_clock.advance(delay)
        if len(slept) == 3:
            all_sleeping.set()
        await all_sleeping.wait()

    monkeypatch.setattr("daydream.retry.sample_retry_delay", lambda cap: cap)
    run_context = RunContext(InteractionPolicy(interactive=False))
    backends = [
        _retryable_failing_backend(advance=fake_clock.advance, advance_s=1.0) for _ in range(3)
    ]
    # Children inherit the binding, so the siblings and the later turns share one circuit.
    with bind_run_context(run_context):
        with monkeypatch.context() as mp:
            mp.setattr("daydream.agent_attempt.anyio",
                       SimpleNamespace(move_on_after=anyio.move_on_after, sleep=barrier_sleeper))
            with anyio.fail_after(15):
                async with anyio.create_task_group() as tg:
                    for backend in backends:
                        tg.start_soon(_expect_retryable_failure, backend, tmp_path)
        assert sorted(b.call_count for b in backends) == [1, 1, 2]  # threshold + the one tripper retry
        assert len(slept) == 3
        opened = run_context.outage_circuit.state()
        assert isinstance(opened, Open)
        assert isinstance(RunContext(InteractionPolicy(interactive=False)).outage_circuit.state(), Closed)
        # A rate limit is the provider answering as well: its retries back off through the open circuit, uncounted.
        metered = ScriptedBackend(events=[PiError("HTTP 429", category="RATE_LIMIT", status=429)], model="mock-model",
                                  retry_policy=RetryPolicy(attempts=3, base_delay_s=0.0, max_delay_s=0.0))
        with pytest.raises(PiError):
            await run_agent(metered, tmp_path, "go", phase=DaydreamPhase.FIX)
        assert (metered.call_count, run_context.outage_circuit.state()) == (4, opened)
        patch_retry_sleep(monkeypatch, fake_clock)
        # Reviewers that never submit, each retried once with zero backoff, leave the circuit closed;
        # the provider failures that follow one more unsubmitted turn still get the whole threshold of retries.
        unsubmitted = UnsubmittedTurn("no accepted submission")
        decision = classify_failure(unsubmitted)
        assert (decision.failure_class, decision.retries_allowed) == (FailureClass.MISSING_OUTPUT, True)
        await _assert_unsubmitted_zero_backoff(tmp_path, monkeypatch, run_context, unsubmitted)
        patch_retry_sleep(monkeypatch, fake_clock)
        policy = RetryPolicy(attempts=20, base_delay_s=0.0, max_delay_s=0.0)
        flaky = ScriptedBackend(model="mock-model", retry_policy=policy, script=[
            [unsubmitted], *[[_RetryableBackendError("transient")]] * RETRY_CIRCUIT_FAILURE_THRESHOLD,
            [TextEvent(text="recovered")]])
        outcome = await run_agent(flaky, tmp_path, "go", phase=DaydreamPhase.FIX)
        output = outcome.output
    assert (output, flaky.call_count) == ("recovered", RETRY_CIRCUIT_FAILURE_THRESHOLD + 2)


async def _assert_unsubmitted_zero_backoff(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, run_context: RunContext, unsubmitted: UnsubmittedTurn,
) -> None:
    zero_sleeps: list[float] = []

    async def _spy_sleep(delay: float) -> None:
        zero_sleeps.append(delay)

    monkeypatch.setattr("daydream.agent_attempt.anyio.sleep", _spy_sleep)
    unsub_policy = RetryPolicy(attempts=20, base_delay_s=5.0, max_delay_s=10.0)
    unsub_recorder = make_recorder(tmp_path / "unsub")
    for idx in range(RETRY_CIRCUIT_FAILURE_THRESHOLD):
        silent = ScriptedBackend(events=[unsubmitted], model="mock-model", retry_policy=unsub_policy)
        silent_budget = BudgetLedger("fix")
        async with unsub_recorder if idx == 0 else contextlib.nullcontext():
            with pytest.raises(UnsubmittedTurn):
                await run_agent(silent, tmp_path, "go", phase=DaydreamPhase.FIX, budget=silent_budget)
        assert silent_budget.stopped is not None
        assert silent_budget.stopped.error is not None
        assert (silent.call_count, type(run_context.outage_circuit.state()), silent_budget.stopped.code,
                silent_budget.stopped.error["category"]) == (2, Closed, ReasonCode.MISSING_OUTPUT, "MISSING_OUTPUT")
    assert zero_sleeps == []
    assert not [e for e in read_trajectory(unsub_recorder.path)["extra"]["phase_events"]
                if e["event"] == "retry_backoff"]


async def test_a_granted_half_open_probe_is_never_counted_as_its_own_failed_probe(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, fake_clock: FakeClock,
) -> None:
    """A granted probe cannot fail before dispatch or release its token to another ladder.

    A zero probe interval isolates this grant invariant from interval waiting.
    """
    patch_retry_sleep(monkeypatch, fake_clock)
    monkeypatch.setattr("daydream.retry.sample_retry_delay", lambda cap: cap)
    monkeypatch.setattr("daydream.config.RETRY_CIRCUIT_PROBE_INTERVAL_S", 0.0)
    run_context = RunContext(InteractionPolicy(interactive=False))
    # Open the circuit up front, then let the first ladder's retry be the probe.
    for _ in range(RETRY_CIRCUIT_FAILURE_THRESHOLD):
        run_context.outage_circuit.record_failure(fake_clock.monotonic_value)
    assert isinstance(run_context.outage_circuit.state(), Open)
    probe_ladder = _retryable_failing_backend(advance=fake_clock.advance, advance_s=0.0,
                                              retry_policy=RetryPolicy(attempts=1, base_delay_s=0.0, max_delay_s=0.0))
    recorder = make_recorder(tmp_path)
    with anyio.fail_after(5), bind_run_context(run_context):
        async with recorder:
            with contextlib.suppress(Exception):
                await run_agent(probe_ladder, tmp_path, "go", phase=DaydreamPhase.FIX)
    _traj, meta = _budget_stop(recorder)
    assert probe_ladder.call_count == 2
    assert (meta["code"], meta["attempts"], meta["error"]["retryable"]) == ("backend_failure", 2, True)
    # The probe remains outstanding after dispatch; its own grant cannot reopen the circuit.
    assert isinstance(run_context.outage_circuit.state(), HalfOpen)
    # While that probe is outstanding, a second ladder gets no probe of its own.
    sibling = _retryable_failing_backend(advance=fake_clock.advance, advance_s=0.0)
    sibling_recorder = make_recorder(tmp_path)
    with anyio.fail_after(5), bind_run_context(run_context):
        async with sibling_recorder:
            with contextlib.suppress(Exception):
                await run_agent(sibling, tmp_path, "go", phase=DaydreamPhase.FIX)
    _sibling_traj, sibling_meta = _budget_stop(sibling_recorder)
    assert (sibling_meta["code"], sibling_meta["attempts"]) == ("backend_failure", 1)
    assert isinstance(run_context.outage_circuit.state(), Open)
    assert str(fake_clock.monotonic_value) not in sibling_recorder.path.read_text(encoding="utf-8")
    assert sibling.call_count == 1  # suppressed before its own probe could dispatch


def _pi_with_slow_input(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, fake_clock: FakeClock, *,
                        revalidation_s: float, retry: RetryPolicy) -> tuple[PiBackend, PreparedSanctionedInputs]:
    """A Pi backend with one sanctioned input whose real identity check spends ``revalidation_s``."""
    monkeypatch.setenv("PI_CODING_AGENT_DIR", str(tmp_path / "settings"))
    backend = PiBackend(model="fixture-model", execution_input=replace(
        BackendExecutionInput.from_environment(os.environ, backend="pi"), retry_policy=retry))
    source = tmp_path / "assigned.py"
    source.write_text("answer = 42\n")
    prepared = prepare_sanctioned_inputs(backend, tmp_path, {"assigned": source}, read_only=True)
    real_lstat = Path.lstat

    def delayed_lstat(path: Path) -> os.stat_result:
        fake_clock.advance(revalidation_s if path == source else 0)
        return real_lstat(path)

    monkeypatch.setattr(Path, "lstat", delayed_lstat)
    return backend, prepared


@pytest.mark.parametrize("bounded", [False, True], ids=["unbounded", "staged-deadline"])
async def test_pi_retry_keeps_static_system_prompt_and_tracks_call_allocation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, fake_clock: FakeClock, *, bounded: bool,
) -> None:
    """Pi keeps --append-system-prompt byte-identical across retries and places call budgets in the user prompt."""
    patch_retry_sleep(monkeypatch, fake_clock)
    monkeypatch.setattr("daydream.retry.sample_retry_delay", lambda cap: cap)
    monkeypatch.setenv("PI_CODING_AGENT_DIR", str(tmp_path / "settings"))
    backend = PiBackend(model="fixture-model", execution_input=replace(
        BackendExecutionInput.from_environment(os.environ, backend="pi"), retry_policy=RetryPolicy(1, 5, 5)))
    prompts: list[str] = []
    user_prompts: list[str] = []

    async def spawn(*args: str, **_kwargs: object) -> MagicMock:
        system_arg = args[args.index("--append-system-prompt") + 1]
        prompts.append(Path(system_arg).read_text() if system_arg.startswith("/") else system_arg)
        user_prompts.append(Path(args[-1].removeprefix("@")).read_text())
        if len(prompts) == 1:
            fake_clock.advance(20)
            return make_mock_process([json.dumps(row) for row in [
                {"type": "session", "sessionId": "retry-fixture"},
                {"type": "turn_end", "message": {"role": "assistant", "content": [],
                 "stopReason": "error", "errorMessage": "503 Service Unavailable"}},
            ]])
        return make_mock_process_from_fixture("simple_text.jsonl", PI_FIXTURES)

    monkeypatch.setattr("daydream.backends.driver.asyncio.create_subprocess_exec", spawn)
    outcome = await run_agent(
        backend, tmp_path, "Assigned work", phase=DaydreamPhase.DEEP, read_only=True,
        budget=BudgetLedger("stage", deadline=1300, limit=96, start_floor=1) if bounded else None,
    )
    assert (stop_of(outcome), bool(outcome.output), len(prompts)) == (None, True, 2)
    assert prompts[0] == prompts[1]
    assert all("effective wall allowance" not in system and "seconds" not in system for system in prompts)
    assert all(("96 calls" in user) is bounded for user in user_prompts)


async def test_sanctioned_input_preparation_expiry_never_dispatches_pi(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, fake_clock: FakeClock,
) -> None:
    """Expiry while checking real input identity cannot launch a zero-allowance attempt."""
    backend, prepared = _pi_with_slow_input(tmp_path, monkeypatch, fake_clock, revalidation_s=5,
                                            retry=RetryPolicy(0, 0.0, 0.0))
    spawned: list[int] = []

    async def spawn(*_args: str, **_kwargs: object) -> MagicMock:
        spawned.append(1)
        return make_mock_process_from_fixture("simple_text.jsonl", PI_FIXTURES)

    monkeypatch.setattr("daydream.backends.driver.asyncio.create_subprocess_exec", spawn)
    recorder = make_recorder(tmp_path)
    ledger = BudgetLedger("deep", wall_s=5)
    async with recorder:
        assert stop_of(await run_agent(backend, tmp_path, "Earlier work", phase=DaydreamPhase.DEEP)) is None
        outcome = await run_agent(backend, tmp_path, "Assigned work", phase=DaydreamPhase.DEEP,
            read_only=True, sanctioned_inputs=prepared, budget=ledger)
    # The pre-dispatch stop still records its facts: the whole allowance was spent before dispatch.
    stop = StopRecord(code=WALL, owner="deep", bound="deep", limit=5.0, spent=5.0, attempts=0)
    assert (outcome.output, stop_of(outcome), ledger.stopped, len(spawned)) == ("", stop, stop, 1)
    trajectory, recorded = _budget_stop(recorder)
    assert [step["message"] for step in trajectory["steps"] if step["source"] == "user"] == ["Earlier work"]
    assert recorded == stop.to_dict()


def test_rule_based_tool_supervision_vetoes_denied_writes_and_commands() -> None:
    """Denied writes and shell commands are vetoed under Claude and Codex names; reads and other paths pass."""
    supervisor = RuleBasedToolSupervisor(deny_globs=["*.lock"], bash_deny=[r"\brm\b"])
    review = DaydreamPhase.REVIEW
    assert supervisor("Edit", {"file_path": "deps/uv.lock"}, review).veto
    assert not supervisor("Write", {"path": "src/app.py"}, review).veto
    denied = supervisor("Bash", {"command": "rm -rf build"}, review)
    assert (denied.veto, denied.reason) == (True, "Bash command denied by regex '\\brm\\b'")
    assert not supervisor("Bash", {"command": "git status"}, review).veto
    assert not supervisor("Read", {"file_path": "deps/uv.lock"}, review).veto
    patch = {"changes": [{"path": "src/app.py", "kind": "update"}, {"path": "deps/uv.lock", "kind": "update"}]}
    assert supervisor("patch", patch, review).veto
    assert supervisor("shell", {"command": "rm -rf build"}, review).veto


async def test_staged_assistant_text_is_bounded_per_turn(tmp_path: Path) -> None:
    """Staged review keeps at most 128 KiB of assistant text per turn; a lone surrogate is measured, not fatal."""
    limit = 128 * 1024
    backend = ScriptedBackend(events=[TextEvent(text="\ud800"), TextEvent(text="x" * (limit - 3)),
                                      TextEvent(text="overflow-tail"),
                                      ResultEvent(structured_output=None, continuation=None)])
    outcome = await run_agent(
        backend, tmp_path, "review", phase=DaydreamPhase.REVIEW, output_schema={"type": "object"},
        budget=BudgetLedger("stage", deadline=clock.monotonic() + 300, limit=40, start_floor=1),
        review_system_instructions="Assignment",
    )
    output, reason = outcome.output, stop_of(outcome)
    assert reason is None
    assert isinstance(output, str)
    assert (len(output), output[0], "overflow-tail" in output) == (limit - 2, "\ud800", False)


@pytest.mark.parametrize("mode", ["text", "committed-text", "staged"])
async def test_a_failed_turns_text_is_never_output(tmp_path: Path, *, mode: str) -> None:
    """A turn that ends in error contributes no text, bytes or overflow; the turns around it stand."""
    limit, stop, error = 128 * 1024, TurnEndEvent(finish_reason="stop"), TurnEndEvent(finish_reason="error")
    resent = "y" * (limit - 4)
    # The failed turn fills the committed bound, then overflows it. The resent turn fills the bound again beside
    # the 4 bytes kept, so one more byte fits only where nothing is counted. The staged attempt is instead
    # stopped by its tool limit before any resent turn, and keeps its last completed turn.
    turns: list[AgentEvent] = [
        TextEvent(text="kept"), stop, TextEvent(text="x" * (limit - 4)), TextEvent(text="x" * 5), error]
    if mode == "staged":
        turns += [ToolStartEvent(id=tool, name="read", input={"path": "a.py"}) for tool in ("a", "b")]
    else:
        turns += [TextEvent(text=resent), TextEvent(text="z"), stop]
    backend = ScriptedBackend(events=[*turns, ResultEvent(structured_output=None, continuation=None)])
    if mode == "text":
        outcome = await run_agent(backend, tmp_path, "go", phase=DaydreamPhase.FIX)
    else:
        outcome = await run_agent(
            backend, tmp_path, "review", phase=DaydreamPhase.REVIEW,
            output_schema={"type": "object"} if mode == "staged" else None,
            budget=BudgetLedger("stage", deadline=clock.monotonic() + 300, limit=1, start_floor=1),
            review_system_instructions="Assignment")
    expected = {"text": "kept" + resent + "z", "committed-text": "kept" + resent, "staged": "kept"}[mode]
    stopped = stop_of(outcome)
    assert (outcome.output, stopped is not None and stopped.code) == (
        expected, mode == "staged" and ReasonCode.HOST_TOOL_BUDGET_EXHAUSTION)


@pytest.mark.parametrize("cause", ["possibly_accepted", "fatal_error"])
async def test_host_conditions_suppress_retries_with_a_bounded_reason(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, fake_clock: FakeClock, cause: str,
) -> None:
    """A host terminal condition prevents replay of a retryable failure and names why on the stop."""
    ledger = BudgetLedger("stage", deadline=fake_clock.monotonic_value + 60.0, limit=10, start_floor=1)
    binding = HostToolBinding(budget=ledger, accept=lambda payload: payload)
    schema: dict[str, JsonValue] = {"type": "object"}

    async def stream(_cwd: Path, request: AgentRequest) -> AsyncGenerator[AgentEvent]:
        host = request.host_tools
        assert host is not None
        host.configure_schema(schema)
        async with host.attempt(HostToolEndpoint):
            yield RequestEvent(prompt="review", controls=RequestControls("pi"), output_schema=schema)
            if cause == "possibly_accepted":
                host.admit("sub", "structured_output", {"ok": True}, terminal=True)
                host.submit("sub", {"ok": True})
            else:
                host.fail(HostToolFatal("host failed", code="callback_failed"))
            raise _RetryableBackendError("transient")

    backend = _host_backend(monkeypatch, stream, attempts=2)
    with pytest.raises(_RetryableBackendError):
        await run_agent(backend, tmp_path, "review", phase=DaydreamPhase.REVIEW, budget=ledger,
                        output_schema=schema, host_tools=binding, review_system_instructions="Assignment")
    stop = ledger.stopped
    assert stop is not None
    assert (stop.attempts, stop.code, stop.retry_suppressed) == (1, ReasonCode.BACKEND_FAILURE, cause)
    assert stop.to_dict()["retry_suppressed"] == cause


async def test_retry_unsubmitted_false_raises_once_with_no_suppression_and_retains_transient(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, fake_clock: FakeClock,
) -> None:
    """Fast-route ``retry_unsubmitted=False`` fails out after 1 unsubmitted call while keeping transient retries."""
    schema: dict[str, JsonValue] = {"type": "object"}
    ledger = BudgetLedger("stage", deadline=fake_clock.monotonic_value + 60.0, limit=10, start_floor=1)
    fast_binding = HostToolBinding(budget=ledger, accept=lambda payload: payload, retry_unsubmitted=False)
    unsubmitted = ScriptedBackend(
        events=[UnsubmittedTurn("prose only")], supports_host_tools=True,
        retry_policy=RetryPolicy(attempts=2, base_delay_s=0.0, max_delay_s=0.0),
    )
    with pytest.raises(UnsubmittedTurn):
        await run_agent(unsubmitted, tmp_path, "review", phase=DaydreamPhase.REVIEW, budget=ledger,
                        output_schema=schema, host_tools=fast_binding, review_system_instructions="Assignment")
    stop = ledger.stopped
    assert stop is not None
    assert stop.error is not None
    assert (unsubmitted.call_count, stop.attempts, stop.code, stop.retry_suppressed,
            stop.error["category"], "retry_suppressed" in stop.to_dict()) == (
        1, 1, ReasonCode.MISSING_OUTPUT, None, "MISSING_OUTPUT", False)
    fast_binding.fail(HostToolFatal("host failed", code="callback_failed"))
    with pytest.raises(UnsubmittedTurn):
        await run_agent(unsubmitted, tmp_path, "review", phase=DaydreamPhase.REVIEW, budget=ledger,
                        output_schema=schema, host_tools=fast_binding, review_system_instructions="Assignment")
    assert ledger.stopped is not None
    assert (unsubmitted.call_count, ledger.stopped.retry_suppressed) == (2, None)
    transient_ledger = BudgetLedger("stage", deadline=fake_clock.monotonic_value + 60.0, limit=10, start_floor=1)
    transient_binding = HostToolBinding(budget=transient_ledger, accept=lambda payload: payload,
                                        retry_unsubmitted=False)
    transient_calls = 0

    async def transient_then_ok(_cwd: Path, request: AgentRequest) -> AsyncGenerator[AgentEvent]:
        nonlocal transient_calls
        transient_calls += 1
        host = request.host_tools
        assert host is not None
        host.configure_schema(schema)
        async with host.attempt(HostToolEndpoint):
            yield RequestEvent(prompt="review", controls=RequestControls("pi"), output_schema=schema)
            if transient_calls == 1:
                raise _RetryableBackendError("transient")
            host.admit("sub", "structured_output", {"ok": True}, terminal=True)
            host.submit("sub", {"ok": True})
            host.native_settled = True
            yield ResultEvent(structured_output={"ok": True}, continuation=None)

    outcome = await run_agent(_host_backend(monkeypatch, transient_then_ok, attempts=2), tmp_path, "review",
                            phase=DaydreamPhase.REVIEW, budget=transient_ledger, output_schema=schema,
                            host_tools=transient_binding, review_system_instructions="Assignment")
    assert (transient_calls, stop_of(outcome), outcome.output) == (2, None, {"ok": True})


async def test_cancelling_one_codex_invocation_leaves_its_shared_backend_sibling_running(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Attempt cancellation closes only its own transport; backend-wide cancellation belongs to run shutdown."""
    finished = [json.dumps(row) for row in (
        {"type": "thread.started", "thread_id": "sibling"}, {"type": "turn.started"},
        {"type": "item.completed", "item": {"type": "agent_message", "text": "sibling done"}},
        {"type": "turn.completed", "usage": {"input_tokens": 1, "output_tokens": 1}},
    )]
    spawner = install_fake_cli_process(monkeypatch, "codex", lines=[], scripts=[
        FakeCliScript(lines=[json.dumps({"type": "thread.started", "thread_id": "cancelled"})], hang=True),
        FakeCliScript(lines=finished, hang=True),
    ])
    backend = CodexBackend("fixture-model", execution_input=BackendExecutionInput.from_environment({}, backend="codex"))
    async with asyncio.TaskGroup() as tasks:
        cancelled = tasks.create_task(run_agent(backend, tmp_path, "first", phase=DaydreamPhase.REVIEW))
        with anyio.fail_after(5):
            await spawner.wait_for_read(0)
        sibling = tasks.create_task(run_agent(backend, tmp_path, "second", phase=DaydreamPhase.REVIEW))
        with anyio.fail_after(5):
            await spawner.wait_for_read(1)
        cancelled.cancel()
        with pytest.raises(asyncio.CancelledError):
            await cancelled
        assert (spawner.procs[0].reaped, spawner.procs[1].terminate_calls) == (True, 0)
        spawner.procs[1].finish([])
        with anyio.fail_after(5):
            assert (await sibling).output == "sibling done"


def test_carve_pool_validates_limit_and_preserves_uncapped_pool() -> None:
    """carve_pool rejects limit < minimum, preserves limit=None pooling, and attributes parent exhaustion."""
    parent = BudgetLedger("stage:uncapped", limit=15)
    with pytest.raises(ValueError, match="limit"):
        parent.carve_pool("stage:uncapped/bad", 2, minimum=2, limit=1)
    children = parent.carve_pool("stage:uncapped/w", 2, minimum=1, limit=None)
    assert children is not None
    child_a, child_b = children
    assert (child_a.limit, child_a.limit_owner is parent, child_a.remaining_tool_calls) == (None, True, 14)
    assert all(child_a.charge() for _ in range(14))
    assert not child_a.charge()
    assert child_b.charge()
    stop = child_a.stop(TOOL)
    assert (stop.bound, stop.limit, stop.spent) == ("stage:uncapped", 15, 15)
    child_a.release()
    child_b.release()
    assert (parent.charged, parent.remaining_tool_calls) == (15, 0)

    eq_parent = BudgetLedger("stage:eq", limit=10)
    eq_a, eq_b = eq_parent.carve_pool("stage:eq/w", 2, minimum=2, limit=2) or []
    assert (eq_a.limit, eq_a.limit_owner is eq_a, eq_a.remaining_tool_calls) == (2, True, 2)
    assert (eq_a.charge(), eq_a.charge(), eq_a.charge(), eq_a.admit_start()) == (True, True, False, "exhausted")
    eq_stop = eq_a.stop(TOOL)
    assert (eq_stop.bound, eq_stop.limit, eq_stop.spent) == ("stage:eq/w", 2, 2)
    eq_a.release()
    eq_b.release()
    assert (eq_parent.charged, eq_parent.remaining_tool_calls) == (2, 8)


def test_carve_pool_optional_limit() -> None:
    """Bounded pooled children share a parent without upfront limit locking, release surplus, and attribute bounds."""
    parent = BudgetLedger("stage:pool40", limit=40)
    children = parent.carve_pool("stage:pool40/w", 4, minimum=2, limit=12)
    assert children is not None
    assert all((c.limit, c.limit_owner is c, c.remaining_tool_calls) == (12, True, 12) for c in children)
    assert parent.remaining_tool_calls == 32
    for idx, calls in ((0, 2), (1, 3), (2, 1), (3, 12)):
        assert all(children[idx].charge() for _ in range(calls))
    assert (children[3].charge(), children[3].admit_start(), children[3].remaining_tool_calls) == (
        False, "exhausted", 0)
    children[3].refund(10)
    assert children[3].remaining_tool_calls == 2
    assert all(children[3].charge() for _ in range(2))
    assert (parent.charged, parent.remaining_tool_calls) == (18, 19)
    for child in children:
        child.release()
    cap_stop = children[3].stop(TOOL)
    assert (cap_stop.bound, cap_stop.limit, cap_stop.spent) == ("stage:pool40/w", 12, 12)
    assert (parent.charged, parent.remaining_tool_calls) == (18, 22)

    tight = BudgetLedger("stage:tight", limit=9)
    t0, t1 = tight.carve_pool("stage:tight/w", 2, minimum=2, limit=12) or []
    assert all(t0.charge() for _ in range(7))
    assert not t0.charge()
    assert all(t1.charge() for _ in range(2))
    tight_stop = t0.stop(TOOL)
    assert (tight_stop.bound, tight_stop.limit, tight_stop.spent) == ("stage:tight", 9, 9)
    t0.release()
    t1.release()


async def test_budget_ledger_refusal_code(tmp_path: Path, fake_clock: FakeClock) -> None:
    """BudgetLedger.refusal_code prioritizes wall expiry, then avail < start_floor, else None."""
    ledger = BudgetLedger("stage", deadline=fake_clock.monotonic_value + 10.0, limit=5, start_floor=1)
    assert (ledger.refusal_code(), ledger.refusal_code(avail=1), ledger.refusal_code(avail=0),
            ledger.refusal_code(avail=0, start_floor=0), ledger.refusal_code(avail=1, start_floor=2)) == (
        None, None, TOOL, None, TOOL)
    fake_clock.advance(10.0)
    assert (ledger.refusal_code(), ledger.refusal_code(avail=5), ledger.refusal_code(avail=0)) == (WALL, WALL, WALL)
    binding = HostToolBinding(budget=ledger, accept=lambda payload: payload)
    backend = ScriptedBackend(events=[TextEvent(text="never")], supports_host_tools=True)
    outcome = await run_agent(backend, tmp_path, "go", phase=DaydreamPhase.REVIEW, budget=ledger, host_tools=binding)
    stop = stop_of(outcome)
    assert (None if stop is None else stop.code, backend.call_count, binding.closed) == (WALL, 0, True)
    deadline = fake_clock.monotonic_value + 100.0
    root = BudgetLedger("committed", deadline=deadline, started=950.0)
    equal_child = root.carve("child:eq", deadline=deadline)
    tight_child = root.carve("child:tight", deadline=deadline - 10.0)
    eq_wall = root.carve("child:eq_wall")
    eq_wall.wall_s = deadline - fake_clock.monotonic_value
    eq_wall.anchor()
    tight_wall = root.carve("child:tight_wall")
    tight_wall.wall_s = 10.0
    tight_wall.anchor()
    future_stop = BudgetLedger("future", deadline=fake_clock.monotonic_value + 50.0,
                               started=fake_clock.monotonic_value + 10.0).stop(WALL)
    fake_clock.advance(100.0)
    eq_stop = equal_child.stop(WALL)
    assert (equal_child.deadline_owner is root, tight_child.deadline_owner is tight_child,
            eq_wall.deadline_owner is root, tight_wall.deadline_owner is tight_wall,
            (future_stop.limit, future_stop.spent), (eq_stop.bound, eq_stop.limit, eq_stop.spent)) == (
        True, True, True, True, (40.0, 0.0), ("committed", 160.0, 160.0))
