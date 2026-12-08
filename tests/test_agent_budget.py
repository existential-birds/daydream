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

from daydream import clock
from daydream.agent import Completed, InvalidStructuredOutput, Stopped, run_agent, stop_of
from daydream.backends import (
    AgentEvent,
    AgentRequest,
    BackendExecutionInput,
    RequestControls,
    RequestEvent,
    ResultEvent,
    TextEvent,
    ToolStartEvent,
)
from daydream.backends.codex import CodexBackend
from daydream.backends.host_endpoint import McpHostEndpoint
from daydream.backends.pi import PiBackend
from daydream.config import BUDGET_CLEANUP_GRACE_S, RETRY_CIRCUIT_FAILURE_THRESHOLD
from daydream.evidence.documents import flush_active_signal_recorders
from daydream.evidence.models import DaydreamPhase
from daydream.hooks import RuleBasedToolSupervisor
from daydream.host_tools import (
    NATIVE_SUBMIT,
    HostToolBinding,
    HostToolCallBudgetExceeded,
    HostToolEndpoint,
    HostToolFatal,
    HostToolRejected,
    UnsubmittedTurn,
)
from daydream.outage_circuit import Closed, HalfOpen, Open
from daydream.prompt_budget import prepare_sanctioned_inputs
from daydream.retry import RetryPolicy
from daydream.review_budget import BudgetExhausted, BudgetLedger, ReasonCode, StopRecord
from daydream.run_context import InteractionPolicy, RunContext, bind_run_context
from daydream.ui.stream import AgentDisplay
from tests.harness.backend import ScriptedBackend
from tests.harness.fake_cli_process import FakeCliScript, install_fake_cli_process
from tests.harness.fake_clock import ControlledCancelScopes, FakeClock, patch_retry_sleep
from tests.harness.pi_replay import make_mock_process, make_mock_process_from_fixture
from tests.harness.trajectory import make_recorder, read_trajectory

if TYPE_CHECKING:
    from collections.abc import AsyncGenerator, AsyncIterator, Callable
    from unittest.mock import MagicMock

    from pydantic import JsonValue

    from daydream.evidence.documents import RunWriteSnapshot
    from daydream.evidence.recorder import EvidenceRecorder

WALL, TOOL = ReasonCode.HOST_WALL_BUDGET_EXHAUSTION, ReasonCode.HOST_TOOL_BUDGET_EXHAUSTION
_RETRYABLE_FACTS: Any = {"type": "_RetryableBackendError", "failure_class": "SERVER_ERROR", "category": None,
                    "status": None, "retryable": True}


class _RetryableBackendError(RuntimeError):
    """A retryable transport failure for the deadline-retry tests."""

    retryable = True


def _retryable_failing_backend(*, advance: Callable[[float], None], advance_s: float, tool_start: bool = False,
                               retry_policy: RetryPolicy | None = None) -> ScriptedBackend:
    """A ScriptedBackend that advances an injected clock per attempt, then fails retryably."""
    async def responder(*_args: object, **_kwargs: object) -> list[AgentEvent | Exception]:
        advance(advance_s)
        start = [ToolStartEvent(id="read", name="Read", input={"file_path": "a.py"})] if tool_start else []
        return [*start, _RetryableBackendError("transient")]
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


def _agent_step_with_stop_reason(traj: dict[str, Any]) -> dict[str, Any]:
    agent_steps: list[dict[str, Any]] = [s for s in traj["steps"] if s["source"] == "agent"]
    for step in agent_steps:
        if step.get("extra", {}).get("stop_reason"):
            return step
    raise AssertionError(f"no agent step carried extra['stop_reason']: {agent_steps}")


def _budget_stop(recorder: EvidenceRecorder) -> tuple[dict[str, Any], dict[str, Any]]:
    """Recorded trajectory plus its single ``stop`` record."""
    traj = read_trajectory(recorder.path)
    stops = [e for e in traj["extra"]["phase_events"] if e["event"] == "stop"]
    assert len(stops) == 1
    return traj, stops[0]["metadata"]


async def test_run_agent_tool_call_ceiling(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A close fault cannot replace a budget stop or lose its already received tool evidence."""
    closed = False

    async def stream(*_args: object, **_kwargs: object) -> AsyncIterator[AgentEvent]:
        nonlocal closed
        try:
            yield TextEvent(text="partial output")
            for index in range(8):
                yield ToolStartEvent(id=f"tool-{index}", name="Bash", input={"command": "ls"})
        finally:
            closed = True
            raise RuntimeError("stream close exploded")

    backend = ScriptedBackend(responder=stream, model="mock-model")
    recorder = make_recorder(tmp_path)
    ledger = BudgetLedger("fix", limit=5)
    with anyio.fail_after(5):
        async with recorder:
            outcome = await run_agent(backend, tmp_path, "go", phase=DaydreamPhase.FIX,
                                                           budget=ledger)
            output, continuation, reason = outcome.output, outcome.continuation, stop_of(outcome)
    stop = StopRecord(code=TOOL, owner="fix", bound="fix", limit=5, spent=5, attempts=1)
    assert (output, continuation, reason, ledger.stopped) == ("partial output", None, stop, stop)
    assert (closed, backend.cancel_calls) == (True, 0)
    trajectory = read_trajectory(recorder.path)
    step = _agent_step_with_stop_reason(trajectory)
    assert step["extra"]["stop_reason"] == "host_tool_budget_exhaustion"
    assert step["message"] == "partial output"

    # A native result that arrived in a turn the budget then cut is discarded with the turn.
    async def late_result(*_args: object, **_kwargs: object) -> AsyncIterator[AgentEvent]:
        yield RequestEvent(prompt="go", controls=RequestControls("pi", read_only=True, native_schema=True),
                           output_schema={"type": "object"})
        yield ResultEvent(structured_output={"submitted": "before the cut"}, continuation=None)
        for index in range(8):
            yield ToolStartEvent(id=f"late-{index}", name="Bash", input={"command": "ls"})

    cut = await run_agent(ScriptedBackend(responder=late_result, model="mock-model"), tmp_path, "go",
                          phase=DaydreamPhase.FIX, output_schema={"type": "object"},
                          budget=BudgetLedger("fix", limit=5))
    assert cut == Stopped(StopRecord(code=TOOL, owner="fix", bound="fix", limit=5, spent=5, attempts=1))
    # The received over-limit start is retained as evidence even though it is not displayed or executed further.
    assert [call["tool_call_id"] for call in step["tool_calls"]] == [f"tool-{index}" for index in range(6)]
    assert trajectory["extra"]["partial"] is True

    # A retryable failure that escapes one attempt's abort is retried; the retry that finishes owns no earlier stop.
    async def abort_once(_display: AgentDisplay, _reason: str) -> None:
        monkeypatch.undo()
        raise _RetryableBackendError("display failed while aborting")

    monkeypatch.setattr(AgentDisplay, "aborted", abort_once)
    retried = ScriptedBackend(
        model="mock-model", retry_policy=RetryPolicy(attempts=1, base_delay_s=0.0, max_delay_s=0.0),
        script=[[ToolStartEvent(id=f"over-{index}", name="Bash", input={}) for index in range(2)],
                [TextEvent(text="recovered")]])
    assert await run_agent(retried, tmp_path, "go", phase=DaydreamPhase.FIX,
                           budget=BudgetLedger("fix", limit=1)) == Completed("recovered")

async def test_run_agent_abort_records_reason_and_turn_end(tmp_path: Path) -> None:
    snapshots: list[RunWriteSnapshot] = []
    recorder = make_recorder(tmp_path, on_write=lambda _recorder, snapshot: snapshots.append(snapshot))

    async def stream(*_args: object, **_kwargs: object) -> AsyncIterator[AgentEvent]:
        try:
            yield ToolStartEvent(id="tool-0", name="Bash", input={"command": "ls"})
        finally:
            flush_active_signal_recorders()

    backend = ScriptedBackend(responder=stream, model="mock-model")
    async with recorder:
        outcome = await run_agent(
            backend, tmp_path, "go", phase=DaydreamPhase.FIX, budget=BudgetLedger("fix", limit=0),
            progress_callback=lambda _: None,
        )
        reason = stop_of(outcome)
    assert reason is not None
    assert reason.code is TOOL
    partial = next(snapshot for snapshot in snapshots if snapshot.status == "partial")
    cleanup_document: dict[str, Any] = partial.documents[0].validated(recorder.session_id)[1]
    final_document = read_trajectory(recorder.path)
    for document in (cleanup_document, final_document):
        step = _agent_step_with_stop_reason(document)
        assert step["extra"]["stop_reason"] == "host_tool_budget_exhaustion"
        assert "partial_step" not in step["extra"]
        assert [tool["tool_call_id"] for tool in step["tool_calls"]] == ["tool-0"]
        interruption, = step["observation"]["results"]
        assert interruption["extra"] == {"is_error": True, "status": "interrupted"}
        assert document["extra"]["partial"] is True


@pytest.fixture(autouse=True)
def fake_clock(monkeypatch: pytest.MonkeyPatch) -> FakeClock:
    return FakeClock(monotonic_value=1_000.0).install(monkeypatch)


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
        await _assert_closed_for_good(binding)


async def _assert_closed_for_good(binding: HostToolBinding) -> None:
    assert binding.closed
    with pytest.raises(HostToolFatal, match="authority is closed"):
        async with binding.attempt(HostToolEndpoint):
            pytest.fail("cancelled authority reopened")


async def test_cancelling_a_retry_backoff_closes_host_authority_for_good(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Cancellation during a retry's backoff closes the binding; no later attempt can reopen it."""
    entered = asyncio.Event()
    binding = HostToolBinding(deadline=1_060.0, accept=lambda payload: payload)

    async def hold_backoff(_delay: float) -> None:
        entered.set()
        await anyio.sleep_forever()

    for module in ("daydream.agent_attempt", "daydream.agent_stream"):
        monkeypatch.setattr(f"{module}.anyio", SimpleNamespace(move_on_after=anyio.move_on_after, sleep=hold_backoff))

    async def stream(*_args: object, **_kwargs: object) -> AsyncGenerator[AgentEvent]:
        async with binding.attempt(HostToolEndpoint):
            try:
                binding.admit("read-1", "read", {"path": "assigned.py"})
                yield ToolStartEvent(id="read-1", name="read", input={"path": "assigned.py"})
                raise _RetryableBackendError("retry before cancellation")
            finally:
                binding.close_attempt()

    backend = _host_backend(monkeypatch, stream, attempts=1, delay_s=30)
    with anyio.fail_after(5):
        task = asyncio.create_task(run_agent(backend, tmp_path, "hi", phase=DaydreamPhase.REVIEW, host_tools=binding))
        await entered.wait()
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
    assert backend.cancel_calls == 0
    await _assert_closed_for_good(binding)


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


@pytest.mark.parametrize(("failure", "code", "returned"), [
    ("deadline-read", WALL, True), ("host-deadline", WALL, True),
    ("host-allocation", TOOL, True), ("after-acceptance", WALL, False),
])
async def test_ledger_failures_end_the_attempt_as_budget_stops(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, failure: str, code: ReasonCode, *, returned: bool,
) -> None:
    """A ledger limit that ends the native stream is an in-flight budget stop, never a retry.

    A host failure after possible acceptance still raises, and its stop keeps the binding's failure.
    """
    ledger = BudgetLedger("review", deadline=1_060.0, limit=3)
    attempts: list[int] = []

    async def stream(_cwd: Path, request: AgentRequest) -> AsyncGenerator[AgentEvent]:
        host_tools = request.host_tools
        assert host_tools is not None
        attempts.append(1)
        yield TextEvent(text="partial")
        if failure == "deadline-read":
            raise BudgetExhausted("Budget ledger deadline reached")
        fatal = (HostToolCallBudgetExceeded("allocation spent") if failure == "host-allocation" else
                 HostToolFatal("deadline spent", code="deadline_expired", preacceptance=failure != "after-acceptance"))
        raise _RetryableBackendError("native stream failed") from host_tools.fail(fatal)

    backend = _host_backend(monkeypatch, stream, attempts=2)
    binding = HostToolBinding(budget=ledger, accept=lambda payload: payload)
    with anyio.fail_after(5), (contextlib.nullcontext() if returned else pytest.raises(_RetryableBackendError)):
        outcome = await run_agent(backend, tmp_path, "review", phase=DaydreamPhase.REVIEW,
                                             host_tools=binding)
        output, stopped = outcome.output, stop_of(outcome)
        assert (output, stopped) == ("partial", ledger.stopped)
    assert len(attempts) == 1
    assert ledger.stopped is not None
    assert (ledger.stopped.code, ledger.stopped.bound) == (code, "review")
    # Only the failure that raised is a backend failure; a ledger limit that ended the stream is not.
    assert (ledger.stopped.error["type"] if ledger.stopped.error else None) == (None if returned else "HostToolFatal")


@pytest.mark.parametrize("retry", [False, True], ids=["one-attempt", "retry-after-denial"])
async def test_protected_submission_denials_do_not_trip_the_stream_ceiling(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, *, retry: bool,
) -> None:
    """Denied protected-slot starts are counted once without aborting the submission attempt.

    The native compaction journey proves the stream ceiling end to end; this owns the
    cases it cannot force: a denied start lost from the stream is counted exactly once,
    and a retryable failure after denials still reaches the protected start. A retry
    after denials previously stopped at a budget gate that counted denied starts although
    the protected submission start was still unused.
    """
    ledger = BudgetLedger("review", deadline=1_060.0, limit=3, start_floor=1)
    binding = HostToolBinding(budget=ledger, accept=lambda payload: payload, protected_submission=True)

    attempts: list[int] = []

    async def stream(_cwd: Path, request: AgentRequest) -> AsyncGenerator[AgentEvent]:
        host_tools = request.host_tools
        assert host_tools is not None
        attempts.append(1)
        host_tools.configure_schema({"type": "object"})
        async with host_tools.attempt(HostToolEndpoint):
            # Pi awaits /admit before writing each start, so admission precedes its event.
            for call_id in ("read-1", "read-2", "read-3", "read-lost") if len(attempts) == 1 else ():
                with contextlib.suppress(HostToolRejected):
                    host_tools.admit(call_id, "read", None)
                if call_id != "read-lost":
                    yield ToolStartEvent(id=call_id, name="read", input={})
            if retry and len(attempts) == 1:
                raise _RetryableBackendError("transient native failure after denials")
            host_tools.admit("submit", NATIVE_SUBMIT, {}, terminal=True)
            yield ToolStartEvent(id="submit", name=NATIVE_SUBMIT, input={})
            host_tools.submit("submit", {})
            yield TextEvent(text="done")
            yield ResultEvent(structured_output=None, continuation=None)

    backend = _host_backend(monkeypatch, stream, attempts=2)
    with anyio.fail_after(10):
        outcome = await run_agent(
            backend, tmp_path, "review", phase=DaydreamPhase.REVIEW,
            host_tools=binding,
        )
        output, reason = outcome.output, stop_of(outcome)
    assert (output, reason, binding.accepted, len(attempts)) == ("done", None, True, 1 + retry)
    # Denied starts are never charged and never shrink the allocation; a retry refunds its failed attempt.
    assert (binding.calls, binding.denied_starts, binding.rejections) == (5, 2, 2)
    assert (ledger.charged, ledger.remaining_tool_calls) == ((1, 2) if retry else (3, 0))


@pytest.mark.parametrize(("during_backoff", "advance_s", "limit_s"), [
    (True, 300.0, 400.0), (False, 1_800.0, 1_800.0),
], ids=["during-backoff", "initial-attempt"])
async def test_deadline_expiry_after_retryable_failure_keeps_the_failure_on_its_stop(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, fake_clock: FakeClock,
    *, during_backoff: bool, advance_s: float, limit_s: float,
) -> None:
    """A deadline hit during an attempt or its backoff stops without retrying, keeping the failure."""
    if during_backoff:
        patch_retry_sleep(monkeypatch, fake_clock)
        monkeypatch.setattr("daydream.retry.sample_retry_delay", lambda cap: cap)
    backend = _retryable_failing_backend(advance=fake_clock.advance, advance_s=advance_s, tool_start=during_backoff,
                                         retry_policy=RetryPolicy(20, 200.0, 200.0) if during_backoff else None)
    recorder = make_recorder(tmp_path)
    ledger = BudgetLedger("fix", deadline=1_000.0 + limit_s, limit=5 if during_backoff else None)
    with anyio.fail_after(5):
        async with recorder:
            outcome = await run_agent(backend, tmp_path, "go", phase=DaydreamPhase.FIX, budget=ledger)
            output, reason = outcome.output, stop_of(outcome)
    assert (output, reason) == ("", StopRecord(code=WALL, owner="fix", bound="fix", limit=limit_s, spent=limit_s,
                                                attempts=1, error=_RETRYABLE_FACTS))
    assert reason is not None
    assert backend.call_count == 1
    assert ledger.charged == (1 if during_backoff else 0)
    assert fake_clock.monotonic_value == 1_000.0 + limit_s
    assert _budget_stop(recorder)[1] == reason.to_dict()
    assert str(fake_clock.monotonic_value) not in recorder.path.read_text(encoding="utf-8")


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
        assert isinstance(run_context.outage_circuit.state(), Open)
        assert isinstance(RunContext(InteractionPolicy(interactive=False)).outage_circuit.state(), Closed)
        patch_retry_sleep(monkeypatch, fake_clock)
        # Reviewers that never submit, each retried once, leave the circuit closed; the provider failures that
        # follow one more unsubmitted turn still get the whole threshold of retries.
        unsubmitted = UnsubmittedTurn("no accepted submission")
        policy = RetryPolicy(attempts=20, base_delay_s=0.0, max_delay_s=0.0)
        for _ in range(RETRY_CIRCUIT_FAILURE_THRESHOLD):
            silent = ScriptedBackend(events=[unsubmitted], model="mock-model", retry_policy=policy)
            with pytest.raises(UnsubmittedTurn):
                await run_agent(silent, tmp_path, "go", phase=DaydreamPhase.FIX)
            assert (silent.call_count, type(run_context.outage_circuit.state())) == (2, Closed)
        flaky = ScriptedBackend(model="mock-model", retry_policy=policy, script=[
            [unsubmitted], *[[_RetryableBackendError("transient")]] * RETRY_CIRCUIT_FAILURE_THRESHOLD,
            [TextEvent(text="recovered")]])
        outcome = await run_agent(flaky, tmp_path, "go", phase=DaydreamPhase.FIX)
        output = outcome.output
    assert (output, flaky.call_count) == ("recovered", RETRY_CIRCUIT_FAILURE_THRESHOLD + 2)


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
    assert str(fake_clock.monotonic_value) not in recorder.path.read_text(encoding="utf-8")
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


@pytest.mark.parametrize("bounded", [False, True], ids=["unbounded", "staged-deadline"])
async def test_pi_attempt_preamble_tracks_preparation_and_retry_spend(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, fake_clock: FakeClock, *, bounded: bool,
) -> None:
    """The shipped Pi system prompt describes enforcement, including a healthy retry."""
    patch_retry_sleep(monkeypatch, fake_clock)
    monkeypatch.setattr("daydream.retry.sample_retry_delay", lambda cap: cap)
    monkeypatch.setenv("PI_CODING_AGENT_DIR", str(tmp_path / "settings"))
    backend = PiBackend(model="fixture-model", execution_input=replace(
        BackendExecutionInput.from_environment(os.environ, backend="pi"), retry_policy=RetryPolicy(1, 5, 5)))
    source = tmp_path / "assigned.py"
    source.write_text("answer = 42\n")
    prepared = prepare_sanctioned_inputs(backend, tmp_path, {"assigned": source}, read_only=True)
    real_lstat = Path.lstat

    def delayed_lstat(path: Path) -> os.stat_result:
        result = real_lstat(path)
        if path == source:
            fake_clock.advance(3)  # Real input revalidation consumes time before dispatch.
        return result

    monkeypatch.setattr(Path, "lstat", delayed_lstat)
    prompts: list[str] = []

    async def spawn(*args: str, **_kwargs: object) -> MagicMock:
        system_arg = args[args.index("--append-system-prompt") + 1]
        prompts.append(Path(system_arg).read_text() if system_arg.startswith("/") else system_arg)
        if len(prompts) == 1:
            fake_clock.advance(20)
            return make_mock_process([json.dumps(row) for row in [
                {"type": "session", "sessionId": "retry-fixture"},
                {"type": "turn_end", "message": {"role": "assistant", "content": [],
                 "stopReason": "error", "errorMessage": "503 Service Unavailable"}},
            ]])
        # Healthy execution after a retry is bounded only by the deadline.
        fake_clock.advance(100)
        return make_mock_process_from_fixture("simple_text.jsonl")

    monkeypatch.setattr("daydream.backends.driver.asyncio.create_subprocess_exec", spawn)
    outcome = await run_agent(
        backend, tmp_path, "Assigned work", phase=DaydreamPhase.DEEP, read_only=True, sanctioned_inputs=prepared,
        budget=BudgetLedger("stage", deadline=1300, limit=96, start_floor=1) if bounded else None,
    )
    result, reason = outcome.output, stop_of(outcome)
    assert (reason, bool(result)) == (None, True)
    assert len(prompts) == 2
    if bounded:
        # Revalidation takes 3s each time; failed attempt + backoff takes another 25s.
        assert "effective wall allowance is 297 seconds" in prompts[0]
        assert "effective wall allowance is 269 seconds" in prompts[1]
    else:
        assert all("wall allowance is unbounded" in system for system in prompts)
        assert all("1800 seconds" not in system for system in prompts)


async def test_sanctioned_input_preparation_expiry_never_dispatches_pi(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, fake_clock: FakeClock,
) -> None:
    """Expiry while checking real input identity cannot launch a zero-allowance attempt."""
    monkeypatch.setenv("PI_CODING_AGENT_DIR", str(tmp_path / "settings"))
    backend = PiBackend(model="fixture-model")
    source = tmp_path / "assigned.py"
    source.write_text("answer = 42\n")
    prepared = prepare_sanctioned_inputs(backend, tmp_path, {"assigned": source}, read_only=True)
    real_lstat = Path.lstat

    def delayed_lstat(path: Path) -> os.stat_result:
        result = real_lstat(path)
        if path == source:
            fake_clock.advance(5)
        return result

    monkeypatch.setattr(Path, "lstat", delayed_lstat)
    prompts: list[str] = []

    async def spawn(*args: str, **_kwargs: object) -> MagicMock:
        prompts.append(str(args))
        return make_mock_process_from_fixture("simple_text.jsonl")

    monkeypatch.setattr("daydream.backends.driver.asyncio.create_subprocess_exec", spawn)
    recorder = make_recorder(tmp_path)
    ledger = BudgetLedger("deep", wall_s=5)
    async with recorder:
        assert stop_of(await run_agent(backend, tmp_path, "Earlier work", phase=DaydreamPhase.DEEP)) is None
        outcome = await run_agent(backend, tmp_path, "Assigned work", phase=DaydreamPhase.DEEP,
            read_only=True, sanctioned_inputs=prepared, budget=ledger)
        result, reason = outcome.output, stop_of(outcome)
    # The pre-dispatch stop still records its facts: the whole allowance was spent before dispatch.
    assert (result, reason, ledger.stopped) == ("", *[StopRecord(code=WALL, owner="deep", bound="deep", limit=5.0,
                                                                  spent=5.0, attempts=0)] * 2)
    assert reason is not None
    assert len(prompts) == 1  # Only the completed earlier invocation launched Pi.
    trajectory, stop = _budget_stop(recorder)
    assert [step["message"] for step in trajectory["steps"] if step["source"] == "user"] == ["Earlier work"]
    assert stop == reason.to_dict()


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
    """Staged review keeps at most 128 KiB of assistant text per turn instead of growing without bound."""
    limit = 128 * 1024
    backend = ScriptedBackend(events=[TextEvent(text="x" * limit), TextEvent(text="overflow-tail"),
                                      ResultEvent(structured_output=None, continuation=None)])
    outcome = await run_agent(
        backend, tmp_path, "review", phase=DaydreamPhase.REVIEW, output_schema={"type": "object"},
        budget=BudgetLedger("stage", deadline=clock.monotonic() + 300, limit=40, start_floor=1),
        review_system_instructions="Assignment",
    )
    output, reason = outcome.output, stop_of(outcome)
    assert reason is None
    assert isinstance(output, str)
    assert (len(output), "overflow-tail" in output) == (limit, False)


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
