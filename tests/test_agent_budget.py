"""Agent wall/tool budgets close only the current stream, record aborts, and retain partial output."""

from __future__ import annotations

import asyncio
import contextlib
import json
from collections.abc import AsyncGenerator, AsyncIterator, Callable
from pathlib import Path
from typing import Any

import anyio
import httpx
import pytest

from daydream import clock
from daydream.agent import StructuredOutputFailure, run_agent
from daydream.backends import (
    AgentEvent,
    PiRequestConfig,
    RequestEvent,
    ResultEvent,
    RetryPolicy,
    TextEvent,
    ToolStartEvent,
)
from daydream.backends.codex import CodexBackend
from daydream.backends.pi import PiBackend
from daydream.config import RETRY_CIRCUIT_FAILURE_THRESHOLD
from daydream.host_tools import (
    NATIVE_SUBMIT,
    HostToolBinding,
    HostToolCallBudgetExceeded,
    HostToolFatal,
    HostToolRejected,
    UnsubmittedTurn,
)
from daydream.prompt_budget import prepare_sanctioned_inputs
from daydream.review_budget import BudgetExhausted, BudgetLedger, ReasonCode, StopRecord
from daydream.run_context import InteractionPolicy, RunContext
from daydream.supervision import RuleBasedToolSupervisor
from daydream.trajectory import DaydreamPhase, RunWriteSnapshot
from daydream.ui.agent_stream import AgentDisplay
from tests.harness.backend import ScriptedBackend
from tests.harness.fake_cli_process import FakeCliScript, install_fake_cli_process
from tests.harness.fake_clock import FakeClock, patch_retry_sleep
from tests.harness.pi_replay import make_mock_process, make_mock_process_from_fixture
from tests.harness.trajectory import make_recorder, read_trajectory

WALL, TOOL = ReasonCode.HOST_WALL_BUDGET_EXHAUSTION, ReasonCode.HOST_TOOL_BUDGET_EXHAUSTION
_RETRYABLE_FACTS = {"type": "_RetryableBackendError", "failure_class": "SERVER_ERROR", "category": None,
                    "status": None, "retryable": True}


class _RetryableBackendError(RuntimeError):
    """A retryable transport failure for the deadline-retry tests."""

    retryable = True


def _retryable_failing_backend(*, advance: Callable[[float], None], advance_s: float,
                               tool_start: bool = False) -> ScriptedBackend:
    """A ScriptedBackend that advances an injected clock per attempt, then fails retryably."""
    async def responder(*args: Any, **kwargs: Any) -> Any:
        advance(advance_s)
        start = [ToolStartEvent(id="read", name="Read", input={"file_path": "a.py"})] if tool_start else []
        return [*start, _RetryableBackendError("transient")]
    return ScriptedBackend(
        responder=responder, model="mock-model", fanout_concurrency=4,
        retry_policy=RetryPolicy(attempts=20, base_delay_s=0.0, max_delay_s=0.0),
    )


def _agent_step_with_stop_reason(traj: dict[str, Any]) -> dict[str, Any]:
    agent_steps: list[dict[str, Any]] = [s for s in traj["steps"] if s["source"] == "agent"]
    for step in agent_steps:
        if step.get("extra", {}).get("stop_reason"):
            return step
    raise AssertionError(f"no agent step carried extra['stop_reason']: {agent_steps}")


def _budget_stop(recorder: Any) -> tuple[dict[str, Any], dict[str, Any]]:
    """Recorded trajectory plus its single ``stop`` record."""
    traj = read_trajectory(recorder.path)
    stops = [e for e in traj["extra"]["phase_events"] if e["event"] == "stop"]
    assert len(stops) == 1
    return traj, stops[0]["metadata"]


async def test_run_agent_tool_call_ceiling(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A close fault cannot replace a budget stop or lose its already received tool evidence."""
    closed = False

    async def stream(*args: Any, **kwargs: Any) -> AsyncIterator[AgentEvent]:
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
            output, continuation, reason = await run_agent(backend, tmp_path, "go", phase=DaydreamPhase.FIX,
                                                           budget=ledger)
    stop = StopRecord(TOOL, "fix", bound="fix", limit=5, spent=5, attempts=1)
    assert (output, continuation, reason) == ("partial output", None, stop) and ledger.stopped == stop
    assert closed and backend.cancel_calls == 0
    trajectory = read_trajectory(recorder.path)
    step = _agent_step_with_stop_reason(trajectory)
    assert step["extra"]["stop_reason"] == "host_tool_budget_exhaustion"
    assert step["message"] == "partial output"

    # A native result that arrived in a turn the budget then cut is discarded with the turn.
    async def late_result(*args: Any, **kwargs: Any) -> AsyncIterator[AgentEvent]:
        yield RequestEvent(prompt="go", config=PiRequestConfig(read_only=True, schema_emulated=False),
                           output_schema={"type": "object"})
        yield ResultEvent(structured_output={"submitted": "before the cut"}, continuation=None)
        for index in range(8):
            yield ToolStartEvent(id=f"late-{index}", name="Bash", input={"command": "ls"})

    cut = await run_agent(ScriptedBackend(responder=late_result, model="mock-model"), tmp_path, "go",
                          phase=DaydreamPhase.FIX, output_schema={"type": "object"},
                          budget=BudgetLedger("fix", limit=5))
    assert cut == ("", None, StopRecord(TOOL, "fix", bound="fix", limit=5, spent=5, attempts=1))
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
                           budget=BudgetLedger("fix", limit=1)) == ("recovered", None, None)

async def test_run_agent_abort_records_reason_and_turn_end(tmp_path: Path) -> None:
    snapshots: list[RunWriteSnapshot] = []
    recorder = make_recorder(tmp_path, on_write=lambda _recorder, snapshot: snapshots.append(snapshot))

    async def stream(*_args: Any, **_kwargs: Any) -> AsyncIterator[AgentEvent]:
        try:
            yield ToolStartEvent(id="tool-0", name="Bash", input={"command": "ls"})
        finally:
            recorder.write_partial()

    backend = ScriptedBackend(responder=stream, model="mock-model")
    async with recorder:
        _, _, reason = await run_agent(
            backend, tmp_path, "go", phase=DaydreamPhase.FIX, budget=BudgetLedger("fix", limit=0),
            progress_callback=lambda _: None,
        )
    assert reason is not None and reason.code is TOOL
    partial = next(snapshot for snapshot in snapshots if snapshot.status == "partial")
    cleanup_document = partial.documents[0].validated_payload(recorder.session_id)
    final_document = read_trajectory(recorder.path)
    for document in (cleanup_document, final_document):
        step = _agent_step_with_stop_reason(document)
        assert step["extra"]["stop_reason"] == "host_tool_budget_exhaustion"
        assert "partial_step" not in step["extra"]
        assert [tool["tool_call_id"] for tool in step["tool_calls"]] == ["tool-0"]
        interruption, = step["observation"]["results"]
        assert interruption["extra"] == {"is_error": True, "status": "interrupted"}
        assert document["extra"]["partial"] is True


async def test_expiry_cleanup_is_shielded_and_bounded_by_the_grace(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    fake = FakeClock(monotonic_value=1_000.0)

    class _HangingCloseBackend:
        model = "mock-model"
        fanout_concurrency = 4
        def execute(self, *args: Any, **kwargs: Any) -> AsyncGenerator[AgentEvent, None]:
            async def _gen() -> AsyncGenerator[AgentEvent, None]:
                try:
                    yield TextEvent(text="partial-output-sentinel")
                    yield ToolStartEvent(id="t", name="Bash", input={"command": "ls"})
                    fake.advance(10.0)  # push the next event past the deadline
                    yield ToolStartEvent(id="t2", name="Bash", input={"command": "ls"})
                finally:
                    await anyio.sleep(3_600)  # teardown that never completes
            return _gen()
        async def cancel(self) -> None:
            pass

    fake.install(monkeypatch)
    monkeypatch.setattr("daydream.agent.BUDGET_CLEANUP_GRACE_S", 0.2)
    start = anyio.current_time()
    ledger = BudgetLedger("fix", wall_s=5.0)
    with anyio.fail_after(5):
        output, _, reason = await run_agent(_HangingCloseBackend(), tmp_path, "go", phase=DaydreamPhase.FIX,
                                            budget=ledger)
    assert reason == ledger.stopped == StopRecord(WALL, "fix", bound="fix", limit=5.0, spent=10.0, attempts=1)
    assert "partial-output-sentinel" in output
    assert anyio.current_time() - start < 3.0  # bounded by the grace, not the teardown


@pytest.mark.parametrize(("bound", "backoff"), [(False, False), (True, False), (True, True)],
                         ids=["ordinary-consumer", "host-tools-consumer", "host-tools-backoff"])
async def test_run_agent_cancellation_closes_only_its_invocation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, bound: bool, backoff: bool,
) -> None:
    """Unlike cancellation inside iteration, consumer/backoff waits need host-owned closure before joining."""
    entered = asyncio.Event()
    closed = asyncio.Event()
    cleanup_started = asyncio.Event()
    release_cleanup = asyncio.Event()
    cleanup_state: list[tuple[bool, bool]] = []
    binding = HostToolBinding(deadline=anyio.current_time() + 60, accept=lambda payload: payload) if bound else None
    if backoff:
        monkeypatch.setattr("daydream.agent_retry._sample_retry_delay", lambda cap: cap)

    async def stream(*_args: Any, **_kwargs: Any) -> AsyncGenerator[AgentEvent, None]:
        async with binding.session() if binding is not None else contextlib.nullcontext():
            try:
                if binding is not None:
                    binding.admit("read-1", "read", {"path": "assigned.py"})
                yield ToolStartEvent(id="read-1", name="read", input={"path": "assigned.py"})
                if backoff:
                    raise _RetryableBackendError("retry before cancellation")
            finally:
                if backoff:
                    assert binding is not None
                    binding.close_attempt()
                elif binding is not None:
                    cleanup_state.append((binding.authority_open, binding.closed))
                cleanup_started.set()
                if not backoff:
                    await release_cleanup.wait()
                closed.set()

    async def progress(text: Any) -> None:
        if backoff:
            if text.plain.lstrip().startswith("[retry]"):
                entered.set()  # Returning leaves the actual backoff sleep as the next scheduling yield.
            return
        entered.set()
        await asyncio.sleep(3600)

    backend = ScriptedBackend(model="mock-model", supports_host_tools=True,
                              retry_policy=RetryPolicy(attempts=1, base_delay_s=30, max_delay_s=30))
    monkeypatch.setattr(backend, "execute", stream)
    with anyio.fail_after(5):
        task = asyncio.create_task(run_agent(
            backend, tmp_path, "hi", phase=DaydreamPhase.REVIEW, host_tools=binding,
            progress_callback=progress, run_context=RunContext(InteractionPolicy(log_mode=False)),
        ))
        await entered.wait()
        task.cancel()
        await cleanup_started.wait()
        release_cleanup.set()
        with pytest.raises(asyncio.CancelledError):
            await task
    assert closed.is_set()
    assert backend.cancel_calls == 0
    assert cleanup_state == ([(False, True)] if bound and not backoff else [])
    if binding is not None:
        assert binding.closed
        with pytest.raises(HostToolFatal, match="authority is closed"):
            async with binding.session():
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
    scope = BudgetLedger("stage:scope", deadline=anyio.current_time() + 60, limit=2, start_floor=1)
    schema = {"type": "object"}
    bindings: list[HostToolBinding] = []
    residual: list[int | None] = []

    async def stream(
        *_args: Any, host_tools: HostToolBinding, **_kwargs: Any,
    ) -> AsyncGenerator[AgentEvent, None]:
        host_tools.configure_schema(schema)
        yield RequestEvent(prompt="review", output_schema=schema)
        async with host_tools.session() as server:
            residual.append(host_tools.remaining_tool_calls)
            async with httpx.AsyncClient(base_url=server.url, headers={
                "Authorization": server.packet()["authorization"],
            }, timeout=3) as client:
                ready = await client.post("/ready", json={"tool_name": NATIVE_SUBMIT, "schema": schema})
                assert ready.json()["ready"]
                response = await client.post("/admit", json={
                    "id": "read-1", "name": "read", "arguments": {"path": "assigned.py"},
                })
                assert response.json()["allowed"]
            if host_tools is bindings[0]:
                raise _RetryableBackendError("native stream ended before the admitted start")
            yield ToolStartEvent(id="read-1", name="read", input={"path": "assigned.py"})
            yield TextEvent(text='{"findings": []}')
            yield ResultEvent(structured_output=None, continuation=None)

    backend = ScriptedBackend(model="mock-model", supports_host_tools=True,
                              retry_policy=RetryPolicy(attempts=1, base_delay_s=0, max_delay_s=0))
    monkeypatch.setattr(backend, "execute", stream)
    recorder = make_recorder(tmp_path)
    with anyio.fail_after(10):
        async with recorder:
            for index in range(3):
                ledger = scope.carve(f"stage:scope/{index}")
                bindings.append(HostToolBinding(budget=ledger, accept=lambda payload: payload))
                with pytest.raises(_RetryableBackendError) if index == 0 else contextlib.nullcontext():
                    output, _, reason = await run_agent(
                        backend, tmp_path, "review", phase=DaydreamPhase.REVIEW, budget=ledger,
                        output_schema=schema, host_tools=bindings[-1], review_system_instructions="Assignment",
                    )
                    assert (reason.code if reason else None) == (TOOL if index == 2 else None)
                    if index == 1:
                        assert isinstance(output, StructuredOutputFailure) and output.reason == "missing_output"
    assert residual == [2, 2, 1]  # the retry regained the failed attempt's call
    assert [binding.calls for binding in bindings] == [2, 1, 0]
    assert backend.cancel_calls == 0
    assert (scope.observed, scope.charged, scope.refunded) == (3, 2, 1)
    trajectory = read_trajectory(recorder.path)
    calls = [call for step in trajectory["steps"] for call in step.get("tool_calls") or []]
    assert [call["tool_call_id"] for call in calls] == ["read-1"]
    # Only the retried attempt's evidence records the failure class that admitted it.
    assert [summary.get("retry_failure_class") for summary in recorder.invocation_summaries()] == [
        None, "SERVER_ERROR", None]


@pytest.mark.parametrize(("failure", "code", "returned"), [
    ("deadline-read", WALL, True), ("host-deadline", WALL, True),
    ("host-allocation", TOOL, True), ("after-acceptance", WALL, False),
])
async def test_ledger_failures_end_the_attempt_as_budget_stops(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, failure: str, code: ReasonCode, returned: bool,
) -> None:
    """A ledger limit that ends the native stream is an in-flight budget stop, never a retry.

    A host failure after possible acceptance still raises, and its stop keeps the binding's failure.
    """
    ledger = BudgetLedger("review", deadline=anyio.current_time() + 60, limit=3)
    attempts: list[int] = []

    async def stream(*_args: Any, host_tools: HostToolBinding, **_kwargs: Any) -> AsyncGenerator[AgentEvent, None]:
        attempts.append(1)
        yield TextEvent(text="partial")
        if failure == "deadline-read":
            raise BudgetExhausted("Budget ledger deadline reached")
        fatal = (HostToolCallBudgetExceeded("allocation spent") if failure == "host-allocation" else
                 HostToolFatal("deadline spent", code="deadline_expired", preacceptance=failure != "after-acceptance"))
        raise _RetryableBackendError("native stream failed") from host_tools.fail(fatal)

    backend = ScriptedBackend(model="mock-model", supports_host_tools=True,
                              retry_policy=RetryPolicy(attempts=2, base_delay_s=0.0, max_delay_s=0.0))
    monkeypatch.setattr(backend, "execute", stream)
    binding = HostToolBinding(budget=ledger, accept=lambda payload: payload)
    with anyio.fail_after(5), (contextlib.nullcontext() if returned else pytest.raises(_RetryableBackendError)):
        output, _, stopped = await run_agent(backend, tmp_path, "review", phase=DaydreamPhase.REVIEW,
                                             host_tools=binding)
        assert (output, stopped) == ("partial", ledger.stopped)
    assert len(attempts) == 1
    assert ledger.stopped is not None and (ledger.stopped.code, ledger.stopped.bound) == (code, "review")
    # Only the failure that raised is a backend failure; a ledger limit that ended the stream is not.
    assert (ledger.stopped.error or {}).get("type") == (None if returned else "HostToolFatal")


@pytest.mark.parametrize("retry", [False, True], ids=["one-attempt", "retry-after-denial"])
async def test_protected_submission_denials_do_not_trip_the_stream_ceiling(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, retry: bool,
) -> None:
    """Denied protected-slot starts are observed once without aborting the submission attempt.

    The native compaction journey proves the stream ceiling end to end; this owns the
    cases it cannot force: a denied start lost from the stream is observed exactly once,
    and a retryable failure after denials still reaches the protected start. A retry
    after denials previously stopped at the budget's observed-start gate although the
    protected submission start was still unused.
    """
    ledger = BudgetLedger("review", deadline=anyio.current_time() + 60, limit=3, start_floor=1)
    binding = HostToolBinding(budget=ledger, accept=lambda payload: payload, protected_submission=True)

    attempts: list[int] = []

    async def stream(*_args: Any, host_tools: HostToolBinding, **_kwargs: Any) -> AsyncGenerator[AgentEvent, None]:
        attempts.append(1)
        host_tools.configure_schema({"type": "object"})
        async with host_tools.session():
            # Pi awaits /admit before writing each start, so admission precedes its event.
            for call_id in ("read-1", "read-2", "read-3", "read-lost") if len(attempts) == 1 else ():
                try:
                    host_tools.admit(call_id, "read", None)
                except HostToolRejected as exc:
                    assert exc.code == "capacity_protected"
                if call_id != "read-lost":
                    yield ToolStartEvent(id=call_id, name="read", input={})
            if retry and len(attempts) == 1:
                raise _RetryableBackendError("transient native failure after denials")
            host_tools.admit("submit", NATIVE_SUBMIT, {}, terminal=True)
            yield ToolStartEvent(id="submit", name=NATIVE_SUBMIT, input={})
            host_tools.submit("submit", {})
            yield TextEvent(text="done")
            yield ResultEvent(structured_output=None, continuation=None)

    backend = ScriptedBackend(model="mock-model", supports_host_tools=True,
                              retry_policy=RetryPolicy(attempts=2, base_delay_s=0.0, max_delay_s=0.0))
    monkeypatch.setattr(backend, "execute", stream)
    with anyio.fail_after(10):
        output, _, reason = await run_agent(
            backend, tmp_path, "review", phase=DaydreamPhase.REVIEW,
            host_tools=binding, review_system_instructions="Assignment",
        )
    assert (output, reason) == ("done", None) and binding.accepted and len(attempts) == 1 + retry
    assert (binding.calls, binding.denied_starts, ledger.observed) == (5, 2, 5)
    assert (ledger.charged, ledger.refunded) == ((1, 2) if retry else (3, 0))


async def test_a_deadline_that_cuts_the_ladder_during_backoff_keeps_the_failure_on_its_stop(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """The deadline that prevents a retry is the stop, and the failure before it stays on the record.

    A retry that never dispatches refunds nothing: the failed attempt's call stays charged.
    """
    fake = FakeClock(monotonic_value=1_000.0).install(monkeypatch)
    patch_retry_sleep(monkeypatch, fake)
    monkeypatch.setattr("daydream.agent_retry._sample_retry_delay", lambda cap: cap)
    # 1000 (+300 attempt 1) -> 1300 -> backoff capped at the 100 s left -> 1400 = the deadline.
    backend = _retryable_failing_backend(advance=fake.advance, advance_s=300.0, tool_start=True)
    setattr(backend, "retry_policy", RetryPolicy(attempts=20, base_delay_s=200.0, max_delay_s=200.0))
    recorder = make_recorder(tmp_path)
    ledger = BudgetLedger("fix", deadline=1_400.0, limit=5)
    with anyio.fail_after(5):
        async with recorder:
            _, _, reason = await run_agent(backend, tmp_path, "go", phase=DaydreamPhase.FIX, budget=ledger)
    assert reason == StopRecord(WALL, "fix", bound="fix", limit=400.0, spent=400.0, attempts=1,
                                error=_RETRYABLE_FACTS)
    assert backend.call_count == 1                  # the retry never got to dispatch
    assert (ledger.charged, ledger.refunded) == (1, 0)
    assert _budget_stop(recorder)[1] == reason.to_dict()  # local evidence writes the same record once


async def test_initial_failed_attempt_that_spends_the_deadline_keeps_its_failure(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """An initial failed attempt that spends the wall budget is a deadline stop that keeps its failure."""
    fake = FakeClock(monotonic_value=1_000.0).install(monkeypatch)
    run_context = RunContext(InteractionPolicy(interactive=False))
    backend = _retryable_failing_backend(advance=fake.advance, advance_s=1_800.0)
    recorder = make_recorder(tmp_path)
    with anyio.fail_after(5):
        async with recorder:
            output, _, reason = await run_agent(
                backend, tmp_path, "go", phase=DaydreamPhase.FIX, budget=BudgetLedger("fix", wall_s=1_800.0),
                run_context=run_context,
            )
    assert output == "" and reason == StopRecord(WALL, "fix", bound="fix", limit=1_800.0, spent=1_800.0,
                                                  attempts=1, error=_RETRYABLE_FACTS)
    assert backend.call_count == 1
    assert fake.monotonic_value == 2_800.0
    assert _budget_stop(recorder)[1] == reason.to_dict()
    assert str(fake.monotonic_value) not in recorder.path.read_text(encoding="utf-8")  # no reusable monotonic


async def _expect_retryable_failure(backend: ScriptedBackend, tmp_path: Path, run_context: RunContext) -> None:
    """Drive one invocation to its circuit-suppressed failure."""
    with pytest.raises(_RetryableBackendError):
        await run_agent(backend, tmp_path, "go", phase=DaydreamPhase.FIX, run_context=run_context)


async def test_concurrent_invocations_share_one_run_scoped_circuit(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Failing siblings coordinate on one circuit instead of one ladder each.

    A turn that completes without its submission is the provider answering: it closes the
    circuit as any completed turn does and never counts toward the threshold.
    """
    fake = FakeClock(monotonic_value=0.0).install(monkeypatch)
    slept = patch_retry_sleep(monkeypatch, fake)
    # Checkpoint each fake sleep so sibling ladders interleave.
    inner_sleeper = anyio.sleep
    async def _yielding_sleeper(delay: float) -> None:
        await inner_sleeper(delay)
        await anyio.lowlevel.checkpoint()
    monkeypatch.setattr("daydream.agent.anyio.sleep", _yielding_sleeper)
    monkeypatch.setattr("daydream.agent_retry._sample_retry_delay", lambda cap: cap)
    run_context = RunContext(InteractionPolicy(interactive=False))
    backends = [
        _retryable_failing_backend(advance=fake.advance, advance_s=1.0) for _ in range(3)
    ]
    async with anyio.create_task_group() as tg:
        for backend in backends:
            tg.start_soon(_expect_retryable_failure, backend, tmp_path, run_context)
    assert sum(b.call_count for b in backends) <= 3 + 1  # threshold + the one probe
    assert len(slept) <= 3
    assert run_context.outage_circuit.state() in {"open", "half_open"}
    assert RunContext(InteractionPolicy(interactive=False)).outage_circuit.state() == "closed"
    # Reviewers that never submit, each retried once, leave the circuit closed; the provider failures that
    # follow one more unsubmitted turn still get the whole threshold of retries.
    unsubmitted = UnsubmittedTurn("no accepted submission")
    policy = RetryPolicy(attempts=20, base_delay_s=0.0, max_delay_s=0.0)
    for _ in range(RETRY_CIRCUIT_FAILURE_THRESHOLD):
        silent = ScriptedBackend(events=[unsubmitted], model="mock-model", retry_policy=policy)
        with pytest.raises(UnsubmittedTurn):
            await run_agent(silent, tmp_path, "go", phase=DaydreamPhase.FIX, run_context=run_context)
        assert silent.call_count == 2 and run_context.outage_circuit.state() == "closed"
    flaky = ScriptedBackend(model="mock-model", retry_policy=policy, script=[
        [unsubmitted], *[[_RetryableBackendError("transient")]] * RETRY_CIRCUIT_FAILURE_THRESHOLD,
        [TextEvent(text="recovered")]])
    output, _, _ = await run_agent(flaky, tmp_path, "go", phase=DaydreamPhase.FIX, run_context=run_context)
    assert output == "recovered" and flaky.call_count == RETRY_CIRCUIT_FAILURE_THRESHOLD + 2


async def test_a_granted_half_open_probe_is_never_counted_as_its_own_failed_probe(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """A granted probe cannot fail before dispatch or release its token to another ladder.

    A zero probe interval isolates this grant invariant from interval waiting.
    """
    fake = FakeClock(monotonic_value=1_000.0).install(monkeypatch)
    patch_retry_sleep(monkeypatch, fake)
    monkeypatch.setattr("daydream.agent_retry._sample_retry_delay", lambda cap: cap)
    monkeypatch.setattr("daydream.config.RETRY_CIRCUIT_PROBE_INTERVAL_S", 0.0)
    run_context = RunContext(InteractionPolicy(interactive=False))
    # Open the circuit up front, then let the first ladder's retry be the probe.
    for _ in range(RETRY_CIRCUIT_FAILURE_THRESHOLD):
        run_context.outage_circuit.record_failure(fake.monotonic_value)
    assert run_context.outage_circuit.state() == "open"
    probe_ladder = _retryable_failing_backend(advance=fake.advance, advance_s=0.0)
    setattr(probe_ladder, "retry_policy", RetryPolicy(attempts=1, base_delay_s=0.0, max_delay_s=0.0))
    recorder = make_recorder(tmp_path)
    with anyio.fail_after(5):
        async with recorder:
            with contextlib.suppress(Exception):
                await run_agent(
                    probe_ladder, tmp_path, "go", phase=DaydreamPhase.FIX, run_context=run_context,
                )
    _traj, meta = _budget_stop(recorder)
    assert probe_ladder.call_count == 2
    assert (meta["code"], meta["attempts"], meta["error"]["retryable"]) == ("backend_failure", 2, True)
    # The probe remains outstanding after dispatch; its own grant cannot reopen the circuit.
    assert run_context.outage_circuit.state() == "half_open"
    assert str(fake.monotonic_value) not in recorder.path.read_text(encoding="utf-8")
    # While that probe is outstanding, a second ladder gets no probe of its own.
    sibling = _retryable_failing_backend(advance=fake.advance, advance_s=0.0)
    setattr(sibling, "retry_policy", RetryPolicy(attempts=20, base_delay_s=0.0, max_delay_s=0.0))
    sibling_recorder = make_recorder(tmp_path)
    with anyio.fail_after(5):
        async with sibling_recorder:
            with contextlib.suppress(Exception):
                await run_agent(
                    sibling, tmp_path, "go", phase=DaydreamPhase.FIX, run_context=run_context,
                )
    _sibling_traj, sibling_meta = _budget_stop(sibling_recorder)
    assert (sibling_meta["code"], sibling_meta["attempts"]) == ("backend_failure", 1)
    assert run_context.outage_circuit.state() == "open"
    assert str(fake.monotonic_value) not in sibling_recorder.path.read_text(encoding="utf-8")
    assert sibling.call_count == 1  # suppressed before its own probe could dispatch


@pytest.mark.parametrize("bounded", [False, True], ids=["unbounded", "staged-deadline"])
async def test_pi_attempt_preamble_tracks_preparation_and_retry_spend(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, bounded: bool,
) -> None:
    """The shipped Pi system prompt describes enforcement, including a healthy retry."""
    fake = FakeClock(monotonic_value=1000).install(monkeypatch)
    patch_retry_sleep(monkeypatch, fake)
    monkeypatch.setattr("daydream.agent_retry._sample_retry_delay", lambda cap: cap)
    monkeypatch.setenv("PI_CODING_AGENT_DIR", str(tmp_path / "settings"))
    backend = PiBackend(model="fixture-model")
    backend.retry_attempts = 1
    backend.retry_base_delay_s = backend.retry_max_delay_s = 5
    source = tmp_path / "assigned.py"
    source.write_text("answer = 42\n")
    prepared = prepare_sanctioned_inputs(backend, tmp_path, {"assigned": source}, read_only=True)
    real_lstat = Path.lstat

    def delayed_lstat(path: Path, *args: Any, **kwargs: Any) -> Any:
        result = real_lstat(path, *args, **kwargs)
        if path == source:
            fake.advance(3)  # Real input revalidation consumes time before dispatch.
        return result

    monkeypatch.setattr(Path, "lstat", delayed_lstat)
    prompts: list[str] = []

    async def spawn(*args: str, **kwargs: Any) -> Any:
        system_arg = args[args.index("--append-system-prompt") + 1]
        prompts.append(Path(system_arg).read_text() if system_arg.startswith("/") else system_arg)
        if len(prompts) == 1:
            fake.advance(20)
            return make_mock_process([json.dumps(row) for row in [
                {"type": "session", "sessionId": "retry-fixture"},
                {"type": "turn_end", "message": {"role": "assistant", "content": [],
                 "stopReason": "error", "errorMessage": "503 Service Unavailable"}},
            ]])
        # Healthy execution after a retry is bounded only by the deadline.
        fake.advance(100)
        return make_mock_process_from_fixture("simple_text.jsonl")

    monkeypatch.setattr("daydream.backends._transport.asyncio.create_subprocess_exec", spawn)
    result, _, reason = await run_agent(
        backend, tmp_path, "Assigned work", phase=DaydreamPhase.DEEP, read_only=True, sanctioned_inputs=prepared,
        budget=BudgetLedger("stage", deadline=1300, limit=96, start_floor=1) if bounded else None,
        review_system_instructions="Assignment" if bounded else None,
    )
    assert reason is None and result
    assert len(prompts) == 2
    if bounded:
        # Revalidation takes 3s each time; failed attempt + backoff takes another 25s.
        assert "effective wall allowance is 297 seconds" in prompts[0]
        assert "effective wall allowance is 269 seconds" in prompts[1]
    else:
        assert all("wall allowance is unbounded" in system for system in prompts)
        assert all("1800 seconds" not in system for system in prompts)


async def test_sanctioned_input_preparation_expiry_never_dispatches_pi(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Expiry while checking real input identity cannot launch a zero-allowance attempt."""
    fake = FakeClock(monotonic_value=1000).install(monkeypatch)
    monkeypatch.setenv("PI_CODING_AGENT_DIR", str(tmp_path / "settings"))
    backend = PiBackend(model="fixture-model")
    source = tmp_path / "assigned.py"
    source.write_text("answer = 42\n")
    prepared = prepare_sanctioned_inputs(backend, tmp_path, {"assigned": source}, read_only=True)
    real_lstat = Path.lstat

    def delayed_lstat(path: Path, *args: Any, **kwargs: Any) -> Any:
        result = real_lstat(path, *args, **kwargs)
        if path == source:
            fake.advance(5)
        return result

    monkeypatch.setattr(Path, "lstat", delayed_lstat)
    prompts: list[str] = []

    async def spawn(*args: str, **kwargs: Any) -> Any:
        prompts.append(str(args))
        return make_mock_process_from_fixture("simple_text.jsonl")

    monkeypatch.setattr("daydream.backends._transport.asyncio.create_subprocess_exec", spawn)
    recorder = make_recorder(tmp_path)
    ledger = BudgetLedger("deep", wall_s=5)
    async with recorder:
        assert (await run_agent(backend, tmp_path, "Earlier work", phase=DaydreamPhase.DEEP))[2] is None
        result, _, reason = await run_agent(backend, tmp_path, "Assigned work", phase=DaydreamPhase.DEEP,
            read_only=True, sanctioned_inputs=prepared, budget=ledger)
    # The pre-dispatch stop still records its facts: the whole allowance was spent before dispatch.
    assert result == "" and reason == ledger.stopped == StopRecord(WALL, "deep", bound="deep", limit=5.0,
                                                                   spent=5.0, attempts=0)
    assert len(prompts) == 1  # Only the completed earlier invocation launched Pi.
    trajectory, stop = _budget_stop(recorder)
    assert [step["message"] for step in trajectory["steps"] if step["source"] == "user"] == ["Earlier work"]
    assert stop == reason.to_dict()


def test_rule_based_tool_supervision_vetoes_denied_writes_and_commands() -> None:
    """Denied writes and Bash commands are vetoed with their reason; reads and other paths pass."""
    supervisor = RuleBasedToolSupervisor(deny_globs=["*.lock"], bash_deny=[r"\brm\b"])
    review = DaydreamPhase.REVIEW
    assert supervisor("Edit", {"file_path": "deps/uv.lock"}, phase=review).veto
    assert not supervisor("Write", {"path": "src/app.py"}, phase=review).veto
    denied = supervisor("Bash", {"command": "rm -rf build"}, phase=review)
    assert denied.veto and denied.reason == "Bash command denied by regex '\\brm\\b'"
    assert not supervisor("Bash", {"command": "git status"}, phase=review).veto
    assert not supervisor("Read", {"file_path": "deps/uv.lock"}, phase=review).veto


async def test_staged_assistant_text_is_bounded_per_turn(tmp_path: Path) -> None:
    """Staged review keeps at most 128 KiB of assistant text per turn instead of growing without bound."""
    limit = 128 * 1024
    backend = ScriptedBackend(events=[TextEvent(text="x" * limit), TextEvent(text="overflow-tail"),
                                      ResultEvent(structured_output=None, continuation=None)])
    output, _, reason = await run_agent(
        backend, tmp_path, "review", phase=DaydreamPhase.REVIEW, output_schema={"type": "object"},
        budget=BudgetLedger("stage", deadline=clock.monotonic() + 300, limit=40, start_floor=1),
        review_system_instructions="Assignment",
    )
    assert reason is None
    assert isinstance(output, str) and len(output) == limit and "overflow-tail" not in output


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
    backend = CodexBackend(model="fixture-model")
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
        assert spawner.procs[0].reaped and spawner.procs[1].terminate_calls == 0
        spawner.procs[1].finish([])
        with anyio.fail_after(5):
            output, _, reason = await sibling
    assert (output, reason) == ("sibling done", None)
