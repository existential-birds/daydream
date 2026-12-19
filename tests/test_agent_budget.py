"""Agent wall/tool budgets close only the current stream, record aborts, and retain partial output."""
import asyncio
import contextlib
import os
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any

import anyio
import pytest

from daydream import backends, clock
from daydream.agent import InvalidStructuredOutput, run_agent, stop_of
from daydream.backends.pi import PiBackend
from daydream.config import BUDGET_CLEANUP_GRACE_S
from daydream.evidence.models import DaydreamPhase
from daydream.evidence.recorder import flush_active_signal_recorders
from daydream.hooks import RuleBasedToolSupervisor
from daydream.host_tools import NATIVE_SUBMIT, HostToolBinding, HostToolEndpoint, HostToolFatal
from daydream.prompt_budget import prepare_sanctioned_inputs
from daydream.retry import Closed, Open, RetryPolicy
from daydream.review_budget import BudgetLedger, ReasonCode, StopRecord
from daydream.run_context import InteractionPolicy, RunContext, bind_run_context
from tests.harness.backend import ScriptedBackend
from tests.harness.fake_cli_process import PI_FIXTURES, make_mock_process_from_fixture
from tests.harness.fake_clock import ControlledCancelScopes, FakeClock
from tests.harness.host_tools import post, ready, serving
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
    async def responder(*_args: object, **_kwargs: object) -> list[backends.AgentEvent | Exception]:
        advance(advance_s)
        return [_RetryableBackendError("transient")]
    return ScriptedBackend(responder=responder, model="mock-model", fanout_concurrency=4,
                           retry_policy=retry_policy or RetryPolicy(attempts=20, base_delay_s=0.0, max_delay_s=0.0))
def _host_backend(monkeypatch: pytest.MonkeyPatch, stream: Callable[..., AsyncIterator[backends.AgentEvent]], *,
                  attempts: int, delay_s: float = 0.0) -> ScriptedBackend:
    backend = ScriptedBackend(model="mock-model", supports_host_tools=True,
                              retry_policy=RetryPolicy(attempts=attempts, base_delay_s=delay_s, max_delay_s=delay_s))
    monkeypatch.setattr(backend, "execute", stream)
    return backend
def _budget_stop(recorder: EvidenceRecorder) -> tuple[dict[str, Any], dict[str, Any]]:
    traj = read_trajectory(recorder.path)
    stops = [e for e in traj["extra"]["phase_events"] if e["event"] == "stop"]
    assert len(stops) == 1
    return traj, stops[0]["metadata"]
async def test_run_agent_abort_records_reason_and_turn_end(tmp_path: Path) -> None:
    snapshots: list[RunWriteSnapshot] = []
    recorder = make_recorder(tmp_path, on_write=lambda _recorder, snapshot: snapshots.append(snapshot))
    async def stream(*_args: object, **_kwargs: object) -> AsyncIterator[backends.AgentEvent]:
        try:
            yield backends.RequestEvent(prompt="go", controls=backends.RequestControls(
                "pi", read_only=True, native_schema=True), output_schema={"type": "object"})
            yield backends.ResultEvent(structured_output={"submitted": "before the cut"}, continuation=None)
            yield backends.ToolStartEvent(id="tool-0", name="Bash", input={"command": "ls"})
        finally:
            flush_active_signal_recorders()
            raise RuntimeError("stream close exploded")
    backend = ScriptedBackend(responder=stream, model="mock-model")
    async with recorder:
        outcome = await run_agent(backend, tmp_path, "go", phase=DaydreamPhase.FIX, budget=BudgetLedger("fix", limit=0),
                                  progress_callback=lambda _: None, output_schema={"type": "object"})
    reason = stop_of(outcome)
    assert (reason.code if reason else None, outcome.output) == (TOOL, "")
    partial = next(s for s in snapshots if s.status == "partial")
    cleanup_document: dict[str, Any] = partial.documents[0].validated(recorder.session_id)[1]
    for document in (cleanup_document, read_trajectory(recorder.path)):
        step: dict[str, Any] = next(s for s in document["steps"] if s.get("extra", {}).get("stop_reason"))
        interruption, = step["observation"]["results"]
        assert (step["source"], step["extra"]["stop_reason"], "partial_step" in step["extra"],
                [t["tool_call_id"] for t in step["tool_calls"]], interruption["extra"],
                document["extra"]["partial"]) == ("agent", "host_tool_budget_exhaustion", False, ["tool-0"],
                                                  {"is_error": True, "status": "interrupted"}, True)
@pytest.fixture(autouse=True)
def fake_clock(monkeypatch: pytest.MonkeyPatch) -> FakeClock:
    return FakeClock(monotonic_value=1_000.0).install(monkeypatch)
@pytest.mark.parametrize("backstop", [False, True], ids=["deadline-read", "wall-backstop"])
async def test_expiry_cleanup_is_shielded_and_bounded_by_the_grace(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, fake_clock: FakeClock,
    backstop: bool,  # noqa: FBT001 - pytest parametrization
) -> None:
    controlled = ControlledCancelScopes()
    async def stream(*_args: object, **_kwargs: object) -> AsyncGenerator[backends.AgentEvent]:
        try:
            yield backends.TextEvent(text="partial-output-sentinel")
            yield backends.ToolStartEvent(id="t", name="Bash", input={"command": "ls"})
            fake_clock.advance(10.0)
            if backstop:
                controlled.scopes[0].cancel()
                await anyio.sleep_forever()
            yield backends.ToolStartEvent(id="t2", name="Bash", input={"command": "ls"})
        finally:
            for scope in controlled.scopes[1:]:
                scope.cancel()
            await anyio.sleep_forever()
    backend = ScriptedBackend(model="mock-model")
    monkeypatch.setattr(backend, "execute", stream)
    for module in ("daydream.agent_attempt", "daydream.agent_stream"):
        monkeypatch.setattr(f"{module}.anyio",SimpleNamespace(move_on_after=controlled.move_on_after,sleep=anyio.sleep))
    ledger = BudgetLedger("fix", wall_s=5.0)
    with anyio.fail_after(5):
        outcome = await run_agent(backend, tmp_path, "go", phase=DaydreamPhase.FIX, budget=ledger)
    assert stop_of(outcome) == ledger.stopped == StopRecord(code=WALL, owner="fix", bound="fix", limit=5.0,
                                                           spent=10.0, attempts=1)
    assert ("partial-output-sentinel" in str(outcome.output), len(controlled.scopes) >= 2,
            all(d == BUDGET_CLEANUP_GRACE_S and s.shield for d, s in zip(controlled.delays[1:],
                                                                         controlled.scopes[1:], strict=True))) == (
        True, True, True)
@pytest.mark.parametrize("consumer", ["ordinary", "host-tools"])
async def test_cancelling_a_consumer_wait_closes_only_its_invocation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, consumer: str,
) -> None:
    entered, cleanup_started, release_cleanup = asyncio.Event(), asyncio.Event(), asyncio.Event()
    cleanup_state: list[tuple[bool, bool] | None] = []
    binding = HostToolBinding(deadline=1_060.0, accept=lambda payload: payload) if consumer == "host-tools" else None
    async def stream(*_args: object, **_kwargs: object) -> AsyncGenerator[backends.AgentEvent]:
        async with binding.attempt(HostToolEndpoint) if binding is not None else contextlib.nullcontext():
            try:
                if binding is not None:
                    binding.admit("read-1", "read", {"path": "assigned.py"})
                yield backends.ToolStartEvent(id="read-1", name="read", input={"path": "assigned.py"})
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
    scope = BudgetLedger("stage:scope", deadline=1_060.0, limit=2, start_floor=1)
    schema: dict[str, JsonValue] = {"type": "object"}
    bindings: list[HostToolBinding] = []
    residual: list[int | None] = []
    async def stream(_cwd: Path, request: backends.AgentRequest) -> AsyncGenerator[backends.AgentEvent]:
        host_tools = request.host_tools
        assert host_tools is not None
        yield backends.RequestEvent(prompt="review", controls=backends.RequestControls("pi"), output_schema=schema)
        async with serving(host_tools, schema) as client:
            residual.append(host_tools.budget.remaining_tool_calls)
            assert (await ready(client, {NATIVE_SUBMIT: schema}))["ready"]
            assert (await post(client, "/admit", {"id": "read-1", "name": "read"}))["allowed"]
            if host_tools is bindings[0]:
                raise _RetryableBackendError("native stream ended before the admitted start")
            yield backends.ToolStartEvent(id="read-1", name="read", input={"path": "assigned.py"})
            yield backends.TextEvent(text='{"findings": []}')
            yield backends.ResultEvent(structured_output=None, continuation=None)
    backend, recorder = _host_backend(monkeypatch, stream, attempts=1), make_recorder(tmp_path)
    with anyio.fail_after(10):
        async with recorder:
            for index in range(3):
                ledger = scope.carve(f"stage:scope/{index}")
                bindings.append(HostToolBinding(budget=ledger, accept=lambda payload: payload))
                with pytest.raises(_RetryableBackendError) if index == 0 else contextlib.nullcontext():
                    outcome = await run_agent(
                        backend, tmp_path, "review", phase=DaydreamPhase.REVIEW, budget=ledger,
                        output_schema=schema, host_tools=bindings[-1], review_system_instructions="Assignment")
                    reason = stop_of(outcome)
                    assert (reason.code if reason else None) == (TOOL if index == 2 else None)
                    if index == 1:
                        assert isinstance(outcome, InvalidStructuredOutput)
                        assert outcome.reason == "missing_output"
    assert (residual,[b.calls for b in bindings],backend.cancel_calls,scope.charged)==([2,2,1],[2,1,0],0,2)
    calls = [call for step in read_trajectory(recorder.path)["steps"] for call in step.get("tool_calls") or []]
    summaries = recorder.invocation_summaries()
    assert ([c["tool_call_id"] for c in calls], [s.get("retry_failure_class") for s in summaries]) == (
        ["read-1"], [None, "SERVER_ERROR", None])
    await _assert_pooled_retry_and_exhaustion(tmp_path, monkeypatch)
async def _assert_pooled_retry_and_exhaustion(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    pool = BudgetLedger("stage:pool", deadline=1_060.0, limit=5, start_floor=1)
    assert pool.carve_pool("stage:pool/sub", 3, minimum=2) is None
    led_a, led_b = pool.carve_pool("stage:pool/sub", 2, minimum=2) or []
    schema: dict[str, JsonValue] = {"type": "object"}
    prompts: list[str] = []
    first_try = True
    async def stream(_cwd: Path, request: backends.AgentRequest) -> AsyncGenerator[backends.AgentEvent]:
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
            yield backends.ResultEvent(structured_output={"ok": True}, continuation=None)
    backend = _host_backend(monkeypatch, stream, attempts=1)
    bind_a = HostToolBinding(budget=led_a, accept=lambda payload: payload, protected_submission=True)
    outcome = await run_agent(backend, tmp_path, "review", phase=DaydreamPhase.REVIEW, budget=led_a,
                              output_schema=schema, host_tools=bind_a, review_system_instructions="Assignment")
    led_a.release()
    assert (stop_of(outcome), "current spendable balance: 3 tool calls (shared pool" in prompts[1],
            "Retry dispatch-time snapshot" in prompts[1], pool.charged,
            led_b.remaining_tool_calls) == (None, True, True, 3, 2)
    assert (led_b.charge(), led_b.charge(terminal=True)) == (True, True)
    pooled_stop = led_b.stop(TOOL)
    led_b.release()
    assert (pooled_stop.bound, pooled_stop.limit, pooled_stop.spent, pool.charged, pool.remaining_tool_calls) == (
        "stage:pool", 5, 5, 5, 0)
async def _expect_retryable_failure(backend: ScriptedBackend, tmp_path: Path) -> None:
    with pytest.raises(_RetryableBackendError):
        await run_agent(backend, tmp_path, "go", phase=DaydreamPhase.FIX)
async def test_concurrent_invocations_share_one_run_scoped_circuit(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, fake_clock: FakeClock,
) -> None:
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
    backends = [_retryable_failing_backend(advance=fake_clock.advance, advance_s=1.0) for _ in range(3)]
    with bind_run_context(run_context), monkeypatch.context() as mp:
        mp.setattr("daydream.agent_attempt.anyio",
                   SimpleNamespace(move_on_after=anyio.move_on_after, sleep=barrier_sleeper))
        with anyio.fail_after(15):
            async with anyio.create_task_group() as tg:
                for backend in backends:
                    tg.start_soon(_expect_retryable_failure, backend, tmp_path)
    assert (sorted(b.call_count for b in backends), len(slept),
            isinstance(run_context.outage_circuit.state(), Open),
            isinstance(RunContext(InteractionPolicy(interactive=False)).outage_circuit.state(), Closed)) == (
        [1, 1, 2], 3, True, True)
def _pi_with_slow_input(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, fake_clock: FakeClock, *,
                        revalidation_s: float, retry: RetryPolicy) -> tuple[PiBackend, PreparedSanctionedInputs]:
    monkeypatch.setenv("PI_CODING_AGENT_DIR", str(tmp_path / "settings"))
    backend = PiBackend(model="fixture-model", execution_input=replace(
        backends.BackendExecutionInput.from_environment(os.environ, backend="pi"), retry_policy=retry))
    source = tmp_path / "assigned.py"
    source.write_text("answer = 42\n")
    prepared = prepare_sanctioned_inputs(backend, tmp_path, {"assigned": source}, read_only=True)
    real_lstat = Path.lstat
    def delayed_lstat(path: Path) -> os.stat_result:
        fake_clock.advance(revalidation_s if path == source else 0)
        return real_lstat(path)
    monkeypatch.setattr(Path, "lstat", delayed_lstat)
    return backend, prepared
async def test_sanctioned_input_preparation_expiry_never_dispatches_pi(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, fake_clock: FakeClock,
) -> None:
    backend,prepared=_pi_with_slow_input(tmp_path,monkeypatch,fake_clock,revalidation_s=5,retry=RetryPolicy(0,0.0,0.0))
    spawned: list[int] = []
    async def spawn(*_args: str, **_kwargs: object) -> MagicMock:
        spawned.append(1)
        return make_mock_process_from_fixture("simple_text.jsonl", PI_FIXTURES)
    monkeypatch.setattr("daydream.backends.driver.asyncio.create_subprocess_exec", spawn)
    recorder = make_recorder(tmp_path)
    ledger = BudgetLedger("deep", wall_s=5)
    async with recorder:
        assert stop_of(await run_agent(backend, tmp_path, "Earlier work", phase=DaydreamPhase.DEEP)) is None
        outcome = await run_agent(backend, tmp_path, "Assigned work", phase=DaydreamPhase.DEEP, read_only=True,
                                  sanctioned_inputs=prepared, budget=ledger)
    stop = StopRecord(code=WALL, owner="deep", bound="deep", limit=5.0, spent=5.0, attempts=0)
    assert (outcome.output, stop_of(outcome), ledger.stopped, len(spawned)) == ("", stop, stop, 1)
    trajectory, recorded = _budget_stop(recorder)
    assert ([s["message"] for s in trajectory["steps"] if s["source"] == "user"], recorded) == (["Earlier work"],
                                                                                              stop.to_dict())
def test_rule_based_tool_supervision_vetoes_denied_writes_and_commands() -> None:
    supervisor = RuleBasedToolSupervisor(deny_globs=["*.lock"], bash_deny=[r"\brm\b"])
    review = DaydreamPhase.REVIEW
    denied = supervisor("Bash", {"command": "rm -rf build"}, review)
    patch = {"changes": [{"path": "src/app.py", "kind": "update"}, {"path": "deps/uv.lock", "kind": "update"}]}
    assert (supervisor("Edit", {"file_path": "deps/uv.lock"}, review).veto,
            supervisor("Write", {"path": "src/app.py"}, review).veto, denied.veto, denied.reason,
            supervisor("Bash", {"command": "git status"}, review).veto,
            supervisor("Read", {"file_path": "deps/uv.lock"}, review).veto,
            supervisor("patch", patch, review).veto,
            supervisor("shell", {"command": "rm -rf build"}, review).veto) == (
        True, False, True, "Bash command denied by regex '\\brm\\b'", False, False, True, True)
async def test_staged_assistant_text_is_bounded_per_turn(tmp_path: Path) -> None:
    limit = 128 * 1024
    backend = ScriptedBackend(events=[backends.TextEvent(text="\ud800"),
                                      backends.TextEvent(text="x" * (limit - 3)),
                                      backends.TextEvent(text="overflow-tail"),
                                      backends.ResultEvent(structured_output=None, continuation=None)])
    outcome = await run_agent(
        backend, tmp_path, "review", phase=DaydreamPhase.REVIEW, output_schema={"type": "object"},
        budget=BudgetLedger("stage", deadline=clock.monotonic() + 300, limit=40, start_floor=1),
        review_system_instructions="Assignment")
    output, reason = outcome.output, stop_of(outcome)
    assert reason is None
    assert isinstance(output, str)
    assert (len(output), output[0], "overflow-tail" in output) == (limit - 2, "\ud800", False)
@pytest.mark.parametrize("cause", ["possibly_accepted", "fatal_error"])
async def test_host_conditions_suppress_retries_with_a_bounded_reason(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, fake_clock: FakeClock, cause: str,
) -> None:
    ledger = BudgetLedger("stage", deadline=fake_clock.monotonic_value + 60.0, limit=10, start_floor=1)
    binding = HostToolBinding(budget=ledger, accept=lambda payload: payload)
    schema: dict[str, JsonValue] = {"type": "object"}
    async def stream(_cwd: Path, request: backends.AgentRequest) -> AsyncGenerator[backends.AgentEvent]:
        host = request.host_tools
        assert host is not None
        host.configure_schema(schema)
        async with host.attempt(HostToolEndpoint):
            yield backends.RequestEvent(prompt="review", controls=backends.RequestControls("pi"), output_schema=schema)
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
    assert (stop.attempts, stop.code, stop.retry_suppressed, stop.to_dict()["retry_suppressed"]) == (
        1, ReasonCode.BACKEND_FAILURE, cause, cause)
