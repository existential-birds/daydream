"""Synthetic public JSONL through Codex transports and real MCP host-tool executables."""

from __future__ import annotations

import asyncio
import errno
import json
import os
import socket
import threading
from contextlib import aclosing
from dataclasses import replace
from typing import TYPE_CHECKING, Any
from unittest.mock import AsyncMock, patch
from urllib.parse import urlsplit

import pytest

from daydream import clock
from daydream.agent import run_agent
from daydream.backends import (
    AgentEvent,
    BackendExecutionInput,
    CodexSettings,
    RequestEvent,
    ResultEvent,
    TextEvent,
    ToolStartEvent,
    UsageEvent,
)
from daydream.backends.codex import CodexBackend, CodexError
from daydream.backends.driver import StreamStalledError
from daydream.backends.lifecycle import LifecycleCollector
from daydream.evidence.models import DaydreamPhase
from daydream.host_tools import HostToolBinding, HostToolFatal, UnsubmittedTurn
from daydream.process_teardown import ProcessCleanupTimeout
from daydream.review_budget import BudgetLedger
from tests.harness.codex_lifecycle_cli import LifecycleMode, install_codex_lifecycle_cli
from tests.harness.codex_replay import make_mock_process
from tests.harness.fake_cli_process import install_fake_cli_process, patch_stall_when_blocked
from tests.harness.fake_clock import FakeClock
from tests.harness.process_replay import make_request
from tests.harness.processes import wait_for_process_group_gone
from tests.harness.trajectory import make_recorder, read_trajectory

if TYPE_CHECKING:
    from collections.abc import AsyncIterator, Callable
    from pathlib import Path

_TERMINAL = {"type": "turn.completed", "usage": {"input_tokens": 10, "output_tokens": 5}}
_BASE_TURN = (
    {"type": "thread.started", "thread_id": "synthetic-1"},
    {"type": "item.completed", "item": {"type": "agent_message", "id": "initial",
                                        "text": "Synthetic initial commentary", "phase": "commentary"}},
    {"type": "item.completed", "item": {"type": "agent_message", "id": "final",
                                        "text": "Synthetic lifecycle response", "phase": "final_answer"}},
    _TERMINAL,
)


def _jsonl(*rows: dict[str, Any]) -> list[str]:
    return [json.dumps(row) for row in rows]


async def _collect(stream: AsyncIterator[AgentEvent], observed: list[AgentEvent]) -> None:
    async for event in stream:
        observed.append(event)  # noqa: PERF401 - events before the raise must survive it


def _codex(**allowances: float) -> CodexBackend:
    execution = BackendExecutionInput.from_environment(dict(os.environ), backend="codex")
    return CodexBackend("fixture-model", execution_input=replace(execution, settings=CodexSettings(**allowances)))


@pytest.mark.parametrize(("mode", "category", "expected_metrics"), [
    ("completed_next_turn", None, 2), ("unfinished_next_turn", "TRANSPORT", 1), ("completed_chatter", "TIMEOUT", 1),
])
async def test_delayed_consumer_drains_finished_child_without_skipping_latest_turn(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, mode: str,
    category: str | None, expected_metrics: int,
) -> None:
    """Consumer latency cannot invent drain failure, hide latest-turn events, or unbind post-deadline chatter."""
    fake = FakeClock(monotonic_value=10.0).install(monkeypatch)
    tail: list[dict[str, Any]] = (
        [{"type": "fixture.chatter"}] * 1100 if mode == "completed_chatter" else [{"type": "turn.started"}]
    )
    if mode == "completed_next_turn":
        tail.extend([
            {"type": "item.completed", "item": {"type": "agent_message", "id": "next-final",
                                                "text": "Latest public turn", "phase": "final_answer"}},
            _TERMINAL,
        ])
    spawner = install_fake_cli_process(monkeypatch, "codex", lines=_jsonl(*_BASE_TURN, *tail))
    backend = _codex(terminal_drain_timeout_s=0.2)
    seen: list[AgentEvent] = []
    error: CodexError | None = None
    collector = LifecycleCollector(attempt=1, started_at=clock.monotonic())
    token = collector.bind()
    try:
        try:
            async for event in backend.execute(tmp_path, make_request("synthetic lifecycle request")):
                seen.append(event)
                if isinstance(event, UsageEvent) and sum(isinstance(row, UsageEvent) for row in seen) == 1:
                    fake.advance(0.5)
        except CodexError as exc:
            error = exc
    finally:
        snapshot = collector.finalize()
        collector.reset(token)
    assert (error.category if error else None) == category
    assert snapshot is not None
    assert (snapshot.returncode, snapshot.terminal_s is not None, snapshot.expired, snapshot.stdout_eof) == (
        0, True, "terminal_drain" if mode == "completed_chatter" else None, mode != "completed_chatter")
    assert [(row.usage.input_tokens, row.usage.output_tokens) for row in seen if isinstance(row, UsageEvent)] == (
        [(10, 5)] * expected_metrics
    )
    assert len([row for row in seen if isinstance(row, ResultEvent)]) == (1 if category is None else 0)
    assert any(isinstance(row, TextEvent) and "Synthetic lifecycle response" in row.text for row in seen)
    assert (error.retryable if error else None) is (False if category else None)
    assert ("terminal_drain" in str(error), "child exit 0 observed" in str(error)) == (
        (mode == "completed_chatter",) * 2)
    assert any(isinstance(row, TextEvent) and row.text == "Latest public turn" for row in seen) is (
        mode == "completed_next_turn")
    assert (len(spawner.procs), spawner.procs[0].reaped) == (1, True)


@pytest.mark.parametrize(("mode", "stage"), [
    ("terminal_eof_live_child", "process_reap"),
    ("repeated_terminal", "terminal_drain"),  # repeated terminal events cannot extend the tail allowance
])
async def test_completed_codex_turn_has_bounded_failure_and_retains_evidence(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, mode: str, stage: str,
) -> None:
    """Drain/reap expiry retains public terminal metrics without reporting success."""
    fake = FakeClock(monotonic_value=10.0).install(monkeypatch)
    extra: list[dict[str, Any]] = (
        [_TERMINAL, {"type": "thread.started", "thread_id": "synthetic-chatter"}, _TERMINAL]
        if mode == "repeated_terminal" else []
    )
    spawner = install_fake_cli_process(monkeypatch, "codex", lines=_jsonl(*_BASE_TURN, *extra), hang=True)
    seen_timeouts: list[float | None] = []
    mock_reap = AsyncMock(side_effect=TimeoutError)
    if mode == "repeated_terminal":
        seen_timeouts = patch_stall_when_blocked(monkeypatch)
    else:
        monkeypatch.setattr("daydream.backends.driver.CliProcess.reap", mock_reap)

    backend = _codex(terminal_drain_timeout_s=0.15, process_reap_timeout_s=0.15, cleanup_timeout_s=0.5)
    seen: list[AgentEvent] = []

    async def consume() -> None:
        async for event in backend.execute(tmp_path, make_request("synthetic lifecycle request")):
            seen.append(event)
            if isinstance(event, UsageEvent) and mode == "terminal_eof_live_child":
                spawner.procs[0].stdout.feed_eof()  # stdout closes after turn.completed without an exit
            elif isinstance(event, UsageEvent):
                fake.advance(0.05)

    unobserved = "stdout EOF" if stage == "terminal_drain" else "actual child exit"
    with pytest.raises(CodexError, match=f"{stage}.*timeout after 0.15s.*{unobserved} was not observed") as failure:
        await consume()
    assert (failure.value.category, failure.value.retryable) == ("TIMEOUT", False)
    if mode == "repeated_terminal":
        # Remaining tail window shrank by 0.05s and was not reset by the repeated turn.completed frames.
        assert seen_timeouts[-1] == pytest.approx(0.10)
    else:
        assert mock_reap.call_args.args == (0.15,)
    assert any(isinstance(event, TextEvent) and "Synthetic lifecycle response" in event.text for event in seen)
    usage = [event.usage for event in seen if isinstance(event, UsageEvent)]
    assert [(turn.input_tokens, turn.output_tokens) for turn in usage] == [(10, 5)]
    assert not any(isinstance(event, ResultEvent) for event in seen)
    assert (len(spawner.procs), spawner.procs[0].reaped) == (1, True)


async def test_silent_child_stalls_without_inventing_a_result(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A child that goes quiet after commentary is a retryable stall, never a completed result."""
    spawner = install_fake_cli_process(monkeypatch, "codex", lines=_jsonl(*_BASE_TURN[:2]), hang=True)
    patch_stall_when_blocked(monkeypatch)
    monkeypatch.setenv("DAYDREAM_STREAM_IDLE_TIMEOUT_S", "1")
    seen: list[AgentEvent] = []
    with pytest.raises(StreamStalledError) as failure:
        await _collect(_codex().execute(tmp_path, make_request("synthetic lifecycle request")), seen)
    assert (failure.value.cli, failure.value.timeout_s, failure.value.retryable) == ("codex", 1.0, True)
    assert not any(isinstance(event, (ResultEvent, UsageEvent)) for event in seen)
    assert any(isinstance(event, TextEvent) and "initial commentary" in event.text for event in seen)
    assert (len(spawner.procs), spawner.procs[0].reaped) == (1, True)


def _binding(limit: int, validate: Callable[[], None] | None = None) -> HostToolBinding:
    ledger = BudgetLedger("host", deadline=200.0, limit=limit, start_floor=1)
    return HostToolBinding(budget=ledger, accept=lambda value: {"final": value}, validate=validate)


async def _host_attempt(tmp_path: Path, name: str, bound: HostToolBinding, prompt: str,
                        checking: threading.Event) -> tuple[list[AgentEvent], str | None]:
    """Run one bound invocation as a consumer that may revoke the attempt or leave mid-check."""
    events: list[AgentEvent] = []
    request = make_request(prompt, output_schema={"type": "object"}, read_only=True,
                           review_instructions=_INSTRUCTIONS, host_tools=bound)
    try:
        async with aclosing(_codex().execute(tmp_path, request)) as stream:
            async for event in stream:
                events.append(event)
                if name == "revoked" and isinstance(event, RequestEvent):
                    bound.close_attempt()  # as a consumer that stops reading does
                if name == "ended during a check" and isinstance(event, ToolStartEvent):
                    # The consumer leaves while the submission's check is on a worker thread.
                    assert await asyncio.to_thread(checking.wait, 30)
                    break
    except (CodexError, HostToolFatal, UnsubmittedTurn) as exc:
        return events, getattr(exc, "code", None) or getattr(exc, "category", None)
    return events, None


# Codex reads the instructions as a TOML string; every character must survive that reading.
_INSTRUCTIONS = 'policy "quoted" back\\slash\ttab\r\nline \x01\x7f \u00e9 \U0001f600 \'\'\' # ${HOME}'


async def test_host_tool_outcomes_require_acceptance_and_zero_exit(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A real MCP peer: only an accepted submission with a zero exit is the settled result.

    A nonzero exit keeps the acceptance unsettled, a revoked attempt is a retryable truncation,
    Codex-owned starts past the allowance stop the invocation, and an attempt that ends during
    the binding's slow check closes its endpoint at once.
    """
    FakeClock(monotonic_value=100.0).install(monkeypatch)
    checking, checked = threading.Event(), threading.Event()

    def check() -> None:
        checking.set()
        checked.wait(30)

    environment, outcomes = dict(os.environ), {}
    rows: tuple[tuple[str, LifecycleMode, str, int], ...] = (
        ("settled", "healthy", '{"ok": true}', 4), ("failed exit", "nonzero_exit", '{"ok": true}', 4),
        ("revoked", "healthy", '{"ok": true}', 4), ("overrun", "healthy", '{"ok": true, "shells": 2}', 2),
        ("ended during a check", "healthy", '{"ok": true}', 4))
    try:
        for name, mode, prompt, limit in rows:
            served = install_codex_lifecycle_cli(tmp_path / mode / name, mode=mode)
            monkeypatch.setenv("PATH", f"{served.bin_dir}{os.pathsep}{environment['PATH']}")
            bound = _binding(limit, check if name == "ended during a check" else None)
            async with asyncio.timeout(30):
                events, stop = await _host_attempt(tmp_path, name, bound, prompt, checking)
            (observation,) = served.observations()
            await wait_for_process_group_gone(observation["pid"])
            # The request and the child carry exactly the instructions, the host environment kept neither
            # the secret nor a changed exemption, and the endpoint is gone.
            assert [event.system_prompt for event in events if isinstance(event, RequestEvent)] == [_INSTRUCTIONS]
            assert observation["host"]["instructions"] == _INSTRUCTIONS
            monkeypatch.setenv("PATH", environment["PATH"])
            assert dict(os.environ) == environment
            with pytest.raises(ConnectionRefusedError):
                socket.create_connection(
                    ("127.0.0.1", urlsplit(observation["host"]["overrides"]["mcp_servers.daydream.url"]).port))
            outcomes[name] = (bound.accepted_result, bound.native_settled, bound.cleanup_complete, bound.closed, stop,
                              [event.structured_output for event in events if isinstance(event, ResultEvent)],
                              bound.budget.charged)
    finally:
        checked.set()
    accepted = {"final": {"ok": True}}
    assert outcomes == {
        "settled": (accepted, True, True, True, None, [accepted], 1),
        "failed exit": (accepted, False, True, True, "PROCESS_EXIT", [], 1),
        # A callback after revocation changes nothing; the binding may open another attempt.
        "revoked": (None, False, True, False, "STREAM_TRUNCATION", [None], 0),
        # Codex-owned starts after acceptance stay charged.
        "overrun": ({"final": {"ok": True, "shells": 2}}, False, True, True, "capacity_exhausted", [], 2),
        # Nothing was submitted or charged, and the endpoint's cleanup did not wait for the check.
        "ended during a check": (None, False, True, False, None, [], 0),
    }


_NATIVE_FAILURE = {"type": "item.completed", "item": {
    "id": "item_1", "type": "mcp_tool_call", "server": "daydream", "tool": "structured_output", "arguments": {},
    "result": None, "error": {"message": "tool call requires approval"}, "status": "failed"}}
_SHELL = {"type": "item.started", "item": {"type": "command_execution", "id": "shell", "command": "ls"}}
_PATCHED = {"type": "item.completed", "item": {"type": "file_change", "id": "patch", "file_path": "a.py"}}


@pytest.mark.parametrize(("lines", "code", "reason"), [
    # Codex's own error text is reported as what happened, and the binding stays retryable.
    ([_NATIVE_FAILURE], None, "Codex failed a host tool call itself before acceptance.*requires approval"),
    ([{"type": "turn.started"}], "native_readiness", "did not list"),
    # Codex-owned starts cannot be denied, so one past the allowance stops the invocation.
    ([_SHELL, _PATCHED], "capacity_exhausted", "allocation exhausted"),
    # The instructions travel in one argument, whose size the platform bounds.
    (OSError(errno.E2BIG, "Argument list too long"), None, "exceed this platform's single-argument size"),
])
async def test_bound_invocation_stops_report_what_happened(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, lines: list[dict[str, Any]] | OSError, code: str | None,
    reason: str,
) -> None:
    FakeClock(monotonic_value=100.0).install(monkeypatch)
    bound = _binding(1)
    spawn = {"side_effect": lines} if isinstance(lines, OSError) else {"return_value": make_mock_process(
        _jsonl({"type": "thread.started", "thread_id": "t"}, *lines))}
    request = make_request("stopped", output_schema={"type": "object"}, read_only=True,
                           review_instructions="policy", host_tools=bound)
    with patch("daydream.backends.driver.asyncio.create_subprocess_exec", **spawn), pytest.raises(
            (CodexError, HostToolFatal), match=reason) as stopped:
        await _collect(_codex().execute(tmp_path, request), [])
    assert (getattr(stopped.value, "code", None), bound.fatal_error) == (code, stopped.value if code else None)
    assert (bound.closed, bound.cleanup_complete, bound.possibly_accepted) == (code is not None, True, False)


async def test_codex_cleanup_expiry_preserves_primary_drain_error_and_recorded_evidence(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A second cleanup expiry cannot replace a completed turn's drain failure or evidence."""
    FakeClock(monotonic_value=10.0).install(monkeypatch)
    install_fake_cli_process(monkeypatch, "codex", lines=_jsonl(*_BASE_TURN), hang=True)
    patch_stall_when_blocked(monkeypatch)
    mock_term = AsyncMock(side_effect=ProcessCleanupTimeout("expired"))
    monkeypatch.setattr("daydream.backends.driver.terminate_process", mock_term)
    backend = _codex(terminal_drain_timeout_s=0.1, cleanup_timeout_s=0.25)
    recorder = make_recorder(tmp_path)
    with pytest.raises(CodexError, match="terminal_drain") as failure:
        async with recorder:
            await run_agent(backend, tmp_path, "synthetic lifecycle request", phase=DaydreamPhase.FIX)
    assert failure.value.retryable is False
    assert mock_term.call_args.kwargs["cleanup_timeout_s"] == 0.25
    trajectory = read_trajectory(recorder.path)
    assert trajectory["extra"]["partial"] is True
    attempts = trajectory["extra"]["subtrajectories"]
    assert len(attempts) == 1
    lifecycle = attempts[0]["backend_lifecycle"]
    assert (lifecycle["expired"], lifecycle["terminal_s"] is not None) == ("terminal_drain", True)
    agent_steps = [step for step in trajectory["steps"] if step["source"] == "agent"]
    assert any("Synthetic lifecycle response" in step.get("message", "") for step in agent_steps)
    assert any(step.get("metrics", {}).get("prompt_tokens") == 10 for step in agent_steps)
