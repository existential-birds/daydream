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
from daydream.backends.driver import CliProcess, LifecycleCollector, StreamStalledError
from daydream.backends.host_endpoint import McpHostEndpoint
from daydream.host_tools import HostToolBinding, HostToolFatal, UnsubmittedTurn
from daydream.process_teardown import ProcessCleanupTimeout
from daydream.review_budget import BudgetLedger
from tests.harness.codex_lifecycle_cli import LifecycleMode, install_codex_lifecycle_cli
from tests.harness.fake_cli_process import (
    FakeCliProcess,
    install_fake_cli_process,
    make_mock_process,
    make_request,
    patch_stall_when_blocked,
    wait_for_process_group_gone,
)
from tests.harness.fake_clock import FakeClock

if TYPE_CHECKING:
    from collections.abc import Callable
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


def _of[E](events: list[AgentEvent], kind: type[E]) -> list[E]:
    return [event for event in events if isinstance(event, kind)]


def _codex(**allowances: float) -> CodexBackend:
    execution = BackendExecutionInput.from_environment(dict(os.environ), backend="codex")
    return CodexBackend("fixture-model", execution_input=replace(execution, settings=CodexSettings(**allowances)))


@pytest.mark.parametrize(("mode", "category", "expected_metrics"), [
    ("completed_next_turn", None, 2), ("unfinished_next_turn", "TRANSPORT", 1), ("completed_chatter", "TIMEOUT", 1),
])
async def test_delayed_consumer_drains_finished_child_without_skipping_latest_turn(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, mode: str, category: str | None, expected_metrics: int,
) -> None:
    """Consumer latency cannot invent drain failure, hide latest-turn events, or unbind post-deadline chatter."""
    fake = FakeClock(monotonic_value=10.0).install(monkeypatch)
    tail: list[dict[str, Any]] = [{"type": "fixture.chatter"}] * 1100 if mode == "completed_chatter" else [
        {"type": "turn.started"}]
    if mode == "completed_next_turn":
        tail += [{"type": "item.completed", "item": {"type": "agent_message", "id": "next-final",
                                                     "text": "Latest public turn", "phase": "final_answer"}}, _TERMINAL]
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
    chatter = mode == "completed_chatter"
    assert snapshot is not None
    assert (error.category if error else None, error.retryable if error else None, "terminal_drain" in str(error),
            "child exit 0 observed" in str(error)) == (category, False if category else None, chatter, chatter)
    assert (snapshot.returncode, snapshot.terminal_s is not None, snapshot.expired, snapshot.stdout_eof) == (
        0, True, "terminal_drain" if chatter else None, not chatter)
    assert [(row.usage.input_tokens, row.usage.output_tokens) for row in seen if isinstance(row, UsageEvent)] == [
        (10, 5)] * expected_metrics
    texts = [row.text for row in seen if isinstance(row, TextEvent)]
    assert ("Synthetic lifecycle response" in texts, "Latest public turn" in texts, len(_of(seen, ResultEvent))) == (
        True, mode == "completed_next_turn", 1 if category is None else 0)
    assert (len(spawner.procs), spawner.procs[0].reaped) == (1, True)


@pytest.mark.parametrize(("mode", "stage"), [
    ("terminal_eof_live_child", "process_reap"),
    ("repeated_terminal", "terminal_drain"),  # repeated terminal events cannot extend the tail allowance
])
async def test_completed_codex_turn_has_bounded_failure_and_retains_evidence(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, mode: str, stage: str,
) -> None:
    """Drain/reap expiry retains public terminal metrics without reporting success; a second cleanup expiry
    cannot replace the primary drain failure."""
    fake = FakeClock(monotonic_value=10.0).install(monkeypatch)
    extra: list[dict[str, Any]] = [_TERMINAL, {"type": "thread.started", "thread_id": "synthetic-chatter"},
                                   _TERMINAL] if mode == "repeated_terminal" else []
    spawner = install_fake_cli_process(monkeypatch, "codex", lines=_jsonl(*_BASE_TURN, *extra), hang=True)
    seen_timeouts: list[float | None] = []
    mock_reap = AsyncMock(side_effect=TimeoutError)
    mock_term = AsyncMock(side_effect=ProcessCleanupTimeout("expired"))
    if mode == "repeated_terminal":
        seen_timeouts = patch_stall_when_blocked(monkeypatch)
        monkeypatch.setattr("daydream.backends.driver.terminate_process", mock_term)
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
        assert mock_term.call_args.kwargs["cleanup_timeout_s"] == 0.5
    else:
        assert mock_reap.call_args.args == (0.15,)
    (usage,) = _of(seen, UsageEvent)
    assert (_of(seen, TextEvent)[-1].text, usage.usage.input_tokens, usage.usage.output_tokens, _of(seen, ResultEvent),
            len(spawner.procs), spawner.procs[0].reaped) == (
        "Synthetic lifecycle response", 10, 5, [], 1, mode != "repeated_terminal")  # mocked cleanup reaps nothing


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
    """A real MCP peer: only an accepted submission with a zero exit is the settled result."""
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
            lc = LifecycleCollector(attempt=1, started_at=clock.monotonic()) if name == "settled" else None
            token = lc.bind() if lc is not None else None
            try:
                async with asyncio.timeout(30):
                    events, stop = await _host_attempt(tmp_path, name, bound, prompt, checking)
            finally:
                if token is not None:
                    LifecycleCollector.reset(token)
            if lc is not None:
                snap = lc.finalize()
                assert snap is not None
                assert snap.ready_s is not None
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
        "revoked": (None, False, True, False, "MISSING_OUTPUT", [None], 0),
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
        [event async for event in _codex().execute(tmp_path, request)]
    assert (getattr(stopped.value, "code", None), bound.fatal_error) == (code, stopped.value if code else None)
    assert (bound.closed, bound.cleanup_complete, bound.possibly_accepted) == (code is not None, True, False)


async def _assert_codex_fatal_beats_stall(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    bound = _binding(2)
    with monkeypatch.context() as ctx:
        install_fake_cli_process(ctx, "codex", lines=[], hang=True)
        orig_readline = CliProcess._readline  # noqa: SLF001 - inject fatal error when stdout read stalls

        async def _stall_after_fatal(self: CliProcess, stdout: asyncio.StreamReader,
                                     timeout_s: float | None) -> bytes:
            if timeout_s is None:
                return await orig_readline(self, stdout, timeout_s)
            bound.fail(HostToolFatal("host revoked", code="authority_closed"))
            raise StreamStalledError("codex", 60.0)

        ctx.setattr(CliProcess, "_readline", _stall_after_fatal)
        lc = LifecycleCollector(attempt=1, started_at=clock.monotonic())
        token = lc.bind()
        request = make_request("stall", output_schema={"type": "object"}, read_only=True,
                               review_instructions="policy", host_tools=bound)
        try:
            with pytest.raises(HostToolFatal, match="host revoked"):
                [event async for event in _codex().execute(tmp_path, request)]
        finally:
            LifecycleCollector.reset(token)
    snap = lc.finalize()
    assert snap is not None
    assert snap.expired is None


async def _assert_codex_process_start_stall(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    late_proc = FakeCliProcess([], hang=True)
    release = asyncio.Event()

    async def _late_exec(*_args: object, **_kwargs: object) -> FakeCliProcess:
        asyncio.get_running_loop().call_soon(release.set)
        await release.wait()
        return late_proc

    seen: list[float | None] = []
    with monkeypatch.context() as ctx:
        ctx.setattr("daydream.backends.driver.asyncio.create_subprocess_exec", _late_exec)
        orig_timeout = asyncio.timeout

        def _timeout(delay: float | None) -> asyncio.Timeout:
            if delay is not None and delay > 60.0:
                seen.append(delay)
                return orig_timeout(0.0)
            return orig_timeout(delay)

        ctx.setattr("daydream.backends.driver.asyncio.timeout", _timeout)
        lc = LifecycleCollector(attempt=1, started_at=clock.monotonic())
        token = lc.bind()
        try:
            with pytest.raises(StreamStalledError) as raised:
                [event async for event in _codex().execute(tmp_path, make_request("stall"))]
        finally:
            LifecycleCollector.reset(token)
    assert seen
    snap = lc.finalize()
    assert snap is not None
    assert (raised.value.stage, raised.value.pre_call, snap.expired) == (
        "launch_process_start", True, "launch_process_start")
    assert snap.process_started_s is not None
    assert late_proc.reaped


async def test_codex_launch_stalls_fatal_and_process_start(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    FakeClock(monotonic_value=100.0).install(monkeypatch)
    started = json.dumps({"type": "thread.started", "thread_id": "t"})
    turn_started = json.dumps({"type": "turn.started"})
    orig_start = McpHostEndpoint.start
    cases: tuple[tuple[list[str], bool, bool, str, bool], ...] = (
        ([], True, False, "launch_first_line", True),
        ([started], True, False, "launch_ready", True),
        ([started], True, True, "preterminal_stream", False),
        ([started, turn_started], True, True, "preterminal_stream", False),
        ([started, json.dumps({"type": "turn.completed"})], True, True, "terminal_drain", False),
        ([started], False, False, "preterminal_stream", False),
    )
    for rows, bound_flag, mark_ready, expected_stage, expected_pre_call in cases:
        with monkeypatch.context() as ctx:
            bound = _binding(2) if bound_flag else None
            if mark_ready:
                async def _start_ready(self: McpHostEndpoint) -> None:
                    await orig_start(self)
                    self.ready = True

                ctx.setattr(McpHostEndpoint, "start", _start_ready)
            install_fake_cli_process(ctx, "codex", lines=rows, hang=True)
            patch_stall_when_blocked(ctx)
            lc = LifecycleCollector(attempt=1, started_at=clock.monotonic())
            token = lc.bind()
            request = make_request("stall", output_schema={"type": "object"} if bound else None,
                                   read_only=bound is not None,
                                   review_instructions="policy" if bound else None, host_tools=bound)
            expected_exc = CodexError if expected_stage == "terminal_drain" else StreamStalledError
            try:
                with pytest.raises(expected_exc) as raised:
                    [event async for event in _codex().execute(tmp_path, request)]
            finally:
                LifecycleCollector.reset(token)
            snap = lc.finalize()
            assert snap is not None
            assert (snap.expired, snap.ready_s is not None) == (expected_stage, mark_ready)
            if isinstance(raised.value, StreamStalledError):
                assert (raised.value.stage, raised.value.pre_call) == (
                    expected_stage if expected_pre_call else None, expected_pre_call)
    await _assert_codex_fatal_beats_stall(tmp_path, monkeypatch)
    await _assert_codex_process_start_stall(tmp_path, monkeypatch)
