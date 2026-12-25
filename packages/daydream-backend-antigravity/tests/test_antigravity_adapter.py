"""The Antigravity adapter boundary, replayed from transcripts recorded on agy 1.5.15."""

from __future__ import annotations

import asyncio
import json
import os
from typing import TYPE_CHECKING, Any

import httpx2
import pytest
from agy_replay import AgyReplay, fixture_lines, install_agy, stall_when_blocked
from daydream_backend_antigravity import AntigravityBackend, AntigravityError
from mcp import ClientSession
from mcp.client.streamable_http import streamable_http_client

from daydream import clock
from daydream.backends import (
    AgentEvent,
    AgentRequest,
    BackendExecutionInput,
    ContinuationToken,
    DiagnosticEvent,
    HostToolOutput,
    JsonOutput,
    RequestEvent,
    ResultEvent,
    TextEvent,
    ToolResultEvent,
    ToolStartEvent,
    TurnEndEvent,
    UsageEvent,
    create_backend,
)
from daydream.backends.driver import CliProcess, LifecycleCollector, StreamStalledError
from daydream.host_tools import HostToolBinding, HostToolFatal, UnsubmittedTurn
from tests.harness.fake_cli_process import FakeCliProcess

if TYPE_CHECKING:
    from collections.abc import Awaitable, Callable
    from pathlib import Path

    from pydantic import JsonValue

    _Readline = Callable[[CliProcess, asyncio.StreamReader, float | None], Awaitable[bytes]]

_FORMAT = ("--input-format", "stream-json", "--output-format", "stream-json")
_SCHEMA: dict[str, JsonValue] = {
    "type": "object",
    "properties": {"bug_found": {"type": "boolean"}, "line": {"type": "integer"}, "summary": {"type": "string"}},
    "required": ["bug_found", "line", "summary"], "additionalProperties": False,
}
_CONVERSATION = "00000000-0000-4000-8000-000000000001"
_TRANSCRIPT = fixture_lines("read_only_host_tool.jsonl")
_INIT = _TRANSCRIPT[0]
# Recorded on exit 3 for an agent whose tool list names an unregistered tool.
_AGY_ERROR = ('AGY_ERROR: {"short_error":"failed to construct executor: failed to resolve components: unknown '
              'component: tool \\"call_mcp_tool\\" not found in registry","status":"UNKNOWN","error_code":2,'
              '"code_kind":"grpc","retryable":false,"error_id":"e-1"}')


def _backend(model: str | None = None, effort: str | None = None, **environment: str) -> AntigravityBackend:
    execution = BackendExecutionInput.from_environment({"PATH": os.environ["PATH"], **environment},
                                                       backend="antigravity")
    return AntigravityBackend(model, reasoning_effort=effort, execution_input=execution)


def _result(**fields: object) -> str:
    usage = {"input_tokens": 0, "output_tokens": 0, "thinking_tokens": 0, "cache_read_tokens": 0, "total_tokens": 0}
    return json.dumps({"event": "result", "result": {
        "conversation_id": _CONVERSATION, "response": "", "duration_seconds": 6.1, "num_turns": 1, "usage": usage,
        **fields}})


def _step(index: object, step_type: str, state: str, **fields: object) -> str:
    return json.dumps({"event": "step_update", "step_update": {
        "conversation_id": _CONVERSATION, "step_index": index, "state": state, "step_type": step_type, **fields}})


async def _events(backend: AntigravityBackend, cwd: Path, prompt: str, **options: Any) -> list[AgentEvent]:  # noqa: ANN401
    return [event async for event in backend.execute(cwd, AgentRequest(prompt, **options))]


async def test_entry_point_builds_the_adapter_with_run_owned_settings() -> None:
    """Regression: the plugin is unreachable by name, or ignores the run's execution input."""
    backend = create_backend("antigravity", execution_input=BackendExecutionInput.from_environment(
        {"DAYDREAM_FANOUT_CONCURRENCY": "3"}, backend="antigravity"))
    assert isinstance(backend, AntigravityBackend)
    assert backend.model == "antigravity"
    assert (backend.capabilities.host_tools, backend.capabilities.fanout_concurrency) == (True, 3)
    assert "MCP server `daydream`" in (backend.capabilities.search_guidance or "")


async def test_recorded_read_only_turn_becomes_events_and_per_step_usage(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path,
) -> None:
    """The recorded transcript maps to native tool events, streamed text and one usage record per step.

    Regressions: charging the cumulative ``result.usage`` again, inventing a cost, sending the prompt
    through argv, running the default agent, leaving the per-run directory behind, or waiting for EOF
    on a stderr pipe a descendant still holds open after the child exits.
    """
    replay = install_agy(monkeypatch, _TRANSCRIPT, stderr_held_open=True)
    events = await _events(_backend(), tmp_path, "Review calc.py", read_only=True)

    version_check, invocation = replay.spawner.argvs
    assert version_check == ("agy", "--version")
    assert invocation == ("agy", *_FORMAT, "--add-dir", str(replay.run_dirs[0]), "--agent", "daydream-review")
    stdin = replay.spawner.procs[1].stdin
    assert stdin.closed
    assert stdin.data.endswith(b"\n")
    assert stdin.data.count(b"\n") == 1
    assert json.loads(stdin.data) == {"event": "user", "message": {"content": "Review calc.py"}}
    assert replay.spawner.kwargs[1]["cwd"] == str(tmp_path)
    assert set(replay.run_files[0]) == {".agents/agents/daydream-review.md", ".agents/hooks.json", "guard-policy.json"}
    assert not replay.run_dirs[0].exists()

    request = events[0]
    assert isinstance(request, RequestEvent)
    assert request.model_name is None
    assert (request.controls.read_only, request.controls.resumed, request.controls.tool_count,
            request.controls.native_schema, request.controls.host_tools, request.controls.isolation) == (
        True, False, 4, False, False, "run_directory")
    version = next(event for event in events if isinstance(event, DiagnosticEvent))
    assert (version.code, version.metadata) == (
        "antigravity_cli_version", {"observed": "1.5.15", "verified": "1.5.15", "newer_than_verified": False})

    descriptor = {"Path": "/agy-home/.gemini/antigravity-cli/mcp/daydream/submit_review.json"}
    submission = {"Arguments": {"verdict": "bug"}, "ServerName": "daydream", "ToolName": "submit_review"}
    assert [(event.id, event.name, event.input) for event in events if isinstance(event, ToolStartEvent)] == [
        ("step-2", "read_file", descriptor), ("step-4", "read_file", {"Path": "/run-root/run/calc.py"}),
        ("step-6", "read_file", {"Path": "/run-root/ws/calc.py"}), ("step-8", "call_mcp_tool", submission)]
    assert [(event.id, event.output, event.is_error, event.status)
            for event in events if isinstance(event, ToolResultEvent)] == [
        ("step-2", "1 lines, 183 bytes", False, "done"), ("step-4", "file does not exist", True, "error"),
        ("step-6", "2 lines, 32 bytes", False, "done"), ("step-8", "accepted", False, "done")]
    # Evidence pairs each generation with its own usage and the tool step it requested: a text-less
    # response's usage follows the call that opens its turn, and the turn closes after that call's result.
    order = [f"{type(event).__name__[:-5]}:{event.id if isinstance(event, ToolStartEvent) else event.message_id}"
             for event in events if isinstance(event, ToolStartEvent | UsageEvent | TurnEndEvent)]
    assert order == [f"{kind}:step-{step}" for step in (1, 3, 5, 7) for kind, step in (
        ("ToolStart", step + 1), ("Usage", step), ("TurnEnd", step))] + ["Usage:step-9", "TurnEnd:step-9"]
    assert [event.duration_ms for event in events if isinstance(event, TurnEndEvent)][-1] == 3227.32
    # The final message streamed as deltas, so the terminal response is not repeated.
    assert [event.text for event in events if isinstance(event, TextEvent)] == ["I have", "\n"]

    usages = [event for event in events if isinstance(event, UsageEvent)]
    # Exactly the recorded cumulative result.usage, charged once per step and never again as a total. agy
    # reports cache reads apart from input_tokens, so the prompt size is their sum.
    assert (sum(event.usage.input_tokens or 0 for event in usages),
            sum(event.usage.output_tokens or 0 for event in usages),
            sum(event.usage.cached_tokens or 0 for event in usages)) == (11103 + 3197, 311, 3197)
    assert {(event.scope, event.cost_usd, event.model_name, event.usage.reasoning_tokens) for event in usages} == {
        ("turn", None, "gemini-3.8-flash-low", 0)}

    result = events[-1]
    assert isinstance(result, ResultEvent)
    assert (result.structured_output, result.session_id, result.model_name, result.duration_ms) == (
        None, _CONVERSATION, "gemini-3.8-flash-low", 14150.832)
    assert result.continuation == ContinuationToken("antigravity", {"conversation_id": _CONVERSATION})


async def test_mutating_turns_pass_native_controls_and_return_schema_output(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path,
) -> None:
    """A mutating turn resumes, selects model/effort/home and returns agy's schema output.

    Regressions: a dedicated agy home read from process globals or not applied, the version check
    repeated per invocation, a mutating turn without the permission flag, a schema turn without agy's
    ``finish`` tool (live, it loops and returns no structured output), or ``persist_session=False``
    resuming or handing back a continuation.
    """
    structured = fixture_lines("structured_output.jsonl")
    replay = install_agy(monkeypatch, structured, structured)
    home = tmp_path / "agy-home"
    monkeypatch.setenv("DAYDREAM_ANTIGRAVITY_HOME", "/ambient-home-must-not-be-read")
    backend = _backend("gemini-3.8-pro", "low", HOME="/operator-home", DAYDREAM_ANTIGRAVITY_HOME=str(home))
    token = ContinuationToken("antigravity", {"conversation_id": "previous"})

    events = await _events(backend, tmp_path, "Fix calc.py", output=JsonOutput(_SCHEMA), continuation=token)
    ephemeral = await _events(backend, tmp_path, "Again", continuation=token, persist_session=False)

    resumed, fresh = replay.invocations
    assert len(replay.spawner.argvs) == 3  # one version check for the backend instance
    assert resumed == (
        "agy", *_FORMAT, "--model", "gemini-3.8-pro", "--effort", "low", "--add-dir", str(replay.run_dirs[0]),
        "--agent", "daydream-edit", "--json-schema", json.dumps(_SCHEMA, separators=(",", ":")),
        "--conversation", "previous", "--dangerously-skip-permissions")
    assert fresh == ("agy", *_FORMAT, "--model", "gemini-3.8-pro", "--effort", "low", "--add-dir",
                     str(replay.run_dirs[1]), "--agent", "daydream-edit", "--dangerously-skip-permissions")
    assert [kwargs["env"]["HOME"] for kwargs in replay.spawner.kwargs] == [str(home)] * 3
    # agy returns schema output through its finish tool, so only the schema turn lists and allows it.
    for files, listed in zip(replay.run_files, (True, False), strict=True):
        assert ("  - finish\n" in files[".agents/agents/daydream-edit.md"]) is listed
        assert ("finish" in json.loads(files["guard-policy.json"])["allowed"]) is listed

    request, result = events[0], events[-1]
    assert isinstance(request, RequestEvent)
    assert isinstance(result, ResultEvent)
    assert (request.session_id, request.controls.resumed, request.reasoning_effort) == ("previous", True, "low")
    assert result.structured_output == {"bug_found": True, "line": 2, "summary": "add subtracts"}
    assert result.continuation == ContinuationToken(
        "antigravity", {"conversation_id": "00000000-0000-4000-8000-000000000002"})
    # Nothing streamed, so the terminal response is the turn's only text.
    assert [event.text for event in events if isinstance(event, TextEvent)] == [
        '{"bug_found":true,"line":2,"summary":"add subtracts"}\n']
    last = ephemeral[-1]
    assert isinstance(last, ResultEvent)
    assert last.continuation is None
    assert last.structured_output is None


@pytest.mark.parametrize(("version", "refusal"), [
    ("1.5.14", "older than the verified floor"),
    ("agy 1.5.15 (stable)", "did not report a bare X.Y.Z"),
    (None, "could not be started"),
    ("1.6.0", None),
])
async def test_version_floor_is_checked_before_the_first_invocation(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, version: str | None, refusal: str | None,
) -> None:
    """Builds below 1.5.15, or unidentifiable ones, are a non-retryable configuration refusal; newer ones proceed.

    Regression: agy's background updater changes the build between runs, so an unverified older
    contract must stop before any prompt is sent, and a newer one must be visible in evidence.
    """
    replay = install_agy(monkeypatch, _TRANSCRIPT, version=version or "")
    if version is None:
        async def missing(*_args: object, **_kwargs: object) -> None:
            raise FileNotFoundError("agy")

        monkeypatch.setattr("daydream.backends.driver.asyncio.create_subprocess_exec", missing)
    backend = _backend()
    if refusal is None:
        events = await _events(backend, tmp_path, "Review", read_only=True)
        (diagnostic,) = (event for event in events if isinstance(event, DiagnosticEvent))
        assert diagnostic.metadata == {"observed": "1.6.0", "verified": "1.5.15", "newer_than_verified": True}
        assert isinstance(events[-1], ResultEvent)
        return
    with pytest.raises(AntigravityError, match=refusal) as raised:
        await _events(backend, tmp_path, "Review", read_only=True)
    assert "requires agy 1.5.15 or newer" in str(raised.value)
    assert (raised.value.category, raised.value.retryable) == ("AUTH_CONFIG", False)
    assert replay.invocations == []


@pytest.mark.parametrize(("script", "expected"), [
    pytest.param(([_result(status="ERROR", error="interrupted")], 1, ["error: interrupted"]),
                 ("CANCELLED", False, "interrupted"), id="interrupt"),
    pytest.param(([_result(status="ERROR", error="authentication failed or timed out")], 1,
                  ["Sign in at https://accounts.example/o/oauth2/auth"]),
                 ("AUTH_CONFIG", False, "DAYDREAM_ANTIGRAVITY_HOME"), id="no-credentials"),
    pytest.param(([], 3, [_AGY_ERROR]), ("PROCESS_EXIT", False, "unknown component"), id="startup-not-retryable"),
    pytest.param(([], 3, [_AGY_ERROR.replace('"retryable":false', '"retryable":true')]),
                 ("PROCESS_EXIT", True, "return code 3"), id="startup-retryable"),
    # Stderr is diagnostic-only: an over-limit line is noted and discarded, never a transport failure.
    pytest.param(([], 3, ["x" * 70_000]), ("PROCESS_EXIT", False, "exceeded stream limit"), id="oversized-stderr"),
    pytest.param((_TRANSCRIPT[:5], 0, None), ("TRANSPORT", None, "without a terminal result"), id="truncated"),
    pytest.param(([_INIT, _result(status="ERROR", error="quota exhausted")], 0, None),
                 ("TRANSPORT", False, "quota exhausted"), id="error-status"),
    pytest.param(([_TRANSCRIPT[-1]], 0, None), ("TRANSPORT", False, "did not succeed"), id="success-without-init"),
    pytest.param(([_INIT.replace("daydream-review", "default"), *_TRANSCRIPT[1:]], 0, None),
                 ("TRANSPORT", False, "custom agent"), id="default-agent"),
    pytest.param((_TRANSCRIPT[1:], 0, None), ("TRANSPORT", False, "before naming its agent"), id="step-before-init"),
])
async def test_unsuccessful_turns_are_classified_and_cleaned_up(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, script: tuple[list[str], int, list[str] | None],
    expected: tuple[str, bool | None, str],
) -> None:
    """Only SUCCESS from the Daydream agent with a zero exit completes; every other ending raises its class.

    Regressions: an interrupt or missing sign-in retried as a transient failure, agy's own ``retryable``
    verdict ignored, a truncated stream or the default agent reported as a completed turn.
    """
    (lines, exit_code, stderr), (category, retryable, message) = script, expected
    replay = install_agy(monkeypatch, lines, exit_code=exit_code, stderr_lines=stderr)
    with pytest.raises(AntigravityError, match=message) as raised:
        await _events(_backend(), tmp_path, "Review", read_only=True)
    assert (raised.value.category, getattr(raised.value, "retryable", None)) == (category, retryable)
    assert replay.spawner.procs[1].reaped
    assert not replay.run_dirs[0].exists()


async def test_a_result_without_stream_close_is_not_retried(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """A stall after the terminal result is a non-retryable timeout, unlike a stall before it.

    Regression: the shared stall error is retryable, so a mutating turn that finished its edits but
    whose output pipe stayed open would be run a second time.
    """
    orig_readline = CliProcess._readline  # noqa: SLF001 - restored before post-ready stall replay
    replay = install_agy(
        monkeypatch, [_INIT.replace("daydream-review", "daydream-edit"), _result(status="SUCCESS")], hang=True)
    stall_when_blocked(monkeypatch)
    with pytest.raises(AntigravityError, match="did not close its output") as raised:
        await _events(_backend(), tmp_path, "Fix calc.py")
    assert (raised.value.category, raised.value.retryable) == ("TIMEOUT", False)
    assert replay.spawner.procs[1].reaped
    assert not replay.run_dirs[0].exists()
    await _assert_agy_launch_stalls(monkeypatch, tmp_path, orig_readline)


async def _drain_agy(backend: AntigravityBackend, tmp_path: Path, request: AgentRequest) -> None:
    async for _ in backend.execute(tmp_path, request):
        pass


async def _assert_agy_post_ready_stall(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, orig_readline: _Readline, *, feed_init: bool,
) -> None:
    binding = HostToolBinding(deadline=clock.monotonic() + 30, accept=lambda value: value)
    entered, ready_event = asyncio.Event(), asyncio.Event()
    if feed_init:
        monkeypatch.setattr(CliProcess, "_readline", orig_readline)
    else:
        async def _stall_on_ready(self: CliProcess, stdout: asyncio.StreamReader, timeout_s: float | None) -> bytes:
            if timeout_s is None:
                return await orig_readline(self, stdout, timeout_s)
            entered.set()
            await ready_event.wait()
            raise StreamStalledError(self.cli, timeout_s)

        monkeypatch.setattr(CliProcess, "_readline", _stall_on_ready)
    replay = install_agy(monkeypatch, [], hang=True)
    lc = LifecycleCollector(attempt=1, started_at=clock.monotonic())
    token = lc.bind()
    request = AgentRequest("Review", output=HostToolOutput(_SCHEMA, binding), read_only=True,
                           instructions="HOST POLICY")
    try:
        turn = asyncio.create_task(_drain_agy(_backend(), tmp_path, request))
        await (replay.spawner.wait_for_read(1) if feed_init else entered.wait())
        server = json.loads(replay.run_files[0][".agents/mcp_config.json"])["mcpServers"]["daydream"]
        async with (
            httpx2.AsyncClient(headers=server["headers"], timeout=30.0) as http_client,
            streamable_http_client(server["url"], http_client=http_client) as (read, write),
            ClientSession(read, write) as session,
        ):
            await session.initialize()
            assert [tool.name for tool in (await session.list_tools()).tools] == ["structured_output"]
        if feed_init:
            stall_when_blocked(monkeypatch)
            replay.spawner.procs[1].stdout.feed_data((_INIT + "\n").encode())
        else:
            ready_event.set()
        with pytest.raises(StreamStalledError) as raised:
            await turn
    finally:
        LifecycleCollector.reset(token)
    snap = lc.finalize()
    assert snap is not None
    assert (snap.expired, raised.value.stage, raised.value.pre_call) == ("preterminal_stream", None, False)
    assert snap.ready_s is not None
    assert (snap.first_line_s is not None) is feed_init
    if feed_init and snap.first_line_s is not None:
        assert 0.0 <= snap.ready_s <= snap.first_line_s <= snap.elapsed_s


async def _assert_agy_fatal_beats_stall(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, orig_readline: _Readline,
) -> None:
    binding = HostToolBinding(deadline=clock.monotonic() + 30, accept=lambda value: value)
    install_agy(monkeypatch, [], hang=True)

    async def _stall_after_fatal(self: CliProcess, stdout: asyncio.StreamReader, timeout_s: float | None) -> bytes:
        if timeout_s is None:
            return await orig_readline(self, stdout, timeout_s)
        binding.fail(HostToolFatal("host revoked", code="authority_closed"))
        raise StreamStalledError("agy", 60.0)

    monkeypatch.setattr(CliProcess, "_readline", _stall_after_fatal)
    lc = LifecycleCollector(attempt=1, started_at=clock.monotonic())
    token = lc.bind()
    try:
        with pytest.raises(HostToolFatal, match="host revoked"):
            await _events(_backend(), tmp_path, "Review", read_only=True,
                          output=HostToolOutput(_SCHEMA, binding), instructions="HOST POLICY")
    finally:
        LifecycleCollector.reset(token)
    snap = lc.finalize()
    assert snap is not None
    assert snap.expired is None


async def _assert_agy_launch_stalls(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, orig_readline: _Readline,
) -> None:
    for lines, bound_flag, expected_stage in (
        ([], False, "launch_first_line"),
        ([_INIT], True, "launch_ready"),
    ):
        with monkeypatch.context() as ctx:
            lc = LifecycleCollector(attempt=1, started_at=clock.monotonic())
            token = lc.bind()
            binding = (HostToolBinding(deadline=clock.monotonic() + 30, accept=lambda value: value)
                       if bound_flag else None)
            install_agy(ctx, lines, hang=True)
            stall_when_blocked(ctx)
            opts = ({"output": HostToolOutput(_SCHEMA, binding), "instructions": "HOST POLICY"}
                    if binding is not None else {})
            try:
                with pytest.raises(StreamStalledError) as raised:
                    await _events(_backend(), tmp_path, "Review", read_only=True, **opts)
            finally:
                LifecycleCollector.reset(token)
            snap = lc.finalize()
            assert snap is not None
            assert (snap.expired, snap.ready_s) == (expected_stage, None)
            assert (raised.value.stage, raised.value.pre_call) == (expected_stage, True)
    for feed_init in (True, False):
        with monkeypatch.context() as ctx:
            await _assert_agy_post_ready_stall(ctx, tmp_path, orig_readline, feed_init=feed_init)
    with monkeypatch.context() as ctx:
        await _assert_agy_fatal_beats_stall(ctx, tmp_path, orig_readline)
    await _assert_agy_process_start_and_drain_stalls(monkeypatch, tmp_path, orig_readline)


async def _assert_agy_process_start_and_drain_stalls(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, orig_readline: _Readline,
) -> None:
    await _assert_agy_process_start_stall(monkeypatch, tmp_path, orig_readline)
    await _assert_agy_drain_after_ready(monkeypatch, tmp_path, orig_readline)


async def _assert_agy_process_start_stall(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, orig_readline: _Readline,
) -> None:
    late_proc = FakeCliProcess([], hang=True)
    release = asyncio.Event()
    calls = 0

    async def _late_agy(*args: str, **_kwargs: object) -> FakeCliProcess:
        nonlocal calls
        calls += 1
        if calls == 1 and "--version" in args:
            return FakeCliProcess(["1.5.15"])
        asyncio.get_running_loop().call_soon(release.set)
        await release.wait()
        return late_proc

    seen: list[float | None] = []
    with monkeypatch.context() as ctx:
        ctx.setattr(CliProcess, "_readline", orig_readline)
        ctx.setattr("daydream.backends.driver.asyncio.create_subprocess_exec", _late_agy)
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
                await _events(_backend(), tmp_path, "Review", read_only=True)
        finally:
            LifecycleCollector.reset(token)
    assert seen
    snap = lc.finalize()
    assert snap is not None
    assert (raised.value.stage, raised.value.pre_call, snap.expired) == (
        "launch_process_start", True, "launch_process_start")
    assert snap.process_started_s is not None
    assert late_proc.reaped


async def _assert_agy_drain_after_ready(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, orig_readline: _Readline,
) -> None:
    # Terminal drain after tools/list (before any agent_response/tool step) still stamps ready_s.
    with monkeypatch.context() as ctx:
        ctx.setattr(CliProcess, "_readline", orig_readline)
        binding = HostToolBinding(deadline=clock.monotonic() + 30, accept=lambda value: value)
        replay = install_agy(ctx, [], hang=True)
        lc2 = LifecycleCollector(attempt=2, started_at=clock.monotonic())
        token2 = lc2.bind()
        request = AgentRequest("Review", output=HostToolOutput(_SCHEMA, binding), read_only=True,
                               instructions="HOST POLICY")
        try:
            turn = asyncio.create_task(_drain_agy(_backend(), tmp_path, request))
            await replay.spawner.wait_for_read(1)
            server = json.loads(replay.run_files[0][".agents/mcp_config.json"])["mcpServers"]["daydream"]
            async with (
                httpx2.AsyncClient(headers=server["headers"], timeout=30.0) as http_client,
                streamable_http_client(server["url"], http_client=http_client) as (read, write),
                ClientSession(read, write) as session,
            ):
                await session.initialize()
                assert [tool.name for tool in (await session.list_tools()).tools] == ["structured_output"]
            stall_when_blocked(ctx)
            replay.spawner.procs[1].stdout.feed_data((f"{_INIT}\n{_result(status='SUCCESS')}\n").encode())
            with pytest.raises(AntigravityError, match="did not close its output"):
                await turn
        finally:
            LifecycleCollector.reset(token2)
    snap2 = lc2.finalize()
    assert snap2 is not None
    assert snap2.expired == "terminal_drain"
    assert snap2.ready_s is not None


async def test_shapes_outside_the_recorded_contract_are_reported_not_interpreted(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path,
) -> None:
    """Unknown or malformed stream shapes become one parser-coverage diagnostic and no invented events.

    Regression: a newer agy build adding shapes must neither crash the turn nor be guessed into
    tool calls or usage; a completed tool step whose start was never seen still correlates.
    """
    tool = {"name": "list_dir", "parameters": {"DirectoryPath": "."}}
    replay = install_agy(monkeypatch, [
        _INIT, "", "not json", '["event"]', '{"event":"notice","notice":{"text":"update available"}}',
        _step(1, "planning", "DONE"),
        _step(2, "tool", "PAUSED", tool_name="list_dir", tool_info=tool),
        _step(3, "tool", "DONE", tool_info={"parameters": {}}),
        _step("4", "tool", "DONE", tool_name="list_dir", tool_info=tool),
        _step(5, "agent_response", "DONE", usage={"input_tokens": "many", "output_tokens": 1}),
        _step(6, "tool", "DONE", tool_name="list_dir", tool_info=tool, duration_seconds=True),
        _result(status="SUCCESS", denied_actions=[{"action": "shell", "display_name": "Shell"}]),
        _step(7, "finish", "DONE"),
    ])
    events = await _events(_backend(), tmp_path, "Review", read_only=True)

    diagnostics = {event.code: event.metadata for event in events if isinstance(event, DiagnosticEvent)}
    assert diagnostics["antigravity_parser_coverage"] == {"reasons": {
        "non_json_line": 1, "malformed_event": 1, "unknown_event": 1, "unknown_step_type": 1,
        "unknown_tool_state": 1, "malformed_step": 2, "malformed_usage": 1, "event_after_result": 1},
        "unrecognized": ["event:notice", "step_type:planning"]}
    # Without host tools an agy-side denial is evidence, not a failed turn.
    assert diagnostics["antigravity_denied_actions"] == {"actions": {"shell": 1}, "total": 1}
    assert [(type(event).__name__, event.id) for event in events
            if isinstance(event, ToolStartEvent | ToolResultEvent)] == [
        ("ToolStartEvent", "step-6"), ("ToolResultEvent", "step-6")]
    assert not any(isinstance(event, UsageEvent) for event in events)
    assert isinstance(events[-1], ResultEvent)
    assert replay.spawner.procs[1].reaped


async def test_unsupported_requests_start_no_process(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """Host tools need a fresh read-only turn, and instructions need host tools, before agy is launched.

    Regression: a mutating or resumed host-tool turn, or instructions dropped silently without host
    tools, would run the model outside the committed-review boundary.
    """
    replay = install_agy(monkeypatch, _TRANSCRIPT)
    backend = _backend()
    binding = HostToolBinding(deadline=clock.monotonic() + 30, accept=lambda value: value)
    token = ContinuationToken("antigravity", {"conversation_id": "previous"})
    host = HostToolOutput(_SCHEMA, binding)
    unsupported: tuple[dict[str, Any], ...] = (
        {"output": host}, {"output": host, "read_only": True, "continuation": token}, {"instructions": "policy"})
    for arguments in unsupported:
        with pytest.raises(ValueError, match=r"fresh read-only invocation|only with host tools"):
            await _events(backend, tmp_path, "Review", **arguments)
    assert replay.spawner.argvs == []
    assert binding.schema is None


async def _host_turn(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, binding: HostToolBinding, lines: list[str], *,
    list_tools: bool, submission: dict[str, Any] | None,
) -> tuple[AgyReplay, list[AgentEvent], asyncio.Task[None]]:
    """Run one host-tool invocation while a scripted MCP client plays agy against the per-run config."""
    replay = install_agy(monkeypatch, [], hang=True)
    events: list[AgentEvent] = []
    request = AgentRequest("Review calc.py", output=HostToolOutput(_SCHEMA, binding), read_only=True,
                           instructions="HOST POLICY")

    async def consume() -> None:
        async for event in _backend().execute(tmp_path, request):
            events.append(event)  # noqa: PERF401 - events before a failure are asserted

    turn = asyncio.create_task(consume())
    await replay.spawner.wait_for_read(1)
    server = json.loads(replay.run_files[0][".agents/mcp_config.json"])["mcpServers"]["daydream"]
    if list_tools:
        async with (
            httpx2.AsyncClient(headers=server["headers"], timeout=30.0) as http_client,
            streamable_http_client(server["url"], http_client=http_client) as (read, write),
            ClientSession(read, write) as session,
        ):
            await session.initialize()
            assert [tool.name for tool in (await session.list_tools()).tools] == ["structured_output"]
            if submission is not None:
                # agy forwards any ToolName unvalidated: a wrong name is a correctable rejection, not a fatal.
                wrong = await session.call_tool("daydream:structured_output", submission)
                assert wrong.is_error
                assert "call one of these by its exact name: structured_output" in str(wrong.content)
                assert not (await session.call_tool("structured_output", submission)).is_error
    replay.spawner.procs[1].finish(lines)
    return replay, events, turn


async def test_host_tool_turn_settles_on_the_accepted_submission(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path,
) -> None:
    """The host-accepted submission is the result, settled after SUCCESS, EOF, zero exit and cleanup.

    Regressions: the bearer reaching argv, stdin or the child environment; instructions outside the
    agent file; agy-owned tool starts left uncharged or the host's own call charged twice.
    """
    accepted: list[Any] = []

    def accept(value: object) -> dict[str, Any]:
        accepted.append(value)
        return {"accepted": True}

    binding = HostToolBinding(deadline=clock.monotonic() + 30, accept=accept)
    lifecycle = LifecycleCollector(attempt=1, started_at=clock.monotonic())
    bound = lifecycle.bind()
    try:
        submission = {"bug_found": True, "line": 2, "summary": "add subtracts"}
        replay, events, turn = await _host_turn(
            monkeypatch, tmp_path, binding, _TRANSCRIPT, list_tools=True, submission=submission)
        await turn
    finally:
        LifecycleCollector.reset(bound)

    result = events[-1]
    assert isinstance(result, ResultEvent)
    assert (result.structured_output, accepted) == ({"accepted": True}, [submission])
    assert (binding.native_settled, binding.cleanup_complete) == (True, True)
    # The rejected and accepted host calls and agy's three own reads; the transcript's host call is not charged again.
    assert (binding.calls, binding.rejections, binding.budget.charged) == (2, 1, 5)
    snapshot = lifecycle.finalize()
    assert snapshot is not None
    assert (snapshot.backend, snapshot.returncode, snapshot.stdout_eof,
            snapshot.ready_s is not None, snapshot.terminal_s is not None) == ("antigravity", 0, True, True, True)

    (argv,) = replay.invocations
    assert argv == ("agy", *_FORMAT, "--add-dir", str(replay.run_dirs[0]), "--agent", "daydream-review",
                    "--settings", '{"permissions":{"allow":["mcp(daydream/*)"]}}')
    files, environment = replay.run_files[0], replay.spawner.kwargs[1]["env"]
    bearer = json.loads(files[".agents/mcp_config.json"])["mcpServers"]["daydream"]["headers"]["Authorization"]
    token = bearer.removeprefix("Bearer ")
    assert token not in ("", bearer)
    exposed = (*argv, *environment.values(), replay.spawner.procs[1].stdin.data.decode(),
               *(text for name, text in files.items() if name != ".agents/mcp_config.json"))
    assert not any(token in text for text in exposed)
    assert "127.0.0.1" in environment["NO_PROXY"].split(",")
    agent = files[".agents/agents/daydream-review.md"]
    assert "# System Prompt\n\nHOST POLICY\n\nHost tools are served" in agent
    assert "  - call_mcp_tool" not in agent
    request = events[0]
    assert isinstance(request, RequestEvent)
    assert request.system_prompt == "HOST POLICY"
    assert (request.controls.host_tools, request.controls.native_schema) == (True, False)
    assert not replay.run_dirs[0].exists()


@pytest.mark.parametrize(("list_tools", "fixture", "error", "message"), [
    pytest.param(False, "read_only_host_tool.jsonl", HostToolFatal, "did not list the host tools", id="not-ready"),
    pytest.param(True, "denied_mcp_call.jsonl", AntigravityError, "denied a host tool call", id="denied-action"),
    pytest.param(True, "read_only_host_tool.jsonl", UnsubmittedTurn, "without an accepted", id="unsubmitted"),
])
async def test_host_tool_turn_without_acceptance_fails(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, *, list_tools: bool, fixture: str, error: type[Exception],
    message: str,
) -> None:
    """A SUCCESS turn is not a review: unlisted tools, an agy-side MCP denial or no submission each fail.

    Regression: agy exits 0 with ``status: SUCCESS`` when it auto-denies the host call, so trusting the
    status alone would report an empty review as complete.
    """
    binding = HostToolBinding(deadline=clock.monotonic() + 30, accept=lambda value: value)
    replay, events, turn = await _host_turn(
        monkeypatch, tmp_path, binding, fixture_lines(fixture), list_tools=list_tools, submission=None)
    with pytest.raises(error, match=message) as raised:
        await turn
    assert not binding.native_settled
    assert not binding.accepted
    assert getattr(raised.value, "code", None) == ("native_readiness" if error is HostToolFatal else None)
    # Only the unsubmitted turn reaches its terminal event; the others stop before any result.
    assert isinstance(events[-1], ResultEvent) is (error is UnsubmittedTurn)
    assert replay.spawner.procs[1].reaped
    assert not replay.run_dirs[0].exists()


async def test_cancelling_a_turn_reaps_its_process_and_removes_its_run_directory(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path,
) -> None:
    """Cancelling one stream terminates only that invocation's process and deletes its private directory.

    Regression: a cancelled attempt leaving agy running or its policy and bearer directory on disk.
    """
    replay = install_agy(monkeypatch, [_INIT], hang=True)
    turn = asyncio.create_task(_events(_backend(), tmp_path, "Review", read_only=True))
    await replay.spawner.wait_for_read(1)
    assert replay.run_dirs[0].exists()
    turn.cancel()
    with pytest.raises(asyncio.CancelledError):
        await turn
    process = replay.spawner.procs[1]
    assert process.terminate_calls == 1
    assert process.reaped
    assert not replay.run_dirs[0].exists()
