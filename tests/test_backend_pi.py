"""Drive PiBackend.execute through canned JSONL, a scripted host-tool peer and a real child process."""

from __future__ import annotations

import asyncio
import json
import os
import sys
from pathlib import Path
from typing import TYPE_CHECKING, Any, cast
from unittest.mock import AsyncMock, patch

import httpx
import pytest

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
    ToolResultEvent,
    TurnEndEvent,
    UsageEvent,
)
from daydream.backends.driver import StreamStalledError
from daydream.backends.pi import PiBackend, PiError
from daydream.backends.pi_hosted import UnsupportedHostedPolicy, check_hosted_request
from daydream.evidence.journal import read_document_view
from daydream.evidence.models import DaydreamPhase
from daydream.host_tools import HostToolBinding, UnsubmittedTurn
from daydream.retry import classify_failure
from daydream.review_budget import BudgetExhausted
from tests.harness.fake_cli_process import FakeCliProcess, install_fake_cli_process, patch_stall_when_blocked
from tests.harness.pi_replay import make_mock_process, make_mock_process_from_fixture
from tests.harness.process_replay import replay_process
from tests.harness.trajectory import make_recorder
from tools.harbor_export.harbor import export_views

if TYPE_CHECKING:
    from collections.abc import AsyncIterator

    from pydantic import JsonValue

_SPAWN = "daydream.backends.driver.asyncio.create_subprocess_exec"
_SCHEMA: dict[str, JsonValue] = {"type": "object", "properties": {"answer": {"type": "string"}}, "required": ["answer"]}


def _row(kind: str, **fields: object) -> str:
    return json.dumps({"type": kind, **fields})


def _turn(stop: str = "stop", **message: object) -> list[str]:
    return [_row("turn_start"), _row("turn_end", message={"role": "assistant", "stopReason": stop, **message})]


def _submission(answer: str, *, call_id: str = "submit", error: bool = False) -> list[str]:
    call = {"type": "toolCall", "id": call_id, "name": "structured_output", "arguments": {"answer": answer}}
    return [_row("message_end", message={"role": "assistant", "content": [call], "stopReason": "toolUse"}),
            _row("tool_execution_start", toolCallId=call_id, toolName="structured_output", args=call["arguments"]),
            _row("tool_execution_end", toolCallId=call_id, toolName="structured_output", isError=error,
                 result={"content": [{"type": "text", "text": "ok"}], "details": call["arguments"]})]


async def _run(backend: PiBackend, lines: list[str], request: AgentRequest | str = "p", *,
               returncode: int = 0, cwd: Path = Path("/tmp")) -> tuple[list[AgentEvent], AsyncMock]:
    process = make_mock_process(lines)
    process.returncode = process.wait.return_value = returncode
    return await replay_process(backend, process, cwd, request)


async def _collect(stream: AsyncIterator[AgentEvent], observed: list[AgentEvent]) -> None:
    """Drain *stream* into *observed*, keeping what arrived before a failure."""
    async for event in stream:
        observed.append(event)  # noqa: PERF401 - events before the raise must survive it


@pytest.fixture
def pi_workspace(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """A workspace whose ``.pi/settings.json`` selects a default model, with an isolated agent dir."""
    (tmp_path / ".pi").mkdir()
    (tmp_path / ".pi/settings.json").write_text('{"defaultProvider": "openai", "defaultModel": "gpt-5.6-luna"}')
    monkeypatch.setenv("PI_CODING_AGENT_DIR", str(tmp_path / "pi-agent"))
    for name in ("PI_PROVIDER", "PI_THINKING", "PI_API_KEY"):
        monkeypatch.delenv(name, raising=False)
    return tmp_path


@pytest.mark.usefixtures("pi_workspace")
async def test_request_argv_controls_and_prompt_files() -> None:
    """The recorded request matches the exact argv; private prompt and packet files leave with the invocation."""
    request = AgentRequest("Review it", JsonOutput(_SCHEMA), read_only=True, persist_session=False,
                           instructions="Assigned files only", tool_call_budget=7)
    events, spawn = await _run(PiBackend(model="fixture-model", reasoning_effort="high"),
                               ["{}", *_submission("done"), *_turn(), _row("agent_settled")], request)
    argv = list(spawn.call_args.args)
    assert argv[:3] == ["pi", "--mode", "json"]
    flags = {flag: argv[argv.index(flag) + 1] for flag in ("--model", "--provider", "--thinking", "--tools")}
    assert flags == {"--model": "fixture-model", "--provider": "nous", "--thinking": "high",
                     "--tools": "read,find,ls,grep,structured_output"}
    assert {"--no-session", "--no-skills", "--no-extensions"} <= set(argv)
    assert argv[argv.index("--extension") + 1].endswith("pi_extension.ts")
    env = spawn.call_args.kwargs["env"]
    request_event = next(event for event in events if isinstance(event, RequestEvent))
    controls = request_event.controls
    assert (controls.read_only, controls.persist_session, controls.native_schema, controls.tool_count) == (
        True, False, True, 5)
    system = str(request_event.system_prompt)
    assert ("7 calls" in system, "Assigned files only" in system) == (True, True)
    assert request_event.prompt.endswith("structured_output alone as your final action.")
    assert next(event for event in events if isinstance(event, ResultEvent)).structured_output == {"answer": "done"}
    prompt_file = Path(argv[-1].removeprefix("@"))
    assert (prompt_file.exists(), Path(env["DAYDREAM_PI_PACKET"]).exists()) == (False, False)


@pytest.mark.usefixtures("pi_workspace")
async def test_prose_schema_and_text_requests_never_claim_native_output() -> None:
    """``JsonOutput(validate=False)`` serializes the schema into the prompt and ignores submissions."""
    prose = AgentRequest("Answer", JsonOutput(_SCHEMA, validate=False))
    events, spawn = await _run(PiBackend(model="m"), ["{}", *_submission("ignored"), *_turn()], prose)
    request = next(event for event in events if isinstance(event, RequestEvent))
    assert (request.controls.native_schema, json.dumps(_SCHEMA) in request.prompt) == (False, True)
    assert next(event for event in events if isinstance(event, ResultEvent)).structured_output is None
    assert "--no-extensions" not in spawn.call_args.args
    events, _ = await _run(PiBackend(model="m"), ["{}", *_turn()], AgentRequest("Hello"))
    assert next(event for event in events if isinstance(event, RequestEvent)).controls.native_schema is None


async def test_default_model_does_not_override_pi_settings(pi_workspace: Path) -> None:
    backend = PiBackend(cwd=pi_workspace)
    assert backend.model == "gpt-5.6-luna"
    for candidate in (backend, PiBackend()):  # settings found only at execution select the same argv
        _, spawn = await replay_process(candidate, make_mock_process_from_fixture("simple_text.jsonl"), pi_workspace,
                                        "p")
        assert {"--model", "--provider"}.isdisjoint(spawn.call_args.args)


@pytest.mark.usefixtures("pi_workspace")
async def test_pi_api_key_maps_to_provider_credentials_and_never_enters_argv(caplog: pytest.LogCaptureFixture) -> None:
    """A mapped provider receives the captured key in its own variable; an unmapped one warns and skips it."""
    for provider, expected in (("zai", "ZAI_API_KEY"), ("custom-provider", None)):
        execution = BackendExecutionInput.from_environment(
            {**os.environ, "PI_PROVIDER": provider, "PI_API_KEY": "captured-run-key"}, backend="pi")
        with caplog.at_level("WARNING"):
            _, spawn = await _run(PiBackend(model="m", execution_input=execution), ["{}", *_turn()])
        argv, env = list(spawn.call_args.args), spawn.call_args.kwargs["env"]
        assert (argv[argv.index("--provider") + 1], "captured-run-key" in argv, "PI_API_KEY" in env) == (
            provider, False, False)
        assert env.get(expected or "unset") == ("captured-run-key" if expected else None)
    assert any("PI_API_KEY" in record.getMessage() for record in caplog.records)
    assert "captured-run-key" not in caplog.text


async def test_bound_pi_context_preserves_native_configuration_and_auth_refresh(pi_workspace: Path) -> None:
    """Configuration context survives relocation without resolving the native model; drift needs a new run."""
    agent_dir = pi_workspace / "pi-agent"
    agent_dir.mkdir()
    snapshot = pi_workspace / "snapshot"
    snapshot.mkdir()
    backend = PiBackend(cwd=pi_workspace)
    identity = backend.bind_review_context(pi_workspace)
    assert (backend.bind_review_context(pi_workspace), backend.model) == (identity, "pi-native")
    (agent_dir / "auth.json").write_text('{"refreshed": true}')
    events, spawn = await _run(backend, ["{}", *_turn()], cwd=snapshot)
    argv = list(spawn.call_args.args)
    assert ({"--model", "--provider"}.isdisjoint(argv), "--no-context-files" in argv) == (True, True)
    assert spawn.call_args.kwargs["cwd"] == str(pi_workspace)
    assert spawn.call_args.kwargs["env"]["PI_CODING_AGENT_DIR"] == str(agent_dir)
    packet_request = next(event for event in events if isinstance(event, RequestEvent))
    assert packet_request.model_name is None
    (pi_workspace / ".pi/settings.json").write_text(json.dumps({"defaultProvider": "another-run"}))
    with pytest.raises(PiError, match="start a new run"):
        await _run(backend, ["{}", *_turn()], cwd=snapshot)


@pytest.mark.parametrize(("message", "category", "retryable"), [
    ("502 status code (no body)", "SERVER_ERROR", True),
    ("model not found: gpt-5 (503)", "AUTH_CONFIG", False),
    ("socket hang up", "STREAM_DROP", True),
])
async def test_error_turn_records_totals_then_raises_with_provider_hints(
    message: str, category: str, retryable: bool,  # noqa: FBT001
) -> None:
    """A native error closes the step, records totals and Result, then raises with the response's hints."""
    usage = {"input": 50, "output": 10, "cacheRead": 20, "cacheWrite": 30, "cost": {"total": 0.01}}
    lines = ['{"type":"session","sessionId":"pi_ses_err"}',
             _row("daydream_provider_response", status=429, headers={"retry-after": "7", "set-cookie": "secret"}),
             _row("message_end", message={"role": "assistant", "content": [], "usage": usage,
                                          "model": "native-model", "provider": "native-provider"}),
             *_turn("error", errorMessage=message)]
    events: list[AgentEvent] = []
    with patch(_SPAWN, return_value=make_mock_process(lines)), pytest.raises(PiError) as raised:
        await _collect(PiBackend(model="m").execute(Path("/tmp"), AgentRequest("p")), events)
    error = raised.value
    assert (str(error), error.category, error.retry_after, error.status) == (message, category, 7.0, 429)
    assert classify_failure(error).retries_allowed is retryable
    response = next(e for e in events if isinstance(e, DiagnosticEvent) and e.code == "pi_provider_response")
    assert response.metadata["headers"] == {"retry-after": "7"}
    codes = [type(e).__name__ if not isinstance(e, DiagnosticEvent) else e.code for e in events]
    assert codes.index("pi_terminal_error") < codes.index("TurnEndEvent") < codes.index("ResultEvent")
    total = next(e for e in events if isinstance(e, UsageEvent) and e.scope == "total")
    assert (total.usage.input_tokens, total.usage.output_tokens, total.cost_usd) == (100, 10, 0.01)
    result = next(e for e in events if isinstance(e, ResultEvent))
    assert (result.model_name, result.session_id, result.continuation) == ("native-model", "pi_ses_err", None)


@pytest.mark.parametrize("fault", ["none", "failed-last", "unsettled", "late-exit", "oversized", "nested"])
async def test_native_output_requires_settled_successful_submission(fault: str) -> None:
    """The last successful submission is the result only after a settled turn and a zero exit."""
    lines = ["{}", *_submission("first", call_id="a"),
             *_submission("x" * (129 * 1024) if fault == "oversized" else "last", call_id="b",
                          error=fault == "failed-last"),
             *_turn("toolUse"), _row("agent_settled")]
    if fault == "unsettled":
        lines.pop()
    if fault == "nested":
        lines.insert(1, _row("tool_execution_start", toolCallId="n", toolName="structured_output",
                             parentToolCallId="p", args={}))
    request = AgentRequest("Answer", JsonOutput(_SCHEMA))
    if fault in {"none", "failed-last"}:
        events, _ = await _run(PiBackend(model="m"), lines, request)
        expected = {"answer": "first" if fault == "failed-last" else "last"}
        assert next(e for e in events if isinstance(e, ResultEvent)).structured_output == expected
        return
    with pytest.raises(PiError) as raised:
        await _run(PiBackend(model="m"), lines, request, returncode=7 if fault == "late-exit" else 0)
    assert raised.value.category == ("PROCESS_EXIT" if fault == "late-exit" else "STREAM_TRUNCATION")
    assert (str(raised.value) == "Nested output call") is (fault == "nested")


async def test_tool_results_record_literal_observations_and_a_resumed_session() -> None:
    """Tool text joins blocks, truncation drops its copied content, and a pi token resumes its session."""
    truncation = {"truncated": True, "content": "copied"}
    lines = ["{}", _row("tool_execution_start", toolCallId="r", toolName="read", args={"path": "a"}),
             _row("tool_execution_end", toolCallId="r", toolName="read", isError=True,
                  result={"content": [{"type": "text", "text": "a"}, {"type": "text", "text": "b"}],
                          "details": {"truncation": truncation}}), *_turn()]
    token = ContinuationToken("pi", {"session_id": "pi_ses_old"})
    request = AgentRequest("p", continuation=token, persist_session=True)
    events, spawn = await _run(PiBackend(model="m"), lines, request)
    result = next(e for e in events if isinstance(e, ToolResultEvent))
    assert (result.id, result.output, result.is_error) == ("r", "a\nb", True)
    assert result.details == {"truncation": {"truncated": True}}
    argv = list(spawn.call_args.args)
    assert argv[argv.index("--session-id") + 1] == "pi_ses_old"
    assert next(e for e in events if isinstance(e, ResultEvent)).continuation == token


async def test_compaction_is_billed_and_retained_without_a_generation() -> None:
    usage = {"input": 5, "output": 1, "cost": {"total": 0.5}}
    lines = ["{}", _row("compaction_end", reason="threshold", result={"usage": usage, "tokensBefore": 900,
                                                                     "summary": "private"}), *_turn()]
    events, _ = await _run(PiBackend(model="m"), lines)
    compaction = next(e for e in events if isinstance(e, DiagnosticEvent) and e.code == "pi_compaction")
    assert compaction.metadata == {"phase": "end", "tokensBefore": 900, "reason": "threshold"}
    total = next(e for e in events if isinstance(e, UsageEvent) and e.scope == "total")
    assert (total.usage.input_tokens, total.cost_usd) == (5, 0.5)
    assert not [e for e in events if isinstance(e, UsageEvent) and e.scope == "turn"]


async def test_wire_system_prompt_and_auth_literals(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """The assembled system prompt is re-recorded; native credentials never reach any event."""
    agent_dir = tmp_path / "agent"
    agent_dir.mkdir()
    (agent_dir / "auth.json").write_text(json.dumps({"nous": {"type": "api_key", "key": "sk-native-secret"}}))
    monkeypatch.setenv("PI_CODING_AGENT_DIR", str(agent_dir))
    lines = ["{}", _row("daydream_system_prompt", system_prompt="assembled prompt"),
             _row("message_end", message={"role": "assistant", "content": [
                 {"type": "text", "text": "the key is sk-native-secret"}]}), *_turn()]
    events, _ = await _run(PiBackend(model="m"), lines, cwd=tmp_path)
    requests = [event for event in events if isinstance(event, RequestEvent)]
    assert [request.system_prompt for request in requests][1:] == ["assembled prompt"]
    assert "sk-native-secret" not in repr(events)


@pytest.mark.parametrize(("active_tool", "deadline_s", "expected"), [
    (False, None, 600.0), (True, None, 2700.0), (False, 5.0, 5.0)])
async def test_idle_window_follows_active_tools_and_the_deadline_is_a_budget_stop(
    monkeypatch: pytest.MonkeyPatch, active_tool: bool, deadline_s: float | None, expected: float,  # noqa: FBT001
) -> None:
    lines = ["{}", *([_row("tool_execution_start", toolCallId="t", toolName="read", args={})] if active_tool else [])]
    install_fake_cli_process(monkeypatch, "pi", lines=lines, hang=True)
    seen = patch_stall_when_blocked(monkeypatch)
    deadline = None if deadline_s is None else clock.monotonic() + deadline_s
    with pytest.raises(BudgetExhausted if deadline_s else StreamStalledError):
        async for _ in PiBackend(model="m").execute(Path("/tmp"), AgentRequest("p", deadline=deadline)):
            pass
    assert seen[-1] == pytest.approx(expected, abs=0.5)


async def _drain(stream: AsyncIterator[object]) -> None:
    async for _ in stream:
        pass


async def test_cancel_terminates_then_kills(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("daydream.process_teardown.TERMINATE_GRACE_S", 0.0)
    spawner = install_fake_cli_process(monkeypatch, "pi", lines=["{}"], hang=True, ignore_sigterm=True)
    backend = PiBackend(model="m")
    stream = backend.execute(Path("/tmp"), AgentRequest("p"))
    assert isinstance(await anext(stream), RequestEvent)
    consumer = asyncio.create_task(_drain(stream))
    await spawner.wait_for_read()
    await backend.cancel()
    proc = spawner.procs[0]
    assert (proc.terminate_calls, proc.kill_calls, proc.reaped) == (1, 1, True)
    with pytest.raises(PiError):
        await consumer


async def test_process_exit_records_a_redacted_bounded_tail(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A real child's merged output keeps the last 20 redacted lines, never a private-key block."""
    binary = tmp_path / "bin"
    binary.mkdir()
    child = binary / "pi"
    child.write_text(f"#!{sys.executable}\n" + """
import sys
for index in range(25):
    print(f'early diagnostic {index}', file=sys.stderr)
print('TOKEN=private-stderr-canary; ' + 'safe ' * 1000, file=sys.stderr)
print('-----BEGIN PRIVATE KEY-----', file=sys.stderr)
for index in range(3):
    print(f'private-pem-body-canary-{index}', file=sys.stderr)
print('-----END PRIVATE KEY-----', file=sys.stderr, flush=True)
raise SystemExit(7)
""")
    child.chmod(0o700)
    monkeypatch.setenv("PATH", str(binary) + os.pathsep + os.environ["PATH"])
    events: list[AgentEvent] = []
    with pytest.raises(PiError, match="return code 7") as raised:
        await _collect(PiBackend(model="m").execute(tmp_path, AgentRequest("p")), events)
    assert (raised.value.category, raised.value.retryable) == ("PROCESS_EXIT", False)
    failure = next(e for e in events if isinstance(e, DiagnosticEvent) and e.code == "pi_process_failure")
    tail = cast("list[str]", failure.metadata["diagnostic_tail"])
    assert (failure.metadata["process_returncode"], len(tail)) == (7, 20)
    assert (max(map(len, tail)) <= 1024, "canary" in json.dumps(tail)) == (True, False)


def _host_binding(accepted: list[Any]) -> HostToolBinding:
    def accept(value: dict[str, Any]) -> dict[str, Any]:
        accepted.append(value)
        return value

    return HostToolBinding(deadline=clock.monotonic() + 60, accept=accept)


def _host_peer(monkeypatch: pytest.MonkeyPatch, *, submit: bool, version: str = "1.6.0") -> list[FakeCliProcess]:
    """A scripted Pi peer: answers ``--version``, then drives readiness and submission like the extension."""
    procs: list[FakeCliProcess] = []

    async def converse(env: dict[str, str], proc: FakeCliProcess) -> None:
        packet = json.loads(Path(env["DAYDREAM_PI_PACKET"]).read_text())
        host = packet["host"]
        async with httpx.AsyncClient(base_url=host["url"], trust_env=False,
                                     headers={"Authorization": host["authorization"]}) as client:
            ready = (await client.post("/ready", json={"schemas": packet["schemas"], "native_limits": {}})).json()
            lines = ["{}", _row("daydream_host_tools_ready" if ready.get("ready") else "daydream_host_tools_failed")]
            if submit:
                await client.post("/admit", json={"id": "r", "name": "read"})
                reply = (await client.post("/call", json={"id": "s", "name": "structured_output",
                                                          "arguments": {"answer": "ok"}, "terminal": True})).json()
                assert reply["is_error"] is False
        proc.finish([*lines, *_turn("toolUse"), _row("agent_settled")])

    async def fake_exec(*argv: str, env: dict[str, str], **_kwargs: object) -> FakeCliProcess:
        assert argv[0] == "pi"
        proc = FakeCliProcess([version] if "--version" in argv else [], hang="--version" not in argv)
        procs.append(proc)
        if "--version" not in argv:
            asyncio.get_running_loop().create_task(converse(env, proc))
        return proc

    monkeypatch.setattr(_SPAWN, fake_exec)
    return procs


@pytest.mark.parametrize("case", ["accepted", "unsubmitted", "old-version"])
async def test_host_tools_admit_and_accept_through_the_shared_endpoint(
    monkeypatch: pytest.MonkeyPatch, case: str,
) -> None:
    """Readiness precedes provider work; only a host-accepted submission is the result."""
    accepted: list[Any] = []
    binding = _host_binding(accepted)
    procs = _host_peer(monkeypatch, submit=case == "accepted", version="1.5.0" if case == "old-version" else "1.6.0")
    request = AgentRequest("Review", HostToolOutput(_SCHEMA, binding), read_only=True, persist_session=False)
    expected = {"accepted": None, "unsubmitted": UnsubmittedTurn, "old-version": PiError}[case]
    if expected is not None:
        with pytest.raises(expected):
            await _collect(PiBackend(model="m").execute(Path("/tmp"), request), [])
        assert accepted == []
        return
    events = [event async for event in PiBackend(model="m").execute(Path("/tmp"), request)]
    assert (accepted, binding.calls, binding.cleanup_complete) == ([{"answer": "ok"}], 2, True)
    assert next(e for e in events if isinstance(e, ResultEvent)).structured_output == {"answer": "ok"}
    assert any(isinstance(e, DiagnosticEvent) and e.code == "pi_native_capacity" for e in events)
    assert all(proc.reaped or proc.returncode is not None for proc in procs)
    assert not any(isinstance(e, TurnEndEvent) and e.finish_reason == "error" for e in events)


async def test_hosted_policy_requires_a_fresh_read_only_bound_submission() -> None:
    binding = _host_binding([])
    with pytest.raises(UnsupportedHostedPolicy, match="fresh, nonpersistent"):
        check_hosted_request(AgentRequest("p", HostToolOutput(_SCHEMA, binding), read_only=True), bound=True)
    binding.host_tools["unknown"] = binding.host_tools.get("unknown")  # type: ignore[assignment]
    request = AgentRequest("p", HostToolOutput(_SCHEMA, binding), read_only=True, persist_session=False)
    with pytest.raises(UnsupportedHostedPolicy, match="exact operator"):
        check_hosted_request(request, bound=True)


async def test_pi_wire_telemetry_rollout_metrics_tool_timing_and_compaction(tmp_path: Path) -> None:
    """Pi records wire sampling, headers, ttft, reasoning/cache_write, tool timing, rollout, retry reset, compaction."""
    frames = [
        _row("session", id="wire-telemetry"),
        # Turn 1: sampling, case-insensitive safe headers (+ blocked secrets), delta -> ttft_ns,
        # stream_meta with upstream_provider + token_ids + logprobs (bytes stripped), reasoning=0 + cacheWrite=15.
        _row("daydream_provider_request", sampling={
            "temperature": 0.25, "top_p": 0.9, "max_tokens": 2048, "seed": 7,
            "logprobs": True, "top_logprobs": 2, "messages": ["ignored"], "api_key": "sk-never",
        }),
        _row("daydream_provider_response", status=200, headers={
            "X-Request-Id": "req-wire-1",
            "X-OpenRouter-Provider": "HeaderFallbackProvider",
            "OpenAI-Processing-Ms": "142",
            "X-RateLimit-Remaining-Requests": "99",
            "Authorization": "Bearer secret-auth-canary",
            "Cookie": "session=secret-cookie-canary",
            "Set-Cookie": "sid=secret-setcookie-canary",
            "X-Api-Key": "secret-apikey-canary",
        }),
        _row("turn_start"),
        _row("message_start", message={"role": "assistant"}),
        _row("message_update", assistantMessageEvent={"type": "text_delta", "contentIndex": 0, "delta": "hi"}),
        _row(
            "daydream_provider_stream_meta",
            upstream_provider="Fireworks",
            prompt_token_ids=[101, 202, 303],
            token_ids=[404, 505],
            logprobs=[
                {"token": "h", "logprob": -0.1, "bytes": [104], "top_logprobs": [{"token": "h", "logprob": -0.1}]},
                {"token": "i", "logprob": -0.2, "bytes": [105]},
            ],
        ),
        _row("message_end", message={
            "role": "assistant", "model": "deepseek/deepseek-v4.1-flash-1017", "provider": "openrouter",
            "responseId": "resp-wire-1", "stopReason": "toolUse",
            "content": [{"type": "text", "text": "hi"}],
            "usage": {
                "input": 100, "output": 20, "cacheRead": 5, "cacheWrite": 15, "reasoning": 0,
                "cost": {"total": 0.002},
            },
        }),
        _row("tool_execution_start", toolCallId="call-timed", toolName="read", args={"path": "a.py"}),
        _row("tool_execution_end", toolCallId="call-timed", toolName="read", isError=False, durationMs=12.5,
             result={"content": [{"type": "text", "text": "x = 1"}]}),
        _row("tool_execution_start", toolCallId="call-mono", toolName="ls", args={}),
        _row("tool_execution_end", toolCallId="call-mono", toolName="ls", isError=False,
             result={"content": [{"type": "text", "text": "a.py"}]}),
        _row("turn_end", message={
            "role": "assistant", "model": "deepseek/deepseek-v4.1-flash-1017", "provider": "openrouter",
            "stopReason": "toolUse",
        }),
        # Compaction trigger between turns: emits both step diagnostic AND redacted phase event.
        _row("compaction_start", reason="threshold"),
        _row("compaction_end", reason="threshold", aborted=False, willRetry=False, result={
            "summary": "TOKEN=secret-compaction-summary", "tokensBefore": 80000, "estimatedTokensAfter": 20000,
            "usage": {"input": 50, "output": 10, "reasoning": 4, "cacheWrite": 0, "cost": {"total": 0.001}},
        }),
        # Turn 2: stale retry metadata cleared by retry daydream_provider_request (B4);
        # huge JSON ints (10**400) in sampling/logprob/durationMs drop cleanly without OverflowError,
        # misaligned token_ids/logprobs drop token_ids + mark truncated=True; header sets upstream_provider.
        _row("daydream_provider_request", sampling={"temperature": 0.9}),
        _row("daydream_provider_response", status=429, headers={"X-OpenRouter-Provider": "StaleProvider"}),
        _row("daydream_provider_stream_meta", upstream_provider="StaleStream", token_ids=[999]),
        _row("daydream_provider_request", sampling={"temperature": 10**400}),
        _row("daydream_provider_response", status=200, headers={
            "X-Upstream-Provider": "Together", "X-Envoy-Upstream-Service-Time": "88",
        }),
        _row("turn_start"),
        _row("message_start", message={"role": "assistant"}),
        _row(
            "daydream_provider_stream_meta",
            token_ids=[901, 902],
            logprobs=[{"token": "done", "logprob": -0.3}, {"token": "huge", "logprob": 10**400}],
        ),
        _row("message_end", message={
            "role": "assistant", "model": "deepseek/deepseek-v4.1-flash-1017", "provider": "openrouter",
            "stopReason": "stop", "content": [{"type": "text", "text": "done"}],
            "usage": {
                "input": 40, "output": 30,
                "completion_tokens_details": {"reasoning_tokens": 12},
                "cost": {"total": 0.003},
            },
        }),
        _row("tool_execution_start", toolCallId="call-overflow", toolName="ls", args={}),
        _row("tool_execution_end", toolCallId="call-overflow", toolName="ls", isError=False, durationMs=10**400,
             result={"content": [{"type": "text", "text": "ok"}]}),
        _row("turn_end", message={
            "role": "assistant", "model": "deepseek/deepseek-v4.1-flash-1017", "provider": "openrouter",
            "stopReason": "stop",
        }),
    ]
    recorder = make_recorder(tmp_path, agent_model_name="pi-native")
    async with recorder, recorder.invocation(phase=DaydreamPhase.REVIEW) as inv:
        events, _ = await _run(PiBackend(model="fixture-model"), frames, cwd=tmp_path)
        for event in events:
            inv.observe(event)

    raw_bytes = recorder.path.read_bytes()
    assert not [canary for canary in (b"secret-auth-canary", b"secret-cookie-canary", b"secret-setcookie-canary",
                                      b"secret-apikey-canary", b"secret-compaction-summary", b"sk-never")
                if canary in raw_bytes]

    view: dict[str, Any] = read_document_view(raw_bytes)
    export_views(view, ())
    assert view["agent"]["model_name"] == "deepseek/deepseek-v4.1-flash-1017"

    step1, step2, compaction_residual = [step for step in view["steps"] if step["source"] == "agent"]
    assert compaction_residual["metrics"]["extra"] == {"reasoning_tokens": 4}
    gen1, gen2 = step1["extra"]["generation"], step2["extra"]["generation"]
    assert (gen1["upstream_provider"], gen1["response_status"]) == ("Fireworks", 200)
    assert gen1["response_headers"] == {
        "x-request-id": "req-wire-1", "x-openrouter-provider": "HeaderFallbackProvider",
        "openai-processing-ms": "142", "x-ratelimit-remaining-requests": "99",
    }
    assert gen1["sampling"] == {
        "temperature": 0.25, "top_p": 0.9, "max_tokens": 2048, "seed": 7, "logprobs": True, "top_logprobs": 2,
    }
    assert gen1["ttft_ns"] >= 0
    assert gen1["prompt_token_ids"] == [101, 202, 303]
    assert gen1["token_ids"] == [404, 505]
    assert gen1["logprobs"] == [
        {"token": "h", "logprob": -0.1, "top_logprobs": [{"token": "h", "logprob": -0.1}]},
        {"token": "i", "logprob": -0.2},
    ]
    assert "truncated" not in gen1
    assert {"ttft_ns", "sampling", "token_ids"}.isdisjoint(gen2)
    assert (gen2["logprobs"], gen2["truncated"]) == ([{"token": "done", "logprob": -0.3}], True)
    assert gen2["upstream_provider"] == "Together"
    assert gen2["response_headers"] == {"x-upstream-provider": "Together", "x-envoy-upstream-service-time": "88"}
    res_overflow = step2["observation"]["results"][0]
    assert ("duration_ms" in res_overflow["extra"], type(res_overflow["extra"]["duration_ns"])) == (False, int)
    assert step1["metrics"]["extra"] == {"reasoning_tokens": 0, "cache_write_tokens": 15}
    assert step2["metrics"]["extra"] == {"reasoning_tokens": 12}

    res_timed, res_mono = step1["observation"]["results"]
    assert (res_timed["extra"]["duration_ms"], res_timed["extra"]["duration_ns"]) == (12.5, 12_500_000)
    assert all(res_timed["extra"][key] for key in ("started_at", "completed_at"))
    assert ("duration_ms" in res_mono["extra"], res_mono["extra"]["duration_ns"] >= 0) == (False, True)

    total = next(event for event in events if isinstance(event, UsageEvent) and event.scope == "total")
    assert (total.usage.reasoning_tokens, total.usage.cache_creation_tokens) == (16, 15)

    compaction_events = [ev for ev in view["extra"]["phase_events"] if ev["event"] == "compaction"]
    assert [ev["metadata"]["phase"] for ev in compaction_events] == ["start", "end"]
    assert compaction_events[1]["metadata"]["tokensBefore"] == 80000
    assert compaction_events[1]["metadata"]["invocation_id"] == view["extra"]["subtrajectories"][0]["invocation_id"]
