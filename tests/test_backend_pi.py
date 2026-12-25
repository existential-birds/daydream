"""Drive PiBackend.execute through canned JSONL, a scripted host-tool peer and a real child process."""

from __future__ import annotations

import asyncio
import hashlib
import json
import os
import sys
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any, cast
from unittest.mock import AsyncMock, Mock, patch

import httpx
import pytest

from daydream import agent, clock
from daydream.backends import (
    AgentEvent,
    AgentRequest,
    BackendExecutionInput,
    CodexSettings,
    ContinuationToken,
    DiagnosticEvent,
    HostToolOutput,
    JsonOutput,
    PiSettings,
    RequestEvent,
    ResultEvent,
    ToolResultEvent,
    TurnEndEvent,
    UsageEvent,
)
from daydream.backends.codex_stream import CodexCodec
from daydream.backends.driver import (
    CliProcess,
    ExitStatus,
    LifecycleCollector,
    SpawnSpec,
    StreamStalledError,
    SubprocessJsonlDriver,
)
from daydream.backends.pi import PiBackend, PiError
from daydream.backends.pi_hosted import UnsupportedHostedPolicy, check_hosted_request
from daydream.committed_review_prompts import DispatchPromptOptions, build_dispatch_instructions
from daydream.evidence.models import DaydreamPhase
from daydream.host_tool_state import PI_VERSION, HostTool
from daydream.host_tools import HostToolBinding, UnsubmittedTurn
from daydream.json_utils import canonical_json
from daydream.prompts.grounding import READ_ONLY_PI_SEARCH_GUIDANCE
from daydream.redaction_filters import HOST_TOKEN_FRAMING_PREFIX
from daydream.retry import classify_failure, message_category
from daydream.review_budget import AttemptLifecycle, BudgetExhausted, BudgetLedger
from tests.harness.fake_cli_process import (
    FakeCliProcess,
    collect,
    install_fake_cli_process,
    make_mock_process,
    patch_stall_when_blocked,
    replay_process,
)
from tests.harness.fake_clock import FakeClock
from tests.harness.trajectory import make_recorder, read_trajectory

if TYPE_CHECKING:

    from pydantic import JsonValue

_SPAWN = "daydream.backends.driver.asyncio.create_subprocess_exec"
_SCHEMA: dict[str, JsonValue] = {"type": "object", "properties": {"answer": {"type": "string"}}, "required": ["answer"]}


def _row(kind: str, **fields: object) -> str:
    return json.dumps({"type": kind, **fields})


def _turn(stop: str = "stop", **message: object) -> list[str]:
    return [_row("turn_start"), _row("turn_end", message={"role": "assistant", "stopReason": stop, **message})]


def _end(**message: object) -> str:
    return _row("message_end", message={"role": "assistant", **message})


def _tool(call_id: str, name: str, **end: object) -> list[str]:
    return [_row("tool_execution_start", toolCallId=call_id, toolName=name, args={}),
            _row("tool_execution_end", toolCallId=call_id, toolName=name, **end)]


def _submission(answer: str, *, call_id: str = "submit", error: bool = False, **message: object) -> list[str]:
    call = {"type": "toolCall", "id": call_id, "name": "structured_output", "arguments": {"answer": answer}}
    return [_end(content=[call], stopReason="toolUse", **message),
            *_tool(call_id, "structured_output", isError=error, result={
                "content": [{"type": "text", "text": "ok"}], "details": call["arguments"]})]


async def _run(backend: PiBackend, lines: list[str], request: AgentRequest | str = "p", *, returncode: int = 0,
               cwd: Path = Path("/tmp")) -> tuple[list[AgentEvent], AsyncMock]:
    process = make_mock_process(lines)
    process.returncode = process.wait.return_value = returncode
    return await replay_process(backend, process, cwd, request)


def _first[T](events: list[AgentEvent], kind: type[T], code: str | None = None) -> T:
    return next(e for e in events if isinstance(e, kind) and (code is None or getattr(e, "code", None) == code))


@pytest.fixture
def pi_workspace(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """A workspace whose ``.pi/settings.json`` selects a default model, with an isolated agent dir."""
    (tmp_path / ".pi").mkdir()
    (tmp_path / ".pi/settings.json").write_text('{"defaultProvider": "openai", "defaultModel": "gpt-5.6-luna"}')
    monkeypatch.setenv("PI_CODING_AGENT_DIR", str(tmp_path / "pi-agent"))
    for name in ("PI_PROVIDER", "PI_THINKING", "PI_API_KEY"):
        monkeypatch.delenv(name, raising=False)
    return tmp_path


async def test_request_argv_controls_prompt_files_and_prose_schemas(pi_workspace: Path) -> None:
    """The recorded request matches the argv; private files leave with the invocation; prose never claims native."""
    request = AgentRequest("Review it", JsonOutput(_SCHEMA), read_only=True, persist_session=False,
                           instructions="Assigned files only", tool_call_budget=7)
    events, spawn = await _run(PiBackend(model="fixture-model", reasoning_effort="high"),
                               ["{}", *_submission("done"), *_turn(), _row("agent_settled")], request)
    argv, env = list(spawn.call_args.args), spawn.call_args.kwargs["env"]
    assert argv[:3] == ["pi", "--mode", "json"]
    assert {flag: argv[argv.index(flag) + 1] for flag in ("--model", "--provider", "--thinking", "--tools")} == {
        "--model": "fixture-model", "--provider": "nous", "--thinking": "high",
        "--tools": "read,find,ls,grep,structured_output"}
    assert {"--no-session", "--no-skills", "--no-extensions"} <= set(argv)
    assert argv[argv.index("--extension") + 1].endswith("pi_extension.ts")
    sent = _first(events, RequestEvent)
    assert (sent.controls.read_only, sent.controls.persist_session, sent.controls.native_schema,
            sent.controls.tool_count) == (True, False, True, 5)
    # System prompt stays cache-stable across deadlines and call allocations; ordinary calls put budget in prompt.
    assert ("7 calls" in str(sent.system_prompt), "Assigned files only" in str(sent.system_prompt)) == (False, True)
    assert sent.prompt.endswith("structured_output alone as your final action.")
    assert _first(events, ResultEvent).structured_output == {"answer": "done"}
    assert (Path(argv[-1].removeprefix("@")).exists(), Path(env["DAYDREAM_PI_PACKET"]).exists()) == (False, False)
    ordinary_events, _ = await _run(
        PiBackend(model="fixture-model", reasoning_effort="high"),
        ["{}", *_submission("done"), *_turn(), _row("agent_settled")],
        AgentRequest("Review it", JsonOutput(_SCHEMA), read_only=True, persist_session=False, tool_call_budget=7))
    ordinary = _first(ordinary_events, RequestEvent)
    assert ("7 calls" in ordinary.prompt, "7 calls" in str(ordinary.system_prompt)) == (True, False)
    sibling = AgentRequest("Review sibling", JsonOutput(_SCHEMA), read_only=True, persist_session=False,
                           instructions="Assigned files only", deadline=clock.monotonic() + 600.0,
                           tool_call_budget=11)
    sibling_events, _ = await _run(PiBackend(model="fixture-model", reasoning_effort="high"),
                                   ["{}", *_submission("done"), *_turn(), _row("agent_settled")], sibling)
    assert _first(sibling_events, RequestEvent).system_prompt == sent.system_prompt
    # Independent committed-review runs through run_agent + PiBackend share a byte-identical prefix
    # up to the trailing host token, emit search guidance once in system instructions, and drop wall countdowns.
    captured_systems: list[str] = []
    captured_prompts: list[str] = []

    async def capture_spawn(*spawn_args: str, **_kwargs: object) -> object:
        captured_systems.append(Path(spawn_args[spawn_args.index("--append-system-prompt") + 1]).read_text())
        captured_prompts.append(Path(spawn_args[-1].removeprefix("@")).read_text())
        return make_mock_process(["{}", *_submission("done"), *_turn(), _row("agent_settled")])

    opts = DispatchPromptOptions(supplied=True, incremental_admission=False, focused_cross=False, advisory_hints=False)
    with patch(_SPAWN, side_effect=capture_spawn):
        for token, calls, wall_s in (("a" * 32, 8, 120.0), ("b" * 32, 12, 345.5)):
            instructions = build_dispatch_instructions("discovery", "Check correctness.", token, opts)
            await agent.run_agent(
                PiBackend(model="fixture-model", reasoning_effort="high"), pi_workspace,
                f"{token} Begin discovery.", phase=DaydreamPhase.REVIEW, output_schema=_SCHEMA,
                read_only=True, persist_session=False,
                budget=BudgetLedger("review", deadline=clock.monotonic() + wall_s, limit=calls, start_floor=1),
                review_system_instructions=instructions)
    assert (captured_systems[0].partition(HOST_TOKEN_FRAMING_PREFIX)[0]
            == captured_systems[1].partition(HOST_TOKEN_FRAMING_PREFIX)[0])
    assert captured_systems[0].rstrip("\n").splitlines()[-1] == f"{HOST_TOKEN_FRAMING_PREFIX}{'a' * 32}"
    assert (captured_systems[0].count(READ_ONLY_PI_SEARCH_GUIDANCE),
            captured_prompts[0].count(READ_ONLY_PI_SEARCH_GUIDANCE),
            "Reviewer dispatch-time snapshot" in captured_systems[0],
            f"{'a' * 32} Reviewer dispatch-time snapshot:" in captured_prompts[0],
            "Attempt tool-call allocation" in captured_prompts[0],
            "hard wall allowance" in captured_systems[0] + captured_prompts[0]) == (1, 0, False, True, False, False)
    prose = AgentRequest("Answer", JsonOutput(_SCHEMA, validate=False))
    events, spawn = await _run(PiBackend(model="m"), ["{}", *_submission("ignored"), *_turn()], prose)
    sent = _first(events, RequestEvent)
    assert (sent.controls.native_schema, json.dumps(_SCHEMA) in sent.prompt) == (False, True)
    assert (_first(events, ResultEvent).structured_output, "--no-extensions" in spawn.call_args.args) == (None, False)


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
    """Pi's own default model wins unbound; a bound context survives relocation without resolving the native
    model, and configuration drift needs a new run."""
    backend = PiBackend(cwd=pi_workspace)
    assert backend.model == "gpt-5.6-luna"
    for candidate in (backend, PiBackend()):  # settings found only at execution select the same argv
        _, spawn = await _run(candidate, ["{}", *_turn()], cwd=pi_workspace)
        assert {"--model", "--provider"}.isdisjoint(spawn.call_args.args)
    agent_dir, snapshot = pi_workspace / "pi-agent", pi_workspace / "snapshot"
    agent_dir.mkdir()
    snapshot.mkdir()
    identity = backend.bind_review_context(pi_workspace)
    assert (backend.bind_review_context(pi_workspace), backend.model) == (identity, "pi-native")
    (agent_dir / "auth.json").write_text('{"refreshed": true}')
    events, spawn = await _run(backend, ["{}", *_turn()], cwd=snapshot)
    argv = list(spawn.call_args.args)
    assert ({"--model", "--provider"}.isdisjoint(argv), "--no-context-files" in argv) == (True, True)
    assert (spawn.call_args.kwargs["cwd"], spawn.call_args.kwargs["env"]["PI_CODING_AGENT_DIR"]) == (
        str(pi_workspace), str(agent_dir))
    assert _first(events, RequestEvent).model_name is None
    (pi_workspace / ".pi/settings.json").write_text(json.dumps({"defaultProvider": "another-run"}))
    with pytest.raises(PiError, match="start a new run"):
        await _run(backend, ["{}", *_turn()], cwd=snapshot)


async def test_error_turn_records_totals_then_raises_with_provider_hints() -> None:
    """A native error closes the step, records totals and Result, then raises with the response's hints."""
    usage = {"input": 50, "output": 10, "cacheRead": 20, "cacheWrite": 30, "cost": {"total": 0.01}}
    start, end = _turn("error", errorMessage="502 status code (no body)")
    lines = ['{"type":"session","sessionId":"pi_ses_err"}', start,
             _row("daydream_provider_response", status=429, headers={"retry-after": "7", "set-cookie": "secret"}),
             _end(content=[], usage=usage, model="native-model", provider="native-provider"), end, _row("agent_end")]
    events: list[AgentEvent] = []
    with patch(_SPAWN, return_value=make_mock_process(lines)), pytest.raises(PiError) as raised:
        await collect(PiBackend(model="m").execute(Path("/tmp"), AgentRequest("p")), events)
    error = raised.value
    assert (str(error), error.category, error.retry_after, error.status, error.__cause__) == (
        "502 status code (no body)", "SERVER_ERROR", 7.0, 429, None)
    assert classify_failure(error).retries_allowed is True
    # A missing model outranks its 503 and never retries; a dropped socket is transport and retries.
    for message, category, retryable in (("model not found: gpt-5 (503)", "AUTH_CONFIG", False),
                                         ("socket hang up", "STREAM_DROP", True)):
        dropped = PiError(message, category=message_category(message))
        assert (dropped.category, classify_failure(dropped).retries_allowed) == (category, retryable)
    assert _first(events, DiagnosticEvent, "pi_provider_response").metadata["headers"] == {"retry-after": "7"}
    codes = [type(e).__name__ if not isinstance(e, DiagnosticEvent) else e.code for e in events]
    assert codes.index("pi_terminal_error") < codes.index("TurnEndEvent") < codes.index("ResultEvent")
    assert "pi_request_retry" not in codes
    total = next(e for e in events if isinstance(e, UsageEvent) and e.scope == "total")
    assert (total.usage.input_tokens, total.usage.output_tokens, total.cost_usd) == (100, 10, 0.01)
    result = _first(events, ResultEvent)
    assert events.index(total) < events.index(result)
    assert (result.model_name, result.session_id, result.continuation) == ("native-model", "pi_ses_err", None)


async def test_pi_rules_on_a_failed_turn_and_a_resent_request_stays_in_its_invocation() -> None:
    """Pi's announced resend continues the invocation with nothing held; otherwise the turn's error ends it."""
    dropped = _turn("error", errorMessage="terminated: read ETIMEDOUT")
    failed = ["{}", dropped[0], _end(content=[], usage={"input": 3, "output": 1}), dropped[1],
              _row("agent_end", willRetry=True)]
    start, end = _turn("toolUse")
    resent = [*failed, start, *_submission("done", usage={"input": 5, "output": 2}), end,
              _row("agent_end"), _row("agent_settled")]
    events, _ = await _run(PiBackend(model="m"), resent, AgentRequest("Answer", JsonOutput(_SCHEMA)))
    totals = [e.usage for e in events if isinstance(e, UsageEvent) and e.scope == "total"]
    assert [(usage.input_tokens, usage.output_tokens) for usage in totals] == [(8, 3)]
    assert [e.structured_output for e in events if isinstance(e, ResultEvent)] == [{"answer": "done"}]
    assert _first(events, DiagnosticEvent, "pi_request_retry").metadata == {"category": "STREAM_DROP"}
    assert [(e.finish_reason, getattr(e.error, "category", None)) for e in events if isinstance(e, TurnEndEvent)] == [
        ("error", "STREAM_DROP"), ("toolUse", None)]
    # Pi dies before it rules on the failed turn: the turn's error outranks the exit code. After the announcement
    # nothing is held and the turn is open again, so an exit is judged on its own: a process failure, or on a clean
    # exit a truncation. A resent turn that fails too reports its own error and its own request's hints, never the
    # earlier turn's.
    limited = _turn("error", errorMessage="429 Too Many Requests")
    limited.insert(1, _row("daydream_provider_response", status=429, headers={"retry-after": "7"}))
    for lines, code, reported in (
            (["{}", *dropped], 1, ("STREAM_DROP", None, None)), (failed, 1, ("PROCESS_EXIT", None, None)),
            ([*failed, _row("agent_settled")], 0, ("STREAM_TRUNCATION", None, None)),
            ([*failed, *limited, _row("agent_end")], 1, ("RATE_LIMIT", 429, 7.0)),
            (["{}", *limited, _row("agent_end", willRetry=True), *dropped, _row("agent_end")], 1,
             ("STREAM_DROP", None, None))):
        with pytest.raises(PiError) as died:
            await _run(PiBackend(model="m"), lines, returncode=code)
        assert (died.value.category, died.value.status, died.value.retry_after, died.value.__cause__) == (
            *reported, None)


@pytest.mark.parametrize("fault", ["none", "failed-last", "unsettled", "late-exit", "oversized", "nested"])
async def test_native_output_requires_settled_successful_submission(fault: str) -> None:
    """The last successful submission is the result only after a settled turn and a zero exit."""
    lines = ["{}", *_submission("first", call_id="a"),
             *_submission("x" * (129 * 1024) if fault == "oversized" else "last", call_id="b",
                          error=fault == "failed-last"),
             *_turn("toolUse"), *([] if fault == "unsettled" else [_row("agent_settled")])]
    if fault == "nested":
        lines.insert(1, _row("tool_execution_start", toolCallId="n", toolName="structured_output",
                             parentToolCallId="p", args={}))
    request = AgentRequest("Answer", JsonOutput(_SCHEMA))
    if fault in {"none", "failed-last"}:
        events, _ = await _run(PiBackend(model="m"), lines, request)
        expected = {"answer": "first" if fault == "failed-last" else "last"}
        assert _first(events, ResultEvent).structured_output == expected
        return
    with pytest.raises(PiError) as raised:
        await _run(PiBackend(model="m"), lines, request, returncode=7 if fault == "late-exit" else 0)
    assert raised.value.category == ("PROCESS_EXIT" if fault == "late-exit" else "STREAM_TRUNCATION")
    assert (str(raised.value) == "Nested output call") is (fault == "nested")


async def test_observations_scrub_native_credentials_and_resume_the_session(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Tool text joins blocks without copied truncation content, the assembled system prompt is re-recorded,
    native credentials never reach any event, and a pi token resumes its session."""
    (tmp_path / "auth.json").write_text(json.dumps({"nous": {"type": "api_key", "key": "sk-native-secret"}}))
    monkeypatch.setenv("PI_CODING_AGENT_DIR", str(tmp_path))
    lines = ["{}", _row("daydream_system_prompt", system_prompt="assembled prompt",
                       tools=[{"name": "read", "parameters": {}, "description": "read"}, {"name": "broken"}]),
             _end(content=[{"type": "text", "text": "the key is sk-native-secret"}]),
             *_tool("r", "read", isError=True, result={
                 "content": [{"type": "text", "text": "a"}, {"type": "text", "text": "b"}],
                 "details": {"truncation": {"truncated": True, "content": "copied"}}}), *_turn()]
    token = ContinuationToken("pi", {"session_id": "pi_ses_old"})
    events, spawn = await _run(PiBackend(model="m"), lines, AgentRequest("p", continuation=token, persist_session=True),
                               cwd=tmp_path)
    result = _first(events, ToolResultEvent)
    assert (result.id, result.output, result.is_error, result.details) == (
        "r", "a\nb", True, {"truncation": {"truncated": True}})
    assert [(e.system_prompt, e.tools) for e in events if isinstance(e, RequestEvent)][1:] == [
        ("assembled prompt", None)]  # One malformed declaration withholds the whole list.
    assert "sk-native-secret" not in repr(events)
    argv = list(spawn.call_args.args)
    assert argv[argv.index("--session-id") + 1] == "pi_ses_old"
    assert _first(events, ResultEvent).continuation == token


@pytest.mark.parametrize(("active_tool", "deadline_s", "expected", "unruled"), [
    (False, None, 600.0, False), (True, None, 2700.0, False), (False, 5.0, 5.0, False),
    (False, None, 600.0, True), (False, 5.0, 5.0, True)])
async def test_idle_window_follows_active_tools_and_the_deadline_is_a_budget_stop(
    monkeypatch: pytest.MonkeyPatch, active_tool: bool, deadline_s: float | None, expected: float,  # noqa: FBT001
    unruled: bool,  # noqa: FBT001
) -> None:
    """A stall is a budget stop at the deadline; otherwise a failed turn Pi has not ruled on outranks it."""
    lines = ["{}", *_tool("t", "read")[:int(active_tool)]]  # only the start: the tool stays active
    lines += _turn("error", errorMessage="terminated: read ETIMEDOUT") if unruled else []
    install_fake_cli_process(monkeypatch, "pi", lines=lines, hang=True)
    seen = patch_stall_when_blocked(monkeypatch)
    deadline = None if deadline_s is None else clock.monotonic() + deadline_s
    with pytest.raises(BudgetExhausted if deadline_s else PiError if unruled else StreamStalledError) as stalled:
        async for _ in PiBackend(model="m").execute(Path("/tmp"), AgentRequest("p", deadline=deadline)):
            pass
    assert seen[-1] == pytest.approx(expected, abs=0.5)
    stall = stalled.value if isinstance(stalled.value, StreamStalledError) else stalled.value.__cause__
    assert (getattr(stalled.value, "category", None), type(stall)) == (
        "STREAM_DROP" if unruled and not deadline_s else None, StreamStalledError)


async def test_cancel_terminates_then_kills(monkeypatch: pytest.MonkeyPatch) -> None:
    """Cancel kills a running child; a child still spawning is left to its own invocation's teardown."""
    monkeypatch.setattr("daydream.process_teardown.TERMINATE_GRACE_S", 0.0)
    spawner = install_fake_cli_process(monkeypatch, "pi", lines=["{}"], hang=True, ignore_sigterm=True)
    backend, fake_exec = PiBackend(model="m"), asyncio.create_subprocess_exec
    spawning, release = asyncio.Event(), asyncio.Event()
    stream = backend.execute(Path("/tmp"), AgentRequest("p"))
    assert isinstance(await anext(stream), RequestEvent)
    consumer = asyncio.create_task(collect(stream, []))
    await spawner.wait_for_read()

    async def gated_exec(*args: object, **kwargs: object) -> object:
        spawning.set()
        await release.wait()
        return await fake_exec(*args, **kwargs)  # type: ignore[arg-type]
    monkeypatch.setattr(_SPAWN, gated_exec)
    late = asyncio.create_task(collect(backend.execute(Path("/tmp"), AgentRequest("p")), []))
    await spawning.wait()
    await backend.cancel()
    proc = spawner.procs[0]
    assert (proc.terminate_calls, proc.kill_calls, proc.reaped) == (1, 1, True)
    with pytest.raises(PiError):
        await consumer
    release.set()
    await spawner.wait_for_read(1)
    late.cancel()
    with pytest.raises(asyncio.CancelledError):
        await late
    assert (spawner.procs[1].terminate_calls, spawner.procs[1].reaped) == (1, True)


async def test_process_exit_records_a_redacted_bounded_tail(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A real child's merged output keeps the last 20 redacted lines, never a private-key block."""
    binary = tmp_path / "bin"
    binary.mkdir()
    child = binary / "pi"
    child.write_text(f"#!{sys.executable}\n" + """
import sys
from dataclasses import replace
print(*(f'early diagnostic {index}' for index in range(25)), 'TOKEN=private-stderr-canary; ' + 'safe ' * 1000,
      '-----BEGIN PRIVATE KEY-----', *(f'private-pem-body-canary-{index}' for index in range(3)),
      '-----END PRIVATE KEY-----', sep='\\n', file=sys.stderr, flush=True)
raise SystemExit(7)
""")
    child.chmod(0o700)
    monkeypatch.setenv("PATH", str(binary) + os.pathsep + os.environ["PATH"])
    events: list[AgentEvent] = []
    with pytest.raises(PiError, match="return code 7") as raised:
        await collect(PiBackend(model="m").execute(tmp_path, AgentRequest("p")), events)
    assert (raised.value.category, raised.value.retryable) == ("PROCESS_EXIT", False)
    failure = _first(events, DiagnosticEvent, "pi_process_failure")
    tail = cast("list[str]", failure.metadata["diagnostic_tail"])
    assert (failure.metadata["process_returncode"], len(tail)) == (7, 20)
    assert (max(map(len, tail)) <= 1024, "canary" in json.dumps(tail)) == (True, False)


async def _spawn_peer_proc(case: str, argv: tuple[str, ...], env: dict[str, str]) -> FakeCliProcess:
    is_version = "--version" in argv
    if not is_version and case == "stall-process-start":
        await asyncio.Event().wait()
    if not is_version and case == "stall-post-ready":
        packet = json.loads(Path(env["DAYDREAM_PI_PACKET"]).read_text())
        host = packet["host"]
        async with httpx.AsyncClient(base_url=host["url"], trust_env=False,
                                     headers={"Authorization": host["authorization"]}) as client:
            assert (await client.post("/ready", json={"schemas": packet["schemas"], "native_limits": {}})).json()[
                "ready"] is True
        return FakeCliProcess(["{}", _row("daydream_host_tools_ready")], hang=True)
    return FakeCliProcess(["1.6.0" if case == "old-version" else "1.10.0"] if is_version else [], hang=not is_version)


def _pre_ready_stall_lines(case: str) -> list[str] | None:
    if case in {"stall-process-start", "stall-first-line"}:
        return []
    if case in {"stall-ready", "stall-ready-unbound", "stall-after-provider", "stall-deadline-bound"}:
        return {
            "stall-after-provider": ["{}", _row("daydream_provider_request", system_prompt="p")],
            "stall-ready-unbound": ["booting..."],
        }.get(case, ["{}"])
    return None


async def _converse_host_peer(case: str, env: dict[str, str], proc: FakeCliProcess) -> None:
    if (stall_lines := _pre_ready_stall_lines(case)) is not None:
        if stall_lines:
            await proc.deliver(stall_lines)
        return
    packet = json.loads(Path(env["DAYDREAM_PI_PACKET"]).read_text())
    host = packet["host"]
    async with httpx.AsyncClient(base_url=host["url"], trust_env=False,
                                 headers={"Authorization": host["authorization"]}) as client:
        ready = (await client.post("/ready", json={"schemas": packet["schemas"], "native_limits": {}})).json()
        assert ready["ready"] is True
        lines = {"refused": ["{}", _row("daydream_host_tools_failed")], "fatal": [
            "{}", _row("daydream_host_tools_ready"),
            _row("daydream_host_tool_fatal", id="s", outcome="fatal", error="TOKEN=fatal-canary")]}.get(
            case, ["{}", _row("daydream_host_tools_ready")])
        if case in {"accepted", "resent"}:
            tools: list[dict[str, object]] = [
                {"name": name, "description": "Read", "parameters": {"type": "object"},
                 "sourceInfo": {"path": env["DAYDREAM_PI_PACKET"]}} for name in ("read", "grep", "ls", "find")]
            tools.append({"name": "structured_output", "description": host["authorization"],
                          "parameters": {**packet["schemas"]["structured_output"],
                                         "examples": [packet["source_root"], env["DAYDREAM_PI_PACKET"]]}})
            lines.append(_row("daydream_system_prompt", system_prompt="assembled", tools=tools))
            if case == "resent":  # the host has read the failed turn and Pi's announcement before any host call
                await proc.deliver([*lines, *_turn("error", errorMessage="terminated: read ETIMEDOUT"),
                                 _row("agent_end", willRetry=True)])
                lines = []
            await client.post("/admit", json={"id": "r", "name": "read"})
            reply = (await client.post("/call", json={"id": "s", "name": "structured_output",
                                                      "arguments": {"answer": "ok"}, "terminal": True})).json()
            assert reply["is_error"] is False
    proc.finish([*lines, *_turn("toolUse"), _row("agent_settled")])


def _host_peer(monkeypatch: pytest.MonkeyPatch, case: str) -> list[FakeCliProcess]:
    """A scripted Pi peer: answers ``--version``, then drives readiness and submission like the extension."""
    monkeypatch.setenv("PATH", "")
    procs: list[FakeCliProcess] = []

    async def fake_exec(*argv: str, env: dict[str, str], **_kwargs: object) -> FakeCliProcess:
        assert argv[0] == "pi"
        proc = await _spawn_peer_proc(case, argv, env)
        procs.append(proc)
        if "--version" not in argv and case != "stall-post-ready":
            asyncio.get_running_loop().create_task(_converse_host_peer(case, env, proc))
        return proc

    monkeypatch.setattr(_SPAWN, fake_exec)
    return procs


def _assert_lifecycle_idempotency(monkeypatch: pytest.MonkeyPatch) -> None:
    with monkeypatch.context() as ctx:
        fake = FakeClock(monotonic_value=0.0).install(ctx)
        c = LifecycleCollector(attempt=1, started_at=0.0)
        c.activate("pi")
        fake.advance(1.0)
        c.process_started()
        fake.advance(1.0)
        c.line()
        fake.advance(1.0)
        c.ready()
        fake.advance(7.0)
        c.process_started()
        c.line()
        c.ready()
        snap = c.finalize()
        assert snap is not None
        assert (snap.process_started_s, snap.first_line_s, snap.ready_s, snap.last_progress_s, snap.lines) == (
            1.0, 2.0, 3.0, 10.0, 2)


def _assert_launch_timestamps(snap: AttemptLifecycle | None, monkeypatch: pytest.MonkeyPatch) -> None:
    assert snap is not None
    assert snap.process_started_s is not None
    assert snap.first_line_s is not None
    assert snap.ready_s is not None
    assert 0.0 <= snap.process_started_s <= snap.first_line_s <= snap.elapsed_s
    assert 0.0 <= snap.process_started_s <= snap.ready_s <= snap.elapsed_s
    _assert_lifecycle_idempotency(monkeypatch)


async def _assert_late_spawn_reaped(monkeypatch: pytest.MonkeyPatch) -> None:
    late_proc = FakeCliProcess([], hang=True)

    async def _late_exec(*_args: object, **_kwargs: object) -> FakeCliProcess:
        try:
            await asyncio.Event().wait()
        except asyncio.CancelledError:
            return late_proc
        raise AssertionError("unreachable")

    with monkeypatch.context() as ctx:
        ctx.setattr(_SPAWN, _late_exec)
        orig = asyncio.timeout
        ctx.setattr("daydream.backends.driver.asyncio.timeout",
                    lambda delay: orig(0.0) if delay == 62.0 else orig(delay))
        lifecycle = LifecycleCollector(attempt=1, started_at=clock.monotonic())
        lifecycle.activate("codex")
        wrapper = CliProcess("codex", SpawnSpec(["codex"], {}), lifecycle)
        with pytest.raises(StreamStalledError) as raised:
            await wrapper.start(62.0)
        assert (raised.value.stage, raised.value.pre_call) == ("launch_process_start", True)
        assert await wrapper.close(2.0) is False
        snap = lifecycle.finalize()
        assert snap is not None
        assert snap.process_started_s is not None
        assert (late_proc.terminate_calls, late_proc.reaped) == (1, True)
    await _assert_post_cleanup_late_spawn_reaped(monkeypatch)
    await _assert_codex_and_unbound_launch_stage(monkeypatch, raised.value)


async def _assert_post_cleanup_late_spawn_reaped(monkeypatch: pytest.MonkeyPatch) -> None:
    release = asyncio.Event()
    late_proc = FakeCliProcess([], hang=True)

    async def _delayed_exec(*_args: object, **_kwargs: object) -> FakeCliProcess:
        try:
            await release.wait()
        except asyncio.CancelledError:
            await release.wait()
        return late_proc

    with monkeypatch.context() as ctx:
        ctx.setattr(_SPAWN, _delayed_exec)
        orig = asyncio.timeout
        ctx.setattr("daydream.backends.driver.asyncio.timeout",
                    lambda delay: orig(0.0) if delay == 62.0 else orig(delay))
        lifecycle = LifecycleCollector(attempt=1, started_at=clock.monotonic())
        lifecycle.activate("codex")
        wrapper = CliProcess("codex", SpawnSpec(["codex"], {}), lifecycle)
        with pytest.raises(StreamStalledError):
            await wrapper.start(62.0)
        spawn = wrapper._spawn  # noqa: SLF001 - observe deterministic late-spawn completion
        assert spawn is not None
        assert await wrapper.close(0.0) is True
        release.set()
        await asyncio.gather(spawn, return_exceptions=True)
        await asyncio.gather(*list(wrapper._late_reaps))  # noqa: SLF001 - join armed late reaper deterministically
        snap = lifecycle.finalize()
    assert snap is not None
    assert (snap.process_started_s is not None, snap.returncode is not None) == (True, True)
    assert (late_proc.terminate_calls, late_proc.reaped) == (1, True)
    await _assert_driver_owns_late_spawn(monkeypatch)


async def _assert_driver_owns_late_spawn(monkeypatch: pytest.MonkeyPatch) -> None:
    release = asyncio.Event()
    late_proc = FakeCliProcess([], hang=True)

    async def _delayed_exec(*_args: object, **_kwargs: object) -> FakeCliProcess:
        try:
            await release.wait()
        except asyncio.CancelledError:
            await release.wait()
        return late_proc

    codec = SimpleNamespace(
        spec=SpawnSpec(["codex"], {}),
        reap_timeout_s=None,
        cleanup_timeout_s=None,
        line_timeout=lambda: 62.0,
        decode=lambda _line: (),
        closing=lambda: None,
        finalize=lambda _status: (),
        failed=lambda _error, _status: (),
    )
    driver = SubprocessJsonlDriver("codex")
    with monkeypatch.context() as ctx:
        ctx.setattr(_SPAWN, _delayed_exec)
        orig = asyncio.timeout
        ctx.setattr("daydream.backends.driver.asyncio.timeout",
                    lambda delay: orig(0.0) if delay == 62.0 else orig(delay))
        lifecycle = LifecycleCollector(attempt=1, started_at=clock.monotonic())
        lifecycle.activate("codex")
        token = lifecycle.bind()
        try:
            with pytest.raises(StreamStalledError):
                async for _ in driver.run(codec):
                    pass
            assert len(driver._live) == 1  # noqa: SLF001 - verify pending late spawn stays owned by driver
            release.set()
            await driver.cancel()
        finally:
            LifecycleCollector.reset(token)
        snap = lifecycle.finalize()
    assert not driver._live  # noqa: SLF001 - discarded once late spawn settles
    assert snap is not None
    assert (snap.process_started_s is not None, snap.returncode is not None) == (True, True)
    assert (late_proc.terminate_calls, late_proc.reaped) == (1, True)


async def _assert_unbound_pi_launch_stage(monkeypatch: pytest.MonkeyPatch) -> None:
    for lines, expected_stage, expected_pre_call in (
        ([], "launch_first_line", True),
        (["{}"], None, False),
    ):
        unbound_lifecycle = LifecycleCollector(attempt=1, started_at=clock.monotonic())
        unbound_token = unbound_lifecycle.bind()
        try:
            install_fake_cli_process(monkeypatch, "pi", lines=lines, hang=True)
            patch_stall_when_blocked(monkeypatch)
            with pytest.raises(StreamStalledError) as unbound_err:
                await collect(PiBackend(model="m").execute(Path("/tmp"), AgentRequest("p")), [])
        finally:
            LifecycleCollector.reset(unbound_token)
        unbound_snap = unbound_lifecycle.finalize()
        assert (unbound_err.value.stage, unbound_err.value.pre_call) == (expected_stage, expected_pre_call)
        assert unbound_snap is not None
        assert unbound_snap.expired == expected_stage
    spawn_lifecycle = LifecycleCollector(attempt=1, started_at=clock.monotonic())
    spawn_token = spawn_lifecycle.bind()
    try:
        with monkeypatch.context() as ctx:
            async def _hang_exec(*_args: object, **_kwargs: object) -> FakeCliProcess:
                await asyncio.Event().wait()
                raise AssertionError("unreachable")

            ctx.setattr(_SPAWN, _hang_exec)
            orig = asyncio.timeout
            ctx.setattr("daydream.backends.driver.asyncio.timeout",
                        lambda delay: orig(0.0) if delay is not None and delay > 60.5 else orig(delay))
            with pytest.raises(StreamStalledError) as spawn_stall:
                await collect(PiBackend(model="m").execute(Path("/tmp"), AgentRequest("p")), [])
    finally:
        LifecycleCollector.reset(spawn_token)
    spawn_snap = spawn_lifecycle.finalize()
    assert (spawn_stall.value.stage, spawn_stall.value.pre_call) == ("launch_process_start", True)
    assert spawn_snap is not None
    assert spawn_snap.expired == "launch_process_start"


async def _assert_codex_and_unbound_launch_stage(monkeypatch: pytest.MonkeyPatch,
                                                   spawn_err: StreamStalledError) -> None:
    codex_lifecycle = LifecycleCollector(attempt=1, started_at=clock.monotonic())
    codex_lifecycle.activate("codex")
    token = codex_lifecycle.bind()
    try:
        codec = CodexCodec(SpawnSpec(["codex", "--cd", "/tmp", "--model", "m"], {}), CodexSettings(),
                           idle_s=60.0, host=None, resumable=False)
        list(codec.failed(spawn_err, ExitStatus(-15, cleanup_expired=False)))
    finally:
        LifecycleCollector.reset(token)
    codex_snap = codex_lifecycle.finalize()
    assert codex_snap is not None
    assert codex_snap.expired == "launch_process_start"
    codex_fl = LifecycleCollector(attempt=1, started_at=clock.monotonic())
    codex_fl.activate("codex")
    fl_token = codex_fl.bind()
    try:
        fl_codec = CodexCodec(SpawnSpec(["codex", "--cd", "/tmp", "--model", "m"], {}), CodexSettings(),
                              idle_s=60.0, host=None, resumable=False)
        with pytest.raises(StreamStalledError) as fl_err:
            list(fl_codec.failed(StreamStalledError("codex", 60.0), ExitStatus(-15, cleanup_expired=False)))
    finally:
        LifecycleCollector.reset(fl_token)
    assert (fl_err.value.stage, fl_err.value.pre_call) == ("launch_first_line", True)
    fl_snap = codex_fl.finalize()
    assert fl_snap is not None
    assert fl_snap.expired == "launch_first_line"
    await _assert_codex_ready_stall()
    await _assert_unbound_pi_launch_stage(monkeypatch)


async def _assert_codex_ready_stall() -> None:
    spec = SpawnSpec(["codex", "--cd", "/tmp", "--model", "m"], {})
    for bound, expected_stage in ((True, "launch_ready"), (False, "preterminal_stream")):
        lc = LifecycleCollector(attempt=1, started_at=clock.monotonic())
        lc.activate("codex")
        tok = lc.bind()
        try:
            host = (SimpleNamespace(ready=False, binding=SimpleNamespace(fatal_error=None))
                    if bound else None)
            codec = CodexCodec(
                spec, CodexSettings(), idle_s=60.0,
                host=cast("Any", host),
                resumable=False)
            list(codec.decode('{"type":"thread.started","thread_id":"t1"}'))
            if bound and host is not None:
                with pytest.raises(StreamStalledError) as err:
                    list(codec.failed(StreamStalledError("codex", 60.0), ExitStatus(-15, cleanup_expired=False)))
                assert (err.value.stage, err.value.pre_call) == ("launch_ready", True)
                host.ready = True
                list(codec.decode('{"type":"turn.started"}'))
            else:
                list(codec.failed(StreamStalledError("codex", 60.0), ExitStatus(-15, cleanup_expired=False)))
        finally:
            LifecycleCollector.reset(tok)
        snap = lc.finalize()
        assert snap is not None
        assert (snap.expired, snap.ready_s is not None) == (expected_stage, bound)


async def _assert_launch_stall(case: str, stall: StreamStalledError, snap: AttemptLifecycle | None,
                               spawn_timeouts: list[float | None], monkeypatch: pytest.MonkeyPatch) -> None:
    if case in {"stall-after-provider", "stall-post-ready"}:
        assert (stall.stage, stall.pre_call) == (None, False)
        assert snap is not None
        assert snap.expired is None
        return
    stage = {
        "stall-process-start": "launch_process_start",
        "stall-first-line": "launch_first_line",
        "stall-ready": "launch_ready",
        "stall-ready-unbound": "launch_ready",
    }[case]
    expected_msg = (f"pi CLI did not finish launching within {stall.timeout_s:g}s during {stage}; "
                    "the subprocess was terminated.")
    assert (stall.cli, stall.stage, stall.pre_call, str(stall)) == ("pi", stage, True, expected_msg)
    assert stall.timeout_s == pytest.approx(62.0, abs=1.0)
    assert "DAYDREAM_STREAM_IDLE_TIMEOUT_S" not in str(stall)
    assert spawn_timeouts
    assert spawn_timeouts[-1] == pytest.approx(62.0, abs=1.0)
    if case == "stall-ready-unbound":
        assert snap is None
        return
    assert snap is not None
    assert (snap.process_started_s is not None) == (case != "stall-process-start")
    assert snap.ready_s is None
    assert (snap.first_line_s is not None) == (case == "stall-ready")
    assert snap.expired == stage
    if case == "stall-process-start":
        assert spawn_timeouts == [pytest.approx(62.0, abs=0.5)]
        await _assert_late_spawn_reaped(monkeypatch)


def _patch_spawn_timeout(monkeypatch: pytest.MonkeyPatch, case: str) -> list[float | None]:
    seen: list[float | None] = []
    if case == "stall-process-start":
        orig = asyncio.timeout

        def _timeout(delay: float | None) -> asyncio.Timeout:
            if delay is not None and delay > 60.5:
                seen.append(delay)
                return orig(0.0)
            return orig(delay)

        monkeypatch.setattr("daydream.backends.driver.asyncio.timeout", _timeout)
    return seen


def _assert_accepted_host_result(
    recorder_path: Path, events: list[AgentEvent], binding: HostToolBinding, procs: list[FakeCliProcess], case: str,
) -> None:
    extra = read_trajectory(recorder_path)["extra"]
    (recorded,) = extra["subtrajectories"][0]["requests"]
    context = extra["request_contexts"][recorded["context_sha256"]]
    assert context["system_prompt"] == "assembled"
    assert context["tools"] == [
        *({"name": name, "description": "Read", "parameters": {"type": "object"}}
          for name in ("read", "grep", "ls", "find")),
        {"name": "structured_output", "description": "Bearer [REDACTED_CREDENTIAL]",
         "parameters": {**_SCHEMA, "examples": ["[REDACTED_CREDENTIAL]"] * 2}}]
    assert recorded["tools_sha256"] == context["tools_sha256"] == hashlib.sha256(
        canonical_json(context["tools"]).encode()).hexdigest()
    assert (binding.accepted_result, binding.calls, binding.cleanup_complete) == ({"answer": "ok"}, 2, True)
    assert _first(events, ResultEvent).structured_output == {"answer": "ok"}
    assert any(isinstance(e, DiagnosticEvent) and e.code == "pi_native_capacity" for e in events)
    assert all(proc.reaped or proc.returncode is not None for proc in procs)
    assert [e.finish_reason for e in events if isinstance(e, TurnEndEvent)] == [
        *(["error"] if case == "resent" else []), "toolUse"]


@pytest.mark.parametrize(
    "case",
    ["accepted", "resent", "unsubmitted", "old-version", "refused", "fatal",
     "stall-process-start", "stall-first-line", "stall-ready", "stall-ready-unbound",
     "stall-after-provider", "stall-post-ready", "stall-deadline-bound"],
)
async def test_host_tools_admit_and_accept_through_the_shared_endpoint(
    monkeypatch: pytest.MonkeyPatch, case: str, tmp_path: Path,
) -> None:
    """Readiness precedes provider work; only a host-accepted submission is the result, also after a resend."""
    ttl = (900 if case == "stall-post-ready" else
           10 if case == "stall-deadline-bound" else
           (120 if case.startswith("stall-") else 60))
    binding = HostToolBinding(deadline=clock.monotonic() + ttl, accept=lambda value: value)
    procs = _host_peer(monkeypatch, case)
    stall_timeouts = patch_stall_when_blocked(monkeypatch) if case.startswith("stall-") else []
    request = AgentRequest("Review", HostToolOutput(_SCHEMA, binding), read_only=True, persist_session=False)
    expected = {
        "unsubmitted": UnsubmittedTurn, "old-version": PiError, "refused": PiError, "fatal": PiError,
        "stall-process-start": StreamStalledError, "stall-first-line": StreamStalledError,
        "stall-ready": StreamStalledError, "stall-ready-unbound": StreamStalledError,
        "stall-after-provider": StreamStalledError, "stall-post-ready": StreamStalledError,
        "stall-deadline-bound": BudgetExhausted,
    }.get(case)
    collector = None if case == "stall-ready-unbound" else LifecycleCollector(attempt=1, started_at=clock.monotonic())
    token = None if collector is None else collector.bind()
    try:
        if expected is not None:
            events: list[AgentEvent] = []
            with monkeypatch.context() as exec_ctx:
                spawn_timeouts = _patch_spawn_timeout(exec_ctx, case)
                with pytest.raises(expected) as raised:
                    await collect(PiBackend(model="m").execute(Path("/tmp"), request), events)
            assert (binding.accepted, binding.accepted_result, "fatal-canary" in repr(events)) == (False, None, False)
            if case == "stall-deadline-bound":
                snap = None if collector is None else collector.finalize()
                assert snap is not None
                assert snap.expired is None
                assert isinstance(raised.value.__cause__, StreamStalledError)
            elif case.startswith("stall-"):
                snap = None if collector is None else collector.finalize()
                await _assert_launch_stall(case, cast("StreamStalledError", raised.value), snap,
                                           spawn_timeouts or stall_timeouts, monkeypatch)
            return
        recorder = make_recorder(tmp_path)
        backend = PiBackend(model="m")
        backend.bind_review_context(tmp_path)
        async with recorder, recorder.invocation(phase=DaydreamPhase.REVIEW) as invocation:
            events = [event async for event in backend.execute(tmp_path, request)]
            for event in events:
                invocation.observe(event)
    finally:
        if token is not None:
            LifecycleCollector.reset(token)
    if case == "accepted" and collector is not None:
        _assert_launch_timestamps(collector.finalize(), monkeypatch)
    _assert_accepted_host_result(recorder.path, events, binding, procs, case)


async def test_hosted_policy_requires_a_fresh_read_only_bound_submission() -> None:
    binding = HostToolBinding(deadline=clock.monotonic() + 60, accept=lambda value: value)
    with pytest.raises(UnsupportedHostedPolicy, match="fresh, nonpersistent"):
        check_hosted_request(AgentRequest("p", HostToolOutput(_SCHEMA, binding), read_only=True), bound=True)
    binding.host_tools["unknown"] = binding.host_tools.get("unknown")  # type: ignore[assignment]
    request = AgentRequest("p", HostToolOutput(_SCHEMA, binding), read_only=True, persist_session=False)
    with pytest.raises(UnsupportedHostedPolicy, match="exact operator"):
        check_hosted_request(request, bound=True)


@pytest.mark.parametrize(("fault", "message"), [
    ("overlap", "disjoint"), ("loader", "loader overrides"), ("link", "auth.json cannot be a link"),
    ("extensions", "without packages"), ("leftover", "remove skills"), ("drift", "changed after review binding")])
def test_hosted_binding_requires_an_isolated_resource_free_operator_directory(
    tmp_path: Path, fault: str, message: str,
) -> None:
    operator, source = tmp_path / "operator", tmp_path / "source"
    operator.mkdir()
    source.mkdir()
    if fault == "link":
        (operator / "auth.json").symlink_to(source)
    if fault == "leftover":
        (operator / "skills").mkdir()
    (operator / "settings.json").write_text('{"extensions": ["x"]}' if fault == "extensions" else "{}")
    environment = {"NODE_OPTIONS": "--require=x"} if fault == "loader" else {}
    settings = PiSettings(provider="nous", agent_dir=source if fault == "overlap" else operator, hosted_read_only=True)
    backend = PiBackend(model="m", execution_input=replace(
        BackendExecutionInput.from_environment(environment, backend="pi"), settings=settings))
    if fault == "drift":
        backend.bind_review_context(source)
        (operator / "settings.json").write_text('{"defaultModel": "other"}')
    with pytest.raises(UnsupportedHostedPolicy, match=message):
        backend.bind_review_context(source)


_META = "daydream_provider_stream_meta"
_SECRET_HEADERS = {"Authorization": "Bearer auth-canary", "Cookie": "session=cookie-canary",
                   "Set-Cookie": "sid=setcookie-canary", "X-Api-Key": "apikey-canary"}
_SAFE_HEADERS = {"x-request-id": "req-wire-1", "x-openrouter-provider": "HeaderFallbackProvider",
                 "openai-processing-ms": "142", "x-ratelimit-remaining-requests": "99"}
_MODEL = {"model": "deepseek/deepseek-v4.1-flash-1214", "provider": "openrouter"}
_SAMPLING = {"temperature": 0.25, "top_p": 0.9, "max_tokens": 2048, "seed": 7, "logprobs": True, "top_logprobs": 2}


def _text(text: str) -> dict[str, list[dict[str, str]]]:
    return {"content": [{"type": "text", "text": text}]}


async def test_pi_wire_telemetry_rollout_metrics_tool_timing_and_compaction() -> None:
    """Pi records wire sampling, headers, ttft, reasoning/cache_write, tool timing, rollout, retry reset, compaction."""
    # Strict chat providers convert optional native inputs into required, nullable fields.
    read = {"name": "read", "description": "Read", "parameters": {
        "type": "object", "properties": {"offset": {"anyOf": [{"type": "integer"}, {"type": "null"}]}},
        "required": ["offset"], "additionalProperties": False}}
    listing = {"name": "ls", "description": "List", "parameters": {"type": "object", "required": []}}
    frames = [
        _row("session", id="wire-telemetry"),
        # Turn 1: converted declarations, sampling without messages or keys, safe headers and stream metadata.
        _row("daydream_provider_request", system_prompt="assembled", tools=[read, listing],
             sampling={**_SAMPLING, "messages": ["ignored"], "api_key": "sk-never"}),
        _row("daydream_provider_response", status=200, headers={
            **{name.title(): value for name, value in _SAFE_HEADERS.items()}, **_SECRET_HEADERS}),
        _row("turn_start"), _row("message_start", message={"role": "assistant"}),
        _row("message_update", assistantMessageEvent={"type": "text_delta", "contentIndex": 0, "delta": "hi"}),
        _row(_META, upstream_provider="Fireworks", prompt_token_ids=[101, 202, 303], token_ids=[404, 505], logprobs=[
            {"token": "h", "logprob": -0.1, "bytes": [104], "top_logprobs": [{"token": "h", "logprob": -0.1}]},
            {"token": "i", "logprob": -0.2, "bytes": [105]}]),
        _end(**_MODEL, responseId="resp-wire-1", stopReason="toolUse", content=_text("hi")["content"], usage={
            "input": 100, "output": 20, "cacheRead": 5, "cacheWrite": 15, "reasoning": "bad", "reasoningTokens": 0,
            "cost": {"total": 0.002}}),  # A malformed spelling falls back to the next one.
        *_tool("call-timed", "read", isError=False, durationMs=12.5, result=_text("x = 1")),
        *_tool("call-mono", "ls", isError=False, result=_text("a.py")),
        _row("turn_end", message={"role": "assistant", **_MODEL, "stopReason": "toolUse"}),
        # Compaction between turns: a step diagnostic and a summary-free phase event.
        _row("compaction_start", reason="threshold"),
        _row("compaction_end", reason="threshold", aborted=False, willRetry=False, result={
            "summary": "TOKEN=secret-compaction-summary", "tokensBefore": 80000, "estimatedTokensAfter": 20000,
            "usage": {"input": 50, "output": 10, "reasoning": 4, "cacheWrite": 0, "cost": {"total": 0.001}}}),
        # Turn 2: a retried provider request clears stale metadata; huge JSON ints drop without OverflowError;
        # misaligned token_ids/logprobs drop token_ids and mark truncated; a header names the upstream.
        _row("daydream_provider_request", system_prompt="assembled", tools=[], sampling={"temperature": 0.9}),
        _row("daydream_provider_response", status=429, headers={"X-OpenRouter-Provider": "StaleProvider"}),
        _row(_META, upstream_provider="StaleStream", token_ids=[999]),
        _row("daydream_provider_request", sampling={"temperature": 10**400}),
        _row("daydream_provider_response", status=200, headers={
            "X-Upstream-Provider": "Together", "X-Envoy-Upstream-Service-Time": "88"}),
        _row("turn_start"), _row("message_start", message={"role": "assistant"}),
        _row(_META, token_ids=[901, 902], logprobs=[{"token": "done", "logprob": -0.3},
                                                    {"token": "huge", "logprob": 10**400}]),
        _end(**_MODEL, stopReason="stop", content=_text("done")["content"], usage={"input": 40, "output": 30,
             "completion_tokens_details": {"reasoning_tokens": 12}, "cost": {"total": 0.003}}),
        *_tool("call-overflow", "ls", isError=False, durationMs=10**400, result=_text("ok")),
        _row("turn_end", message={"role": "assistant", **_MODEL, "stopReason": "stop"}),
    ]
    events, _ = await _run(PiBackend(model="fixture-model"), frames)
    assert not [canary for canary in ("canary", "secret-compaction-summary", "sk-never") if canary in repr(events)]
    assert [(e.system_prompt, e.tools, e.controls.tool_count) for e in events if isinstance(e, RequestEvent)][1:] == [
        ("assembled", [read, listing], 2), ("assembled", [], 0)]  # The unchanged retry carries no duplicate context.
    gen1, gen2 = [cast("dict[str, Any]", e.generation) for e in events if isinstance(e, TurnEndEvent)]
    assert (gen1["upstream_provider"], gen1["response_status"], gen1["response_headers"], gen1["sampling"]) == (
        "Fireworks", 200, _SAFE_HEADERS, _SAMPLING)
    assert (gen1["ttft_ns"] >= 0, gen1["prompt_token_ids"], gen1["token_ids"], "truncated" in gen1,
            gen1["response_id"]) == (True, [101, 202, 303], [404, 505], False, "resp-wire-1")
    assert gen1["logprobs"] == [{"token": "h", "logprob": -0.1, "top_logprobs": [{"token": "h", "logprob": -0.1}]},
                                {"token": "i", "logprob": -0.2}]
    assert {"ttft_ns", "sampling", "token_ids"}.isdisjoint(gen2)
    assert (gen2["logprobs"], gen2["truncated"], gen2["upstream_provider"]) == (
        [{"token": "done", "logprob": -0.3}], True, "Together")
    assert gen2["response_headers"] == {"x-upstream-provider": "Together", "x-envoy-upstream-service-time": "88"}
    assert [e.duration_ms for e in events if isinstance(e, ToolResultEvent)] == [12.5, None, None]
    usages = [(e.scope, e.usage.reasoning_tokens, e.usage.cache_creation_tokens) for e in events
              if isinstance(e, UsageEvent)]
    assert usages == [("turn", 0, 15), ("turn", 12, None), ("total", 16, 15)]
    assert [e.metadata for e in events if isinstance(e, DiagnosticEvent) and e.code == "pi_compaction"] == [
        {"phase": "start", "reason": "threshold"}, {"phase": "end", "tokensBefore": 80000,
                                                   "estimatedTokensAfter": 20000, "reason": "threshold",
                                                   "aborted": False, "willRetry": False}]


def _bound_hosted_pi(tmp_path: Path, bindir: Path) -> PiBackend:
    operator, source = tmp_path / "operator", tmp_path / "source"
    operator.mkdir(exist_ok=True)
    source.mkdir(exist_ok=True)
    (operator / "settings.json").write_text("{}")
    settings = PiSettings(provider="nous", agent_dir=operator, hosted_read_only=True)
    execution = replace(BackendExecutionInput.from_environment({"PATH": str(bindir)}, backend="pi"), settings=settings)
    backend = PiBackend(model="m", execution_input=execution)
    backend.bind_review_context(source)
    return backend


def _make_fake_bin(bindir: Path, *, pi_target: Path | None = None) -> None:
    bindir.mkdir()
    for name in ("node", "pi"):
        if name == "pi" and pi_target is not None:
            pi_target.write_text("#!/bin/sh\n")
            pi_target.chmod(0o700)
            (bindir / name).symlink_to(pi_target)
        else:
            script = bindir / name
            script.write_text("#!/bin/sh\n")
            script.chmod(0o700)


async def _assert_shim_and_relative_path_cache_behavior(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, probed: list[str],
    pi_replies: list[tuple[int, str] | Exception],
) -> None:
    shim_bin, shim = tmp_path / "shim-bin", tmp_path / "volta-shim"
    shim_bin.mkdir()
    shim.write_text("#!/bin/sh\n")
    shim.chmod(0o700)
    (shim_bin / "node").symlink_to(shim)
    (shim_bin / "pi").symlink_to(shim)
    probed.clear()
    pi_replies[:] = [(0, PI_VERSION)]
    shim_backend = _bound_hosted_pi(tmp_path, shim_bin)
    await shim_backend.validate_hosted_policy()
    await shim_backend.validate_hosted_policy()
    assert probed == ["node", "pi"]
    monkeypatch.chdir(shim_bin)
    probed.clear()
    pi_replies[:] = [(0, PI_VERSION), (0, PI_VERSION)]
    rel_backend = _bound_hosted_pi(tmp_path, Path())
    await rel_backend.validate_hosted_policy()
    await rel_backend.validate_hosted_policy()
    assert probed == ["node", "pi", "node", "pi"]


async def test_version_probe_cache_keys_on_binary_stat_and_never_caches_failures(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verified binaries cache by (command, resolved stat, PATH); shims, relative PATH and updates stay safe."""
    monkeypatch.setattr("daydream.backends.pi._VERSION_CACHE", {})
    bindir, real_pi = tmp_path / "bin", tmp_path / "real-pi"
    _make_fake_bin(bindir, pi_target=real_pi)
    probed: list[str] = []
    pi_replies: list[tuple[int, str] | Exception] = [(0, PI_VERSION), (0, PI_VERSION)]

    async def fake_exec(*argv: str, **_kwargs: object) -> FakeCliProcess:
        probed.append(argv[0])
        if argv[0] == "node":
            return FakeCliProcess(["v24.18.1"])
        reply = pi_replies.pop(0)
        if isinstance(reply, Exception):
            raise reply
        proc = FakeCliProcess([reply[1]])
        proc.returncode = reply[0]
        return proc

    monkeypatch.setattr(_SPAWN, fake_exec)
    backend = _bound_hosted_pi(tmp_path, bindir)
    await backend.validate_hosted_policy()
    await backend.validate_hosted_policy()
    assert probed == ["node", "pi"]
    stat = real_pi.stat()
    real_pi.write_text("#!/bin/sh\n# updated binary\n")
    os.utime(real_pi, ns=(stat.st_atime_ns, stat.st_mtime_ns + 1_000_000))
    await backend.validate_hosted_policy()
    assert probed == ["node", "pi", "pi"]
    await _assert_shim_and_relative_path_cache_behavior(tmp_path, monkeypatch, probed, pi_replies)
    probed.clear()
    with monkeypatch.context() as scoped:
        scoped.setattr("daydream.backends.pi.PI_VERSION", "9.9.9")
        with pytest.raises(UnsupportedHostedPolicy, match=rf"reported {PI_VERSION!r}; expected 9\.9\.9"):
            await backend.validate_hosted_policy()
    assert probed == []
    _make_fake_bin(bindir2 := tmp_path / "bin2")
    probed.clear()
    pi_replies[:] = [(0, "1.6.0"), (1, PI_VERSION), OSError("missing"), (0, PI_VERSION)]
    backend2 = _bound_hosted_pi(tmp_path, bindir2)
    for _ in range(3):
        with pytest.raises(UnsupportedHostedPolicy):
            await backend2.validate_hosted_policy()
    await backend2.validate_hosted_policy()
    await backend2.validate_hosted_policy()
    assert probed == ["node", "pi", "pi", "pi", "pi"]


async def test_an_unanswered_version_probe_is_a_final_timeout_not_an_unsupported_version(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Each command gets the whole allowance; no answer says nothing about the installed version."""
    waits: list[tuple[str, float]] = []

    async def probe(_driver: object, argv: list[str], *_args: object, timeout_s: float,
                    **_kwargs: object) -> tuple[int | None, list[str]]:
        waits.append((argv[0], timeout_s))
        return (0, ["v24.18.1"]) if argv[0] == "node" else (None, [])

    monkeypatch.setattr(SubprocessJsonlDriver, "probe", probe)
    with pytest.raises(PiError, match="`pi --version` did not answer in time") as unanswered:
        await _bound_hosted_pi(tmp_path, tmp_path / "absent").validate_hosted_policy()
    assert waits == [("node", 60.0), ("pi", 60.0)]
    assert (unanswered.value.category, unanswered.value.retryable) == ("TIMEOUT", False)


async def test_host_tool_packet_marks_only_read_only_tools_parallel(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path,
) -> None:
    """Only non-mutating host tools enter ``parallel_tools``; mutating and terminal tools stay sequential.

    Starting the endpoint gets 60 seconds, and Pi's readiness event 62."""
    monkeypatch.setenv("PATH", "")
    timeout = Mock(wraps=asyncio.timeout)
    monkeypatch.setattr(asyncio, "timeout", timeout)
    packets: list[dict[str, Any]] = []

    async def fake_exec(*argv: str, env: dict[str, str], **_kwargs: object) -> FakeCliProcess:
        if "--version" in argv:
            return FakeCliProcess([PI_VERSION])
        packet = json.loads(Path(env["DAYDREAM_PI_PACKET"]).read_text())
        packets.append(packet)
        if "host" not in packet:
            return FakeCliProcess(["{}", *_submission("done"), *_turn(), _row("agent_settled")])
        proc = FakeCliProcess([], hang=True)

        async def finish() -> None:
            host = packet["host"]
            async with httpx.AsyncClient(base_url=host["url"], trust_env=False,
                                         headers={"Authorization": host["authorization"]}) as client:
                await client.post("/ready", json={"schemas": packet["schemas"], "native_limits": {}})
                await client.post("/call", json={"id": "s", "name": "structured_output",
                                                 "arguments": {"answer": "ok"}, "terminal": True})
            proc.finish(["{}", _row("daydream_host_tools_ready"), *_turn("toolUse"), _row("agent_settled")])

        asyncio.get_running_loop().create_task(finish())
        return proc

    monkeypatch.setattr(_SPAWN, fake_exec)
    tool_schema: dict[str, JsonValue] = {"type": "object", "properties": {}, "additionalProperties": False}
    read_tool = HostTool(schema=tool_schema, callback=lambda _args: {"ok": True}, mutating=False)
    write_tool = HostTool(schema=tool_schema, callback=lambda _args: {"ok": True}, mutating=True)
    for host_tools in ({"review_source": read_tool, "review_admit": write_tool}, {"review_admit": write_tool}):
        binding = HostToolBinding(deadline=clock.monotonic() + 300, accept=lambda value: value, host_tools=host_tools)
        request = AgentRequest("Review", HostToolOutput(_SCHEMA, binding), read_only=True, persist_session=False)
        await collect(PiBackend(model="m").execute(tmp_path, request), [])
    await collect(PiBackend(model="m").execute(tmp_path, AgentRequest("Answer", JsonOutput(_SCHEMA))), [])
    limits = [call.args[0] or 0.0 for call in timeout.call_args_list]
    assert limits[0] == 60.0
    assert any(60.0 < limit <= 62.0 for limit in limits)
    assert packets[0]["parallel_tools"] == ["review_source"]
    assert set(packets[0]["schemas"]) == {"review_source", "review_admit", "structured_output"}
    assert packets[1]["parallel_tools"] == []
    assert "parallel_tools" not in packets[2]
