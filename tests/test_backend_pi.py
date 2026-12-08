"""Drive PiBackend.execute through canned JSONL and real protocol CLI fixtures."""

import asyncio
import hashlib
import json
import os
import tempfile
import uuid
from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast
from unittest.mock import AsyncMock, MagicMock, patch

import anyio
import httpx
import pytest
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

from daydream import clock as clock_mod
from daydream.agent import run_agent
from daydream.agent_retry import _resolve_retry_settings
from daydream.backends import (
    Backend,
    BackendExecutionInput,
    CostEvent,
    DiagnosticEvent,
    MetricsEvent,
    PiRequestConfig,
    RequestEvent,
    ResultEvent,
    RetryPolicy,
    TextEvent,
    ToolResultEvent,
    ToolStartEvent,
    TurnEndEvent,
)
from daydream.backends._subprocess import (
    DEFAULT_STREAM_IDLE_TIMEOUT_S,
    STREAM_IDLE_TIMEOUT_ENV,
    StreamStalledError,
    stream_idle_timeout_s,
)
from daydream.backends._transport import CliTransport
from daydream.backends.pi import (
    PiBackend,
    PiError,
)
from daydream.extensions.registry import Registry
from daydream.host_tools import HostTool, HostToolBinding, HostToolEndpoint, UnsubmittedTurn
from daydream.observability.config import ObservabilityConfig
from daydream.observability.runtime import trace_run
from daydream.operator_instructions import OPERATOR_GUIDANCE_LINE, OperatorInstructions
from daydream.review_budget import BudgetExhausted, BudgetLedger, ReasonCode, StopRecord
from daydream.run_context import InteractionPolicy, RunContext, bind_run_context
from daydream.trajectory import DaydreamPhase
from tests.harness.fake_cli_process import (
    FakeCliProcess,
    install_fake_cli_process,
    patch_stall_when_blocked,
)
from tests.harness.fake_clock import ControlledCancelScopes, FakeClock
from tests.harness.pi_replay import FIXTURES_DIR, make_mock_process, make_mock_process_from_fixture
from tests.harness.process_replay import replay_process
from tests.harness.trajectory import make_recorder, read_trajectory
from tools.harbor_export.harbor import export_views


def _case_dir(tmp_path: Path, index: int) -> Path:
    case = tmp_path / f"case-{index}"
    case.mkdir()
    return case


async def _complete_host_tools_handshake(
    env: dict[str, str], *, submit_args: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Post /ready (and optional terminal /admit + /submit) against a spawned Pi host-tools packet."""
    packet: dict[str, Any] = json.loads(Path(env["DAYDREAM_PI_HOST_PACKET"]).read_text(encoding="utf-8"))
    ready_payload: dict[str, Any] = {"tool_name": packet["tool_name"], "schema": packet["schema"]}
    if "host_tools" in packet:
        ready_payload["host_tools"] = packet["host_tools"]
    async with httpx.AsyncClient(
        base_url=packet["url"], trust_env=False, headers={"Authorization": packet["authorization"]},
    ) as client:
        await client.post("/ready", json=ready_payload)
        if submit_args is not None:
            await client.post(
                "/admit",
                json={"id": "submit", "name": "structured_output", "arguments": submit_args, "terminal": True},
            )
            await client.post("/submit", json={"id": "submit", "arguments": submit_args})
    return packet


async def _interrupted_pi_updates_retain_only_admitted_progress_case(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, kind: str,
) -> None:
    """Content-free Pi progress retains malformed/non-progress guards through interruption."""
    frames: list[dict[str, Any]] = [
        {"type": "session", "id": "private-session-canary"},
        {"type": "message_start", "message": {"role": "assistant"}},
        {"type": "message_update", "assistantMessageEvent": {"type": "heartbeat", "contentIndex": 0,
                                                             "delta": "private-canary"}},
        {"type": "message_update", "assistantMessageEvent": {"type": "text_delta", "contentIndex": 0, "delta": ""}},
        {"type": "message_update", "assistantMessageEvent": {"type": "thinking_delta", "contentIndex": True,
                                                             "delta": "private-canary"}},
        {"type": "message_update", "assistantMessageEvent": {"type": "toolcall_delta", "contentIndex": -1,
                                                             "delta": "private-canary"}},
        {"type": "tool_execution_update", "partialResult": {"content": [{"text": "private-canary"}]}},
    ]
    if kind == "tool":
        frames.extend([
            {"type": "message_end", "message": {"role": "assistant", "stopReason": "toolUse", "content": [
                {"type": "toolCall", "id": "active-tool", "name": "read", "arguments": {}},
            ]}},
            {"type": "tool_execution_start", "toolCallId": "active-tool", "toolName": "read", "args": {}},
            {"type": "tool_execution_update", "partialResult": "invalid"},
            {"type": "tool_execution_update", "partialResult": {"content": [{"text": "private-canary"}]}},
        ])
    elif kind == "generation":
        frames.extend({"type": "message_update", "assistantMessageEvent": {
            "type": f"{delta_kind}_delta", "contentIndex": index, "delta": delta,
        }} for index, (delta_kind, deltas) in enumerate((
            ("text", ["private-text-canary"]),
            ("thinking", ["private-", "thinking-canary"]),
            ("toolcall", ['{"path":', '"private-toolcall-canary"', '}']),
        )) for delta in deltas)
    lines = ["", "private stderr-canary", *[json.dumps(frame) for frame in frames]]
    spawner = install_fake_cli_process(monkeypatch, "pi", lines=lines, hang=True)
    monkeypatch.setenv("DAYDREAM_STREAM_IDLE_TIMEOUT_S", "0")
    clock = FakeClock().install(monkeypatch)
    controlled = ControlledCancelScopes()

    # Interrupt only after the real reader consumes every frame and blocks for more bytes.
    monkeypatch.setattr("daydream.agent.anyio",
                        SimpleNamespace(move_on_after=controlled.move_on_after, sleep=anyio.sleep))
    recorder = make_recorder(tmp_path, backend_name="pi")
    async with recorder:
        async with asyncio.TaskGroup() as tasks:
            turn = tasks.create_task(run_agent(
                PiBackend(model="test-model"), tmp_path, "review", phase=DaydreamPhase.REVIEW,
                budget=BudgetLedger("review", wall_s=0.05),
            ))
            with anyio.fail_after(15):
                await spawner.wait_for_read()
                assert len(controlled.scopes) == 1
                clock.advance(0.05)
                controlled.scopes[0].cancel()
                output, _, reason = await turn
    # The stop's progress facts tell a running tool from a generation still open when the deadline cut it.
    assert reason == StopRecord(ReasonCode.HOST_WALL_BUDGET_EXHAUSTION, "review", bound="review", limit=0.05,
                                spent=0.05, attempts=1, progress={
                                    "idle_s": None if kind == "diagnostic" else 0.05,
                                    "active_tools": int(kind == "tool"), "generation_open": kind != "tool"})
    assert output == ""
    trajectory = read_trajectory(recorder.path)
    evidence = trajectory["extra"]["subtrajectories"][0]["backend_lifecycle"]
    assert evidence["state"] == ("native_event" if kind == "tool" else "generating")
    assert evidence["generation_count"] == 1 and evidence["generation_open"] is (kind != "tool")
    assert evidence["idle_detection_enabled"] is False
    assert evidence["response_idle_timeout_s"] == 0.0 and evidence["tool_idle_timeout_s"] == 0.0
    assert evidence["raw_line_count"] == len(lines)
    assert (evidence["text_delta_count"], evidence["thinking_delta_count"], evidence["toolcall_delta_count"]) == (
        (1, 2, 3) if kind == "generation" else (0, 0, 0))
    assert evidence["tool_progress_count"] == int(kind == "tool")
    assert (evidence["last_progress_s"] is None) == (kind == "diagnostic")
    assert evidence["active_tool_count"] == int(kind == "tool")
    assert "private" not in json.dumps(evidence)
    assert spawner.procs[0].reaped and spawner.procs[0].returncode == -15


async def test_interrupted_pi_updates_retain_only_admitted_progress(tmp_path: Path) -> None:
    for index, kind in enumerate(["generation", "tool", "diagnostic"]):
        with pytest.MonkeyPatch.context() as mp:
            await _interrupted_pi_updates_retain_only_admitted_progress_case(
                monkeypatch=mp, tmp_path=_case_dir(tmp_path, index), kind=kind
            )



def test_backend_execution_input_rejects_unknown_backend() -> None:
    with pytest.raises(ValueError, match="unsupported backend for execution input: 'custom'"):
        BackendExecutionInput.from_environment({}, backend="custom")


@pytest.fixture
def pi_workspace(tmp_path: Path) -> Path:
    """Return a workspace whose ``.pi/settings.json`` selects a default model."""
    settings = tmp_path / ".pi" / "settings.json"
    settings.parent.mkdir()
    settings.write_text('{"defaultProvider": "openai", "defaultModel": "gpt-5.6-luna"}')
    return tmp_path


async def _run_and_capture_args(
    backend: Any,
    prompt: Any = "p",
    *,
    fixture: Any = "simple_text.jsonl",
    cwd: Path = Path("/tmp"),
    **kwargs: Any,
) -> tuple[Any, ...]:
    """Replay a fixture and return (argv, spawner) for exact command/environment assertions."""
    mock_proc = make_mock_process_from_fixture(fixture)
    _, mock_exec = await replay_process(backend, mock_proc, cwd, prompt, **kwargs)
    return list(mock_exec.call_args.args), mock_exec


async def _native_output_uses_finalized_transcript_order_and_requires_complete_settlement_case(fault: str) -> None:
    """Daydream selects settled successful submissions independently of execution completion order."""
    calls: list[dict[str, Any]] = [
        {"type": "toolCall", "id": call_id, "name": "structured_output", "arguments": {"answer": value}}
        for call_id, value in [("first", "first"), ("last", "last")]
    ]
    if fault == "domain-truncation":
        calls[-1]["arguments"]["truncation"] = {"truncated": True, "firstLineExceedsLimit": True}
    rows: list[dict[str, Any]] = [
        {"type": "agent_start"},
        {"type": "turn_start"},
        {"type": "message_end", "message": {"role": "assistant", "content": calls, "stopReason": "toolUse"}},
        *[
            {
                "type": "tool_execution_start",
                "toolCallId": call["id"],
                "toolName": "structured_output",
                "args": call["arguments"],
            }
            for call in calls
        ],
        # Parallel completion arrives in the reverse order; finalized messages remain transcript ordered.
        *[
            {
                "type": "tool_execution_end",
                "toolCallId": call["id"],
                "toolName": "structured_output",
                "isError": False,
                "result": {"content": [{"type": "text", "text": "Submitted."}], "details": call["arguments"]},
            }
            for call in reversed(calls)
        ],
        *[
            {
                "type": "message_end",
                "message": {
                    "role": "toolResult",
                    "toolCallId": call["id"],
                    "toolName": "structured_output",
                    "isError": False,
                    "content": [{"type": "text", "text": "Submitted."}],
                    "details": call["arguments"],
                },
            }
            for call in calls
        ],
        {"type": "turn_end", "message": {"role": "assistant", "content": calls, "stopReason": "toolUse"}},
        {"type": "agent_end", "messages": []},
        {"type": "agent_settled"},
    ]
    if fault == "failed-last":
        rows[5]["isError"] = True
        rows[-4]["message"]["isError"] = True
    elif fault in {"mixed-read", "mixed-read-first"}:
        read_call = {"type": "toolCall", "id": "read", "name": "read", "arguments": {"path": "api.py"}}
        calls.insert(0 if fault == "mixed-read-first" else len(calls), read_call)
        rows[3:3] = [
            {"type": "tool_execution_start", "toolCallId": "read", "toolName": "read", "args": read_call["arguments"]},
            {
                "type": "tool_execution_end",
                "toolCallId": "read",
                "toolName": "read",
                "isError": False,
                "result": {"content": [{"type": "text", "text": "VALUE = 1"}]},
            },
        ]
    elif fault == "null-details":
        rows[-4]["message"]["details"] = None
    elif fault == "oversized-details":
        rows[-4]["message"]["details"] = {"answer": "x" * (129 * 1024)}
    elif fault == "wrong-id":
        rows[-4]["message"]["toolCallId"] = "unassociated"
    elif fault == "unsettled":
        rows.pop()
    process = make_mock_process([json.dumps(row) for row in rows])
    if fault == "late-exit":
        process.wait.return_value = process.returncode = 7
    schema = {
        "type": "object",
        "properties": {
            "answer": {"type": "string"},
            "truncation": {
                "type": "object",
                "properties": {"truncated": {"type": "boolean"}, "firstLineExceedsLimit": {"type": "boolean"}},
            },
        },
        "required": ["answer"],
    }
    if fault in {"none", "domain-truncation", "failed-last", "mixed-read", "mixed-read-first"}:
        events, _ = await replay_process(
            PiBackend(model="fixture"), process, Path("/tmp"), "Answer", output_schema=schema
        )
        result = next(event for event in events if isinstance(event, ResultEvent))
        expected = {
            "answer": "first" if fault == "failed-last" else "last",
            **(
                {"truncation": {"truncated": True, "firstLineExceedsLimit": True}}
                if fault == "domain-truncation"
                else {}
            ),
        }
        assert result.structured_output == expected
        assert all(not event.truncated for event in events if isinstance(event, ToolResultEvent))
        assert [event.id for event in events if isinstance(event, ToolStartEvent)] == (
            ["read", "first", "last"] if fault in {"mixed-read", "mixed-read-first"} else ["first", "last"]
        )
    else:
        with pytest.raises(PiError):
            await replay_process(PiBackend(model="fixture"), process, Path("/tmp"), "Answer", output_schema=schema)


async def test_native_output_uses_finalized_transcript_order_and_requires_complete_settlement() -> None:
    for fault in [
        "none",
        "domain-truncation",
        "failed-last",
        "mixed-read",
        "mixed-read-first",
        "null-details",
        "oversized-details",
        "wrong-id",
        "unsettled",
        "late-exit",
    ]:
        await _native_output_uses_finalized_transcript_order_and_requires_complete_settlement_case(fault=fault)


async def test_pi_api_key_maps_to_provider_credentials_and_never_enters_argv(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture,
) -> None:
    """A mapped provider receives the captured key in its own variable; an unmapped one warns and skips it.

    The key never reaches argv, and captured run input outranks the ambient environment.
    """
    monkeypatch.setenv("PI_PROVIDER", "zai")
    monkeypatch.setenv("PI_API_KEY", "ambient-pi-key")
    monkeypatch.setenv("PI_CODING_AGENT_DIR", str(tmp_path / "pi-agent"))
    execution = BackendExecutionInput.from_environment(
        {**os.environ, "PI_API_KEY": "captured-run-key"}, backend="pi")
    assert "captured-run-key" not in repr(execution)
    first = execution.child_environment()
    first["MUTATED"] = "1"
    assert "MUTATED" not in execution.child_environment()
    flat_args, mock_exec = await _run_and_capture_args(PiBackend(model="glm-5.2", execution_input=execution))
    assert flat_args[flat_args.index("--provider") + 1] == "zai"
    assert "--api-key" not in flat_args and "captured-run-key" not in flat_args
    child_env = mock_exec.call_args.kwargs["env"]
    assert child_env["ZAI_API_KEY"] == "captured-run-key" and "ambient-pi-key" not in child_env.values()
    assert "PI_API_KEY" not in child_env

    sentinel = "synthetic-unknown-provider-key"
    monkeypatch.setenv("PI_PROVIDER", "custom-provider")
    monkeypatch.setenv("PI_API_KEY", sentinel)
    backend = PiBackend(model="custom-model")
    with caplog.at_level("WARNING"):
        flat_args, mock_exec = await _run_and_capture_args(backend)
    assert flat_args[flat_args.index("--provider") + 1] == "custom-provider"
    assert sentinel not in flat_args
    assert "--api-key" not in flat_args
    child_env = mock_exec.call_args.kwargs["env"]
    assert sentinel not in child_env.values()
    assert "PI_API_KEY" not in child_env
    assert any("PI_API_KEY" in r.getMessage() for r in caplog.records)
    assert sentinel not in caplog.text


async def test_cancel_terminates_then_kills(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("daydream.backends._subprocess.TERMINATE_GRACE_S", 0.0)
    backend = PiBackend(model="glm-5.2")
    transport = CliTransport("pi", ["pi", "--mode", "json"], limit=1024)
    proc = FakeCliProcess([], hang=True, ignore_sigterm=True)
    transport.processes.append(cast(asyncio.subprocess.Process, proc))
    backend._transports = [transport]
    await backend.cancel()
    assert proc.terminate_calls == 1 and proc.kill_calls == 1
    assert proc.returncode == -9 and proc.reaped


async def test_default_model_does_not_override_pi_settings(pi_workspace: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("PI_PROVIDER", raising=False)
    backend = PiBackend(cwd=pi_workspace)
    assert backend.model == "gpt-5.6-luna"
    flat_args, _ = await _run_and_capture_args(backend, cwd=pi_workspace)
    assert "--model" not in flat_args
    assert "--provider" not in flat_args


async def test_bound_pi_context_preserves_native_configuration_and_auth_refresh(
    pi_workspace: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Configuration context survives relocation without resolving the native model.

    Ordinary settings tests cannot detect binding the CLI to the captured cwd or
    accepting changed run configuration. Authentication must remain refreshable.
    """
    agent_dir = pi_workspace / "pi-agent"
    agent_dir.mkdir()
    settings = pi_workspace / ".pi/settings.json"
    snapshot = pi_workspace / "snapshot"
    snapshot.mkdir()
    monkeypatch.setenv("PI_CODING_AGENT_DIR", str(agent_dir))
    monkeypatch.delenv("PI_PROVIDER", raising=False)
    monkeypatch.delenv("PI_THINKING", raising=False)
    backend = PiBackend(cwd=pi_workspace)
    identity = backend.bind_review_context(pi_workspace)
    assert backend.bind_review_context(pi_workspace) == identity
    assert backend.model == "pi-native"
    monkeypatch.setenv("PI_PROVIDER", "other-provider")
    monkeypatch.setenv("NOUS_API_KEY", "refreshed-loopback-credential")
    (agent_dir / "auth.json").write_text('{"refreshed": true}')
    args, process = await _run_and_capture_args(backend, cwd=snapshot)
    assert "--model" not in args and "--provider" not in args
    assert "--thinking" not in args
    assert process.call_args.kwargs["cwd"] == str(pi_workspace)
    assert process.call_args.kwargs["env"]["PI_CODING_AGENT_DIR"] == str(agent_dir)
    assert process.call_args.kwargs["env"]["NOUS_API_KEY"] == "refreshed-loopback-credential"
    settings.write_text(json.dumps({"defaultProvider": "another-run"}))
    with pytest.raises(PiError, match="start a new run"):
        async for _ in backend.execute(snapshot, "Review captured source"):
            pass


# Migration guards: GLM-pin and provider/model mismatch warnings


async def test_zai_provider_with_fallback_model_warns(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    monkeypatch.setenv("PI_PROVIDER", "zai")
    monkeypatch.setenv("PI_CODING_AGENT_DIR", str(tmp_path / "pi-agent"))
    monkeypatch.setattr("daydream.backends.pi._warned_migration_mismatches", set())
    backend = PiBackend()
    with caplog.at_level("WARNING"):
        flat_args, _ = await _run_and_capture_args(backend)
    assert any("no configured model" in r.getMessage() for r in caplog.records)
    assert flat_args[flat_args.index("--provider") + 1] == "zai"
    assert flat_args[flat_args.index("--model") + 1] == "deepseek/deepseek-v4-flash-0731"


# Error turn uses retryable classifier


async def _error_turn_sets_retryable_via_classifier_case(
    error_message: str,
    expected_retryable: bool,
    expected_category: str,
) -> None:
    """Public terminal errors retain diagnosis without altering classification or totals."""
    backend = PiBackend(model="glm-5.2")
    lines = [
        '{"type":"session","sessionId":"pi_ses_err"}',
        '{"type":"agent_start"}',
        '{"type":"turn_start"}',
        '{"type":"turn_end","message":{"role":"assistant","content":[],'
        '"model":"native-model","provider":"native-provider",'
        f'"stopReason":"error","rawStopReason":"error","errorMessage":{json.dumps(error_message)},'
        '"usage":{"input":50,"output":10,"cacheRead":20,"cacheWrite":30,"cost":{"total":0.01}}}}',
    ]
    mock_proc = make_mock_process(lines)
    events = []
    with patch("daydream.backends._transport.asyncio.create_subprocess_exec", return_value=mock_proc) as spawn:
        with pytest.raises(PiError) as exc_info:
            async for event in backend.execute(Path("/tmp"), "p"):
                events.append(event)
    assert (exc_info.value.retryable, exc_info.value.category) == (expected_retryable, expected_category), (
        error_message)
    assert str(exc_info.value) == error_message
    assert spawn.call_count == 1
    diagnostics = [
        event for event in events if isinstance(event, DiagnosticEvent) and event.code == "pi_terminal_error"
    ]
    assert len(diagnostics) == 1 and diagnostics[0].message == error_message
    assert diagnostics[0].metadata == {
        "category": expected_category,
        "retryable": expected_retryable,
        "finish_reason": "error",
        "raw_stop_reason": "error",
        "message_source": "native",
    }
    assert events.index(diagnostics[0]) < next(i for i, event in enumerate(events) if isinstance(event, TurnEndEvent))
    totals = [event for event in events if isinstance(event, CostEvent)]
    assert len(totals) == 1 and totals[0].input_tokens == 100 and totals[0].output_tokens == 10
    assert totals[0].cost_usd == 0.01
    assert (totals[0].cached_tokens, totals[0].cache_creation_tokens) == (20, 30)
    metric = next(event for event in events if isinstance(event, MetricsEvent))
    assert (metric.model_name, metric.provider_name, metric.usage_scope, metric.cache_creation_tokens) == (
        "native-model",
        "native-provider",
        "message",
        30,
    )
    result = next(event for event in events if isinstance(event, ResultEvent))
    assert (result.model_name, result.provider_name, result.session_id, result.finish_reason, result.continuation) == (
        "native-model",
        "native-provider",
        "pi_ses_err",
        "error",
        None,
    )
    assert mock_proc.returncode is not None


async def test_error_turn_sets_retryable_via_classifier() -> None:
    for error_message, expected_retryable, expected_category in [
        ("502 status code (no body)", True, "SERVER_ERROR"),
        ("request timed out after 30 seconds", True, "TIMEOUT"),
        ("Stream ended without finish_reason", True, "STREAM_TRUNCATION"),
        ("socket hang up", True, "STREAM_DROP"),
        ("Connection error.: other side closed (UND_ERR_SOCKET)", True, "STREAM_DROP"),
        ("Pi CLI exited with return code 1", False, "PROCESS_EXIT"),
        ("model not found: gpt-5 (503)", False, "AUTH_CONFIG"),
        ("JSON schema validation failed: the model is temporarily at capacity.", False, "SCHEMA"),
        ("provider rate limit", True, "RATE_LIMIT"),
        ("Upstream error from Wafer: The model is temporarily at capacity. Please retry shortly.", True,
         "SERVER_ERROR"),
        ("The MODEL is TEMPORARILY\nAT CAPACITY.", True, "SERVER_ERROR"),
        ("The model is not temporarily at capacity.", False, "UNKNOWN"),
        ("Capacity planning: the model is temporarily at capacity.", False, "UNKNOWN"),
        ("If the model is temporarily at capacity, retry later", False, "UNKNOWN"),
        ("The model is temporarily at capacity?", False, "UNKNOWN"),
        ("Service is currently overloaded", True, "SERVER_ERROR"),
        ("capacity exceeded", True, "SERVER_ERROR"),
        ("Request throttled", True, "SERVER_ERROR"),
        ("service is not overloaded", False, "UNKNOWN"),
    ]:
        await _error_turn_sets_retryable_via_classifier_case(error_message, expected_retryable, expected_category)


async def _pi_terminal_diagnostic_is_bounded_and_redacted_before_persistence_case(
    tmp_path: Path,
    native: dict[str, Any],
) -> None:
    """Public optional fields cannot crash error handling or leak cut-off secret fragments."""
    backend = PiBackend(model="fixture-model")
    backend.retry_attempts = 0
    message = {"role": "assistant", "content": [], "stopReason": "error", **native}
    recorder = make_recorder(tmp_path)
    with patch(
        "daydream.backends._transport.asyncio.create_subprocess_exec",
        return_value=make_mock_process(
            [
                json.dumps({"type": "turn_end", "message": message}),
            ]
        ),
    ) as spawn:
        async with recorder:
            with pytest.raises(PiError) as failure:
                await run_agent(
                    backend, tmp_path, "Review", phase=DaydreamPhase.REVIEW, progress_callback=lambda _: None
                )
    assert failure.value.category == "UNKNOWN" and failure.value.retryable is False
    assert spawn.call_count == 1
    document = read_trajectory(recorder.path)
    diagnostics = [
        diagnostic
        for step in document["steps"]
        for diagnostic in step.get("extra", {}).get("backend_diagnostics", [])
        if diagnostic["code"] == "pi_terminal_error"
    ]
    assert len(diagnostics) == 1
    diagnostic = diagnostics[0]
    assert len(diagnostic["message"]) <= 4096
    if isinstance(native.get("errorMessage"), str):
        assert diagnostic["metadata"]["message_source"] == "native"
        assert diagnostic["metadata"]["message_truncated"] is True
        assert "[REDACTED_PEM_KEY]" in diagnostic["message"]
        assert "x" * 20 not in json.dumps(diagnostics) and "hidden-secret" not in json.dumps(diagnostics)
        assert "[REDACTED_ENV_VAR]" in diagnostic["metadata"]["raw_stop_reason"]
        assert len(diagnostic["metadata"]["raw_stop_reason"]) == 256
        assert diagnostic["metadata"]["raw_stop_reason_truncated"] is True
    else:
        assert diagnostic["message"] == "" and diagnostic["metadata"]["message_source"] == "unavailable"
        assert "raw_stop_reason" not in diagnostic["metadata"]


async def test_pi_terminal_diagnostic_is_bounded_and_redacted_before_persistence(tmp_path: Path) -> None:
    natives: list[dict[str, Any]] = [
        {},
        {"errorMessage": None, "rawStopReason": {"not": "a string"}},
        {"errorMessage": ["invalid"], "rawStopReason": 7},
        {
            "errorMessage": "failure: -----BEGIN PRIVATE KEY-----\n"
            + "x" * 5000
            + "\n-----END PRIVATE KEY-----\n"
            + "safe " * 2000,
            "rawStopReason": "TOKEN=hidden-secret; " + "reason " * 1000,
        },
    ]
    for index, native in enumerate(natives):
        await _pi_terminal_diagnostic_is_bounded_and_redacted_before_persistence_case(
            tmp_path=_case_dir(tmp_path, index), native=native
        )


async def _pi_diagnostic_redaction_fault_preserves_native_failure_and_terminal_usage_case(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    redaction_fault: str,
) -> None:
    """A failed evidence sanitizer must neither replace PiError nor lose terminal billing."""

    def broken_redactor(_: str) -> Any:
        if redaction_fault == "raises":
            raise RuntimeError("redactor unavailable")
        return None

    monkeypatch.setattr("daydream.backends.pi.redact_structured_text", broken_redactor)
    backend = PiBackend(model="fixture-model")
    backend.retry_attempts = 0
    recorder = make_recorder(tmp_path)
    native = {
        "role": "assistant",
        "stopReason": "error",
        "errorMessage": "Provider finish_reason: error",
        "rawStopReason": "TOKEN=never-persist",
        "usage": {"input": 100, "output": 10, "cost": {"total": 0.01}},
    }
    with patch(
        "daydream.backends._transport.asyncio.create_subprocess_exec",
        return_value=make_mock_process(
            [
                json.dumps({"type": "turn_end", "message": native}),
            ]
        ),
    ) as spawn:
        async with recorder:
            with pytest.raises(PiError) as failure:
                await run_agent(
                    backend, tmp_path, "Review", phase=DaydreamPhase.REVIEW, progress_callback=lambda _: None
                )
    assert failure.value.category == "UNKNOWN" and failure.value.retryable is False
    assert spawn.call_count == 1
    document = read_trajectory(recorder.path)
    diagnostics = [
        diagnostic
        for step in document["steps"]
        for diagnostic in step.get("extra", {}).get("backend_diagnostics", [])
        if diagnostic["code"] == "pi_terminal_error"
    ]
    assert len(diagnostics) == 1
    assert diagnostics[0]["message"] == "[DIAGNOSTIC_REDACTION_FAILED]"
    assert diagnostics[0]["metadata"]["raw_stop_reason"] == "[DIAGNOSTIC_REDACTION_FAILED]"
    assert "never-persist" not in json.dumps(document)
    assert document["final_metrics"]["total_prompt_tokens"] == 100
    assert document["final_metrics"]["total_completion_tokens"] == 10
    assert document["final_metrics"]["total_cost_usd"] == 0.01


async def test_pi_diagnostic_redaction_fault_preserves_native_failure_and_terminal_usage(tmp_path: Path) -> None:
    for index, redaction_fault in enumerate(["raises", "nontext"]):
        with pytest.MonkeyPatch.context() as mp:
            await _pi_diagnostic_redaction_fault_preserves_native_failure_and_terminal_usage_case(
                monkeypatch=mp, tmp_path=_case_dir(tmp_path, index), redaction_fault=redaction_fault
            )


async def _pi_response_diagnostics_admit_only_bounded_redacted_fields_case(status: Any) -> None:
    """Optional helper data cannot leak headers or replace a native terminal failure.

    Covers malformed helper frames and a secret before a truncated header boundary.
    """
    native = {
        "type": "daydream_provider_response",
        "status": status,
        "headers": {
            "x-request-id": "TOKEN=private-response-canary; " + "safe " * 1000,
            "retry-after": {"malformed": True},
            "authorization": "private-auth-canary",
        },
    }
    process = make_mock_process(
        [
            json.dumps(frame)
            for frame in [
                {"type": "session", "id": "diagnostics"},
                native,
                {"type": "message_start", "message": {"role": "assistant"}},
                {
                    "type": "turn_end",
                    "message": {"role": "assistant", "stopReason": "error", "errorMessage": "terminated"},
                },
            ]
        ]
    )
    events = []
    with patch("daydream.backends._transport.asyncio.create_subprocess_exec", return_value=process):
        with pytest.raises(PiError, match="^terminated$") as failure:
            async for event in PiBackend(model="fixture-model").execute(Path("/tmp"), "Review"):
                events.append(event)
    assert failure.value.category == "STREAM_DROP" and failure.value.retryable
    responses = [
        event for event in events if isinstance(event, DiagnosticEvent) and event.code == "pi_provider_response"
    ]
    assert len(responses) == int(type(status) is int and status == 200)
    if responses:
        metadata = responses[0].metadata
        assert metadata["status"] == 200 and metadata["generation_id"] is not None
        assert metadata["headers_truncated"] is True and set(metadata["headers"]) == {"x-request-id"}
        value = metadata["headers"]["x-request-id"]
        assert len(value) <= 512 and "[REDACTED_ENV_VAR]" in value
        assert "private-response-canary" not in json.dumps(metadata)
        assert "private-auth-canary" not in json.dumps(metadata)


async def test_pi_response_diagnostics_admit_only_bounded_redacted_fields() -> None:
    for status in [None, True, 99, 600, "200", 200]:
        await _pi_response_diagnostics_admit_only_bounded_redacted_fields_case(status=status)


async def test_pi_truncated_streams_and_exits_classify_without_misattributing_responses(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Truncated streams and process exits get their retry class; an interrupted request keeps no stale ID.

    Complete native responses always emit message_start; only a partial transport
    replay can isolate headers followed by EOF before that boundary. A settled host-tools
    turn with nothing accepted is no truncation: it gets one fresh conversation.
    """
    message = {"role": "assistant", "content": [], "stopReason": "stop"}
    process = make_mock_process(
        [
            json.dumps(frame)
            for frame in [
                {"type": "session", "id": "diagnostics"},
                {"type": "turn_start"},
                {"type": "message_start", "message": {"role": "assistant"}},
                {"type": "message_end", "message": message},
                {"type": "turn_end", "message": message},
                {"type": "turn_start"},
                {
                    "type": "daydream_provider_response",
                    "status": 200,
                    "headers": {"x-request-id": "interrupted-request"},
                },
            ]
        ]
    )
    events = []
    with patch("daydream.backends._transport.asyncio.create_subprocess_exec", return_value=process):
        with pytest.raises(PiError, match="Stream ended without finish_reason") as truncated:
            async for event in PiBackend(model="fixture-model").execute(Path("/tmp"), "Review"):
                events.append(event)
    # EOF without a finish reason is a retryable truncation, not a clean or permanent ending.
    assert truncated.value.retryable is True and truncated.value.category == "STREAM_TRUNCATION"
    # A child killed by the OOM killer or SIGKILL is retryable; an ordinary nonzero exit is not.
    for returncode, retryable in ((-9, True), (137, True), (7, False)):
        killed = make_mock_process([])
        killed.returncode = killed.wait.return_value = returncode
        with patch("daydream.backends._transport.asyncio.create_subprocess_exec", return_value=killed):
            with pytest.raises(PiError) as exited:
                async for _ in PiBackend(model="fixture-model").execute(Path("/tmp"), "Review"):
                    pass
        assert (exited.value.retryable, exited.value.category) == (retryable, "PROCESS_EXIT"), returncode
    response = next(
        event for event in events if isinstance(event, DiagnosticEvent) and event.code == "pi_provider_response"
    )
    assert response.metadata["generation_id"] is None
    assert response.metadata["headers"] == {"x-request-id": "interrupted-request"}
    # A turn that settles with nothing submitted is the provider answering: one fresh conversation, which
    # completes when it submits or else ends missing output, and under a one-failure threshold the outage
    # circuit stays closed.
    monkeypatch.setattr("daydream.agent_retry._sample_retry_delay", lambda cap: 0.0)
    monkeypatch.setattr("daydream.config.RETRY_CIRCUIT_FAILURE_THRESHOLD", 1)
    schema = {"type": "object", "properties": {"done": {"type": "boolean"}}, "required": ["done"]}
    call = {"type": "toolCall", "id": "submit", "name": "structured_output", "arguments": {"done": True}}
    for submits in ([False, True], [False, False]):
        conversations: list[tuple[bool, str]] = []
        run_context = RunContext(InteractionPolicy(interactive=False))

        async def spawn(*args: str, env: dict[str, str], **kwargs: Any) -> Any:
            if args[1:] == ("--version",):
                return make_mock_process(["1.6.0"])
            submitted = submits[len(conversations)]
            conversations.append((submitted, run_context.outage_circuit.state()))
            await _complete_host_tools_handshake(env, submit_args={"done": True} if submitted else None)
            stop = "toolUse" if submitted else "stop"
            reply = {"role": "assistant", "content": [call] if submitted else [], "stopReason": stop}
            return make_mock_process([json.dumps(frame) for frame in [
                {"type": "session", "id": "host-tools"}, {"type": "daydream_host_tools_ready"},
                {"type": "agent_start"}, {"type": "turn_start"},
                {"type": "message_start", "message": {"role": "assistant"}},
                {"type": "message_end", "message": reply},
                *([{"type": "tool_execution_start", "toolCallId": "submit", "toolName": "structured_output",
                    "args": {"done": True}},
                   {"type": "tool_execution_end", "toolCallId": "submit", "toolName": "structured_output",
                    "isError": False, "result": {"content": [], "details": {"done": True}}},
                   {"type": "message_end", "message": {"role": "toolResult", "toolName": "structured_output",
                                                       "toolCallId": "submit", "isError": False,
                                                       "details": {"done": True}}}] if submitted else []),
                {"type": "turn_end", "message": reply}, {"type": "agent_end"}, {"type": "agent_settled"},
            ]])

        monkeypatch.setattr("daydream.backends._transport.asyncio.create_subprocess_exec", spawn)
        backend = PiBackend(model="fixture-model")
        backend.retry_attempts = 4
        binding = HostToolBinding(deadline=clock_mod.monotonic() + 60, accept=lambda value: value)
        with bind_run_context(run_context):
            invocation = run_agent(backend, tmp_path, "Review", phase=DaydreamPhase.REVIEW, output_schema=schema,
                                   host_tools=binding)
            if submits[-1]:
                assert (await invocation)[0] == {"done": True}
            else:
                with pytest.raises(UnsubmittedTurn) as unsubmitted:
                    await invocation
                assert unsubmitted.value.reason_code == "missing_output"
        # Each conversation is fresh and dispatches with the circuit closed.
        assert conversations == [(submitted, "closed") for submitted in submits]
        assert run_context.outage_circuit.state() == "closed"


def test_pi_retry_policy_is_built_from_ambient_environment(caplog: pytest.LogCaptureFixture) -> None:
    """One parser reads only the attempt count; delays are fixed and deleted settings are ignored.

    Pi construction and run_agent's fallback for a backend without retry settings
    both diagnose a malformed count once and keep the default instead of failing.
    """
    for raw, attempts, warning in (
        ("-1", 20, "DAYDREAM_PI_RETRY_ATTEMPTS='-1' is negative; using default 20"),
        ("not-an-integer", 20, "DAYDREAM_PI_RETRY_ATTEMPTS='not-an-integer' is not a valid integer; using default 20"),
        ("3", 3, None),
    ):
        caplog.clear()
        environment = {"DAYDREAM_PI_RETRY_ATTEMPTS": raw, "DAYDREAM_PI_RETRY_BASE_DELAY_S": "nan",
                       "DAYDREAM_PI_RETRY_MAX_DELAY_S": "0"}
        with patch.dict(os.environ, environment, clear=True), caplog.at_level("WARNING"):
            backend = PiBackend(model="fixture-model")
            fallback = _resolve_retry_settings(cast(Backend, SimpleNamespace()))
        assert (backend.retry_attempts, backend.retry_base_delay_s, backend.retry_max_delay_s) == (
            attempts, 10.0, 120.0)
        assert fallback == RetryPolicy(attempts, 2.0, 120.0)
        assert [record.getMessage() for record in caplog.records] == ([warning] * 2 if warning else [])


# --- P18 Task 1: generation lifecycle + config at the Pi argv/JSONL seam -----


async def _pi_request_event_config_matches_exact_argv_case(monkeypatch: pytest.MonkeyPatch, mode: str) -> None:
    monkeypatch.delenv("PI_PROVIDER", raising=False)
    monkeypatch.delenv("PI_API_KEY", raising=False)
    backend = PiBackend(model="glm-5.2")
    schema = None if mode == "no-schema" else {"type": "object", "properties": {"answer": {"type": "string"}}}
    process = make_mock_process(
        (FIXTURES_DIR / "simple_text.jsonl").read_text().splitlines() + ['{"type":"agent_settled"}']
    )
    events, spawn = await replay_process(
        backend,
        process,
        Path("/tmp"),
        "structured please",
        output_schema=schema,
        validate_structured_output=mode != "validation-opt-out",
        read_only=True,
        persist_session=False,
        review_instructions="x" * 200_000 if mode == "native" else None,
    )
    flat_args = list(spawn.call_args.args)
    # The reader admits large JSONL events instead of asyncio's 64 KiB default.
    assert spawn.call_args.kwargs["limit"] > 65536
    # Read-only native output blocks untrusted project extensions; ordinary read-only calls keep them.
    assert ("--no-extensions" in flat_args) is (mode == "native")
    if mode == "native":
        # Large review instructions travel as a system-prompt file, never as an oversized argument.
        system_arg = flat_args[flat_args.index("--append-system-prompt") + 1]
        assert Path(system_arg).is_absolute() and len(system_arg) < 4096
    request = next(event for event in events if isinstance(event, RequestEvent))
    config = request.config
    assert isinstance(config, PiRequestConfig)
    assert config.read_only is True
    assert flat_args[flat_args.index("--tools") + 1] == "read,find,ls,grep" + (
        ",structured_output" if mode == "native" else ""
    )
    assert config.selected_tools_count == (5 if mode == "native" else 4)
    assert config.selected_tools_present is True
    assert config.no_skills is True and "--no-skills" in flat_args
    assert config.schema_emulated is (mode not in {"native", "no-schema"})
    assert config.persist_session is False and "--no-session" in flat_args
    assert "--session-id" not in flat_args and request.output_schema == schema
    terminal = next(event for event in events if isinstance(event, ResultEvent))
    assert terminal.session_id == "pi_ses_simple" and terminal.continuation is None
    assert config.continuation_mode == "fresh"
    assert config.model_mode == "single"
    # System preamble is invocation-level content, never a config value.
    assert request.system_prompt is not None
    assert "Attempt dispatch-time snapshot:" in request.system_prompt
    assert "tool-call allocation is uncapped" in request.system_prompt
    # No review mode the preamble names is gone: it speaks of no staged review.
    assert "staged" not in request.system_prompt
    assert request.tools is not None
    assert [tool["name"] for tool in request.tools] == [
        "read", "find", "ls", "grep", *(["structured_output"] if mode == "native" else []),
    ]


async def test_pi_request_event_config_matches_exact_argv() -> None:
    for mode in ["native", "no-schema", "validation-opt-out"]:
        with pytest.MonkeyPatch.context() as mp:
            try:
                await _pi_request_event_config_matches_exact_argv_case(monkeypatch=mp, mode=mode)
            except BaseException as exc:
                exc.add_note(f"case: {mode}")
                raise


async def test_pi_request_event_hygiene_and_tool_schemas(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Pi RequestEvent captures pre-attachment system_prompt and exact ordered read-only tool schemas."""
    # Positional construction through timestamp stays intact with trailing optional fields.
    assert RequestEvent("p", "sys", "m", "prov", "sid", "high", None, "2026-01-01T00:00:00Z").tools is None

    agent_dir = tmp_path / "pi-agent-secret-dir"
    agent_dir.mkdir()
    monkeypatch.setenv("PI_CODING_AGENT_DIR", str(agent_dir))
    monkeypatch.setenv("PI_PROVIDER", "zai")
    monkeypatch.setenv("PI_API_KEY", "sk-pi-env-secret-canary")
    monkeypatch.setattr(tempfile, "tempdir", str(tmp_path))

    schema = {"type": "object", "properties": {"findings": {"type": "array"}}, "required": ["findings"]}
    review_source_schema = {
        "type": "object",
        "properties": {"target_id": {"type": ["string", "null"]}},
        "required": ["target_id"],
    }
    review_admit_schema = {
        "type": "object",
        "properties": {"decisions": {"type": "array"}},
        "required": ["decisions"],
    }
    custom_schema = {"type": "object", "properties": {"q": {"type": "string"}}, "required": ["q"]}

    def _run_host_tools(with_custom: bool) -> HostToolBinding:
        tools: dict[str, HostTool] = {
            "review_source": HostTool(schema=review_source_schema, callback=lambda _args: {"ok": True}),
            "review_admit": HostTool(schema=review_admit_schema, callback=lambda _args: {"ok": True}, mutating=True),
        }
        if with_custom:
            tools["custom_lookup"] = HostTool(schema=custom_schema, callback=lambda _args: {"ok": True})
        return HostToolBinding(
            deadline=clock_mod.monotonic() + 60,
            accept=lambda value: value,
            host_tools=tools,
        )

    for case in ("host_tools_native", "custom_host_tool", "non_native_read_only", "writable"):
        captured: dict[str, Any] = {}
        with_host_tools = case in {"host_tools_native", "custom_host_tool"}
        binding = _run_host_tools(with_custom=(case == "custom_host_tool")) if with_host_tools else None
        read_only = case != "writable"
        validate_output = case != "non_native_read_only"

        async def spawn(*args: str, env: dict[str, str], **kwargs: Any) -> Any:
            if args[1:] == ("--version",):
                return make_mock_process(["1.6.0"])
            system_arg = args[args.index("--append-system-prompt") + 1]
            captured["system_arg"] = system_arg
            captured["system_file_text"] = Path(system_arg).read_text(encoding="utf-8")
            if with_host_tools:
                captured["host_packet"] = await _complete_host_tools_handshake(env, submit_args={"findings": []})
            submit_call = {"type": "toolCall", "id": "submit", "name": "structured_output",
                           "arguments": {"findings": []}}
            reply = (
                {"role": "assistant", "content": [submit_call], "stopReason": "toolUse"}
                if with_host_tools
                else {"role": "assistant", "content": [{"type": "text", "text": "ok"}], "stopReason": "stop"}
            )
            frames = [
                {"type": "session", "id": "pi_ses_hygiene"},
                *(({"type": "daydream_host_tools_ready"},) if with_host_tools else ()),
                {"type": "agent_start"},
                {"type": "turn_start"},
                {"type": "message_start", "message": {"role": "assistant"}},
                {"type": "message_end", "message": reply},
                *(
                    [
                        {"type": "tool_execution_start", "toolCallId": "submit", "toolName": "structured_output",
                         "args": {"findings": []}},
                        {"type": "tool_execution_end", "toolCallId": "submit", "toolName": "structured_output",
                         "isError": False, "result": {
                             "content": [{"type": "text", "text": "Review result accepted."}],
                             "details": {"findings": []}, "terminate": True,
                         }},
                        {"type": "message_end", "message": {"role": "toolResult", "toolName": "structured_output",
                                                            "toolCallId": "submit", "isError": False,
                                                            "details": {"findings": []}}},
                    ]
                    if with_host_tools
                    else []
                ),
                {"type": "turn_end", "message": reply},
                {"type": "agent_end", "messages": []},
                {"type": "agent_settled"},
            ]
            return make_mock_process([json.dumps(frame) for frame in frames])

        pi_guidance = "Focus on auth invariants (OPERATOR-SENTINEL-PI)."
        pi_guidance_line = f"{OPERATOR_GUIDANCE_LINE}{json.dumps(pi_guidance)}"
        with patch("daydream.backends._transport.asyncio.create_subprocess_exec", side_effect=spawn):
            events = [
                event
                async for event in PiBackend(model="glm-5.2").execute(
                    tmp_path,
                    "Review",
                    output_schema=schema,
                    validate_structured_output=validate_output,
                    read_only=read_only,
                    persist_session=False,
                    review_instructions=f"Inspect changed files only.\n{pi_guidance_line}",
                    host_tools=binding,
                )
            ]

        request = next(event for event in events if isinstance(event, RequestEvent))
        assert request.system_prompt is not None
        assert request.system_prompt == captured["system_file_text"]
        assert "BOUNDED REPOSITORY REVIEW:\nInspect changed files only." in request.system_prompt
        pi_op = OperatorInstructions(pi_guidance)
        recorded_prompt = pi_op.recorded(request.system_prompt)
        assert [
            (before, after)
            for before, after in zip(request.system_prompt.split("\n"), recorded_prompt.split("\n"), strict=True)
            if before != after
        ] == [(pi_guidance_line, pi_op.marker)]
        for forbidden in (
            captured["system_arg"],
            "daydream-pi-prompt-",
            str(agent_dir),
            "sk-pi-env-secret-canary",
            "PI_API_KEY",
            "ZAI_API_KEY",
        ):
            assert forbidden not in request.system_prompt
        if with_host_tools:
            packet = captured["host_packet"]
            for secret in (packet["url"], packet["authorization"]):
                assert secret not in request.system_prompt
            submit_result = next(e for e in events if isinstance(e, ToolResultEvent) and e.id == "submit")
            assert submit_result.output == "Review result accepted."
            assert submit_result.details == {}

        if case == "writable":
            assert request.tools is None
            continue

        assert request.tools is not None
        serialized_tools = json.dumps(request.tools)
        assert "sk-pi-env-secret-canary" not in serialized_tools
        assert str(agent_dir) not in serialized_tools
        if with_host_tools:
            packet = captured["host_packet"]
            assert packet["url"] not in serialized_tools and packet["authorization"] not in serialized_tools

        expected_names = ["read", "find", "ls", "grep"]
        if case == "host_tools_native":
            expected_names.extend(["review_admit", "review_source", "structured_output"])
        elif case == "custom_host_tool":
            expected_names.extend(["custom_lookup", "review_admit", "review_source", "structured_output"])
        assert [tool["name"] for tool in request.tools] == expected_names
        assert all(set(tool) == {"name", "description", "parameters"} for tool in request.tools)

        by_name = {tool["name"]: tool for tool in request.tools}
        assert by_name["read"]["parameters"]["required"] == ["path"]
        assert set(by_name["read"]["parameters"]["properties"]) == {"path", "offset", "limit"}
        assert by_name["find"]["parameters"]["required"] == ["pattern"]
        assert "required" not in by_name["ls"]["parameters"]
        assert by_name["grep"]["parameters"]["required"] == ["pattern"]
        assert "ignoreCase" in by_name["grep"]["parameters"]["properties"]
        if with_host_tools:
            assert binding is not None
            assert "Read-only host lookup of the frozen captured review" in by_name["review_source"]["description"]
            assert by_name["review_source"]["parameters"] == review_source_schema
            assert "Admit a bounded batch of decisions/claims" in by_name["review_admit"]["description"]
            assert by_name["review_admit"]["parameters"] == review_admit_schema
            assert by_name["structured_output"]["description"] == (
                "Submit the final result. Call this tool alone as your final action."
            )
            assert by_name["structured_output"]["parameters"] == schema
            if case == "custom_host_tool":
                assert by_name["custom_lookup"]["description"] == HostToolEndpoint(binding).description(
                    "custom_lookup"
                )
                assert by_name["custom_lookup"]["parameters"] == custom_schema
            # Returned schemas are deep copies: caller mutation does not alias host_tools or stock definitions.
            by_name["read"]["parameters"]["required"].append("mutated")
            by_name["review_source"]["parameters"]["required"].append("mutated")
            assert "mutated" not in review_source_schema["required"]


async def test_prompt_attachment_cleanup_across_failure_and_close_paths(tmp_path: Path) -> None:
    """Temporary @prompt files are unlinked on write/spawn/teardown errors and generator close."""
    with pytest.MonkeyPatch.context() as mp:
        case = _case_dir(tmp_path, 0)
        mp.setattr(tempfile, "tempdir", str(case))
        mp.setenv("PATH", "")
        mp.setenv("PI_CODING_AGENT_DIR", str(case / "settings"))
        with pytest.raises(OSError):
            async for _ in PiBackend(model="fixture").execute(case, "spawn failure prompt"):
                pass
        assert not list(case.glob("daydream-pi-prompt-*"))

    for index, after_spawn in enumerate((False, True), start=1):
        with pytest.MonkeyPatch.context() as mp:
            case = _case_dir(tmp_path, index)
            mp.setattr(tempfile, "tempdir", str(case))
            mp.setattr("daydream.backends._transport.asyncio.create_subprocess_exec",
                       AsyncMock(return_value=make_mock_process_from_fixture("simple_text.jsonl")))
            stream = PiBackend(model="fixture").execute(case, "close prompt")
            assert isinstance(await anext(stream), RequestEvent) and not list(case.glob("daydream-pi-prompt-*"))
            if after_spawn:
                await anext(stream)
                (path,) = list(case.glob("daydream-pi-prompt-*"))
                assert path.read_text() == "close prompt"
            await stream.aclose()
            assert not list(case.glob("daydream-pi-prompt-*"))

    with pytest.MonkeyPatch.context() as mp:
        case = _case_dir(tmp_path, 3)
        mp.setattr(tempfile, "tempdir", str(case))
        mp.setattr("daydream.backends._transport.asyncio.create_subprocess_exec",
                   AsyncMock(return_value=make_mock_process_from_fixture("simple_text.jsonl")))
        mp.setattr("daydream.backends.pi.teardown", AsyncMock(side_effect=RuntimeError("teardown failed")))
        with pytest.raises(RuntimeError, match="teardown failed"):
            async for _ in PiBackend(model="fixture").execute(case, "teardown prompt"):
                pass
        assert not list(case.glob("daydream-pi-prompt-*"))

    with pytest.MonkeyPatch.context() as mp:
        case = _case_dir(tmp_path, 4)
        mp.setattr(tempfile, "tempdir", str(case))
        create_file = tempfile.NamedTemporaryFile

        def failing_file(*args: Any, **kwargs: Any) -> Any:
            opened = create_file(*args, **kwargs)
            mp.setattr(opened, "write", MagicMock(side_effect=OSError("disk full")))
            return opened

        mp.setattr("daydream.backends.pi.tempfile.NamedTemporaryFile", failing_file)
        with pytest.raises(OSError, match="disk full"):
            async for _ in PiBackend(model="fixture").execute(case, "write failure prompt"):
                pass
        assert not list(case.glob("daydream-pi-prompt-*"))


async def test_native_pi_tool_batch_and_resumed_turn_record_literal_observations(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A native conversation preserves heterogeneous observations and partial-turn telemetry."""
    monkeypatch.delenv("DAYDREAM_FANOUT_CONCURRENCY", raising=False)
    truncated_text = "body-slice\n\n[Showing lines 1-1 of 10 (50KB limit). Use offset=2 to continue.]"
    batch = [
        ("blocks", {"content": [{"type": "text", "text": "line1"}, {"type": "text", "text": "line2"}]}),
        ("content", {"content": "raw"}),
        (
            "review_src",
            {
                "content": [{"type": "text", "text": '{"target_id":1}'}, {"type": "text", "text": "+added"}],
                "details": {"host_tool": "review_source"},
            },
        ),
        ("grep_empty", {"content": [{"type": "text", "text": "match.py:1:hit"}], "details": {}}),
        (
            "truncated_read",
            {
                "content": [{"type": "text", "text": truncated_text}],
                "details": {
                    "truncation": {
                        "content": "body-slice",
                        "truncated": True,
                        "truncatedBy": "bytes",
                        "totalLines": 10,
                        "totalBytes": 60000,
                        "outputLines": 1,
                        "outputBytes": 51200,
                        "maxLines": 2000,
                        "maxBytes": 51200,
                    },
                    "fullOutputPath": "/tmp/full.out",
                },
                "structuredContent": {"content": truncated_text},
            },
        ),
        ("details", {"details": {"note": "x"}}),
        ("plain", "plain"),
        ("empty", None),
        (
            "image",
            {
                "content": [
                    {"type": "text", "text": "caption"},
                    {"type": "image", "data": "public-image", "mimeType": "image/png"},
                ],
                "details": {"count": 1},
            },
        ),
        ("failed", {"content": "permission denied"}),
    ]
    assistant = {
        "role": "assistant",
        "model": "pi-model",
        "provider": "native-provider",
        "content": [
            {"type": "thinking", "thinking": "Inspect these results"},
            {"type": "text", "text": "Inspecting"},
            *[
                {"type": "toolCall", "id": call_id, "name": "read", "arguments": {"path": call_id}}
                for call_id, _ in batch
            ],
        ],
    }
    rows = [
        {"type": "session", "sessionId": "pi-native"},
        {"type": "agent_start"},
        {"type": "turn_start"},
        {"type": "message_start", "message": assistant},
        {"type": "message_end", "message": assistant},
    ]
    for call_id, result in batch:
        rows.extend(
            [
                {"type": "tool_execution_start", "toolCallId": call_id, "toolName": "read", "args": {"path": call_id}},
                {
                    "type": "tool_execution_end",
                    "toolCallId": call_id,
                    "toolName": "read",
                    "result": result,
                    "isError": call_id == "failed",
                },
            ]
        )
    final = {
        "role": "assistant",
        "model": "pi-model",
        "provider": "native-provider",
        "content": [{"type": "text", "text": "Complete"}],
        "stopReason": "stop",
        "usage": {"input": 150, "output": 100, "cacheRead": 20, "cacheWrite": 30, "cost": {"total": 0.0}},
    }
    rows.extend(
        [
            {"type": "turn_end", "message": {"role": "assistant", "stopReason": "stop"}},
            {"type": "turn_start"},
            {"type": "message_end", "message": final},
            {"type": "turn_end", "message": final},
            {"type": "agent_end", "messages": []},
        ]
    )
    resumed = {
        "role": "assistant",
        "model": "pi-model",
        "provider": "native-provider",
        "content": [{"type": "text", "text": "Fixed"}],
        "stopReason": "stop",
        "usage": {"input": 75, "output": 50, "cacheRead": 25, "cost": {"total": 0.001}},
    }
    processes = [
        make_mock_process([json.dumps(row) for row in rows]),
        make_mock_process(
            [
                json.dumps(row)
                for row in [
                    {"type": "session", "sessionId": "pi-native"},
                    {"type": "agent_start"},
                    {"type": "turn_start"},
                    {"type": "message_end", "message": resumed},
                    {"type": "turn_end", "message": resumed},
                    {"type": "agent_end", "messages": []},
                ]
            ]
        ),
    ]
    backend = PiBackend(model="fixture-model")
    assert backend.fanout_concurrency == 10
    recorder = make_recorder(tmp_path, agent_model_name="pi")
    events: list[Any] = []
    with patch("daydream.backends._transport.asyncio.create_subprocess_exec", side_effect=processes) as spawn:
        async with recorder:
            async with recorder.invocation(phase=DaydreamPhase.REVIEW) as inv:
                inv.observe_user_step(prompt="Review")
                async for event in backend.execute(tmp_path, "Review", read_only=True):
                    events.append(event)
                    inv.observe(event)
            token = next(event for event in events if isinstance(event, ResultEvent)).continuation
            assert token is not None and token.data["session_id"] == "pi-native"
            async with recorder.invocation(phase=DaydreamPhase.FIX) as inv:
                inv.observe_user_step(prompt="Fix")
                async for event in backend.execute(tmp_path, "Fix", continuation=token):
                    events.append(event)
                    inv.observe(event)
    first, second = [list(call.args) for call in spawn.call_args_list]
    uuid.UUID(first[first.index("--session-id") + 1])
    assert "--no-session" not in first and second[second.index("--session-id") + 1] == "pi-native"
    assert [event.text for event in events if isinstance(event, TextEvent)] == ["Inspecting", "Complete", "Fixed"]
    assert [
        (event.message_id, event.prompt_tokens, event.completion_tokens)
        for event in events
        if isinstance(event, MetricsEvent)
    ] == [("", 200, 100), ("", 100, 50)]
    assert [event.cost_usd for event in events if isinstance(event, CostEvent)] == [0.0, 0.001]
    assert [
        (event.model_name, event.provider_name, event.usage_scope)
        for event in events
        if isinstance(event, MetricsEvent)
    ] == [("pi-model", "native-provider", "message")] * 2
    assert [
        (event.session_id, event.model_name, event.provider_name, event.finish_reason)
        for event in events
        if isinstance(event, ResultEvent)
    ] == [("pi-native", "pi-model", "native-provider", "stop")] * 2
    assert [(event.cached_tokens, event.cache_creation_tokens) for event in events if isinstance(event, CostEvent)] == [
        (20, 30),
        (25, None),
    ]
    first_end = next(index for index, event in enumerate(events) if isinstance(event, TurnEndEvent))
    assert not any(isinstance(event, MetricsEvent) for event in events[:first_end])
    results = [event for event in events if isinstance(event, ToolResultEvent)]
    expected = {
        "blocks": "line1\nline2",
        "content": "raw",
        "review_src": '{"target_id":1}\n+added',
        "grep_empty": "match.py:1:hit",
        "truncated_read": truncated_text,
        "details": "",
        "plain": "plain",
        "empty": "",
        "image": '[{"type": "text", "text": "caption"}, '
        '{"type": "image", "data": "public-image", "mimeType": "image/png"}]',
        "failed": "permission denied",
    }
    assert {event.id: event.output for event in results} == expected
    assert [event.id for event in results if event.is_error] == ["failed"]
    document = read_trajectory(recorder.path)
    agent_steps = [step for step in document["steps"] if step["source"] == "agent"]
    recorded = next(step for step in agent_steps if step["message"] == "Inspecting")
    assert recorded["reasoning_content"] == "Inspect these results"
    assert [call["tool_call_id"] for call in recorded["tool_calls"]] == list(expected)
    by_call = {result["source_call_id"]: result for result in recorded["observation"]["results"]}
    assert {call_id: result["content"] for call_id, result in by_call.items()} == expected
    assert "details" not in by_call["grep_empty"].get("extra", {})
    assert by_call["review_src"]["extra"]["details"] == {"host_tool": "review_source"}
    assert by_call["details"]["extra"]["details"] == {"note": "x"}
    assert by_call["image"]["extra"]["details"] == {"count": 1}
    trunc_result = by_call["truncated_read"]
    assert trunc_result["extra"]["truncated"] is True
    assert trunc_result["extra"]["details"] == {
        "truncation": {
            "truncated": True,
            "truncatedBy": "bytes",
            "totalLines": 10,
            "totalBytes": 60000,
            "outputLines": 1,
            "outputBytes": 51200,
            "maxLines": 2000,
            "maxBytes": 51200,
        },
        "fullOutputPath": "/tmp/full.out",
    }
    assert json.dumps(trunc_result).count("body-slice") == 1
    assert document["final_metrics"]["total_prompt_tokens"] == 300
    assert document["final_metrics"]["total_completion_tokens"] == 150
    assert [step["message"] for step in agent_steps] == ["Inspecting", "Complete", "Fixed"]
    billed = [step["metrics"] for step in agent_steps if step.get("metrics")]
    assert [(m["prompt_tokens"], m["completion_tokens"], m["cost_usd"]) for m in billed] == [
        (200, 100, 0.0),
        (100, 50, 0.001),
    ]
    assert document["final_metrics"]["total_cached_tokens"] == 45
    assert document["final_metrics"]["total_cost_usd"] == pytest.approx(0.001)
    assert [call.kwargs["stdin"] for call in spawn.call_args_list] == [asyncio.subprocess.DEVNULL] * 2
    for process in processes:
        assert process.returncode == 0 and process.stdin is None
        process.wait.assert_awaited()
        process._transport.close.assert_called_once()
    assert backend._transports == []


@pytest.mark.parametrize(("active_tool", "deadline_s", "expected_window"),
                         [(False, None, 0.05), (True, None, 0.2), (True, 0.02, None)],
                         ids=["response-window", "active-tool-window", "deadline-cut-read"])
async def test_pi_idle_window_follows_active_tool_calls(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, active_tool: bool, deadline_s: float | None,
    expected_window: float | None,
) -> None:
    """Silence after a finished tool uses the short response window; a running tool keeps the long one.

    A ledger deadline shorter than the window ends the read as a budget stop, not an idle stall.
    """
    tool_end = {"type": "tool_execution_end", "toolCallId": "tool-1",
                "result": {"content": [{"type": "text", "text": "done"}]}}
    lines = [json.dumps(frame) for frame in (
        {"type": "session", "id": "sess-idle"}, {"type": "agent_start"}, {"type": "turn_start"},
        {"type": "tool_execution_start", "toolCallId": "tool-1", "toolName": "bash", "args": {"command": "build"}},
        *([] if active_tool else [tool_end]),
    )]
    spawner = install_fake_cli_process(monkeypatch, "pi", lines=lines, hang=True)
    patch_stall_when_blocked(monkeypatch)
    monkeypatch.delenv(STREAM_IDLE_TIMEOUT_ENV, raising=False)
    monkeypatch.setattr("daydream.backends.pi.DEFAULT_PI_RESPONSE_IDLE_TIMEOUT_S", 0.05)
    monkeypatch.setattr("daydream.backends.pi.DEFAULT_STREAM_IDLE_TIMEOUT_S", 0.2)
    clock = FakeClock(monotonic_value=100.0).install(monkeypatch)
    deadline = None if deadline_s is None else clock.monotonic_value + deadline_s
    with anyio.fail_after(15):
        with pytest.raises(StreamStalledError if expected_window else BudgetExhausted) as stopped:
            async for _ in PiBackend(model="test-model").execute(tmp_path, "do the thing", deadline=deadline):
                pass
    if isinstance(stopped.value, StreamStalledError):
        assert stopped.value.timeout_s == pytest.approx(expected_window) and stopped.value.retryable is True
    else:
        cause = stopped.value.__cause__
        assert isinstance(stopped.value, BudgetExhausted)
        assert isinstance(cause, StreamStalledError) and cause.timeout_s == pytest.approx(deadline_s)
    assert len(spawner.procs) == 1 and spawner.procs[0].reaped
    # Garbage, negative or non-finite overrides never disable or shorten the window; zero disables it.
    for raw in ("not-a-number", "-5", "nan", "inf"):
        monkeypatch.setenv(STREAM_IDLE_TIMEOUT_ENV, raw)
        assert stream_idle_timeout_s() == DEFAULT_STREAM_IDLE_TIMEOUT_S, raw
    monkeypatch.setenv(STREAM_IDLE_TIMEOUT_ENV, "0")
    assert stream_idle_timeout_s() is None


@pytest.mark.parametrize("outcome", ["completed", "failed"])
async def test_pi_compaction_is_retained_and_billed_without_generation_metrics(outcome: str) -> None:
    """Native compaction is bounded evidence and billed, but never a reviewer generation.

    Native fixture models never reach Pi's compaction threshold, and the existing
    replays have no compaction frames, so neither catches dropped summary billing,
    a persisted summary, or compaction usage presented as generation metrics.
    """
    summary = "Summary with TOKEN=private-summary-canary " + "x" * 5000
    result = {"summary": summary, "firstKeptEntryId": "entry-" + "k" * 500, "tokensBefore": 120000,
              "estimatedTokensAfter": 30000,
              "usage": {"input": 900, "output": 80, "cacheRead": 100, "cacheWrite": 20, "cost": {"total": 0.02}}}
    end = ({"type": "compaction_end", "reason": "threshold", "result": result, "aborted": False,
            "willRetry": False} if outcome == "completed" else
           {"type": "compaction_end", "reason": "overflow", "result": None, "aborted": True, "willRetry": True,
            "errorMessage": "TOKEN=private-error-canary " + "e" * 3000})
    lines = (FIXTURES_DIR / "simple_text.jsonl").read_text().splitlines()
    process = make_mock_process([*lines[:-1], json.dumps({"type": "compaction_start", "reason": end["reason"]}),
                                 json.dumps(end), lines[-1]])
    with patch("daydream.backends._transport.asyncio.create_subprocess_exec", return_value=process):
        events = [event async for event in PiBackend(model="fixture-model").execute(Path("/tmp"), "Review")]
    compactions = [event for event in events if isinstance(event, DiagnosticEvent) and event.code == "pi_compaction"]
    assert [event.metadata["phase"] for event in compactions] == ["start", "end"]
    assert all(event.metadata["generation_id"] is not None for event in compactions)
    metadata = compactions[1].metadata
    encoded = json.dumps([event.metadata for event in compactions])
    assert "private-summary-canary" not in encoded and "private-error-canary" not in encoded
    assert len([event for event in events if isinstance(event, MetricsEvent)]) == 1
    cost = next(event for event in events if isinstance(event, CostEvent))
    if outcome == "completed":
        assert metadata["summary_bytes"] == len(summary.encode())
        assert metadata["summary_sha256"] == hashlib.sha256(summary.encode()).hexdigest()
        assert len(metadata["first_kept_entry_id"]) == 128 and metadata["tokens_before"] == 120000
        assert metadata["usage"]["cost"] == {"total": 0.02}
        # Generation 100+10 input, then compaction 900+100+20; costs sum both calls.
        assert (cost.input_tokens, cost.output_tokens, cost.cached_tokens) == (110 + 1020, 50 + 80, 10 + 100)
        assert cost.cache_creation_tokens == 20 and cost.cost_usd == pytest.approx(0.0203)
    else:
        assert metadata["aborted"] is True and metadata["will_retry"] is True and "usage" not in metadata
        assert len(metadata["error_message"]) == 1024 and metadata["error_message_truncated"] is True
        assert (cost.input_tokens, cost.output_tokens) == (110, 50)


@pytest.mark.parametrize("backend_kind", ["pi-read-only", "pi-writable", "antigravity-read-only", "other-read-only"])
async def test_shell_free_read_only_search_guidance_names_only_native_tools(tmp_path: Path, backend_kind: str) -> None:
    """Read-only Pi and Antigravity are told about their real bounded tools, not a shell or `daydream search`.

    Search-guidance tests use backends with a shell, so they cannot catch a shell-free read-only
    profile being told to run `daydream search`/Git it does not have, or that guidance
    leaking to backends where those commands do exist. Author text that quotes any
    guidance reaches every backend unchanged and cannot stand in for the host's copy.
    """
    from daydream.backends.antigravity import AntigravityBackend
    from daydream.prompts.grounding import (
        READ_ONLY_ANTIGRAVITY_SEARCH_GUIDANCE,
        READ_ONLY_PI_SEARCH_GUIDANCE,
        REPOSITORY_SEARCH_GUIDANCE,
    )
    from tests.harness.backend import ScriptedBackend

    seen: list[tuple[str, str | None]] = []

    async def capture(_self: Any, cwd: Path, prompt: str, *args: Any, **kwargs: Any) -> Any:
        seen.append((prompt, kwargs.get("review_instructions")))
        yield ResultEvent(structured_output=None, continuation=None)

    read_only = backend_kind != "pi-writable"
    def respond(_cwd: Path, prompt: str, *_args: Any) -> None:
        seen.append((prompt, None))

    adapter: Any = {"pi": PiBackend, "antigravity": AntigravityBackend}.get(backend_kind.partition("-")[0])
    backend: Any = (type("Capturing", (adapter,), {"execute": capture})(model="fixture-model") if adapter else
                    ScriptedBackend(responder=respond))
    variants = (REPOSITORY_SEARCH_GUIDANCE, READ_ONLY_PI_SEARCH_GUIDANCE, READ_ONLY_ANTIGRAVITY_SEARCH_GUIDANCE)
    # Untrusted author text in a composed prompt or the instructions can quote any guidance verbatim.
    quoted = "<pr_description>\n" + "\n".join(variants) + "\n</pr_description>"
    await run_agent(backend, tmp_path, "Review\n" + quoted, phase=DaydreamPhase.REVIEW, read_only=read_only,
                    persist_session=False, review_system_instructions="Assignment\n" + quoted,
                    budget=BudgetLedger("probe", wall_s=600, limit=5))
    prompt, instructions = seen[0]
    expected = {"pi-read-only": variants[1], "antigravity-read-only": variants[2]}.get(backend_kind, variants[0])
    # The quoted text arrives byte for byte, and the host's own copy of this backend's guidance follows it.
    # Only Pi takes system instructions without host tools.
    texts = [("Review\n", prompt)] + ([("Assignment\n", instructions)] if backend_kind.startswith("pi") else [])
    for start, text in texts:
        assert text is not None and text.startswith(start + quoted) and text.endswith("\n\n" + expected)
        assert [text.count(variant) for variant in variants] == [1 + (variant is expected) for variant in variants]


@pytest.mark.parametrize("source_mode", ["diagnostic", "system-message"])
async def test_pi_wire_system_prompt_host_dispatch_and_diagnostic_step_fidelity(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, source_mode: str,
) -> None:
    """Pi records the full wire prompt, reconciles dispatch bytes, and marks diagnostic-only steps llm_call_count=0."""
    agent_dir = tmp_path / "pi-agent"
    agent_dir.mkdir()
    (agent_dir / "settings.json").write_text(json.dumps({"defaultProvider": "zai", "defaultModel": "glm-5.2"}))
    monkeypatch.setenv("PI_CODING_AGENT_DIR", str(agent_dir))
    schema = {"type": "object", "properties": {"findings": {"type": "array"}}, "required": ["findings"]}
    ledger = BudgetLedger("wire", deadline=clock_mod.monotonic() + 60, limit=5)
    binding = HostToolBinding(deadline=ledger.deadline or 0.0, accept=lambda value: value, budget=ledger)
    guidance = "Check auth invariants (WIRE-OP-SENTINEL)."
    guidance_line = f"{OPERATOR_GUIDANCE_LINE}{json.dumps(guidance)}"
    op = OperatorInstructions(guidance)
    expected_wire: list[str] = []

    async def spawn(*args: str, env: dict[str, str], **kwargs: Any) -> Any:
        if args[1:] == ("--version",):
            return make_mock_process(["1.6.0"])
        append_text = Path(args[args.index("--append-system-prompt") + 1]).read_text(encoding="utf-8")
        base = "You are a coding assistant running inside pi."
        addendum = f"<addendum>\n{append_text}\n</addendum>"
        cwd_section = f"<cwd>\n{tmp_path.as_posix()}\n</cwd>"
        wire_prompt = "\n\n".join((base, addendum, cwd_section))
        expected_wire.append(wire_prompt)
        await _complete_host_tools_handshake(env, submit_args={"findings": []})
        submit_call = {"type": "toolCall", "id": "submit", "name": "structured_output", "arguments": {"findings": []}}
        reply = {
            "role": "assistant", "model": "glm-5.2", "provider": "zai",
            "content": [submit_call], "stopReason": "toolUse",
            "usage": {"input": 120, "output": 20, "cost": {"total": 0.001}},
        }
        prompt_frame = (
            {"type": "daydream_system_prompt", "system_prompt": wire_prompt}
            if source_mode == "diagnostic"
            else {
                "type": "message_end",
                "message": {"role": "system", "content": "",
                            "sections": {"preamble": base, "addendum": addendum, "cwd": cwd_section}},
            }
        )
        frames = [
            {"type": "session", "id": "pi_ses_wire"},
            {"type": "daydream_host_tools_ready"},
            prompt_frame,
            {"type": "agent_start"},
            {"type": "turn_start"},
            {"type": "message_start", "message": reply},
            {"type": "message_end", "message": reply},
            {"type": "tool_execution_start", "toolCallId": "submit", "toolName": "structured_output",
             "args": {"findings": []}},
            {"type": "tool_execution_end", "toolCallId": "submit", "toolName": "structured_output", "isError": False,
             "result": {
                 "content": [{"type": "text", "text": "Review result accepted."}],
                 "details": {"findings": []}, "terminate": True,
             }},
            {"type": "message_end", "message": {"role": "toolResult", "toolName": "structured_output",
                                                "toolCallId": "submit", "isError": False, "details": {"findings": []}}},
            {"type": "turn_end", "message": reply},
            {"type": "agent_end", "messages": []},
            {"type": "agent_settled"},
        ]
        return make_mock_process([json.dumps(frame) for frame in frames])

    exporter = InMemorySpanExporter()
    registry = Registry()
    registry.register_trace_exporter("memory", lambda _: exporter)
    recorder = make_recorder(tmp_path)
    use_op = source_mode == "diagnostic"
    with patch("daydream.backends._transport.asyncio.create_subprocess_exec", side_effect=spawn):
        async with trace_run(ObservabilityConfig(destinations=("memory",), capture_content=True), registry,
                             flow="review"):
            async with recorder:
                result = await run_agent(
                    PiBackend(model="glm-5.2"), tmp_path, "Review", phase=DaydreamPhase.REVIEW,
                    output_schema=schema, read_only=True, persist_session=False,
                    review_system_instructions=(f"Review diff.\n{guidance_line}" if use_op else "Review diff."),
                    recorded_system_prompt=(op.recorded if use_op else None),
                    host_tools=binding, budget=ledger,
                )
    assert result[0] == {"findings": []}
    wire_prompt = expected_wire[0]
    raw_bytes = recorder.path.read_bytes()
    if use_op:
        assert guidance.encode("utf-8") not in raw_bytes
    document = read_trajectory(recorder.path)
    export_views(document, ())

    (context,) = document["extra"]["request_contexts"].values()
    expected_recorded = op.recorded(wire_prompt) if use_op else wire_prompt
    assert context["system_prompt"] == expected_recorded
    sub = document["extra"]["subtrajectories"][0]
    assert len(sub["requests"]) == 1
    assert sub["requests"][0]["context_sha256"] == context["context_sha256"]
    assert sub["host_dispatch"]["system_disposition"] == "supplied"
    assert sub["host_dispatch"]["system_utf8_bytes"] == len(wire_prompt.encode("utf-8"))
    (attempt_span,) = [
        span for span in exporter.get_finished_spans()
        if (span.attributes or {}).get("daydream.span.kind") == "attempt"
    ]
    assert (attempt_span.attributes or {})["daydream.host_dispatch.system_utf8_bytes"] == len(wire_prompt.encode())
    if use_op:
        assert guidance not in str(attempt_span.attributes)

    agent_steps = [step for step in document["steps"] if step["source"] == "agent"]
    submit_step, diag_step = agent_steps
    assert submit_step["llm_call_count"] == 1
    (submit_obs,) = submit_step["observation"]["results"]
    assert submit_obs["content"] == "Review result accepted."
    assert "details" not in submit_obs.get("extra", {})
    assert diag_step["llm_call_count"] == 0
    assert diag_step["message"] == ""
    assert "metrics" not in diag_step and "reasoning_content" not in diag_step
    assert diag_step["extra"]["turn_boundary"] == "result"
    assert [item["code"] for item in diag_step["extra"]["backend_diagnostics"]] == ["pi_host_tools_lifecycle"]
