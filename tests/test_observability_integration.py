"""Tracing through the production runner, real git/files, and real OTLP HTTP."""

from __future__ import annotations

import json
from collections.abc import Callable
from pathlib import Path

import pytest

from daydream import runner
from daydream.agent import run_agent
from daydream.artifacts.session import artifact_dir_for
from daydream.backends import (
    RequestControls,
    RequestEvent,
    ResultEvent,
    TextEvent,
    ThinkingEvent,
    TokenUsage,
    ToolResultEvent,
    ToolStartEvent,
    UsageEvent,
)
from daydream.deep.review_state import DeepRun
from daydream.run_spec import FixLoopMode, RunSpec
from daydream.trajectory import DaydreamPhase
from tests.harness.backend import Responder, ScriptedBackend
from tests.harness.otlp import attributes, otlp_collector
from tests.harness.specs import install_review_probe

_SECRET = "opaque-observability-credential-73951"
_PROMPT = "Review the observability sample and return its answer."
_SYSTEM = "Use the declared answer schema."
_REPLY = "The sample was checked successfully."
_SCHEMA = {"type": "object", "properties": {"answer": {"type": "string"}}, "required": ["answer"]}



async def _trace_probe(run: DeepRun) -> int:
    session = run.session
    output = (await run_agent(
        session.backend_for("review"), session.work.repo, _PROMPT, phase=DaydreamPhase.REVIEW, output_schema=_SCHEMA,
    )).output
    result_path = artifact_dir_for(
        session.work.repo, session=session.artifacts, allow_standalone=False,
    ) / "observability-result.json"
    result_path.write_text(json.dumps(output))
    return 0


def _backend(*, responder: Responder | None = None) -> ScriptedBackend:
    return ScriptedBackend(events=[
        RequestEvent(prompt=_PROMPT, controls=RequestControls(backend="scripted"), system_prompt=_SYSTEM,
                     output_schema=_SCHEMA, model_name="observed-model", provider_name="observed-provider"),
        ThinkingEvent(text="Inspect the sample's return value."),
        ToolStartEvent(id="call-one", name="read_file", input={"path": "sample.py", "api_key": _SECRET}),
        ToolResultEvent(id="call-one", output=f"return 'safe'; credential={_SECRET}", is_error=False),
        TextEvent(text=_REPLY), UsageEvent("turn", TokenUsage(100, 12, 20, 5), cost_usd=0.004,
                     message_id="message-one", model_name="observed-model", provider_name="observed-provider"),
        UsageEvent("total", TokenUsage(100, 12, 20, 5), cost_usd=0.004, cost_source="reported",
                   model_name="observed-model", provider_name="observed-provider"),
        ResultEvent(structured_output={"answer": "safe"}, continuation=None, model_name="observed-model",
                    provider_name="observed-provider", session_id="native-session-one", finish_reason="stop"),
    ], responder=responder)


def _configure(monkeypatch: pytest.MonkeyPatch, base_url: str, destination: str) -> None:
    monkeypatch.setenv("LANGSMITH_API_KEY", _SECRET)
    monkeypatch.setenv("LANGSMITH_PROJECT", "daydream-wire-test")
    monkeypatch.setenv("LANGSMITH_ENDPOINT", base_url)
    monkeypatch.setenv("HH_API_KEY", _SECRET)
    monkeypatch.setenv("HH_API_URL", base_url)
    monkeypatch.setenv("OTEL_EXPORTER_OTLP_ENDPOINT", base_url)
    monkeypatch.setenv("OTEL_EXPORTER_OTLP_PROTOCOL", "http/protobuf")
    monkeypatch.setenv("DAYDREAM_TRACE_TO", destination)

@pytest.mark.usefixtures("fake_gh")
async def test_runner_redacts_encoded_and_decoded_url_credentials_despite_malformed_unrelated_url(
    feature_branch_repo: Path, make_spec: Callable[..., RunSpec],
    install_backend: Callable[[object], object], monkeypatch: pytest.MonkeyPatch,
) -> None:
    endpoint_setting = "UPSTREAM_ENDPOINT"
    credentials = ("operator%2Fname", "operator/name", "opaque%2Fsecret", "opaque/secret")
    exposed_text = "Observed values: " + " then ".join(credentials)
    monkeypatch.setenv(endpoint_setting, "https://operator%2Fname:opaque%2Fsecret@service.test")
    monkeypatch.setenv("BROKEN_API_URL", "https://[malformed-ipv6")
    install_review_probe(monkeypatch, "trace-probe", _trace_probe)
    install_backend(ScriptedBackend(events=[
        RequestEvent(exposed_text, RequestControls(backend="scripted")),
        ToolStartEvent("credential-probe", "Read", {"note": exposed_text}),
        ToolResultEvent("credential-probe", exposed_text, False), TextEvent(exposed_text),
        UsageEvent("total", TokenUsage(20, 4), cost_usd=0.005),
        ResultEvent({"answer": "safe"}, None),
    ]))
    with otlp_collector() as receiver:
        _configure(monkeypatch, receiver.base_url, "otlp")
        assert await runner.run(make_spec(feature_branch_repo, FixLoopMode())) == 0
    assert json.loads((feature_branch_repo / ".daydream/observability-result.json").read_text()) == {"answer": "safe"}
    payload = json.dumps([request["body"] for request in receiver.requests])
    for credential in credentials:
        assert credential not in payload
    spans = receiver.spans
    by_id = {span["spanId"]: span for span in spans}
    tool = next(span for span in spans if attributes(span).get("daydream.span.kind") == "tool")
    attempt = by_id[tool["parentSpanId"]]
    agent = by_id[attempt["parentSpanId"]]
    phase = by_id[agent["parentSpanId"]]
    root = by_id[phase["parentSpanId"]]
    assert not root.get("parentSpanId")
    finalization, = [span for span in spans if attributes(span).get("daydream.step") == "artifact-finalization"]
    assert finalization["parentSpanId"] == root["spanId"]
    assert len({span["traceId"] for span in spans}) == 1
    assert attributes(attempt)["gen_ai.usage.input_tokens"] == 20
    assert attributes(attempt)["gen_ai.usage.output_tokens"] == 4
    assert attributes(attempt)["gen_ai.usage.cost"] == 0.005
    for text in (
        attributes(attempt)["gen_ai.input.messages"], attributes(attempt)["gen_ai.output.messages"],
        attributes(tool)["traceloop.entity.input"], attributes(tool)["traceloop.entity.output"],
    ):
        assert "Observed values:" in text and "[REDACTED_CREDENTIAL]" in text

async def test_invalid_destination_setup_fails_before_agent_work(
    feature_branch_repo: Path, make_spec: Callable[..., RunSpec],
    install_backend: Callable[[object], object], monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str],
) -> None:
    backend = _backend()
    install_backend(backend)
    monkeypatch.delenv("LANGSMITH_API_KEY", raising=False)
    monkeypatch.delenv("HH_API_KEY", raising=False)
    for destination in ("unknown-exporter", "langsmith"):
        monkeypatch.setenv("DAYDREAM_TRACE_TO", destination)
        assert await runner.run(make_spec(feature_branch_repo)) == 1
        assert backend.calls == []
        assert destination in capsys.readouterr().out.lower()

# --- P18 Task 3: sanitized resource reaches every destination identically ------
