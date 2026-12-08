"""Tracing through the production runner, real git/files and real OTLP HTTP: redaction, failures and usage."""

from __future__ import annotations

import json
from itertools import pairwise
from typing import TYPE_CHECKING

import anyio
import pytest
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

from daydream import runner
from daydream.agent import Stopped, run_agent
from daydream.artifacts.session import artifact_dir_for
from daydream.backends import (
    AgentEvent,
    AgentRequest,
    BackendCapabilities,
    DiagnosticEvent,
    InputTransport,
    RequestControls,
    RequestEvent,
    ResultEvent,
    TextEvent,
    TokenUsage,
    ToolResultEvent,
    ToolStartEvent,
    TurnEndEvent,
    UsageEvent,
)
from daydream.evidence.models import DaydreamPhase
from daydream.hooks import Hooks
from daydream.observability.config import ObservabilityConfig
from daydream.review_budget import BudgetLedger
from daydream.run_spec import EvidenceOptions, FixLoopMode, PinnedPRTarget, PinnedRepo, RunSpec
from tests.harness.backend import ScriptedBackend
from tests.harness.dataset import read_runs
from tests.harness.otlp import attributes, kind_of, otlp_collector
from tests.harness.specs import install_review_probe
from tests.harness.trajectory import read_trajectory

if TYPE_CHECKING:
    from collections.abc import AsyncGenerator, Callable
    from pathlib import Path

    from pydantic import JsonValue

    from daydream.deep.review_state import DeepRun

_SCHEMA: dict[str, JsonValue] = {"type": "object", "properties": {"answer": {"type": "string"}}, "required": ["answer"]}


def _probe(monkeypatch: pytest.MonkeyPatch, *, budget: BudgetLedger | None = None, schema: bool = False) -> None:
    """Run one review agent turn and write its output and stop code to the run's public result file."""
    async def probe(run: DeepRun) -> int:
        session = run.session
        outcome = await run_agent(session.backend_for("review"), session.work.repo, "inspect sample",
                                  phase=DaydreamPhase.REVIEW, budget=budget, output_schema=_SCHEMA if schema else None)
        stop = outcome.stop.code if isinstance(outcome, Stopped) else None
        artifact_dir = artifact_dir_for(session.work.repo, session=session.artifacts, allow_standalone=False)
        (artifact_dir / "result.json").write_text(json.dumps({"output": outcome.output, "aborted": stop}))
        return 1 if stop else 0

    install_review_probe(monkeypatch, "trace-probe", probe)


def _result(repo: Path) -> object:
    return json.loads((repo / ".daydream/result.json").read_text())


def _otlp_spec(make_spec: Callable[..., RunSpec], repo: Path, endpoint: str,
               monkeypatch: pytest.MonkeyPatch) -> RunSpec:
    monkeypatch.setenv("OTEL_EXPORTER_OTLP_TRACES_ENDPOINT", endpoint + "/v1/traces")
    return make_spec(repo, FixLoopMode(), git=PinnedPRTarget(number=7), github=PinnedRepo("octo/sample"),
                     evidence=EvidenceOptions(observability=ObservabilityConfig(destinations=("otlp",))))


class _Backend:
    """Scripted native turns that a test can leave open on an active tool."""

    model = "lifecycle-model"
    input_transport = InputTransport.EXACT_PATHS
    capabilities = BackendCapabilities()

    def __init__(self, events: list[AgentEvent], *, hang: bool = False) -> None:
        self.events, self.hang, self.finished = events, hang, False

    async def execute(self, _cwd: Path, request: AgentRequest) -> AsyncGenerator[AgentEvent]:
        try:
            yield RequestEvent(request.prompt, RequestControls(backend="scripted"))
            for event in self.events:
                yield event
            if self.hang:
                await anyio.sleep_forever()
        finally:
            self.finished = True

    async def cancel(self) -> None:
        """Backend-wide shutdown is not part of these scenarios."""


@pytest.mark.usefixtures("fake_gh")
async def test_runner_redacts_encoded_and_decoded_url_credentials_despite_malformed_unrelated_url(
    feature_branch_repo: Path, make_spec: Callable[..., RunSpec],
    install_backend: Callable[[object], object], monkeypatch: pytest.MonkeyPatch,
) -> None:
    credentials = ("operator%2Fname", "operator/name", "opaque%2Fsecret", "opaque/secret")
    exposed_text = "Observed values: " + " then ".join(credentials)
    monkeypatch.setenv("UPSTREAM_ENDPOINT", "https://operator%2Fname:opaque%2Fsecret@service.test")
    monkeypatch.setenv("BROKEN_API_URL", "https://[malformed-ipv6")
    _probe(monkeypatch, schema=True)
    install_backend(ScriptedBackend(events=[
        RequestEvent(exposed_text, RequestControls(backend="scripted")),
        ToolStartEvent("credential-probe", "Read", {"note": exposed_text}),
        ToolResultEvent("credential-probe", exposed_text, is_error=False), TextEvent(exposed_text),
        UsageEvent("total", TokenUsage(20, 4), cost_usd=0.005), ResultEvent({"answer": "safe"}, None),
    ]))
    with otlp_collector() as receiver:
        monkeypatch.setenv("OTEL_EXPORTER_OTLP_ENDPOINT", receiver.base_url)
        monkeypatch.setenv("OTEL_EXPORTER_OTLP_PROTOCOL", "http/protobuf")
        monkeypatch.setenv("DAYDREAM_TRACE_TO", "otlp")
        assert await runner.run(make_spec(feature_branch_repo, FixLoopMode())) == 0
    assert _result(feature_branch_repo) == {"output": {"answer": "safe"}, "aborted": None}
    payload = json.dumps([request["body"] for request in receiver.requests])
    assert not [credential for credential in credentials if credential in payload]
    spans = receiver.spans
    by_id = {span["spanId"]: span for span in spans}
    tool, = kind_of(spans, "tool")
    attempt = by_id[tool["parentSpanId"]]
    root = by_id[by_id[by_id[attempt["parentSpanId"]]["parentSpanId"]]["parentSpanId"]]
    assert not root.get("parentSpanId")
    finalization, = [span for span in spans if attributes(span).get("daydream.step") == "artifact-finalization"]
    assert finalization["parentSpanId"] == root["spanId"]
    assert len({span["traceId"] for span in spans}) == 1
    usage = [attributes(attempt)[f"gen_ai.usage.{key}"] for key in ("input_tokens", "output_tokens", "cost")]
    assert usage == [20, 4, 0.005]
    for text in (attributes(attempt)["gen_ai.input.messages"], attributes(attempt)["gen_ai.output.messages"],
                 attributes(tool)["traceloop.entity.input"], attributes(tool)["traceloop.entity.output"]):
        assert "Observed values:" in text
        assert "[REDACTED_CREDENTIAL]" in text


async def test_invalid_destination_setup_fails_before_agent_work(
    feature_branch_repo: Path, make_spec: Callable[..., RunSpec],
    install_backend: Callable[[object], object], monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str],
) -> None:
    backend = ScriptedBackend(events=[])
    install_backend(backend)
    monkeypatch.delenv("LANGSMITH_API_KEY", raising=False)
    monkeypatch.delenv("HH_API_KEY", raising=False)
    for destination in ("unknown-exporter", "langsmith"):
        monkeypatch.setenv("DAYDREAM_TRACE_TO", destination)
        assert await runner.run(make_spec(feature_branch_repo)) == 1
        assert backend.calls == []
        assert destination in capsys.readouterr().out.lower()


@pytest.mark.usefixtures("fake_gh", "workspaces_root")
async def test_runner_cleanup_outage_preserves_captured_root_and_review_output(
    feature_branch_repo: Path, make_spec: Callable[..., RunSpec], install_backend: Callable[[object], object],
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture,
) -> None:
    _probe(monkeypatch)
    install_backend(ScriptedBackend(events=[TextEvent("review completed during outage"), ResultEvent(None, None)]))
    exporter = InMemorySpanExporter()

    def fail_shutdown(_exporter: InMemorySpanExporter) -> None:
        raise RuntimeError("exporter unavailable")

    monkeypatch.setattr(InMemorySpanExporter, "shutdown", fail_shutdown)
    spec = make_spec(feature_branch_repo, FixLoopMode(), evidence=EvidenceOptions(
        capture=True, store_path=feature_branch_repo.parent / "records",
        observability=ObservabilityConfig(destinations=("memory",))))
    with anyio.fail_after(15):
        assert await runner.run(spec, hooks=Hooks(trace_exporters={"memory": lambda _: exporter})) == 0
    assert "Trace exporter shutdown failed" in caplog.text
    assert _result(feature_branch_repo) == {"output": "review completed during outage", "aborted": None}
    root, = [span for span in exporter.get_finished_spans()
             if (span.attributes or {}).get("daydream.span.kind") == "run"]
    assert root.context is not None
    assert root.context.trace_id != 0
    assert spec.evidence.store_path is not None
    (record,) = read_runs(spec.evidence.store_path)
    assert (record["outcome"], record["trace_id"]) == ("success", f"{root.context.trace_id:032x}")
    assert "review completed during outage" in json.dumps(record["trajectories"]["value"])


@pytest.mark.usefixtures("fake_gh")
async def test_runner_partial_outcome_preserves_the_budget_stop_record(
    feature_branch_repo: Path, make_spec: Callable[..., RunSpec],
    install_backend: Callable[[object], object], monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A tool-call stop keeps its partial output and records one stop on the agent span."""
    reason = "host_tool_budget_exhaustion"
    _probe(monkeypatch, budget=BudgetLedger("review:sample", limit=0))
    backend = _Backend([TextEvent("partial response before interruption"),
                        UsageEvent("total", TokenUsage(5, 1), cost_usd=0.005),
                        ToolStartEvent("open-tool", "Write", {"path": "protected.py"})], hang=True)
    install_backend(backend)
    with otlp_collector() as collector, anyio.fail_after(15):
        assert await runner.run(_otlp_spec(make_spec, feature_branch_repo, collector.base_url, monkeypatch)) == 1
    assert backend.finished
    assert _result(feature_branch_repo) == {"output": "partial response before interruption", "aborted": reason}
    spans = collector.spans
    (root,), (tool,), (attempt,), (agent,) = (kind_of(spans, kind) for kind in ("run", "tool", "attempt", "agent"))
    review, = [span for span in kind_of(spans, "step") if attributes(span)["daydream.step"] == "trace-probe"]
    chain = (root, review, agent, attempt, tool)
    assert all(span["status"]["code"] == "STATUS_CODE_ERROR" for span in chain)
    assert all(child["parentSpanId"] == parent["spanId"] for parent, child in pairwise(chain))
    finalization, = [span for span in spans if attributes(span).get("daydream.step") == "artifact-finalization"]
    assert (finalization["parentSpanId"], finalization["status"]["code"]) == (root["spanId"], "STATUS_CODE_OK")
    assert (attributes(tool)["daydream.outcome"], tool["status"]["message"]) == (reason, reason)
    assert {key: value for key, value in attributes(agent).items() if key.startswith("daydream.stop.")} == {
        "daydream.stop.code": reason, "daydream.stop.owner": "review:sample", "daydream.stop.bound": "review:sample",
        "daydream.stop.limit": 0, "daydream.stop.spent": 0, "daydream.stop.attempts": 1,
    }
    assert tool["events"][-1]["name"] == "exception"
    assert (attributes(attempt)["gen_ai.usage.input_tokens"], attributes(attempt)["gen_ai.usage.cost"]) == (5, 0.005)
    assert attributes(root)["daydream.exit_code"] == 1


@pytest.mark.usefixtures("fake_gh")
async def test_runner_usage_reconciles_once(
    feature_branch_repo: Path, make_spec: Callable[..., RunSpec],
    install_backend: Callable[[object], object], monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Two turns, one restating its message usage, then a twice-restated authoritative total, bill once."""
    _probe(monkeypatch)
    turn_a = UsageEvent("turn", TokenUsage(100, 20, reasoning_tokens=5), cost_usd=0.002, message_id="msg-a")
    total = UsageEvent("total", TokenUsage(150, 30), cost_usd=0.003)
    install_backend(_Backend([
        DiagnosticEvent("parser_gap", "unparsed native line", {"line": 3}), turn_a, turn_a,
        ToolStartEvent("msg-a-call", "Read", {"path": "src/x.py"}),
        ToolResultEvent("msg-a-call", "tool output", is_error=False), TurnEndEvent("msg-a", duration_ms=500.0),
        UsageEvent("turn", TokenUsage(50, 10, reasoning_tokens=2), cost_usd=0.001, message_id="msg-b"),
        total, total, TextEvent("final answer"), ResultEvent(None, None)]))
    with otlp_collector() as collector:
        assert await runner.run(_otlp_spec(make_spec, feature_branch_repo, collector.base_url, monkeypatch)) == 0
    spans = collector.spans
    attempt = kind_of(spans, "attempt")[0]
    billed = attributes(attempt)
    assert billed["daydream.turn_duration_ms"] == [500.0]
    (path,) = (feature_branch_repo / ".daydream/runs").glob("*/evidence.jsonl")
    trajectory = read_trajectory(path)
    (diagnostic,) = [event for event in attempt["events"] if event["name"] == "daydream.backend_diagnostic"]
    wire = {key.rsplit(".", 1)[-1]: value for key, value in attributes(diagnostic).items()}
    records = [item for step in trajectory["steps"] for item in step.get("extra", {}).get("backend_diagnostics", [])]
    assert records == [{**wire, "metadata": json.loads(wire["metadata"])}]
    dispatch = {key.rsplit(".", 1)[-1]: value for key, value in billed.items()
                if key.startswith("daydream.host_dispatch.") or key == "daydream.attempt"}
    assert trajectory["extra"]["subtrajectories"][0]["host_dispatch"] == dispatch
    final = trajectory["final_metrics"]
    assert (final["total_prompt_tokens"], final["total_completion_tokens"], final["total_cost_usd"]) == (
        billed["gen_ai.usage.input_tokens"], billed["gen_ai.usage.output_tokens"], billed["gen_ai.usage.cost"],
    ) == (150, 30, pytest.approx(0.003))
    root, = kind_of(spans, "run")
    assert {key: attributes(root)[f"daydream.{key}"] for key in ("pr_repo", "pr_number")} == {
        key: trajectory["extra"][key] for key in ("pr_repo", "pr_number")} == {"pr_repo": "octo/sample", "pr_number": 7}
