"""Failure, fanout and cancellation traces through the production runner and OTLP wire."""

from __future__ import annotations

import base64
import json
from collections.abc import AsyncGenerator, Callable
from pathlib import Path
from typing import Any

import anyio
import pytest
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

from daydream import runner
from daydream.agent import Stopped, run_agent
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
from daydream.dataset import LocalRecordStore
from daydream.deep.review_state import DeepRun
from daydream.hooks import Hooks
from daydream.observability.config import ObservabilityConfig
from daydream.review_budget import BudgetLedger
from daydream.run_spec import EvidenceOptions, FixLoopMode, PinnedPRTarget, PinnedRepo, RunSpec
from daydream.trajectory import DaydreamPhase
from tests.harness.backend import ScriptedBackend
from tests.harness.otlp import TraceCollector, attributes, kind_of as _kind, otlp_collector
from tests.harness.specs import install_review_probe
from tests.harness.trajectory import read_trajectory

_RESULT_FILE = ".daydream/trace-failure-result.json"


def _probe(monkeypatch: pytest.MonkeyPatch, *, budget: BudgetLedger | None = None) -> None:
    """Run one review agent turn and write its output and stop code to the run's public result file."""
    async def probe(run: DeepRun) -> int:
        session = run.session
        outcome = await run_agent(
            session.backend_for("review"), session.work.repo, "inspect sample", phase=DaydreamPhase.REVIEW,
            budget=budget,
        )
        aborted = outcome.stop if isinstance(outcome, Stopped) else None
        output = outcome.output
        assert session.artifacts is not None
        (session.artifacts.daydream_dir / "trace-failure-result.json").write_text(
            json.dumps({"output": output, "aborted": aborted and aborted.code}))
        return 1 if aborted else 0

    install_review_probe(monkeypatch, "trace-failures", probe)


def _spec(make_spec: Callable[..., RunSpec], repo: Path, endpoint: str, monkeypatch: pytest.MonkeyPatch) -> RunSpec:
    monkeypatch.setenv("OTEL_EXPORTER_OTLP_TRACES_ENDPOINT", endpoint + "/v1/traces")
    return make_spec(
        repo, FixLoopMode(),
        evidence=EvidenceOptions(observability=ObservabilityConfig(destinations=("otlp", "local"))),
        git=PinnedPRTarget(number=7), github=PinnedRepo("octo/sample"),
    )


class _NoCancelBackend:
    """Backend stub for tests that never exercise cancellation."""

    model = "lifecycle-model"
    input_transport = InputTransport.EXACT_PATHS
    capabilities = BackendCapabilities()


class _ActiveToolBackend:
    model = "active-tool-model"
    input_transport = InputTransport.EXACT_PATHS
    capabilities = BackendCapabilities()

    def __init__(self) -> None:
        self.finished = False

    async def execute(self, _cwd: Path, request: AgentRequest) -> AsyncGenerator[AgentEvent]:
        try:
            yield RequestEvent(request.prompt, RequestControls(backend="scripted"))
            yield TextEvent("partial response before interruption")
            yield UsageEvent("total", TokenUsage(5, 1), cost_usd=0.005)
            yield ToolStartEvent("open-tool", "Write", {"path": "protected.py"})
            await anyio.sleep_forever()
        finally:
            self.finished = True

    async def cancel(self) -> None:
        """Backend-wide shutdown is not part of this scenario."""

@pytest.mark.usefixtures("fake_gh")
async def test_runner_cleanup_outage_preserves_captured_root_and_review_output(
    feature_branch_repo: Path,
    make_spec: Callable[..., RunSpec], install_backend: Callable[[object], object],
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture, workspaces_root: Path,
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
    assert [run.joinpath("otel-trace.jsonl").exists() for run in workspaces_root.glob("*/runs/*")] == [False]
    assert "Trace exporter shutdown failed" in caplog.text
    assert json.loads((feature_branch_repo / _RESULT_FILE).read_text()) == {
        "output": "review completed during outage", "aborted": None,
    }
    root, = [span for span in exporter.get_finished_spans()
             if (span.attributes or {}).get("daydream.span.kind") == "run"]
    assert root.context is not None
    trace_id = f"{root.context.trace_id:032x}"
    assert len(trace_id) == 32 and int(trace_id, 16) != 0
    assert spec.evidence.store_path is not None
    store = LocalRecordStore(spec.evidence.store_path)
    records = store.read_snapshot(store.select_snapshot(observed_before="2100-01-01T00:00:00Z")["snapshot_id"])
    record, = records.runs
    assert record["outcome"] == "success" and record["trace_id"] == trace_id
    assert "review completed during outage" in json.dumps(record["trajectories"]["value"])


@pytest.mark.usefixtures("fake_gh")
async def test_runner_partial_outcome_preserves_the_budget_stop_record(
    feature_branch_repo: Path, make_spec: Callable[..., RunSpec],
    install_backend: Callable[[object], object], monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A tool-call stop keeps its partial output and records one stop on the agent span."""
    reason = "host_tool_budget_exhaustion"
    _probe(monkeypatch, budget=BudgetLedger("review:sample", limit=0))
    backend = _ActiveToolBackend()
    install_backend(backend)
    with otlp_collector() as collector:
        with anyio.fail_after(15):
            assert await runner.run(_spec(make_spec, feature_branch_repo, collector.base_url, monkeypatch)) == 1
    assert backend.finished
    assert json.loads((feature_branch_repo / _RESULT_FILE).read_text()) == {
        "output": "partial response before interruption", "aborted": reason,
    }
    spans = collector.spans
    root, = _kind(spans, "run")
    tool, = _kind(spans, "tool")
    attempt, = _kind(spans, "attempt")
    agent, = _kind(spans, "agent")
    review, = [span for span in _kind(spans, "step") if attributes(span)["daydream.step"] == "trace-failures"]
    review_chain = (root, review, agent, attempt, tool)
    assert all(span["status"]["code"] == "STATUS_CODE_ERROR" for span in review_chain)
    for parent, child in zip(review_chain, review_chain[1:]):
        assert child["parentSpanId"] == parent["spanId"]
    finalization, = [span for span in spans if attributes(span).get("daydream.step") == "artifact-finalization"]
    assert finalization["parentSpanId"] == root["spanId"]
    assert finalization["status"]["code"] == "STATUS_CODE_OK"
    assert attributes(tool)["daydream.outcome"] == reason
    assert tool["status"]["message"] == reason
    assert {key: value for key, value in attributes(agent).items() if key.startswith("daydream.stop.")} == {
        "daydream.stop.code": reason, "daydream.stop.owner": "review:sample", "daydream.stop.bound": "review:sample",
        "daydream.stop.limit": 0, "daydream.stop.spent": 0, "daydream.stop.attempts": 1,
    }
    assert tool["events"][-1]["name"] == "exception"
    assert attributes(attempt)["gen_ai.usage.input_tokens"] == 5
    assert attributes(attempt)["gen_ai.usage.cost"] == 0.005
    assert attributes(root)["daydream.exit_code"] == 1

async def _run_lifecycle_flow(
    repo: Path, make_spec: Callable[..., RunSpec], install_backend: Callable[[object], object],
    monkeypatch: pytest.MonkeyPatch, backend: object,
) -> TraceCollector:
    """One real runner.run() over a scripted backend, returning the collector."""
    _probe(monkeypatch)
    install_backend(backend)
    with otlp_collector() as collector:
        assert await runner.run(_spec(make_spec, repo, collector.base_url, monkeypatch)) == 0
    return collector


class _UsageBackend(_NoCancelBackend):
    """Two turns, one restating its message usage, then a twice-restated authoritative total."""

    async def execute(self, _cwd: Path, request: AgentRequest) -> AsyncGenerator[AgentEvent]:
        yield RequestEvent(request.prompt, RequestControls(backend="scripted"))
        yield DiagnosticEvent("parser_gap", "unparsed native line", {"line": 3})
        yield UsageEvent("turn", TokenUsage(100, 20, reasoning_tokens=5), cost_usd=0.002, message_id="msg-a")
        yield UsageEvent("turn", TokenUsage(100, 20, reasoning_tokens=5), cost_usd=0.002, message_id="msg-a")
        yield ToolStartEvent("msg-a-call", "Read", {"path": "src/x.py"})
        yield ToolResultEvent("msg-a-call", "tool output", False)
        yield TurnEndEvent("msg-a", duration_ms=500.0)
        yield UsageEvent("turn", TokenUsage(50, 10, reasoning_tokens=2), cost_usd=0.001, message_id="msg-b")
        yield UsageEvent("total", TokenUsage(150, 30), cost_usd=0.003)
        yield UsageEvent("total", TokenUsage(150, 30), cost_usd=0.003)
        yield TextEvent("final answer")
        yield ResultEvent(None, None)

@pytest.mark.usefixtures("fake_gh")
async def test_runner_usage_reconciles_once_and_local_trace_matches_wire(
    feature_branch_repo: Path, make_spec: Callable[..., RunSpec],
    install_backend: Callable[[object], object], monkeypatch: pytest.MonkeyPatch, workspaces_root: Path,
) -> None:
    collector = await _run_lifecycle_flow(feature_branch_repo, make_spec, install_backend, monkeypatch,
                                          _UsageBackend())
    local_trace, = workspaces_root.glob("*/runs/*/otel-trace.jsonl")
    local = [span for line in local_trace.read_text().splitlines() for resource in json.loads(line)["resourceSpans"]
             for scope in resource["scopeSpans"] for span in scope["spans"]]

    def hexed(span: dict[str, Any], key: str) -> str:
        return base64.b64decode(span.get(key, "")).hex()

    assert len(local) == len(collector.spans) and {
        span["spanId"]: (span["traceId"], span.get("parentSpanId", ""), span["name"], attributes(span))
        for span in local
    } == {
        hexed(span, "spanId"): (hexed(span, "traceId"), hexed(span, "parentSpanId"), span["name"], attributes(span))
        for span in collector.spans
    }
    spans = collector.spans
    attempt = _kind(spans, "attempt")[0]
    billed = attributes(attempt)
    assert billed["daydream.turn_duration_ms"] == [500.0]
    (path,) = (feature_branch_repo / ".daydream/runs").glob("*/evidence.otlp.jsonl")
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
    root, = _kind(spans, "run")
    assert {key: attributes(root)[f"daydream.{key}"] for key in ("pr_repo", "pr_number")} == {
        key: trajectory["extra"][key] for key in ("pr_repo", "pr_number")} == {"pr_repo": "octo/sample", "pr_number": 7}
