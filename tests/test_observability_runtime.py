"""Owned tracing lifecycle and event reconciliation through real SDK spans."""

import json
import logging
import threading
from types import SimpleNamespace
from typing import TYPE_CHECKING, cast

import anyio
import pytest
from opentelemetry import trace
from opentelemetry.sdk.trace import ReadableSpan, TracerProvider
from opentelemetry.sdk.trace.export import SpanExporter, SpanExportResult
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter
from opentelemetry.trace import NonRecordingSpan, SpanContext, StatusCode, TraceFlags

from daydream.agent import run_agent
from daydream.backends import (
    DiagnosticEvent,
    RequestControls,
    RequestEvent,
    ResultEvent,
    TextEvent,
    ThinkingEvent,
    TokenUsage,
    ToolResultEvent,
    ToolStartEvent,
    TurnEndEvent,
    UsageEvent,
)
from daydream.evidence.accumulator import accumulate
from daydream.evidence.journal import read_journal
from daydream.evidence.models import DaydreamPhase
from daydream.observability.config import ObservabilityConfig, TraceExporterFactory, resolve_observability_config
from daydream.observability.runtime import PrivacyPolicy, current_run_trace_id, current_session, diagnostic_scope
from daydream.observability.spans import (
    admit_observed_identity_list,
    agent_scope,
    attempt_scope,
    step_scope,
    trace_run,
)
from daydream.review_budget import AttemptLifecycle
from daydream.run_spec import RunTelemetryIdentity
from tests.harness.backend import ScriptedBackend
from tests.harness.fake_clock import ControlledCancelScopes
from tests.harness.trajectory import make_recorder

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence
    from pathlib import Path

    from pydantic import JsonValue


def _memory() -> tuple[InMemorySpanExporter, dict[str, TraceExporterFactory]]:
    exporter = InMemorySpanExporter()
    return exporter, {"memory": lambda _: exporter}


def _kind(exporter: InMemorySpanExporter, kind: str) -> list[ReadableSpan]:
    return [span for span in exporter.get_finished_spans() if (span.attributes or {}).get("daydream.span.kind") == kind]


def _prefixed(attrs: Mapping[str, object] | None, prefix: str) -> dict[str, object]:
    return {key: value for key, value in dict(attrs or {}).items() if key.startswith(prefix)}


@pytest.mark.anyio
async def test_attempt_records_scrubbed_diagnostics_in_order_and_codex_lifecycle(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    secret = "opaque-diagnostic-secret"
    monkeypatch.setenv("DAYDREAM_TEST_TOKEN", secret)
    exporter, registry = _memory()
    lifecycle = AttemptLifecycle(attempt=1, backend="codex", elapsed_s=0.3, lines=4, terminal_s=0.0, returncode=-9,
                                 expired="terminal_drain")
    async with trace_run(ObservabilityConfig(destinations=("memory",), capture_content=True), registry, flow="review"):
        with agent_scope("review", backend="codex"):
            async with attempt_scope(1) as sink, accumulate(None, DaydreamPhase.REVIEW, sink) as attempt:
                attempt.observe(DiagnosticEvent(f"parser_{secret}", f"do not export {secret}",
                                                {"api_key": secret, "count": 99}))
                attempt.observe(DiagnosticEvent(f"parser_{secret}", "another message", {"raw": "observable"}))
                attempt.observe(DiagnosticEvent("codex_transport_coverage", "transport detail", {"occurrences": 4}))
                # Unsafe observed identity is withheld from the scalar gen_ai attributes too.
                attempt.observe(ResultEvent(None, None, model_name="/Users/ka/private/model", provider_name="~/p"))
                attempt.record_backend_lifecycle(lifecycle)
                attempt.abort("backend_error")

    spans = exporter.get_finished_spans()
    assert sorted(str((span.attributes or {})["daydream.span.kind"]) for span in spans) == ["agent", "attempt", "run"]
    [span] = _kind(exporter, "attempt")
    assert [(event.name, dict(event.attributes or {})) for event in span.events if event.name != "exception"] == [
        ("daydream.backend_diagnostic", {"daydream.backend_diagnostic.code": code,
            "daydream.backend_diagnostic.message": message, "daydream.backend_diagnostic.metadata": metadata})
        for code, message, metadata in [
            ("parser_[REDACTED_CREDENTIAL]", "do not export [REDACTED_CREDENTIAL]",
                '{"api_key":"[REDACTED_CREDENTIAL]","count":99}'),
            ("parser_[REDACTED_CREDENTIAL]", "another message", '{"raw":"observable"}'),
            ("codex_transport_coverage", "transport detail", '{"occurrences":4}'),
        ]
    ] + [("daydream.backend_diagnostic", {"daydream.backend_diagnostic.code": "config_list_member_unsafe"})] * 2
    attrs = dict(span.attributes or {})
    assert not {"gen_ai.response.model", "gen_ai.provider.name", "gen_ai.system"} & set(attrs)
    assert all(other is span or (not other.events and not _prefixed(other.attributes, "daydream.backend_diagnostic"))
               for other in spans)
    assert attrs.items() >= {"daydream.backend_lifecycle.returncode": -9, "daydream.backend_lifecycle.terminal_s": 0.0,
                             "daydream.backend_lifecycle.expired": "terminal_drain",
                             "daydream.backend_lifecycle.lines": 4}.items()
    assert "daydream.backend_lifecycle.last_progress_s" not in attrs
    assert _prefixed(attrs, "gen_ai.usage.") == {}


def test_diagnostics_scrub_formatted_arguments_and_exception(caplog: pytest.LogCaptureFixture) -> None:
    with caplog.at_level(logging.WARNING), diagnostic_scope(PrivacyPolicy(environ={"LANGSMITH_API_KEY": "opaque-v"})):
        logging.getLogger("opentelemetry.exporter.test").warning("failed %s", "opaque-v",
                                                                 exc_info=RuntimeError("opaque-v"))
    assert "opaque-v" not in caplog.text
    assert "REDACTED" in caplog.text


@pytest.mark.anyio
async def test_shutdown_deadline_is_total_and_shutdown_once(
    caplog: pytest.LogCaptureFixture, monkeypatch: pytest.MonkeyPatch,
) -> None:
    release, returned, controlled = threading.Event(), anyio.Event(), ControlledCancelScopes()
    monkeypatch.setattr("daydream.observability.runtime.anyio",
                        SimpleNamespace(move_on_after=controlled.move_on_after, to_thread=anyio.to_thread))

    class BlockedExporter(InMemorySpanExporter):
        def __init__(self) -> None:
            super().__init__()
            self.shutdowns, self.blocked, self.shutdown_complete = 0, threading.Event(), threading.Event()

        def shutdown(self) -> None:
            self.shutdowns += 1
            super().shutdown()
            self.shutdown_complete.set()

        def export(self, spans: Sequence[ReadableSpan]) -> SpanExportResult:
            self.blocked.set()
            release.wait()
            return super().export(spans)

    exporters = [BlockedExporter(), BlockedExporter()]
    registry: dict[str, TraceExporterFactory] = {"first": lambda _: exporters[0], "second": lambda _: exporters[1]}

    async def run() -> None:
        async with trace_run(ObservabilityConfig(destinations=("first", "second")), registry, flow="review",
                             cleanup_timeout_s=5.0):
            pass
        returned.set()

    with anyio.fail_after(10):
        async with anyio.create_task_group() as group:
            group.start_soon(run)
            try:
                assert await anyio.to_thread.run_sync(exporters[0].blocked.wait, 10, abandon_on_cancel=True)
                assert controlled.delays == [5.0]
                assert controlled.scopes[0].shield
                controlled.scopes[0].cancel()
                await returned.wait()
                assert not release.is_set()
                assert not any(exporter.shutdown_complete.is_set() for exporter in exporters)
                assert "Remote trace delivery is unknown: cleanup exceeded its deadline" in caplog.text
            finally:
                release.set()
            for exporter in exporters:
                assert await anyio.to_thread.run_sync(exporter.shutdown_complete.wait, 10, abandon_on_cancel=True)
    assert [exporter.shutdowns for exporter in exporters] == [1, 1]


@pytest.mark.anyio
async def test_retry_keeps_dispatch_facts_failed_billing_hydrated_content_and_salvaged_result(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Hydration ignores the ambient length limit, joins streamed deltas and fails closed on unserializable output."""

    class RetryableError(RuntimeError):
        retryable = True

    monkeypatch.setenv("OTEL_SPAN_ATTRIBUTE_VALUE_LENGTH_LIMIT", "2")
    exporter, registry = _memory()
    text = "long failed content " * 1000
    backend = ScriptedBackend(script=[
        [RetryableError("startup")],
        [RequestEvent(text, RequestControls(backend="scripted")), TextEvent(text[:7]), TextEvent(text[7:]),
         UsageEvent("total", TokenUsage(4, 2), cost_usd=0.05), ResultEvent(cast("JsonValue", object()), None),
         RetryableError("retry")],
        [RequestEvent("effective prompt", RequestControls(backend="scripted"), system_prompt="effective system"),
         TextEvent('{"ok":true}'), ResultEvent({"wrong": True}, None),
         UsageEvent("turn", TokenUsage(30, 6, 4), cost_usd=0.2), UsageEvent("total", TokenUsage(0), cost_usd=0.3)],
    ], model="requested", retry_attempts=2, retry_base_delay_s=0, retry_max_delay_s=0)
    async with trace_run(ObservabilityConfig(destinations=("memory",)), registry, flow="review"):
        result = await run_agent(backend, tmp_path, "original", phase=DaydreamPhase.REVIEW,
                                 output_schema={"type": "object", "required": ["ok"]},
                                 recorded_system_prompt=lambda text: text.replace("effective", "recorded"))
    assert result.output == {"ok": True}
    attempts = _kind(exporter, "attempt")
    assert [span.status.status_code for span in attempts] == [StatusCode.ERROR, StatusCode.ERROR, StatusCode.OK]
    startup, first, second = [dict(span.attributes or {}) for span in attempts]
    assert all(_prefixed(attrs, "daydream.host_dispatch.") == {
        "daydream.host_dispatch.user_utf8_bytes": len(b"original"),
        "daydream.host_dispatch.system_disposition": "unsupported"} for attrs in (startup, first, second))
    assert _prefixed(startup, "gen_ai.usage.") == {}
    assert first["gen_ai.usage.cost"] == 0.05
    assert text in str(first["gen_ai.input.messages"])
    assert text in str(first["gen_ai.output.messages"])
    assert json.loads(str(first["traceloop.entity.output"])) == "[UNSERIALIZABLE]"
    assert _prefixed(second, "gen_ai.usage.") == {
        "gen_ai.usage.input_tokens": 30, "gen_ai.usage.output_tokens": 6, "gen_ai.usage.cache_read.input_tokens": 4,
        "gen_ai.usage.cost": 0.3, "gen_ai.usage.total_tokens": 36}
    assert "recorded system" in str(second["gen_ai.input.messages"])
    assert "effective system" not in str(second)
    assert "failed content" not in str(second)
    [agent] = _kind(exporter, "agent")
    assert json.loads(str((agent.attributes or {})["traceloop.entity.output"])) == {"ok": True}


@pytest.mark.anyio
async def test_metadata_policy_omits_all_content_and_exception_strings(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Metadata mode exports only content-free request controls, usage and diagnostic codes."""
    monkeypatch.setenv("LANGSMITH_API_KEY", "opaque-secret")
    exporter, registry = _memory()
    backend = ScriptedBackend(script=[[
        RequestEvent("PRIVATE PROMPT", RequestControls(backend="pi", read_only=True), system_prompt="PRIVATE SYSTEM"),
        TextEvent("PRIVATE TEXT"), DiagnosticEvent("parser_gap", "PRIVATE DIAGNOSTIC", {"raw": "PRIVATE METADATA"}),
        ThinkingEvent("PRIVATE REASON"), ToolStartEvent("tool", "Read", {"arg": "PRIVATE INPUT"}),
        ToolResultEvent("tool", "PRIVATE OUTPUT", is_error=True), UsageEvent("total", TokenUsage(2, 3), cost_usd=0.1),
        ResultEvent({"verdict": "PRIVATE STRUCTURED"}, None), RuntimeError("PRIVATE ERROR opaque-secret"),
    ]])
    config = ObservabilityConfig(destinations=("memory",), capture_content=False, service_name="service opaque-secret")
    with pytest.raises(RuntimeError, match="PRIVATE ERROR"):
        async with trace_run(config, registry, flow="review"):
            await run_agent(backend, tmp_path, "PRIVATE ORIGINAL", phase=DaydreamPhase.REVIEW)
    content = ("traceloop.entity.input", "traceloop.entity.output", "gen_ai.input.messages", "gen_ai.output.messages",
               "daydream.error.message")
    for span in exporter.get_finished_spans():
        encoded = (str(span.attributes) + str([event.attributes for event in span.events])
                   + str(span.resource.attributes) + str(span.status.description))
        assert "PRIVATE" not in encoded
        assert "opaque-secret" not in encoded
        assert not any(key.startswith(content) for key in span.attributes or {})
    [attempt] = _kind(exporter, "attempt")
    assert (attempt.attributes or {})["gen_ai.usage.output_tokens"] == 3
    assert _prefixed(attempt.attributes, "daydream.request.config.") == {"daydream.request.config.read_only": True}
    diagnostics = [dict(event.attributes or {}) for event in attempt.events if event.name.endswith("diagnostic")]
    assert diagnostics == [{"daydream.backend_diagnostic.code": "parser_gap"}]
    assert attempt.status.description == "error"
    assert attempt.events[-1].name == "exception"
    assert (attempt.events[-1].attributes or {})["exception.type"] == "RuntimeError"
    assert "exception.message" not in (attempt.events[-1].attributes or {})


@pytest.mark.anyio
@pytest.mark.parametrize("raw", ["key=%FF", "not-a-pair", "ke%Gy=value", "dup.key=a%2Bone,dup.k%65y=two",
                                 "bad\x01key=value"])
async def test_invalid_operator_resource_rejects_entire_variable(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture, raw: str,
) -> None:
    monkeypatch.setenv("OTEL_RESOURCE_ATTRIBUTES", f"valid.sibling=discard-me,{raw}")
    exporter, registry = _memory()
    async with trace_run(ObservabilityConfig(destinations=("memory",)), registry, flow="review") as run:
        run.finish(0)
    resource = dict(exporter.get_finished_spans()[0].resource.attributes)
    assert (resource["service.name"], resource["telemetry.sdk.name"]) == ("daydream", "opentelemetry")
    assert "service.instance.id" in resource
    assert not {"valid.sibling", "dup.key"} & set(resource)
    assert raw not in str(resource)
    assert "OTEL_RESOURCE_ATTRIBUTES" in caplog.text
    assert "ignored" in caplog.text.lower()


@pytest.mark.anyio
async def test_run_trace_identity_and_delivery_failures_never_block_the_run(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture,
) -> None:
    """Capture identifies only the owned root; failed export and flush only warn. OTEL_SERVICE_NAME wins and
    operator identity beats the run id in the redacted resource."""

    class BrokenContext(NonRecordingSpan):
        def get_span_context(self) -> SpanContext:
            raise RuntimeError("owned context unavailable")

    rejected: list[ReadableSpan] = []

    class RejectingExporter(InMemorySpanExporter):
        def export(self, spans: Sequence[ReadableSpan]) -> SpanExportResult:
            rejected.extend(spans)
            return SpanExportResult.FAILURE

    def fail_flush(_provider: TracerProvider, **_kwargs: object) -> bool:
        raise RuntimeError("processor unavailable")

    monkeypatch.setenv("OTEL_SERVICE_NAME", "operator-service")
    monkeypatch.setenv("OTEL_RESOURCE_ATTRIBUTES", "service.name=should-lose,deployment.api_key=opaque-resource-key,"
                       "service.instance.id=operator-instance")
    registry: dict[str, TraceExporterFactory] = {"rejecting": lambda _: RejectingExporter()}
    ambient = NonRecordingSpan(SpanContext(123, 456, is_remote=False, trace_flags=TraceFlags(TraceFlags.SAMPLED)))
    with trace.use_span(ambient):
        async with trace_run(resolve_observability_config(destinations=("rejecting",)), registry,
                             flow="review") as run:
            with step_scope("review"):
                pass
            owned, session = current_run_trace_id(), current_session()
            assert owned is not None
            assert int(owned, 16) not in (0, 123)
            assert session is not None
            for unavailable in (NonRecordingSpan(SpanContext(0, 0, is_remote=False)),
                                BrokenContext(SpanContext(0, 0, is_remote=False))):
                with monkeypatch.context() as patch:
                    patch.setattr(session, "root_scope", SimpleNamespace(span=unavailable))
                    assert current_run_trace_id() is None
            monkeypatch.setattr(TracerProvider, "force_flush", fail_flush)  # Cleanup flushes after the body.
            run.finish(0)
    assert current_run_trace_id() is None
    assert "Trace export failed; review execution continues" in caplog.text
    # Exhausted delivery is reported with counts, never mistaken for delivered evidence.
    assert ("Remote trace delivery to rejecting is incomplete: 0 of 2 spans dropped before export, 2 failed"
            in caplog.text)
    assert session.delivery == [{"destination": "rejecting", "ended": 2, "dropped": 0, "failed": 2}]
    assert "Trace processor flush failed" in caplog.text
    assert dict(rejected[0].resource.attributes).items() >= {
        "service.name": "operator-service", "telemetry.sdk.name": "opentelemetry",
        "service.instance.id": "operator-instance", "deployment.api_key": "[REDACTED_CREDENTIAL]"}.items()


@pytest.mark.anyio
async def test_caller_trace_id_seeds_owned_root_and_isolates_nested_runs() -> None:
    """A caller trace ID seeds only the owned root; ambient context and nested runs stay isolated."""
    outer_trace = "0123456789abcdef0123456789abcdef"
    inner_trace = "fedcba9876543210fedcba9876543210"
    outer_exporter, outer_registry = _memory()
    inner_exporter, inner_registry = _memory()
    ambient = NonRecordingSpan(SpanContext(123, 456, is_remote=False, trace_flags=TraceFlags(TraceFlags.SAMPLED)))
    with trace.use_span(ambient):
        async with trace_run(ObservabilityConfig(destinations=("memory",)), outer_registry, flow="review",
                             telemetry=RunTelemetryIdentity(trace_id=outer_trace)) as outer:
            assert current_run_trace_id() == outer_trace
            assert outer.span is not None
            assert outer.span.get_span_context().trace_id == int(outer_trace, 16)
            with step_scope("outer-child") as child:
                child.finish()
                assert child.span is not None
                assert child.span.get_span_context().trace_id == int(outer_trace, 16)
            async with trace_run(ObservabilityConfig(destinations=("memory",)), inner_registry, flow="review",
                                 telemetry=RunTelemetryIdentity(trace_id=inner_trace)):
                assert current_run_trace_id() == inner_trace
                with step_scope("inner-child") as inner_child:
                    inner_child.finish()
                    assert inner_child.span is not None
                    assert inner_child.span.get_span_context().trace_id == int(inner_trace, 16)
            assert current_run_trace_id() == outer_trace
    [outer_root] = [span for span in outer_exporter.get_finished_spans() if span.name == "daydream.run"]
    [inner_root] = [span for span in inner_exporter.get_finished_spans() if span.name == "daydream.run"]
    assert outer_root.parent is None
    assert inner_root.parent is None
    assert outer_root.context is not None
    assert outer_root.context.trace_id == int(outer_trace, 16)
    assert inner_root.context is not None
    assert inner_root.context.trace_id == int(inner_trace, 16)
    assert outer_root.context.trace_id != inner_root.context.trace_id
    assert {span.context.trace_id for span in outer_exporter.get_finished_spans()} == {int(outer_trace, 16)}
    assert {span.context.trace_id for span in inner_exporter.get_finished_spans()} == {int(inner_trace, 16)}


@pytest.mark.anyio
async def test_zero_export_run_isolates_ambient_span_from_evidence_trace_identity(tmp_path: Path) -> None:
    """Explicit off isolates OTel context so evidence stamps use supplied identity, never ambient or outer spans."""
    supplied = "0123456789abcdef0123456789abcdef"
    ambient = NonRecordingSpan(SpanContext(123, 456, is_remote=False, trace_flags=TraceFlags(TraceFlags.SAMPLED)))
    exporters: list[str] = []

    def factory(config: ObservabilityConfig) -> SpanExporter:
        del config
        exporters.append("built")
        return InMemorySpanExporter()

    registry: dict[str, TraceExporterFactory] = {"memory": factory}
    with trace.use_span(ambient):
        async with trace_run(ObservabilityConfig(destinations=()), registry, flow="review",
                             telemetry=RunTelemetryIdentity(trace_id=supplied)):
            assert current_session() is None
            assert not trace.get_current_span().get_span_context().is_valid
            supplied_recorder = make_recorder(tmp_path / "supplied", identity={"trace_id": supplied})
            async with supplied_recorder:
                pass
        async with trace_run(ObservabilityConfig(destinations=()), registry, flow="review"):
            absent_recorder = make_recorder(tmp_path / "absent")
            async with absent_recorder:
                pass
        assert trace.get_current_span().get_span_context().trace_id == 123
        outer_exporter = InMemorySpanExporter()
        async with trace_run(ObservabilityConfig(destinations=("memory",)),
                             {"memory": lambda _config: outer_exporter}, flow="review",
                             telemetry=RunTelemetryIdentity(trace_id="f" * 32)):
            async with trace_run(ObservabilityConfig(destinations=()), registry, flow="review",
                                 telemetry=RunTelemetryIdentity(trace_id=supplied)):
                nested_recorder = make_recorder(tmp_path / "nested", identity={"trace_id": supplied})
                async with nested_recorder:
                    pass
            assert current_run_trace_id() == "f" * 32
            assert trace.get_current_span().get_span_context().trace_id == int("f" * 32, 16)
    assert exporters == []
    assert {record.trace_id for record in read_journal(supplied_recorder.path.read_bytes()).records} == {supplied}
    assert {record.trace_id for record in read_journal(absent_recorder.path.read_bytes()).records} == {None}
    assert {record.trace_id for record in read_journal(nested_recorder.path.read_bytes()).records} == {supplied}


@pytest.mark.anyio
async def test_explicit_traceparent_attaches_remote_parent_on_fresh_context() -> None:
    """A caller traceparent is the root's remote parent, never the ambient or enclosing span."""
    trace_hex = "0123456789abcdef0123456789abcdef"
    parent_hex = "0011223344556677"
    inner_trace = "fedcba9876543210fedcba9876543210"
    inner_parent = "8899aabbccddeeff"
    outer_exporter, outer_registry = _memory()
    inner_exporter, inner_registry = _memory()
    ambient = NonRecordingSpan(SpanContext(123, 456, is_remote=False, trace_flags=TraceFlags(TraceFlags.SAMPLED)))
    with trace.use_span(ambient):
        async with trace_run(
                ObservabilityConfig(destinations=("memory",)), outer_registry, flow="review",
                telemetry=RunTelemetryIdentity(traceparent=f"00-{trace_hex}-{parent_hex}-01")):
            assert current_run_trace_id() == trace_hex
            with step_scope("child") as child:
                child.finish()
            async with trace_run(
                    ObservabilityConfig(destinations=("memory",)), inner_registry, flow="review",
                    telemetry=RunTelemetryIdentity(traceparent=f"00-{inner_trace}-{inner_parent}-01")):
                assert current_run_trace_id() == inner_trace
    [root] = [span for span in outer_exporter.get_finished_spans() if span.name == "daydream.run"]
    assert root.context is not None
    assert root.context.trace_id == int(trace_hex, 16)
    assert root.parent == SpanContext(trace_id=int(trace_hex, 16), span_id=int(parent_hex, 16), is_remote=True,
                                      trace_flags=TraceFlags(1))
    assert root.parent is not None
    assert root.parent.is_remote
    assert {span.context.trace_id for span in outer_exporter.get_finished_spans()} == {int(trace_hex, 16)}
    [inner_root] = [span for span in inner_exporter.get_finished_spans() if span.name == "daydream.run"]
    assert inner_root.context is not None
    assert inner_root.context.trace_id == int(inner_trace, 16)
    assert inner_root.parent == SpanContext(trace_id=int(inner_trace, 16), span_id=int(inner_parent, 16),
                                            is_remote=True, trace_flags=TraceFlags(1))
    assert {span.context.trace_id for span in inner_exporter.get_finished_spans()} == {int(inner_trace, 16)}


@pytest.mark.anyio
async def test_unsampled_traceparent_keeps_trace_identity_without_recording_spans() -> None:
    """An accepted flags=00 remote parent is dropped by the default ParentBased sampler without losing its trace ID."""
    trace_hex = "0123456789abcdef0123456789abcdef"
    parent_hex = "0011223344556677"
    exporter, registry = _memory()
    async with trace_run(
            ObservabilityConfig(destinations=("memory",)), registry, flow="review",
            telemetry=RunTelemetryIdentity(traceparent=f"00-{trace_hex}-{parent_hex}-00")) as root:
        session = current_session()
        assert session is not None
        remote_parent = SpanContext(trace_id=int(trace_hex, 16), span_id=int(parent_hex, 16), is_remote=True,
                                    trace_flags=TraceFlags(0))
        assert session.root_parent == remote_parent
        assert trace.get_current_span(session.root_context()).get_span_context() == remote_parent
        assert current_run_trace_id() == trace_hex
        assert root.span is not None
        root_context = root.span.get_span_context()
        assert (root_context.trace_id, root_context.trace_flags) == (int(trace_hex, 16), TraceFlags(0))
        assert not root.span.is_recording()
        with step_scope("unsampled-child") as child:
            child.finish()
            assert child.span is not None
            child_context = child.span.get_span_context()
            assert (child_context.trace_id, child_context.trace_flags) == (int(trace_hex, 16), TraceFlags(0))
            assert not child.span.is_recording()
        root.finish()
    assert exporter.get_finished_spans() == ()
    assert session.delivery == [{"destination": "memory", "ended": 0, "dropped": 0, "failed": 0}]


def test_traceparent_validation_rejects_invalid_and_conflicting_identities() -> None:
    trace_hex = "0123456789abcdef0123456789abcdef"
    parent_hex = "0011223344556677"
    assert RunTelemetryIdentity(trace_id=trace_hex.upper(),
                                traceparent=f"00-{trace_hex}-{parent_hex}-ff").trace_id == trace_hex
    for value in (f"ff-{trace_hex}-{parent_hex}-01", f"01-{trace_hex}-{parent_hex}-01",
                  f"00-{trace_hex}-{parent_hex}", f"00-{trace_hex.upper()}-{parent_hex}-01",
                  f"00-{'0' * 32}-{parent_hex}-01", f"00-{trace_hex}-{'0' * 16}-01",
                  f"00-{trace_hex}-{parent_hex}-0", f"00-{trace_hex}-{parent_hex}-01-extra", ""):
        with pytest.raises(ValueError):  # noqa: PT011 - each row names its own invalid traceparent
            RunTelemetryIdentity(traceparent=value)
    with pytest.raises(ValueError, match="traceparent trace ID"):
        RunTelemetryIdentity(trace_id="f" * 32, traceparent=f"00-{trace_hex}-{parent_hex}-01")


@pytest.mark.anyio
async def test_attempt_span_propagates_generation_metadata() -> None:
    exporter, registry = _memory()
    async with trace_run(ObservabilityConfig(destinations=("memory",)), registry, flow="review"):
        with agent_scope("review", backend="scripted"):
            async with attempt_scope(1) as sink, accumulate(None, DaydreamPhase.REVIEW, sink) as attempt:
                attempt.observe(RequestEvent("prompt", RequestControls(backend="scripted")))
                attempt.observe(TextEvent("answer"))
                attempt.observe(TurnEndEvent("msg-1", duration_ms=12.5, generation={
                    "ttft_ns": 125, "upstream_provider": "Fireworks", "response_status": 200,
                    "duration_ns": 12_500_000}))
                attempt.observe(ResultEvent("answer", None))
            async with attempt_scope(2) as sink, accumulate(None, DaydreamPhase.REVIEW, sink) as attempt:
                attempt.observe(TurnEndEvent("msg-2", generation={"ttft_ns": 7}))
            async with attempt_scope(3) as sink, accumulate(None, DaydreamPhase.REVIEW, sink) as attempt:
                attempt.observe(TurnEndEvent("msg-3", generation={
                    "ttft_ns": 9, "upstream_provider": "ProviderX", "response_status": 503}))
    first, second, turn_less = [dict(span.attributes or {}) for span in _kind(exporter, "attempt")]
    assert (first["daydream.ttft_ns"], first["daydream.upstream_provider"], first["daydream.response_status"]) == (
        125, "Fireworks", 200)
    assert second["daydream.ttft_ns"] == 7
    assert not {"daydream.upstream_provider", "daydream.response_status"} & set(second)
    assert (turn_less["daydream.ttft_ns"], turn_less["daydream.upstream_provider"],
            turn_less["daydream.response_status"]) == (9, "ProviderX", 503)


@pytest.mark.anyio
async def test_attempt_span_authoritatively_uses_latest_valid_generation_metadata() -> None:
    exporter, registry = _memory()
    huge = 10**400
    async with trace_run(ObservabilityConfig(destinations=("memory",)), registry, flow="review"):
        with agent_scope("review", backend="scripted"):
            async with attempt_scope(1) as sink, accumulate(None, DaydreamPhase.REVIEW, sink) as attempt:
                attempt.observe(TextEvent("answer"))
                attempt.observe(TurnEndEvent("msg-1", generation={
                    "ttft_ns": 100, "upstream_provider": "Old", "response_status": 200}))
                # A later TurnEnd without an open turn updates accumulated TTFT but mints no step.
                attempt.observe(TurnEndEvent("msg-2", generation={"ttft_ns": 250}))
            async with attempt_scope(2) as sink, accumulate(None, DaydreamPhase.REVIEW, sink) as attempt:
                attempt.observe(TextEvent("answer"))
                attempt.observe(TurnEndEvent("msg-3", generation={"ttft_ns": 125.0, "response_status": 503}))
            async with attempt_scope(3) as sink, accumulate(None, DaydreamPhase.REVIEW, sink) as attempt:
                attempt.observe(TextEvent("answer"))
                attempt.observe(TurnEndEvent("msg-4", generation={"ttft_ns": huge, "response_status": 600}))
            async with attempt_scope(4) as sink, accumulate(None, DaydreamPhase.REVIEW, sink) as attempt:
                attempt.observe(TextEvent("answer"))
                attempt.observe(TurnEndEvent("msg-5", generation={"ttft_ns": 0, "response_status": 99}))
    stale, floating, bounded, low = [dict(span.attributes or {}) for span in _kind(exporter, "attempt")]
    assert (stale["daydream.ttft_ns"], stale["daydream.upstream_provider"], stale["daydream.response_status"]) == (
        250, "Old", 200)
    assert (floating["daydream.ttft_ns"], floating["daydream.response_status"]) == (125, 503)
    assert not {"daydream.ttft_ns", "daydream.response_status"} & set(bounded)
    assert (low["daydream.ttft_ns"], "daydream.response_status" not in low) == (0, True)


@pytest.mark.anyio
async def test_attempt_span_rejects_redacted_generation_provider_identity() -> None:
    """A redacted generation provider becomes an unsafe marker, never an exported fake provider label."""
    exporter, registry = _memory()
    async with trace_run(ObservabilityConfig(destinations=("memory",)), registry, flow="review"):
        with agent_scope("review", backend="scripted"):
            async with attempt_scope(1) as sink, accumulate(None, DaydreamPhase.REVIEW, sink) as attempt:
                attempt.observe(TextEvent("answer"))
                attempt.observe(TurnEndEvent("msg-1", generation={"upstream_provider": "sk-secret123456"}))
                assert attempt.generation["upstream_provider"] == "[REDACTED_API_KEY]"
    [span] = _kind(exporter, "attempt")
    attrs = dict(span.attributes or {})
    assert "daydream.upstream_provider" not in attrs
    assert "sk-secret123456" not in str(attrs)
    assert [dict(event.attributes or {}) for event in span.events
            if event.name == "daydream.backend_diagnostic"] == [
        {"daydream.backend_diagnostic.code": "config_list_member_unsafe"}]
    for marker in ("[REDACTED_CREDENTIAL]", "[REDACTED_API_KEY]", "[withheld: 3 characters, sha256 abc]",
                   "[REDACTION_FAILED]", "<redacted>"):
        assert admit_observed_identity_list(["Fireworks", marker], max_chars=128) == (
            None, "config_list_member_unsafe"), marker
    assert admit_observed_identity_list(["Fireworks", "Nous"], max_chars=128) == (("Fireworks", "Nous"), None)
