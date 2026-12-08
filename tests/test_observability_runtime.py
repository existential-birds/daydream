"""Owned tracing lifecycle and event reconciliation through real SDK spans."""

import json
import logging
import threading
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any, cast

import anyio
import pytest
from opentelemetry import trace
from opentelemetry.sdk.trace import ReadableSpan, TracerProvider
from opentelemetry.sdk.trace.export import SpanExportResult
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
    UsageEvent,
)
from daydream.backends.lifecycle import AttemptLifecycle
from daydream.evidence.models import DaydreamPhase
from daydream.evidence.recorder import accumulate
from daydream.observability.config import (
    ObservabilityConfig,
    TraceExporterFactory,
    resolve_observability_config,
)
from daydream.observability.privacy import PrivacyPolicy, diagnostic_scope
from daydream.observability.runtime import current_run_trace_id, current_session
from daydream.observability.spans import agent_scope, attempt_scope, step_scope, trace_run
from tests.harness.backend import ScriptedBackend
from tests.harness.fake_clock import ControlledCancelScopes

if TYPE_CHECKING:
    from collections.abc import Sequence
    from pathlib import Path

    from pydantic import JsonValue


def _memory_tracing() -> tuple[InMemorySpanExporter, dict[str, TraceExporterFactory]]:
    """An in-memory span exporter named as the active ``memory`` destination."""
    exporter = InMemorySpanExporter()
    return exporter, {"memory": lambda _: exporter}


@pytest.mark.anyio
async def test_attempt_records_scrubbed_diagnostic_events_in_observed_order(monkeypatch: pytest.MonkeyPatch,) -> None:
    secret = "opaque-diagnostic-secret"
    monkeypatch.setenv("DAYDREAM_TEST_TOKEN", secret)
    exporter, registry = _memory_tracing()

    async with trace_run(ObservabilityConfig(destinations=("memory",), capture_content=True), registry, flow="review",
    ):
        with agent_scope("review", backend="codex"):
            async with attempt_scope(1) as sink, accumulate(None, DaydreamPhase.REVIEW, sink) as attempt:
                attempt.observe(DiagnosticEvent(code=f"parser_{secret}", message=f"do not export {secret}",
                        metadata={"api_key": secret, "count": 99},
                    )
                )
                attempt.observe(DiagnosticEvent(
                        code=f"parser_{secret}", message="another message", metadata={"raw": "observable"},
                    )
                )
                attempt.observe(DiagnosticEvent(
                        code="codex_transport_coverage", message="transport detail", metadata={"occurrences": 4},
                    )
                )
                # Unsafe observed identity is withheld from the scalar gen_ai attributes too.
                attempt.observe(ResultEvent(None, None, model_name="/Users/ka/private/model", provider_name="~/p"))

    spans = exporter.get_finished_spans()
    assert sorted(str((span.attributes or {})["daydream.span.kind"]) for span in spans) == ["agent", "attempt", "run"]
    attempt_span = next(span for span in spans if (span.attributes or {}).get("daydream.span.kind") == "attempt")
    assert [(event.name, dict(event.attributes or {})) for event in attempt_span.events] == [
        ("daydream.backend_diagnostic", {"daydream.backend_diagnostic.code": code,
            "daydream.backend_diagnostic.message": message, "daydream.backend_diagnostic.metadata": metadata})
        for code, message, metadata in [
            ("parser_[REDACTED_CREDENTIAL]", "do not export [REDACTED_CREDENTIAL]",
                '{"api_key":"[REDACTED_CREDENTIAL]","count":99}'),
            ("parser_[REDACTED_CREDENTIAL]", "another message", '{"raw":"observable"}'),
            ("codex_transport_coverage", "transport detail", '{"occurrences":4}'),
        ]
    ] + [("daydream.backend_diagnostic", {"daydream.backend_diagnostic.code": "config_list_member_unsafe"})] * 2
    assert not {"gen_ai.response.model", "gen_ai.provider.name", "gen_ai.system"} & set(attempt_span.attributes or {})
    for span in spans:
        assert not any(key.startswith("daydream.backend_diagnostic") for key in (span.attributes or {}))
        assert span is attempt_span or not span.events


def test_diagnostics_scrub_formatted_arguments_and_exception(caplog: pytest.LogCaptureFixture) -> None:
    policy = PrivacyPolicy(environ={"LANGSMITH_API_KEY": "opaque-value"})
    with caplog.at_level(logging.WARNING), diagnostic_scope(policy):
        logging.getLogger("opentelemetry.exporter.test").warning(
            "failed %s", "opaque-value", exc_info=RuntimeError("opaque-value"))
    assert "opaque-value" not in caplog.text
    assert "REDACTED" in caplog.text


@pytest.mark.anyio
async def test_shutdown_deadline_is_total_and_shutdown_once(
    caplog: pytest.LogCaptureFixture, monkeypatch: pytest.MonkeyPatch,
) -> None:
    release = threading.Event()
    cleanup_entered = anyio.Event()
    controlled = ControlledCancelScopes()

    def move_on_after(delay: float | None, *, shield: bool = False) -> anyio.CancelScope:
        scope = controlled.move_on_after(delay, shield=shield)
        cleanup_entered.set()
        return scope

    monkeypatch.setattr(
        "daydream.observability.runtime.anyio",
        SimpleNamespace(move_on_after=move_on_after, to_thread=anyio.to_thread),
    )

    class BlockedExporter(InMemorySpanExporter):
        def __init__(self) -> None:
            super().__init__()
            self.shutdowns = 0
            self.blocked = threading.Event()
            self.shutdown_complete = threading.Event()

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
    returned = anyio.Event()

    async def run() -> None:
        async with trace_run(
            ObservabilityConfig(destinations=("first", "second")), registry, flow="review", cleanup_timeout_s=5.0,
        ):
            pass
        returned.set()

    with anyio.fail_after(10):
        async with anyio.create_task_group() as group:
            group.start_soon(run)
            try:
                await cleanup_entered.wait()
                assert await anyio.to_thread.run_sync(exporters[0].blocked.wait, 10, abandon_on_cancel=True)
                assert controlled.delays == [5.0]
                assert controlled.scopes[0].shield
                controlled.scopes[0].cancel()
                await returned.wait()
                assert not release.is_set()
                assert all(not exporter.shutdown_complete.is_set() for exporter in exporters)
                assert "Remote trace delivery is unknown: cleanup exceeded its deadline" in caplog.text
            finally:
                release.set()
            for exporter in exporters:
                assert await anyio.to_thread.run_sync(exporter.shutdown_complete.wait, 10, abandon_on_cancel=True)
    assert [exporter.shutdowns for exporter in exporters] == [1, 1]


@pytest.mark.anyio
async def test_startup_failure_and_retry_keep_dispatch_facts_failed_billing_and_salvaged_result(tmp_path: Path) -> None:
    class RetryableError(RuntimeError):
        retryable = True

    exporter, registry = _memory_tracing()
    backend = ScriptedBackend(script=[
            [RetryableError("startup")],
            [TextEvent("failed content"), UsageEvent("total", TokenUsage(4, 2), cost_usd=0.05), ResultEvent(None, None),
             RetryableError("retry")],
            [RequestEvent("effective prompt", RequestControls(backend="scripted"), system_prompt="effective system"),
                TextEvent('{"ok":true}'), ResultEvent({"wrong": True}, None),
                UsageEvent("turn", TokenUsage(30, 6, 4), cost_usd=0.2),
                UsageEvent("total", TokenUsage(0), cost_usd=0.3),
            ],
        ], model="requested", retry_attempts=2, retry_base_delay_s=0, retry_max_delay_s=0,
    )
    async with trace_run(ObservabilityConfig(destinations=("memory",)), registry, flow="review"):
        result = await run_agent(backend, tmp_path, "original", phase=DaydreamPhase.REVIEW,
            output_schema={"type": "object", "required": ["ok"]},
            recorded_system_prompt=lambda text: text.replace("effective", "recorded"),
        )
    assert result.output == {"ok": True}
    attempts = [
        span for span in exporter.get_finished_spans() if (span.attributes or {}).get("daydream.span.kind") == "attempt"
    ]
    assert [span.status.status_code for span in attempts] == [StatusCode.ERROR, StatusCode.ERROR, StatusCode.OK]
    startup, first, second = [dict(span.attributes or {}) for span in attempts]
    for attrs in (startup, first, second):
        assert {key: value for key, value in attrs.items() if key.startswith("daydream.host_dispatch.")} == {
            "daydream.host_dispatch.user_utf8_bytes": len(b"original"),
            "daydream.host_dispatch.system_disposition": "unsupported",
        }
    assert not any(key.startswith("gen_ai.usage.") for key in startup)
    assert first["gen_ai.usage.cost"] == 0.05
    assert {key: value for key, value in second.items() if key.startswith("gen_ai.usage.")} == {
        "gen_ai.usage.input_tokens": 30, "gen_ai.usage.output_tokens": 6, "gen_ai.usage.cache_read.input_tokens": 4,
        "gen_ai.usage.cost": 0.3, "gen_ai.usage.total_tokens": 36,
    }
    assert "recorded system" in str(second["gen_ai.input.messages"])
    assert "effective system" not in str(second)
    assert "failed content" not in str(second)
    agent = next(
        span for span in exporter.get_finished_spans() if (span.attributes or {}).get("daydream.span.kind") == "agent"
    )
    assert json.loads(str((agent.attributes or {})["traceloop.entity.output"])) == {"ok": True}

@pytest.mark.anyio
async def test_metadata_policy_omits_all_content_and_exception_strings(tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Metadata mode exports only content-free request controls, usage and diagnostic codes."""
    monkeypatch.setenv("LANGSMITH_API_KEY", "opaque-secret")
    exporter, registry = _memory_tracing()
    backend = ScriptedBackend(script=[[
                RequestEvent("PRIVATE PROMPT", RequestControls(backend="pi", read_only=True),
                             system_prompt="PRIVATE SYSTEM"),
                TextEvent("PRIVATE TEXT"),
                DiagnosticEvent("parser_gap", "PRIVATE DIAGNOSTIC", {"raw": "PRIVATE METADATA"}),
                ThinkingEvent("PRIVATE REASON"), ToolStartEvent("tool", "Read", {"arg": "PRIVATE INPUT"}),
                ToolResultEvent("tool", "PRIVATE OUTPUT", is_error=True),
                UsageEvent("total", TokenUsage(2, 3), cost_usd=0.1),
                ResultEvent({"verdict": "PRIVATE STRUCTURED"}, None), RuntimeError("PRIVATE ERROR opaque-secret"),
            ]
        ]
    )
    with pytest.raises(RuntimeError, match="PRIVATE ERROR"):
        async with trace_run(
            ObservabilityConfig(destinations=("memory",), capture_content=False, service_name="service opaque-secret"),
            registry, flow="review",
        ):
            await run_agent(backend, tmp_path, "PRIVATE ORIGINAL", phase=DaydreamPhase.REVIEW)
    for span in exporter.get_finished_spans():
        encoded = (str(span.attributes) + str([event.attributes for event in span.events])
                   + str(span.resource.attributes) + str(span.status.description))
        assert "PRIVATE" not in encoded
        assert "opaque-secret" not in encoded
        assert not any(key.startswith(("traceloop.entity.input", "traceloop.entity.output", "gen_ai.input.messages",
                    "gen_ai.output.messages", "daydream.error.message",
                )
            )
            for key in span.attributes or {}
        )
    attempt = next(
        span for span in exporter.get_finished_spans() if (span.attributes or {}).get("daydream.span.kind") == "attempt"
    )
    assert (attempt.attributes or {})["gen_ai.usage.output_tokens"] == 3
    assert {key: value for key, value in (attempt.attributes or {}).items()
            if key.startswith("daydream.request.config.")} == {"daydream.request.config.read_only": True}
    events = [dict(event.attributes or {}) for event in attempt.events if event.name == "daydream.backend_diagnostic"]
    assert events == [{"daydream.backend_diagnostic.code": "parser_gap"}]
    assert attempt.status.description == "error"
    assert attempt.events[-1].name == "exception"
    assert (attempt.events[-1].attributes or {})["exception.type"] == "RuntimeError"
    assert "exception.message" not in (attempt.events[-1].attributes or {})

@pytest.mark.anyio
async def test_hydration_ignores_ambient_length_limit_and_serialization_is_fail_closed(monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("OTEL_SPAN_ATTRIBUTE_VALUE_LENGTH_LIMIT", "2")
    exporter, registry = _memory_tracing()
    text = "long source and result " * 1000
    async with (trace_run(ObservabilityConfig(destinations=("memory",)), registry, flow="review"),
                attempt_scope(1) as sink, accumulate(None, DaydreamPhase.REVIEW, sink) as observer):
        observer.observe(RequestEvent(text, RequestControls(backend="scripted")))
        # Streamed deltas join one assistant text part, so the whole output survives hydration.
        observer.observe(TextEvent(text[:7]))
        observer.observe(TextEvent(text[7:]))
        observer.observe(ResultEvent(cast("JsonValue", object()), None))
    attempt = next(
        span for span in exporter.get_finished_spans() if (span.attributes or {}).get("daydream.span.kind") == "attempt"
    )
    attrs = dict(attempt.attributes or {})
    assert text in str(attrs["gen_ai.input.messages"])
    assert text in str(attrs["gen_ai.output.messages"])
    assert json.loads(str(attrs["traceloop.entity.output"])) == "[UNSERIALIZABLE]"


def _resource_of(span: ReadableSpan) -> dict[str, Any]:
    return dict(span.resource.attributes)


@pytest.mark.anyio
async def test_invalid_operator_resource_rejects_entire_variable(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    for raw in ('key=%FF', 'not-a-pair', 'ke%Gy=value', 'dup.key=a%2Bone,dup.k%65y=two', 'bad\x01key=value'):
        caplog.clear()
        monkeypatch.setenv("OTEL_RESOURCE_ATTRIBUTES", f"valid.sibling=discard-me,{raw}")
        exporter, registry = _memory_tracing()
        async with trace_run(ObservabilityConfig(destinations=("memory",)), registry, flow="review") as run:
            run.finish(0)
        resource = _resource_of(exporter.get_finished_spans()[0])
        assert resource["service.name"] == "daydream"
        assert resource["telemetry.sdk.name"] == "opentelemetry"
        assert "service.instance.id" in resource
        assert "valid.sibling" not in resource
        assert "dup.key" not in resource
        assert "OTEL_RESOURCE_ATTRIBUTES" in caplog.text
        assert "ignored" in caplog.text.lower()
        for span in exporter.get_finished_spans():
            assert raw not in str(span.resource.attributes)

@pytest.mark.anyio
async def test_otel_service_name_overrides_service_name_resource(monkeypatch: pytest.MonkeyPatch,) -> None:
    monkeypatch.setenv("OTEL_SERVICE_NAME", "operator-service")
    monkeypatch.setenv("OTEL_RESOURCE_ATTRIBUTES", "service.name=should-lose,deployment.api_key=opaque-resource-key,"
                       "service.instance.id=operator-instance")
    exporter, registry = _memory_tracing()
    config = resolve_observability_config(destinations=("memory",))
    async with trace_run(config, registry, flow="review") as run:
        run.finish(0)
    resource = _resource_of(exporter.get_finished_spans()[0])
    assert resource["service.name"] == "operator-service"
    assert resource["telemetry.sdk.name"] == "opentelemetry"
    assert resource["service.instance.id"] == "operator-instance"  # Operator identity wins over the run id.
    assert resource["deployment.api_key"] == "[REDACTED_CREDENTIAL]"


@pytest.mark.anyio
async def test_run_trace_identity_and_delivery_failures_never_block_the_run(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture,
) -> None:
    """Capture identifies only the owned root; failed export and flush only warn."""

    class BrokenContext(NonRecordingSpan):
        def get_span_context(self) -> SpanContext:
            raise RuntimeError("owned context unavailable")

    class RejectingExporter(InMemorySpanExporter):
        def export(self, _spans: Sequence[ReadableSpan]) -> SpanExportResult:
            return SpanExportResult.FAILURE

    registry: dict[str, TraceExporterFactory] = {"rejecting": lambda _: RejectingExporter()}
    ambient = NonRecordingSpan(SpanContext(123, 456, is_remote=False, trace_flags=TraceFlags(TraceFlags.SAMPLED)))
    with trace.use_span(ambient):
        async with trace_run(ObservabilityConfig(destinations=("rejecting",)), registry, flow="review") as run:
            with step_scope("review"):
                pass
            owned = current_run_trace_id()
            assert owned is not None
            assert int(owned, 16) not in (0, 123)
            session = current_session()
            assert session is not None
            for unavailable in (NonRecordingSpan(SpanContext(0, 0, is_remote=False)),
                                BrokenContext(SpanContext(0, 0, is_remote=False))):
                with monkeypatch.context() as patch:
                    patch.setattr(session, "root_scope", SimpleNamespace(span=unavailable))
                    assert current_run_trace_id() is None
            def fail_flush(_provider: TracerProvider, **_kwargs: object) -> bool:
                raise RuntimeError("processor unavailable")
            monkeypatch.setattr(TracerProvider, "force_flush", fail_flush)  # Cleanup flushes after the body.
            run.finish(0)
    assert current_run_trace_id() is None
    assert "Trace export failed; review execution continues" in caplog.text
    # Exhausted delivery is reported with counts, never mistaken for delivered evidence.
    assert ("Remote trace delivery to rejecting is incomplete: 0 of 2 spans dropped before export, 2 failed"
            in caplog.text)
    assert session.delivery == [{"destination": "rejecting", "ended": 2, "dropped": 0, "failed": 2}]
    assert "Trace processor flush failed" in caplog.text


async def test_codex_lifecycle_export_retains_exit_without_creating_usage() -> None:
    returncode = -9
    exporter, registry = _memory_tracing()
    snapshot = AttemptLifecycle(attempt=1, backend="codex", elapsed_s=0.3, lines=4, terminal_s=0.0,
                                returncode=returncode, expired="terminal_drain")
    async with trace_run(
        ObservabilityConfig(destinations=("memory",), capture_content=False), registry, flow="review",
    ):
        with agent_scope("review", backend="codex"):
            async with attempt_scope(1) as sink, accumulate(None, DaydreamPhase.REVIEW, sink) as attempt:
                attempt.record_backend_lifecycle(snapshot)
                attempt.abort("backend_error")
    span = next(span for span in exporter.get_finished_spans()
                if (span.attributes or {}).get("daydream.span.kind") == "attempt")
    attrs = dict(span.attributes or {})
    assert attrs["daydream.backend_lifecycle.returncode"] == returncode
    assert attrs["daydream.backend_lifecycle.terminal_s"] == 0.0
    assert attrs["daydream.backend_lifecycle.expired"] == "terminal_drain"
    assert attrs["daydream.backend_lifecycle.lines"] == 4
    assert "daydream.backend_lifecycle.last_progress_s" not in attrs
    assert not any(key.startswith("gen_ai.usage.") for key in attrs)
