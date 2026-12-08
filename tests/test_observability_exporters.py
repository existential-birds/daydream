"""Destination factories tested against the real OTLP encoder and loopback HTTP transport."""

from __future__ import annotations

from typing import Any

import pytest
from opentelemetry import trace as trace_api
from opentelemetry.sdk.resources import Resource
from opentelemetry.sdk.trace import ReadableSpan
from opentelemetry.sdk.trace.export import SpanExportResult

from daydream.observability.config import ObservabilityConfig, ObservabilityError
from daydream.observability.exporters import honeyhive_exporter, langsmith_exporter, otlp_exporter
from daydream.observability.privacy import PrivacyPolicy, diagnostic_scope
from tests.harness.otlp import otlp_collector


def _emit_spans() -> list[ReadableSpan]:
    """One attributable attempt span for direct exporter.export() calls."""
    return [ReadableSpan("attempt", resource=Resource({"service.name": "daydream-test"}),
            attributes={"daydream.span.kind": "attempt",
                "gen_ai.usage.input_tokens": 100,
            },
            context=trace_api.SpanContext(
                trace_id=0x11111111111111111111111111111111, span_id=0x2222222222222222, is_remote=False
            ),
        )
    ]


def test_setup_errors_are_actionable_and_do_not_echo_credentials(monkeypatch: pytest.MonkeyPatch) -> None:
    cases: list[tuple[Any, dict[str, str]]] = [
        (honeyhive_exporter, {}), (honeyhive_exporter, {"HH_API_KEY": "opaque-secret"}),
        (langsmith_exporter, {"LANGSMITH_API_KEY": "opaque-secret", "LANGSMITH_ENDPOINT": "https://host?opaque-secret"}),
        (langsmith_exporter, {"LANGSMITH_API_KEY": "opaque-secret\nforged: header"}),
        (otlp_exporter, {"OTEL_EXPORTER_OTLP_PROTOCOL": "unsupported-opaque-secret"}),
        (otlp_exporter, {"OTEL_EXPORTER_OTLP_PROTOCOL": "grpc"}),
        (otlp_exporter, {"OTEL_EXPORTER_OTLP_TIMEOUT": "0"}),
        (otlp_exporter, {"OTEL_EXPORTER_OTLP_ENDPOINT": "https://user:opaque-secret@host"}),
    ]
    for factory, env in cases:
        with monkeypatch.context() as patch:
            for key, value in env.items():
                patch.setenv(key, value)
            with pytest.raises(ObservabilityError) as exc:
                factory(ObservabilityConfig())
        assert "opaque-secret" not in str(exc.value)
        assert str(exc.value)


def test_presets_do_not_forward_redirected_payloads_or_credentials(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture,
) -> None:
    with otlp_collector() as second:
        with otlp_collector(status=302, response_headers={"Location": second.base_url + "/stolen"}) as first:
            monkeypatch.setenv("LANGSMITH_ENDPOINT", first.base_url)
            monkeypatch.setenv("LANGSMITH_API_KEY", "opaque-key")
            monkeypatch.setenv("LANGSMITH_WORKSPACE_ID", "workspace-7")
            monkeypatch.setenv("HH_API_URL", first.base_url)
            monkeypatch.setenv("HH_API_KEY", "opaque-key")
            factory = langsmith_exporter
            exporter = factory(ObservabilityConfig())
            with diagnostic_scope(PrivacyPolicy()):
                assert exporter.export(_emit_spans()) != SpanExportResult.SUCCESS
                exporter.shutdown()
            assert len(first.requests) == 1
            assert second.requests == []
            assert first.requests[0]["headers"]["x-tenant-id"] == "workspace-7"
            assert "redirected" in caplog.text


def test_malformed_otlp_headers_never_log_credential_fragments(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture,
) -> None:
    monkeypatch.setenv("OTEL_EXPORTER_OTLP_HEADERS", "x-valid=normal,opaque-broken-credential")
    with pytest.raises(ObservabilityError):
        otlp_exporter(ObservabilityConfig())
    assert "opaque-broken-credential" not in caplog.text
