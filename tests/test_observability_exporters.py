"""Destination factories tested against the real OTLP encoder and loopback HTTP transport."""

from __future__ import annotations

from typing import TYPE_CHECKING

import pytest
from opentelemetry import trace as trace_api
from opentelemetry.sdk.resources import Resource
from opentelemetry.sdk.trace import ReadableSpan
from opentelemetry.sdk.trace.export import SpanExportResult

from daydream.observability.config import ObservabilityConfig, ObservabilityError
from daydream.observability.exporters import honeyhive_exporter, langsmith_exporter, otlp_exporter
from daydream.observability.runtime import PrivacyPolicy, diagnostic_scope
from tests.harness.otlp import ScriptedResponse, otlp_collector

if TYPE_CHECKING:
    from collections.abc import Callable


@pytest.mark.parametrize(("factory", "env"), [
    (honeyhive_exporter, {}), (honeyhive_exporter, {"HH_API_KEY": "opaque-secret"}),
    (langsmith_exporter, {"LANGSMITH_API_KEY": "opaque-secret", "LANGSMITH_ENDPOINT": "https://host?opaque-secret"}),
    (langsmith_exporter, {"LANGSMITH_API_KEY": "opaque-secret\nforged: header"}),
    (otlp_exporter, {"OTEL_EXPORTER_OTLP_PROTOCOL": "unsupported-opaque-secret"}),
    (otlp_exporter, {"OTEL_EXPORTER_OTLP_PROTOCOL": "grpc"}),
    (otlp_exporter, {"OTEL_EXPORTER_OTLP_TIMEOUT": "0"}),
    (otlp_exporter, {"OTEL_EXPORTER_OTLP_ENDPOINT": "https://user:opaque-secret@host"}),
    (otlp_exporter, {"OTEL_EXPORTER_OTLP_HEADERS": "x-valid=normal,opaque-secret-broken-credential"}),
])
def test_setup_errors_are_actionable_and_do_not_echo_credentials(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture,
    factory: Callable[[ObservabilityConfig], object], env: dict[str, str],
) -> None:
    for key, value in env.items():
        monkeypatch.setenv(key, value)
    with pytest.raises(ObservabilityError) as exc:
        factory(ObservabilityConfig())
    assert str(exc.value)
    assert "opaque-secret" not in str(exc.value) + caplog.text


def test_presets_do_not_forward_redirected_payloads_or_credentials(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture,
) -> None:
    span = ReadableSpan("attempt", resource=Resource({"service.name": "daydream-test"}),
                        attributes={"daydream.span.kind": "attempt", "gen_ai.usage.input_tokens": 100},
                        context=trace_api.SpanContext(trace_id=0x1111, span_id=0x2222, is_remote=False))
    with otlp_collector() as second, otlp_collector(
            ScriptedResponse(302, {"Location": second.base_url + "/stolen"})) as first:
        monkeypatch.setenv("LANGSMITH_ENDPOINT", first.base_url)
        monkeypatch.setenv("LANGSMITH_API_KEY", "opaque-key")
        monkeypatch.setenv("LANGSMITH_WORKSPACE_ID", "workspace-7")
        exporter = langsmith_exporter(ObservabilityConfig())
        with diagnostic_scope(PrivacyPolicy()):
            assert exporter.export([span]) != SpanExportResult.SUCCESS
            exporter.shutdown()
    assert (len(first.requests), second.requests) == (1, [])
    assert first.requests[0]["headers"]["x-tenant-id"] == "workspace-7"
    assert "redirected" in caplog.text
