"""Real HTTP protobuf delivery against scripted loopback collectors.

Exercise acknowledgment, retry, whole-operation deadlines, and outcome accounting;
patch clocks and external failure seams rather than production decisions."""

from __future__ import annotations

from email.utils import formatdate
from types import SimpleNamespace
from typing import TYPE_CHECKING, cast

import httpx
import pytest
from opentelemetry.proto.collector.trace.v1.trace_service_pb2 import (
    ExportTraceServiceRequest,
    ExportTraceServiceResponse,
)
from opentelemetry.sdk.resources import Resource
from opentelemetry.sdk.trace import ReadableSpan
from opentelemetry.sdk.trace.export import SpanExportResult
from opentelemetry.trace import SpanContext

from daydream.observability import exporters
from daydream.observability.config import ObservabilityConfig, ObservabilityError
from daydream.observability.exporters import (
    OtlpHttpExporter,
    otlp_exporter,
)
from tests.harness.fake_clock import FakeClock
from tests.harness.otlp import (
    ScriptedResponse,
    hanging_otlp_stream,
    otlp_collector,
    scripted_otlp_collector,
)

if TYPE_CHECKING:
    from collections.abc import Iterator


def _spans(count: int = 1) -> list[ReadableSpan]:
    return [ReadableSpan(name=f"span-{index}",
            context=SpanContext(trace_id=0x11111111111111111111111111111111, span_id=index + 1, is_remote=False),
            resource=Resource({"service.name": "daydream-test"}), attributes={},
        )
        for index in range(count)
    ]


def _generic_http(monkeypatch: pytest.MonkeyPatch, base_url: str, **extra: str) -> None:
    monkeypatch.setenv("OTEL_EXPORTER_OTLP_TRACES_ENDPOINT", base_url + "/v1/traces")
    for key, value in extra.items():
        monkeypatch.setenv(key, value)


def _partial_response(rejected: int) -> ScriptedResponse:
    response = ExportTraceServiceResponse()
    response.partial_success.rejected_spans = rejected
    return ScriptedResponse(body=response.SerializeToString())


# ------------------------------------------------------------------ HTTP acknowledgment matrix

def test_http_connection_refusal_is_sanitized_unverified_delivery(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture,
) -> None:
    requests: list[httpx.Request] = []

    def refuse(_transport: httpx.HTTPTransport, request: httpx.Request) -> httpx.Response:
        requests.append(request)
        raise httpx.ConnectError("opaque-transport-secret", request=request)

    monkeypatch.setenv("NO_PROXY", "*")
    monkeypatch.setattr(httpx.HTTPTransport, "handle_request", refuse)
    _generic_http(monkeypatch, "http://127.0.0.1:9",
                  OTEL_EXPORTER_OTLP_TRACES_HEADERS="x-private=opaque-transport-secret")
    exporter = cast("OtlpHttpExporter", otlp_exporter(ObservabilityConfig()))
    try:
        assert exporter.export(_spans()) == SpanExportResult.FAILURE
        assert len(requests) == 1
        assert requests[0].headers["x-private"] == "opaque-transport-secret"
        assert requests[0].headers["content-type"] == "application/x-protobuf"
        request = ExportTraceServiceRequest.FromString(requests[0].read())
        assert request.resource_spans[0].scope_spans[0].spans[0].name == "span-0"
        assert exporter.delivery_snapshot() == {
            "delivered": 0, "rejected": 0, "unverified": 1, "warning": False,
            "diagnostics": ["OTLP_CONNECTION_FAILED"],
        }
        assert "opaque-transport-secret" not in caplog.text
    finally:
        exporter.shutdown()

def test_http_success_ack_is_delivered_once(monkeypatch: pytest.MonkeyPatch) -> None:
    """Vendor media-type and partial-zero acknowledgments deliver once and warn."""
    for response, rejected in (
        (ScriptedResponse(headers={"Content-Type": "Application/JSON; charset=utf-8"}, body=b'{"success": true}'),
         None),
        (_partial_response(0), 0),
    ):
        with scripted_otlp_collector([response]) as receiver:
            _generic_http(monkeypatch, receiver.base_url)
            exporter = cast("OtlpHttpExporter", otlp_exporter(ObservabilityConfig()))
            assert exporter.export(_spans()) == SpanExportResult.SUCCESS
            snapshot = exporter.delivery_snapshot()
            assert snapshot["delivered"] == 1
            assert snapshot["unverified"] == 0
            assert snapshot["warning"] is True
            if rejected is not None:
                assert snapshot["rejected"] == rejected
            exporter.shutdown()
            assert len(receiver.requests) == 1


def test_http_terminal_responses_fail_once_without_retry(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture,
) -> None:
    """Malformed, negative-JSON, oversized, positive-rejection, and 408 acknowledgments fail once with no retry."""
    cases = (
        (ScriptedResponse(body=b"\x00opaque-garbage-body\x01"), 1, 1, 0),
        (ScriptedResponse(headers={"Content-Type": "application/json"}, body=b'{"ok": false}'), 1, 1, 0),
        (ScriptedResponse(body=b"\n\x02\x08\x03" + b"x" * (4 * 1024 * 1024)), 1, 1, 0),
        (_partial_response(3), 5, 0, 3),
        (ScriptedResponse(status=408), 1, 1, 0),
    )
    for response, count, unverified, rejected in cases:
        with scripted_otlp_collector([response, ScriptedResponse()]) as receiver:
            _generic_http(monkeypatch, receiver.base_url)
            exporter = cast("OtlpHttpExporter", otlp_exporter(ObservabilityConfig()))
            assert exporter.export(_spans(count=count)) == SpanExportResult.FAILURE
            exporter.shutdown()
            assert len(receiver.requests) == 1
            snapshot = exporter.delivery_snapshot()
            assert (snapshot["delivered"], snapshot["unverified"], snapshot["rejected"]) == (0, unverified, rejected)
    assert "opaque-garbage" not in caplog.text


def _patch_otlp_clock(monkeypatch: pytest.MonkeyPatch, *,
                      epoch: float = 1_700_000_000.0) -> tuple[FakeClock, list[float]]:
    fake = FakeClock(monotonic_value=100.0)
    slept: list[float] = []

    def virtual_sleep(delay: float) -> None:
        slept.append(delay)
        fake.advance(delay)

    monkeypatch.setattr(exporters, "time", SimpleNamespace(monotonic=fake.monotonic, time=lambda: epoch,
                                                           sleep=virtual_sleep))
    return fake, slept


def test_http_retry_after_seconds_and_http_date(monkeypatch: pytest.MonkeyPatch) -> None:
    """One owned retry loop preserves the batch through every admitted response class."""
    fixed_epoch = 1_700_000_000.0
    _fake, slept = _patch_otlp_clock(monkeypatch, epoch=fixed_epoch)
    responses = [ScriptedResponse(status=429, headers={"Retry-After": "0"}), ScriptedResponse(status=502),
        ScriptedResponse(status=503, headers={"Retry-After": formatdate(fixed_epoch, usegmt=True)}),
        ScriptedResponse(status=504), ScriptedResponse()]
    with scripted_otlp_collector(responses) as receiver:
        _generic_http(monkeypatch, receiver.base_url, OTEL_EXPORTER_OTLP_TRACES_TIMEOUT="5")
        exporter = cast("OtlpHttpExporter", otlp_exporter(ObservabilityConfig()))
        assert exporter.export(_spans()) == SpanExportResult.SUCCESS
        assert len(receiver.requests) == 5
        assert slept == [0.05, 0.1, 0.2, 0.4]
        assert all(request["body"] == receiver.requests[0]["body"] for request in receiver.requests)
        snapshot = exporter.delivery_snapshot()
        assert snapshot["delivered"] == 1
        assert snapshot["unverified"] == 0
        exporter.shutdown()

def test_http_one_deadline_covers_send_read_backoff(monkeypatch: pytest.MonkeyPatch) -> None:
    _fake, slept = _patch_otlp_clock(monkeypatch)
    with scripted_otlp_collector([ScriptedResponse(status=429, headers={"Retry-After": "60"})]) as receiver:
        _generic_http(monkeypatch, receiver.base_url, OTEL_EXPORTER_OTLP_TRACES_TIMEOUT="30")
        exporter = cast("OtlpHttpExporter", otlp_exporter(ObservabilityConfig()))
        assert exporter.export(_spans()) == SpanExportResult.FAILURE
        exporter.shutdown()
        assert len(receiver.requests) == 1
        assert slept == []
        assert exporter.delivery_snapshot()["diagnostics"] == ["OTLP_RETRY_BUDGET_EXHAUSTED"]

def test_http_trickle_overruns_inactivity_timeout_but_respects_whole_deadline(monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The whole-operation deadline stops an unfinished acknowledgment stream and closes the socket."""
    fake, _slept = _patch_otlp_clock(monkeypatch)

    def trickle(_self: httpx.Response, _chunk_size: int | None = None) -> Iterator[bytes]:
        # Endless 1 MiB chunks, each past the whole deadline: only the deadline check stops before the decode bound.
        while True:
            fake.advance(31.0)
            yield b"x" * (1 << 20)

    monkeypatch.setattr(httpx.Response, "iter_bytes", trickle)
    with hanging_otlp_stream() as peer:
        _generic_http(monkeypatch, peer.base_url, OTEL_EXPORTER_OTLP_TRACES_TIMEOUT="30")
        exporter = cast("OtlpHttpExporter", otlp_exporter(ObservabilityConfig()))
        result = exporter.export(_spans())
        exporter.shutdown()
        assert result != SpanExportResult.SUCCESS
        assert peer.peer_closed.wait(5)  # the client actually closed the connection
        snapshot = exporter.delivery_snapshot()
        assert snapshot["unverified"] == 1
        assert snapshot["delivered"] == 0
        assert snapshot["diagnostics"] == ["OTLP_DEADLINE_EXCEEDED_AFTER_SEND"]


def test_http_64mib_encode_bound_refuses_to_send(monkeypatch: pytest.MonkeyPatch) -> None:
    assert exporters.MAX_ENCODE_BYTES == 64 * 1024 * 1024
    # Exercise the same refusal against a small bound instead of encoding 64 MiB.
    monkeypatch.setattr(exporters, "MAX_ENCODE_BYTES", 4096)
    with otlp_collector() as receiver:
        _generic_http(monkeypatch, receiver.base_url)
        exporter = cast("OtlpHttpExporter", otlp_exporter(ObservabilityConfig()))
        oversized = [ReadableSpan(name="huge", context=SpanContext(trace_id=1, span_id=1, is_remote=False),
                                  resource=Resource({"service.name": "daydream-test"}),
                                  attributes={"huge": "x" * 8192})]
        assert exporter.export(oversized) == SpanExportResult.FAILURE
        exporter.shutdown()
        assert receiver.requests == []  # refused before any send
        assert exporter.delivery_snapshot()["diagnostics"] == ["OTLP_ENCODE_BOUND_EXCEEDED"]


# ------------------------------------------------------------------ credential-provider rejection

def test_private_credential_provider_rejected_before_any_send(monkeypatch: pytest.MonkeyPatch) -> None:
    with otlp_collector() as receiver:
        _generic_http(monkeypatch, receiver.base_url)
        monkeypatch.setenv(
            "_OTEL_PYTHON_EXPORTER_OTLP_HTTP_CREDENTIAL_PROVIDER", "tests.fixtures.opaque_provider:make_session",
        )
        with pytest.raises(ObservabilityError):
            otlp_exporter(ObservabilityConfig())
        assert receiver.requests == []  # fail closed before client construction/send


# ------------------------------------------------------------------ shared lifecycle

def test_exactly_once_shutdown_refuses_new_sends(monkeypatch: pytest.MonkeyPatch) -> None:
    with otlp_collector() as receiver:
        monkeypatch.setenv("OTEL_EXPORTER_OTLP_ENDPOINT", receiver.base_url + "/otlp-prefix")
        exporter = cast("OtlpHttpExporter", otlp_exporter(ObservabilityConfig()))
        try:
            assert exporter.export(_spans()) == SpanExportResult.SUCCESS
            assert len(receiver.spans) == 1
            assert receiver.requests[-1]["path"] == "/otlp-prefix/v1/traces"
            client = exporter.client
            assert client is not None
        finally:
            exporter.shutdown()
        assert client.is_closed
        exporter.shutdown()  # idempotent, no error
        assert exporter.export(_spans()) == SpanExportResult.FAILURE  # CLOSED refuses sends
        assert len(receiver.requests) == 1
