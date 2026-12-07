"""Real HTTP/gRPC protobuf delivery against scripted loopback collectors.

Exercise acknowledgment, retry, whole-operation deadlines, and outcome accounting;
patch clocks and external failure seams rather than production decisions."""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from email.utils import formatdate
from types import SimpleNamespace
from typing import cast

import anyio
import grpc
import httpx
import pytest
from google.protobuf import any_pb2
from google.rpc import error_details_pb2  # type: ignore[import-untyped]  # proto-only, no stubs
from opentelemetry.proto.collector.trace.v1.trace_service_pb2 import (
    ExportTraceServiceRequest,
    ExportTraceServiceResponse,
)
from opentelemetry.sdk.resources import Resource
from opentelemetry.sdk.trace import ReadableSpan
from opentelemetry.sdk.trace.export import SpanExportResult
from opentelemetry.trace import SpanContext

from daydream.observability import otlp_compat
from daydream.observability.config import ObservabilityConfig, ObservabilityError
from daydream.observability.exporters import (
    CompatSpanExporter,
    otlp_exporter,
)
from daydream.observability.otlp_compat import HttpxOtlpTransport, classify_http_ack
from tests.harness.fake_clock import ControlledCancelScopes, FakeClock
from tests.harness.otlp import (
    GrpcReceiver,
    ScriptedResponse,
    cancel_httpx_after_first_chunk,
    grpc_trace_server,
    hanging_otlp_stream,
    otlp_collector,
    scripted_otlp_collector,
)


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

    async def refuse(_transport: httpx.AsyncHTTPTransport, request: httpx.Request) -> httpx.Response:
        requests.append(request)
        raise httpx.ConnectError("opaque-transport-secret", request=request)

    monkeypatch.setenv("NO_PROXY", "*")
    monkeypatch.setattr(httpx.AsyncHTTPTransport, "handle_async_request", refuse)
    _generic_http(monkeypatch, "http://127.0.0.1:9",
                  OTEL_EXPORTER_OTLP_TRACES_HEADERS="x-private=opaque-transport-secret")
    exporter = cast(CompatSpanExporter, otlp_exporter(ObservabilityConfig()))
    try:
        assert exporter.export(_spans()) == SpanExportResult.FAILURE
        assert len(requests) == 1
        assert requests[0].headers["x-private"] == "opaque-transport-secret"
        assert requests[0].headers["content-type"] == "application/x-protobuf"
        request = ExportTraceServiceRequest.FromString(requests[0].content)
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
            exporter = cast(CompatSpanExporter, otlp_exporter(ObservabilityConfig()))
            assert exporter.export(_spans()) == SpanExportResult.SUCCESS
            snapshot = exporter.delivery_snapshot()
            assert snapshot["delivered"] == 1 and snapshot["unverified"] == 0 and snapshot["warning"] is True
            if rejected is not None:
                assert snapshot["rejected"] == rejected
            exporter.shutdown()
            assert len(receiver.requests) == 1


def test_http_terminal_responses_fail_once_without_retry(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture,
) -> None:
    """Malformed, oversized, positive-rejection, and 408 acknowledgments fail once with no retry."""
    cases = (
        (ScriptedResponse(body=b"\x00opaque-garbage-body\x01"), 1, 1, 0),
        (ScriptedResponse(body=b"\n\x02\x08\x03" + b"x" * (4 * 1024 * 1024)), 1, 1, 0),
        (_partial_response(3), 5, 0, 3),
        (ScriptedResponse(status=408), 1, 1, 0),
    )
    for response, count, unverified, rejected in cases:
        with scripted_otlp_collector([response, ScriptedResponse()]) as receiver:
            _generic_http(monkeypatch, receiver.base_url)
            exporter = cast(CompatSpanExporter, otlp_exporter(ObservabilityConfig()))
            assert exporter.export(_spans(count=count)) == SpanExportResult.FAILURE
            exporter.shutdown()
            assert len(receiver.requests) == 1
            snapshot = exporter.delivery_snapshot()
            assert (snapshot["delivered"], snapshot["unverified"], snapshot["rejected"]) == (0, unverified, rejected)
    assert "opaque-garbage" not in caplog.text


def _patch_otlp_clock(
    monkeypatch: pytest.MonkeyPatch, *, controlled: ControlledCancelScopes | None = None,
    epoch: float = 1_700_000_000.0,
) -> list[float]:
    fake = FakeClock(monotonic_value=100.0)
    slept: list[float] = []

    async def virtual_sleep(delay: float) -> None:
        slept.append(delay)
        fake.advance(delay)

    monkeypatch.setattr(otlp_compat, "time", SimpleNamespace(monotonic=fake.monotonic, time=lambda: epoch))
    monkeypatch.setattr(otlp_compat, "anyio", SimpleNamespace(
        WouldBlock=anyio.WouldBlock, current_time=fake.monotonic, from_thread=anyio.from_thread, sleep=virtual_sleep,
        fail_after=controlled.fail_after if controlled is not None else anyio.fail_after,
    ))
    return slept


def test_http_retry_after_seconds_and_http_date(monkeypatch: pytest.MonkeyPatch) -> None:
    """One owned retry loop preserves the batch through every admitted response class."""
    fixed_epoch = 1_700_000_000.0
    slept = _patch_otlp_clock(monkeypatch, epoch=fixed_epoch)
    responses = [ScriptedResponse(status=429, headers={"Retry-After": "0"}), ScriptedResponse(status=502),
        ScriptedResponse(status=503, headers={"Retry-After": formatdate(fixed_epoch, usegmt=True)}),
        ScriptedResponse(status=504), ScriptedResponse()]
    with scripted_otlp_collector(responses) as receiver:
        _generic_http(monkeypatch, receiver.base_url, OTEL_EXPORTER_OTLP_TRACES_TIMEOUT="5")
        exporter = cast(CompatSpanExporter, otlp_exporter(ObservabilityConfig()))
        assert exporter.export(_spans()) == SpanExportResult.SUCCESS
        assert len(receiver.requests) == 5
        assert slept == [0.05, 0.1, 0.2, 0.4]
        assert all(request["body"] == receiver.requests[0]["body"] for request in receiver.requests)
        snapshot = exporter.delivery_snapshot()
        assert snapshot["delivered"] == 1 and snapshot["unverified"] == 0
        exporter.shutdown()

def test_http_one_deadline_covers_send_read_backoff(monkeypatch: pytest.MonkeyPatch) -> None:
    slept = _patch_otlp_clock(monkeypatch)
    with scripted_otlp_collector([ScriptedResponse(status=429, headers={"Retry-After": "30"})]) as receiver:
        _generic_http(monkeypatch, receiver.base_url, OTEL_EXPORTER_OTLP_TRACES_TIMEOUT="0.5")
        exporter = cast(CompatSpanExporter, otlp_exporter(ObservabilityConfig()))
        assert exporter.export(_spans()) == SpanExportResult.FAILURE
        exporter.shutdown()
        assert len(receiver.requests) == 1 and slept == []
        assert exporter.delivery_snapshot()["diagnostics"] == ["OTLP_RETRY_BUDGET_EXHAUSTED"]

def test_http_trickle_overruns_inactivity_timeout_but_respects_whole_deadline(monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The outer whole-operation deadline cancels an unfinished stream and closes the socket."""
    controlled = ControlledCancelScopes()
    _patch_otlp_clock(monkeypatch, controlled=controlled)
    cancel_httpx_after_first_chunk(monkeypatch, controlled)
    with hanging_otlp_stream() as peer:
        _generic_http(monkeypatch, peer.base_url, OTEL_EXPORTER_OTLP_TRACES_TIMEOUT="0.15")
        exporter = cast(CompatSpanExporter, otlp_exporter(ObservabilityConfig()))
        result = exporter.export(_spans())
        exporter.shutdown()
        assert result != SpanExportResult.SUCCESS
        assert controlled.delays == [pytest.approx(0.15)]
        assert peer.chunk_sent.is_set()
        assert peer.peer_closed.wait(5)  # the client actually closed the connection
        snapshot = exporter.delivery_snapshot()
        assert snapshot["unverified"] == 1 and snapshot["delivered"] == 0
        assert snapshot["diagnostics"] == ["OTLP_DEADLINE_EXCEEDED_AFTER_SEND"]

def test_http_64mib_encode_bound_refuses_to_send(monkeypatch: pytest.MonkeyPatch) -> None:
    defaults = HttpxOtlpTransport.__init__.__kwdefaults__
    assert defaults is not None and defaults["encode_bound"] == 64 * 1024 * 1024
    # Exercise the same refusal against a small bound instead of encoding 64 MiB.
    monkeypatch.setattr(HttpxOtlpTransport.__init__, "__kwdefaults__", {**defaults, "encode_bound": 4096})
    with otlp_collector() as receiver:
        _generic_http(monkeypatch, receiver.base_url)
        exporter = cast(CompatSpanExporter, otlp_exporter(ObservabilityConfig()))
        oversized = _spans(count=1)
        oversized[0] = ReadableSpan(name="huge", context=SpanContext(trace_id=1, span_id=1, is_remote=False),
            resource=Resource({"service.name": "daydream-test"}), attributes={"huge": "x" * 8192},
        )
        assert exporter.export(oversized) == SpanExportResult.FAILURE
        exporter.shutdown()
        assert receiver.requests == []  # refused before any send


# ------------------------------------------------------------------ credential-provider rejection

def test_classify_http_ack_requires_complete_positive_success() -> None:
    verdict, rejected = classify_http_ack(status=200, content_type=None, body=b"", complete=False)
    assert (verdict, rejected) == ("oversized", 0)
    verdict, rejected = classify_http_ack(
        status=200, content_type="application/json", body=b'{"ok": false}', complete=True
    )
    assert (verdict, rejected) == ("malformed", 0)

def test_private_credential_provider_rejected_before_any_send(monkeypatch: pytest.MonkeyPatch) -> None:
    with otlp_collector() as receiver:
        _generic_http(monkeypatch, receiver.base_url)
        monkeypatch.setenv(
            "_OTEL_PYTHON_EXPORTER_OTLP_HTTP_CREDENTIAL_PROVIDER", "tests.fixtures.opaque_provider:make_session",
        )
        with pytest.raises(ObservabilityError):
            otlp_exporter(ObservabilityConfig())
        assert receiver.requests == []  # fail closed before client construction/send


# ------------------------------------------------------------------ gRPC matrix


@contextmanager
def _generic_grpc(
    monkeypatch: pytest.MonkeyPatch, receive: GrpcReceiver, **extra: str,
) -> Iterator[CompatSpanExporter]:
    with grpc_trace_server(receive) as port:
        monkeypatch.setenv("OTEL_EXPORTER_OTLP_TRACES_PROTOCOL", "grpc")
        monkeypatch.setenv("OTEL_EXPORTER_OTLP_TRACES_ENDPOINT", f"http://127.0.0.1:{port}")
        for key, value in extra.items():
            monkeypatch.setenv(key, value)
        exporter = otlp_exporter(ObservabilityConfig())
        assert isinstance(exporter, CompatSpanExporter)
        try:
            yield exporter
        finally:
            exporter.shutdown()


def test_grpc_resource_exhausted_retries_only_with_valid_retry_info(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Valid RetryInfo allows one retry; repeated exhaustion cannot enter SDK backoff."""
    attempts = {"n": 0}

    def receive(request: ExportTraceServiceRequest, context: grpc.ServicerContext) -> ExportTraceServiceResponse:
        attempts["n"] += 1
        retry = error_details_pb2.RetryInfo()
        retry.retry_delay.FromSeconds(0)
        detail = any_pb2.Any()
        detail.Pack(retry)
        context.send_initial_metadata(())
        context.set_trailing_metadata((("grpc-status-details-bin", detail.SerializeToString()),))
        context.abort(grpc.StatusCode.RESOURCE_EXHAUSTED, "exhausted")
        return ExportTraceServiceResponse()

    with _generic_grpc(monkeypatch, receive) as exporter:
        assert exporter.export(_spans()) == SpanExportResult.FAILURE
        exporter.shutdown()
        assert attempts["n"] == 2  # one owned retry under valid RetryInfo
        snapshot = exporter.delivery_snapshot()
        assert snapshot["delivered"] == 0
        assert snapshot["unverified"] == 1
        assert snapshot["diagnostics"] == ["OTLP_GRPC_RETRY_BUDGET_EXHAUSTED"]

def test_grpc_terminal_status_is_not_retried(monkeypatch: pytest.MonkeyPatch) -> None:
    status = grpc.StatusCode.UNAVAILABLE
    message = "down"
    attempts = {"n": 0}

    def receive(request: ExportTraceServiceRequest, context: grpc.ServicerContext) -> ExportTraceServiceResponse:
        attempts["n"] += 1
        context.abort(status, message)
        return ExportTraceServiceResponse()  # pragma: no cover

    with _generic_grpc(monkeypatch, receive) as exporter:
        assert exporter.export(_spans()) != SpanExportResult.SUCCESS
        exporter.shutdown()
        assert attempts["n"] == 1  # owned policy: single Export per batch, no stock retry loop

# ------------------------------------------------------------------ shared lifecycle

def test_exactly_once_shutdown_refuses_new_sends(monkeypatch: pytest.MonkeyPatch) -> None:
    with otlp_collector() as receiver:
        monkeypatch.setenv("OTEL_EXPORTER_OTLP_ENDPOINT", receiver.base_url + "/otlp-prefix")
        exporter = cast(CompatSpanExporter, otlp_exporter(ObservabilityConfig()))
        try:
            assert exporter.export(_spans()) == SpanExportResult.SUCCESS
            assert len(receiver.spans) == 1
            assert receiver.requests[-1]["path"] == "/otlp-prefix/v1/traces"
            # Reach into the transport seam the shutdown contract owns.
            transport = exporter._transport
            assert isinstance(transport, HttpxOtlpTransport)
            client = transport._client
            assert client is not None
        finally:
            exporter.shutdown()
        assert client.is_closed
        assert transport._state == "CLOSED"
        exporter.shutdown()  # idempotent, no error
        assert transport._state == "CLOSED"
        assert exporter.export(_spans()) == SpanExportResult.FAILURE  # CLOSED refuses sends
        assert len(receiver.requests) == 1
