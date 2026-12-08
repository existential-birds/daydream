"""Real HTTP protobuf delivery against scripted loopback collectors: acknowledgment, retry,
whole-operation deadlines and outcome accounting, with clocks and failure seams patched."""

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
from daydream.observability.exporters import OtlpHttpExporter, otlp_exporter
from tests.harness.fake_clock import FakeClock
from tests.harness.otlp import ScriptedResponse, otlp_collector

if TYPE_CHECKING:
    from collections.abc import Iterator

EPOCH = 1_700_000_000.0


def _spans(count: int = 1, **attributes: str) -> list[ReadableSpan]:
    return [ReadableSpan(name=f"span-{index}", context=SpanContext(trace_id=0x1111, span_id=index + 1, is_remote=False),
                         resource=Resource({"service.name": "daydream-test"}), attributes=attributes)
            for index in range(count)]


def _exporter(monkeypatch: pytest.MonkeyPatch, base_url: str, **env: str) -> OtlpHttpExporter:
    for key, value in {"OTEL_EXPORTER_OTLP_TRACES_ENDPOINT": base_url + "/v1/traces", **env}.items():
        monkeypatch.setenv(key, value)
    return cast("OtlpHttpExporter", otlp_exporter(ObservabilityConfig()))


def _partial(rejected: int) -> ScriptedResponse:
    response = ExportTraceServiceResponse()
    response.partial_success.rejected_spans = rejected
    return ScriptedResponse(body=response.SerializeToString())


def _virtual_clock(monkeypatch: pytest.MonkeyPatch) -> tuple[FakeClock, list[float]]:
    fake, slept = FakeClock(monotonic_value=100.0), list[float]()

    def sleep(delay: float) -> None:
        slept.append(delay)
        fake.advance(delay)

    monkeypatch.setattr(exporters, "time", SimpleNamespace(monotonic=fake.monotonic, time=lambda: EPOCH, sleep=sleep))
    return fake, slept


def test_http_connection_refusal_is_sanitized_unverified_and_shutdown_is_exactly_once(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture,
) -> None:
    """The generic endpoint gains the signal path; a closed exporter refuses new sends."""
    requests: list[httpx.Request] = []

    def refuse(_transport: httpx.HTTPTransport, request: httpx.Request) -> httpx.Response:
        requests.append(request)
        raise httpx.ConnectError("opaque-transport-secret", request=request)

    monkeypatch.setenv("NO_PROXY", "*")
    monkeypatch.setattr(httpx.HTTPTransport, "handle_request", refuse)
    monkeypatch.setenv("OTEL_EXPORTER_OTLP_ENDPOINT", "http://127.0.0.1:9/otlp-prefix")
    monkeypatch.setenv("OTEL_EXPORTER_OTLP_TRACES_HEADERS", "x-private=opaque-transport-secret")
    exporter = cast("OtlpHttpExporter", otlp_exporter(ObservabilityConfig()))
    assert exporter.export(_spans()) == SpanExportResult.FAILURE
    assert exporter.delivery_snapshot() == {"delivered": 0, "rejected": 0, "unverified": 1, "warning": False,
                                            "diagnostics": ["OTLP_CONNECTION_FAILED"]}
    client = exporter.client
    exporter.shutdown()
    exporter.shutdown()
    assert exporter.export(_spans()) == SpanExportResult.FAILURE
    assert client is not None
    assert client.is_closed
    [request] = requests
    assert (request.url.path, request.headers["x-private"], request.headers["content-type"]) == (
        "/otlp-prefix/v1/traces", "opaque-transport-secret", "application/x-protobuf")
    decoded = ExportTraceServiceRequest.FromString(request.read())
    assert decoded.resource_spans[0].scope_spans[0].spans[0].name == "span-0"
    assert "opaque-transport-secret" not in caplog.text


@pytest.mark.parametrize(("response", "count", "outcome"), [
    # outcome: (delivered, unverified, rejected, warning or None when unasserted)
    (ScriptedResponse(headers={"Content-Type": "Application/JSON; charset=utf-8"}, body=b'{"success": true}'), 1,
     (1, 0, 0, True)),
    (_partial(0), 1, (1, 0, 0, True)),
    (ScriptedResponse(body=b"\x00opaque-garbage-body\x01"), 1, (0, 1, 0, None)),
    (ScriptedResponse(headers={"Content-Type": "application/json"}, body=b'{"ok": false}'), 1, (0, 1, 0, None)),
    (ScriptedResponse(body=b"\n\x02\x08\x03" + b"x" * (4 * 1024 * 1024)), 1, (0, 1, 0, None)),
    (_partial(3), 5, (0, 0, 3, None)),
    (ScriptedResponse(status=408), 1, (0, 1, 0, None)),
])
def test_http_acknowledgment_is_classified_once_without_retry(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture,
    response: ScriptedResponse, count: int, outcome: tuple[int, int, int, bool | None],
) -> None:
    """Vendor and partial-zero acks deliver with a warning; malformed, negative, oversized, rejecting and 408
    acks fail; neither retries."""
    with otlp_collector(response, ScriptedResponse()) as receiver:
        exporter = _exporter(monkeypatch, receiver.base_url)
        result = exporter.export(_spans(count))
        exporter.shutdown()
        assert len(receiver.requests) == 1
    snapshot = exporter.delivery_snapshot()
    assert result == (SpanExportResult.SUCCESS if outcome[0] else SpanExportResult.FAILURE)
    assert (snapshot["delivered"], snapshot["unverified"], snapshot["rejected"]) == outcome[:3]
    assert outcome[3] is None or snapshot["warning"] is outcome[3]
    assert "opaque-garbage" not in caplog.text


@pytest.mark.parametrize(("responses", "timeout", "sends", "slept", "outcome"), [
    ((ScriptedResponse(429, {"Retry-After": "0"}), ScriptedResponse(502),
      ScriptedResponse(503, {"Retry-After": formatdate(EPOCH, usegmt=True)}), ScriptedResponse(504),
      ScriptedResponse()), "5", 5, [0.05, 0.1, 0.2, 0.4], (1, 0, [])),
    ((ScriptedResponse(429, {"Retry-After": "60"}),), "30", 1, [], (0, 1, ["OTLP_RETRY_BUDGET_EXHAUSTED"])),
])
def test_http_retry_preserves_the_batch_within_one_deadline(
    monkeypatch: pytest.MonkeyPatch, responses: tuple[ScriptedResponse, ...], timeout: str, sends: int,
    slept: list[float], outcome: tuple[int, int, list[str]],
) -> None:
    """One owned retry loop honors Retry-After seconds and HTTP dates through every retryable class, and never
    sleeps past the one deadline covering send, read and backoff."""
    _fake, sleeps = _virtual_clock(monkeypatch)
    with otlp_collector(*responses) as receiver:
        exporter = _exporter(monkeypatch, receiver.base_url, OTEL_EXPORTER_OTLP_TRACES_TIMEOUT=timeout)
        assert exporter.export(_spans()) == (SpanExportResult.SUCCESS if outcome[0] else SpanExportResult.FAILURE)
        exporter.shutdown()
    assert (len(receiver.requests), sleeps) == (sends, slept)
    assert all(request["body"] == receiver.requests[0]["body"] for request in receiver.requests)
    snapshot = exporter.delivery_snapshot()
    assert (snapshot["delivered"], snapshot["unverified"], snapshot["diagnostics"]) == outcome


def test_http_trickle_respects_whole_deadline(monkeypatch: pytest.MonkeyPatch) -> None:
    """The whole-operation deadline stops an unfinished acknowledgment stream and closes the socket."""
    fake, _slept = _virtual_clock(monkeypatch)

    def trickle(_self: httpx.Response, _chunk_size: int | None = None) -> Iterator[bytes]:
        while True:  # each 1 MiB chunk passes the deadline, so only the deadline stops before the decode bound
            fake.advance(31.0)
            yield b"x" * (1 << 20)

    monkeypatch.setattr(httpx.Response, "iter_bytes", trickle)
    with otlp_collector(ScriptedResponse(body=b"x", hang=True)) as peer:
        exporter = _exporter(monkeypatch, peer.base_url, OTEL_EXPORTER_OTLP_TRACES_TIMEOUT="30")
        assert exporter.export(_spans()) != SpanExportResult.SUCCESS
        exporter.shutdown()
        assert peer.peer_closed.wait(5)
    snapshot = exporter.delivery_snapshot()
    assert (snapshot["delivered"], snapshot["unverified"], snapshot["diagnostics"]) == (
        0, 1, ["OTLP_DEADLINE_EXCEEDED_AFTER_SEND"])


def test_http_encode_bound_and_private_credential_provider_refuse_before_send(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    assert exporters.MAX_ENCODE_BYTES == 64 * 1024 * 1024
    monkeypatch.setattr(exporters, "MAX_ENCODE_BYTES", 4096)  # the same refusal without encoding 64 MiB
    with otlp_collector() as receiver:
        exporter = _exporter(monkeypatch, receiver.base_url)
        assert exporter.export(_spans(huge="x" * 8192)) == SpanExportResult.FAILURE
        exporter.shutdown()
        assert exporter.delivery_snapshot()["diagnostics"] == ["OTLP_ENCODE_BOUND_EXCEEDED"]
        monkeypatch.setenv("_OTEL_PYTHON_EXPORTER_OTLP_HTTP_CREDENTIAL_PROVIDER",
                           "tests.fixtures.opaque_provider:make_session")
        with pytest.raises(ObservabilityError):
            otlp_exporter(ObservabilityConfig())
    assert receiver.requests == []
