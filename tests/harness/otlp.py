"""Local OTLP/HTTP receiver for tests of the real exporter wire contract."""

from __future__ import annotations

import gzip
import threading
from collections.abc import AsyncIterator, Callable, Iterator, Mapping
from concurrent import futures
from contextlib import contextmanager
from dataclasses import dataclass, field
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any

import grpc
import httpx
from google.protobuf.json_format import MessageToDict
from opentelemetry.proto.collector.trace.v1.trace_service_pb2 import (
    ExportTraceServiceRequest,
    ExportTraceServiceResponse,
)
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor, SpanExporter

from tests.harness.fake_clock import ControlledCancelScopes


@contextmanager
def exporting_provider(*exporters: SpanExporter, **options: Any) -> Iterator[TracerProvider]:
    """Own synchronous span processors and always shut down their provider."""
    provider = TracerProvider(shutdown_on_exit=False, **options)
    try:
        for exporter in exporters:
            provider.add_span_processor(SimpleSpanProcessor(exporter))
        yield provider
    finally:
        provider.shutdown()


class ScriptedResponse:
    """One scripted HTTP response; the default body is the empty protobuf ack."""

    def __init__(self, *, status: int = 200, headers: Mapping[str, str] | None = None, body: bytes = b"") -> None:
        # Default to the canonical protobuf ack content type; an explicitly empty
        # headers mapping sends no Content-Type at all (the LangSmith ack shape).
        self.headers = dict(headers) if headers is not None else {"Content-Type": "application/x-protobuf"}
        self.status = status
        self.body = body


@dataclass
class TraceCollector:
    """Captured requests and decoded spans from a loopback collector."""

    base_url: str = ""
    requests: list[dict[str, Any]] = field(default_factory=list)
    _lock: threading.Lock = field(default_factory=threading.Lock)

    @property
    def spans(self) -> list[dict[str, Any]]:
        with self._lock:
            return [span
                for request in self.requests
                for resource in request["body"].get("resourceSpans", [])
                for scope in resource.get("scopeSpans", [])
                for span in scope.get("spans", [])
            ]

    def capture(self, path: str, headers: Mapping[str, str | bytes], body: bytes) -> None:
        encoding = headers.get("content-encoding")
        if encoding == "gzip":
            body = gzip.decompress(body)
        # A body that is not a protobuf request (a scripted JSON or garbage ack,
        # a partially-success response) is still recorded, with body=None.
        decoded: dict[str, Any] | None = None
        try:
            payload = ExportTraceServiceRequest()
            payload.ParseFromString(body)
            decoded = MessageToDict(payload)
        except Exception:
            decoded = None
        with self._lock:
            self.requests.append({"path": path, "headers": headers, "body": decoded})


@contextmanager
def _loopback_http_server(handler: type[BaseHTTPRequestHandler]) -> Iterator[str]:
    """Bind a loopback HTTP server, yield its base URL, and tear it down."""
    server = ThreadingHTTPServer(("127.0.0.1", 0), handler)
    thread = threading.Thread(target=server.serve_forever, kwargs={"poll_interval": 0.01}, daemon=True)
    thread.start()
    try:
        yield f"http://127.0.0.1:{server.server_port}"
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=15)


class _QuietHTTPHandler(BaseHTTPRequestHandler):
    """BaseHTTPRequestHandler that keeps test output free of request logs."""

    def log_message(self, format: str, *args: Any) -> None:
        pass


@contextmanager
def otlp_collector(*, status: int = 200, response_headers: Mapping[str, str] | None = None) -> Iterator[TraceCollector]:
    """Receive real protobuf exports and answer one fixed acknowledgment."""
    ack = ScriptedResponse(
        status=status, headers={"Content-Type": "application/x-protobuf", **(response_headers or {})},
    )
    with scripted_otlp_collector([ack]) as collector:
        yield collector


@contextmanager
def scripted_otlp_collector(responses: list[ScriptedResponse]) -> Iterator[TraceCollector]:
    """Collector serving scripted responses in order; extra requests get the last one."""
    collector = TraceCollector()

    class Handler(_QuietHTTPHandler):
        def do_POST(self) -> None:
            body = self.rfile.read(int(self.headers.get("Content-Length", "0")))
            headers = {key.lower(): value for key, value in self.headers.items()}
            response = responses[min(len(collector.requests), len(responses) - 1)]
            # One entry per request; a non-protobuf body is recorded with body=None.
            collector.capture(self.path, headers, body)
            self.send_response(response.status)
            ack_content_type = response.headers.get("Content-Type")
            if ack_content_type is not None:
                self.send_header("Content-Type", ack_content_type)
            self.send_header("Content-Length", str(len(response.body)))
            for key, value in response.headers.items():
                if key != "Content-Type":
                    self.send_header(key, value)
            self.end_headers()
            if response.body:
                self.wfile.write(response.body)

    with _loopback_http_server(Handler) as collector.base_url:
        yield collector


@dataclass
class HangingStreamPeer:
    """Loopback HTTP peer that sends headers + one chunk, then waits for client close."""

    base_url: str = ""
    chunk_sent: threading.Event = field(default_factory=threading.Event)
    peer_closed: threading.Event = field(default_factory=threading.Event)


@contextmanager
def hanging_otlp_stream(
    *, content_type: str = "application/x-protobuf", chunk: bytes = b"x",
) -> Iterator[HangingStreamPeer]:
    """Serve an unfinished HTTP response until the client closes the socket."""
    peer = HangingStreamPeer()

    class Handler(_QuietHTTPHandler):
        def do_POST(self) -> None:
            self.connection.settimeout(30)
            self.rfile.read(int(self.headers.get("Content-Length", "0")))
            try:
                self.send_response(200)
                self.send_header("Content-Type", content_type)
                self.send_header("Content-Length", str(len(chunk) + 1000))
                self.end_headers()
                peer.chunk_sent.set()
                self.wfile.write(chunk)
                self.wfile.flush()
                while self.connection.recv(1):
                    pass
            except OSError:
                pass
            finally:
                peer.peer_closed.set()

    with _loopback_http_server(Handler) as peer.base_url:
        yield peer


def cancel_httpx_after_first_chunk(monkeypatch: Any, controlled: ControlledCancelScopes) -> None:
    """Cancel the active controlled scope right after httpx yields its first response chunk."""
    real_aiter = httpx.Response.aiter_bytes

    async def _aiter(self: httpx.Response, chunk_size: int | None = None) -> AsyncIterator[bytes]:
        async for chunk in real_aiter(self, chunk_size):
            yield chunk
            controlled.scopes[-1].cancel()

    monkeypatch.setattr(httpx.Response, "aiter_bytes", _aiter)


def attributes(span: dict[str, Any]) -> dict[str, Any]:
    """Decode OTLP JSON attributes into ordinary Python values."""
    return {item["key"]: _value(item["value"]) for item in span.get("attributes", [])}


def kind_of(spans: list[dict[str, Any]], kind: str) -> list[dict[str, Any]]:
    """Filter decoded spans by the ``daydream.span.kind`` attribute."""
    return [span for span in spans if attributes(span).get("daydream.span.kind") == kind]


def _value(value: dict[str, Any]) -> Any:
    if "intValue" in value:
        return int(value["intValue"])
    if "arrayValue" in value:
        return [_value(item) for item in value["arrayValue"].get("values", [])]
    if "kvlistValue" in value:
        return {item["key"]: _value(item["value"]) for item in value["kvlistValue"].get("values", [])}
    return next(iter(value.values()), None)


GrpcReceiver = Callable[[ExportTraceServiceRequest, grpc.ServicerContext], ExportTraceServiceResponse]


@contextmanager
def grpc_trace_server(receive: GrpcReceiver, *, workers: int = 1) -> Iterator[int]:
    """Serve a real loopback Export RPC; close its server and thread pool together."""
    with futures.ThreadPoolExecutor(max_workers=workers) as pool:
        server = grpc.server(pool)
        server.add_generic_rpc_handlers((grpc.method_handlers_generic_handler(
            "opentelemetry.proto.collector.trace.v1.TraceService",
            {"Export": grpc.unary_unary_rpc_method_handler(
                receive, request_deserializer=ExportTraceServiceRequest.FromString,
                response_serializer=ExportTraceServiceResponse.SerializeToString,
            )},
        ),))
        port = server.add_insecure_port("127.0.0.1:0")
        if port == 0:  # pragma: no cover - loopback bind failure is fatal
            raise RuntimeError("gRPC loopback server failed to bind")
        server.start()
        try:
            yield port
        finally:
            server.stop(grace=0).wait(timeout=15)


