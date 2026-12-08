"""Local OTLP/HTTP receivers for tests of the real exporter wire contract."""

from __future__ import annotations

import gzip
import threading
from contextlib import contextmanager, suppress
from dataclasses import dataclass, field
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import TYPE_CHECKING, Any

import httpx
from google.protobuf.json_format import MessageToDict
from google.protobuf.message import DecodeError
from opentelemetry.proto.collector.trace.v1.trace_service_pb2 import ExportTraceServiceRequest

if TYPE_CHECKING:
    from collections.abc import AsyncIterator, Callable, Iterator, Mapping

    import pytest

    from tests.harness.fake_clock import ControlledCancelScopes


@dataclass
class ScriptedResponse:
    """One scripted HTTP response; ``headers=None`` sends the protobuf ack content type, ``{}`` sends none.
    ``hang`` announces more bytes than ``body`` and holds the response open until the client closes."""

    status: int = 200
    headers: Mapping[str, str] | None = None
    body: bytes = b""
    hang: bool = False


@dataclass
class TraceCollector:
    """Captured requests (a non-protobuf body records ``None``), their decoded spans and hang observations."""

    base_url: str = ""
    requests: list[dict[str, Any]] = field(default_factory=list)
    chunk_sent: threading.Event = field(default_factory=threading.Event)
    peer_closed: threading.Event = field(default_factory=threading.Event)

    @property
    def spans(self) -> list[dict[str, Any]]:
        return [span for request in self.requests for resource in request["body"].get("resourceSpans", [])
                for scope in resource.get("scopeSpans", []) for span in scope.get("spans", [])]


@contextmanager
def _serve(post: Callable[[BaseHTTPRequestHandler], None]) -> Iterator[str]:
    class Handler(BaseHTTPRequestHandler):
        do_POST = post

        def log_message(self, format: str, *args: object) -> None:
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, kwargs={"poll_interval": 0.01}, daemon=True)
    thread.start()
    try:
        yield f"http://127.0.0.1:{server.server_port}"
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=15)


@contextmanager
def otlp_collector(*responses: ScriptedResponse) -> Iterator[TraceCollector]:
    """Answer scripted responses in order (default: one empty protobuf ack); extra requests get the last one."""
    script = responses or (ScriptedResponse(),)
    collector, lock = TraceCollector(), threading.Lock()

    def post(handler: BaseHTTPRequestHandler) -> None:
        body = handler.rfile.read(int(handler.headers.get("Content-Length", "0")))
        headers = {key.lower(): value for key, value in handler.headers.items()}
        if headers.get("content-encoding") == "gzip":
            body = gzip.decompress(body)
        decoded = None
        with suppress(DecodeError):
            decoded = MessageToDict(ExportTraceServiceRequest.FromString(body))
        with lock:
            response = script[min(len(collector.requests), len(script) - 1)]
            collector.requests.append({"path": handler.path, "headers": headers, "body": decoded})
        sent = {"Content-Type": "application/x-protobuf"} if response.headers is None else response.headers
        handler.send_response(response.status)
        for key, value in {**sent, "Content-Length": str(len(response.body) + 1000 * response.hang)}.items():
            handler.send_header(key, value)
        handler.end_headers()
        handler.wfile.write(response.body)
        if response.hang:
            handler.wfile.flush()
            collector.chunk_sent.set()
            handler.connection.settimeout(30)
            with suppress(OSError):
                while handler.connection.recv(1):
                    pass
            collector.peer_closed.set()

    with _serve(post) as collector.base_url:
        yield collector


def cancel_httpx_after_first_chunk(monkeypatch: pytest.MonkeyPatch, controlled: ControlledCancelScopes) -> None:
    """Cancel the active controlled scope right after httpx yields its first response chunk."""
    real_aiter = httpx.Response.aiter_bytes

    async def aiter(self: httpx.Response, chunk_size: int | None = None) -> AsyncIterator[bytes]:
        async for chunk in real_aiter(self, chunk_size):
            yield chunk
            controlled.scopes[-1].cancel()

    monkeypatch.setattr(httpx.Response, "aiter_bytes", aiter)


def attributes(span: dict[str, Any]) -> dict[str, Any]:
    """Decode OTLP JSON attributes into ordinary Python values."""
    def value(item: dict[str, Any]) -> object:
        if "intValue" in item:
            return int(item["intValue"])
        if "arrayValue" in item:
            return [value(entry) for entry in item["arrayValue"].get("values", [])]
        return next(iter(item.values()), None)

    return {item["key"]: value(item["value"]) for item in span.get("attributes", [])}


def kind_of(spans: list[dict[str, Any]], kind: str) -> list[dict[str, Any]]:
    """Filter decoded spans by the ``daydream.span.kind`` attribute."""
    return [span for span in spans if attributes(span).get("daydream.span.kind") == kind]
