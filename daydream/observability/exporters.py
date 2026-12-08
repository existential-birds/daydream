"""OTLP/HTTP protobuf delivery, destination factories and native vendor attributes.

One synchronous ``httpx.Client`` per destination posts each batch inside one whole-operation
deadline shared by sends, bounded acknowledgment reads and backoff. An ambiguous post-send
timeout is unverified and never retried. Presets isolate their credentials and TLS from the
generic OTLP settings; each exporter owns its delivery ledger.
"""

from __future__ import annotations

import calendar
import gzip
import json
import logging
import math
import os
import ssl
import threading
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from email.utils import parsedate_to_datetime
from typing import TypedDict
from urllib.parse import urlsplit

import httpx
from google.protobuf.message import DecodeError
from opentelemetry.attributes import BoundedAttributes
from opentelemetry.exporter.otlp.proto.common.trace_encoder import encode_spans
from opentelemetry.proto.collector.trace.v1.trace_service_pb2 import ExportTraceServiceResponse
from opentelemetry.proto.trace.v1.trace_pb2 import (
    SPAN_FLAGS_CONTEXT_HAS_IS_REMOTE_MASK,
    SPAN_FLAGS_CONTEXT_IS_REMOTE_MASK,
    SPAN_FLAGS_TRACE_FLAGS_MASK,
)
from opentelemetry.sdk.trace import ReadableSpan
from opentelemetry.sdk.trace.export import SpanExporter, SpanExportResult
from opentelemetry.util.types import AttributeValue

from daydream.observability.config import ObservabilityConfig, ObservabilityError, has_controls
from daydream.observability.runtime import PrivacyPolicy, diagnostic_scope

_logger = logging.getLogger(__name__)
#: Uncompressed request and decoded acknowledgment ceilings.
MAX_ENCODE_BYTES = 64 * 1024 * 1024
MAX_DECODE_BYTES = 4 * 1024 * 1024
type NativeAttributes = Callable[[dict[str, AttributeValue]], dict[str, AttributeValue]]
#: A private requests-session credential provider cannot keep the whole-operation deadline.
_CREDENTIAL_PROVIDER_VARS = ("_OTEL_PYTHON_EXPORTER_OTLP_HTTP_TRACES_CREDENTIAL_PROVIDER",
                             "_OTEL_PYTHON_EXPORTER_OTLP_HTTP_CREDENTIAL_PROVIDER")


@dataclass(frozen=True)
class AckOk:
    warning: bool = False


@dataclass(frozen=True)
class AckRejected:
    rejected: int


@dataclass(frozen=True)
class AckRetryable:
    retry_after: float | None = None


@dataclass(frozen=True)
class AckFailed:
    diagnostic: str


#: Accepted (a zero-rejection partial success warns), partially rejected (terminal), a transient refusal
#: retried inside the deadline, or a terminal failure named by a fixed diagnostic, never endpoint text.
type AckOutcome = AckOk | AckRejected | AckRetryable | AckFailed
_MALFORMED = AckFailed("OTLP_MALFORMED_ACK")


class LedgerSnapshot(TypedDict):
    delivered: int
    rejected: int
    unverified: int
    warning: bool
    diagnostics: list[str]


def encode_batch(spans: Sequence[ReadableSpan]) -> bytes:
    """Encode with the OTel SDK, restoring the full trace flags and link trace state it drops."""
    def flags(trace_flags: int, remote: bool) -> int:  # noqa: FBT001 - a positional wire projection
        return (int(SPAN_FLAGS_CONTEXT_HAS_IS_REMOTE_MASK) | (int(SPAN_FLAGS_CONTEXT_IS_REMOTE_MASK) * remote)
                | (int(trace_flags) & int(SPAN_FLAGS_TRACE_FLAGS_MASK)))

    request = encode_spans(list(spans))
    wire = [span for resource in request.resource_spans for scope in resource.scope_spans for span in scope.spans]
    for source, encoded in zip(spans, wire, strict=True):
        if source.context is None or encoded.span_id != source.context.span_id.to_bytes(8, "big"):
            raise ObservabilityError("OTLP encoder changed span identity; refusing a mismatched batch")
        encoded.flags = flags(source.context.trace_flags, source.parent is not None and source.parent.is_remote)
        for link, encoded_link in zip(source.links, encoded.links, strict=True):
            encoded_link.flags = flags(link.context.trace_flags, link.context.is_remote)
            if link.context.trace_state is not None:
                encoded_link.trace_state = ",".join(f"{key}={value}" for key, value in link.context.trace_state.items())
    return request.SerializeToString()


def _json_ack(body: bytes) -> AckOutcome:
    parsed = json.loads(body.decode("utf-8"))
    ok = isinstance(parsed, dict) and parsed.get("success") is True and not {"error", "errors"} & parsed.keys()
    return AckOk(warning=True) if ok else _MALFORMED


def _protobuf_ack(body: bytes) -> AckOutcome:
    response = ExportTraceServiceResponse.FromString(body)
    rejected = int(response.partial_success.rejected_spans)
    return AckRejected(rejected) if rejected > 0 else AckOk(warning=response.HasField("partial_success"))


_ACK_PARSERS = {"application/json": _json_ack, "application/x-protobuf": _protobuf_ack}


def classify_http_ack(status: int, content_type: str | None, body: bytes) -> AckOutcome:
    """Classify a complete, bounded acknowledgment: an empty 200, a protobuf response, or JSON ``success: true``."""
    if status != 200 or not body:
        return AckOk() if status == 200 else _MALFORMED
    parse = _ACK_PARSERS.get((content_type or "").split(";")[0].strip().lower())
    try:
        return _MALFORMED if parse is None else parse(body)
    except (ValueError, DecodeError):
        return _MALFORMED


def parse_retry_after(value: str | None) -> float | None:
    """Retry-After seconds or HTTP-date; None when absent or unparseable."""
    if not value:
        return None
    try:
        seconds = float(value)
    except ValueError:
        try:
            return max(0.0, calendar.timegm(parsedate_to_datetime(value.strip()).utctimetuple()) - time.time())
        except (TypeError, ValueError):
            return None
    return seconds if seconds >= 0 else None


class OtlpHttpExporter(SpanExporter):
    """POST protobuf batches with one whole-operation deadline; shutdown closes the client once."""

    def __init__(self, endpoint: str, headers: Mapping[str, str], *, timeout_s: float, gzip_body: bool = False,
                 client: httpx.Client, native: NativeAttributes | None = None) -> None:
        self.endpoint, self.timeout_s, self.gzip_body, self.native = endpoint, timeout_s, gzip_body, native
        self.headers = {**headers, "Content-Type": "application/x-protobuf",
                        **({"Content-Encoding": "gzip"} if gzip_body else {})}
        self.client: httpx.Client | None = client
        self._lock = threading.Lock()
        self._ledger: LedgerSnapshot = {"delivered": 0, "rejected": 0, "unverified": 0, "warning": False,
                                        "diagnostics": []}

    def export(self, spans: Sequence[ReadableSpan]) -> SpanExportResult:
        deadline = time.monotonic() + self.timeout_s
        if self.native is not None:
            # Vendor attributes go on copies; each attempt span alone owns billed usage.
            spans = [_copy_span(span, self.native(dict(span.attributes or {}))) for span in spans]
        payload = encode_batch(spans)
        outcome = AckFailed("OTLP_ENCODE_BOUND_EXCEEDED") if len(payload) > MAX_ENCODE_BYTES else self._deliver(
            gzip.compress(payload) if self.gzip_body else payload, deadline)
        if isinstance(outcome, AckFailed) and "ACK" in outcome.diagnostic:
            _logger.warning("Failed to export trace batch: %s", outcome.diagnostic)
        return self._record(outcome)

    def _record(self, outcome: AckOk | AckRejected | AckFailed) -> SpanExportResult:
        with self._lock:
            ledger = self._ledger
            match outcome:
                case AckOk(warning=warning):
                    ledger["delivered"] += 1
                    ledger["warning"] |= warning
                    return SpanExportResult.SUCCESS
                case AckRejected(rejected=rejected):
                    ledger["rejected"] += rejected
                case AckFailed(diagnostic=diagnostic):
                    ledger["unverified"] += 1
                    ledger["diagnostics"] = [*ledger["diagnostics"][-7:], diagnostic]
            return SpanExportResult.FAILURE

    def _deliver(self, body: bytes, deadline: float) -> AckOk | AckRejected | AckFailed:
        """Send until a final outcome; exponential backoff, raised by Retry-After, stays inside the deadline."""
        attempt = 0
        while isinstance(outcome := self._attempt(body, deadline, retried=attempt > 0), AckRetryable):
            wait = max(0.05 * 2 ** attempt, outcome.retry_after or 0.0)
            if time.monotonic() + wait >= deadline:
                return AckFailed("OTLP_RETRY_BUDGET_EXHAUSTED")
            time.sleep(wait)
            attempt += 1
        return outcome

    def _attempt(self, body: bytes, deadline: float, *, retried: bool) -> AckOutcome:
        remaining, client = deadline - time.monotonic(), self.client
        if remaining <= 0 or client is None:
            return AckFailed("OTLP_RETRY_BUDGET_EXHAUSTED" if retried else "OTLP_DEADLINE_EXCEEDED_BEFORE_SEND")
        try:
            with client.stream("POST", self.endpoint, content=body, headers=self.headers,
                               timeout=httpx.Timeout(remaining)) as response:
                ack = self._read_ack(response, deadline)
        except httpx.TimeoutException:
            return AckFailed("OTLP_DEADLINE_EXCEEDED_AFTER_SEND")  # ambiguous: never retried
        except Exception:  # noqa: BLE001 - every transport failure becomes one sanitized diagnostic
            return AckFailed("OTLP_CONNECTION_FAILED")
        if response.is_redirect:
            _logger.warning("Trace destination redirected; configure its final endpoint")
        if response.status_code in (429, 502, 503, 504):
            return AckRetryable(parse_retry_after(response.headers.get("Retry-After")))
        return ack

    @staticmethod
    def _read_ack(response: httpx.Response, deadline: float) -> AckOutcome:
        """Read at most the decode bound before the deadline, then classify the acknowledgment."""
        chunks, size = [], 0
        for chunk in response.iter_bytes():
            chunks.append(chunk)
            if (size := size + len(chunk)) > MAX_DECODE_BYTES:
                return AckFailed("OTLP_OVERSIZED_ACK")
            if time.monotonic() >= deadline:
                return AckFailed("OTLP_DEADLINE_EXCEEDED_AFTER_SEND")
        return classify_http_ack(response.status_code, response.headers.get("Content-Type"), b"".join(chunks))

    def force_flush(self, timeout_millis: int = 30000) -> bool:  # noqa: ARG002 - nothing is buffered here
        return True

    def shutdown(self) -> None:
        with self._lock:
            client, self.client = self.client, None
        if client is not None:
            client.close()

    def delivery_snapshot(self) -> LedgerSnapshot:
        with self._lock:
            return {**self._ledger, "diagnostics": list(self._ledger["diagnostics"])}


def _endpoint(setting: str, default: str | None = None) -> str:
    """A validated HTTP(S) URL; errors never include its potentially sensitive contents."""
    endpoint = os.environ.get(setting, default) or ""
    try:
        parsed = urlsplit(endpoint)
        valid = (bool(parsed.hostname) and parsed.username is None and parsed.password is None and not parsed.query
                 and not parsed.fragment and parsed.scheme in ("http", "https") and (parsed.port or 0) >= 0
                 and not has_controls(endpoint) and not any(char.isspace() for char in endpoint))
    except ValueError:
        valid = False
    if not valid:
        raise ObservabilityError(f"{setting} must be a valid HTTP(S) URL without credentials, query, fragment or "
                                 "whitespace")
    return endpoint.rstrip("/")


def _header(setting: str, default: str | None = None) -> str | None:
    value = os.environ.get(setting, default)
    if value is None or not value.strip():
        return None
    if value != value.strip() or has_controls(value) or any(ord(char) > 255 for char in value):
        raise ObservabilityError(f"{setting} must be a valid HTTP header value without control characters")
    return value


def _required(setting: str, default: str | None = None) -> str:
    if (value := _header(setting, default)) is None:
        raise ObservabilityError(f"{setting} is required for this trace destination")
    return value


def _preset(endpoint: str, headers: dict[str, str], native: NativeAttributes) -> OtlpHttpExporter:
    """Explicit credentials and TLS, no ambient settings, no redirects."""
    client = httpx.Client(trust_env=False, follow_redirects=False)
    return OtlpHttpExporter(endpoint, headers, timeout_s=5.0, client=client, native=native)


def langsmith_exporter(config: ObservabilityConfig) -> SpanExporter:
    """LangSmith OTLP using its API key, project, region and optional workspace."""
    del config
    headers = {"x-api-key": _required("LANGSMITH_API_KEY"), "Langsmith-Project": _required("LANGSMITH_PROJECT",
                                                                                            "daydream")}
    if (workspace := _header("LANGSMITH_WORKSPACE_ID")) is not None:
        headers["x-tenant-id"] = workspace
    endpoint = _endpoint("LANGSMITH_ENDPOINT", "https://api.smith.langchain.com")
    return _preset(endpoint + "/otel/v1/traces", headers, _langsmith_attributes)


def honeyhive_exporter(config: ObservabilityConfig) -> SpanExporter:
    """HoneyHive v2 OTLP: deployment URL and a project-scoped API key."""
    del config
    key = _required("HH_API_KEY")
    if not os.environ.get("HH_API_URL"):
        raise ObservabilityError("HH_API_URL is required; use your HoneyHive deployment's API base URL")
    return _preset(_endpoint("HH_API_URL") + "/opentelemetry/v1/traces", {"Authorization": f"Bearer {key}"},
                   _honeyhive_attributes)


def _otel(name: str, default: str | None = None) -> str | None:
    """A trace-signal OTLP setting, else its shared form."""
    return os.environ.get(f"OTEL_EXPORTER_OTLP_TRACES_{name}", os.environ.get(f"OTEL_EXPORTER_OTLP_{name}", default))


def _otlp_settings() -> tuple[str, dict[str, str], float, bool]:
    """Endpoint, headers, timeout seconds and gzip from the standard OTLP environment (HTTP/protobuf only)."""
    def invalid(name: str, rule: str) -> ObservabilityError:
        return ObservabilityError(f"OTEL_EXPORTER_OTLP_TRACES_{name} / OTEL_EXPORTER_OTLP_{name} must be {rule}")

    if _otel("PROTOCOL", "http/protobuf") != "http/protobuf":
        raise invalid("PROTOCOL", "'http/protobuf'; Daydream exports traces over OTLP/HTTP only")
    endpoint = (_endpoint("OTEL_EXPORTER_OTLP_TRACES_ENDPOINT") if "OTEL_EXPORTER_OTLP_TRACES_ENDPOINT" in os.environ
                else _endpoint("OTEL_EXPORTER_OTLP_ENDPOINT", "http://localhost:4318") + "/v1/traces")
    headers: dict[str, str] = {}
    for pair in filter(None, (_otel("HEADERS") or "").strip().split(",")):
        name, separator, value = (part.strip() for part in pair.partition("="))
        if not separator or not name or has_controls(name + value):
            raise invalid("HEADERS", "'key=value' pairs without control characters")
        headers[name] = value
    try:
        timeout = float(_otel("TIMEOUT", "10") or "")
    except ValueError:
        timeout = math.nan
    if not math.isfinite(timeout) or timeout <= 0:
        raise invalid("TIMEOUT", "a finite positive number of seconds")
    if (compression := _otel("COMPRESSION", "none")) not in ("none", "gzip"):
        raise invalid("COMPRESSION", "'none' or 'gzip'")
    return endpoint, headers, timeout, compression == "gzip"


def otlp_exporter(config: ObservabilityConfig) -> SpanExporter:
    """Generic OTLP/HTTP honoring signal-specific and shared OTEL settings, ambient proxy and CA."""
    if any(os.environ.get(name) for name in _CREDENTIAL_PROVIDER_VARS):
        raise ObservabilityError("The private OTLP requests-session credential provider cannot preserve the "
                                 "whole-operation export deadline; configure explicit OTLP headers, CA, client "
                                 "certificate, endpoint or proxy settings instead")
    endpoint, headers, timeout, gzip_body = _otlp_settings()
    certificate, client_cert, client_key = _otel("CERTIFICATE"), _otel("CLIENT_CERTIFICATE"), _otel("CLIENT_KEY")
    if client_cert and not client_key:
        raise ObservabilityError("A client certificate requires its client key")
    with diagnostic_scope(PrivacyPolicy(capture_content=config.capture_content)):
        verify: ssl.SSLContext | bool = True
        if certificate is not None or client_cert is not None:
            verify = ssl.create_default_context(cafile=certificate)
            if client_cert is not None:
                verify.load_cert_chain(client_cert, client_key)
        client = httpx.Client(verify=verify, trust_env=True, follow_redirects=False)
    return OtlpHttpExporter(endpoint, headers, timeout_s=timeout, gzip_body=gzip_body, client=client)


def _copy_span(span: ReadableSpan, additions: Mapping[str, AttributeValue]) -> ReadableSpan:
    """Clone a span with vendor attributes added, keeping bounded containers and dropped counts."""
    original = getattr(span, "_attributes", None)
    attributes: BoundedAttributes | dict[str, AttributeValue] = {**(span.attributes or {}), **additions}
    if isinstance(original, BoundedAttributes):
        attributes = BoundedAttributes(maxlen=max(original.maxlen or 0, len(original) + len(additions)),
                                       attributes={**original, **additions}, immutable=False)
        attributes.dropped = original.dropped
    return ReadableSpan(name=span.name, context=span.context, parent=span.parent, resource=span.resource,
                        attributes=attributes, events=getattr(span, "_events", span.events),
                        links=getattr(span, "_links", span.links), kind=span.kind, status=span.status,
                        start_time=span.start_time, end_time=span.end_time,
                        instrumentation_scope=span.instrumentation_scope)


#: Structural aggregates are chains in every vendor's native vocabulary; tool calls are tool events.
_EVENT_TYPES = {"run": "chain", "step": "chain", "agent": "chain", "attempt": "chain", "tool": "tool"}
_INPUT, _OUTPUT, _COST = "gen_ai.usage.input_tokens", "gen_ai.usage.output_tokens", "gen_ai.usage.cost"
_CACHE_READ, _CACHE_WRITE = "gen_ai.usage.cache_read.input_tokens", "gen_ai.usage.cache_creation.input_tokens"
_REASONING = "gen_ai.usage.reasoning.output_tokens"
_HONEYHIVE_USAGE = {_INPUT: "prompt_tokens", _OUTPUT: "completion_tokens", _COST: "cost",
                    _CACHE_READ: "cache_read_input_tokens", _CACHE_WRITE: "cache_write_input_tokens",
                    _REASONING: "reasoning_tokens"}
#: LangSmith usage metadata: top-level keys, then grouped token details.
_LANGSMITH_USAGE = {
    "": {_INPUT: "input_tokens", _OUTPUT: "output_tokens", "gen_ai.usage.total_tokens": "total_tokens",
           _COST: "total_cost"},
    "input_token_details": {_CACHE_READ: "cache_read", _CACHE_WRITE: "cache_creation"},
    "output_token_details": {_REASONING: "reasoning"}}


def _renamed(attributes: Mapping[str, AttributeValue], names: Mapping[str, str]) -> dict[str, AttributeValue]:
    return {native: attributes[portable] for portable, native in names.items() if portable in attributes}


def _honeyhive_attributes(attributes: dict[str, AttributeValue]) -> dict[str, AttributeValue]:
    """HoneyHive event types, session identity and billed metadata."""
    kind = attributes.get("daydream.span.kind")
    added: dict[str, AttributeValue] = {"honeyhive_event_type": _EVENT_TYPES.get(str(kind), "chain")}
    if session_id := attributes.get("traceloop.association.properties.session_id") or attributes.get(
            "daydream.run.id"):
        added.update({"honeyhive.session_id": session_id, "honeyhive.session_auto_create": True,
                      "honeyhive.session_name": f"daydream.{attributes.get('daydream.flow', 'run')}"})
    if kind == "attempt":
        added.update({f"honeyhive_metadata.{key}": value
                      for key, value in _renamed(attributes, _HONEYHIVE_USAGE).items()})
    return added


def _langsmith_attributes(attributes: dict[str, AttributeValue]) -> dict[str, AttributeValue]:
    """LangSmith run types, agent role and usage metadata."""
    kind = attributes.get("daydream.span.kind")
    added: dict[str, AttributeValue] = {"langsmith.span.kind": _EVENT_TYPES.get(str(kind), "chain")}
    if kind == "agent" and (role := attributes.get("daydream.agent.role")) in ("root", "subagent"):
        added["langsmith.metadata.ls_agent_type"] = role
    if kind == "attempt":
        added["langsmith.metadata.invocation_aggregate"] = True
        groups = {group: renamed for group, names in _LANGSMITH_USAGE.items()
                  if (renamed := _renamed(attributes, names))}
        usage: dict[str, object] = {**groups.pop("", {}), **groups}
        if usage:
            added["langsmith.usage_metadata"] = json.dumps(usage, separators=(",", ":"))
    return added


#: Built-in destination factories by name; the runtime imports this module only when a run selects one.
EXPORTER_FACTORIES = {"langsmith": langsmith_exporter, "honeyhive": honeyhive_exporter, "otlp": otlp_exporter}
