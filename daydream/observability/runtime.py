"""Per-run provider ownership, the content and diagnostic privacy boundary, and bounded cleanup."""

from __future__ import annotations

import functools
import importlib
import inspect
import json
import logging
import os
import re
import threading
import traceback
import uuid
from contextlib import contextmanager
from contextvars import ContextVar
from importlib.metadata import version
from typing import TYPE_CHECKING, TypedDict
from urllib.parse import unquote_to_bytes

import anyio
from opentelemetry.context import Context
from opentelemetry.metrics import NoOpMeterProvider
from opentelemetry.sdk.resources import Resource
from opentelemetry.sdk.trace import ReadableSpan, SpanLimits, SpanProcessor, TracerProvider
from opentelemetry.sdk.trace.export import BatchSpanProcessor, SpanExporter, SpanExportResult
from opentelemetry.sdk.trace.id_generator import IdGenerator, RandomIdGenerator
from opentelemetry.trace import NonRecordingSpan, SpanContext, TraceFlags, set_span_in_context

import daydream
from daydream.evidence.steps import valid_ttft_ns
from daydream.observability.config import ObservabilityConfig, ObservabilityError, TraceExporterFactory, has_controls
from daydream.redaction import environment_secrets, redact

if TYPE_CHECKING:
    from collections.abc import Iterable, Iterator, Mapping, Sequence
    from types import TracebackType

    from pydantic import JsonValue

    from daydream.evidence.accumulator import AttemptAccumulator
    from daydream.evidence.models import JsonObject
    from daydream.observability.spans import SpanScope

_logger = logging.getLogger(__name__)
_active_session: ContextVar[TraceSession | None] = ContextVar("daydream_trace_session", default=None)
_diagnostic_policy: ContextVar[PrivacyPolicy | None] = ContextVar("daydream_telemetry_diagnostics", default=None)
#: The Daydream field contract revision recorded as a resource attribute; it pins the checked-in
#: semconv fixture manifest's source commit.
CONTRACT_VERSION = "94f432d"
_MISSING_DEPENDENCIES = (
    "Tracing dependencies are missing or incompatible. From the Daydream clone, run "
    "'uv tool install --reinstall --editable .' to refresh the installed command, "
    "or use 'uv run daydream ...' to run with the project's dependencies. "
    "If the error persists, check 'command -v daydream' for an older installation on PATH.")
#: Resource keys whose values are credentials: the key is kept, the value replaced before export.
_RESOURCE_SECRET_KEY = re.compile(r"api[_-]?key|auth|token|secret|passw(or)?d|credential|bearer|private[_-]?key", re.I)
_RESOURCE_DIAGNOSTIC = ("OTEL_RESOURCE_ATTRIBUTES ignored: malformed, invalid, or duplicate operator resource "
                        "settings; using Daydream defaults")
_TRACEPARENT = re.compile(r"^00-([0-9a-f]{32})-([0-9a-f]{16})-([0-9a-f]{2})$")
_TRACE_ID = re.compile(r"^[0-9a-f]{32}$")


class _TelemetryIdGenerator(IdGenerator):
    """Seed the owned root trace from the caller's trace ID; every span ID stays freshly generated."""

    def __init__(self, trace_id: int | None) -> None:
        self._trace_id = trace_id
        self._random = RandomIdGenerator()

    def generate_trace_id(self) -> int:
        return self._random.generate_trace_id() if self._trace_id is None else self._trace_id

    def generate_span_id(self) -> int:
        return self._random.generate_span_id()


_GENERATION_KEYS = ("ttft_ns", "upstream_provider", "response_status")


def _generation_entry(step: JsonObject) -> JsonObject | None:
    extra = step.get("extra")
    if step.get("source") != "agent" or not isinstance(extra, dict):
        return None
    entry = extra.get("generation")
    return entry if isinstance(entry, dict) else None


def _ttft_fallback(attempt: AttemptAccumulator) -> int | None:
    observed = getattr(attempt, "ttft_ns", ())
    return valid_ttft_ns(observed[-1]) if isinstance(observed, (list, tuple)) and observed else None


def _generation_value(key: str, value: JsonValue) -> JsonValue:
    return valid_ttft_ns(value) if key == "ttft_ns" else value


def _add_generation(generation: JsonObject, entry: JsonObject, *, overwrite: bool) -> None:
    for key in _GENERATION_KEYS:
        value = _generation_value(key, entry.get(key))
        if value is not None and (overwrite or key not in generation):
            generation[key] = value


def _generation_from_steps(steps: Iterable[JsonObject]) -> JsonObject:
    generation: JsonObject = {}
    for step in steps:
        if (entry := _generation_entry(step)) is not None:
            _add_generation(generation, entry, overwrite=False)
    return generation


def last_generation(attempt: AttemptAccumulator) -> JsonObject:
    """The last observed non-null value of each exported generation field across agent turns."""
    generation = _generation_from_steps(reversed(attempt.steps))
    _add_generation(generation, attempt.generation, overwrite=True)
    if (fallback := _ttft_fallback(attempt)) is not None:
        generation["ttft_ns"] = fallback
    return generation


def _telemetry_trace_id(telemetry: object) -> int | None:
    value = getattr(telemetry, "trace_id", None)
    if not isinstance(value, str) or _TRACE_ID.fullmatch(value) is None or value == "0" * 32:
        return None
    return int(value, 16)


def _telemetry_remote_parent(telemetry: object) -> SpanContext | None:
    value = getattr(telemetry, "traceparent", None)
    if not isinstance(value, str) or (match := _TRACEPARENT.fullmatch(value)) is None:
        return None
    trace_id, span_id, flags = (int(part, 16) for part in match.groups())
    if trace_id == 0 or span_id == 0:
        return None
    return SpanContext(trace_id=trace_id, span_id=span_id, is_remote=True, trace_flags=TraceFlags(flags))


class PrivacyPolicy:
    """Redact structured secrets and literal credentials known to the operator."""

    def __init__(self, *, capture_content: bool = True, environ: Mapping[str, str] | None = None) -> None:
        self.capture_content = capture_content
        self._secrets = environment_secrets(os.environ if environ is None else environ)

    def text(self, value: str) -> str:
        return redact(value, literals=self._secrets).value

    def value(self, value: object) -> JsonValue:
        """A JSON-safe sanitized copy; serialization (never repr) rejects arbitrary objects and cycles."""
        try:
            plain: JsonValue = json.loads(json.dumps(value, allow_nan=False))
        except (TypeError, ValueError, RecursionError):
            return "[UNSERIALIZABLE]"
        return redact(plain, literals=self._secrets).value

    def json(self, value: object) -> str:
        return json.dumps(self.value(value), ensure_ascii=False, separators=(",", ":"))


def _safe_message(record: logging.LogRecord, policy: PrivacyPolicy) -> str:
    if not policy.capture_content:
        return "Telemetry transport diagnostic (content capture disabled)"
    try:
        message = record.getMessage()
        if record.exc_info:
            message += "\n" + "".join(traceback.format_exception(*record.exc_info))
        if record.stack_info:
            message += "\n" + record.stack_info
    except Exception:  # noqa: BLE001 - an unformattable diagnostic must not escape raw
        return "Telemetry diagnostic could not be formatted safely"
    return policy.text(message)


@functools.cache
def _install_diagnostic_boundary() -> None:
    previous = logging.getLogRecordFactory()

    def factory(*args: object, **kwargs: object) -> logging.LogRecord:
        record = previous(*args, **kwargs)
        policy = _diagnostic_policy.get()
        if policy is not None and record.name.startswith(("opentelemetry", "traceloop", "requests", "urllib3")):
            record.msg, record.args = _safe_message(record, policy), ()
            record.exc_info = record.exc_text = record.stack_info = None
        return record

    logging.setLogRecordFactory(factory)


@contextmanager
def diagnostic_scope(policy: PrivacyPolicy) -> Iterator[None]:
    """Sanitize only telemetry logs emitted in this operation/thread's context."""
    _install_diagnostic_boundary()
    token = _diagnostic_policy.set(policy)
    try:
        yield
    finally:
        _diagnostic_policy.reset(token)


def _decoded(text: str) -> str:
    """Strict OTel percent-decoding as UTF-8 without control characters."""
    if re.search(r"%(?![0-9A-Fa-f]{2})", text):
        raise ValueError
    decoded = unquote_to_bytes(text).decode("utf-8")
    if has_controls(decoded):
        raise ValueError
    return decoded


def _operator_resource(policy: PrivacyPolicy) -> dict[str, str]:
    """Sanitized ``OTEL_RESOURCE_ATTRIBUTES``; any malformed pair, escape, empty or duplicate key drops them all."""
    attributes: dict[str, str] = {}
    for pair in filter(None, os.environ.get("OTEL_RESOURCE_ATTRIBUTES", "").split(",")):
        key, separator, value = pair.partition("=")
        decoded = _decoded(key)
        if not separator or not decoded or decoded in attributes:
            raise ValueError
        attributes[decoded] = _decoded(value)
    safe = {policy.text(key): value for key, value in attributes.items()}
    return {key: "[REDACTED_CREDENTIAL]" if _RESOURCE_SECRET_KEY.search(key) else policy.text(value)
            for key, value in safe.items()}


def _lazy_exporter(name: str) -> TraceExporterFactory:
    def build(config: ObservabilityConfig) -> SpanExporter:
        factory: TraceExporterFactory = importlib.import_module(
            "daydream.observability.exporters").EXPORTER_FACTORIES[name]
        return factory(config)

    return build


#: Built-in destinations; merely naming them never imports transports or reads credentials.
BUILTIN_TRACE_EXPORTERS: Mapping[str, TraceExporterFactory] = {
    name: _lazy_exporter(name) for name in ("langsmith", "honeyhive", "otlp")}


class Contained:
    """Contain an extension, exporter or SDK failure as one warning; tracing never changes execution."""

    def __init__(self, warning: str) -> None:
        self.warning = warning

    def __enter__(self) -> None:
        return None

    def __exit__(self, _type: type[BaseException] | None, exc: BaseException | None, _tb: TracebackType | None,
                 ) -> bool:
        if isinstance(exc, Exception):
            _logger.warning(self.warning)
            return True
        return False


def current_session() -> TraceSession | None:
    """The owned provider for this asynchronous run, if enabled."""
    return _active_session.get()


@contextmanager
def bind_session(session: TraceSession | None) -> Iterator[None]:
    token = _active_session.set(session)
    try:
        yield
    finally:
        _active_session.reset(token)


def current_run_trace_id() -> str | None:
    """Identify the locally created owned root, independently of export delivery."""
    session = current_session()
    span = None if session is None or session.root_scope is None else session.root_scope.span
    context = None
    with Contained("Trace identity is unavailable; capture continues without it"):
        context = None if span is None else span.get_span_context()
    if context is None or not context.is_valid or not 0 < context.trace_id < (1 << 128):
        return None
    return format(context.trace_id, "032x")


class _EndedSpans(SpanProcessor):
    """Count every span that ended while remote destinations were attached."""

    def __init__(self) -> None:
        self.count = 0
        self._lock = threading.Lock()

    def on_end(self, span: ReadableSpan) -> None:
        del span
        with self._lock:
            self.count += 1


class DeliveryReport(TypedDict, total=False):
    """One destination's delivery after cleanup: spans dropped before export, failed, rejected, unverified."""

    destination: str
    ended: int
    dropped: int
    failed: int
    rejected: int
    unverified: int | None


class _SafeExporter(SpanExporter):
    """Contain extension and SDK failures, sanitize their worker diagnostics, and count delivery."""

    def __init__(self, exporter: SpanExporter, policy: PrivacyPolicy, name: str) -> None:
        self.exporter, self.policy, self.name = exporter, policy, name
        self.received = self.failed = 0
        self._shutdown = False

    def export(self, spans: Sequence[ReadableSpan]) -> SpanExportResult:
        self.received += len(spans)
        result = SpanExportResult.FAILURE
        with diagnostic_scope(self.policy), Contained("Trace exporter raised an exception; review execution continues"):
            if (result := self.exporter.export(spans)) != SpanExportResult.SUCCESS:
                _logger.warning("Trace export failed; review execution continues")
        if result != SpanExportResult.SUCCESS:
            self.failed += len(spans)
        return result

    def delivery(self, ended: int) -> DeliveryReport:
        report: DeliveryReport = {"destination": self.name, "ended": ended, "dropped": max(0, ended - self.received),
                                  "failed": self.failed}
        if callable(snapshot := getattr(self.exporter, "delivery_snapshot", None)):
            report["unverified"] = None
            with Contained("Trace delivery ledger is unavailable"):
                ledger = snapshot()
                report["rejected"], report["unverified"] = ledger.get("rejected", 0), ledger.get("unverified", 0)
        return report

    def force_flush(self, timeout_millis: int = 30000) -> bool:
        with diagnostic_scope(self.policy), Contained("Trace exporter flush failed"):
            return self.exporter.force_flush(timeout_millis)
        return False

    def shutdown(self) -> None:
        if not self._shutdown:
            self._shutdown = True
            with diagnostic_scope(self.policy), Contained("Trace exporter shutdown failed"):
                self.exporter.shutdown()


class TraceSession:
    """One owned OTel provider; never installs globals or automatic instrumentors."""

    def __init__(self, config: ObservabilityConfig, *, cleanup_timeout_s: float = 10,
                 telemetry: object | None = None) -> None:
        self.policy = PrivacyPolicy(capture_content=config.capture_content)
        self.run_id = str(uuid.uuid4())
        self.root_scope: SpanScope | None = None
        self.cleanup_timeout_s = cleanup_timeout_s
        self.root_parent = _telemetry_remote_parent(telemetry)
        self._closed = False
        self._remote: list[_SafeExporter] = []
        self._ended = _EndedSpans()
        #: Per-destination delivery once the session closes; ``None`` when cleanup outlived its deadline.
        self.delivery: list[DeliveryReport] | None = []
        # Hydration must not inherit ambient OTEL_SPAN_ATTRIBUTE_VALUE_LENGTH_LIMIT.
        limits = SpanLimits(max_attributes=512, max_span_attributes=512, max_events=100000,
                            max_attribute_length=SpanLimits.UNSET, max_span_attribute_length=SpanLimits.UNSET,
                            max_event_attributes=128)
        self.provider = TracerProvider(resource=self._resource(config), shutdown_on_exit=False,
                                       id_generator=_TelemetryIdGenerator(_telemetry_trace_id(telemetry)),
                                       span_limits=limits)
        self.tracer = self.provider.get_tracer("daydream", daydream.__version__)

    def root_context(self) -> Context:
        """A fresh owned root context: never ambient, with only an explicit traceparent as remote parent."""
        if self.root_parent is None:
            return Context()
        return set_span_in_context(NonRecordingSpan(self.root_parent), Context())

    def _resource(self, config: ObservabilityConfig) -> Resource:
        """Declared sources only (no ambient detectors); application identity wins reserved keys except
        a valid operator ``service.instance.id``."""
        attributes = {"service.instance.id": self.run_id}
        with diagnostic_scope(self.policy):
            try:
                attributes.update(_operator_resource(self.policy))
            except ValueError:  # UnicodeDecodeError included
                _logger.warning(_RESOURCE_DIAGNOSTIC)
        return Resource({**attributes, "service.name": self.policy.text(config.service_name),
                         "service.version": daydream.__version__, "telemetry.sdk.name": "opentelemetry",
                         "telemetry.sdk.language": "python", "telemetry.sdk.version": version("opentelemetry-sdk"),
                         "daydream.observability.contract.version": CONTRACT_VERSION})

    def _open(self, name: str, factory: TraceExporterFactory, config: ObservabilityConfig) -> _SafeExporter:
        try:
            exporter: object = factory(config)
        except Exception as exc:  # noqa: BLE001 - a factory failure is reported by type, never by its text
            detail = self.policy.text(str(exc)) if isinstance(exc, ObservabilityError) else type(exc).__name__
            raise ObservabilityError(f"Trace exporter '{name}': {detail}") from None
        if not isinstance(exporter, SpanExporter):
            if inspect.iscoroutine(exporter):
                exporter.close()
            raise ObservabilityError(f"Trace exporter '{name}' must return an OpenTelemetry SpanExporter")
        return _SafeExporter(exporter, self.policy, name)

    def configure(self, config: ObservabilityConfig, exporters: Mapping[str, TraceExporterFactory]) -> None:
        """Resolve all names before opening any exporter; retain cleanup ownership."""
        available = {**BUILTIN_TRACE_EXPORTERS, **exporters}
        if unknown := next((name for name in config.destinations if name not in available), None):
            raise ObservabilityError(f"Unknown trace exporter '{unknown}'")
        with diagnostic_scope(self.policy):
            try:
                importlib.import_module("daydream.observability.exporters")
            except ImportError:
                raise ObservabilityError(_MISSING_DEPENDENCIES) from None
            self.provider.add_span_processor(self._ended)
            for name in config.destinations:
                self._remote.append(exporter := self._open(name, available[name], config))
                # No ambient context callbacks or internal metrics.
                self.provider.add_span_processor(BatchSpanProcessor(exporter, meter_provider=NoOpMeterProvider()))

    def _cleanup(self) -> None:
        with diagnostic_scope(self.policy):
            with Contained("Trace processor flush failed"):
                self.provider.force_flush(timeout_millis=max(1, int(self.cleanup_timeout_s * 1000)))
            with Contained("Trace processor shutdown failed"):
                self.provider.shutdown()

    async def close(self) -> None:
        """Bound waiting once; a worker owns eventual exactly-once shutdown."""
        if self._closed:
            return
        self._closed = True
        with anyio.move_on_after(self.cleanup_timeout_s, shield=True) as deadline:
            await anyio.to_thread.run_sync(self._cleanup, abandon_on_cancel=True)
        if deadline.cancel_called:
            self.delivery = None
            _logger.warning("Remote trace delivery is unknown: cleanup exceeded its deadline and continues in the "
                            "background; local evidence is unaffected")
            return
        self.delivery = [exporter.delivery(self._ended.count) for exporter in self._remote]
        for report in self.delivery:
            if report["dropped"] + report["failed"] + report.get("rejected", 0) or report.get("unverified"):
                _logger.warning(
                    "Remote trace delivery to %s is incomplete: %d of %d spans dropped before export, %d failed, "
                    "%s rejected, %s unverified; local evidence is unaffected",
                    report["destination"], report["dropped"], report["ended"], report["failed"],
                    report.get("rejected", 0), report.get("unverified", 0))
