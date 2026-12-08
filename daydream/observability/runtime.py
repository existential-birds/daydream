"""Per-run provider ownership, context propagation and bounded cleanup."""

from __future__ import annotations

import importlib
import inspect
import logging
import os
import threading
import uuid
from contextlib import contextmanager
from contextvars import ContextVar
from importlib.metadata import version
from typing import TYPE_CHECKING, TypedDict

import anyio
from opentelemetry.metrics import NoOpMeterProvider
from opentelemetry.sdk.resources import Resource
from opentelemetry.sdk.trace import ReadableSpan, SpanLimits, SpanProcessor, TracerProvider
from opentelemetry.sdk.trace.export import BatchSpanProcessor, SpanExporter, SpanExportResult

from daydream.observability.config import ObservabilityConfig, ObservabilityError, TraceExporterFactory
from daydream.observability.privacy import (
    RESOURCE_DIAGNOSTIC,
    PrivacyPolicy,
    ResourceParseError,
    diagnostic_scope,
    parse_operator_resource_attributes,
    sanitize_operator_resource_attributes,
)

if TYPE_CHECKING:
    from collections.abc import Iterator, Mapping, Sequence
    from types import TracebackType

    from daydream.observability.spans import SpanScope

_logger = logging.getLogger(__name__)
_active_session: ContextVar[TraceSession | None] = ContextVar("daydream_trace_session", default=None)
#: The Daydream field contract revision recorded as a resource attribute. It pins the checked-in
#: semconv fixture manifest's source commit; the upstream schema URL is a documented omission.
CONTRACT_VERSION = "94f432d"
_MISSING_DEPENDENCIES = (
    "Tracing dependencies are missing or incompatible. From the Daydream clone, run "
    "'uv tool install --reinstall --editable .' to refresh the installed command, "
    "or use 'uv run daydream ...' to run with the project's dependencies. "
    "If the error persists, check 'command -v daydream' for an older installation on PATH."
)


def _lazy_exporter(name: str) -> TraceExporterFactory:
    """Import exporter transports only when a run selects them."""

    def build(config: ObservabilityConfig) -> SpanExporter:
        exporters = importlib.import_module("daydream.observability.exporters")
        factory: TraceExporterFactory = exporters.EXPORTER_FACTORIES[name]
        return factory(config)

    return build


#: Built-in destinations; merely naming them never initializes tracing or reads credentials.
BUILTIN_TRACE_EXPORTERS: Mapping[str, TraceExporterFactory] = {
    name: _lazy_exporter(name) for name in ("langsmith", "honeyhive", "otlp")
}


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
    """Return the owned provider for this asynchronous run, if enabled."""
    return _active_session.get()


@contextmanager
def bind_session(session: TraceSession | None) -> Iterator[None]:
    """Make *session* (or explicit off) the current run's tracing session."""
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

    def __init__(self, exporter: SpanExporter, policy: PrivacyPolicy, name: str = "") -> None:
        self.exporter, self.policy, self.name = exporter, policy, name
        self.received = self.failed = 0
        self._shutdown = False

    def export(self, spans: Sequence[ReadableSpan]) -> SpanExportResult:
        self.received += len(spans)
        result = SpanExportResult.FAILURE
        with diagnostic_scope(self.policy), Contained("Trace exporter raised an exception; review execution continues"):
            result = self.exporter.export(spans)
            if result != SpanExportResult.SUCCESS:
                _logger.warning("Trace export failed; review execution continues")
        if result != SpanExportResult.SUCCESS:
            self.failed += len(spans)
        return result

    def delivery(self, ended: int) -> DeliveryReport:
        """Spans this destination never received (queue drops, unflushed) or did not get acknowledged."""
        report: DeliveryReport = {"destination": self.name, "ended": ended, "dropped": max(0, ended - self.received),
                                  "failed": self.failed}
        snapshot = getattr(self.exporter, "delivery_snapshot", None)
        if callable(snapshot):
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

    def __init__(self, config: ObservabilityConfig, *, cleanup_timeout_s: float = 10) -> None:
        self.policy = PrivacyPolicy(capture_content=config.capture_content)
        self.run_id = str(uuid.uuid4())
        self.root_scope: SpanScope | None = None
        self.cleanup_timeout_s = cleanup_timeout_s
        self._closed = False
        self._remote: list[_SafeExporter] = []
        self._ended = _EndedSpans()
        #: Per-destination delivery once the session closes; ``None`` when cleanup outlived its deadline.
        self.delivery: list[DeliveryReport] | None = []
        # Hydration must not inherit ambient OTEL_SPAN_ATTRIBUTE_VALUE_LENGTH_LIMIT.
        limits = SpanLimits(max_attributes=512, max_span_attributes=512, max_events=100000,
                            max_attribute_length=SpanLimits.UNSET, max_span_attribute_length=SpanLimits.UNSET,
                            max_event_attributes=128)
        self.provider = TracerProvider(resource=self._build_resource(config), shutdown_on_exit=False,
                                       span_limits=limits)
        self.tracer = self.provider.get_tracer("daydream", version("daydream"))

    def _build_resource(self, config: ObservabilityConfig) -> Resource:
        """Build from declared sources, bypassing ambient SDK resource detectors.

        Malformed operator attributes are discarded together. Application identity wins
        reserved-key collisions, except a valid operator service.instance.id survives.
        """
        attributes: dict[str, str] = {"service.instance.id": self.run_id}
        with diagnostic_scope(self.policy):
            try:
                operator = parse_operator_resource_attributes(os.environ.get("OTEL_RESOURCE_ATTRIBUTES", ""))
            except ResourceParseError:
                _logger.warning(RESOURCE_DIAGNOSTIC)
            else:
                attributes.update(sanitize_operator_resource_attributes(operator, self.policy))
        return Resource({**attributes,
                         "service.name": self.policy.text(config.service_name),
                         "service.version": version("daydream"),
                         # SDK identity from the OTel resource spec's SDK-provided defaults.
                         "telemetry.sdk.name": "opentelemetry", "telemetry.sdk.language": "python",
                         "telemetry.sdk.version": version("opentelemetry-sdk"),
                         "daydream.observability.contract.version": CONTRACT_VERSION})

    def _open(self, name: str, factory: TraceExporterFactory, config: ObservabilityConfig) -> _SafeExporter:
        try:
            raw_exporter: object = factory(config)
        except Exception as exc:  # noqa: BLE001 - a factory failure is reported by type, never by its text
            detail = self.policy.text(str(exc)) if isinstance(exc, ObservabilityError) else type(exc).__name__
            raise ObservabilityError(f"Trace exporter '{name}': {detail}") from None
        if not isinstance(raw_exporter, SpanExporter):
            if inspect.iscoroutine(raw_exporter):
                raw_exporter.close()
            raise ObservabilityError(f"Trace exporter '{name}' must return an OpenTelemetry SpanExporter")
        return _SafeExporter(raw_exporter, self.policy, name)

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
            for name in config.destinations:
                exporter = self._open(name, available[name], config)
                if not self._remote:
                    self.provider.add_span_processor(self._ended)
                self._remote.append(exporter)
                # The same owned processor in CLI/notebooks, with no ambient context callbacks or internal metrics.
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
                            "background; local evidence is unaffected" if self._remote else
                            "Trace cleanup exceeded its deadline; cleanup continues in the background")
            return
        self.delivery = [exporter.delivery(self._ended.count) for exporter in self._remote]
        for report in self.delivery:
            undelivered = report["dropped"] + report["failed"] + (report.get("rejected") or 0)
            if undelivered or report.get("unverified"):
                _logger.warning(
                    "Remote trace delivery to %s is incomplete: %d of %d spans dropped before export, %d failed, "
                    "%s rejected, %s unverified; local evidence is unaffected",
                    report["destination"], report["dropped"], report["ended"], report["failed"],
                    report.get("rejected", 0), report.get("unverified", 0))
