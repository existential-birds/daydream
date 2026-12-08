"""Per-run provider ownership, context propagation and bounded cleanup."""

from __future__ import annotations

import importlib
import inspect
import logging
import os
import threading
import uuid
from collections.abc import Iterator, Mapping, Sequence
from contextlib import contextmanager
from contextvars import ContextVar
from importlib.metadata import version
from typing import TYPE_CHECKING, Any

import anyio
from opentelemetry.metrics import NoOpMeterProvider
from opentelemetry.sdk.resources import Resource
from opentelemetry.sdk.trace import ReadableSpan, SpanLimits, SpanProcessor, TracerProvider
from opentelemetry.sdk.trace.export import BatchSpanProcessor, SpanExporter, SpanExportResult

from daydream.observability.config import (
    ObservabilityConfig,
    ObservabilityError,
    TraceExporterFactory,
)
from daydream.observability.privacy import (
    RESOURCE_DIAGNOSTIC,
    PrivacyPolicy,
    diagnostic_scope,
    parse_operator_resource_attributes,
    sanitize_operator_resource_attributes,
)

if TYPE_CHECKING:
    from daydream.observability.spans import SpanScope

_logger = logging.getLogger(__name__)
_active_session: ContextVar[TraceSession | None] = ContextVar("daydream_trace_session", default=None)

#: SDK identity from the OTel resource spec's SDK-provided defaults; the pinned
#: distribution version comes from importlib.metadata, never an invented value.
_SDK_NAME = "opentelemetry"
_SDK_LANGUAGE = "python"

#: The Daydream field contract revision recorded as a resource attribute. It
#: pins the checked-in semconv fixture manifest's source commit; the upstream
#: schema URL is a documented omission (dev snapshot, not a released schema).
CONTRACT_VERSION = "94f432d"


def _lazy_exporter(name: str) -> TraceExporterFactory:
    """Import exporter transports only when a run selects them."""

    def build(config: ObservabilityConfig) -> SpanExporter:
        factory: TraceExporterFactory = getattr(importlib.import_module("daydream.observability.exporters"),
                                                f"{name}_exporter")
        return factory(config)

    return build


#: Built-in destinations; merely naming them never initializes tracing or reads credentials.
BUILTIN_TRACE_EXPORTERS: Mapping[str, TraceExporterFactory] = {
    name: _lazy_exporter(name) for name in ("langsmith", "honeyhive", "otlp")
}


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
    try:
        session = current_session()
        root = None if session is None else session.root_scope
        if root is not None and root.span is not None:
            context = root.span.get_span_context()
            if context.is_valid and 0 < context.trace_id < (1 << 128):
                return format(context.trace_id, "032x")
    except Exception:
        # Tracing is optional; an unavailable identity must not prevent capture.
        pass
    return None


class _EndedSpans(SpanProcessor):
    """Count every span that ended while remote destinations were attached."""

    def __init__(self) -> None:
        self.count = 0
        self._lock = threading.Lock()

    def on_end(self, span: ReadableSpan) -> None:
        with self._lock:
            self.count += 1


class _SafeExporter(SpanExporter):
    """Contain extension and SDK failures, sanitize their worker diagnostics, and count delivery."""

    def __init__(self, exporter: SpanExporter, policy: PrivacyPolicy, name: str = "") -> None:
        self.exporter = exporter
        self.policy = policy
        self.name = name
        self.received = 0
        self.failed = 0
        self._shutdown = False

    def export(self, spans: Sequence[ReadableSpan]) -> SpanExportResult:
        self.received += len(spans)
        with diagnostic_scope(self.policy):
            try:
                result = self.exporter.export(spans)
                if result != SpanExportResult.SUCCESS:
                    self.failed += len(spans)
                    _logger.warning("Trace export failed; review execution continues")
                return result
            except Exception:
                self.failed += len(spans)
                _logger.warning("Trace exporter raised an exception; review execution continues")
                return SpanExportResult.FAILURE

    def delivery(self, ended: int) -> dict[str, Any]:
        """Spans this destination never received (queue drops, unflushed) or did not get acknowledged."""
        report: dict[str, Any] = {"destination": self.name, "ended": ended, "dropped": max(0, ended - self.received),
                                  "failed": self.failed}
        snapshot = getattr(self.exporter, "delivery_snapshot", None)
        if callable(snapshot):
            try:
                ledger = snapshot()
                report.update(rejected=ledger.get("rejected", 0), unverified=ledger.get("unverified", 0))
            except Exception:
                report["unverified"] = None
        return report

    def force_flush(self, timeout_millis: int = 30000) -> bool:
        with diagnostic_scope(self.policy):
            try:
                return self.exporter.force_flush(timeout_millis)
            except Exception:
                _logger.warning("Trace exporter flush failed")
                return False

    def shutdown(self) -> None:
        if self._shutdown:
            return
        self._shutdown = True
        with diagnostic_scope(self.policy):
            try:
                self.exporter.shutdown()
            except Exception:
                _logger.warning("Trace exporter shutdown failed")


class TraceSession:
    """One owned OTel provider; never installs globals or automatic instrumentors."""

    def __init__(self, config: ObservabilityConfig, *, cleanup_timeout_s: float = 10) -> None:
        self.policy = PrivacyPolicy(capture_content=config.capture_content)
        self.run_id = str(uuid.uuid4())
        self.root_scope: SpanScope | None = None
        self.cleanup_timeout_s = cleanup_timeout_s
        self._closed = False
        self._unowned: list[_SafeExporter] = []
        self._remote: list[_SafeExporter] = []
        self._ended = _EndedSpans()
        #: Per-destination delivery once the session closes; ``None`` when cleanup outlived its deadline.
        self.delivery: list[dict[str, Any]] | None = []
        self.provider = TracerProvider(
            resource=self._build_resource(config),
            shutdown_on_exit=False,
            # Hydration must not inherit ambient OTEL_SPAN_ATTRIBUTE_VALUE_LENGTH_LIMIT.
            span_limits=SpanLimits(
                max_attributes=512,
                max_span_attributes=512,
                max_events=100000,
                max_attribute_length=SpanLimits.UNSET,
                max_span_attribute_length=SpanLimits.UNSET,
                max_event_attributes=128,
            ),
        )
        self.tracer = self.provider.get_tracer("daydream", version("daydream"))

    def _build_resource(self, config: ObservabilityConfig) -> Resource:
        """Build from declared sources, bypassing ambient SDK resource detectors.

        Malformed operator attributes are discarded together. Application identity wins
        reserved-key collisions, except a valid operator service.instance.id survives.
        """
        attributes: dict[str, str] = {}
        raw = os.environ.get("OTEL_RESOURCE_ATTRIBUTES", "")
        with diagnostic_scope(self.policy):
            try:
                operator = parse_operator_resource_attributes(raw)
            except Exception:
                _logger.warning(RESOURCE_DIAGNOSTIC)
            else:
                attributes.update(sanitize_operator_resource_attributes(operator, self.policy))
        reserved_overrides = {
            "service.name": self.policy.text(config.service_name),
            "service.version": version("daydream"),
            "telemetry.sdk.name": _SDK_NAME,
            "telemetry.sdk.language": _SDK_LANGUAGE,
            "telemetry.sdk.version": version("opentelemetry-sdk"),
            "daydream.observability.contract.version": CONTRACT_VERSION,
        }
        for key, value in reserved_overrides.items():
            attributes.pop(key, None)
            attributes[key] = value
        if "service.instance.id" not in attributes:
            attributes["service.instance.id"] = self.run_id
        return Resource(attributes)

    def configure(self, config: ObservabilityConfig, exporters: Mapping[str, TraceExporterFactory]) -> None:
        """Resolve all names before opening any exporter; retain cleanup ownership."""
        available = {**BUILTIN_TRACE_EXPORTERS, **exporters}
        factories = []
        for name in config.destinations:
            if name not in available:
                raise ObservabilityError(f"Unknown trace exporter '{name}'")
            factories.append((name, available[name]))
        with diagnostic_scope(self.policy):
            try:
                importlib.import_module("daydream.observability.exporters")
            except ImportError:
                raise ObservabilityError(
                    "Tracing dependencies are missing or incompatible. From the Daydream clone, run "
                    "'uv tool install --reinstall --editable .' to refresh the installed command, "
                    "or use 'uv run daydream ...' to run with the project's dependencies. "
                    "If the error persists, check 'command -v daydream' for an older installation on PATH."
                ) from None

            for name, factory in factories:
                try:
                    raw_exporter: object = factory(config)
                except Exception as exc:
                    detail = self.policy.text(str(exc)) if isinstance(exc, ObservabilityError) else type(exc).__name__
                    raise ObservabilityError(f"Trace exporter '{name}': {detail}") from None
                if not isinstance(raw_exporter, SpanExporter):
                    if inspect.iscoroutine(raw_exporter):
                        raw_exporter.close()
                    raise ObservabilityError(f"Trace exporter '{name}' must return an OpenTelemetry SpanExporter")
                exporter = _SafeExporter(raw_exporter, self.policy, name)
                self._unowned.append(exporter)
                if not self._remote:
                    self.provider.add_span_processor(self._ended)
                self._remote.append(exporter)
                # Use the same owned processor in CLI/notebooks, with no ambient
                # Traceloop context callbacks or enabled internal metrics.
                processor = BatchSpanProcessor(exporter, meter_provider=NoOpMeterProvider())
                self.provider.add_span_processor(processor)
                self._unowned.remove(exporter)

    async def close(self) -> None:
        """Bound waiting once; a worker owns eventual exactly-once shutdown."""
        if self._closed:
            return
        self._closed = True

        def cleanup() -> None:
            with diagnostic_scope(self.policy):
                try:
                    self.provider.force_flush(timeout_millis=max(1, int(self.cleanup_timeout_s * 1000)))
                except Exception:
                    _logger.warning("Trace processor flush failed")
                finally:
                    try:
                        self.provider.shutdown()
                    except Exception:
                        _logger.warning("Trace processor shutdown failed")
                    finally:
                        for exporter in self._unowned:
                            exporter.shutdown()

        with anyio.move_on_after(self.cleanup_timeout_s, shield=True) as deadline:
            await anyio.to_thread.run_sync(cleanup, abandon_on_cancel=True)
        if deadline.cancel_called:
            self.delivery = None
            if self._remote:
                _logger.warning("Remote trace delivery is unknown: cleanup exceeded its deadline and continues in the "
                                "background; local evidence is unaffected")
            else:
                _logger.warning("Trace cleanup exceeded its deadline; cleanup continues in the background")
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
