"""Per-run provider ownership, context propagation and bounded cleanup."""

from __future__ import annotations

import importlib
import inspect
import logging
import os
import threading
import uuid
from collections.abc import AsyncIterator, Mapping, Sequence
from contextlib import asynccontextmanager, suppress
from contextvars import ContextVar
from importlib.metadata import version
from typing import TYPE_CHECKING, Any, BinaryIO

import anyio
from opentelemetry.metrics import NoOpMeterProvider
from opentelemetry.sdk.resources import Resource
from opentelemetry.sdk.trace import ReadableSpan, SpanLimits, SpanProcessor, TracerProvider
from opentelemetry.sdk.trace.export import BatchSpanProcessor, SimpleSpanProcessor, SpanExporter, SpanExportResult

from daydream.observability.config import (
    LOCAL_TRACE_DESTINATION,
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
    from pathlib import Path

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
        from daydream.observability import exporters

        factory: TraceExporterFactory = getattr(exporters, f"{name}_exporter")
        return factory(config)

    return build


#: Built-in destinations; merely naming them never initializes tracing or reads credentials.
BUILTIN_TRACE_EXPORTERS: Mapping[str, TraceExporterFactory] = {
    name: _lazy_exporter(name) for name in ("langsmith", "honeyhive", "otlp")
}


def current_session() -> TraceSession | None:
    """Return the owned provider for this asynchronous run, if enabled."""
    return _active_session.get()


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


def associate_run_trajectory(session_id: str, *, pr_repo: str | None = None, pr_number: int | None = None) -> None:
    """Link the early run span once its root evidence identity is available."""
    session = current_session()
    if session is not None and session.root_scope is not None:
        from daydream.observability.spans import associate_trajectory_identity, session_identity_attributes

        session.root_scope.attrs({
            **session_identity_attributes(session_id), "daydream.pr_repo": pr_repo, "daydream.pr_number": pr_number,
        })
        # Seed descendants even without a recorder; root exit resets this context.
        associate_trajectory_identity(session_id)


def record_local_trace(path: Path) -> None:
    """Start the selected ``local`` destination once the run's private directory exists."""
    session = current_session()
    if session is not None and session._local_trace_pending:
        exporter = _LocalTraceExporter(path, session.policy)
        session.provider.add_span_processor(SimpleSpanProcessor(exporter, meter_provider=NoOpMeterProvider()))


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


class _LocalTraceExporter(SpanExporter):
    """Append each export as one OTLP/JSON line to a new private file; the first failure stops recording."""

    def __init__(self, path: Path, policy: PrivacyPolicy) -> None:
        self.path = path
        self.policy = policy
        self._lock = threading.RLock()
        self._file: BinaryIO | None = None
        self._stopped = False

    def export(self, spans: Sequence[ReadableSpan]) -> SpanExportResult:
        with self._lock, diagnostic_scope(self.policy):
            if self._stopped:
                return SpanExportResult.FAILURE
            self._stopped = True
            try:
                from daydream.observability.otlp_compat import encode_json_line

                line = encode_json_line(spans)
                if self._file is None:
                    fd = os.open(self.path, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o600)
                    self._file = os.fdopen(fd, "wb")
                self._file.write(line)
                self._file.flush()
                self._stopped = False
                return SpanExportResult.SUCCESS
            except Exception as exc:
                _logger.warning(
                    "Local trace evidence write failed (%s); the review continues and the local trace is incomplete",
                    type(exc).__name__,
                )
                self.shutdown()
                return SpanExportResult.FAILURE

    def shutdown(self) -> None:
        with self._lock:
            self._stopped = True
            file, self._file = self._file, None
            if file is not None:
                with suppress(OSError):
                    file.close()


class TraceSession:
    """One owned OTel provider; never installs globals or automatic instrumentors."""

    def __init__(self, config: ObservabilityConfig, *, cleanup_timeout_s: float = 10) -> None:
        self.policy = PrivacyPolicy(capture_content=config.capture_content)
        self.run_id = str(uuid.uuid4())
        self.root_scope: SpanScope | None = None
        self.cleanup_timeout_s = cleanup_timeout_s
        self._local_trace_pending = LOCAL_TRACE_DESTINATION in config.destinations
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
            if name == LOCAL_TRACE_DESTINATION:
                continue
            if name not in available:
                raise ObservabilityError(f"Unknown trace exporter '{name}'")
            factories.append((name, available[name]))
        with diagnostic_scope(self.policy):
            try:
                importlib.import_module("daydream.observability.otlp_compat")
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


@asynccontextmanager
async def trace_run(
    config: ObservabilityConfig,
    exporters: Mapping[str, TraceExporterFactory] | None = None,
    *,
    flow: str,
    cleanup_timeout_s: float = 10,
) -> AsyncIterator[SpanScope]:
    """Own a run workflow and export resources, or provide a zero-export off path.

    ``exporters`` adds or replaces named destinations over the built-in factories.
    """
    from daydream.observability.spans import SpanScope

    if not config.destinations:
        # Explicit off also isolates nested runs from an enclosing active session.
        token = _active_session.set(None)
        try:
            yield SpanScope(None, "daydream.run", "run")
        finally:
            _active_session.reset(token)
        return
    session = TraceSession(config, cleanup_timeout_s=cleanup_timeout_s)
    try:
        try:
            await anyio.to_thread.run_sync(session.configure, config, exporters or {})
        except Exception as exc:
            detail = (
                session.policy.text(str(exc))
                if isinstance(exc, (ObservabilityError, ValueError))
                else type(exc).__name__
            )
            raise ObservabilityError(f"Cannot initialize tracing: {detail}") from None
        token = _active_session.set(session)
        try:
            with SpanScope(session, "daydream.run", "run", {"daydream.flow": flow}) as root:
                session.root_scope = root
                try:
                    yield root
                finally:
                    session.root_scope = None
        finally:
            _active_session.reset(token)
    finally:
        await session.close()
