from typing import TYPE_CHECKING

from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

from daydream.observability.config import ObservabilityConfig

if TYPE_CHECKING:
    from collections.abc import Iterable

    from opentelemetry.sdk.trace import ReadableSpan

    from daydream.observability.config import TraceExporterFactory
MEMORY = ObservabilityConfig(destinations=("memory",))
def memory() -> tuple[InMemorySpanExporter, dict[str, TraceExporterFactory]]:
    exporter = InMemorySpanExporter()
    return exporter, {"memory": lambda _: exporter}
def of_kind(spans: Iterable[ReadableSpan], kind: str) -> list[ReadableSpan]:
    return [span for span in spans if (span.attributes or {}).get("daydream.span.kind") == kind]
def memory_kind(e: InMemorySpanExporter, kind: str) -> list[ReadableSpan]: return of_kind(e.get_finished_spans(), kind)
