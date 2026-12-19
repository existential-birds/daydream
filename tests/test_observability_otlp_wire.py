"""Real protobuf identity, flags, trace state and dropped-count fidelity for every destination, with
bounded-container order and independent limit counters preserved under simultaneous pressure."""

from __future__ import annotations

import base64
import json
from typing import TYPE_CHECKING, Any

import pytest
from opentelemetry.attributes import BoundedAttributes
from opentelemetry.sdk.resources import Resource
from opentelemetry.sdk.trace import Event, ReadableSpan
from opentelemetry.sdk.util import BoundedList
from opentelemetry.trace import Link, SpanContext, TraceFlags, TraceState

from daydream.observability.config import ObservabilityConfig
from daydream.observability.exporters import honeyhive_exporter, langsmith_exporter, otlp_exporter
from daydream.observability.spans import step_scope, trace_run
from daydream.run_spec import RunTelemetryIdentity
from tests.harness.otlp import attributes, kind_of, otlp_collector

if TYPE_CHECKING:
    from opentelemetry.util.types import Attributes

TRACE, LINK_TRACE, ROOT, LINK = 0x1111 << 112, 0x4444 << 112, 0x3333333333333333, 0x5555555555555555
KIND_EVENT = {"run": "chain", "phase": "chain", "agent": "chain", "attempt": "chain", "tool": "tool"}
ZERO_USAGE = {f"gen_ai.usage.{key}": 0 for key in ("input_tokens", "output_tokens", "cache_read.input_tokens",
                                                   "cache_creation.input_tokens", "reasoning.output_tokens")}
VENDOR_ENV = {"honeyhive": (honeyhive_exporter, {"HH_API_URL": "", "HH_API_KEY": "opaque-key"}),
              "langsmith": (langsmith_exporter, {"LANGSMITH_ENDPOINT": "", "LANGSMITH_API_KEY": "opaque-key"}),
              "otlp": (otlp_exporter, {"OTEL_EXPORTER_OTLP_TRACES_ENDPOINT": "/v1/traces"})}


def _ctx(trace_id: int, span_id: int, *, remote: bool = False, sampled: bool = True, state: str = "") -> SpanContext:
    return SpanContext(trace_id=trace_id, span_id=span_id, is_remote=remote, trace_flags=TraceFlags(int(sampled)),
                       trace_state=TraceState(entries=[(state, "1")]) if state else None)


def _span(name: str, span_id: int, parent: SpanContext | None = None, *, sampled: bool = True,
          attrs: Attributes = None) -> ReadableSpan:
    return ReadableSpan(name=name, context=_ctx(TRACE, span_id, sampled=sampled), parent=parent, attributes=attrs or {},
                        resource=Resource({"service.name": "daydream-test"}))


def _hex(value: str) -> str:
    return base64.b64decode(value).hex()


def _scope(kind: str, *, session: bool, usage: bool) -> dict[str, Any]:
    """One structural scope, with or without a session and observed-zero usage."""
    scope: dict[str, Any] = {"daydream.run.id": "run-bind", "daydream.flow": "review",
                             "gen_ai.conversation.id": "native-conversation", "daydream.span.kind": kind,
                             **({"traceloop.association.properties.session_id": "session-bind"} if session else {}),
                             **({**ZERO_USAGE, "gen_ai.usage.cost": 0.0} if usage else {})}
    if kind == "agent":
        scope.update({"gen_ai.agent.name": "review", "daydream.agent.name": "review",
                      "daydream.agent.role": "root" if session else "subagent"})
    if kind == "attempt":
        scope["daydream.agent.role"] = "root"
    return scope


def _assert_vendor_scope(vendor: str, native: dict[str, Any], source: dict[str, Any]) -> None:
    kind = source["daydream.span.kind"]
    billed = kind == "attempt" and "gen_ai.usage.input_tokens" in source
    if vendor == "honeyhive":
        assert native["honeyhive_event_type"] == KIND_EVENT[kind]
        assert native["honeyhive.session_id"] == source.get("traceloop.association.properties.session_id", "run-bind")
        assert (native["honeyhive.session_name"], native["honeyhive.session_auto_create"]) == ("daydream.review", True)
        assert {key: value for key, value in native.items() if key.startswith("honeyhive_metadata.")} == ({
            "honeyhive_metadata.prompt_tokens": 0, "honeyhive_metadata.completion_tokens": 0,
            "honeyhive_metadata.cost": 0.0, "honeyhive_metadata.cache_read_input_tokens": 0,
            "honeyhive_metadata.cache_write_input_tokens": 0, "honeyhive_metadata.reasoning_tokens": 0,
        } if billed else {})
        if kind == "agent":
            assert native["gen_ai.agent.name"] == "review"
            assert not any(key.startswith(("_", "honeyhive_metadata.agent_")) for key in native)
    elif vendor == "langsmith":
        assert native["langsmith.span.kind"] == KIND_EVENT[kind]
        assert json.loads(native.get("langsmith.usage_metadata", "null")) == ({
            "input_tokens": 0, "output_tokens": 0, "total_cost": 0.0,
            "input_token_details": {"cache_read": 0, "cache_creation": 0}, "output_token_details": {"reasoning": 0},
        } if billed else None)
        assert native.get("langsmith.metadata.ls_agent_type") == (source["daydream.agent.role"] if kind == "agent"
                                                                  else None)


def _pressured_root() -> tuple[ReadableSpan, BoundedAttributes, BoundedList[Event], BoundedList[Link]]:
    """A root whose attributes, events and links each drop one entry, with repeated link identities."""
    attrs = BoundedAttributes(maxlen=3, attributes={
        "daydream.span.kind": "attempt", "daydream.attempt": 1, "gen_ai.usage.input_tokens": 100, "discarded": 0})
    events: BoundedList[Event] = BoundedList(2)
    events.extend((Event("discarded"), Event("retained", attributes=BoundedAttributes(
        maxlen=1, attributes={"retained": 1, "discarded": 0})), Event("last")))
    links: BoundedList[Link] = BoundedList(4)
    links.append(Link(_ctx(LINK_TRACE, LINK + 1)))
    links.extend([Link(_ctx(LINK_TRACE, LINK, remote=remote, sampled=sampled, state=state),
                      attributes=BoundedAttributes(maxlen=1, attributes={"retained": 1, "discarded": 0}))
                 for remote, sampled, state in ((False, False, "a"), (False, True, "b"), (True, False, "c"),
                                                (True, True, "d"))])
    root = ReadableSpan(name="root", context=_ctx(TRACE, ROOT), attributes=attrs, events=events, links=links,
                        resource=Resource({"service.name": "daydream-test"}))
    return root, attrs, events, links


@pytest.mark.parametrize("vendor", list(VENDOR_ENV))
def test_wire_preserves_identity_order_and_fields(monkeypatch: pytest.MonkeyPatch, vendor: str) -> None:
    """One heterogeneous batch under simultaneous limit pressure, so position-based repair, interference between
    dropped containers and repeated link identities with distinct flags are all observable."""
    root, attrs, events, links = _pressured_root()
    remote_parent = _ctx(TRACE, 0x2222222222222222, remote=True, sampled=False)
    mapping = [_span(f"{kind}-{session}-{usage}", ROOT + 0x100 + index, root.context,
                     attrs=_scope(kind, session=session, usage=usage))
               for index, (session, usage, kind) in enumerate(
                   (s, u, k) for s in (False, True) for u in (False, True)
                   for k in ("run", "phase", "agent", "tool", "attempt"))]
    pressure = _span("pressure-two", ROOT + 0x204,
                     attrs=BoundedAttributes(maxlen=4, attributes=dict.fromkeys("abcdef", "1")))
    originals = [root, _span("local-child", 0x4444444444444444, root.context, sampled=False),
                 _span("remote-child", 0x6666666666666666, remote_parent, sampled=False),
                 _span("sampled-remote", 0x7777777777777777, remote_parent), *mapping, pressure]
    before = [dict(span.attributes or {}) for span in originals]

    factory, env = VENDOR_ENV[vendor]
    with otlp_collector() as receiver:
        for key, suffix in env.items():
            monkeypatch.setenv(key, receiver.base_url + suffix if key.endswith(("URL", "ENDPOINT")) else suffix)
        exporter = factory(ObservabilityConfig())
        exporter.export(originals)
        assert exporter.force_flush()
        exporter.shutdown()
    assert len(receiver.requests) == 1
    wires = receiver.spans

    assert [wire["name"] for wire in wires] == [span.name for span in originals]
    assert all(_hex(wire["traceId"]) == f"{TRACE:032x}" and wire["kind"] == "SPAN_KIND_INTERNAL" for wire in wires)
    assert [_hex(wire["spanId"]) for wire in wires] == [f"{span.context.span_id:016x}" for span in originals
                                                        if span.context]
    assert "parentSpanId" not in wires[0]
    assert [_hex(wire["parentSpanId"]) for wire in wires[1:4]] == [f"{ROOT:016x}", "2222222222222222",
                                                                   "2222222222222222"]
    assert [wire["flags"] for wire in wires[:4]] == [257, 256, 768, 769]
    top = wires[0]
    assert top["droppedAttributesCount"] == top["droppedEventsCount"] == top["droppedLinksCount"] == 1
    assert [event["name"] for event in top["events"]] == ["retained", "last"]
    assert top["events"][0]["droppedAttributesCount"] == 1
    assert [(link["flags"], link["traceState"]) for link in top["links"]] == [
        (256, "a=1"), (257, "b=1"), (768, "c=1"), (769, "d=1")]
    assert all(_hex(link["spanId"]) == f"{LINK:016x}" and link["droppedAttributesCount"] == 1
               and attributes(link) == {"retained": 1} for link in top["links"])
    native = attributes(top)
    assert (native["daydream.span.kind"], native["gen_ai.usage.input_tokens"]) == ("attempt", 100)
    vendor_kind = {"honeyhive": "honeyhive_event_type", "langsmith": "langsmith.span.kind"}.get(vendor)
    assert vendor_kind is None or native[vendor_kind] == "chain"
    assert all(wire.get(count, 0) == 0 for wire in wires[1:4]
               for count in ("droppedAttributesCount", "droppedEventsCount", "droppedLinksCount"))
    for original, wire in zip(mapping, wires[4:-1], strict=True):
        source = dict(original.attributes or {})
        assert all(attributes(wire)[key] == value for key, value in source.items())
        _assert_vendor_scope(vendor, attributes(wire), source)
    assert attributes(wires[-1]).items() >= dict(pressure.attributes or {}).items()
    assert wires[-1]["droppedAttributesCount"] == 2
    assert [dict(span.attributes or {}) for span in originals] == before
    assert attrs.dropped == events.dropped == links.dropped == 1


@pytest.mark.anyio
@pytest.mark.parametrize(
    ("telemetry", "expected_parent", "expected_flags"),
    [
        pytest.param(RunTelemetryIdentity(trace_id="0123456789abcdef0123456789abcdef"), None, (257, 257),
                     id="trace-id"),
        pytest.param(RunTelemetryIdentity(traceparent="00-0123456789abcdef0123456789abcdef-0011223344556677-01"),
                     "0011223344556677", (769, 257), id="sampled"),
        pytest.param(RunTelemetryIdentity(traceparent="00-0123456789abcdef0123456789abcdef-0011223344556677-ff"),
                     "0011223344556677", (771, 259), id="sampled-random-flags"),
        pytest.param(RunTelemetryIdentity(traceparent="00-0123456789abcdef0123456789abcdef-0011223344556677-00"),
                     None, None, id="unsampled"),
    ],
)
async def test_owned_run_wire_identity_preserves_caller_trace_and_remote_parent(
    monkeypatch: pytest.MonkeyPatch, telemetry: RunTelemetryIdentity, expected_parent: str | None,
    expected_flags: tuple[int, int] | None,
) -> None:
    trace_hex = "0123456789abcdef0123456789abcdef"
    with otlp_collector() as receiver:
        monkeypatch.setenv("OTEL_EXPORTER_OTLP_TRACES_ENDPOINT", receiver.base_url + "/v1/traces")
        async with trace_run(ObservabilityConfig(destinations=("otlp",)), flow="review",
                             telemetry=telemetry) as root:
            with step_scope("wire-child") as child:
                child.finish()
            root.finish()
    if expected_flags is None:
        assert receiver.requests == []
        assert receiver.spans == []
        return
    [root_wire] = kind_of(receiver.spans, "run")
    [child_wire] = [span for span in receiver.spans if span["name"] == "daydream.step.wire-child"]
    assert _hex(root_wire["traceId"]) == _hex(child_wire["traceId"]) == trace_hex
    assert _hex(child_wire["parentSpanId"]) == _hex(root_wire["spanId"])
    if expected_parent is None:
        assert "parentSpanId" not in root_wire
    else:
        assert _hex(root_wire["parentSpanId"]) == expected_parent
    assert (root_wire["flags"], child_wire["flags"]) == expected_flags
