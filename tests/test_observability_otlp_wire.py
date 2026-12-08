"""Real protobuf identity, flags, trace state, and dropped-count fidelity.

First prove the stock encoder's flag/state losses, then require repair while
preserving bounded-container order and independent limit counters."""

from __future__ import annotations

import base64
import json
from typing import TYPE_CHECKING, Any

from opentelemetry.attributes import BoundedAttributes
from opentelemetry.sdk.resources import Resource
from opentelemetry.sdk.trace import Event, ReadableSpan
from opentelemetry.sdk.util import BoundedList
from opentelemetry.trace import Link, SpanContext, TraceFlags, TraceState

from daydream.observability.config import ObservabilityConfig
from daydream.observability.exporters import honeyhive_exporter, langsmith_exporter, otlp_exporter
from tests.harness.otlp import attributes, otlp_collector

if TYPE_CHECKING:
    import pytest
    from opentelemetry.util.types import Attributes

_TRACE_ID = 0x11111111111111111111111111111111
_SPAN_ID = 0x3333333333333333
_PARENT_SPAN_ID = 0x2222222222222222
_LINK_TRACE_ID = 0x44444444444444444444444444444444
_LINK_SPAN_ID = 0x5555555555555555

_VENDORS = ("honeyhive", "langsmith", "otlp")
_KIND_EVENT = {"run": "chain", "phase": "chain", "agent": "chain", "attempt": "chain", "tool": "tool"}
_ZERO_USAGE = {
    "gen_ai.usage.input_tokens": 0, "gen_ai.usage.output_tokens": 0, "gen_ai.usage.cost": 0.0,
    "gen_ai.usage.cache_read.input_tokens": 0, "gen_ai.usage.cache_creation.input_tokens": 0,
    "gen_ai.usage.reasoning.output_tokens": 0,
}
_IDENTITY = {"daydream.run.id": "run-bind", "daydream.flow": "review", "gen_ai.conversation.id": "native-conversation"}


def _ctx(trace_id: int, span_id: int, *, is_remote: bool = False, sampled: bool = True,
    state_entries: list[tuple[str, str]] | None = None,
) -> SpanContext:
    return SpanContext(
        trace_id=trace_id, span_id=span_id, is_remote=is_remote, trace_flags=TraceFlags(0x01 if sampled else 0x00),
        trace_state=TraceState(entries=state_entries) if state_entries else None,
    )


def _span(*, span_id: int, name: str, parent: SpanContext | None = None, sampled: bool = True,
    attributes: Attributes = None,
) -> ReadableSpan:
    return ReadableSpan(name=name, context=_ctx(_TRACE_ID, span_id, sampled=sampled), parent=parent,
        resource=Resource({"service.name": "daydream-test"}), attributes=attributes or {},
    )


def _hex_id(value: str) -> str:
    return base64.b64decode(value).hex()


def _wire_spans(request: dict[str, Any]) -> list[dict[str, Any]]:
    return [span
        for resource in request["body"]["resourceSpans"]
        for scope in resource["scopeSpans"]
        for span in scope["spans"]
    ]


def _vendor_wire(monkeypatch: pytest.MonkeyPatch, vendor: str, spans: list[ReadableSpan]) -> list[dict[str, Any]]:
    """Export through a production destination factory and return wire spans."""
    with otlp_collector() as receiver:
        if vendor == "honeyhive":
            monkeypatch.setenv("HH_API_URL", receiver.base_url)
            monkeypatch.setenv("HH_API_KEY", "opaque-key")
            exporter = honeyhive_exporter(ObservabilityConfig())
        elif vendor == "langsmith":
            monkeypatch.setenv("LANGSMITH_ENDPOINT", receiver.base_url)
            monkeypatch.setenv("LANGSMITH_API_KEY", "opaque-key")
            exporter = langsmith_exporter(ObservabilityConfig())
        else:
            monkeypatch.setenv("OTEL_EXPORTER_OTLP_TRACES_ENDPOINT", receiver.base_url + "/v1/traces")
            exporter = otlp_exporter(ObservabilityConfig())
        try:
            exporter.export(spans)
            assert exporter.force_flush()
        finally:
            exporter.shutdown()
        assert len(receiver.requests) == 1
        return _wire_spans(receiver.requests[0])


def _pressured_root() -> tuple[ReadableSpan, BoundedAttributes, BoundedList[Event], BoundedList[Link]]:
    """A root whose attributes, events and links each drop one entry, with repeated link identities."""
    attrs = BoundedAttributes(maxlen=3, attributes={
        "discarded": 0, "daydream.span.kind": "attempt", "daydream.attempt": 1, "gen_ai.usage.input_tokens": 100,
    })
    events: BoundedList[Event] = BoundedList(2)
    events.extend((
        Event("discarded"),
        Event("retained", attributes=BoundedAttributes(maxlen=1, attributes={"discarded": 0, "retained": 1})),
        Event("last"),
    ))
    links: BoundedList[Link] = BoundedList(4)
    links.append(Link(_ctx(_LINK_TRACE_ID, _LINK_SPAN_ID + 1)))
    for remote_flag, sampled_flag, state in ((False, False, "a"), (False, True, "b"), (True, False, "c"),
                                             (True, True, "d")):
        links.append(Link(
            _ctx(_LINK_TRACE_ID, _LINK_SPAN_ID, is_remote=remote_flag, sampled=sampled_flag,
                 state_entries=[(state, "1")]),
            attributes=BoundedAttributes(maxlen=1, attributes={"discarded": 0, "retained": 1}),
        ))
    root = ReadableSpan(name="root", context=_ctx(_TRACE_ID, _SPAN_ID), parent=None,
                        resource=Resource({"service.name": "daydream-test"}), attributes=attrs, events=events,
                        links=links)
    return root, attrs, events, links


def _scope_attributes(kind: str, *, session_present: bool, usage_known: bool) -> dict[str, Any]:
    """One structural scope, with or without a session and observed-zero usage."""
    scope: dict[str, Any] = {**_IDENTITY, "daydream.span.kind": kind}
    if session_present:
        scope["traceloop.association.properties.session_id"] = "session-bind"
    if usage_known:
        scope.update(_ZERO_USAGE)
    if kind == "agent":
        scope.update({"gen_ai.agent.name": "review", "daydream.agent.name": "review",
                      "daydream.agent.role": "root" if session_present else "subagent"})
    if kind == "attempt":
        scope["daydream.agent.role"] = "root"
    return scope


def _mapping_spans(root: ReadableSpan) -> list[ReadableSpan]:
    """Every structural kind under every session/usage combination, then one attribute-pressure span."""
    combinations = [(session_present, usage_known, kind) for session_present in (False, True)
                    for usage_known in (False, True) for kind in ("run", "phase", "agent", "tool", "attempt")]
    mapping = [
        _span(name=f"{kind}-{session_present}-{usage_known}", span_id=_SPAN_ID + 0x100 + index, parent=root.context,
              attributes=_scope_attributes(kind, session_present=session_present, usage_known=usage_known))
        for index, (session_present, usage_known, kind) in enumerate(combinations)
    ]
    pressure = BoundedAttributes(maxlen=4, attributes={"a": "1", "b": "2", "c": "3", "d": "4", "e": "5", "f": "6"})
    return [*mapping, _span(name="pressure-two", span_id=_SPAN_ID + 0x204, attributes=pressure)]


def _assert_identity_wire(wires: list[dict[str, Any]], vendor: str) -> None:
    """Identity, parentage, flags, trace state and dropped counts of the four identity spans."""
    assert [wire["name"] for wire in wires] == ["root", "local-child", "remote-child", "sampled-remote"]
    assert [_hex_id(wire["spanId"]) for wire in wires] == [
        "3333333333333333", "4444444444444444", "6666666666666666", "7777777777777777"]
    assert all(_hex_id(wire["traceId"]) == "11111111111111111111111111111111" for wire in wires)
    assert "parentSpanId" not in wires[0]
    assert [_hex_id(wire["parentSpanId"]) for wire in wires[1:]] == [
        "3333333333333333", "2222222222222222", "2222222222222222"]
    assert [wire["flags"] for wire in wires] == [257, 256, 768, 769]
    assert all(wire["kind"] == "SPAN_KIND_INTERNAL" for wire in wires)
    wire = wires[0]
    assert wire["droppedAttributesCount"] == wire["droppedEventsCount"] == wire["droppedLinksCount"] == 1
    assert [event["name"] for event in wire["events"]] == ["retained", "last"]
    assert wire["events"][0]["droppedAttributesCount"] == 1
    assert [link["flags"] for link in wire["links"]] == [256, 257, 768, 769]
    assert [link["traceState"] for link in wire["links"]] == ["a=1", "b=1", "c=1", "d=1"]
    assert all(_hex_id(link["spanId"]) == "5555555555555555" for link in wire["links"])
    assert all(link["droppedAttributesCount"] == 1 for link in wire["links"])
    assert all(attributes(link) == {"retained": 1} for link in wire["links"])
    native = attributes(wire)
    assert (native["daydream.span.kind"], native["gen_ai.usage.input_tokens"]) == ("attempt", 100)
    vendor_kind = {"honeyhive": "honeyhive_event_type", "langsmith": "langsmith.span.kind"}.get(vendor)
    assert vendor_kind is None or native[vendor_kind] == "chain"
    for child in wires[1:]:
        assert child.get("droppedAttributesCount", 0) == child.get("droppedEventsCount", 0) == 0
        assert child.get("droppedLinksCount", 0) == 0


def _assert_honeyhive_scope(native: dict[str, Any], source: dict[str, Any], *, billed: bool) -> None:
    kind_name = str(source["daydream.span.kind"])
    assert native["honeyhive_event_type"] == _KIND_EVENT[kind_name]
    assert native["honeyhive.session_id"] == source.get("traceloop.association.properties.session_id", "run-bind")
    assert native["honeyhive.session_name"] == "daydream.review"
    assert native["honeyhive.session_auto_create"] is True
    assert {key: value for key, value in native.items() if key.startswith("honeyhive_metadata.")} == ({
        "honeyhive_metadata.prompt_tokens": 0, "honeyhive_metadata.completion_tokens": 0,
        "honeyhive_metadata.cost": 0.0, "honeyhive_metadata.cache_read_input_tokens": 0,
        "honeyhive_metadata.cache_write_input_tokens": 0, "honeyhive_metadata.reasoning_tokens": 0,
    } if billed else {})
    if kind_name == "agent":
        assert native["gen_ai.agent.name"] == "review"
        assert not any(key.startswith(("_", "honeyhive_metadata.agent_")) for key in native)


def _assert_langsmith_scope(native: dict[str, Any], source: dict[str, Any], *, billed: bool) -> None:
    kind_name = str(source["daydream.span.kind"])
    assert native["langsmith.span.kind"] == _KIND_EVENT[kind_name]
    assert ("langsmith.usage_metadata" in native) == billed
    if billed:
        assert json.loads(native["langsmith.usage_metadata"]) == {
            "input_tokens": 0, "output_tokens": 0, "total_cost": 0.0,
            "input_token_details": {"cache_read": 0, "cache_creation": 0}, "output_token_details": {"reasoning": 0},
        }
    assert native.get("langsmith.metadata.ls_agent_type") == (
        source["daydream.agent.role"] if kind_name == "agent" else None)


def _assert_mapped_wire(mapping: list[ReadableSpan], mapped: list[dict[str, Any]], vendor: str) -> None:
    """Every native attribute survives; the vendor projection bills attempt spans only."""
    assert [wire["name"] for wire in mapped] == [span.name for span in mapping]
    for original, wire in zip(mapping, mapped, strict=True):
        assert original.context is not None
        assert _hex_id(wire["spanId"]) == f"{original.context.span_id:016x}"
        native = attributes(wire)
        assert all(native[key] == value for key, value in (original.attributes or {}).items())
    for original, wire in zip(mapping[:20], mapped[:20], strict=True):
        source = dict(original.attributes or {})
        billed = source["daydream.span.kind"] == "attempt" and "gen_ai.usage.input_tokens" in source
        if vendor == "honeyhive":
            _assert_honeyhive_scope(attributes(wire), source, billed=billed)
        elif vendor == "langsmith":
            _assert_langsmith_scope(attributes(wire), source, billed=billed)
    assert mapped[-1]["droppedAttributesCount"] == 2


def test_wire_preserves_identity_order_and_fields_for_all_destinations(monkeypatch: pytest.MonkeyPatch,) -> None:
    """The real exporter preserves one heterogeneous span batch under simultaneous limit pressure.

    Separate scalar exports could miss position-based repair and interference between dropped
    containers. Literal per-span/link expectations also protect repeated identities with distinct flags.
    """
    root, attrs, events, links = _pressured_root()
    local = _span(name="local-child", span_id=0x4444444444444444, parent=root.context, sampled=False)
    remote_parent = _ctx(_TRACE_ID, _PARENT_SPAN_ID, is_remote=True, sampled=False)
    remote = _span(name="remote-child", span_id=0x6666666666666666, parent=remote_parent, sampled=False)
    sampled = _span(name="sampled-remote", span_id=0x7777777777777777, parent=remote_parent)
    # The destination receives one actual span population, including observed-zero and missing
    # usage on structural scopes. Native billing aliases belong to attempt spans only.
    mapping = _mapping_spans(root)
    originals = (root, local, remote, sampled, *mapping)
    before = [dict(span.attributes or {}) for span in originals]
    for vendor in _VENDORS:
        batch = _vendor_wire(monkeypatch, vendor, list(originals))
        assert len(batch) == 25
        _assert_identity_wire(batch[:4], vendor)
        _assert_mapped_wire(mapping, batch[4:], vendor)
        assert [dict(span.attributes or {}) for span in originals] == before
        assert attrs.dropped == events.dropped == links.dropped == 1
