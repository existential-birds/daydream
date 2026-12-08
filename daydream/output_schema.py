"""Render Pydantic v2 types as strict structured-output schemas."""

from __future__ import annotations

from typing import TYPE_CHECKING, cast

from pydantic import JsonValue, TypeAdapter

if TYPE_CHECKING:
    from daydream.json_utils import JsonSchema

_DROPPED_KEYWORDS = frozenset({"title", "default", "discriminator"})


def _strict(value: JsonValue, definitions: dict[str, JsonSchema]) -> JsonValue:
    """Rewrite one generated schema value, recursing through lists and objects."""
    if isinstance(value, list):
        return [_strict(item, definitions) for item in value]
    return _strict_node(value, definitions) if isinstance(value, dict) else value


def _strict_node(value: JsonSchema, definitions: dict[str, JsonSchema]) -> JsonValue:
    """Rewrite one generated schema object into the strict form."""
    if "$ref" in value:
        return _strict(definitions[str(value["$ref"]).rsplit("/", 1)[-1]], definitions)
    out: JsonSchema = {}
    for key, item in value.items():
        if key == "properties":
            out[key] = {name: _strict(prop, definitions) for name, prop in cast("JsonSchema", item).items()}
        elif key == "const":
            out["enum"] = [item]
        elif key not in _DROPPED_KEYWORDS:
            out["anyOf" if key == "oneOf" else key] = _strict(item, definitions)
    if "properties" in out:
        out["required"] = list(cast("JsonSchema", out["properties"]))
        out["additionalProperties"] = False
    return out


def strict_model_schema(tp: type) -> JsonSchema:
    """Render a Pydantic v2 type as a strict structured-output schema.

    ``$ref``s are inlined; ``title``, ``default`` and ``discriminator`` are dropped;
    ``oneOf`` becomes ``anyOf`` and ``const`` a one-value ``enum``; every object requires
    all properties and closes extras.
    """
    schema: JsonSchema = TypeAdapter[object](tp).json_schema()
    definitions = cast("dict[str, JsonSchema]", schema.pop("$defs", {}))
    return cast("JsonSchema", _strict(schema, definitions))
