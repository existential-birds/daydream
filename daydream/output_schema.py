"""Shared construction for strict structured-output object schemas."""

from typing import Any

from pydantic import TypeAdapter

from daydream.severity import Severity

_DROPPED_KEYWORDS = frozenset({"title", "default", "discriminator"})


def severity_enum_schema(*, nullable: bool = False) -> dict[str, Any]:
    """Build a fresh model-facing severity enum schema."""
    enum_schema: dict[str, Any] = {"type": "string", "enum": [level.value for level in Severity]}
    if nullable:
        return {"anyOf": [enum_schema, {"type": "null"}]}
    return enum_schema


def strict_object(properties: dict[str, Any]) -> dict[str, Any]:
    """Require every declared property and reject undeclared object keys.

    Nested schemas remain explicit at call sites; this does not recursively
    change nullable fields, array items, or intentionally permissive objects.
    """
    return {
        "type": "object",
        "properties": properties,
        "required": list(properties),
        "additionalProperties": False,
    }


def result_array_schema(label: str, properties: dict[str, Any]) -> dict[str, Any]:
    """Wrap strict records in a named result array with a closed outer object."""
    return strict_object({label: {"type": "array", "items": strict_object(properties)}})


def _strict_value(value: object, definitions: dict[str, Any]) -> object:
    """Rewrite one generated schema value, recursing through lists and objects."""
    if isinstance(value, list):
        return [_strict_value(item, definitions) for item in value]
    return _strict_dict(value, definitions) if isinstance(value, dict) else value


def _strict_dict(node: dict[str, Any], definitions: dict[str, Any]) -> dict[str, Any]:
    """Rewrite one generated schema node, and its children, into the strict form."""
    if "$ref" in node:
        return _strict_dict(definitions[node["$ref"].rsplit("/", 1)[-1]], definitions)
    out: dict[str, Any] = {}
    for key, value in node.items():
        if key == "properties":
            out[key] = {name: _strict_value(prop, definitions) for name, prop in value.items()}
        elif key == "const":
            out["enum"] = [value]
        elif key not in _DROPPED_KEYWORDS:
            out["anyOf" if key == "oneOf" else key] = _strict_value(value, definitions)
    if "properties" in out:
        out["required"] = list(out["properties"])
        out["additionalProperties"] = False
    return out


def strict_model_schema(tp: type[Any]) -> dict[str, Any]:
    """Render a Pydantic v2 type as a strict structured-output schema.

    ``$ref``s are inlined; ``title``, ``default`` and ``discriminator`` are dropped;
    ``oneOf`` becomes ``anyOf`` and ``const`` a one-value ``enum``; every object requires
    all properties and closes extras.
    """
    schema = TypeAdapter(tp).json_schema()
    definitions = schema.pop("$defs", {})
    return _strict_dict(schema, definitions)
