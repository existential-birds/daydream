"""Codex strict-schema conformance for every model-generated backend output schema.

Unlike Claude's lenient SDK, Codex requires all object properties in required
and additionalProperties=false; nested sub-schemas are checked recursively.
"""

from __future__ import annotations

from typing import Any

from daydream_improve.models import AuditFindings, Discovery, PlanAuthoring, VetVerdicts

from daydream.fix import verify
from daydream.output_schema import strict_model_schema

# Output models whose schemas are generated at the backend boundary, including the fix verifiers' wire entries.
_SCHEMA_MODELS = [verify.Recommendation, verify.Claim, AuditFindings, Discovery, PlanAuthoring, VetVerdicts]

# OpenAI Structured Outputs accepts only this documented JSON Schema subset.
# Keep this positive list beside the cross-provider schema inventory so every
# runtime schema is checked against the same provider boundary.
_SUPPORTED_SCHEMA_KEYWORDS = {
    "$defs", "$ref", "additionalProperties", "anyOf", "description", "enum", "exclusiveMaximum", "exclusiveMinimum",
    "format", "items", "maximum", "maxItems", "maxLength", "minimum", "minItems", "minLength", "multipleOf", "pattern",
    "properties", "required", "type",
}


def _collect_output_schemas() -> list[tuple[str, dict[str, Any]]]:
    """Return every static or generated schema passed to a backend."""
    return [(f"strict_model_schema({model.__name__})", strict_model_schema(model)) for model in _SCHEMA_MODELS]


def _strict_violations(node: Any, path: str) -> list[str]:
    """Recursively collect OpenAI strict-mode violations under ``node``."""
    supported_types = {"string", "number", "boolean", "integer", "object", "array", "null"}
    errors: list[str] = []
    if not isinstance(node, dict):
        return [f"{path}: schema node is not an object"]
    if not node:
        return [f"{path}: unconstrained schema is not supported"]
    unsupported = set(node) - _SUPPORTED_SCHEMA_KEYWORDS
    if unsupported:
        errors.append(f"{path}: unsupported keywords: {sorted(unsupported)}")
    declared_type = node.get("type")
    declared_types = ([declared_type] if isinstance(declared_type, str) else declared_type)
    if declared_types is not None and (not isinstance(declared_types, list)
        or not declared_types
        or any(item not in supported_types for item in declared_types)
    ):
        errors.append(f"{path}: unsupported type declaration {declared_type!r}")

    if node.get("type") == "object" or "properties" in node:
        properties = node.get("properties", {})
        props = set(properties)
        required = set(node.get("required", []))
        missing = props - required
        if missing:
            errors.append(f"{path}: properties not in 'required': {sorted(missing)}")
        extra = required - props
        if extra:
            errors.append(f"{path}: 'required' names absent from properties: {sorted(extra)}")
        if node.get("additionalProperties", True) is not False:
            errors.append(f"{path}: missing 'additionalProperties': false")
        for name, schema in properties.items():
            errors.extend(_strict_violations(schema, f"{path}.properties.{name}"))
    if "items" in node:
        errors.extend(_strict_violations(node["items"], f"{path}.items"))
    for index, schema in enumerate(node.get("anyOf", [])):
        errors.extend(_strict_violations(schema, f"{path}.anyOf[{index}]"))
    for name, schema in node.get("$defs", {}).items():
        errors.extend(_strict_violations(schema, f"{path}.$defs.{name}"))
    return errors


_SCHEMAS = _collect_output_schemas()

def test_output_schemas_are_codex_strict_compliant() -> None:
    """Every discovered output schema satisfies OpenAI strict structured-output rules."""
    # Guard the guard: discovery must not silently match zero schemas.
    assert _SCHEMAS, "No *_SCHEMA constants discovered — schema collection is broken"
    violations: list[str] = []
    for name, schema in _SCHEMAS:
        violations.extend(_strict_violations(schema, name))
        if schema.get("type") != "object":
            violations.append(f"{name}: root schema must be an object")
    assert not violations, "Schema not Codex/OpenAI strict-compliant:\n" + "\n".join(violations)
