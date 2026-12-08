"""Codex strict-schema conformance for every model-generated backend output schema.

Unlike Claude's lenient SDK, Codex requires all object properties in required
and additionalProperties=false; nested sub-schemas are checked recursively.
"""

from __future__ import annotations

from daydream_improve.models import AuditFindings, Discovery, PlanAuthoring, VetVerdicts

from daydream.fix import verify
from daydream.output_schema import strict_model_schema

# Output models whose schemas are generated at the backend boundary, including the fix verifiers' wire entries.
_SCHEMA_MODELS = [verify.Recommendation, verify.Claim, AuditFindings, Discovery, PlanAuthoring, VetVerdicts]
# OpenAI Structured Outputs accepts only this documented JSON Schema subset.
_SUPPORTED_SCHEMA_KEYWORDS = {
    "$defs", "$ref", "additionalProperties", "anyOf", "description", "enum", "exclusiveMaximum", "exclusiveMinimum",
    "format", "items", "maximum", "maxItems", "maxLength", "minimum", "minItems", "minLength", "multipleOf", "pattern",
    "properties", "required", "type",
}
_SUPPORTED_TYPES = {"string", "number", "boolean", "integer", "object", "array", "null"}


def _children(node: dict[str, object], path: str) -> list[tuple[object, str]]:
    properties, defs, any_of = node.get("properties", {}), node.get("$defs", {}), node.get("anyOf", [])
    assert isinstance(properties, dict), path
    assert isinstance(defs, dict), path
    assert isinstance(any_of, list), path
    return [*((schema, f"{path}.properties.{name}") for name, schema in properties.items()),
            *((schema, f"{path}.$defs.{name}") for name, schema in defs.items()),
            *((schema, f"{path}.anyOf[{index}]") for index, schema in enumerate(any_of)),
            *([(node["items"], f"{path}.items")] if "items" in node else [])]


def _strict_violations(node: object, path: str) -> list[str]:
    """Recursively collect OpenAI strict-mode violations under ``node``."""
    if not isinstance(node, dict) or not node:
        return [f"{path}: schema node is not a constrained object"]
    declared = node.get("type")
    declared_types = [declared] if isinstance(declared, str) else declared
    unsupported = sorted(set(node) - _SUPPORTED_SCHEMA_KEYWORDS)
    errors = [f"{path}: unsupported keywords: {unsupported}"] if unsupported else []
    if declared_types is not None and not (isinstance(declared_types, list) and declared_types
                                           and set(declared_types) <= _SUPPORTED_TYPES):
        errors.append(f"{path}: unsupported type declaration {declared!r}")
    if declared == "object" or "properties" in node:
        properties, required = set(node.get("properties", {})), set(node.get("required", []))
        if properties != required:
            errors.append(f"{path}: 'required' must name exactly the properties: {sorted(properties ^ required)}")
        if node.get("additionalProperties", True) is not False:
            errors.append(f"{path}: missing 'additionalProperties': false")
    return errors + [error for child, child_path in _children(node, path)
                     for error in _strict_violations(child, child_path)]


def test_output_schemas_are_codex_strict_compliant() -> None:
    """Every generated output schema satisfies OpenAI strict structured-output rules with an object root."""
    violations: list[str] = []
    for model in _SCHEMA_MODELS:
        schema = strict_model_schema(model)
        violations += _strict_violations(schema, model.__name__)
        if schema.get("type") != "object":
            violations.append(f"{model.__name__}: root schema must be an object")
    assert not violations, "Schema not Codex/OpenAI strict-compliant:\n" + "\n".join(violations)
