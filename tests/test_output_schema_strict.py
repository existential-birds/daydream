"""Codex (OpenAI strict structured-output) conformance of every model-generated backend output schema."""

from __future__ import annotations

from daydream_improve.models import AuditFindings, Discovery, PlanAuthoring, VetVerdicts

from daydream.fix import verify
from daydream.output_schema import strict_model_schema

# OpenAI Structured Outputs accepts only this documented JSON Schema subset.
_KEYWORDS = {"additionalProperties", "anyOf", "description", "enum", "exclusiveMaximum", "exclusiveMinimum", "format",
             "items", "maximum", "maxItems", "maxLength", "minimum", "minItems", "minLength", "multipleOf", "pattern",
             "properties", "required", "type"}
_TYPES = {"string", "number", "boolean", "integer", "object", "array", "null"}


def _violations(node: object, path: str) -> list[str]:
    """OpenAI strict-mode violations under ``node``: closed objects requiring every property, known keywords/types."""
    if not isinstance(node, dict) or not node:
        return [f"{path}: schema node is not a constrained object"]
    declared = node.get("type")
    types = {declared} if isinstance(declared, str) else set(declared or ())
    closed = declared == "object" or "properties" in node
    errors = [f"{path}: {problem}" for problem, bad in (
        (f"unsupported keywords {sorted(set(node) - _KEYWORDS)}", set(node) - _KEYWORDS),
        (f"unsupported type {declared!r}", declared is not None and not (types and types <= _TYPES)),
        ("required must name exactly the properties", closed
         and set(node.get("properties", {})) != set(node.get("required", []))),
        ("missing additionalProperties: false", closed and node.get("additionalProperties") is not False),
    ) if bad]
    children = [*((schema, f"{path}.{name}") for name, schema in node.get("properties", {}).items()),
                *((schema, f"{path}.anyOf[{index}]") for index, schema in enumerate(node.get("anyOf", []))),
                *([(node["items"], f"{path}.items")] if "items" in node else [])]
    return errors + [error for child, child_path in children for error in _violations(child, child_path)]


def test_output_schemas_are_codex_strict_compliant() -> None:
    """Every generated output schema, fix verifiers' wire entries included, is strict with an object root."""
    violations: list[str] = []
    for model in (verify.Recommendation, verify.Claim, AuditFindings, Discovery, PlanAuthoring, VetVerdicts):
        schema = strict_model_schema(model)
        violations += _violations(schema, model.__name__) + [f"{model.__name__}: non-object root"] * (
            schema.get("type") != "object")
    assert not violations, "\n".join(violations)
