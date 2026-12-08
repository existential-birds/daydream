"""Host-owned selection and validation of final agent output."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Literal

from daydream.json_utils import (
    SchemaAwareSelection,
    extract_json,
    extract_json_by_schema,
    schema_rejection,
    validates_schema,
)

if TYPE_CHECKING:
    from daydream.backends import ContinuationToken
    from daydream.review_budget import StopRecord


@dataclass(frozen=True)
class Completed:
    """The turn ended on its own with this resolved result (text when no schema applies)."""

    output: Any
    continuation: ContinuationToken | None = None


@dataclass(frozen=True)
class InvalidStructuredOutput:
    """A required structured result the host could not accept; ``output`` is the final text.

    ``detail`` is content-free: the rejected candidate's type and first schema error location.
    """

    output: str
    reason: Literal["malformed_output", "missing_output"]
    detail: str | None = None
    continuation: ContinuationToken | None = None


@dataclass(frozen=True)
class Stopped:
    """A host limit, veto or interruption ended the turn; ``output`` is the partial result."""

    stop: StopRecord
    output: Any = ""
    continuation: ContinuationToken | None = None


type AgentOutcome = Completed | InvalidStructuredOutput | Stopped


def stop_of(outcome: AgentOutcome) -> StopRecord | None:
    """The outcome's stop, or None when the turn ended on its own."""
    return outcome.stop if isinstance(outcome, Stopped) else None


def _select_by_schema(text: str, schema: dict[str, Any], *, require_full_schema: bool) -> SchemaAwareSelection:
    """Select one candidate with the run's own gate, strictly preferring full validity.

    ``_salvageable`` is deliberately loose — any object carrying the schema's
    required keys qualifies — so under a "last admitted candidate wins" rule it
    would let a later incidental object (e.g. an evidence digest that merely
    lists issues) displace the real answer. Scanning with the strict gate first
    keeps a fully valid candidate authoritative; the salvage scan only runs when
    nothing validates, so this never widens what is accepted, only reorders it.
    """
    strict = extract_json_by_schema(text, schema=schema, accept=validates_schema)
    if require_full_schema or strict.value is not None:
        return strict
    return extract_json_by_schema(text, schema=schema, accept=_salvageable)


def _salvageable(value: Any, schema: dict[str, Any]) -> bool:
    """Accept full schema validity or a shape downstream consumers can salvage.

    Objects must contain required keys, with lists in required array slots;
    nested records are validated downstream by callers using this capability.
    """
    if validates_schema(value, schema):
        return True
    if not isinstance(value, dict):
        return False
    required = schema.get("required")
    if not isinstance(required, list):
        return False
    properties = schema.get("properties", {})
    for key in required:
        if key not in value:
            return False
        prop = properties.get(key)
        if isinstance(prop, dict) and prop.get("type") == "array":
            if not isinstance(value[key], list):
                return False
    return True


def _rejection_detail(structured_result: Any, selection: SchemaAwareSelection | None,
                      output_schema: dict[str, Any]) -> str | None:
    """Content-free trace: never candidate content or a jsonschema message, which can embed it."""
    rejection = (schema_rejection(structured_result, output_schema) if structured_result is not None
                 else selection.rejection if selection is not None else None)
    if rejection is not None:
        return (f"schema {rejection.category} at {rejection.schema_path}; "
                f"{rejection.error_count} error(s); {rejection.candidate_count} candidate(s)")
    if selection is not None and selection.rejected_type is not None:
        return (f"candidate type {selection.rejected_type} failed {selection.rejected_reason}"
                f"; {selection.candidate_count} candidate(s)")
    return None


def _select_text(raw: str, schema: dict[str, Any], *, validate: bool, staged: bool,
                 require_full_schema: bool) -> tuple[Any, SchemaAwareSelection | None]:
    """Select JSON from final text: the last candidate the caller's own gate admits.

    A caller that opts out of validation has a vacuous gate, so it keeps largest-span
    extraction rather than degenerating to the innermost span. A staged (committed)
    dispatch admits only a complete root that fully validates.
    """
    if not validate:
        return extract_json(raw), None
    selection = (extract_json_by_schema(raw, schema=schema, accept=validates_schema, require_complete_root=True)
                 if staged else _select_by_schema(raw, schema, require_full_schema=require_full_schema))
    return selection.value, selection


def _usable(value: Any, schema: dict[str, Any], *, validate: bool, strict: bool) -> bool:
    return not validate or (validates_schema(value, schema) if strict else _salvageable(value, schema))


def resolve_output(
    structured_result: Any, raw: str, *, native_output: bool, text_overflow: bool,
    output_schema: dict[str, Any] | None, validate_structured_output: bool, require_full_schema: bool,
    staged: bool,
) -> Completed | InvalidStructuredOutput:
    """Resolve native authority or final text using the caller's existing validation policy.

    Native submissions and staged native payloads are authoritative: their rejection
    forbids salvaging text from the same invocation.
    """
    if output_schema is None:
        return Completed(raw)
    strict, validate = require_full_schema or native_output, validate_structured_output
    if structured_result is not None and _usable(structured_result, output_schema, validate=validate, strict=strict):
        return Completed(structured_result)
    selection: SchemaAwareSelection | None = None
    # Native output, overflowed text and a staged turn that submitted natively never fall back to prose.
    if not (native_output or text_overflow or not raw.strip() or (staged and structured_result is not None)):
        selected, selection = _select_text(raw, output_schema, validate=validate, staged=staged,
                                           require_full_schema=require_full_schema)
        if selected is not None and _usable(selected, output_schema, validate=validate, strict=strict):
            return Completed(selected)
    if not strict:
        return Completed(raw)
    missing = structured_result is None and not raw.strip() and not text_overflow
    return InvalidStructuredOutput(raw, "missing_output" if missing else "malformed_output",
                                   None if missing else _rejection_detail(structured_result, selection, output_schema))
