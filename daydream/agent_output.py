"""Host-owned selection and validation of final agent output."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal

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

    output: object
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
    output: object = ""
    continuation: ContinuationToken | None = None


type AgentOutcome = Completed | InvalidStructuredOutput | Stopped


def stop_of(outcome: AgentOutcome) -> StopRecord | None:
    """The outcome's stop, or None when the turn ended on its own."""
    return outcome.stop if isinstance(outcome, Stopped) else None


def _salvageable(value: object, schema: dict[str, object]) -> bool:
    """Full validity, or an object carrying every required key with a list in each required array slot.

    Nested records are validated downstream by the callers that accept salvage.
    """
    if validates_schema(value, schema):
        return True
    required, properties = schema.get("required"), schema.get("properties")
    slots = properties if isinstance(properties, dict) else {}
    return isinstance(value, dict) and isinstance(required, list) and all(
        key in value and (isinstance(value[key], list) or not _array_slot(slots.get(key))) for key in required)


def _array_slot(prop: object) -> bool:
    return isinstance(prop, dict) and prop.get("type") == "array"


def _usable(value: object, schema: dict[str, object], *, validate: bool, strict: bool) -> bool:
    return value is not None and (not validate or (
        validates_schema(value, schema) if strict else _salvageable(value, schema)))


def _select_text(raw: str, schema: dict[str, object], *, validate: bool, staged: bool,
                 strict: bool) -> tuple[object, SchemaAwareSelection | None]:
    """The last text candidate the caller's own gate admits, strictly preferring full validity.

    A vacuous gate keeps largest-span extraction. A staged dispatch admits only a complete,
    fully valid root. The loose salvage scan runs only when nothing validates, so an
    incidental later object never displaces a fully valid answer.
    """
    if not validate:
        return extract_json(raw), None
    selection = extract_json_by_schema(raw, schema=schema, accept=validates_schema, require_complete_root=staged)
    if selection.value is None and not (staged or strict):
        selection = extract_json_by_schema(raw, schema=schema, accept=_salvageable)
    return selection.value, selection


def _rejection_detail(structured_result: object, selection: SchemaAwareSelection | None,
                      output_schema: dict[str, object]) -> str | None:
    """Content-free trace: never candidate content or a jsonschema message, which can embed it."""
    rejection = (schema_rejection(structured_result, output_schema) if structured_result is not None
                 else selection.rejection if selection is not None else None)
    if rejection is not None:
        return (f"schema {rejection.category} at {rejection.schema_path}; "
                f"{rejection.error_count} error(s); {rejection.candidate_count} candidate(s)")
    if selection is None or selection.rejected_type is None:
        return None
    return (f"candidate type {selection.rejected_type} failed {selection.rejected_reason}"
            f"; {selection.candidate_count} candidate(s)")


@dataclass(frozen=True)
class OutputPolicy:
    """The caller's existing validation policy: a staged (committed) dispatch admits only a complete valid root."""

    schema: dict[str, object] | None
    validate: bool
    require_full_schema: bool
    staged: bool


def resolve_output(structured_result: object, raw: str, policy: OutputPolicy, *, native_output: bool,
                   text_overflow: bool) -> Completed | InvalidStructuredOutput:
    """Resolve native authority or final text under the caller's policy.

    Native submissions, overflowed text and staged native payloads are authoritative:
    their rejection forbids salvaging prose from the same invocation.
    """
    schema = policy.schema
    if schema is None:
        return Completed(raw)
    strict = policy.require_full_schema or native_output
    if _usable(structured_result, schema, validate=policy.validate, strict=strict):
        return Completed(structured_result)
    prose = not (native_output or text_overflow or not raw.strip() or (policy.staged and structured_result is not None))
    selected, selection = (_select_text(raw, schema, validate=policy.validate, staged=policy.staged, strict=strict)
                           if prose else (None, None))
    if (accepted := _usable(selected, schema, validate=policy.validate, strict=strict)) or not strict:
        return Completed(selected if accepted else raw)
    missing = structured_result is None and not raw.strip() and not text_overflow
    return InvalidStructuredOutput(raw, "missing_output") if missing else InvalidStructuredOutput(
        raw, "malformed_output", _rejection_detail(structured_result, selection, schema))
