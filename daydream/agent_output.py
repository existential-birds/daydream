"""Host-owned selection and validation of final agent output."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal

from daydream.json_utils import extract_json, extract_json_by_schema, validates_schema

if TYPE_CHECKING:
    from daydream.backends import ContinuationToken
    from daydream.json_utils import JsonSchema
    from daydream.review_budget import StopRecord


@dataclass(frozen=True)
class Completed:
    """The turn ended on its own with this resolved result (text when no schema applies)."""

    output: object
    continuation: ContinuationToken | None = None


@dataclass(frozen=True)
class InvalidStructuredOutput:
    """A required structured result the host could not accept; ``output`` is the final text."""

    output: str
    reason: Literal["malformed_output", "missing_output"]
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


def _salvageable(value: object, schema: JsonSchema) -> bool:
    """Full validity, or an object carrying every required key with a list in each required array slot.

    Nested records are validated downstream by the callers that accept salvage.
    """
    if validates_schema(value, schema):
        return True
    required, properties = schema.get("required"), schema.get("properties")
    slots = properties if isinstance(properties, dict) else {}
    return isinstance(value, dict) and isinstance(required, list) and all(
        key in value and (isinstance(value[key], list) or not _array_slot(slots.get(str(key)))) for key in required)


def _array_slot(prop: object) -> bool:
    return isinstance(prop, dict) and prop.get("type") == "array"


@dataclass(frozen=True)
class OutputPolicy:
    """The caller's existing validation policy: a staged (committed) dispatch admits only a complete valid root."""

    schema: JsonSchema
    validate: bool
    require_full_schema: bool
    staged: bool

    def usable(self, value: object, *, strict: bool) -> bool:
        return value is not None and (not self.validate or (
            validates_schema(value, self.schema) if strict else _salvageable(value, self.schema)))

    def select(self, raw: str, *, strict: bool) -> object:
        """The last text candidate the caller's own gate admits, strictly preferring full validity.

        A vacuous gate keeps largest-span extraction. A staged dispatch admits only a complete,
        fully valid root. The loose salvage scan runs only when nothing validates, so an
        incidental later object never displaces a fully valid answer.
        """
        if not self.validate:
            return extract_json(raw)
        schema, staged = self.schema, self.staged
        selected = extract_json_by_schema(raw, schema=schema, accept=validates_schema, require_complete_root=staged)
        if selected.value is None and not (staged or strict):
            return extract_json_by_schema(raw, schema=schema, accept=_salvageable).value
        return selected.value


def resolve_output(structured_result: object, raw: str, policy: OutputPolicy | None, *, native_output: bool,
                   text_overflow: bool) -> Completed | InvalidStructuredOutput:
    """Resolve native authority or final text under the caller's policy (None: free text).

    Native submissions, overflowed text and staged native payloads are authoritative:
    their rejection forbids salvaging prose from the same invocation.
    """
    if policy is None:
        return Completed(raw)
    strict = policy.require_full_schema or native_output
    if policy.usable(structured_result, strict=strict):
        return Completed(structured_result)
    prose = not (native_output or text_overflow or not raw.strip() or (policy.staged and structured_result is not None))
    selected = policy.select(raw, strict=strict) if prose else None
    if (accepted := policy.usable(selected, strict=strict)) or not strict:
        return Completed(selected if accepted else raw)
    missing = structured_result is None and not raw.strip() and not text_overflow
    return InvalidStructuredOutput(raw, "missing_output" if missing else "malformed_output")
