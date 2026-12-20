"""Host-tool payload types, terminal outcomes and the binding's pure authority transitions.

A binding is ``Closed`` between attempts, ``Open`` while an attempt serves it,
``Accepting`` while its one acceptance callback runs, then ``Accepted`` or ``Failed``
for good. A revocation that arrives during the callback is kept on ``Accepting``.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal, TypedDict

from pydantic import JsonValue, ValidationError

from daydream.redaction import redact_structured_text
from daydream.retry import FailureClass

if TYPE_CHECKING:
    from collections.abc import Callable, Mapping, Sequence, Set

type JsonObject = dict[str, JsonValue]
MAX_REJECTION_BYTES = 1024
# Conservative byte/token ratio for preflight only; providers tokenize differently.
BYTES_PER_TOKEN_ESTIMATE = 3
PI_VERSION = "1.10.0"
# Pi compaction defaults (dist/core/compaction) when native settings omit them.
PI_DEFAULT_COMPACTION = {"reserve_tokens": 16384, "keep_recent_tokens": 20000}


def bounded_message(message: str, *, limit: int = MAX_REJECTION_BYTES) -> str:
    return redact_structured_text(message).encode("utf-8", errors="replace")[:limit].decode("utf-8", errors="ignore")


class HostToolRejected(Exception):
    """Explicitly correctable payload failure before any domain mutation."""

    def __init__(self, message: str, *, code: str = "invalid_submission") -> None:
        super().__init__(bounded_message(message))
        self.code = bounded_message(code, limit=64)


HostToolFailureCode = Literal[
    "input_unavailable", "evidence_incomplete", "authority_closed", "deadline_expired", "capacity_exhausted",
    "native_correlation", "native_readiness", "invalid_frame", "callback_failed", "invalid_result",
    "native_capacity",
]


class HostToolFatal(Exception):
    """Trusted terminal host outcome; native details cannot assert this guarantee."""

    def __init__(self, message: str, *, code: HostToolFailureCode, preacceptance: bool = True) -> None:
        suffix = (" Changing the submission cannot resolve this failure." if preacceptance else
                  " Acceptance may already have occurred; do not resubmit.")
        super().__init__(bounded_message(message, limit=768) + suffix)
        self.code = code
        # Its stop's backend category; the binding's deadline is the ledger's own limit.
        self.category = code.upper()
        if code == "deadline_expired":
            self.reason_code = "host_wall_budget_exhaustion"
        elif code == "evidence_incomplete":
            self.reason_code = "evidence_incomplete"
        self.preacceptance = preacceptance
        self.outcome: Literal["fatal", "indeterminate"] = "fatal" if preacceptance else "indeterminate"


class HostToolCallBudgetExceeded(HostToolFatal):
    """The ledger's tool-call allocation cannot authorize further work."""
    reason_code = "host_tool_budget_exhaustion"

    def __init__(self, message: str, *, preacceptance: bool = True) -> None:
        super().__init__(message, code="capacity_exhausted", preacceptance=preacceptance)


class UnsubmittedTurn(Exception):
    """A completed native turn with nothing accepted or failed: one fresh attempt, then ``missing_output``."""
    failure_class = FailureClass.MISSING_OUTPUT
    category = "MISSING_OUTPUT"
    max_retries = 1
    reason_code = "missing_output"


@dataclass(frozen=True)
class HostTool:
    """One charged nonterminal model tool served synchronously by the host.

    The callback validates its arguments (Pydantic) before any change; a ``ValidationError``
    or ``HostToolRejected`` is a correctable rejection. ``mutating`` callbacks install domain
    state at the same closure-first boundary as terminal acceptance, so an unexpected
    failure is indeterminate; read-only callbacks never change domain state.
    """
    schema: JsonObject
    callback: Callable[[JsonObject], object]
    mutating: bool = False


@dataclass(frozen=True)
class NativeCapacityRequirement:
    """Whole-invocation bytes that must fit the native model before provider work."""
    largest_tool_result_bytes: int
    submission_bytes: int


def encode_strict(value: object, *, sort_keys: bool = False) -> str:
    """Strict UTF-8 JSON, or ValueError for anything that cannot round-trip."""
    try:
        encoded = json.dumps(value, ensure_ascii=False, allow_nan=False, sort_keys=sort_keys, separators=(",", ":"))
        encoded.encode("utf-8", errors="strict")
    except (TypeError, ValueError, RecursionError) as exc:
        raise ValueError("not strict JSON") from exc
    return encoded


def arguments_key(arguments: object, *, max_bytes: int) -> str:
    """Canonical strict JSON key for terminal arguments, raising ``HostToolRejected`` on oversize/non-dict."""
    try:
        encoded = encode_strict(arguments, sort_keys=True)
    except ValueError:
        raise HostToolRejected(
            "Invalid structured_output arguments; submit a JSON object with valid UTF-8 text") from None
    if len(encoded.encode()) > max_bytes:
        raise HostToolRejected(
            f"The entire structured_output argument object exceeds {max_bytes} UTF-8 bytes; "
            "reduce the submitted arguments before retrying")
    if not isinstance(arguments, dict):
        raise HostToolRejected("Invalid structured_output arguments; submit a JSON object")
    return encoded


def consecutive_rejection_fatal(limit: int, rejection_error: HostToolRejected) -> HostToolFatal:
    """Fail closed after *limit* consecutive rejected mutating submissions."""
    fatal = HostToolFatal(
        f"{limit} consecutive submissions were rejected; ending attempt with incomplete evidence. "
        f"Rejected submission: {rejection_error}",
        code="evidence_incomplete", preacceptance=True,
    )
    fatal.__cause__ = rejection_error
    return fatal


def bounded_json_result(value: object, extra: JsonObject, *, max_bytes: int) -> JsonObject | None:
    """Canonicalize and size-bound a callback result dict, or return ``None`` if invalid/oversized."""
    if not isinstance(value, dict):
        return None
    try:
        encoded = encode_strict({**value, **extra})
    except ValueError:
        return None
    if len(encoded.encode()) > max_bytes:
        return None
    result: JsonObject = json.loads(encoded)
    return result


_MAX_VALIDATION_DETAILS = 4


def _fits_rejection(message: str) -> bool:
    return (len(message.encode("utf-8", errors="replace")) <= MAX_REJECTION_BYTES
            and len(redact_structured_text(message).encode("utf-8", errors="replace")) <= MAX_REJECTION_BYTES)


def _validation_detail(error_type: str, loc: Sequence[int | str], message: str) -> str:
    path_parts, detail = (loc[:-1], "unexpected field") if error_type == "extra_forbidden" else (loc, message)
    return "$" + "".join(f"[{json.dumps(part)}]" for part in path_parts) + f": {detail}"


def _pack_validation_rejection(name: str, details: Sequence[str]) -> str:
    fallback = f"Invalid {name} arguments"
    if not _fits_rejection(fallback):
        return "Invalid arguments"
    best = fallback
    for count in range(1, min(len(details), _MAX_VALIDATION_DETAILS) + 1):
        omitted = len(details) - count
        suffix = f"; +{omitted} more" if omitted else ""
        candidate = f"{fallback} at {'; '.join(details[:count])}{suffix}"
        if not _fits_rejection(candidate):
            break
        best = candidate
    return best


def rejection(name: str, error: HostToolRejected | ValidationError) -> HostToolRejected:
    """A callback's own correction, or Pydantic's field errors without submitted values."""
    if isinstance(error, HostToolRejected):
        return HostToolRejected(str(error), code=error.code)
    details = list(dict.fromkeys(
        _validation_detail(item["type"], item["loc"], item["msg"])
        for item in error.errors(include_url=False, include_input=False, include_context=False)
    ))
    return HostToolRejected(_pack_validation_rejection(name, details))


class BindingOptions(TypedDict, total=False):
    """What one binding grants beyond the terminal submission."""
    allowed_tools: Set[str] | None
    host_tools: Mapping[str, HostTool] | None
    reserves: Mapping[str, JsonValue] | None
    native_requirement: NativeCapacityRequirement | None
    protected_submission: bool
    validate: Callable[[], None] | None
    retry_unsubmitted: bool


def utf8_size(text: str) -> int:
    try:
        return len(text.encode())
    except UnicodeError:
        return 0


def _field(value: object, key: str) -> object:
    return value.get(key) if isinstance(value, dict) else None


def _positive(value: object) -> int | None:
    return value if type(value) is int and value > 0 else None


def native_capacity(reported: object, requirement: NativeCapacityRequirement | None,
                    prompt_bytes: int) -> tuple[JsonObject, str | None]:
    """Pi's reported model/compaction limits as evidence, and the refusal when the invocation cannot fit."""
    model, settings = _field(reported, "model"), _field(reported, "compaction")
    window, max_tokens = _positive(_field(model, "context_window")), _positive(_field(model, "max_tokens"))
    enabled = _field(settings, "enabled")
    evidence: JsonObject = {"context_window": window, "max_tokens": max_tokens,
                            "compaction_enabled": enabled if isinstance(enabled, bool) else None}
    reserve = 0
    for key, default in PI_DEFAULT_COMPACTION.items():
        value = _positive(_field(settings, key))
        evidence[key] = reserved = default if value is None else value
        evidence[f"{key}_source"] = f"pi_{PI_VERSION}_default" if value is None else "native_settings"
        reserve += reserved
    if requirement is None:
        return evidence, None
    context = reserve + -(-(prompt_bytes + requirement.largest_tool_result_bytes + requirement.submission_bytes)
                          // BYTES_PER_TOKEN_ESTIMATE)
    output = -(-requirement.submission_bytes // BYTES_PER_TOKEN_ESTIMATE)
    evidence.update(required_context_tokens=context, required_output_tokens=output)
    if window is None or max_tokens is None:
        return evidence, ("Native model context/output limits are unavailable before provider work; "
                          "declare contextWindow and maxTokens in the native model registry")
    if window >= context and max_tokens >= output:
        return evidence, None
    return evidence, (f"Native model limits cannot fit this review invocation: needs contextWindow >= {context} "
                      f"(instructions, largest tool result, bounded submission, compaction reserve and kept "
                      f"context) and maxTokens >= {output}; observed contextWindow {window} and maxTokens "
                      f"{max_tokens}. Select a model with larger native limits or adjust native compaction settings.")


@dataclass(frozen=True)
class Open:
    """Authority is open for the current native attempt."""


@dataclass(frozen=True)
class Closed:
    """No authority: between attempts, or permanently revoked when ``final``."""
    final: bool = False


@dataclass(frozen=True)
class Accepting:
    """The acceptance callback is running; an unexpected failure prohibits replay."""
    revoked: Closed | None = None


@dataclass(frozen=True)
class Accepted:
    """One terminal submission was accepted; authority is closed for good."""
    result: dict[str, JsonValue]
    identity: tuple[str, str]


@dataclass(frozen=True)
class Failed[E: Exception]:
    """The first terminal host condition; ``accepted`` is kept when it followed acceptance."""
    error: E
    accepting: bool = False
    accepted: Accepted | None = None


type BindingState[E: Exception] = Open | Accepting | Accepted | Failed[E] | Closed


def acceptance[E: Exception](state: BindingState[E]) -> Accepted | None:
    return state if isinstance(state, Accepted) else state.accepted if isinstance(state, Failed) else None


def possibly_accepted[E: Exception](state: BindingState[E]) -> bool:
    """Unexpected callback failures cannot authorize replay of a mutation."""
    return isinstance(state, Accepting | Accepted) or (isinstance(state, Failed) and (
        state.accepting or state.accepted is not None))


def authority_open[E: Exception](state: BindingState[E]) -> bool:
    return isinstance(state, Open) or (isinstance(state, Accepting) and state.revoked is None)


def permanently_closed[E: Exception](state: BindingState[E]) -> bool:
    return isinstance(state, Accepted | Failed) or (isinstance(state, Closed) and state.final)


def failed[E: Exception](state: BindingState[E], error: E) -> Failed[E]:
    """The first terminal condition wins."""
    if isinstance(state, Failed):
        return state
    return Failed(error, accepting=isinstance(state, Accepting), accepted=acceptance(state))


def revoked[E: Exception](state: BindingState[E], closed: Closed) -> BindingState[E]:
    """Close open authority; a final closure also makes an attempt's closure permanent."""
    if isinstance(state, Open) or (isinstance(state, Closed) and closed.final):
        return closed
    if isinstance(state, Accepting) and (state.revoked is None or closed.final):
        return Accepting(revoked=closed)
    return state


def refused[E: Exception](state: BindingState[E]) -> BindingState[E]:
    """A refused acceptance reopens authority unless the callback's run revoked it."""
    if isinstance(state, Accepting):
        return Open() if state.revoked is None else state.revoked
    return state
