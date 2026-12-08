"""Backend-failure classification and the bounded retry ladder's delay policy.

One module owns which failures may retry (``classify_failure``), how a native error
message maps to a category (``message_category``), the per-backend retry settings
and the delay before the next attempt. Explicit permanent conditions take precedence
over transient message hints; exception text goes through the shared safe conversion.
"""

from __future__ import annotations

import math
import random
import re
from collections.abc import Mapping
from dataclasses import dataclass
from enum import StrEnum

from daydream.diagnostics import exception_text
from daydream.json_utils import extract_json


class FailureClass(StrEnum):
    """The outcome classes a backend failure can fall into."""

    RATE_LIMIT = "RATE_LIMIT"
    SERVER_ERROR = "SERVER_ERROR"
    TIMEOUT = "TIMEOUT"
    TRANSPORT = "TRANSPORT"
    AUTH_CONFIG = "AUTH_CONFIG"
    SCHEMA = "SCHEMA"
    TOOL_POLICY = "TOOL_POLICY"
    PERMANENT = "PERMANENT"
    NOT_RETRYABLE = "NOT_RETRYABLE"


_PERMANENT = frozenset({FailureClass.AUTH_CONFIG, FailureClass.SCHEMA, FailureClass.TOOL_POLICY,
                        FailureClass.PERMANENT, FailureClass.NOT_RETRYABLE})
# Backend diagnostic categories that name a transient class; the stream families are transport failures.
_TRANSIENT = {"RATE_LIMIT": FailureClass.RATE_LIMIT, "SERVER_ERROR": FailureClass.SERVER_ERROR,
              "TIMEOUT": FailureClass.TIMEOUT, "TRANSPORT": FailureClass.TRANSPORT,
              "STREAM_DROP": FailureClass.TRANSPORT, "STREAM_TRUNCATION": FailureClass.TRANSPORT}
# A bare "provider" is a generic noun in transient failures too ("provider rate limit").
_PERMANENT_MESSAGE = re.compile(r"credential|api[ _-]?key|not configured|model not found|schema validation"
                                r"|additionalproperties|not authenticated", re.IGNORECASE)
_RETRY_HINT = re.compile(r"retry[- ]after[:\s]+([+-]?\d+(?:\.\d+)?)", re.IGNORECASE)

# Native message categories, first match wins: a 503 is irrelevant if the model does not exist.
_MESSAGE_CATEGORIES: tuple[tuple[str, re.Pattern[str]], ...] = tuple(
    # DOTALL: a multi-line native message is classified as a whole, never by its first line.
    (category, re.compile(pattern, re.DOTALL)) for category, pattern in (
        ("AUTH_CONFIG", r"auth|credential|api[ _]key|configuration|not configured|model not found"),
        ("SCHEMA", r"schema validation|additionalproperties|structured output"),
        ("RATE_LIMIT", r"\b429\b|rate[ _]limit|too many requests"),
        ("SERVER_ERROR", r"\b50[23]\b|bad gateway|service unavailable|server error"),
        # Affirmative overload/capacity/throttle wording; "not overloaded" and "capacity planning" are healthy.
        ("SERVER_ERROR", r"^(?!.*(?:\bnot\s+overloaded\b|\bcapacity\s+planning\b)).*(?:\boverload(?:ed|ing)?\b"
                         r"|\bcapacity\s+(?:unavailable|exceeded|limit|limited|full|reached)\b"
                         r"|(?:^|[.:!?])\s*(?:the\s+)?(?:model|service|provider)\s+is\s+temporarily\s+at\s+"
                         r"capacity(?=[.!]|$)|\bthrottl(?:e|ed|ing)\b)"),
        ("TIMEOUT", r"timed out|timeout|deadline exceeded"),
        ("STREAM_TRUNCATION", r"finish_reason.*(?:stream|end)|(?:stream|end).*finish_reason"),
        ("STREAM_DROP", r"terminated|econnreset|connection reset|socket hang up|premature close|epipe"
                        r"|other side closed|und_err_socket"),
        ("PROCESS_EXIT", r"cli exited with return code"),
    ))


@dataclass(frozen=True)
class RetryDecision:
    """The classifier's total verdict for one failure."""

    failure_class: FailureClass
    retries_allowed: bool


@dataclass(frozen=True)
class RetryPolicy:
    """Complete retry settings owned by one constructed backend; invalid settings refuse dispatch."""

    attempts: int
    base_delay_s: float
    max_delay_s: float

    def __post_init__(self) -> None:
        if self.attempts < 0:
            raise ValueError("retry attempts must be >= 0")
        for label, value in (("base", self.base_delay_s), ("max", self.max_delay_s)):
            if not math.isfinite(value) or value < 0:
                raise ValueError(f"retry {label} delay must be finite and >= 0")
        if self.base_delay_s > self.max_delay_s:
            raise ValueError(f"retry_base_delay_s ({self.base_delay_s}) must not exceed "
                             f"retry_max_delay_s ({self.max_delay_s})")


def retry_policy_from_environment(environment: Mapping[str, str], *, backend: str) -> RetryPolicy:
    """Read the operator's attempt count; delays are fixed per backend."""
    raw = environment.get("DAYDREAM_PI_RETRY_ATTEMPTS", "20")
    attempts = int(raw) if raw.isdigit() else 20
    return RetryPolicy(attempts=attempts, base_delay_s=10.0 if backend == "pi" else 2.0, max_delay_s=120.0)


def message_category(message: str) -> str:
    """Categorize a native error message; permanent conditions precede transient tokens."""
    lower = message.casefold()
    return next((category for category, pattern in _MESSAGE_CATEGORIES if pattern.search(lower)), "UNKNOWN")


def _declared_class(value: object) -> FailureClass | None:
    if isinstance(value, FailureClass):
        return value
    if isinstance(value, str):
        return next((member for member in FailureClass if value in {member.value, member.name}), None)
    return None


def _permanent_class(exc: BaseException, category: str) -> FailureClass | None:
    """A declared class, policy stop, permanent category, flag or message; host attributes come first."""
    if (declared := _declared_class(getattr(exc, "failure_class", None))) is not None:
        return declared
    if getattr(exc, "tool_policy_stop", False):
        return FailureClass.TOOL_POLICY
    if category in {FailureClass.AUTH_CONFIG, FailureClass.SCHEMA}:
        return FailureClass(category)
    if getattr(exc, "permanent", False) or _PERMANENT_MESSAGE.search(exception_text(exc) or ""):
        return FailureClass.PERMANENT
    return None


def _failure_class(exc: BaseException) -> FailureClass:
    raw = getattr(exc, "category", None)
    category = raw.upper() if isinstance(raw, str) else ""
    if (permanent := _permanent_class(exc, category)) is not None:
        return permanent
    if getattr(exc, "retryable", False):
        return _TRANSIENT.get(category, FailureClass.SERVER_ERROR)
    # Without a retryable flag, a transient category decides.
    return FailureClass.NOT_RETRYABLE if hasattr(exc, "retryable") else _TRANSIENT.get(
        category, FailureClass.NOT_RETRYABLE)


def classify_failure(exc: BaseException) -> RetryDecision:
    """Classify *exc*: declared class, policy stop, permanent category/flag/message, then transient."""
    failure_class = _failure_class(exc)
    return RetryDecision(failure_class, failure_class not in _PERMANENT)


def decode_retry_seconds(raw: object) -> float | None:
    """Decode a finite nonnegative wait in seconds; bools, nonnumbers and negatives are refused."""
    if isinstance(raw, bool) or not isinstance(raw, (int, float, str)):
        return None
    try:
        value = float(raw)
    except (ValueError, OverflowError):
        return None
    return value if math.isfinite(value) and value >= 0 else None


def parse_message_retry_hint(message: str) -> float | None:
    """A structured ``metadata.headers.Retry-After`` value wins; the plain-text token is the fallback."""
    payload = extract_json(message) if message else None
    metadata = payload.get("metadata") if isinstance(payload, Mapping) else None
    headers = metadata.get("headers") if isinstance(metadata, Mapping) else None
    if isinstance(headers, Mapping):
        for key, value in headers.items():
            if isinstance(key, str) and key.strip().lower() == "retry-after":
                hint = decode_retry_seconds(value)
                if hint is not None:
                    return hint
    match = _RETRY_HINT.search(message)
    return decode_retry_seconds(match.group(1)) if match else None


def retry_hint(exc: BaseException) -> float | None:
    """A valid ``retry_after`` attribute, else the message token; a malformed attribute means jitter."""
    attribute = getattr(exc, "retry_after", None)
    if attribute is None:
        return parse_message_retry_hint(exception_text(exc) or "")
    return decode_retry_seconds(attribute) if isinstance(attribute, (int, float)) else None


def sample_retry_delay(cap: float) -> float:
    """Unseeded full jitter; callers clamp again against hostile samples."""
    return random.uniform(0.0, cap) if cap > 0 else 0.0


def plan_retry_delay(policy: RetryPolicy, *, attempt: int, deadline_remaining_s: float | None,
                     hint: float | None) -> float | None:
    """A hint is waited in full unless it outlasts the deadline (None); otherwise capped jitter."""
    if hint is not None:
        return None if deadline_remaining_s is not None and hint > deadline_remaining_s else max(hint, 0.0)
    cap = min(policy.base_delay_s * (2 ** attempt), policy.max_delay_s)
    if deadline_remaining_s is not None:
        cap = min(cap, deadline_remaining_s)
    cap = max(cap, 0.0)
    return float(min(sample_retry_delay(cap), cap))
