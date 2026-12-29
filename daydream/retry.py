"""Backend-failure classification and the bounded retry ladder's delay policy and wait credit.

Explicit permanent conditions take precedence over transient message hints; exception
text goes through the shared safe conversion.
"""

from __future__ import annotations

import math
import random
import re
from contextlib import contextmanager
from dataclasses import dataclass
from enum import StrEnum
from threading import RLock
from typing import TYPE_CHECKING, Literal

from daydream.diagnostics import exception_text
from daydream.json_utils import extract_json

if TYPE_CHECKING:
    from collections.abc import Callable, Iterator, Mapping

type RetrySuppression = Literal["possibly_accepted", "fatal_error", "outage_circuit"]


class FailureClass(StrEnum):
    """The outcome classes a backend failure can fall into."""
    RATE_LIMIT = "RATE_LIMIT"
    SERVER_ERROR = "SERVER_ERROR"
    TIMEOUT = "TIMEOUT"
    TRANSPORT = "TRANSPORT"
    MISSING_OUTPUT = "MISSING_OUTPUT"
    AUTH_CONFIG = "AUTH_CONFIG"
    SPENDING_LIMIT = "SPENDING_LIMIT"
    SCHEMA = "SCHEMA"
    TOOL_POLICY = "TOOL_POLICY"
    PERMANENT = "PERMANENT"
    NOT_RETRYABLE = "NOT_RETRYABLE"


_TRANSIENT = {"RATE_LIMIT": FailureClass.RATE_LIMIT, "SERVER_ERROR": FailureClass.SERVER_ERROR,
              "TIMEOUT": FailureClass.TIMEOUT, "TRANSPORT": FailureClass.TRANSPORT,
              "STREAM_DROP": FailureClass.TRANSPORT, "STREAM_TRUNCATION": FailureClass.TRANSPORT}
_RETRYABLE = frozenset({*_TRANSIENT.values(), FailureClass.MISSING_OUTPUT})
# A bare "provider" is a generic noun in transient failures too ("provider rate limit").
_PERMANENT_MESSAGE = re.compile(r"credential|api[ _-]?key|not configured|model not found|schema validation"
                                r"|additionalproperties|not authenticated", re.IGNORECASE)
_RETRY_HINT = re.compile(r"retry[- ]after[:\s]+([+-]?\d+(?:\.\d+)?)", re.IGNORECASE)

# Native message categories, first match wins: a 503 is irrelevant if the model does not exist.
_MESSAGE_CATEGORIES: tuple[tuple[str, re.Pattern[str]], ...] = tuple(
    # DOTALL: a multi-line native message is classified as a whole, never by its first line.
    (category, re.compile(pattern, re.DOTALL)) for category, pattern in (
        # OpenRouter's limit_source, or its message without one. Its "api_key" scope would read as AUTH_CONFIG.
        ("SPENDING_LIMIT", r"openrouter_(?:key_limit|guardrail_budget|workspace_budget|credits)\b"
                           r"|insufficient credits|(?:key|budget) limit exceeded"),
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
    """Complete retry settings owned by one constructed backend; invalid settings refuse dispatch.

    ``wait_credit_s`` is the most backoff wait credited back to one budget tree's deadlines; None is uncapped."""
    attempts: int
    base_delay_s: float
    max_delay_s: float
    wait_credit_s: float | None = None

    def __post_init__(self) -> None:
        delays = (self.base_delay_s, self.max_delay_s, self.wait_credit_s or 0.0)
        if self.attempts < 0 or not all(math.isfinite(value) and value >= 0 for value in delays):
            raise ValueError("retry attempts, delays and wait credit must be finite and >= 0")
        if self.base_delay_s > self.max_delay_s:
            raise ValueError(f"retry_base_delay_s ({self.base_delay_s}) must not exceed "
                             f"retry_max_delay_s ({self.max_delay_s})")


def retry_policy_from_environment(environment: Mapping[str, str], *, backend: str) -> RetryPolicy:
    """Read the operator's attempt count and wait-credit allowance (unset or malformed: uncapped); delays are fixed."""
    raw = environment.get("DAYDREAM_PI_RETRY_ATTEMPTS", "20")
    return RetryPolicy(int(raw) if raw.isdigit() else 20, 10.0 if backend == "pi" else 2.0, 120.0,
                       decode_retry_seconds(environment.get("DAYDREAM_RETRY_WAIT_CREDIT_S")))


def message_category(message: str) -> str:
    """Categorize a native error message; permanent conditions precede transient tokens."""
    lower = message.casefold()
    return next((category for category, pattern in _MESSAGE_CATEGORIES if pattern.search(lower)), "UNKNOWN")


def _failure_class(exc: BaseException) -> FailureClass:
    """A declared class, a permanent category or message, then the retryable flag and transient category."""
    declared = getattr(exc, "failure_class", None)
    if isinstance(declared, FailureClass):
        return declared
    raw = getattr(exc, "category", None)
    category = raw.upper() if isinstance(raw, str) else ""
    if category in {FailureClass.AUTH_CONFIG, FailureClass.SPENDING_LIMIT, FailureClass.SCHEMA}:
        return FailureClass(category)
    if _PERMANENT_MESSAGE.search(exception_text(exc) or ""):
        return FailureClass.PERMANENT
    if getattr(exc, "retryable", False):
        return _TRANSIENT.get(category, FailureClass.SERVER_ERROR)
    # Without a retryable attribute, a transient category decides.
    return FailureClass.NOT_RETRYABLE if hasattr(exc, "retryable") else _TRANSIENT.get(
        category, FailureClass.NOT_RETRYABLE)


def classify_failure(exc: BaseException) -> RetryDecision:
    """Classify *exc*; transient classes and missing output may retry."""
    failure_class = _failure_class(exc)
    return RetryDecision(failure_class, failure_class in _RETRYABLE)


def decode_retry_seconds(raw: object) -> float | None:
    """Decode a finite nonnegative wait in seconds; bools, nonnumbers and negatives are refused."""
    if isinstance(raw, bool) or not isinstance(raw, (int, float, str)):
        return None
    try:
        value = float(raw)
    except (ValueError, OverflowError):
        return None
    return value if math.isfinite(value) and value >= 0 else None


def _member(value: object, key: str) -> object:
    return value.get(key) if isinstance(value, dict) else None


def parse_message_retry_hint(message: str) -> float | None:
    """A valid structured ``metadata.headers.Retry-After`` wins; the plain-text token is the fallback."""
    headers = _member(_member(extract_json(message) if message else None, "metadata"), "headers")
    hints = [decode_retry_seconds(value) for key, value in headers.items()
             if str(key).strip().lower() == "retry-after"] if isinstance(headers, dict) else []
    match = _RETRY_HINT.search(message)
    return next((hint for hint in hints if hint is not None),
                decode_retry_seconds(match.group(1)) if match else None)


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
    """Capped exponential jitter, never below a server hint; None when the hint outlasts the deadline."""
    remaining = math.inf if deadline_remaining_s is None else deadline_remaining_s
    if hint is not None and hint > remaining:
        return None
    cap = max(min(policy.base_delay_s * (2 ** attempt), policy.max_delay_s, remaining), 0.0)
    return float(max(min(sample_retry_delay(cap), cap), hint or 0.0))


class WaitCredit:
    """Backoff wall time credited back to one budget tree's deadlines; callers supply the clock.

    Time counts once while any wait is in progress, however many siblings wait together, so every waiter regains
    at least its own wait; ``cap`` bounds the total (None is uncapped).
    """

    def __init__(self) -> None:
        self.seconds, self._waiting, self._marked, self._lock = 0.0, 0, 0.0, RLock()

    @contextmanager
    def wait(self, now: Callable[[], float], cap: float | None) -> Iterator[None]:
        self._mark(now(), 1, cap)
        try:
            yield
        finally:
            self._mark(now(), -1, cap)

    def _mark(self, now: float, step: int, cap: float | None) -> None:
        """Credit the time since the last mark if a wait was in progress, then enter or leave one."""
        with self._lock:
            gained = now - self._marked if self._waiting else 0.0
            self.seconds += gained if cap is None else min(gained, max(0.0, cap - self.seconds))
            self._marked, self._waiting = now, self._waiting + step
