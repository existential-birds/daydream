"""The content and diagnostic boundary for an owned tracing session."""

from __future__ import annotations

import functools
import json
import logging
import os
import re
import traceback
from contextlib import contextmanager
from contextvars import ContextVar
from typing import TYPE_CHECKING
from urllib.parse import unquote_to_bytes

from daydream.redaction import environment_secrets, redact

if TYPE_CHECKING:
    from collections.abc import Iterator, Mapping

    from pydantic import JsonValue

#: Resource keys whose values are credentials: the key is retained but the value is replaced before
#: export. The stems match credential-denoting names (``api_key``, ``AUTH_TOKEN``, ``secret``,
#: ``bearer``) without claiming every key-shaped name such as ``unicode.key``.
_RESOURCE_SECRET_KEY = re.compile(r"api[_-]?key|auth|token|secret|passw(or)?d|credential|bearer|private[_-]?key", re.I)
#: Fixed diagnostic for a rejected operator resource variable; it never echoes a pair, key or value.
RESOURCE_DIAGNOSTIC = (
    "OTEL_RESOURCE_ATTRIBUTES ignored: malformed, invalid, or duplicate operator resource settings; "
    "using Daydream defaults"
)


class ResourceParseError(ValueError):
    """A strict operator-resource parse failure; never carries input fragments."""


def _decoded(text: str) -> str:
    """Decode OTel-style percent escapes strictly as UTF-8, rejecting control characters."""
    if re.search(r"%(?![0-9A-Fa-f]{2})", text):
        raise ResourceParseError
    try:
        decoded = unquote_to_bytes(text).decode("utf-8")
    except UnicodeDecodeError:
        raise ResourceParseError from None
    if any(ord(char) < 32 or ord(char) == 127 for char in decoded):
        raise ResourceParseError
    return decoded


def parse_operator_resource_attributes(raw: str) -> dict[str, str]:
    """Decode string attributes; reject the whole variable on malformed pairs or escapes, empty keys,
    controls, or duplicate decoded keys."""
    attributes: dict[str, str] = {}
    for pair in filter(None, raw.split(",")):
        key, separator, value = pair.partition("=")
        decoded_key = _decoded(key)
        if not separator or not decoded_key or decoded_key in attributes:
            raise ResourceParseError
        attributes[decoded_key] = _decoded(value)
    return attributes


def sanitize_operator_resource_attributes(attributes: Mapping[str, str], policy: PrivacyPolicy) -> dict[str, str]:
    """Copy attributes with secret-key values replaced and literal credentials scrubbed."""
    safe = {policy.text(key): value for key, value in attributes.items()}
    return {key: "[REDACTED_CREDENTIAL]" if _RESOURCE_SECRET_KEY.search(key) else policy.text(value)
            for key, value in safe.items()}


class PrivacyPolicy:
    """Redact structured secrets and literal credentials known to the operator."""

    def __init__(self, *, capture_content: bool = True, environ: Mapping[str, str] | None = None) -> None:
        self.capture_content = capture_content
        self._secrets = environment_secrets(os.environ if environ is None else environ)

    def text(self, value: str) -> str:
        """Scrub free text before it crosses the telemetry boundary."""
        return redact(value, literals=self._secrets).value

    def value(self, value: object) -> JsonValue:
        """Build a JSON-safe sanitized copy; arbitrary objects fail closed."""
        try:
            # Serialization rejects unsupported objects and detects cycles before the shared redactor
            # sees them. Never use repr/default=str.
            plain: JsonValue = json.loads(json.dumps(value, allow_nan=False))
        except (TypeError, ValueError, RecursionError):
            return "[UNSERIALIZABLE]"
        return redact(plain, literals=self._secrets).value

    def json(self, value: object) -> str:
        """Encode safe structured content without truncating it."""
        return json.dumps(self.value(value), ensure_ascii=False, separators=(",", ":"))


_diagnostic_policy: ContextVar[PrivacyPolicy | None] = ContextVar("daydream_telemetry_diagnostics", default=None)


def _safe_message(record: logging.LogRecord, policy: PrivacyPolicy) -> str:
    if not policy.capture_content:
        return "Telemetry transport diagnostic (content capture disabled)"
    try:
        message = record.getMessage()
        if record.exc_info:
            message += "\n" + "".join(traceback.format_exception(*record.exc_info))
        if record.stack_info:
            message += "\n" + record.stack_info
    except Exception:  # noqa: BLE001 - an unformattable diagnostic must not escape raw
        return "Telemetry diagnostic could not be formatted safely"
    return policy.text(message)


@functools.cache
def _install_diagnostic_boundary() -> None:
    previous = logging.getLogRecordFactory()

    def factory(*args: object, **kwargs: object) -> logging.LogRecord:
        record = previous(*args, **kwargs)
        policy = _diagnostic_policy.get()
        if policy is not None and record.name.startswith(("opentelemetry", "traceloop", "requests", "urllib3")):
            # Replace the message with policy-scrubbed text and drop raw arguments.
            record.msg, record.args = _safe_message(record, policy), ()
            record.exc_info = record.exc_text = record.stack_info = None
        return record

    logging.setLogRecordFactory(factory)


@contextmanager
def diagnostic_scope(policy: PrivacyPolicy) -> Iterator[None]:
    """Sanitize only telemetry logs emitted in this operation/thread's context."""
    _install_diagnostic_boundary()
    token = _diagnostic_policy.set(policy)
    try:
        yield
    finally:
        _diagnostic_policy.reset(token)
