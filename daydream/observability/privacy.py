"""The content and diagnostic boundary for an owned tracing session."""

from __future__ import annotations

import functools
import json
import logging
import os
import re
import traceback
from contextlib import contextmanager, suppress
from contextvars import ContextVar
from typing import TYPE_CHECKING, Any
from urllib.parse import unquote, unquote_to_bytes, urlsplit

from daydream.redaction import redact

if TYPE_CHECKING:
    from collections.abc import Iterator, Mapping

#: Resource keys whose values are treated as credentials: the key is retained
#: but the value is replaced before export. Key names themselves never carry
#: secrets; values under these names do. The stems match credential-denoting
#: names (``api_key``, ``AUTH_TOKEN``, ``secret``, ``bearer``) without claiming
#: every key-shaped name such as ``unicode.key``.
_RESOURCE_SECRET_KEY = re.compile(r"api[_-]?key|auth|token|secret|passw(or)?d|credential|bearer|private[_-]?key", re.I)

#: Fixed diagnostic for a rejected operator resource variable. It never echoes
#: a pair, key, or value fragment.
RESOURCE_DIAGNOSTIC = (
    "OTEL_RESOURCE_ATTRIBUTES ignored: malformed, invalid, or duplicate operator resource settings; "
    "using Daydream defaults"
)


#: Variables whose values are operator credentials; flag-like values protect nothing.
_SECRET_ENV_NAME = re.compile(r"KEY|TOKEN|SECRET|PASSWORD|AUTH|HEADERS", re.IGNORECASE)
_FLAG_VALUES = frozenset({"true", "false", "yes", "no", "on", "off", "1", "0", "enabled", "disabled", "null", "none"})


class ResourceParseError(ValueError):
    """A strict operator-resource parse failure; never carries input fragments."""


def _percent_decode(text: str) -> str:
    """Decode OTel-style percent escapes strictly as UTF-8; no lenient fallback."""
    if re.search(r"%(?![0-9A-Fa-f]{2})", text):
        raise ResourceParseError()
    try:
        return unquote_to_bytes(text).decode("utf-8")
    except UnicodeDecodeError:
        raise ResourceParseError() from None


def _has_control_character(text: str) -> bool:
    return any(ord(char) < 32 or ord(char) == 127 for char in text)


def parse_operator_resource_attributes(raw: str) -> dict[str, str]:
    """Decode string attributes; reject the whole variable on malformed input.

    Reject malformed pairs/escapes, empty keys, controls, and duplicate decoded keys.
    """
    attributes: dict[str, str] = {}
    if not raw:
        return attributes
    for pair in raw.split(","):
        if not pair:
            continue
        key, separator, value = pair.partition("=")
        if not separator:
            raise ResourceParseError()
        decoded_key = _percent_decode(key)
        decoded_value = _percent_decode(value)
        if not decoded_key or _has_control_character(decoded_key) or _has_control_character(decoded_value):
            raise ResourceParseError()
        if decoded_key in attributes:
            raise ResourceParseError()
        attributes[decoded_key] = decoded_value
    return attributes


def sanitize_operator_resource_attributes(
    attributes: Mapping[str, str], policy: PrivacyPolicy
) -> dict[str, str]:
    """Copy attributes with secret-key values replaced and literal credentials scrubbed."""
    sanitized: dict[str, str] = {}
    for key, value in attributes.items():
        safe_key = policy.text(key)
        if _RESOURCE_SECRET_KEY.search(safe_key):
            sanitized[safe_key] = "[REDACTED_CREDENTIAL]"
        else:
            sanitized[safe_key] = policy.text(value)
    return sanitized


def environment_secrets(environ: Mapping[str, str]) -> frozenset[str]:
    """Harvest literals from secret-named variables, OTel header pairs (or fragments) and endpoint userinfo."""
    secrets: set[str] = set()
    for name, value in environ.items():
        if value and value.casefold() not in _FLAG_VALUES and _SECRET_ENV_NAME.search(name):
            credentials = [unquote(header.partition("=")[2] if "=" in header else header).strip()
                           for header in (value.split(",") if "HEADERS" in name.upper() else ())]
            secrets.update((value, *credentials, *(credential.partition(" ")[2] for credential in credentials)))
        if "ENDPOINT" in name or name.endswith("_URL"):
            with suppress(ValueError):
                userinfo = (urlsplit(value).username, urlsplit(value).password)
                secrets.update(part for item in userinfo if item for part in (item, unquote(item)))
    return frozenset(secret for secret in secrets if secret)


class PrivacyPolicy:
    """Redact structured secrets and literal credentials known to the operator."""

    def __init__(self, *, capture_content: bool = True, environ: Mapping[str, str] | None = None) -> None:
        self.capture_content = capture_content
        self._secrets = environment_secrets(os.environ if environ is None else environ)

    def text(self, value: str) -> str:
        """Scrub free text before it crosses the telemetry boundary."""
        return redact(value, literals=self._secrets).value

    def value(self, value: Any) -> Any:
        """Build a JSON-safe sanitized copy; arbitrary objects fail closed."""
        try:
            # Serialization rejects unsupported objects and detects cycles before
            # the shared redactor sees them. Never use repr/default=str.
            plain = json.loads(json.dumps(value, allow_nan=False))
        except (TypeError, ValueError, RecursionError):
            return "[UNSERIALIZABLE]"
        return redact(plain, literals=self._secrets).value

    def json(self, value: object) -> str:
        """Encode safe structured content without truncating it."""
        return json.dumps(self.value(value), ensure_ascii=False, separators=(",", ":"))


_diagnostic_policy: ContextVar[PrivacyPolicy | None] = ContextVar("daydream_telemetry_diagnostics", default=None)


def _sanitize_record(record: logging.LogRecord, policy: PrivacyPolicy) -> None:
    """Replace a telemetry record's message with policy-scrubbed text and drop raw arguments."""
    if not policy.capture_content:
        record.msg = "Telemetry transport diagnostic (content capture disabled)"
    else:
        try:
            message = record.getMessage()
            if record.exc_info:
                message += "\n" + "".join(traceback.format_exception(*record.exc_info))
            if record.stack_info:
                message += "\n" + record.stack_info
            record.msg = policy.text(message)
        except Exception:  # noqa: BLE001 - an unformattable diagnostic must not escape raw
            record.msg = "Telemetry diagnostic could not be formatted safely"
    record.args = ()
    record.exc_info = None
    record.exc_text = None
    record.stack_info = None


@functools.cache
def _install_diagnostic_boundary() -> None:
    previous = logging.getLogRecordFactory()

    def factory(*args: object, **kwargs: object) -> logging.LogRecord:
        record = previous(*args, **kwargs)
        policy = _diagnostic_policy.get()
        if policy is not None and record.name.startswith(("opentelemetry", "traceloop", "requests", "urllib3")):
            _sanitize_record(record, policy)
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
