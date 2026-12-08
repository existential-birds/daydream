"""Privacy-filtered exception diagnostics with bounded head and root-cause tail.

Render newest-first, redact before truncation, then remove terminal controls
except tabs/newlines. Formatting failures produce fixed markers; nothing is emitted.
"""

from __future__ import annotations

import os
import re
import traceback
import unicodedata
from collections.abc import Mapping
from typing import Final

from daydream.redaction import environment_secrets, redact

#: Fixed marker emitted when any formatting stage fails. Never rendered from
#: the failing formatter's own exception object.
VERBOSE_DIAGNOSTIC_UNAVAILABLE = "[VERBOSE_DIAGNOSTIC_UNAVAILABLE]"
#: Fixed marker inserted exactly once when a diagnostic exceeds the size bound.
VERBOSE_DIAGNOSTIC_TRUNCATED = "[VERBOSE_DIAGNOSTIC_TRUNCATED]"

_MAX_DIAGNOSTIC_BYTES: Final[int] = 65536
_ROOT_CAUSE_TAIL_BYTES: Final[int] = 4096
_CSI_SEQUENCE = re.compile(r"\x1b\[[0-9:;<=>?]*[ -/]*[@-~]")
# The interpreter's chain wording, adapted to newest-first pages: effect on top, cause below.
_DIRECT_CAUSE_LINK = "\nThe above exception was directly caused by the following exception:\n\n"
_CONTEXT_LINK = "\nThe above exception occurred while handling the following exception:\n\n"


_CONTROL_CATEGORIES = frozenset({"Cc", "Cf", "Zl", "Zp"})


def has_unicode_controls(value: str) -> bool:
    """Reject C0/C1 controls, line/paragraph separators and every Unicode format (Cf) character.

    Cf covers bidi controls and zero-width, soft-hyphen and BOM marks; all are refused deliberately.
    """
    return any(unicodedata.category(ch) in _CONTROL_CATEGORIES for ch in value)


def exception_text(exc: BaseException) -> str | None:
    """Read untrusted exception text; None means its formatter failed.

    Callers must still redact and neutralize this text before displaying it.
    """
    try:
        return str(exc)
    except Exception:  # noqa: BLE001 - formatting must not replace the original failure
        return None


def _neutralize_control(value: str) -> str:
    """Drop ANSI CSI and remaining controls, preserving tabs/newlines for traceback structure."""
    return "".join(
        char for char in _CSI_SEQUENCE.sub("", value) if char in "\n\t" or unicodedata.category(char) != "Cc"
    )


def _render_chain(exc: BaseException) -> str:
    """Render the stdlib-computed chain newest-first without locals; group limits bound the size."""
    page: traceback.TracebackException | None = traceback.TracebackException.from_exception(
        exc, capture_locals=False, limit=50, max_group_width=8, max_group_depth=4, compact=True
    )
    pages: list[str] = []
    while page is not None:
        pages.append("".join(page.format(chain=False)))
        if page.__cause__ is not None:
            pages.append(_DIRECT_CAUSE_LINK)
            page = page.__cause__
        elif page.__context__ is not None and not page.__suppress_context__:
            pages.append(_CONTEXT_LINK)
            page = page.__context__
        else:
            page = None
    return "".join(pages)


def _bounded(value: str) -> str:
    """Neutralize controls, then keep a UTF-8-valid head and root-cause tail around one marker."""
    value = _neutralize_control(value)
    raw = value.encode("utf-8")
    if len(raw) <= _MAX_DIAGNOSTIC_BYTES:
        return value
    head_budget = _MAX_DIAGNOSTIC_BYTES - _ROOT_CAUSE_TAIL_BYTES - len(VERBOSE_DIAGNOSTIC_TRUNCATED)
    # raw is valid UTF-8; only a code point split by either cut can be invalid.
    head = raw[:head_budget].decode("utf-8", errors="ignore")
    tail = raw[-_ROOT_CAUSE_TAIL_BYTES:].decode("utf-8", errors="ignore")
    return head + VERBOSE_DIAGNOSTIC_TRUNCATED + tail


def _scrub(text: str, environ: Mapping[str, str] | None) -> str:
    """Redact structured secrets and the operator's literal credentials."""
    return redact(text, literals=environment_secrets(os.environ if environ is None else environ)).value


def sanitize_verbose_message(message: BaseException | str, *, environ: Mapping[str, str] | None = None) -> str:
    """Safely format, redact and neutralize one fatal panel message; failure yields empty.

    Exception conversion occurs inside the boundary because __str__ may raise.
    """
    try:
        text = exception_text(message) if isinstance(message, BaseException) else message
        return "" if text is None else _neutralize_control(_scrub(text, environ))
    except Exception:  # noqa: BLE001 - fail closed to an empty panel
        return ""


def format_verbose_exception(exc: BaseException, *, environ: Mapping[str, str] | None = None) -> str:
    """Render a redacted, bounded chain with notes and no captured local variables.

    A raising top-level message fails closed rather than getting the stdlib placeholder.
    The complete rendering is redacted before the single size cap, so no credential can
    straddle a cut. Any formatting failure returns the fixed unavailable marker.
    """
    try:
        if exception_text(exc) is None:
            return VERBOSE_DIAGNOSTIC_UNAVAILABLE
        return _bounded(_scrub(_render_chain(exc), environ))
    except Exception:  # noqa: BLE001 - every stage fails closed to the marker
        return VERBOSE_DIAGNOSTIC_UNAVAILABLE
