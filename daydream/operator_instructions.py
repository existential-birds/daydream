"""Bounded operator custom instructions for committed reviews.

Validates operator-supplied focus guidance before tracing, source preparation,
or model dispatch, and withholds the raw text from repr, sealed settings,
local evidence, and spans (recording only its character count and SHA-256).
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass, field

from daydream.backends import has_unicode_controls

OPERATOR_INSTRUCTIONS_MAX_CHARS = 4_000
OPERATOR_GUIDANCE_LINE = "Operator guidance (JSON string): "
_HEX_DIGITS = frozenset("0123456789abcdef")


@dataclass(frozen=True)
class OperatorInstructions:
    """Validated operator guidance; text is kept out of repr and recorded telemetry."""

    text: str = field(repr=False)
    characters: int = field(init=False)
    sha256: str = field(init=False)

    def __post_init__(self) -> None:
        object.__setattr__(self, "characters", len(self.text))
        object.__setattr__(self, "sha256", hashlib.sha256(self.text.encode("utf-8")).hexdigest())

    @property
    def descriptor(self) -> dict[str, int | str]:
        """Sealed-result descriptor holding only length and SHA-256, never the text."""
        return {"characters": self.characters, "sha256": self.sha256}

    @property
    def marker(self) -> str:
        """Self-describing replacement for the guidance line in evidence and spans."""
        return f"{OPERATOR_GUIDANCE_LINE}[withheld: {self.characters} characters, sha256 {self.sha256}]"

    def recorded(self, system_prompt: str) -> str:
        """Replace the single guidance line with its marker; fail closed if not uniquely present."""
        lines = system_prompt.split("\n")
        matches = [index for index, line in enumerate(lines) if line.startswith(OPERATOR_GUIDANCE_LINE)]
        if len(matches) != 1:
            return self.marker
        lines[matches[0]] = self.marker
        return "\n".join(lines)


def validate_operator_instructions(value: object) -> OperatorInstructions | None:
    """Validate optional operator instructions; blank text counts as absent.

    Refuses non-strings, inputs exceeding ``OPERATOR_INSTRUCTIONS_MAX_CHARS``
    Unicode code points, lone surrogates, and Unicode control, format, or line/
    paragraph separator characters (via ``has_unicode_controls``) other than
    tab and line feed. Error messages never include the text.
    """
    if value is None:
        return None
    if type(value) is not str:
        raise ValueError("operator instructions must be a string")
    if len(value) > OPERATOR_INSTRUCTIONS_MAX_CHARS:
        raise ValueError(f"operator instructions exceed {OPERATOR_INSTRUCTIONS_MAX_CHARS} characters: {len(value)}")
    for index, ch in enumerate(value):
        if ch in ("\n", "\t"):
            continue
        code = ord(ch)
        if 0xD800 <= code <= 0xDFFF or has_unicode_controls(ch):
            raise ValueError(f"operator instructions contain refused character U+{code:04X} at index {index}")
    if not value.strip():
        return None
    return OperatorInstructions(value)


def is_valid_operator_instructions_descriptor(value: object) -> bool:
    """Return True iff *value* is a strict ``{characters, sha256}`` descriptor."""
    if not isinstance(value, dict) or set(value) != {"characters", "sha256"}:
        return False
    characters, digest = value["characters"], value["sha256"]
    return (
        type(characters) is int
        and 1 <= characters <= OPERATOR_INSTRUCTIONS_MAX_CHARS
        and isinstance(digest, str)
        and len(digest) == 64
        and all(ch in _HEX_DIGITS for ch in digest)
    )


__all__ = [
    "OPERATOR_GUIDANCE_LINE",
    "OPERATOR_INSTRUCTIONS_MAX_CHARS",
    "OperatorInstructions",
    "is_valid_operator_instructions_descriptor",
    "validate_operator_instructions",
]
