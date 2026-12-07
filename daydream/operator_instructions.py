"""Bounded operator custom instructions for committed reviews.

Validates operator-supplied focus guidance before tracing, source preparation,
or model dispatch, and withholds the raw text from repr, sealed settings,
local evidence, and spans (recording only its character count and SHA-256).
"""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass, field

OPERATOR_INSTRUCTIONS_MAX_CHARS = 4_000
OPERATOR_GUIDANCE_LINE = "Operator guidance (JSON string): "
_REFUSED_CHARS = re.compile(
    r"(?![\t\n])["  # tab and line feed are the allowed C0 controls
    r"\x00-\x1f"  # C0 controls
    r"\x7f-\x9f"  # DEL and C1 controls
    r"\u2028\u2029"  # line and paragraph separators
    r"\u061c\u200e\u200f\u202a-\u202e\u2066-\u2069"  # Bidi_Control
    r"\ud800-\udfff"  # lone surrogates
    r"\ufeff"  # byte-order mark
    r"\U000e0000-\U000e007f"  # tag characters
    r"]"
)


@dataclass(frozen=True)
class OperatorInstructions:
    """Validated operator guidance; text is kept out of repr and recorded telemetry."""

    text: str = field(repr=False)

    @property
    def descriptor(self) -> dict[str, int | str]:
        """Sealed-result descriptor holding only length and SHA-256, never the text."""
        return {"characters": len(self.text), "sha256": hashlib.sha256(self.text.encode("utf-8")).hexdigest()}

    @property
    def marker(self) -> str:
        """Self-describing replacement for the guidance line in evidence and spans."""
        desc = self.descriptor
        return f"{OPERATOR_GUIDANCE_LINE}[withheld: {desc['characters']} characters, sha256 {desc['sha256']}]"

    def recorded(self, system_prompt: str) -> str:
        """Replace the single guidance line with its marker; fail closed if not uniquely present."""
        lines = system_prompt.split("\n")
        matches = [index for index, line in enumerate(lines) if line.startswith(OPERATOR_GUIDANCE_LINE)]
        if len(matches) != 1:
            return self.marker
        lines[matches[0]] = self.marker
        return "\n".join(lines)


def validate_operator_instructions(value: object) -> OperatorInstructions | None:
    """Validate optional operator instructions; blank text counts as absent after length/character checks.

    Refuses non-strings, inputs exceeding ``OPERATOR_INSTRUCTIONS_MAX_CHARS`` Unicode code points,
    and characters in ``_REFUSED_CHARS``. Error messages never include the text.
    """
    if value is None:
        return None
    if type(value) is not str:
        raise ValueError("operator instructions must be a string")
    if len(value) > OPERATOR_INSTRUCTIONS_MAX_CHARS:
        raise ValueError(f"operator instructions exceed {OPERATOR_INSTRUCTIONS_MAX_CHARS} characters: {len(value)}")
    if match := _REFUSED_CHARS.search(value):
        raise ValueError(
            f"operator instructions contain refused character U+{ord(match[0]):04X} at index {match.start()}"
        )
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
        and type(digest) is str
        and bool(re.fullmatch(r"[0-9a-f]{64}", digest))
    )
