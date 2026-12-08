"""Canonical severity vocabulary and explicit boundary normalization.

This leaf module must not import other daydream modules. CANONICAL_LEVELS owns
the levels; normalize_severity returns None for unknown or absent values.
Each boundary decides how to handle None.
"""

from typing import Any

CANONICAL_LEVELS: tuple[str, ...] = ("low", "medium", "high")
"""The canonical severity vocabulary: the only declaration of the levels."""


def model_facing_levels() -> tuple[str, ...]:
    """Return the canonical levels in descending, model-facing order."""
    return tuple(reversed(CANONICAL_LEVELS))


SEVERITY_RANK: dict[str, int] = {"high": 0, "medium": 1, "low": 2}
"""Sort rank for the canonical levels (high < medium < low).

The single source of truth for the fix-loop sort site (``severity_sorted``).
Unknown or absent values rank as medium (``1``) there.
This is a sort rank, not a severity assignment: it does not constitute a
fallback severity policy.
"""


def severity_sorted(items: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Stable-sort canonical items by severity (high < medium < low)."""
    return sorted(items, key=lambda it: SEVERITY_RANK.get(it.get("severity") or "", 1))


def normalize_severity(value: object) -> str | None:
    """Return a canonical lowercase level, tolerating case and whitespace.

    Unknown, non-string, or absent values return None for explicit caller handling.
    """
    if not isinstance(value, str):
        return None
    normalized = value.strip().lower()
    return normalized if normalized in CANONICAL_LEVELS else None
