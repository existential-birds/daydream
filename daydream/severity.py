"""Canonical severity vocabulary and explicit boundary normalization.

This leaf module must not import other daydream modules. ``Severity`` owns the levels in
descending, model-facing order; normalize_severity returns None for unknown or absent values,
and each boundary decides how to handle None.
"""

from collections.abc import Mapping
from enum import StrEnum


class Severity(StrEnum):
    """The canonical severity levels, declared in model-facing (descending) order."""

    HIGH = "high"
    MEDIUM = "medium"
    LOW = "low"


SEVERITY_RANK: dict[str, int] = {level.value: rank for rank, level in enumerate(Severity)}
"""Sort rank (high < medium < low); ``severity_sorted`` ranks unknown values as medium, not as a fallback policy."""


def severity_sorted[T: Mapping[str, object]](items: list[T]) -> list[T]:
    """Stable-sort canonical items by severity (high < medium < low)."""
    return sorted(items, key=lambda item: SEVERITY_RANK.get(str(item.get("severity") or ""), 1))


def normalize_severity(value: object) -> Severity | None:
    """Return a canonical level, tolerating case and whitespace; anything else is None."""
    normalized = value.strip().lower() if isinstance(value, str) else None
    return Severity(normalized) if normalized in SEVERITY_RANK else None
