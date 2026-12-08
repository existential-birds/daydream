"""Canonical severity vocabulary and explicit boundary normalization.

This leaf module must not import other daydream modules. ``Severity`` owns the
levels in descending, model-facing order; normalize_severity returns None for
unknown or absent values. Each boundary decides how to handle None.
"""

from enum import StrEnum
from typing import Any


class Severity(StrEnum):
    """The canonical severity levels, declared in model-facing (descending) order."""

    HIGH = "high"
    MEDIUM = "medium"
    LOW = "low"


SEVERITY_RANK: dict[str, int] = {level.value: rank for rank, level in enumerate(Severity)}
"""Sort rank for the canonical levels (high < medium < low).

This is a sort rank, not a severity assignment: ``severity_sorted`` ranks unknown
or absent values as medium without constituting a fallback severity policy.
"""


def severity_sorted(items: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Stable-sort canonical items by severity (high < medium < low)."""
    return sorted(items, key=lambda it: SEVERITY_RANK.get(it.get("severity") or "", SEVERITY_RANK[Severity.MEDIUM]))


def normalize_severity(value: object) -> Severity | None:
    """Return a canonical level, tolerating case and whitespace.

    Unknown, non-string, or absent values return None for explicit caller handling.
    """
    if not isinstance(value, str):
        return None
    try:
        return Severity(value.strip().lower())
    except ValueError:
        return None
