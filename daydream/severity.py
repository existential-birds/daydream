"""Canonical severity vocabulary in descending, model-facing order; a leaf importing no daydream module."""

from collections.abc import Mapping
from enum import StrEnum


class Severity(StrEnum):
    HIGH = "high"
    MEDIUM = "medium"
    LOW = "low"


SEVERITY_RANK: dict[str, int] = {level.value: rank for rank, level in enumerate(Severity)}


def severity_sorted[T: Mapping[str, object]](items: list[T]) -> list[T]:
    """Stable-sort canonical items by severity (high < medium < low); unknown values rank as medium."""
    return sorted(items, key=lambda item: SEVERITY_RANK.get(str(item.get("severity") or ""), 1))


def normalize_severity(value: object) -> Severity | None:
    """A canonical level, tolerating case and whitespace; anything else is None for the boundary to handle."""
    normalized = value.strip().lower() if isinstance(value, str) else None
    return Severity(normalized) if normalized in SEVERITY_RANK else None
