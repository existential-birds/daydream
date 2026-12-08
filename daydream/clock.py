"""Process-local clocks; call ``clock.monotonic()`` through the module so one test patch advances every consumer."""

from __future__ import annotations

import time
from datetime import UTC, datetime


def monotonic() -> float:
    return time.monotonic()


def parse_iso_timestamp(value: str) -> datetime:
    return datetime.fromisoformat(value.replace("Z", "+00:00"))


def now_iso_utc() -> str:
    """Second precision, trailing Z."""
    return datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


def now_iso() -> str:
    """Microsecond precision, trailing Z."""
    return datetime.now(UTC).isoformat(timespec="microseconds").removesuffix("+00:00") + "Z"
