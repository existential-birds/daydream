"""Shared process-local clocks: the monotonic deadline clock and UTC wall-clock stamps.

Call clock.monotonic() through the module, never a from-import, so one test
monkeypatch advances every consumer without sleeping.
"""

from __future__ import annotations

import time
from datetime import UTC, datetime


def monotonic() -> float:
    """Return the current monotonic time in seconds."""
    return time.monotonic()


def parse_iso_timestamp(value: str) -> datetime:
    """Parse an ISO 8601 timestamp, normalizing a trailing ``Z`` to ``+00:00``."""
    return datetime.fromisoformat(value.replace("Z", "+00:00"))


def now_iso_utc() -> str:
    """Return the current UTC time as a second-precision ISO-8601 ``Z`` string."""
    return datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


def now_iso() -> str:
    """Return current UTC time with microsecond precision and a trailing Z."""
    return datetime.now(UTC).isoformat(timespec="microseconds").removesuffix("+00:00") + "Z"
