"""Immutable run identity frozen before model execution and recorded in dataset provenance."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class RunPhaseCapabilities:
    """Phases the resolved run can execute."""

    merge: bool
    fix: bool
    test: bool
    push: bool
    remote_ci: bool


@dataclass(frozen=True)
class RunProfileIdentity:
    """Resolved review-profile identity."""

    schema_version: int
    name: str
    source_kind: str
    digest: str


@dataclass(frozen=True)
class ManifestRunIdentity:
    """Effective non-recorder identity recorded as a run's effective configuration."""

    backend: str
    review_backend: str | None
    review_model: str | None
    fix_backend: str | None
    test_backend: str | None
    review_only: bool
    profile: RunProfileIdentity | None
    phases: RunPhaseCapabilities


__all__ = [
    "ManifestRunIdentity",
    "RunPhaseCapabilities",
    "RunProfileIdentity",
]
