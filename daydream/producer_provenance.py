"""Describe the Daydream executable that produced a record, separately from the reviewed repository.

Each fallible field reports ``unknown`` rather than fabricating a value or aborting capture.
Container identity is opt-in through DAYDREAM_IMAGE_DIGEST; callers may also supply explicit
validated overrides and run telemetry identity.
"""

from __future__ import annotations

import json
import os
import unicodedata
from importlib.metadata import distribution
from pathlib import Path
from typing import Annotated

from pydantic import AfterValidator, BaseModel, ConfigDict, JsonValue, StringConstraints

import daydream
from daydream.git.models import GitError
from daydream.git.repo import GitRepo
from daydream.redaction import redact_structured_text


def _label(value: str) -> str:
    if value != value.strip() or any(unicodedata.category(ch) in {"Cc", "Cf", "Cs", "Zl", "Zp"} for ch in value):
        raise ValueError("labels must be non-blank without surrounding whitespace, control or bidi characters")
    return value


def _nonzero(value: str) -> str:
    if set(value) == {"0"}:
        raise ValueError("trace_id must be a non-zero 32-hex OTel trace ID")
    return value


Label = Annotated[str, StringConstraints(min_length=1, max_length=256), AfterValidator(_label)]
Sha256Hex = Annotated[str, StringConstraints(pattern=r"^[0-9a-fA-F]{64}$", to_lower=True)]
TraceId = Annotated[str, StringConstraints(pattern=r"^[0-9a-fA-F]{32}$", to_lower=True), AfterValidator(_nonzero)]


class _Identity(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, strict=True)


class ProducerProvenanceOverride(_Identity):
    """Explicit executable identity overrides for cloud or packaged runtimes."""

    commit: Label | None = None
    wheel_sha256: Sha256Hex | None = None
    runtime_sha256: Sha256Hex | None = None
    install_source: Label | None = None


class RunTelemetryIdentity(_Identity):
    """Caller-supplied cloud/job telemetry identity correlated across evidence and the line-1 run envelope."""

    attempt_id: Label | None = None
    job_id: Label | None = None
    trace_id: TraceId | None = None
    producer: ProducerProvenanceOverride | None = None


def _install_source() -> str:
    """Return editable, git, package, or unknown from the installed distribution; never raise."""
    try:
        direct_url = distribution("daydream").read_text("direct_url.json")
        if direct_url is None:
            return "package"  # No install-time VCS/editable marker.
        info = json.loads(direct_url)
        return "editable" if (info.get("dir_info") or {}).get("editable") else "git" if info.get("vcs_info") else (
            "unknown")
    except Exception:  # noqa: BLE001 - an unknown install source never fails capture
        return "unknown"


def capture_producer_provenance(overrides: ProducerProvenanceOverride | None = None) -> dict[str, JsonValue]:
    """Capture version, install source, commit, dirty state, and digests independently."""
    chosen = overrides or ProducerProvenanceOverride()
    repo = GitRepo(Path(daydream.__file__).parent)
    try:
        commit = chosen.commit or repo.head_sha()
    except GitError:
        commit = "unknown"
    try:
        dirty: bool | str = bool(repo.status_porcelain())
    except GitError:
        dirty = "unknown"
    digests: dict[str, JsonValue] = chosen.model_dump(include={"wheel_sha256", "runtime_sha256"}, exclude_none=True)
    return {
        "version": daydream.__version__,
        "install_source": redact_structured_text(chosen.install_source or _install_source()),
        "commit": redact_structured_text(commit), "dirty": dirty,
        "container_digest": redact_structured_text(os.environ.get("DAYDREAM_IMAGE_DIGEST") or "unknown"),
        **digests,
    }


def _labels(telemetry: RunTelemetryIdentity) -> dict[str, str]:
    """The redacted attempt and job labels that are present."""
    return {key: redact_structured_text(value) for key, value in
            (("attempt_id", telemetry.attempt_id), ("job_id", telemetry.job_id)) if value is not None}


def telemetry_provenance(telemetry: RunTelemetryIdentity | None) -> dict[str, JsonValue]:
    """Redacted producer and optional attempt/job/trace identity for the line-1 run-envelope provenance."""
    fields: dict[str, JsonValue] = {
        "producer": capture_producer_provenance(None if telemetry is None else telemetry.producer)}
    if telemetry is not None:
        fields.update(_labels(telemetry))
        if telemetry.trace_id is not None:
            fields["external_trace_id"] = telemetry.trace_id
    return fields


def open_telemetry_fields(
    telemetry: RunTelemetryIdentity | None, *, is_root: bool,
) -> tuple[dict[str, str], dict[str, JsonValue]]:
    """Return ``(resource_attrs, open_extra)`` for OTLP evidence headers and open records."""
    if telemetry is None:
        return {}, {}
    labels = _labels(telemetry)
    resource = {f"daydream.{key.removesuffix('_id')}.id": value for key, value in labels.items()}
    extra: dict[str, JsonValue] = {**labels}
    if telemetry.trace_id is not None:
        extra["trace_id"] = telemetry.trace_id
    if is_root:
        extra["producer"] = capture_producer_provenance(telemetry.producer)
    return resource, extra
