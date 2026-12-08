"""Describe the Daydream executable that produced a record, separately from the reviewed repository.

Each fallible field reports ``unknown`` rather than fabricating a value or
aborting capture. Container identity is opt-in through DAYDREAM_IMAGE_DIGEST;
callers may also supply explicit validated overrides and run telemetry identity.
"""

from __future__ import annotations

import json
import os
import re
import unicodedata
from dataclasses import dataclass
from importlib.metadata import distribution
from pathlib import Path

import daydream
from daydream.git.models import GitError
from daydream.git.repo import GitRepo
from daydream.redaction import redact_structured_text, redact_value

_CONTROL_CATEGORIES = frozenset({"Cc", "Cf", "Cs", "Zl", "Zp"})
_MAX_LABEL_CHARS = 256
_SHA256_RE = re.compile(r"^[0-9a-fA-F]{64}$")
_TRACE_ID_RE = re.compile(r"^[0-9a-fA-F]{32}$")


def _validate_bounded_str(value: object, *, field: str) -> str | None:
    if value is None:
        return None
    if not isinstance(value, str):
        raise TypeError(f"{field} must be a string")
    if not value.strip() or value != value.strip():
        raise ValueError(f"{field} must be non-blank without surrounding whitespace")
    if len(value) > _MAX_LABEL_CHARS:
        raise ValueError(f"{field} exceeds {_MAX_LABEL_CHARS} characters")
    if any(unicodedata.category(ch) in _CONTROL_CATEGORIES for ch in value):
        raise ValueError(f"{field} must not contain control or bidi characters")
    return value


def _validate_hex_digest(
    value: object, *, field: str, pattern: re.Pattern[str], forbid_zero: bool = False,
) -> str | None:
    if value is None:
        return None
    if not isinstance(value, str):
        raise TypeError(f"{field} must be a string")
    if pattern.fullmatch(value) is None:
        raise ValueError(f"{field} must be a valid hex digest")
    normalized = value.lower()
    if forbid_zero and set(normalized) == {"0"}:
        raise ValueError(f"{field} must be a non-zero 32-hex OTel trace ID")
    return normalized


@dataclass(frozen=True)
class ProducerProvenanceOverride:
    """Explicit executable identity overrides for cloud or packaged runtimes."""

    commit: str | None = None
    wheel_sha256: str | None = None
    runtime_sha256: str | None = None
    install_source: str | None = None

    def __post_init__(self) -> None:
        _validate_bounded_str(self.commit, field="commit")
        _validate_bounded_str(self.install_source, field="install_source")
        object.__setattr__(
            self, "wheel_sha256",
            _validate_hex_digest(self.wheel_sha256, field="wheel_sha256", pattern=_SHA256_RE),
        )
        object.__setattr__(
            self, "runtime_sha256",
            _validate_hex_digest(self.runtime_sha256, field="runtime_sha256", pattern=_SHA256_RE),
        )


@dataclass(frozen=True)
class RunTelemetryIdentity:
    """Caller-supplied cloud/job telemetry identity correlated across evidence and the line-1 run envelope."""

    attempt_id: str | None = None
    job_id: str | None = None
    trace_id: str | None = None
    producer: ProducerProvenanceOverride | None = None

    def __post_init__(self) -> None:
        _validate_bounded_str(self.attempt_id, field="attempt_id")
        _validate_bounded_str(self.job_id, field="job_id")
        object.__setattr__(
            self, "trace_id",
            _validate_hex_digest(self.trace_id, field="trace_id", pattern=_TRACE_ID_RE, forbid_zero=True),
        )
        if self.producer is not None and not isinstance(self.producer, ProducerProvenanceOverride):
            raise TypeError("producer must be a ProducerProvenanceOverride or None")


def _install_source() -> str:
    """Return editable, git, package, or unknown from the installed distribution; never raise."""
    try:
        direct_url = distribution("daydream").read_text("direct_url.json")
        if direct_url is None:
            return "package"  # No install-time VCS/editable marker.
        info = json.loads(direct_url)
        dir_info = info.get("dir_info")
        if isinstance(dir_info, dict) and dir_info.get("editable"):
            return "editable"
        return "git" if info.get("vcs_info") else "unknown"
    except Exception:  # noqa: BLE001 - an unknown install source never fails capture
        return "unknown"


def _resolve_commit(package_dir: Path, overrides: ProducerProvenanceOverride | None) -> str:
    if overrides is not None and overrides.commit is not None:
        return overrides.commit
    try:
        return GitRepo(package_dir).head_sha()
    except GitError:
        return "unknown"


def _resolve_dirty(package_dir: Path) -> bool | str:
    try:
        return bool(GitRepo(package_dir).status_porcelain())
    except GitError:
        return "unknown"


def capture_producer_provenance(
    overrides: ProducerProvenanceOverride | None = None,
) -> dict[str, str | bool]:
    """Capture version, install source, commit, dirty state, and digests independently."""
    if overrides is not None and not isinstance(overrides, ProducerProvenanceOverride):
        raise TypeError("overrides must be a ProducerProvenanceOverride or None")
    package_dir = Path(daydream.__file__).parent
    raw_install_source = (
        overrides.install_source if overrides is not None and overrides.install_source is not None
        else _install_source()
    )
    raw_digest = os.environ.get("DAYDREAM_IMAGE_DIGEST")
    result: dict[str, str | bool] = {
        "version": daydream.__version__,
        "install_source": redact_structured_text(raw_install_source),
        "commit": redact_structured_text(_resolve_commit(package_dir, overrides)),
        "dirty": _resolve_dirty(package_dir),
        "container_digest": redact_structured_text(raw_digest) if raw_digest else "unknown",
    }
    if overrides is not None:
        result.update({
            key: value
            for key, value in (("wheel_sha256", overrides.wheel_sha256), ("runtime_sha256", overrides.runtime_sha256))
            if value is not None
        })
    return result


def apply_telemetry_provenance(
    provenance: dict[str, object],
    telemetry: RunTelemetryIdentity | None,
) -> None:
    """Stamp redacted producer and optional attempt/job/trace identity into the line-1 run-envelope provenance."""
    provenance["producer"] = capture_producer_provenance(None if telemetry is None else telemetry.producer)
    if telemetry is None:
        return
    if telemetry.attempt_id is not None:
        provenance["attempt_id"] = redact_structured_text(telemetry.attempt_id)
    if telemetry.job_id is not None:
        provenance["job_id"] = redact_structured_text(telemetry.job_id)
    if telemetry.trace_id is not None:
        provenance["external_trace_id"] = telemetry.trace_id


def resolve_record_trace_id(
    runtime_trace_id: str | None,
    telemetry: RunTelemetryIdentity | None,
) -> str | None:
    """Return active OTel trace ID, falling back to caller-supplied external trace ID."""
    return runtime_trace_id or (None if telemetry is None else telemetry.trace_id)


def open_telemetry_fields(
    telemetry: RunTelemetryIdentity | None, *, is_root: bool,
) -> tuple[dict[str, str], dict[str, object]]:
    """Return ``(resource_attrs, open_extra)`` for OTLP evidence headers and open records."""
    if telemetry is None:
        return {}, {}
    resource: dict[str, str] = {}
    extra: dict[str, object] = {}
    if telemetry.attempt_id is not None:
        resource["daydream.attempt.id"] = telemetry.attempt_id
        extra["attempt_id"] = telemetry.attempt_id
    if telemetry.job_id is not None:
        resource["daydream.job.id"] = telemetry.job_id
        extra["job_id"] = telemetry.job_id
    if telemetry.trace_id is not None:
        extra["trace_id"] = telemetry.trace_id
    if is_root:
        extra["producer"] = capture_producer_provenance(telemetry.producer)
    safe_res = redact_value(resource) if resource else {}
    safe_extra = redact_value(extra) if extra else {}
    return (
        {str(k): str(v) for k, v in safe_res.items()} if isinstance(safe_res, dict) else {},
        safe_extra if isinstance(safe_extra, dict) else {},
    )
