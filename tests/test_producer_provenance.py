from __future__ import annotations

import importlib.metadata
import json
from typing import TYPE_CHECKING, Any

import pytest

import daydream
from daydream import producer_provenance
from daydream.git.models import GitError
from daydream.git.repo import GitRepo
from daydream.hosted_review import HostedReviewPolicy, UnsupportedHostedPolicy
from daydream.producer_provenance import (
    ProducerProvenanceOverride,
    RunTelemetryIdentity,
    apply_telemetry_provenance,
    open_telemetry_fields,
)
from daydream.redaction import contains_blocking_secret
from daydream.review_profile import ResolvedProfile, build_default_profile
from daydream.run_spec import EvidenceOptions

if TYPE_CHECKING:
    from pathlib import Path


def test_commit_and_dirty_unknown_on_git_error(monkeypatch: pytest.MonkeyPatch) -> None:
    """One capture retains explicit unknowns, honors overrides, and redacts container digests."""
    def _raise(_repo: object) -> None:
        raise GitError("synthetic git failure")
    def _missing_distribution(_name: object) -> None:
        raise importlib.metadata.PackageNotFoundError("synthetic dist lookup failure")

    monkeypatch.delenv("DAYDREAM_IMAGE_DIGEST", raising=False)
    monkeypatch.setattr(GitRepo, "head_sha", _raise)
    monkeypatch.setattr(GitRepo, "status_porcelain", _raise)
    monkeypatch.setattr(producer_provenance, "distribution", _missing_distribution)
    assert producer_provenance.capture_producer_provenance() == {
        "version": daydream.__version__,
        "install_source": "unknown",
        "commit": "unknown",
        "dirty": "unknown",
        "container_digest": "unknown",
    }

    monkeypatch.setenv("DAYDREAM_IMAGE_DIGEST", "https://user:s3cr3t@registry.example.com/img@sha256:abc")
    wheel_hex = "A" * 64
    runtime_hex = "0123456789ABCDEF" * 4
    override = ProducerProvenanceOverride(
        commit="deadbeef1234",
        wheel_sha256=wheel_hex,
        runtime_sha256=runtime_hex,
        install_source="cloud-wheel",
    )
    assert override.wheel_sha256 == wheel_hex.lower()
    assert override.runtime_sha256 == runtime_hex.lower()
    captured = producer_provenance.capture_producer_provenance(override)
    assert "s3cr3t" not in str(captured["container_digest"])
    assert "[REDACTED" in str(captured["container_digest"])
    assert {k: v for k, v in captured.items() if k != "container_digest"} == {
        "version": daydream.__version__,
        "install_source": "cloud-wheel",
        "commit": "deadbeef1234",
        "dirty": "unknown",
        "wheel_sha256": wheel_hex.lower(),
        "runtime_sha256": runtime_hex.lower(),
    }


def test_telemetry_identity_validation_and_policy_wiring(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Producer overrides and run telemetry identity validate bounds, surrogates, hex digests, and redaction."""
    monkeypatch.setenv("DAYDREAM_IMAGE_DIGEST", "https://user:s3cr3t@registry.example.com/img@sha256:abc")
    trace_upper = "0123456789ABCDEF0123456789ABCDEF"
    override = ProducerProvenanceOverride(
        commit="commit-sk-commitsecret123",
        install_source="https://ci:ghp_installsecret123456@github.com/org/repo.git",
        wheel_sha256="f" * 64,
    )
    identity = RunTelemetryIdentity(attempt_id="att-sk-secret123456", job_id="job-ghp_jobsecret123456",
                                    trace_id=trace_upper, producer=override)
    assert identity.trace_id == trace_upper.lower()
    assert EvidenceOptions(telemetry=identity).telemetry == identity
    tel_res, tel_extra = open_telemetry_fields(identity, is_root=True)
    prov: dict[str, object] = {}
    apply_telemetry_provenance(prov, identity)
    serialized_prov = json.dumps(prov)
    for secret in ("sk-secret123456", "ghp_jobsecret123456", "sk-commitsecret123", "ghp_installsecret123456", "s3cr3t"):
        assert secret not in serialized_prov
        assert secret not in json.dumps(tel_res)
        assert secret not in json.dumps(tel_extra)
    assert not contains_blocking_secret(serialized_prov)
    assert prov["attempt_id"] == tel_extra["attempt_id"] == tel_res["daydream.attempt.id"]
    assert prov["job_id"] == tel_extra["job_id"] == tel_res["daydream.job.id"]
    assert prov["producer"] == tel_extra["producer"]

    with pytest.raises(TypeError, match="RunTelemetryIdentity"):
        EvidenceOptions(telemetry="bad")  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="ProducerProvenanceOverride"):
        RunTelemetryIdentity(producer="bad")  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="ProducerProvenanceOverride"):
        producer_provenance.capture_producer_provenance("bad")  # type: ignore[arg-type]

    invalid_cases: list[tuple[type[Any], dict[str, Any], type[Exception]]] = [
        (ProducerProvenanceOverride, {"commit": " padded "}, ValueError),
        (ProducerProvenanceOverride, {"commit": "x" * 257}, ValueError),
        (ProducerProvenanceOverride, {"commit": 123}, TypeError),
        (ProducerProvenanceOverride, {"install_source": "bad\ud800surrogate"}, ValueError),
        (ProducerProvenanceOverride, {"wheel_sha256": 123}, TypeError),
        (ProducerProvenanceOverride, {"runtime_sha256": "z" * 64}, ValueError),
        (RunTelemetryIdentity, {"job_id": "bad\u202ebidi"}, ValueError),
        (RunTelemetryIdentity, {"trace_id": "0" * 32}, ValueError),
    ]
    for cls, kwargs, exc_type in invalid_cases:
        with pytest.raises(exc_type):
            cls(**kwargs)

    src = tmp_path.resolve() / "src"
    agent_dir = tmp_path.resolve() / "agent"
    src.mkdir()
    agent_dir.mkdir()
    bad_policy = HostedReviewPolicy(
        agent_dir=agent_dir, environment={}, output_dir=tmp_path.resolve() / "out",
        private_base=tmp_path.resolve() / "priv", profile=ResolvedProfile(build_default_profile(), "default"),
        trusted_prepared_source=True, telemetry="invalid",  # type: ignore[arg-type]
    )
    with pytest.raises(UnsupportedHostedPolicy, match="RunTelemetryIdentity"):
        bad_policy.execution_input(src)
