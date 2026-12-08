"""GitHub-facing fixtures: parsed Actions workflow trees and real, signable App keys."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import yaml
from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric import rsa

if TYPE_CHECKING:
    from pathlib import Path


def load_workflow(path: Path) -> dict[str, Any]:
    loaded = yaml.safe_load(path.read_text(encoding="utf-8"))
    assert isinstance(loaded, dict), f"{path.name} did not parse to a mapping"
    return loaded


def job_steps(wf: dict[str, Any], job: str) -> list[dict[str, Any]]:
    steps = wf["jobs"][job]["steps"]
    assert isinstance(steps, list)
    return steps


def workflow_triggers(wf: dict[str, Any]) -> dict[str, Any]:
    """The ``on:`` trigger map; PyYAML parses the bare key as ``True``."""
    on = next((value for key, value in wf.items() if key in ("on", True)), None)
    return on if isinstance(on, dict) else {}


def generate_rsa_pem() -> str:
    """A real RSA private-key PEM so JWT signing can be exercised."""
    key = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    return key.private_bytes(serialization.Encoding.PEM, serialization.PrivateFormat.PKCS8,
                             serialization.NoEncryption()).decode()
