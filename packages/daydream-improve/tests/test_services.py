"""Shared service discovery, ownership, and explicit service_roots contracts."""

from __future__ import annotations

from typing import TYPE_CHECKING

import pytest
from daydream_improve.services import enumerate_services

if TYPE_CHECKING:
    from pathlib import Path


@pytest.fixture
def monorepo(tmp_path: Path) -> Path:
    """Two conventional services plus a third that no heuristic root covers."""
    for service in ("billing", "catalog"):
        root = tmp_path / "apps" / service
        root.mkdir(parents=True)
        (root / "pyproject.toml").write_text(f"[project]\nname='{service}'\n")
    docs = tmp_path / "apps/docs-only"
    docs.mkdir()
    (docs / "README.md").write_text("# docs\n")
    edge = tmp_path / "edge" / "gateway"
    edge.mkdir(parents=True)
    (edge / "go.mod").write_text("module gateway\n")
    return tmp_path


def test_declared_service_roots_replace_layout_inference(monorepo: Path) -> None:
    """Declared roots suppress inference entirely; none declared infers conventional roots."""
    inferred = enumerate_services(monorepo, [])
    assert [(service.root.as_posix(), service.source) for service in inferred] == [
        ("apps/billing", "heuristic:conventional-root"),
        ("apps/catalog", "heuristic:conventional-root"),
    ]
    services = enumerate_services(monorepo, ["edge/*"])
    assert [service.root.as_posix() for service in services] == ["edge/gateway"]
    assert [service.source for service in services] == ["config"]
