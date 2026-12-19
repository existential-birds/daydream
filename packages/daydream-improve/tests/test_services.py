from __future__ import annotations

from typing import TYPE_CHECKING

from daydream_improve.services import enumerate_services

if TYPE_CHECKING:
    from pathlib import Path


def test_declared_service_roots_replace_layout_inference(tmp_path: Path) -> None:
    for service in ("billing", "catalog"):
        root = tmp_path / "apps" / service
        root.mkdir(parents=True)
        (root / "pyproject.toml").write_text(f"[project]\nname='{service}'\n")
    docs, edge = tmp_path / "apps/docs-only", tmp_path / "edge" / "gateway"
    docs.mkdir()
    (docs / "README.md").write_text("# docs\n")
    edge.mkdir(parents=True)
    (edge / "go.mod").write_text("module gateway\n")
    inferred = enumerate_services(tmp_path, [])
    assert [(service.root.as_posix(), service.source) for service in inferred] == [
        ("apps/billing", "heuristic:conventional-root"), ("apps/catalog", "heuristic:conventional-root")]
    services = enumerate_services(tmp_path, ["edge/*"])
    assert [(service.root.as_posix(), service.source) for service in services] == [("edge/gateway", "config")]
