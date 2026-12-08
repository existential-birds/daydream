from __future__ import annotations

import importlib.metadata
from typing import TYPE_CHECKING

import daydream
from daydream import producer_provenance
from daydream.git.models import GitError
from daydream.git.repo import GitRepo

if TYPE_CHECKING:
    import pytest


def test_commit_and_dirty_unknown_on_git_error(monkeypatch: pytest.MonkeyPatch) -> None:
    """One capture retains explicit unknowns for every independently unavailable source."""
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
