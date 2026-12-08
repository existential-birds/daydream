"""Byte, mode, durability and failure-cleanup contract for the corpus artifact
writers (issue #1215).

Every test enters from a production entry point and asserts what a consumer can
observe on disk -- exact bytes, permission bits, surviving temp files -- never
that a function was merely called.
"""

from __future__ import annotations

import os
import stat
from typing import TYPE_CHECKING

import pytest
from daydream_research.cli import main
from daydream_research.training.corpus import build_frozen_corpus

from research_tests.harness.record_projection import projection_config, seed_projection_store

if TYPE_CHECKING:
    from pathlib import Path


def _fail_all_renames(monkeypatch: pytest.MonkeyPatch) -> None:
    """Make every rename fail (ENOSPC) — the failure mode the temp cleanup exists for."""

    def failing(_src: object, _dst: object, **_kwargs: object) -> None:
        raise OSError(28, "No space left on device")

    monkeypatch.setattr(os, "replace", failing)


def test_projection_failure_leaves_no_stray_temp(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    store = seed_projection_store(tmp_path, dispositions=("accepted", "rejected"))
    out = tmp_path / "proj"
    projection = projection_config(store, tmp_path, out_dir=out)
    _fail_all_renames(monkeypatch)
    with pytest.raises(OSError, match="No space left"):
        build_frozen_corpus(projection)
    assert list(out.iterdir()) == []       # projector's unlink-on-failure must not be weakened


class TestRecordExportPersistence:
    def test_queue_publication_private_and_fault_preserves_prior(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        store = seed_projection_store(tmp_path)
        config = projection_config(store, tmp_path)
        state = tmp_path / "state"
        args = ["adjudicate", "build", "--store", str(store.root), "--snapshot-id", config.snapshot_id,
                "--state-dir", str(state)]
        assert main(args) == 0
        before = {path.name: path.read_bytes() for path in state.iterdir()}
        assert "queue.json" in before
        assert "reference.json" in before
        assert all(stat.S_IMODE(path.stat().st_mode) == 0o600 for path in state.iterdir())
        _fail_all_renames(monkeypatch)
        assert main(args) == 1
        assert {path.name: path.read_bytes() for path in state.iterdir()} == before
