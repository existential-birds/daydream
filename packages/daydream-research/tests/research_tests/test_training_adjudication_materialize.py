"""Frozen record materialization is deterministic, complete and read-only."""


from typing import TYPE_CHECKING

import pytest
from daydream_research.training.adjudication.ledger import SnapshotLedger

from research_tests.harness.adjudication import record_store, snapshot_id

if TYPE_CHECKING:
    from pathlib import Path


def test_materialize_dry_run_and_unknown_snapshot_leave_no_outputs(tmp_path: Path) -> None:
    store = record_store(tmp_path / "records")
    out = tmp_path / "out"
    assert SnapshotLedger(store, snapshot_id(store)).materialize(out, dry_run=True)["record_count"] == 2
    assert not out.exists()
    with pytest.raises(ValueError, match="unknown_snapshot"):
        SnapshotLedger(store, "a" * 64).materialize(out)
    assert not out.exists()
