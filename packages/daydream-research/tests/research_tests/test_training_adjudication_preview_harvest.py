"""Preview and export pin canonical finding evidence without mutable indexes."""

import json
from typing import TYPE_CHECKING

import pytest
from daydream_research.training.adjudication.ledger import AnnotationDriftError, SnapshotLedger

from research_tests.harness.adjudication import append_replies, record_store, snapshot_id
from research_tests.harness.cli import cli_main

if TYPE_CHECKING:
    from pathlib import Path

    from daydream_research.store import LocalRecordStore


def test_preview_and_export_identity_digest_stability_gate(
    tmp_path: Path, capsys: pytest.CaptureFixture[str],
) -> None:
    store = record_store(tmp_path / "records")
    pin = snapshot_id(store)
    ledger = tmp_path / "state" / "preview-ledger.json"
    args = [
        "adjudicate",
        "preview",
        "--store",
        str(store.root),
        "--snapshot-id",
        pin,
        "--state-dir",
        str(ledger.parent),
    ]
    assert cli_main(args) == 0
    first = json.loads(capsys.readouterr().out)
    before = ledger.read_bytes()
    assert cli_main(args) == 0
    second = json.loads(capsys.readouterr().out)
    assert before == ledger.read_bytes()
    assert first == second
    rows = SnapshotLedger(store, pin).export_rows(ledger.parent)
    assert len(rows) == 2
    assert len({r["record_id"] for r in rows}) == 2
    assert all(r["tier"] == "task-only" for r in rows)


def _edited_snapshot(store: LocalRecordStore) -> str:
    append_replies(store)
    return snapshot_id(store)


def test_export_rejects_old_ledger_digest_before_any_write(tmp_path: Path) -> None:
    store = record_store(tmp_path / "records")
    state = tmp_path / "state"
    SnapshotLedger(store, snapshot_id(store)).preview(state)
    ledger = state / "preview-ledger.json"
    before = ledger.read_bytes()
    with pytest.raises(AnnotationDriftError) as error:
        SnapshotLedger(store, _edited_snapshot(store)).export_rows(state)
    assert len(error.value.requeued_record_ids) == 1
    assert ledger.read_bytes() == before
