"""Public record corpus commands, benchmark gates, and retired command refusals."""

import json
from typing import TYPE_CHECKING

from daydream_research.store import LocalRecordStore, SnapshotRecords
from daydream_research.training.record_evidence import latest_annotation

from research_tests.harness.cli import cli_main
from research_tests.harness.dataset import observation
from tests.harness.dataset import run_record

if TYPE_CHECKING:
    from pathlib import Path

    import pytest


def test_bare_corpus_prints_supported_help(capsys: pytest.CaptureFixture[str]) -> None:
    assert cli_main([]) == 2
    output = capsys.readouterr().out
    assert all(verb in output for verb in ("dataset", "harvest", "build", "label", "adjudicate"))


def test_run_label_appends_human_history_and_refuses_ambiguous_prefix(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    store = LocalRecordStore(tmp_path / "records")
    store.commit_run(run_record("run-first"))
    store.commit_run(run_record("run-second"))
    assert cli_main(["label", "run-", "--store", str(store.root), "--outcome", "accepted"]) == 1
    assert store.read_records()["observations"] == ()
    store.append_observation(
        observation(
            "automated",
            run_id="run-first",
            item_uid=None,
            role="automatic",
            payload={"type": "run-label", "label": "rejected"},
        )
    )
    args = ["label", "run-first", "--store", str(store.root), "--author", "alice"]
    assert cli_main([*args, "--outcome", "accepted"]) == 0
    assert "rejected" in capsys.readouterr().out
    assert cli_main([*args, "--outcome", "unknown"]) == 0
    assert "accepted" in capsys.readouterr().out
    store.append_observation(
        observation(
            "later-automated",
            run_id="run-first",
            item_uid=None,
            role="automatic",
            observed_at="2100-01-01T00:00:00Z",
            payload={"type": "run-label", "label": "accepted"},
        )
    )
    current = store.read_records()
    resolved = latest_annotation(
        SnapshotRecords({}, current["runs"], current["observations"], current["observations"]), "run-first"
    )
    assert resolved is not None
    assert resolved["labels"] == []
    assert resolved["human_labeler"] == "alice"
    history = current["observations"]
    assert len(history) == 4
    assert {
        (r["role"], r["run_id"], r["author"], r["payload"]["label"]) for r in history if r["role"] != "automatic"
    } == {("rater", "run-first", "alice", "accepted"), ("rater", "run-first", "alice", "unknown")}
    assert (
        cli_main(
            [
                "label",
                "run-second",
                "--store",
                str(store.root),
                "--author",
                "bob",
                "--outcome",
                "contested",
            ]
        )
        == 0
    )
    assert "No prior label for run-second." in capsys.readouterr().out
    updated_history = store.read_records()["observations"]
    assert len(updated_history) == 5
    assert [
        (r["role"], r["run_id"], r["author"], r["payload"]["label"], r["semantic_evidence"]["outcome"])
        for r in updated_history
        if r["run_id"] == "run-second"
    ] == [("rater", "run-second", "bob", "contested", "contested")]
    assert tuple(r for r in updated_history if r["run_id"] == "run-first") == history


def test_snapshot_cli_freezes_temporal_membership(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    store = LocalRecordStore(tmp_path / "records")
    store.commit_run(run_record())
    store.append_observation(observation())
    assert (
        cli_main(
            [
                "dataset",
                "snapshot",
                "--store",
                str(store.root),
                "--observed-before",
                "2026-10-04T12:00:00Z",
                "--valid-before",
                "2026-10-04T10:00:00Z",
            ]
        )
        == 0
    )
    snapshot = json.loads(capsys.readouterr().out)
    selected = store.read_snapshot(snapshot["snapshot_id"])
    assert len(selected.observations) == 1
    assert selected.eligible_observations == ()
    store.append_observation(observation("later", observed_at="2026-10-05T00:00:00Z"))
    assert store.read_snapshot(snapshot["snapshot_id"]).observations == selected.observations
