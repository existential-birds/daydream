"""Real CLI annotation history and disposable queue behavior over records."""

import json
from dataclasses import replace
from typing import TYPE_CHECKING, Any

from daydream_research.training import models
from daydream_research.training.adjudication.queue import build_queue
from daydream_research.training.models import record_finding_id
from daydream_research.training.record_evidence import sessions_from_snapshot

from research_tests.harness.adjudication import (
    append_replies,
    effective_judgment,
    judgment,
    record_store,
    reply_evidence,
    snapshot_id,
)
from research_tests.harness.cli import cli_main

if TYPE_CHECKING:
    from pathlib import Path

    import pytest
    from daydream_research.store import LocalRecordStore


def command(store: LocalRecordStore, verb: str, *args: str, pin: str | None = None) -> int:
    return cli_main(["adjudicate", verb, "--store", str(store.root), "--snapshot-id", pin or snapshot_id(store), *args])


def test_cli_label_writes_durable_judgments_and_show_drains(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    store = record_store(tmp_path / "records")
    state = tmp_path / "state"
    assert command(store, "build", "--state-dir", str(state)) == 0
    queue = json.loads((state / "queue.json").read_text())
    assert len(queue) == 2
    assert all(item["item_uid"] for item in queue)
    assert (
        cli_main(
            [
                "adjudicate",
                "label",
                "--state-dir",
                str(state),
                "--batch",
                "2",
                "--disposition",
                "accepted",
                "--rationale",
                "reproduced",
                "--labeler",
                "alice",
            ]
        )
        == 0
    )
    history = store.read_records()["observations"]
    assert len([o for o in history if o["source"] == "adjudication"]) == 2
    assert not (state / "observations.jsonl").exists()
    assert cli_main(["adjudicate", "show", "--state-dir", str(state)]) == 0
    assert "unresolved: 0 / 2" in capsys.readouterr().out
    assert {
        r["disposition"]
        for s in sessions_from_snapshot(store.read_snapshot(snapshot_id(store)))
        for r in s["resolutions"]
    } == {"accepted"}


def _assert_replayed_pinned_and_exported(
    store: LocalRecordStore, tmp_path: Path, records: list[dict[str, Any]], before: object,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Materialization replays byte-identically, honors a valid-time pin, exports, and never mutates the store."""
    out, state = tmp_path / "materialized", tmp_path / "state"
    replay = tmp_path / "replay"
    assert command(store, "materialize", "--out-dir", str(replay)) == 0
    assert {p.name: p.read_bytes() for p in out.iterdir()} == {p.name: p.read_bytes() for p in replay.iterdir()}
    cutoff = "2026-10-05T00:00:00Z"
    pinned = tmp_path / "pinned-valid-time"
    assert command(store, "materialize", "--out-dir", str(pinned), pin=snapshot_id(store, valid_before=cutoff)) == 0
    pinned_rows = [json.loads(line) for line in (pinned / "annotations.jsonl").read_text().splitlines()]
    assert pinned_rows == [{**row, "as_of": cutoff} for row in records]
    assert command(store, "harvest-snapshot", "--materialize-dir", str(out)) == 0
    assert command(store, "export", "--state-dir", str(state), "--out", str(tmp_path / "export.jsonl")) == 0
    exported = [json.loads(line) for line in (tmp_path / "export.jsonl").read_text().splitlines()]
    assert sorted((row["record_id"], row["reply_captures"][0]["text"]) for row in exported) == sorted(
        (row["record_id"], "context") for row in records)
    assert (store.read_records(), (store.root / "index.db").exists()) == (before, False)
    materialized = {path.name: path.read_bytes() for path in out.iterdir()}
    append_replies(store)
    assert command(store, "harvest-snapshot", "--materialize-dir", str(out)) == 1
    assert "annotation evidence changed" in capsys.readouterr().out
    assert {path.name: path.read_bytes() for path in out.iterdir()} == materialized


def test_cli_complete_population_report_export_materialize(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    """One immutable population owns reporting, canonical identity, export and temporal pins.

    Reducing only prebuilt dictionaries misses a lost finding, model-only promotion, serializer
    provenance drift or mutation of the source store by one of the disposable CLI views.
    """
    store = record_store(tmp_path / "records", ("unanswered", "ambiguous", "ambiguous", "unanswered", "missing"))
    assert command(store, "report") == 0
    initial_report = json.loads(capsys.readouterr().out.splitlines()[-1])
    assert (initial_report["outcome_coverage"], initial_report["silver_task_only_count"]) == ({"adjudicated": 0}, 5)
    store.append_observation(judgment(store))
    store.append_observation(judgment(store, "rejected", item_index=1))
    store.append_observation(judgment(store, item_index=2, role="model-suggested", author="model"))
    state = tmp_path / "state"
    assert command(store, "build", "--state-dir", str(state)) == 0
    assert command(store, "report") == 0
    report = json.loads(capsys.readouterr().out.splitlines()[-1])
    assert {key: report[key] for key in ("outcome_coverage", "silver_task_only_count", "class_balance", "unresolved",
                                         "inter_rater", "strata")} == {
        "outcome_coverage": {"adjudicated": 2}, "silver_task_only_count": 3,
        "class_balance": {"accepted": 1, "rejected": 1}, "unresolved": 0,
        "inter_rater": {"items": 0, "agreeing": 0}, "strata": [{"profile": "pr_review", "count": 5}]}
    assert report["admission_gate"]["class_balance_ok"] is True
    sessions = sessions_from_snapshot(store.read_snapshot(snapshot_id(store)))
    open_queue = build_queue(sessions)
    complete_queue = build_queue(sessions, include_decisive=True)
    reversed_sessions = [{**session, "resolutions": list(reversed(session["resolutions"]))}
                         for session in reversed(sessions)]
    assert build_queue(reversed_sessions) == open_queue
    assert {item["item_uid"] for item in open_queue} == {"item:2", "item:3", "item:4"}
    assert sorted((str(item["item_uid"]), item["status"]) for item in complete_queue) == [
        (f"item:{index}", "open") for index in range(5)]
    assert [item["record_id"] for item in complete_queue] == sorted(str(item["record_id"]) for item in complete_queue)
    before = store.read_records()
    out = tmp_path / "materialized"
    assert command(store, "materialize", "--out-dir", str(out)) == 0
    records = [json.loads(line) for line in (out / "annotations.jsonl").read_text().splitlines()]
    assert {row["item_uid"]: row["disposition"] for row in records} == {
        "item:0": "accepted",
        "item:1": "rejected",
        "item:2": "ambiguous",
        "item:3": "unanswered",
        "item:4": "missing",
    }
    assert [row["record_id"] for row in records] == sorted(
        record_finding_id("run-1", "run-1", "run-1", uid) for uid in ("item:0", "item:1", "item:2", "item:3", "item:4")
    )
    automatic = {row["item_uid"]: row for row in before["observations"] if row["role"] == "automatic"}
    for row in records:
        assert (row["session_id"], row["trajectory_id"], row["segment_id"], row["profile"]["profile_name"],
                row["evidence_digest"], row["classifier_version"], row["schema_version"],
                row["evidence_observed_at"], "as_of" in row, row["reply_captures"][0]["text"],
                row["resolutions"][0]["reply_captures"]) == (
            "run-1", "run-1", "run-1", "pr_review", automatic[row["item_uid"]]["evidence_digest"],
            models.REPLY_CLASSIFIER_VERSION, f"annotation-snapshot/{models.ANNOTATION_SNAPSHOT_SCHEMA_VERSION}",
            "2100-01-01T00:00:00Z", False, "context", row["reply_captures"])
    _assert_replayed_pinned_and_exported(store, tmp_path, records, before, capsys)


def test_cli_retains_source_bound_correction_after_human_judgment(tmp_path: Path) -> None:
    store = record_store(tmp_path / "records", ("unanswered",))
    automatic = store.read_records()["observations"][0]
    _semantic, capture = reply_evidence(automatic["item_uid"], "context")
    store.append_observation({**automatic, "observation_id": "captured", "correction": capture})
    store.append_observation(judgment(store))
    pin = snapshot_id(store)
    state, out = tmp_path / "state", tmp_path / "materialized"
    assert command(store, "build", "--state-dir", str(state), pin=pin) == 0
    assert json.loads((state / "queue.json").read_text())[0]["correction"] == capture
    assert command(store, "materialize", "--out-dir", str(out), pin=pin) == 0
    row = json.loads((out / "annotations.jsonl").read_text())
    assert row["disposition"] == "accepted"
    assert row["correction"] == capture
    assert effective_judgment(store.read_snapshot(pin), "run-1", automatic["item_uid"])["correction"] == capture


def test_cli_conflicting_raters_resolve_only_with_adjudicator(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Persist precedence transitions and reload both current and frozen evidence generations.

    Rater chronology, conflict eligibility and adjudicator authority must survive the store/CLI
    join; direct reducer fixtures do not exercise that identity and digest binding.
    """
    store = record_store(tmp_path / "records", ("unanswered",))
    automatic = store.read_snapshot(snapshot_id(store))
    assert effective_judgment(automatic, "run-1", "item:0")["role"] == "automatic"
    store.append_observation(judgment(store, "accepted", author="alice", observed_at="2026-10-05T11:00:00Z"))
    first = store.read_snapshot(snapshot_id(store))
    assert effective_judgment(first, "run-1", "item:0")["labeler"] == "alice"
    store.append_observation(judgment(store, "rejected", author="bob", observed_at="2026-10-05T11:00:00.500000+00:00"))
    conflicted = store.read_snapshot(snapshot_id(store))
    effective = effective_judgment(conflicted, "run-1", "item:0")
    assert (effective["labeler"], effective["disposition"], effective["conflict"], effective["gold_eligible"]) == (
        "bob", "rejected", True, False)
    reversed_history = replace(conflicted, eligible_observations=tuple(reversed(conflicted.eligible_observations)))
    assert effective_judgment(reversed_history, "run-1", "item:0") == effective
    assert sessions_from_snapshot(conflicted)[0]["resolutions"][0]["disposition"] == "ambiguous"
    assert command(store, "report", "--conflicts") == 0
    assert len(capsys.readouterr().out.strip()) == 64
    assert command(store, "report") == 0
    disputed_report = json.loads(capsys.readouterr().out.splitlines()[-1])
    assert disputed_report["inter_rater"] == {"items": 1, "agreeing": 0}
    assert disputed_report["outcome_coverage"] == {"adjudicated": 0}
    # Authority is independent of timestamp: an earlier explicit adjudicator wins over both
    # existing raters and a later rater appended after the resolution was persisted.
    store.append_observation(judgment(store, role="adjudicator", author="carol", observed_at="2026-10-05T10:30:00Z"))
    store.append_observation(judgment(store, "rejected", author="dave", observed_at="2026-10-05T12:00:00Z"))
    resolved = store.read_snapshot(snapshot_id(store))
    verdict = effective_judgment(resolved, "run-1", "item:0")
    assert (verdict["labeler"], verdict["disposition"], verdict["conflict"], verdict["gold_eligible"]) == (
        "carol", "accepted", False, True)
    assert command(store, "report", "--conflicts") == 0
    assert capsys.readouterr().out == ""
    assert command(store, "report") == 0
    report = json.loads(capsys.readouterr().out.splitlines()[-1])
    assert report["inter_rater"] == {"items": 1, "agreeing": 1}
    assert report["outcome_coverage"] == {"adjudicated": 1}
    row = sessions_from_snapshot(resolved)[0]["resolutions"][0]
    assert row["disposition"] == "accepted"
    assert row["gold_eligible"]
    assert effective_judgment(store.read_snapshot(conflicted.snapshot["snapshot_id"]), "run-1", "item:0") == effective
    assert effective_judgment(first, "run-1", "item:0")["disposition"] == "accepted"
    assert effective_judgment(automatic, "run-1", "item:0")["disposition"] == "unanswered"


def test_cli_invalid_batch_fails_before_state_reads() -> None:
    for batch in ("0", "bad"):
        assert (
            cli_main(
                [
                    "adjudicate",
                    "label",
                    "--state-dir",
                    "/nonexistent",
                    "--batch",
                    batch,
                    "--disposition",
                    "accepted",
                    "--rationale",
                    "ok",
                    "--labeler",
                    "alice",
                ]
            )
            == 2
        )


def test_cli_derived_outputs_refuse_record_namespace_symlink_alias_without_mutation(tmp_path: Path) -> None:
    store = record_store(tmp_path / "records")
    pin = snapshot_id(store)
    alias = tmp_path / "alias"
    alias.symlink_to(store.root / "runs", target_is_directory=True)
    before = {str(p.relative_to(store.root)): p.read_bytes() for p in store.root.rglob("*") if p.is_file()}
    for verb, output in (("materialize", "--out-dir"), ("preview", "--state-dir")):
        assert command(store, verb, output, str(alias), pin=pin) == 1
        assert {str(p.relative_to(store.root)): p.read_bytes() for p in store.root.rglob("*") if p.is_file()} == before
