
import hashlib
import json
from dataclasses import replace
from typing import TYPE_CHECKING, Any

import pytest
from daydream_research.observation import reply_evidence_digest
from daydream_research.store import LocalRecordStore, SnapshotRecords
from daydream_research.training import models
from daydream_research.training.adjudication import queue as queue_module
from daydream_research.training.adjudication.judgments import append_observation
from daydream_research.training.adjudication.ledger import AnnotationDriftError, SnapshotLedger, canonical_record
from daydream_research.training.adjudication.queue import build_queue, build_report
from daydream_research.training.models import record_evidence_digest, record_finding_id
from daydream_research.training.projection import project_findings
from daydream_research.training.record_evidence import latest_annotation, sessions_from_snapshot

from research_tests.harness import (
    append_replies,
    cli_main,
    effective_judgment,
    judgment,
    observation,
    projection_run,
    record_store,
    reply_evidence,
    snapshot_id,
)
from tests.harness.dataset import run_record

if TYPE_CHECKING:
    from pathlib import Path


def command(store: LocalRecordStore, verb: str, *args: str, pin: str | None = None) -> int:
    return cli_main(["adjudicate", verb, "--store", str(store.root), "--snapshot-id", pin or snapshot_id(store), *args])
def _label(state: Path, *extra: str) -> int:
    return cli_main(["adjudicate", "label", "--state-dir", str(state),
        "--disposition", "accepted", "--rationale", "reproduced", "--labeler", "alice", *extra])
def test_cli_label_writes_durable_judgments_and_show_drains(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    store = record_store(tmp_path / "records")
    state = tmp_path / "state"
    assert command(store, "build", "--state-dir", str(state)) == 0
    queue = json.loads((state / "queue.json").read_text())
    assert len(queue) == 2
    assert all(item["item_uid"] for item in queue)
    assert _label(state, "--batch", "2") == 0
    history = store.read_records()["observations"]
    assert len([o for o in history if o["source"] == "adjudication"]) == 2
    assert not (state / "observations.jsonl").exists()
    assert cli_main(["adjudicate", "show", "--state-dir", str(state)]) == 0
    assert "unresolved: 0 / 2" in capsys.readouterr().out
    assert {r["disposition"] for s in sessions_from_snapshot(store.read_snapshot(snapshot_id(store)))
        for r in s["resolutions"]} == {"accepted"}
def _assert_replayed_pinned_and_exported(
    store: LocalRecordStore, tmp_path: Path, records: list[dict[str, Any]], before: object,
    capsys: pytest.CaptureFixture[str],) -> None:
    out, state, replay, pinned = (tmp_path / name for name in ("materialized", "state", "replay", "pinned-valid-time"))
    cutoff = "2026-10-05T00:00:00Z"
    assert command(store, "materialize", "--out-dir", str(replay)) == 0
    assert {p.name: p.read_bytes() for p in out.iterdir()} == {p.name: p.read_bytes() for p in replay.iterdir()}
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
    store = record_store(tmp_path / "records", ("unanswered", "ambiguous", "ambiguous", "unanswered", "missing"))
    assert command(store, "report") == 0
    initial_report = json.loads(capsys.readouterr().out.splitlines()[-1])
    assert (initial_report["outcome_coverage"], initial_report["silver_task_only_count"]) == ({"adjudicated": 0}, 5)
    for obs in (judgment(store), judgment(store, "rejected", item_index=1),
        judgment(store, item_index=2, role="model-suggested", author="model")):
        store.append_observation(obs)
    state = tmp_path / "state"
    assert command(store, "build", "--state-dir", str(state)) == 0
    assert command(store, "report") == 0
    report = json.loads(capsys.readouterr().out.splitlines()[-1])
    assert {key: report[key] for key in ("outcome_coverage", "silver_task_only_count", "class_balance",
        "unresolved", "inter_rater", "strata")} == {
        "outcome_coverage": {"adjudicated": 2}, "silver_task_only_count": 3,
        "class_balance": {"accepted": 1, "rejected": 1}, "unresolved": 0,
        "inter_rater": {"items": 0, "agreeing": 0}, "strata": [{"profile": "pr_review", "count": 5}]}
    assert report["admission_gate"]["class_balance_ok"] is True
    sessions = sessions_from_snapshot(store.read_snapshot(snapshot_id(store)))
    open_queue, complete_queue = build_queue(sessions), build_queue(sessions, include_decisive=True)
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
    rows = [json.loads(line) for line in (out / "annotations.jsonl").read_text().splitlines()]
    assert {row["item_uid"]: row["disposition"] for row in rows} == {
        "item:0": "accepted", "item:1": "rejected", "item:2": "ambiguous",
        "item:3": "unanswered", "item:4": "missing"}
    assert [row["record_id"] for row in rows] == sorted(
        record_finding_id("run-1", "run-1", "run-1", uid) for uid in ("item:0", "item:1", "item:2", "item:3", "item:4"))
    automatic = {row["item_uid"]: row for row in before["observations"] if row["role"] == "automatic"}
    for row in rows:
        assert (row["session_id"], row["trajectory_id"], row["segment_id"], row["profile"]["profile_name"],
            row["evidence_digest"], row["classifier_version"], row["schema_version"], row["evidence_observed_at"],
            "as_of" in row, row["reply_captures"][0]["text"], row["resolutions"][0]["reply_captures"]) == (
            "run-1", "run-1", "run-1", "pr_review", automatic[row["item_uid"]]["evidence_digest"],
            models.REPLY_CLASSIFIER_VERSION, f"annotation-snapshot/{models.ANNOTATION_SNAPSHOT_SCHEMA_VERSION}",
            "2100-01-01T00:00:00Z", False, "context", row["reply_captures"])
    _assert_replayed_pinned_and_exported(store, tmp_path, rows, before, capsys)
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
    effective = effective_judgment(store.read_snapshot(pin), "run-1", automatic["item_uid"])
    assert (row["disposition"], row["correction"], effective["correction"]) == ("accepted", capture, capture)
def test_cli_conflicting_raters_resolve_only_with_adjudicator(tmp_path: Path, capsys: pytest.CaptureFixture[str],
    ) -> None:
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
    assert (row["disposition"], row["gold_eligible"], effective_judgment(resolved, "run-1", "item:0")["labeler"]) == (
        "accepted", True, "carol")
    assert effective_judgment(store.read_snapshot(conflicted.snapshot["snapshot_id"]), "run-1", "item:0") == effective
    assert effective_judgment(first, "run-1", "item:0")["disposition"] == "accepted"
    assert effective_judgment(automatic, "run-1", "item:0")["disposition"] == "unanswered"
def test_cli_invalid_batch_fails_before_state_reads() -> None:
    for batch in ("0", "bad"):
        assert cli_main(["adjudicate", "label", "--state-dir", "/nonexistent", "--batch", batch,
            "--disposition", "accepted", "--rationale", "ok", "--labeler", "alice"]) == 2
def test_cli_derived_outputs_refuse_record_namespace_symlink_alias_without_mutation(tmp_path: Path) -> None:
    store = record_store(tmp_path / "records")
    pin = snapshot_id(store)
    alias = tmp_path / "alias"
    alias.symlink_to(store.root / "runs", target_is_directory=True)
    before = {str(p.relative_to(store.root)): p.read_bytes() for p in store.root.rglob("*") if p.is_file()}
    for verb, output in (("materialize", "--out-dir"), ("preview", "--state-dir")):
        assert command(store, verb, output, str(alias), pin=pin) == 1
        assert {str(p.relative_to(store.root)): p.read_bytes() for p in store.root.rglob("*") if p.is_file()} == before
def test_bare_corpus_prints_supported_help(capsys: pytest.CaptureFixture[str]) -> None:
    assert cli_main([]) == 2
    output = capsys.readouterr().out
    assert all(verb in output for verb in ("dataset", "harvest", "build", "label", "adjudicate", "calibrate-system1"))
def test_run_label_appends_human_history_and_refuses_ambiguous_prefix(
    tmp_path: Path, capsys: pytest.CaptureFixture[str],) -> None:
    store = LocalRecordStore(tmp_path / "records")
    store.commit_run(run_record("run-first"))
    store.commit_run(run_record("run-second"))
    assert cli_main(["label", "run-", "--store", str(store.root), "--outcome", "accepted"]) == 1
    assert store.read_records()["observations"] == ()
    store.append_observation(observation("automated", run_id="run-first", item_uid=None, role="automatic",
        payload={"type": "run-label", "label": "rejected"}))
    args = ["label", "run-first", "--store", str(store.root), "--author", "alice"]
    assert cli_main([*args, "--outcome", "accepted"]) == 0
    assert "rejected" in capsys.readouterr().out
    assert cli_main([*args, "--outcome", "unknown"]) == 0
    assert "accepted" in capsys.readouterr().out
    store.append_observation(observation("later-automated", run_id="run-first", item_uid=None, role="automatic",
        observed_at="2100-01-01T00:00:00Z", payload={"type": "run-label", "label": "accepted"}))
    current = store.read_records()
    resolved = latest_annotation(SnapshotRecords({}, current["runs"], current["observations"],
        current["observations"]), "run-first")
    assert resolved is not None
    assert (resolved["labels"], resolved["human_labeler"]) == ([], "alice")
    history = current["observations"]
    assert (len(history), {(r["role"], r["run_id"], r["author"], r["payload"]["label"]) for r in history
        if r["role"] != "automatic"}) == (4, {("rater", "run-first", "alice", "accepted"),
        ("rater", "run-first", "alice", "unknown")})
    assert cli_main(["label", "run-second", "--store", str(store.root), "--author", "bob",
        "--outcome", "contested"]) == 0
    assert "No prior label for run-second." in capsys.readouterr().out
    updated = store.read_records()["observations"]
    assert (len(updated), [(r["role"], r["run_id"], r["author"], r["payload"]["label"],
        r["semantic_evidence"]["outcome"]) for r in updated if r["run_id"] == "run-second"]) == (
        5, [("rater", "run-second", "bob", "contested", "contested")])
    assert tuple(r for r in updated if r["run_id"] == "run-first") == history
def test_snapshot_cli_freezes_temporal_membership(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    store = LocalRecordStore(tmp_path / "records")
    store.commit_run(run_record())
    store.append_observation(observation())
    assert cli_main(["dataset", "snapshot", "--store", str(store.root), "--observed-before",
        "2026-10-04T12:00:00Z", "--valid-before", "2026-10-04T10:00:00Z"]) == 0
    snapshot = json.loads(capsys.readouterr().out)
    selected = store.read_snapshot(snapshot["snapshot_id"])
    assert (len(selected.observations), selected.eligible_observations) == (1, ())
    store.append_observation(observation("later", observed_at="2026-10-05T00:00:00Z"))
    assert store.read_snapshot(snapshot["snapshot_id"]).observations == selected.observations
def test_materialize_dry_run_and_unknown_snapshot_leave_no_outputs(tmp_path: Path) -> None:
    store, out = record_store(tmp_path / "records"), tmp_path / "out"
    assert SnapshotLedger(store, snapshot_id(store)).materialize(out, dry_run=True)["record_count"] == 2
    assert not out.exists()
    with pytest.raises(ValueError, match="unknown_snapshot"):
        SnapshotLedger(store, "a" * 64).materialize(out)
    assert not out.exists()
def test_typed_judgment_append_is_immutable_idempotent_and_model_review_required(tmp_path: Path) -> None:
    store = record_store(tmp_path / "records", ("unanswered",))
    typed = judgment(store, role="model-suggested", author="gpt-6")
    row = {**typed, **typed["payload"], "labeler": typed["author"], "evidence": typed["semantic_evidence"]}
    assert append_observation(store, row, run_id="run-1", item_uid="item:0")
    assert not append_observation(store, row, run_id="run-1", item_uid="item:0")
    effective = sessions_from_snapshot(store.read_snapshot(snapshot_id(store)))[0]["resolutions"][0]
    assert (effective["review_required"], effective["gold_eligible"]) == (True, False)
    row.update(role="adjudicator")
    with pytest.raises(ValueError, match="model/LLM"):
        append_observation(store, row, run_id="run-1", item_uid="item:0")
def test_preview_and_export_identity_digest_stability_gate(tmp_path: Path, capsys: pytest.CaptureFixture[str],) -> None:
    store = record_store(tmp_path / "records")
    pin = snapshot_id(store)
    state = tmp_path / "state"
    ledger = state / "preview-ledger.json"
    args = ["adjudicate", "preview", "--store", str(store.root), "--snapshot-id", pin, "--state-dir", str(state)]
    assert cli_main(args) == 0
    first = json.loads(capsys.readouterr().out)
    before = ledger.read_bytes()
    assert cli_main(args) == 0
    assert before == ledger.read_bytes()
    assert json.loads(capsys.readouterr().out) == first
    rows = SnapshotLedger(store, pin).export_rows(state)
    assert len(rows) == len({r["record_id"] for r in rows}) == 2
    assert all(r["tier"] == "task-only" for r in rows)
def test_export_rejects_old_ledger_digest_before_any_write(tmp_path: Path) -> None:
    store, state = record_store(tmp_path / "records"), tmp_path / "state"
    SnapshotLedger(store, snapshot_id(store)).preview(state)
    ledger = state / "preview-ledger.json"
    before = ledger.read_bytes()
    append_replies(store)
    out = tmp_path / "export.jsonl"
    with pytest.raises(AnnotationDriftError) as error:
        SnapshotLedger(store, snapshot_id(store)).export(state, out, dry_run=False)
    assert len(error.value.requeued_record_ids) == 1
    assert (ledger.read_bytes(), out.exists()) == (before, False)
def _session(sid: str, fingerprint: str, disposition: str, digest: str) -> dict[str, object]:
    return {"session_id": sid, "trajectory_id": f"{sid}-traj", "segment_id": f"{sid}-seg", "resolutions": [{
        "fingerprint": fingerprint, "item_uid": fingerprint, "disposition": disposition,
        "evidence": [{"reply_id": "r1", "body_sha256": "abc"}], "evidence_digest": digest,
        "evidence_digest_scheme": "canonical-json-v1", "profile": "pr_review"}]}
def test_digest_drift_reopens_item_and_missing_digest_fails_closed() -> None:
    record_id_val = record_finding_id("s1", "s1-traj", "s1-seg", "fp-a")
    prior = {"record_id": record_id_val, "role": "rater", "disposition": "accepted", "evidence_digest": "d" * 64,
        "labeler": "alice", "observed_at": "2026-08-30T10:00:00+00:00", "review_required": True}
    fresh = build_queue([_session("s1", "fp-a", "ambiguous", "d" * 64)], prior_observations={record_id_val: prior})
    assert (fresh[0]["status"], fresh[0]["prior_disposition"], fresh[0]["review_required"]) == (("open"), None, True)
    drifted = build_queue([_session("s1", "fp-a", "ambiguous", "e" * 64)], prior_observations={record_id_val: prior})
    assert (drifted[0]["status"], drifted[0]["prior_disposition"], drifted[0]["review_required"]) == (
        "reopened", "accepted", True)
    auto = dict(prior, role="automatic")
    auto_item = build_queue([_session("s1", "fp-a", "ambiguous", "e" * 64)], prior_observations={record_id_val: auto})
    assert auto_item[0]["status"] == "open"
    session = _session("s1", "fp-a", "ambiguous", "e" * 64)
    del session["resolutions"][0]["evidence_digest"]  # type: ignore[index]
    with pytest.raises(ValueError, match="fp-a"):
        build_queue([session])
def test_decisive_adjudication_entry_fails_closed(monkeypatch: pytest.MonkeyPatch) -> None:
    def _forge_decisive(s: dict[str, object]) -> tuple[list[dict[str, object]], list[dict[str, object]]]:
        _, adjudication = project_findings(s)
        return [], [dict(e, disposition="accepted") for e in adjudication]
    monkeypatch.setattr(queue_module, "project_findings", _forge_decisive)
    with pytest.raises(ValueError, match="fp-a"):
        build_queue([_session("s1", "fp-a", "ambiguous", "d1")])
def test_report_separates_outcome_bearing_from_task_only_and_flags_as_of() -> None:
    items = [
        {"record_id": "r1", "disposition": "accepted", "profile": "pr_review", "tier": "gold",
            "posterior_eligible": True, "observations": [], "evidence_after_as_of": False},
        {"record_id": "r2", "disposition": "rejected", "profile": "local_branch", "tier": "task-only",
            "posterior_eligible": False, "observations": [], "evidence_after_as_of": False},
        {"record_id": "r3", "disposition": "accepted", "profile": "pr_review", "tier": "gold",
            "posterior_eligible": False, "observations": [], "evidence_after_as_of": True},
    ]
    report = build_report(items)
    assert report["outcome_coverage"] == {"adjudicated": 1}
    assert report["evidence_after_as_of"] == ["r3"]
    assert report["admission_gate"] == {"class_balance_ok": False, "gate_version": 2}
def test_missing_required_field_raises_value_error() -> None:
    with pytest.raises(ValueError, match="record_id"):
        build_report([{"disposition": "accepted", "profile": "pr_review"}])
    with pytest.raises(ValueError, match="disposition"):
        build_report([{"record_id": "a" * 64, "profile": "pr_review"}])
def _resolution(fp: str = "fp-1", digest: str = "d" * 32) -> dict[str, Any]:
    return {"fingerprint": fp, "comment_id": 7, "disposition": "unanswered",
        "evidence": [{"reply_id": 1, "body_sha256": "abc"}], "evidence_digest": digest}


def _nested_resolution() -> dict[str, Any]:
    source_evidence = [{"reply_id": 1, "body_sha256": "abc", "context": {"labels": ["accepted", "reviewed"]}}]
    return {**_resolution(), "disposition": "accepted", "evidence": source_evidence,
            "evidence_digest": reply_evidence_digest(source_evidence)}


def test_record_evidence_digest_matches_shared_digest_with_nested_json() -> None:
    mutable = _nested_resolution()

    canonical = (b'[{"body": "", "body_sha256": "abc", "context": {"labels": ["accepted", "reviewed"]}, '
                 b'"reply_id": 1}]')
    expected = hashlib.sha256(canonical).hexdigest()
    assert record_evidence_digest([mutable["evidence"]]) == expected


def _snapshot_session(resolutions: list[dict[str, object]] | None = None) -> dict[str, object]:
    return {"session_id": "s1", "trajectory_id": "s1-t", "segment_id": "s1-seg",
        "resolutions": resolutions if resolutions is not None else [
        {"fingerprint": "fp-1", "item_uid": "item:1", "profile_name": "pr_review"}]}
def test_canonical_record_rejects_invalid_required_resolution_fields() -> None:
    for field, value in (("fingerprint", ""), ("disposition", "other"), ("evidence_digest", "")):
        resolution = _resolution()
        resolution[field] = value
        with pytest.raises(ValueError, match=field):
            canonical_record(_snapshot_session(), resolution, evidence_observed_at="2026-01-01", as_of=None)
    rows: list[dict[str, object]] = [{"fingerprint": "fp-1"}] * 2
    with pytest.raises(ValueError, match="expected exactly 1"):
        canonical_record(_snapshot_session(rows), _resolution(), evidence_observed_at="2026-01-01", as_of=None)
def test_preview_keeps_distinct_host_findings_with_same_fingerprint(tmp_path: Path) -> None:
    store = LocalRecordStore(tmp_path / "records")
    run = projection_run("same-fingerprint", dispositions=("unanswered", "missing"))
    items = run["findings"]["value"]["items"]
    items[1]["fingerprint"] = items[0]["fingerprint"]
    store.commit_run(run)
    state = tmp_path / "state"
    assert cli_main(["adjudicate", "build", "--store", str(store.root), "--snapshot-id", snapshot_id(store),
        "--state-dir", str(state)]) == 0
    queue = json.loads((state / "queue.json").read_text())
    assert (len(queue), len({i["record_id"] for i in queue}), len({i["fingerprint"] for i in queue})) == (2, 2, 1)
    assert cli_main(["adjudicate", "label", "--state-dir", str(state), "--record-id", queue[0]["record_id"],
        "--labeler", "alice", "--disposition", "accepted", "--rationale", "one host finding"]) == 0
    judgments = [o for o in store.read_records()["observations"] if o["payload"]["type"] == "finding-judgment"]
    assert len(judgments) == 1
    assert judgments[0]["item_uid"] == queue[0]["item_uid"]
