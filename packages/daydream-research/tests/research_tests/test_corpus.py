
import hashlib
import json
import os
import stat
from typing import TYPE_CHECKING, Any

import pytest
from daydream_research.cli import main
from daydream_research.observation import reply_evidence_digest, semantic_evidence_digest
from daydream_research.store import LocalRecordStore
from daydream_research.training.corpus import BuildFrozenCorpusConfig, build_frozen_corpus
from daydream_research.training.corpus_record import CorpusRecord, TaskIdentity
from daydream_research.training.models import EXCLUSION_PATH
from daydream_research.training.projection import (
    GoldGateError,
    apply_share_caps,
    classify_tier,
    extract_profile,
    first_segment_trajectory,
)

from research_tests.harness import (
    add_projection_run,
    append_projection_evidence,
    cli_main,
    observation,
    projection_config,
    projection_run,
    reply_evidence,
    seed_projection_store,
)

if TYPE_CHECKING:
    from pathlib import Path


def _fail_all_renames(monkeypatch: pytest.MonkeyPatch) -> None:
    def failing(_src: object, _dst: object, **_kwargs: object) -> None:
        raise OSError(28, "No space left on device")
    monkeypatch.setattr(os, "replace", failing)
def test_projection_failure_leaves_no_stray_temp(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    store = seed_projection_store(tmp_path, dispositions=("accepted", "rejected"))
    projection = projection_config(store, tmp_path, out_dir=(out := tmp_path / "proj"))
    _fail_all_renames(monkeypatch)
    with pytest.raises(OSError, match="No space left"):
        build_frozen_corpus(projection)
    assert list(out.iterdir()) == []
class TestRecordExportPersistence:
    def test_queue_publication_private_and_fault_preserves_prior(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
        ) -> None:
        store = seed_projection_store(tmp_path)
        config = projection_config(store, tmp_path)
        state = tmp_path / "state"
        args = ["adjudicate", "build", "--store", str(store.root), "--snapshot-id", config.snapshot_id,
            "--state-dir", str(state)]
        assert main(args) == 0
        before = {path.name: path.read_bytes() for path in state.iterdir()}
        assert {"queue.json", "reference.json"} <= set(before)
        assert all(stat.S_IMODE(path.stat().st_mode) == 0o600 for path in state.iterdir())
        _fail_all_renames(monkeypatch)
        assert main(args) == 1
        assert {path.name: path.read_bytes() for path in state.iterdir()} == before
def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
def _resolution(disposition: str, *, score: float | None = None, evidence_after_as_of: bool = False,
    ) -> dict[str, object]:
    r: dict[str, object] = {"fingerprint": "ab" * 32, "disposition": disposition,
        "evidence": [{"created_at": "2026-02-01T00:00:00+00:00"}]}
    if evidence_after_as_of:
        r["evidence_after_as_of"] = True
    if score is not None:
        r["llm_self_score"] = score
    return r
def test_gold_requires_decisive_timely_evidence() -> None:
    assert classify_tier(_resolution("unanswered", score=0.99)) == "task-only"
    with pytest.raises(TypeError):
        classify_tier("accepted")  # type: ignore[arg-type]  # gold input must carry evidence, not a bare label
    with pytest.raises(GoldGateError):
        classify_tier({"fingerprint": "ab" * 32, "disposition": "accepted", "evidence": []})
    assert [classify_tier(_resolution(d, evidence_after_as_of=flag)) for d, flag in (
        ("accepted", True), ("rejected", True), ("accepted", False))] == ["silver", "silver", "gold"]
    assert classify_tier(_resolution("accepted")) == "gold"
def test_duplicate_sibling_keys_raise() -> None:
    traj = {"trajectory_id": "s1", "session_id": "s1", "extra": {"subtrajectories": [
        {"trajectory_id": "s1:fix-0"}, {"trajectory_id": "s1:fix-0"}]}}
    with pytest.raises(ValueError, match="s1:fix-0"):
        first_segment_trajectory(traj)
def _cli_args(config: BuildFrozenCorpusConfig) -> list[str]:
    return ["build", "--store", str(config.store_dir), "--snapshot-id", config.snapshot_id,
        "--out", str(config.out_dir / "corpus.jsonl")]
def test_cli_build_records_keeps_finding_population_and_lineage(tmp_path: Path) -> None:
    store = seed_projection_store(tmp_path, siblings=3)
    for run_id, slug in (("mixed-case", "OWNER/Repo"), ("https-source", " https://github.com/OWNER/Repo.git "),
        ("ssh-source", "git@github.com:OWNER/Repo.git"), ("git-suffix", "OWNER/Repo.git")):
        add_projection_run(store, run_id=run_id, dispositions=("accepted",), repo_slug=slug)
    store.commit_run(projection_run("missing-judgments"))
    semantic, capture = reply_evidence("9", "Needs investigation.\n")
    store.append_observation(observation(
        "reply", run_id="sess-a", item_uid="item:2", role="automatic", semantic_evidence=[semantic],
        evidence_digest=reply_evidence_digest([semantic]), evidence_digest_scheme="reply-evidence-v1",
        reply_captures=[capture],
        payload={"type": "finding-judgment", "disposition": "ambiguous", "rationale": "nondirectional reply"},))
    config = projection_config(store, tmp_path)
    assert cli_main(_cli_args(config)) == 0
    rows = _read_jsonl(config.out_dir / "corpus.jsonl")
    assert (len(rows), len({row["record_id"] for row in rows}), {row["session_id"]: row["lineage"]["repo_slug"]
        for row in rows}, all(row["task_identity"]["repo_slug"] == row["lineage"]["repo_slug"] for row in rows)) == (
        6, 6, {"sess-a": "owner/repo-a", "mixed-case": "OWNER/Repo", "https-source": "OWNER/Repo",
        "ssh-source": "OWNER/Repo", "git-suffix": "OWNER/Repo"}, True)
    assert sorted((row["outcome_label"], row["trajectory_id"], row["task_segment"]) for row in rows
        if row["session_id"] == "sess-a") == [
        ("accepted", "sess-a:fix-0", "seg-0"), ("rejected", "sess-a:fix-0", "seg-0")]
    runs = {run["run_id"]: run for run in store.read_snapshot(config.snapshot_id).runs}
    assert json.loads((config.out_dir / "schema.json").read_text()) == CorpusRecord.model_json_schema()
    for row in rows:
        CorpusRecord.model_validate(row)
        identity, lineage = row["task_identity"], row["lineage"]
        assert (row["finding_text"], row["finding_text_sha256"], row["diff"], identity["base_sha"],
            identity["head_sha"], identity["diff_ref"]["run_id"], lineage["snapshot_id"],
            lineage["source_identity_version"], row["profile"]["profile_name"]) == (
            f"{row['disposition']} finding body", hashlib.sha256(row["finding_text"].encode()).hexdigest(),
            runs[row["session_id"]]["original_task"]["value"]["diff"], "1" * 40, "2" * 40, row["session_id"],
            config.snapshot_id, "record-snapshot-v2", "deep-review")
    report = json.loads((config.out_dir / "adjudication-report.json").read_text())
    undecided = next(entry for entry in report if entry["session_id"] == "sess-a")
    assert ({(e["session_id"], e["item_uid"]): e["disposition"] for e in report},
        undecided["evidence"], undecided["reply_captures"]) == ({
        ("sess-a", "item:2"): "ambiguous", ("missing-judgments", "item:0"): "unanswered",
        ("missing-judgments", "item:1"): "unanswered", ("missing-judgments", "item:2"): "unanswered"},
        [semantic], [capture])
    lineage = json.loads((config.out_dir / "lineage.json").read_text())
    assert (lineage["adjudication_count"], lineage["exclusions_by_reason"], lineage["exclusion_list_digest"],
        lineage["snapshot"]["snapshot_id"], len(lineage["content_digests"]),
        all((config.out_dir / name).is_file() for name in ("SHA256SUMS", "_SUCCESS"))) == (
        4, {"non-decisive-adjudication": 4}, hashlib.sha256(EXCLUSION_PATH.read_bytes()).hexdigest(),
        config.snapshot_id, 14, True)
def test_cli_identity_and_benchmark_refusal_writes_no_projection(tmp_path: Path, capsys: pytest.CaptureFixture[str],
    ) -> None:
    for slug, reason in (("GETSENTRY/SENTRY", "c5_excluded_repo"), (None, "repo_identity_missing")):
        root = tmp_path / reason
        config = projection_config(seed_projection_store(root, repo_slug=slug), root)
        assert cli_main(_cli_args(config)) == 1
        assert reason in "".join(capsys.readouterr())
        assert not config.out_dir.exists()
    fork = projection_run(repo_slug="contributor/sentry")
    fork["original_task"]["value"]["pr"]["repo"] = "https://github.com/GetSentry/Sentry.git"
    (store := LocalRecordStore(tmp_path / "fork")).commit_run(fork)
    assert cli_main(_cli_args(config := projection_config(store, tmp_path / "fork-out"))) == 1
    assert "c5_excluded_repo" in "".join(capsys.readouterr())
    assert not config.out_dir.exists()
def test_required_frozen_inputs_fail_before_output(tmp_path: Path) -> None:
    store = seed_projection_store(tmp_path)
    (store.root / "snapshots" / f"{(config := projection_config(store, tmp_path)).snapshot_id}.jsonl").unlink()
    assert cli_main(_cli_args(config)) == 1
    assert not config.out_dir.exists()
    fresh, run = LocalRecordStore(tmp_path / "absent-trace"), projection_run(trajectories={"status": "unproduced"})
    fresh.commit_run(run)
    append_projection_evidence(fresh, run)
    config = projection_config(fresh, tmp_path / "absent-trace-output")
    assert (cli_main(_cli_args(config)), config.out_dir.exists()) == (1, False)
def test_configuration_requires_matching_temporal_pin(tmp_path: Path) -> None:
    store = seed_projection_store(tmp_path)
    config = projection_config(store, tmp_path, as_of="2026-10-04T00:00:00Z")
    with pytest.raises(ValueError, match="valid_before"):
        build_frozen_corpus(config)
    assert not config.out_dir.exists()
def test_cli_posterior_annotation_preserves_captured_native_profile(tmp_path: Path) -> None:
    native = {"schema_version": "1", "name": "strict", "source_kind": "builtin", "digest": "d" * 64}
    assert extract_profile({"effective_configuration": {"profile": native}}) == {
        f"profile_{name}": value for name, value in native.items()}
    assert extract_profile({"profile_name": "explicit", "effective_configuration": {"profile": native}})[
        "profile_name"] == "explicit"
    store, run = LocalRecordStore(tmp_path / "records"), projection_run(dispositions=("accepted",))
    store.commit_run(run)
    append_projection_evidence(store, run, dispositions=("accepted",))
    semantic, capture = reply_evidence("9", "good catch\ncafé ☕\n")
    annotation = {"labels": ["accepted"], "pr_state": "closed", "valid_at": "2026-10-04T11:00:00Z",
        "evidence_sha": "1" * 40, "reply_classifier_version": "980-classifier-r1", "reply_evidence_digest": None,
        "rubric_json": json.dumps({"posterior_source": "pr_review", "per_finding_resolutions": [{
        "fingerprint": run["findings"]["value"]["items"][0]["fingerprint"], "disposition": "accepted",
        "evidence": [semantic], "evidence_digest": reply_evidence_digest([semantic]), "reply_captures": [capture]}]})}
    store.append_observation(observation(
        "harvest", schema_version="daydream.observation.v4", run_id="sess-a", item_uid=None, role="automatic",
        semantic_evidence=[], evidence_digest=semantic_evidence_digest([]),
        payload={"type": "harvest-annotation", "annotation": annotation, "labeler_policy_version": "980-policy-r1"}))
    config = projection_config(store, tmp_path)
    assert cli_main(_cli_args(config)) == 0
    row = _read_jsonl(config.out_dir / "corpus.jsonl")[0]
    assert (row["profile"], row["annotation"], row["reply_captures"], row["evidence"]) == (
        run["provenance"]["profile"], annotation, [capture], [semantic])
def test_cli_output_refuses_record_store_overlap_without_mutating_input(
    tmp_path: Path, capsys: pytest.CaptureFixture[str],) -> None:
    store = seed_projection_store(tmp_path)
    config = projection_config(store, tmp_path)
    input_root = tmp_path / "store-alias"
    input_root.symlink_to(store.root, target_is_directory=True)
    (tmp_path / "operator-notes.txt").write_text("existing local evidence and notes must survive")
    before = {path.relative_to(tmp_path): path.read_bytes() for path in tmp_path.rglob("*") if path.is_file()}
    before_paths = set(tmp_path.rglob("*"))
    args = ["build", "--store", str(input_root), "--snapshot-id", config.snapshot_id,
        "--out", str(store.root / "corpus.jsonl")]
    assert (cli_main(args), "overlaps the record store namespace" in capsys.readouterr().out) == (1, True)
    assert {path.relative_to(tmp_path): path.read_bytes() for path in tmp_path.rglob("*")
        if path.is_file()} == before
    assert set(tmp_path.rglob("*")) == before_paths
def test_observation_temporal_eligibility_and_embedded_posterior_leak_are_distinct(tmp_path: Path) -> None:
    store = seed_projection_store(tmp_path, dispositions=("accepted",))
    run = store.read_records()["runs"][0]
    item = run["findings"]["value"]["items"][0]
    evidence = [{"valid_at": "2026-10-06T00:00:00Z", "body": "late"}]
    def observe(obs_id: str, role: str, observed_at: str, *, valid_at: str = "2026-10-04T11:00:00Z") -> None:
        store.append_observation(observation(
            obs_id, run_id=run["run_id"], item_uid=item["item_uid"], role=role, valid_at=valid_at,
            observed_at=observed_at, semantic_evidence=evidence, evidence_digest=semantic_evidence_digest(evidence),
            payload={"type": "finding-judgment", "disposition": "rejected", "rationale": "late"}))
    observe("late-valid", "adjudicator", "2026-10-04T13:00:00Z", valid_at="2026-10-06T00:00:00Z")
    config = projection_config(store, tmp_path)
    build_frozen_corpus(config)
    assert _read_jsonl(config.out_dir / "corpus.jsonl")[0]["disposition"] == "accepted"
    observe("leaking-valid", "automatic", "2026-10-04T14:00:00Z")
    with pytest.raises(ValueError, match="posterior"):
        build_frozen_corpus(projection_config(store, tmp_path, out_dir=tmp_path / "leaking"))
    assert not (tmp_path / "leaking").exists()
def test_build_refuses_short_task_sha_before_output_and_admits_content_stamps(tmp_path: Path) -> None:
    run = projection_run()
    run["original_task"]["value"]["analyzed_revision"]["head_sha"] = "short"
    store = seed_projection_store(tmp_path, original_task=run["original_task"])
    config = projection_config(store, tmp_path)
    with pytest.raises(ValueError, match=r"schema violation in \['task_identity.head_sha'\]"):
        build_frozen_corpus(config)
    assert not config.out_dir.exists()
    identity = TaskIdentity.model_validate({"repo_slug": "owner/repo", "base_sha": "f" * 64, "head_sha": "e" * 40})
    assert (identity.base_sha, identity.head_sha) == ("f" * 64, "e" * 40)
def test_empty_population_with_configured_caps_stays_empty() -> None:
    assert apply_share_caps([], {"repo": 0.5, "profile": 0.5}) == ([], {})
def test_real_cli_applies_caps_and_pins_matching_report(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    store = seed_projection_store(tmp_path, dispositions=("accepted", "accepted", "rejected"))
    add_projection_run(store, run_id="sess-b", dispositions=("accepted", "accepted"), repo_slug="owner/repo-b")
    add_projection_run(store, run_id="sess-c", dispositions=("accepted", "accepted"), profile="quick-review")
    add_projection_run(store, run_id="sess-d", dispositions=("accepted",), profile="quick-review",
        repo_slug="owner/repo-b")
    config = projection_config(store, tmp_path, max_repo_share=0.6, max_profile_share=0.7)
    args = ["build", "--store", str(store.root), "--snapshot-id", config.snapshot_id,
        "--out", str(config.out_dir / "corpus.jsonl"), "--max-repo-share", "0.6", "--max-profile-share", "0.7"]
    assert cli_main([*args, "--dry-run"]) == 0
    dry_text = capsys.readouterr().out
    assert not config.out_dir.exists()
    assert cli_main(args) == 0
    records = _read_jsonl(config.out_dir / "corpus.jsonl")
    assert [(row["session_id"], row["item_uid"]) for row in records] == [
        ("sess-b", "item:0"), ("sess-a", "item:1"), ("sess-c", "item:1"), ("sess-a", "item:0"), ("sess-d", "item:0")]
    assert "5 records" in dry_text
    lineage = json.loads((config.out_dir / "lineage.json").read_text())
    assert lineage["snapshot_id"] == config.snapshot_id
    report = lineage["share_caps"]
    assert (report["version"], report["configured"]) == (2, {"repo": 0.6, "profile": 0.7})
    assert report["applied"] == {
        "repo": {"owner/repo-a": {"count": 3, "share": 0.6}, "owner/repo-b": {"count": 2, "share": 0.4}},
        "profile": {"deep-review": {"count": 3, "share": 0.6}, "quick-review": {"count": 2, "share": 0.4}},
    }
    assert report["exclusions"] == {"repo:owner/repo-a": 2, "profile:deep-review": 1}
    assert lineage["exclusions_by_reason"] == {
        "non-decisive-adjudication": 0, "share-cap:repo:owner/repo-a": 2, "share-cap:profile:deep-review": 1}
    build_frozen_corpus(projection_config(store, tmp_path, out_dir=tmp_path / "direct", max_repo_share=0.6,
        max_profile_share=0.7))
    assert json.loads((tmp_path / "direct" / "lineage.json").read_text())["share_caps"] == report
def test_cli_refuses_invalid_share_before_creating_output(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    store = seed_projection_store(tmp_path)
    config = projection_config(store, tmp_path)
    assert cli_main(["build", "--store", str(store.root), "--snapshot-id", config.snapshot_id,
        "--out", str(config.out_dir / "corpus.jsonl"), "--max-profile-share", "1.5"]) == 1
    output = capsys.readouterr().out
    assert all(text in output for text in ("Invalid --max-profile-share", "Must be in (0, 1]."))
    assert not config.out_dir.exists()
def test_build_caps_fail_closed_without_output(tmp_path: Path) -> None:
    for cap, repo_cap in ((0.1, 0.5), (0.6, None)):
        root = tmp_path / str(cap)
        with pytest.raises(ValueError, match="max_profile_share"):
            build_frozen_corpus(projection_config(seed_projection_store(root), root, max_repo_share=repo_cap,
                max_profile_share=cap))
        assert not (root / "out").exists()
