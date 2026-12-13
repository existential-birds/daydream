"""Public persistence, history, recovery and tamper checks on real local storage."""
import copy
import fcntl
import hashlib
import json
import os
import stat
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any, NamedTuple, Unpack, cast

import pytest
from daydream_atif.export import export_path
from daydream_research.observation import reply_evidence_digest, semantic_evidence_digest
from daydream_research.store import LocalRecordStore
from harbor.utils.trajectory_validator import TrajectoryValidator

from daydream.backends import (
    RequestControls,
    RequestEvent,
    ResultEvent,
    TextEvent,
    ThinkingEvent,
    TokenUsage,
    ToolResultEvent,
    ToolStartEvent,
    TurnEndEvent,
    UsageEvent,
)
from daydream.evidence.journal import read_document_view, verify_run_evidence
from daydream.evidence.lifecycle import dispatch_scope, fork_scope
from daydream.evidence.models import DaydreamPhase, run_document_path, siblings_directory
from daydream.json_utils import canonical_json
from daydream.run_record.capture import capture_run_record
from daydream.run_record.model import StoreError, evidence_document_view, portable_evidence_document
from daydream.run_record.stream import materialize_run_directory, parse_run, write_run_record_stream
from daydream.run_spec import EvidenceOptions, RunSpec
from research_tests.harness.dataset import observation, read_records
from tests.harness.dataset import run_record
from tests.harness.trajectory import make_recorder, observe_text_and_result, portable_document, write_evidence

if TYPE_CHECKING:
    from collections.abc import Iterator
    from pathlib import Path

    from daydream.evidence.accumulator import AttemptAccumulator
    from tests.harness.trajectory import DocumentFields


@pytest.fixture
def store(tmp_path: Path) -> LocalRecordStore:
    result = LocalRecordStore(tmp_path / "records")
    assert result.commit_run(run_record()).committed
    return result


def test_current_records_read_all_history_without_creating_snapshot(store: LocalRecordStore) -> None:
    trace_fields = {"trace_id": "0123456789abcdef0123456789abcdef"}
    store.commit_run(run_record("future-run", captured_at="2200-01-01T00:00:00Z", **trace_fields))
    store.append_observation(observation("future-observation", observed_at="2200-01-02T00:00:00Z"))
    assert list((store.root / "snapshots").iterdir()) == []
    current = store.read_records()
    assert {record["run_id"] for record in current["runs"]} == {"run-1", "future-run"}
    assert [record["observation_id"] for record in current["observations"]] == ["future-observation"]
    assert {record["run_id"]: record["trace_id"] for record in current["runs"]} == {
        "run-1": None, "future-run": trace_fields.get("trace_id"),
    }
    source = {"repository": "test-user/private-trajectories", "revision": "a" * 40}
    store.record_download_source(source, **current)
    path = store.root / "source.json"
    assert json.loads(path.read_bytes()) == source
    assert path.read_bytes().endswith(b"\n")
    assert stat.S_IMODE(path.stat().st_mode) == 0o600
    assert list((store.root / "snapshots").iterdir()) == []
    pinned = store.select_snapshot(observed_before="2300-01-01T00:00:00Z")
    assert pinned["source"] == {**source, "manifest_sha256": None}
    assert store.read_snapshot(pinned["snapshot_id"]).runs == current["runs"]


def test_current_record_reads_reject_orphaned_observations(store: LocalRecordStore) -> None:
    store.append_observation(observation())
    current = store.read_records()
    path = next((store.root / "runs").iterdir())
    path.unlink()
    diagnostic = "unknown_run_reference"
    with pytest.raises(StoreError, match=diagnostic):
        store.read_records()
    with pytest.raises(StoreError, match=diagnostic):
        store.record_download_source({"revision": "a" * 40}, **current)
    assert not (store.root / "source.json").exists()
    assert list((store.root / "snapshots").iterdir()) == []


def test_download_source_refuses_symlink_without_touching_target(store: LocalRecordStore, tmp_path: Path) -> None:
    outside = tmp_path / "outside.json"
    outside.write_text("operator data")
    source_path = store.root / "source.json"
    source_path.symlink_to(outside)
    with pytest.raises(StoreError, match="unsafe_storage_path"):
        store.record_download_source({"revision": "a" * 40}, **store.read_records())
    assert outside.read_text() == "operator data"
    source_path.unlink()
    source_path.write_text("[]")
    with pytest.raises(StoreError, match=r"invalid_download_source|unsafe_storage_path"):
        store.select_snapshot(observed_before="2100-01-01T00:00:00Z")


def test_invalid_mutations_are_withheld(store: LocalRecordStore) -> None:
    store.append_observation(observation())
    for kind, raw, diagnostic in (
        ("run", b"{private-malformed", "invalid_or_unknown_record_schema"),
        # Two findings cannot share one identity.
        ("run", run_record("run-2", findings={"status": "available", "value": {
            "terminal_coverage": None,
            "items": [{"item_uid": "item:1", "source_uids": [], "fingerprint": "a" * 64}] * 2}}),
         "invalid_or_unknown_record_schema"),
        ('observation', observation(author='gpt-6', role='adjudicator'), 'invalid_or_unknown_record_schema'),
        ("observation", observation("orphan", item_uid="item:99"), "orphan_finding_reference"),
        ("observation", observation(author="bob"), "immutable_identity_conflict"),
    ):
        with pytest.raises(StoreError, match=diagnostic) as error:
            (store.commit_run if kind == "run" else store.append_observation)(raw)
        assert "password" not in str(error.value).lower()
        assert "private" not in str(error.value).lower()
        read = read_records(store)
        assert len(read.runs) == len(read.observations) == 1


def test_captured_source_record_binding_is_validated_before_storage(store: LocalRecordStore) -> None:
    """Producer round trips miss a consumer accepting mismatched source/population identities."""
    for fault in ('missing-source', 'final-source', 'final-head', 'committed-final'):
        digest = hashlib.sha256(b'').hexdigest()
        task: dict[str, Any] = {
            'analyzed_revision': {'head_sha': 'h' * 40, 'merge_base_sha': 'b' * 40,
                                  'diff_key': digest, 'source_id': 'd' * 64},
            'diff': '', 'diff_sha256': digest,
            'repository': {'repo_slug': None, 'remote_url': None, 'host': None},
            'pr': {'number': None, 'repo': None}, 'changed_files': [],
            'input_scope': 'captured_working', 'dirty_tracked': None, 'untracked_files_included': True,
        }
        final = {'head_sha': 'h' * 40, 'source_id': 'd' * 64}
        record = run_record('captured-run', original_task={'status': 'available', 'value': task},
                            final_state={'status': 'available', 'value': final})
        parse_run(record)  # Each fault starts from an independently valid current-format record.
        if fault == 'missing-source':
            del task['analyzed_revision']['source_id']
        elif fault == 'final-source':
            final['source_id'] = 'e' * 64
        elif fault == 'final-head':
            final['head_sha'] = 'x' * 40
        else:
            del task['analyzed_revision']['source_id']
            task.update(input_scope='committed', untracked_files_included=False)
        before = {path: path.read_bytes() for path in store.root.rglob('*.jsonl')}
        with pytest.raises(StoreError, match='invalid_or_unknown_record_schema'):
            store.commit_run(record)
        assert {path: path.read_bytes() for path in store.root.rglob('*.jsonl')} == before
        assert len(store.read_records()['runs']) == 1


def test_unsafe_storage_is_refused(tmp_path: Path, store: LocalRecordStore) -> None:
    small = LocalRecordStore(tmp_path / "small", max_record_bytes=32)
    with pytest.raises(StoreError, match="record_too_large"):
        small.commit_run(run_record())
    # A streamed record is refused at the cap before its documents are pulled, leaving no shard or staging.
    documents: Iterator[dict[str, Any]] = iter([{}])
    with pytest.raises(StoreError, match="record_too_large"):
        small.commit_run(run_record(trajectories={"status": "available", "value": {
            "root_trajectory_id": "run-1", "status": "complete", "cutoff_at": "2026-10-04T12:01:00Z"}}), documents)
    assert next(documents) == {}
    assert list((small.root / "runs").iterdir()) == []
    real = tmp_path / "real"
    real.mkdir()
    alias = tmp_path / "alias"
    alias.symlink_to(real, target_is_directory=True)
    for unsafe in ("alias", "missing/.."):
        with pytest.raises(StoreError, match="unsafe_storage_path"):
            LocalRecordStore(tmp_path / unsafe / "records").commit_run(run_record())
        assert not (real / "records").exists()
        assert not (tmp_path / "missing").exists()
    (real / "operator.tmp").write_text("preserve me")
    (store.root / "unowned").symlink_to(real, target_is_directory=True)
    store.commit_run(run_record("retry"))
    assert (real / "operator.tmp").read_text() == "preserve me"
    # Capture refuses a store that overlaps the run's own source, repository or artifact namespace.
    source = tmp_path / "source"
    owned = SimpleNamespace(source=source, repo=source, root=tmp_path / "artifacts" / "root")
    with pytest.raises(ValueError, match="overlaps a run-owned namespace"):
        capture_run_record(
            artifacts=cast("Any", SimpleNamespace(**vars(owned), trajectories=None)),
            artifact_session=cast("Any", SimpleNamespace(owner=owned)),
            original_task=None,
            identity=None,
            outcome="success",
            session=cast(
                "Any",
                SimpleNamespace(
                    work=owned, spec=RunSpec(evidence=EvidenceOptions(store_path=source / ".daydream" / "records"))
                ),
            ),
        )


def test_failed_commit_is_not_visible_and_abandoned_staging_recovers_privately(
    store: LocalRecordStore,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    original_fsync, record_synced = os.fsync, False

    def fail_directory_fsync(descriptor: int) -> None:
        nonlocal record_synced
        metadata = os.fstat(descriptor)
        if record_synced and stat.S_ISDIR(metadata.st_mode):
            raise OSError("credentials must not enter diagnostics")
        original_fsync(descriptor)
        record_synced |= stat.S_ISREG(metadata.st_mode) and metadata.st_size > 0
    with monkeypatch.context() as fault:
        fault.setattr(os, "fsync", fail_directory_fsync)
        with pytest.raises(StoreError, match="persistence_failed") as error:
            store.commit_run(run_record("retry"))
        assert "credentials" not in str(error.value)
    assert [run["run_id"] for run in read_records(store).runs] == ["run-1"]
    now_epoch = 1_760_000_000.0
    monkeypatch.setattr("daydream.run_record.stream.time", SimpleNamespace(time=lambda: now_epoch))
    abandoned = store.root / "runs" / "record-abandoned.tmp"
    abandoned.write_bytes(b'{"partial":')
    os.utime(abandoned, (0, 0))
    assert store.commit_run(run_record("retry")).diagnostics == ("recovered_interrupted_write",)
    assert {run["run_id"] for run in read_records(store).runs} == {"run-1", "retry"}

    def documents() -> Iterator[dict[str, Any]]:
        """Stream while the store lock is free; another committer's recovery keeps this live stage,
        even where a held lock is granted to another descriptor, as on Docker Desktop bind mounts (#1883)."""
        with (store.root / ".lock").open("rb") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        live, = (store.root / "runs").glob("*.tmp")
        os.utime(live, (now_epoch, now_epoch))
        with monkeypatch.context() as shared:
            shared.setattr(fcntl, "flock", lambda _descriptor, _operation: None)
            assert store.commit_run(run_record("concurrent")).diagnostics == ()
            assert live.exists()
        assert {run["run_id"] for run in read_records(store).runs} == {"run-1", "retry", "concurrent"}
        yield _document("streamed", "streamed")
    streamed = run_record("streamed", trajectories={"status": "available", "value": {
        "root_trajectory_id": "streamed", "status": "complete", "cutoff_at": "2026-10-04T12:01:00Z"}})
    assert store.commit_run(streamed, documents()).committed
    assert {run["run_id"] for run in read_records(store).runs} == {"run-1", "retry", "concurrent", "streamed"}
    assert not abandoned.exists()
    assert stat.S_IMODE(store.root.stat().st_mode) == 0o700
    assert all(stat.S_IMODE(path.stat().st_mode) == 0o600 for path in (store.root / "runs").iterdir())


def test_snapshot_reads_validate_only_pinned_shards(tmp_path: Path) -> None:
    for fault, diagnostic in (("changed", "snapshot_record_digest_mismatch"), ("duplicate", "malformed_snapshot"),
                              ("null", "malformed_snapshot")):
        store = LocalRecordStore(tmp_path / fault)
        assert store.commit_run(run_record()).committed
        snapshot = store.select_snapshot(observed_before="2100-01-01T00:00:00Z")
        shard = store.root / "runs" / snapshot["runs"][0]["shard"]
        identity = snapshot["snapshot_id"]
        path = store.root / "snapshots" / (identity + ".jsonl")
        if fault == "changed":
            shard.write_bytes(shard.read_bytes().replace(b'"success"', b'"failed"'))
        elif fault == "null":
            path.write_text("null\n")
        else:
            document = json.loads(path.read_text())
            document.pop("snapshot_id")
            document["runs"].append(document["runs"][0])
            identity = hashlib.sha256(json.dumps(document, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
            document["snapshot_id"] = identity
            path.with_name(identity + ".jsonl").write_text(json.dumps(document, separators=(",", ":")) + "\n")
        with pytest.raises(StoreError, match=diagnostic):
            store.read_snapshot(identity)


def _document(session_id: str, trajectory_id: str, **fields: Unpack[DocumentFields]) -> dict[str, Any]:
    """One captured evidence document, with one step unless the caller supplies its own."""
    fields.setdefault("steps", ({"step_id": 1, "source": "user", "message": "review"},))
    return portable_document(trajectory_id, session_id=session_id, **fields)


class _Captured(NamedTuple):
    """One interrupted run as an envelope, the same run with inline documents, and its canonical shard text."""

    envelope: dict[str, Any]
    raw: dict[str, Any]
    documents: list[dict[str, Any]]
    restored: dict[str, Any]
    expected: str
    child: dict[str, Any]
    summary: dict[str, Any]
    value: dict[str, Any]


def _captured_run() -> _Captured:
    field = "trajectories"
    raw = parse_run(run_record())
    raw[field] = {"status": "available", "value": {}}
    with pytest.raises(ValueError, match="invalid RunRecord"):
        parse_run(raw)
    raw[field] = {"status": "unavailable", "reason": "not acquired"}
    parse_run(raw)
    summary: dict[str, Any] = {"trajectory_id": "run-1", "invocation_id": "attempt-1", "step_ids": [1],
                               "phase": "review"}
    child_step = {"step_id": 1, "source": "agent", "message": "caf\u00e9 \U0001f600", "metrics": {"cost_usd": 1.5e-05}}
    child = _document("run-1", "run-1:child", steps=(child_step,), extra={"absent": None})
    documents = [_document("run-1", "run-1", subtrajectories=(summary,)), child]
    value = {"root_trajectory_id": "run-1", "status": "partial", "cutoff_at": "2026-10-04T12:01:00Z"}
    envelope = run_record(outcome="interrupted", trajectories={"status": "available", "value": value})
    raw = run_record(outcome="interrupted", trajectories={"status": "available", "value": {
        **value, "documents": documents}})
    restored: dict[str, Any] = parse_run(raw)
    assert restored["outcome"] == "interrupted"
    assert restored["trajectories"]["value"]["documents"] == documents
    expected = json.dumps(restored, sort_keys=True, separators=(",", ":"), ensure_ascii=False) + "\n"
    return _Captured(envelope, raw, documents, restored, expected, child, summary, value)


def _assert_streamed_commits(tmp_path: Path, run: _Captured) -> None:
    envelope, raw, documents, expected, child, summary, value = (
        run.envelope, run.raw, run.documents, run.expected, run.child, run.summary, run.value)
    # Capture's one-shot document stream and a whole mapping commit the same canonical bytes.
    streamed, mapped = LocalRecordStore(tmp_path / "streamed"), LocalRecordStore(tmp_path / "mapped")
    assert streamed.commit_run(envelope, (document for document in documents)).committed
    assert mapped.commit_run(raw).committed
    shards = [next((store.root / "runs").iterdir()) for store in (streamed, mapped)]
    assert [shard.read_text(encoding="utf-8") for shard in shards] == [expected, expected]
    assert not streamed.commit_run(raw).committed
    with pytest.raises(StoreError, match="immutable_identity_conflict"):  # Same size, different digest.
        mapped.commit_run({**raw, "captured_at": "2026-10-04T10:00:01Z"})
    assert shards[1].read_text(encoding="utf-8") == expected
    size = len(expected.encode())
    assert LocalRecordStore(tmp_path / "exact", max_record_bytes=size).commit_run(envelope, iter(documents)).committed
    short = LocalRecordStore(tmp_path / "short", max_record_bytes=size - 1)
    with pytest.raises(StoreError, match="record_too_large"):
        short.commit_run(envelope, iter(documents))
    assert list((short.root / "runs").iterdir()) == []
    root = documents[0]
    faulted = LocalRecordStore(tmp_path / "faulted")
    for record, streamed_documents in (
        # A child recorded under another run, a second root identity, and bytes that differ from their digest.
        (envelope, [root, _document("other", "run-1:child")]), (envelope, [root, _document("run-1", "run-1")]),
        (envelope, [root, child | {"sha256": "0" * 64}]),
        (envelope, [child]), (raw, documents), (run_record(), documents),
    ):
        with pytest.raises(StoreError, match="invalid_or_unknown_record_schema"):
            faulted.commit_run(record, iter(streamed_documents))
    # An invocation summary naming a step its document never recorded is refused.
    absent = [_document("run-1", "run-1", subtrajectories=({**summary, "step_ids": [9]},)), child]
    with pytest.raises(ValueError, match="invalid RunRecord"):
        parse_run(run_record(outcome="interrupted", trajectories={"status": "available", "value": {
            **value, "documents": absent}}))
    with pytest.raises(StoreError, match="invalid_or_unknown_record_schema"):
        faulted.commit_run(envelope, iter(absent))
    assert list((faulted.root / "runs").iterdir()) == []



def _assert_serialized_inputs(tmp_path: Path, run: _Captured) -> tuple[bytes, Path]:
    """Multi-line JSONL and pretty-printed single JSON (str, bytes, Path) commit to the identical shard."""
    envelope, raw, documents, restored, expected = run.envelope, run.raw, run.documents, run.restored, run.expected
    jsonl_lines = [envelope, *documents]
    jsonl_bytes = (
        "\n".join(json.dumps(item, sort_keys=True, separators=(",", ":"), ensure_ascii=False) for item in jsonl_lines)
        + "\n"
    ).encode("utf-8")
    jsonl_path = tmp_path / "run-record.jsonl"
    jsonl_path.write_bytes(jsonl_bytes)
    assert parse_run(jsonl_bytes) == restored
    assert parse_run(jsonl_path) == restored
    bytes_store = LocalRecordStore(tmp_path / "jsonl-bytes")
    path_store = LocalRecordStore(tmp_path / "jsonl-path")
    assert bytes_store.commit_run(jsonl_bytes).committed
    assert path_store.commit_run(jsonl_path).committed
    assert not bytes_store.commit_run(jsonl_bytes).committed
    assert not path_store.commit_run(jsonl_path).committed
    assert next((bytes_store.root / "runs").iterdir()).read_text(encoding="utf-8") == expected
    assert next((path_store.root / "runs").iterdir()).read_text(encoding="utf-8") == expected
    pretty_env_str = json.dumps(envelope, indent=2)
    pretty_env_bytes = pretty_env_str.encode("utf-8")
    pretty_env_path = tmp_path / "pretty-envelope.json"
    pretty_env_path.write_bytes(pretty_env_bytes)
    pretty_raw_str = json.dumps(raw, indent=2)
    pretty_raw_bytes = pretty_raw_str.encode("utf-8")
    pretty_raw_path = tmp_path / "pretty-raw.json"
    pretty_raw_path.write_bytes(pretty_raw_bytes)
    for label, pretty_raw_source, pretty_env_source in (
        ("str", pretty_raw_str, pretty_env_str),
        ("bytes", pretty_raw_bytes, pretty_env_bytes),
        ("path", pretty_raw_path, pretty_env_path),
    ):
        assert parse_run(pretty_raw_source) == restored
        pretty_store = LocalRecordStore(tmp_path / f"pretty-{label}")
        assert pretty_store.commit_run(pretty_env_source, documents).committed
        assert next((pretty_store.root / "runs").iterdir()).read_text(encoding="utf-8") == expected
    return jsonl_bytes, jsonl_path


def _assert_malformed_jsonl_refused(tmp_path: Path, run: _Captured, jsonl_bytes: bytes, jsonl_path: Path) -> None:
    """Missing child, bad sha256, truncated line, blank interior line, trailing docs, symlink and size cap."""
    faulted = LocalRecordStore(tmp_path / "faulted-jsonl")
    root, envelope, child = run.documents[0], run.envelope, run.child
    no_traj_line = json.dumps(run_record(trajectories={"status": "unproduced"})).encode("utf-8")
    root_line = json.dumps(root, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    missing_child_root = _document("run-1", "run-1", subtrajectories=({
        "trajectory_id": "run-1:child", "phase": "review",
        "invocations": [{
            "trajectory_id": "run-1:child", "invocation_id": "child-1", "step_ids": [1], "phase": "review",
        }],
    },))
    missing_child_root_line = json.dumps(
        missing_child_root, sort_keys=True, separators=(",", ":"), ensure_ascii=False,
    ).encode("utf-8")
    bad_child_line = json.dumps(child | {"sha256": "0" * 64}).encode("utf-8")
    line1 = json.dumps(envelope, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    for idx, bad_bytes in enumerate((
        line1 + b"\n" + missing_child_root_line + b"\n",
        line1 + b"\n" + root_line + b"\n" + bad_child_line + b"\n",
        jsonl_bytes[:-1],
        jsonl_bytes.replace(b"\n", b"\n\n", 1),
        no_traj_line + b"\n" + root_line + b"\n",
    )):
        bad_path = tmp_path / f"bad-{idx}.jsonl"
        bad_path.write_bytes(bad_bytes)
        for source in (bad_bytes, bad_path):
            with pytest.raises(StoreError, match="invalid_or_unknown_record_schema"):
                faulted.commit_run(source)
    symlink_path = tmp_path / "link-record.jsonl"
    symlink_path.symlink_to(jsonl_path)
    with pytest.raises(StoreError, match="unsafe_storage_path"):
        faulted.commit_run(symlink_path)
    short_jsonl = LocalRecordStore(tmp_path / "short-jsonl", max_record_bytes=len(jsonl_bytes) - 1)
    for source in (jsonl_bytes, jsonl_path):
        with pytest.raises(StoreError, match="record_too_large"):
            short_jsonl.commit_run(source)
    assert not short_jsonl.root.exists()


def _assert_materialized_round_trip(tmp_path: Path, jsonl_path: Path) -> None:
    """materialize_run_directory round-trips into evidence.jsonl + forks/*.jsonl safely."""
    no_traj_line = json.dumps(run_record(trajectories={"status": "unproduced"})).encode("utf-8")
    mat_root = tmp_path.resolve() / "mat"
    mat_root.mkdir()
    unpacked = mat_root / "unpacked"
    assert materialize_run_directory(jsonl_path, unpacked) == unpacked
    assert stat.S_IMODE(unpacked.stat().st_mode) == 0o700
    assert stat.S_IMODE(run_document_path(unpacked).stat().st_mode) == 0o600
    fork_files = list(siblings_directory(unpacked).glob("*.jsonl"))
    assert len(fork_files) == 1
    assert stat.S_IMODE(fork_files[0].stat().st_mode) == 0o600
    report = verify_run_evidence(unpacked)
    assert report["complete"]
    assert [doc["trajectory_id"] for doc in report["documents"]] == ["run-1", "run-1:child"]
    with pytest.raises(ValueError, match="materialization destination is not empty"):
        materialize_run_directory(jsonl_path, unpacked)
    file_dest = mat_root / "file-dest"
    file_dest.write_text("occupied")
    with pytest.raises(ValueError, match="materialization destination is not empty"):
        materialize_run_directory(jsonl_path, file_dest)
    symlink_dest = mat_root / "symlink-dest"
    symlink_dest.symlink_to(mat_root / "nonexistent", target_is_directory=True)
    with pytest.raises(StoreError, match="unsafe_storage_path"):
        materialize_run_directory(jsonl_path, symlink_dest)
    with pytest.raises(ValueError, match="run record has no trajectory documents"):
        materialize_run_directory(no_traj_line + b"\n", mat_root / "no-docs")


def test_run_sections_require_complete_semantic_payload_and_bound_membership(tmp_path: Path) -> None:
    run = _captured_run()
    _assert_streamed_commits(tmp_path, run)
    jsonl_bytes, jsonl_path = _assert_serialized_inputs(tmp_path, run)
    _assert_malformed_jsonl_refused(tmp_path, run, jsonl_bytes, jsonl_path)
    _assert_materialized_round_trip(tmp_path, jsonl_path)


async def test_commit_run_preserves_request_contexts_and_step_redaction_flags(tmp_path: Path) -> None:
    """LocalRecordStore _TrajectoryChecks admits and preserves request_contexts and step redaction flags."""
    recorder = make_recorder(tmp_path / "rec", session_id="run-ctx")
    async with recorder:
        async with recorder.invocation(phase=DaydreamPhase.REVIEW) as root_inv:
            root_inv.observe(RequestEvent(
                prompt="root",
                system_prompt="root prompt TOKEN=sk-store-root-secret",
                tools=[{"name": "read", "description": "Read", "parameters": {"type": "object"}}],
                controls=RequestControls(backend="pi", read_only=True),
            ))
            observe_text_and_result(root_inv, "root step OPENAI_API_KEY=sk-store-step-secret")
        async with fork_scope(recorder, "child") as child, child.invocation(phase=DaydreamPhase.FIX) as child_inv:
            child_inv.observe(RequestEvent(
                prompt="child",
                system_prompt="child prompt",
                tools=[{"name": "find", "description": "Bearer sk-store-tool-secret",
                        "parameters": {"type": "object"}}],
                controls=RequestControls(backend="pi", read_only=True),
            ))
            child_inv.observe(TextEvent("child step clean"))
            child_inv.observe(ResultEvent(structured_output=None, continuation=None))

    documents = [
        portable_evidence_document(recorder.path.read_bytes(), trajectory_id="run-ctx", session_id="run-ctx"),
        portable_evidence_document(child.path.read_bytes(), trajectory_id=child.trajectory_id, session_id="run-ctx"),
    ]
    envelope = run_record("run-ctx", trajectories={"status": "available", "value": {
        "root_trajectory_id": "run-ctx", "status": "complete", "cutoff_at": "2026-10-04T12:01:00Z",
    }})
    store = LocalRecordStore(tmp_path / "store")
    assert store.commit_run(envelope, iter(documents)).committed

    stored = store.read_records()["runs"][0]
    root_doc, child_doc = stored["trajectories"]["value"]["documents"]
    assert "sk-store-" not in json.dumps(stored)
    root_view: dict[str, Any] = evidence_document_view(root_doc)
    child_view: dict[str, Any] = evidence_document_view(child_doc)

    assert len(root_view["extra"]["request_contexts"]) == 1
    root_req = root_view["extra"]["subtrajectories"][0]["requests"][0]
    assert root_req["context_sha256"] in root_view["extra"]["request_contexts"]
    assert root_view["steps"][0]["extra"]["redacted"] is True
    assert root_view["steps"][0]["extra"]["redacted_surfaces"] == ["message"]

    assert len(child_view["extra"]["request_contexts"]) == 1
    child_req = child_view["extra"]["subtrajectories"][0]["requests"][0]
    assert child_req["context_sha256"] in child_view["extra"]["request_contexts"]
    assert "redacted" not in child_view["steps"][0]["extra"]


def _sample_immutable_input() -> dict[str, Any]:
    """Build a realistic ~10.6 KiB immutable_input payload matching hosted PR captures."""
    sha, digest = "a" * 40, "b" * 64
    return {
        "schema_version": 1,
        "provenance": {
            "repository": "octo/large-service", "pr_number": 2079,
            "head_sha": sha, "requested_base_sha": sha, "comparison_base_sha": sha,
            "title": "Refactor distributed trajectory capture and multi-fork persistence",
            "body": "Detailed PR description section covering rollout, edge cases, and migration.\n" * 120,
            "context": "Captured operator context block.\n" * 60,
        },
        "materialization": {
            "kind": "exact", "head_sha": sha, "requested_base_sha": sha, "comparison_base_sha": sha,
            "head_tree_sha": sha, "comparison_tree_sha": sha, "review_diff_key": digest, "bundle_sha256": digest,
        },
    }


def _emit_fork_turns(inv: AttemptAccumulator, fork_index: int, turns: int) -> None:
    """Record realistic multi-turn reasoning, text and tool calls with per-turn and total usage."""
    for turn in range(turns):
        args: dict[str, Any] = {"path": f"src/module_{fork_index}.py",
                                "snippet": "def check(x):\n    return x + 1\n" * 25}
        call_id = f"call-{fork_index}-{turn}"
        inv.observe(ThinkingEvent(text=f"Analyzing fork {fork_index} turn {turn}: " + "checking invariants; " * 45))
        inv.observe(TextEvent(text=f"Summary for fork {fork_index} turn {turn}: " + "verified path bounds; " * 20))
        inv.observe(ToolStartEvent(id=call_id, name="read", input=args))
        inv.observe(ToolResultEvent(id=call_id, output="file contents ok", is_error=False))
        inv.observe(UsageEvent("turn", TokenUsage(100, 40, 10), cost_usd=0.01, model_name="glm-5",
                               message_id=f"m-{fork_index}-{turn}"))
        inv.observe(TurnEndEvent())
    inv.observe(UsageEvent("total", TokenUsage(100 * turns, 40 * turns, 10 * turns), cost_usd=0.01 * turns))


def _legacy_pre_dedup_documents(
    tmp_path: Path, views: list[dict[str, Any]], immutable: dict[str, Any],
) -> list[dict[str, Any]]:
    """Materialize the pre-#2079 document set, where every fork repeated the immutable input."""
    legacy_views: list[dict[str, Any]] = copy.deepcopy(views)
    assert legacy_views[0].get("parent_trajectory_id") is None
    for cloned in legacy_views[1:]:
        cloned["extra"]["immutable_input"] = immutable
    docs: list[dict[str, Any]] = []
    for idx, cloned in enumerate(legacy_views):
        ref = write_evidence(tmp_path / f"legacy-{idx}.jsonl", cloned, parent=cloned.get("parent_trajectory_id"))
        docs.append(portable_evidence_document(
            ref.read_bytes(), trajectory_id=cloned["trajectory_id"], session_id=cloned["session_id"],
        ))
    return docs


async def _record_forks(tmp_path: Path, run_id: str, immutable: dict[str, Any]) -> list[bytes]:
    """Record six review forks (one with a nested challenge) and return each document's raw bytes."""
    run_dir = tmp_path / "runs" / run_id
    recorder = make_recorder(
        tmp_path / "repo", path=run_document_path(run_dir), session_id=run_id,
        artifact_run_dir=run_dir, identity={"immutable_input": immutable},
    )
    fork_names = [f"batch-{i}" for i in range(6)]
    async with recorder, dispatch_scope(recorder, phase=DaydreamPhase.REVIEW, descriptors=fork_names) as dispatch:
        for idx, name in enumerate(fork_names):
            async with fork_scope(recorder, name, dispatch) as child:
                async with child.invocation(phase=DaydreamPhase.REVIEW) as inv:
                    inv.record_host_dispatch({"attempt": 1, "system_utf8_bytes": 512})
                    if idx == 0:
                        inv.record_retry("rate_limit")
                    _emit_fork_turns(inv, idx, turns=3)
                if idx == 0:
                    async with (fork_scope(child, "nested-challenge") as nested,
                                nested.invocation(phase=DaydreamPhase.CHALLENGE) as ninv):
                        _emit_fork_turns(ninv, 99, turns=2)

    doc_paths = [run_document_path(run_dir), *sorted(siblings_directory(run_dir).glob("*.jsonl"))]
    return [path.read_bytes() for path in doc_paths]


def _assert_fork_views(dedup_views: list[dict[str, Any]], immutable: dict[str, Any]) -> None:
    expected_imm_ref = {
        "ref": "root",
        "envelope_sha256": hashlib.sha256(canonical_json(immutable).encode("utf-8")).hexdigest(),
        "schema_version": 1,
    }
    root_view = dedup_views[0]
    fork_views = dedup_views[1:]
    assert root_view["extra"]["immutable_input"] == immutable
    assert len(fork_views) == 7
    for fv in fork_views:
        assert fv["extra"]["immutable_input"] == expected_imm_ref
        assert len([s for s in fv["extra"]["subtrajectories"] if "invocation_id" in s]) == 1

    root_fork_wrappers = [s for s in root_view["extra"]["subtrajectories"] if "invocation_id" not in s]
    assert len(root_fork_wrappers) == 6
    assert all(wrapper["invocations"] for wrapper in root_fork_wrappers)
    assert any(
        inv.get("retry_failure_class") == "rate_limit" and inv.get("host_dispatch") == {"attempt": 1,
                                                                                        "system_utf8_bytes": 512}
        for wrapper in root_fork_wrappers for inv in wrapper["invocations"]
    )



def _v46_envelope(run_id: str, traj_value: dict[str, Any]) -> dict[str, Any]:
    """A deduplicated v0.46 shard carrying candidate claims, confidence and risk."""
    return run_record(
        run_id,
        trajectories={"status": "available", "value": traj_value},
        findings={
            "status": "available",
            "value": {
                "items": [],
                "terminal_coverage": None,
                "candidate_claims": [
                    {
                        "uid": f"{run_id}:claim:1", "item_uid": f"{run_id}:item:1", "id": 1, "revision": 1,
                        "source_uids": [], "title": "Rejected candidate", "file": "a.py", "line": 1,
                        "severity": "medium", "claim": "c", "trigger": "t", "consequence": "q", "grounds": "g",
                        "evidence_refs": [], "disposition": "rejected", "survived": False, "subsumed_by": [],
                        "work_id": "work:1", "revised_by": "work:1", "trajectory_id": run_id,
                        "invocation_id": f"{run_id}:invocation:1", "revised_trajectory_id": run_id,
                        "revised_invocation_id": f"{run_id}:invocation:1", "challenge_verdicts": [],
                    },
                ],
                "confidence": {"score": 5, "rationale": "Complete review with no findings.",
                               "scorer": {"id": "system1", "version": 1, "model": "m"}, "unscored": None},
                "risk": {
                    "level": "low", "rationale": "Low risk.",
                    "scorer": {"id": "system1", "version": 1, "model": "m"}, "unrated": None,
                },
            },
        },
    )


async def test_multi_fork_dedup_reduces_shard_size_and_preserves_legacy_compatibility(tmp_path: Path) -> None:
    """Issue #2079: forks reference the root's immutable input, shrinking shards while legacy shards stay valid."""
    immutable = _sample_immutable_input()
    run_id = "run-dedup-2079"
    raws = await _record_forks(tmp_path, run_id, immutable)
    dedup_views: list[dict[str, Any]] = [read_document_view(raw) for raw in raws]
    dedup_docs = [
        portable_evidence_document(raw, trajectory_id=view["trajectory_id"], session_id=run_id)
        for raw, view in zip(raws, dedup_views, strict=True)
    ]
    _assert_fork_views(dedup_views, immutable)
    root_view = dedup_views[0]
    traj_value = {"root_trajectory_id": run_id, "status": "complete", "cutoff_at": "2026-10-04T12:01:00Z"}
    envelope = run_record(run_id, trajectories={"status": "available", "value": traj_value})
    dedup_record_path = tmp_path / "dedup.run.jsonl"
    write_run_record_stream(dedup_record_path, envelope, dedup_docs)
    legacy_docs = _legacy_pre_dedup_documents(tmp_path / "legacy-raw", dedup_views, immutable)
    legacy_record_path = tmp_path / "legacy.run.jsonl"
    write_run_record_stream(legacy_record_path, envelope, legacy_docs)

    dedup_bytes = dedup_record_path.stat().st_size
    legacy_bytes = legacy_record_path.stat().st_size
    reduction = (legacy_bytes - dedup_bytes) / legacy_bytes
    assert reduction >= 0.20, f"expected >=20% reduction, got {reduction:.1%} ({dedup_bytes} vs {legacy_bytes})"

    # Both new deduplicated (including v0.46 candidate_claims/confidence/risk) and legacy v0.44/v0.45 shards
    # pass store, parse_run (both orders), and ATIF v1.7 export.
    v46_envelope = _v46_envelope(run_id, traj_value)
    v46_record_path = tmp_path / "v46.run.jsonl"
    write_run_record_stream(v46_record_path, v46_envelope, dedup_docs)
    for label, record_path, docs in (("dedup", dedup_record_path, dedup_docs),
                                     ("v46", v46_record_path, dedup_docs),
                                     ("legacy", legacy_record_path, legacy_docs)):
        store = LocalRecordStore(tmp_path / f"store-{label}")
        assert store.commit_run(record_path).committed
        stored_run = store.read_records()["runs"][0]
        assert len(stored_run["trajectories"]["value"]["documents"]) == 8
        assert evidence_document_view(stored_run["trajectories"]["value"]["documents"][0])["trajectory_id"] == run_id
        # Order-independence: fork-first document order validates identically to root-first.
        reversed_record = run_record(run_id, trajectories={
            "status": "available", "value": {**traj_value, "documents": list(reversed(docs))},
        })
        assert parse_run(reversed_record)["run_id"] == run_id
        exported = export_path(record_path)
        assert len(exported.subagents) == 7
        assert all(TrajectoryValidator().validate(trajectory) for trajectory in (exported.root,
                                                                                   *exported.subagents.values()))

    # Conflicting fork wrapper fields are still rejected across both new and legacy shards.
    bad_root = copy.deepcopy(root_view)
    bad_root["extra"]["subtrajectories"][0]["invocations"][0]["phase"] = "fix"
    bad_root_ref = write_evidence(tmp_path / "bad-root.jsonl", bad_root)
    bad_docs = [
        portable_evidence_document(bad_root_ref.read_bytes(), trajectory_id=run_id, session_id=run_id),
        *dedup_docs[1:],
    ]
    with pytest.raises(ValueError, match="invalid RunRecord"):
        parse_run(run_record(run_id, trajectories={
            "status": "available", "value": {**traj_value, "documents": bad_docs},
        }))


def test_invalid_reply_captures_never_enter_the_store(tmp_path: Path) -> None:
    store = LocalRecordStore(tmp_path / "records")
    store.commit_run(run_record())
    evidence = [{"reply_id": 123, "body_sha256": "a" * 64}]
    for fault in ("captured_hash", "source_id", "duplicate", "absent_text", "wrong_scheme", "run_target"):
        capture = {
            "status": "available",
            "source_reply_id": "123",
            "body_sha256": "a" * 64,
            "text": "Applied.",
            "captured_sha256": hashlib.sha256(b"Applied.").hexdigest(),
        }
        record = observation(
            semantic_evidence=evidence,
            evidence_digest=reply_evidence_digest(evidence),
            evidence_digest_scheme="reply-evidence-v1",
            reply_captures=[capture],
        )
        if fault == "captured_hash":
            capture["captured_sha256"] = "c" * 64
        elif fault == "source_id":
            capture["source_reply_id"] = "124"
        elif fault == "duplicate":
            record["reply_captures"].append(dict(capture))
        elif fault == "absent_text":
            capture["status"] = "unavailable"
        elif fault == "wrong_scheme":
            del record["evidence_digest_scheme"]
            record["evidence_digest"] = semantic_evidence_digest(evidence)
        else:
            record.update(item_uid=None, payload={"type": "run-label", "label": "accepted"})
        with pytest.raises(StoreError, match="invalid_or_unknown_record_schema"):
            store.append_observation(record)
        assert store.read_records()["observations"] == (), fault
