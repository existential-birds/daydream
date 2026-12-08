"""Real JSONL queue, atomic publication and pinned download via an offline HF boundary."""

from __future__ import annotations

import hashlib
import itertools
import json
import stat
import tracemalloc
from typing import TYPE_CHECKING, Any

import pytest
from daydream_research import dataset_hub as api
from daydream_research.hub import MANIFEST_PATH
from daydream_research.store import LocalRecordStore

from daydream.run_record.model import StoreError
from daydream.run_record.stream import CommitResult, record_name
from research_tests.harness.adjudication import effective_judgment
from research_tests.harness.dataset import observation, read_records
from research_tests.harness.dataset_hub import FakeDatasetHub
from tests.harness.dataset import run_record

if TYPE_CHECKING:
    from pathlib import Path

TEST_REPO = "test-user/private-trajectories"


def _pinned(status: api.UploadStatus) -> str:
    assert status.revision is not None
    return status.revision

SECRET = "-----BEGIN PRIVATE KEY-----\nprivate-sensitive-body\n-----END PRIVATE KEY-----"


def test_offline_queue_retry_download_and_immutable_history(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    hub = FakeDatasetHub()
    store = LocalRecordStore(tmp_path / "source")
    store.commit_run(run_record())
    store.append_observation(observation())
    publisher = api.DatasetUploader(store, TEST_REPO, backend=hub)
    hub.fail_before = True
    failure = publisher.upload()
    assert (failure.queued, failure.failed, failure.published, failure.error) == (2, 2, 0, "network_failed")
    hub.fail_before = False
    publisher = api.DatasetUploader(LocalRecordStore(store.root), TEST_REPO, backend=hub)
    (publisher.queue / "runs-staged.jsonl").write_bytes(b"stale shard copy\n")
    result = publisher.upload()
    assert (result.queued, result.published, result.failed) == (0, 2, 0)
    assert (list(publisher.queue.glob("*.jsonl")), publisher.status(), len(hub.commits)) == ([], result, 1)
    tree = hub.trees[_pinned(result)]
    manifest = json.loads(tree[MANIFEST_PATH])
    assert (manifest["schema_version"], manifest["record_schemas"]) == (
        "daydream.hub.v3", {"runs": ["daydream.run.v6"], "observations": ["daydream.observation.v4"]})
    for kind, (shard,) in manifest["shards"].items():
        data = tree[shard["path"]]
        digest = hashlib.sha256(data).hexdigest()
        assert (shard["path"], shard["sha256"], shard["count"], shard["bytes"]) == (
            f"{kind}/{digest}.jsonl", digest, 1, len(data))
    downloaded = api.download_snapshot(TEST_REPO, _pinned(result), tmp_path / "download", backend=hub)
    before, source = read_records(downloaded), read_records(store)
    assert (before.runs, before.observations) == (source.runs, source.observations)
    assert effective_judgment(before, "run-1", "item:1")["disposition"] == "accepted"
    assert stat.S_IMODE(downloaded.root.stat().st_mode) == 0o700
    store.append_observation(observation("later", observed_at="2026-10-04T14:00:00Z"))
    store.commit_run(run_record("leaked", provenance={"key": SECRET}))
    hub.reads.clear()
    with monkeypatch.context() as earlier_scanner:  # a published record that today's scanner flags
        earlier_scanner.setattr(api, "_scan", lambda _record: None)
        later = publisher.upload()
    assert (later.published, len(hub.commits)) == (4, 2)
    again = publisher.upload()
    assert (again.revision, again.error, again.published, len(hub.commits)) == (later.revision, None, 4, 2)
    assert set(hub.reads) == {MANIFEST_PATH}
    leaked = api.download_snapshot(TEST_REPO, _pinned(later), tmp_path / "leaked", backend=hub)
    assert len(read_records(leaked).runs) == 2
    old = api.download_snapshot(TEST_REPO, _pinned(result), tmp_path / "old", backend=hub)
    assert read_records(old).observations == before.observations


def _faulty_store(root: Path, fault: str) -> tuple[LocalRecordStore, Path]:
    """A store with a kept run, a faulted ``run-1`` and an observation targeting it."""
    store = LocalRecordStore(root / "records")
    store.commit_run(run_record("kept"))
    store.commit_run(run_record(provenance={"nested": SECRET} if fault == "secret" else
                                {"pad": "x" * 4096} if fault == "oversized" else {}))
    store.append_observation(observation())
    shard = store.root / "runs" / record_name("run-1")
    if fault == "partial":
        shard.write_bytes(shard.read_bytes()[:-1])
    elif fault == "missing":
        shard.unlink()
    elif fault == "path":
        target = root / "outside"
        target.write_bytes(shard.read_bytes())
        shard.unlink()
        shard.symlink_to(target)
    elif fault == "unknown":
        (store.root / "runs" / "notes.txt").write_text("not a record\n")
    return store, shard


@pytest.mark.parametrize(("fault", "expected"), [
    ("oversized", "record_exceeds_shard_limit"), ("secret", "blocking_secret_findings"),
    ("partial", "malformed_or_interrupted_record"), ("missing", None),
])
def test_rejected_records_are_skipped_with_safe_errors(tmp_path: Path, fault: str, expected: str | None) -> None:
    """A refused or missing record and the observation that targets it stay local; other records still publish."""
    hub = FakeDatasetHub()
    store, shard = _faulty_store(tmp_path, fault)
    publisher = api.DatasetUploader(store, TEST_REPO, backend=hub, max_shard_bytes=2048)
    result = publisher.upload()
    assert shard.exists() != (fault == "missing")
    assert "private-sensitive-body" not in str(result)
    run = hashlib.sha256(b"run-1").hexdigest()
    refused = () if expected is None else (api.SkippedRecord("runs", run, expected),)
    assert (result.queued, result.published, result.failed, result.error) == (
        1 + len(refused), 1, 1 + len(refused), None)
    assert result.skipped == (api.SkippedRecord(
        "observations", hashlib.sha256(b"judgment-1").hexdigest(), "unknown_run_reference"), *refused)
    manifest = json.loads(hub.trees[hub.revision][MANIFEST_PATH])
    assert [record["identity"] for kind in ("runs", "observations") for shard_entry in manifest["shards"][kind]
            for record in shard_entry["records"]] == ["kept"]
    assert publisher.upload().skipped == result.skipped
    assert len(hub.commits) == 1


@pytest.mark.parametrize(("fault", "expected"), [("path", "unsafe_storage_path"), ("unknown", "unknown_shard")])
def test_unsafe_store_entries_abort_publication(tmp_path: Path, fault: str, expected: str) -> None:
    hub = FakeDatasetHub()
    store, _shard = _faulty_store(tmp_path, fault)
    result = api.DatasetUploader(store, TEST_REPO, backend=hub, max_shard_bytes=2048).upload()
    assert (result.error, result.published, hub.commits) == (expected, 0, [])


def test_bounded_publication_keeps_whole_records_and_never_resends_published_identities(
    tmp_path: Path,
) -> None:
    """Shards and commits stay within their limits, memory stays flat as stored history grows,
    and neither a different local copy of a published identity nor an observation of it is sent."""
    between = [LocalRecordStore(tmp_path / "between")]
    between[0].commit_run(run_record("between"))

    class RivalBetweenCommits(FakeDatasetHub):
        def private_revision(self, repo_id: str) -> str:
            if len(self.commits) == 1 and between:
                api.DatasetUploader(between.pop(), TEST_REPO, backend=self).upload()
            return super().private_revision(repo_id)

    hub = RivalBetweenCommits()
    store = LocalRecordStore(tmp_path / "records")
    for i in range(5):
        store.commit_run(run_record(f"run-{i}"))
    store.append_observation(observation())
    bound = 2 * max(path.stat().st_size for path in (store.root / "runs").iterdir())
    empty = hub.revision
    result = api.DatasetUploader(store, TEST_REPO, backend=hub, max_shard_records=2, max_shard_bytes=bound,
                                 max_commit_bytes=bound).upload()
    manifest = json.loads(hub.trees[_pinned(result)][MANIFEST_PATH])
    assert sorted(shard["count"] for shard in manifest["shards"]["runs"]) == [1, 1, 2, 2]
    assert result.published == 6
    assert len(hub.commits) == 4
    for parent, child in itertools.pairwise([empty, *hub.commits]):
        added = set(hub.trees[child]) - set(hub.trees[parent]) - {MANIFEST_PATH}
        assert 0 < sum(len(hub.trees[child][path]) for path in added) <= bound
    rival = LocalRecordStore(tmp_path / "rival")
    rival.commit_run(run_record("run-0", outcome="failed"))
    rival.append_observation(observation("rival-judgment", run_id="run-0"))
    conflicting = api.DatasetUploader(rival, TEST_REPO, backend=hub).upload()
    assert (conflicting.published, conflicting.queued, len(hub.commits)) == (1, 1, 4)
    assert conflicting.skipped == (api.SkippedRecord(
        "observations", hashlib.sha256(b"rival-judgment").hexdigest(), "run_differs_from_published"),)

    def publication_peak(history: int) -> int:
        stored = LocalRecordStore(tmp_path / f"history-{history}")
        remote = FakeDatasetHub()
        for i in range(history):
            stored.commit_run(run_record(f"stored-{i}", provenance={"pad": "x" * 32768}))
        api.DatasetUploader(stored, TEST_REPO, backend=remote, max_shard_records=1).upload()
        stored.commit_run(run_record("new", provenance={"pad": "x" * 32768}))
        tracemalloc.start()
        try:
            assert api.DatasetUploader(stored, TEST_REPO, backend=remote).upload().published == history + 1
            return tracemalloc.get_traced_memory()[1]
        finally:
            tracemalloc.stop()

    few = publication_peak(2)  # first, so one-time warm-up cannot inflate the larger history
    assert publication_peak(8) - few < 32768


def _published_pin(
    root: Path, *, orphan: bool = False
) -> tuple[FakeDatasetHub, dict[str, bytes], dict[str, Any], dict[str, Any]]:
    """Publish one run (and an observation when ``orphan``); return the hub, its tree, manifest and run shard."""
    hub = FakeDatasetHub()
    store = LocalRecordStore(root / "records")
    store.commit_run(run_record())
    if orphan:
        store.append_observation(observation())
    result = api.DatasetUploader(store, TEST_REPO, backend=hub).upload()
    tree = dict(hub.trees[_pinned(result)])
    manifest = json.loads(tree[MANIFEST_PATH])
    return hub, tree, manifest, manifest["shards"]["runs"][0]


def _assert_download_refused(
    root: Path, hub: FakeDatasetHub, tree: dict[str, bytes], manifest: dict[str, Any], code: str, *,
    drop: str | None = None,
) -> None:
    tree[MANIFEST_PATH] = json.dumps(manifest).encode()
    revision = hub.commit(TEST_REPO, tree, hub.revision)
    if drop is not None:
        hub.trees[revision].pop(drop)
    with pytest.raises(StoreError, match=code):
        api.download_snapshot(TEST_REPO, revision, root / "download", backend=hub)
    assert not (root / "download" / "runs").exists()


@pytest.mark.parametrize("fault", ["duplicate", "count", "schemas", "orphan"])
def test_corrupt_pinned_manifests_never_expose_records(tmp_path: Path, fault: str) -> None:
    hub, tree, manifest, shard = _published_pin(tmp_path, orphan=fault == "orphan")
    if fault == "duplicate":
        manifest["shards"]["runs"].append(shard)
    shard["count"] += fault == "count"
    if fault == "schemas":
        manifest["record_schemas"]["runs"] = ["daydream.run.v9"]
    if fault == "orphan":
        manifest["shards"]["runs"] = []
    code = "unknown_run_reference" if fault == "orphan" else "invalid_or_unknown_manifest"
    _assert_download_refused(tmp_path, hub, tree, manifest, code)


_SHARD_REWRITES = {
    "partial": lambda data: data[:-1],
    "record": lambda data: data.replace(b'"success"', b'"failed"'),
    "version": lambda data: data.replace(b"daydream.run.v6", b"daydream.run.v9"),
}


@pytest.mark.parametrize(("fault", "code"), [
    ("digest", "shard_digest_mismatch"), ("missing", "missing_shard"), ("partial", "malformed_or_interrupted_shard"),
    ("record", "shard_record_identity_mismatch"), ("version", "invalid_or_unknown_record_schema"),
])
def test_corrupt_pinned_shards_never_expose_records(tmp_path: Path, fault: str, code: str) -> None:
    hub, tree, manifest, shard = _published_pin(tmp_path)
    if fault == "digest":
        tree[shard["path"]] += b"broken\n"
    if fault in _SHARD_REWRITES:
        data = _SHARD_REWRITES[fault](tree.pop(shard["path"]))
        shard.update(sha256=hashlib.sha256(data).hexdigest(), bytes=len(data))
        shard["path"] = "runs/" + shard["sha256"] + ".jsonl"
        tree[shard["path"]] = data
    _assert_download_refused(tmp_path, hub, tree, manifest, code, drop=shard["path"] if fault == "missing" else None)


def test_interruption_after_remote_commit_recovers_from_content_identity(tmp_path: Path) -> None:
    class InterruptedHub(FakeDatasetHub):
        interrupt = True

        def read_file(self, repo_id: str, path: str, revision: str) -> bytes | None:
            if self.commits and self.interrupt:
                self.interrupt = False
                return None  # the committed manifest cannot be read back
            return super().read_file(repo_id, path, revision)

    hub = InterruptedHub()
    store = LocalRecordStore(tmp_path / "records")
    store.commit_run(run_record())
    assert api.DatasetUploader(store, TEST_REPO, backend=hub).upload().error == "publication_not_confirmed"
    restarted = api.DatasetUploader(LocalRecordStore(store.root), TEST_REPO, backend=hub)
    assert restarted.status().queued == 1
    assert restarted.status().published == 0
    assert restarted.upload().published == 1
    assert len(hub.commits) == 1
    published = store.root / "runs" / record_name("run-1")
    published.write_bytes(published.read_bytes().replace(b"daydream.run.v6", b"daydream.run.v9"))
    store.commit_run(run_record("after"))
    after = restarted.upload()
    assert (after.published, after.error, after.skipped, len(hub.commits)) == (2, None, (), 2)


def test_download_refuses_unrelated_destination_data(tmp_path: Path) -> None:
    hub = FakeDatasetHub()
    source, destination = LocalRecordStore(tmp_path / "source"), LocalRecordStore(tmp_path / "destination")
    source.commit_run(run_record())
    destination.commit_run(run_record("unrelated"))
    result = api.DatasetUploader(source, TEST_REPO, backend=hub).upload()
    with pytest.raises(StoreError, match="download_destination_conflict"):
        api.download_snapshot(TEST_REPO, _pinned(result), destination.root, backend=hub)
    assert [record["run_id"] for record in read_records(destination).runs] == ["unrelated"]


def test_download_rejects_concurrent_destination_capture_before_pinning_source(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    source = LocalRecordStore(tmp_path / "source")
    source.commit_run(run_record("pinned"))
    hub = FakeDatasetHub()
    result = api.DatasetUploader(source, TEST_REPO, backend=hub).upload()
    destination = tmp_path / "download"
    original = LocalRecordStore.commit_run

    def capture_during_install(store: LocalRecordStore, record: dict[str, Any]) -> CommitResult:
        committed = original(store, record)
        if store.root == destination.absolute():
            original(store, run_record("concurrent-unrelated"))
        return committed

    monkeypatch.setattr(LocalRecordStore, "commit_run", capture_during_install)
    with pytest.raises(StoreError, match="download_destination_conflict"):
        api.download_snapshot(TEST_REPO, _pinned(result), destination, backend=hub)
    assert not (destination / "source.json").exists()


def test_supported_publication_refuses_historical_manifests_without_rewriting_history(
    tmp_path: Path,
) -> None:
    version = "daydream.hub.v2"
    hub = FakeDatasetHub()
    store = LocalRecordStore(tmp_path / "records")
    store.commit_run(run_record())
    publisher = api.DatasetUploader(store, TEST_REPO, backend=hub)
    published = publisher.upload()
    previous = json.loads(hub.trees[_pinned(published)][MANIFEST_PATH])
    previous["schema_version"] = version
    old_pin = hub.commit(TEST_REPO, {MANIFEST_PATH: json.dumps(previous).encode()}, hub.revision)
    before = dict(hub.trees[old_pin])
    with pytest.raises(StoreError):
        api.download_snapshot(TEST_REPO, old_pin, tmp_path / "old", backend=hub)
    store.append_observation(observation())
    result = publisher.upload()
    assert result.failed > 0
    assert hub.revision == old_pin
    assert hub.trees[old_pin] == before
