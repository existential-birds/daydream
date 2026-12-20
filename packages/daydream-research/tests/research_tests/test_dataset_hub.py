
import fcntl
import hashlib
import itertools
import json
import stat
import sys
import tracemalloc
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any

import httpx2
import pytest
from daydream_research import dataset_hub as api, hub as boundary
from daydream_research.hub import MANIFEST_PATH, HfDatasetHub, HubConflict, HubError
from daydream_research.store import LocalRecordStore
from huggingface_hub import errors
from huggingface_hub.errors import HfHubHTTPError, RemoteEntryNotFoundError

from daydream.run_record.model import StoreError
from daydream.run_record.stream import CommitResult, record_name
from research_tests.harness import FakeDatasetHub, cli_main, effective_judgment, observation, read_records
from tests.harness.dataset import run_record

if TYPE_CHECKING:
    from collections.abc import Callable, Mapping
    from pathlib import Path


def test_dataset_commands_require_operator_destination_before_any_side_effect(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str],) -> None:
    monkeypatch.setenv("DAYDREAM_TRAJECTORY_HUB_REPO", "")
    monkeypatch.setenv("HF_TOKEN", "hf_offline_fixture_token")
    monkeypatch.setattr("daydream_research.dataset_hub.HfDatasetHub",
        lambda: pytest.fail("Unconfigured dataset commands must not contact HF"))
    destination = tmp_path / "records"
    assert cli_main(["dataset", "download", "--revision", "a" * 40, "--output", str(destination)]) == 2
    assert "--trajectory-hub-repo" in capsys.readouterr().err
    assert not destination.exists()
def test_dataset_download_rejects_moving_revision_before_network(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str],) -> None:
    monkeypatch.delenv("HF_TOKEN", raising=False)
    monkeypatch.setenv("DAYDREAM_TRAJECTORY_HUB_REPO", "test-user/private-trajectories")
    destination = tmp_path / "download"
    monkeypatch.setattr("daydream_research.dataset_hub.HfDatasetHub",
        lambda: pytest.fail("Moving revisions must be refused before constructing a Hub client"))
    assert cli_main(["dataset", "download", "--revision", "main", "--output", str(destination)]) == 1
    output = capsys.readouterr()
    assert "revision" in (output.out + output.err).lower()
    assert not destination.exists()
def test_cli_rival_manifest_commit_preserves_both_record_sets(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], dataset_hub: FakeDatasetHub,
    ) -> None:
    hub = dataset_hub
    monkeypatch.setenv("DAYDREAM_TRAJECTORY_HUB_REPO", "test-user/private-trajectories")
    first, rival = LocalRecordStore(tmp_path / "first"), LocalRecordStore(tmp_path / "rival")
    first.commit_run(run_record("first"))
    rival.commit_run(run_record("rival"))
    first.append_observation(observation("first-judgment", run_id="first"))
    rival.append_observation(observation("rival-judgment", run_id="rival"))
    first.commit_run(run_record("refused", provenance={
        "key": "-----BEGIN PRIVATE KEY-----\nprivate-sensitive-body\n-----END PRIVATE KEY-----"}))
    blocked: list[bool] = []
    read_record = LocalRecordStore.read_record
    def commit_while_publish_reads(store: LocalRecordStore, kind: str, name: str) -> tuple[bytes, dict[str, Any]]:
        with (first.root / ".lock").open("rb") as lock:
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                blocked.append(True)
        if not blocked and not (first.root / "runs" / record_name("later")).exists():
            first.commit_run(run_record("later"))
        return read_record(store, kind, name)
    def publish_rival() -> None:
        assert cli_main(["dataset", "publish", "--store", str(rival.root)]) == 0
        assert json.loads(capsys.readouterr().out)["published"] == 2
    monkeypatch.setattr(LocalRecordStore, "read_record", commit_while_publish_reads)
    hub.before_commit = publish_rival
    assert cli_main(["dataset", "publish", "--store", str(first.root)]) == 1
    published = json.loads(capsys.readouterr().out)
    assert not blocked, "the publisher held the store lock while reading a record"
    assert (published["published"], published["queued"], len(hub.commits)) == (2, 1, 2)
    assert published["skipped"] == [{"error": "blocking_secret_findings",
        "identity_sha256": hashlib.sha256(b"refused").hexdigest(), "kind": "runs"}]
    destination = tmp_path / "download"
    assert cli_main(["dataset", "download", "--revision", hub.revision, "--output", str(destination)]) == 0
    assert json.loads(capsys.readouterr().out)["runs"] == 2
    downloaded = LocalRecordStore(destination).read_records()
    assert ({r["run_id"] for r in downloaded["runs"]}, {r["observation_id"] for r in downloaded["observations"]}) == (
        {"first", "rival"}, {"first-judgment", "rival-judgment"})
    for store, queued, error in ((first, 2, "records_skipped"), (rival, 0, None)):
        assert cli_main(["dataset", "status", "--store", str(store.root)]) == (1 if error else 0)
        status = json.loads(capsys.readouterr().out)
        assert (status["published"], status["queued"], status["error"]) == (2, queued, error)
    assert cli_main(["dataset", "publish", "--store", str(first.root)]) == 1
    later = json.loads(capsys.readouterr().out)
    assert (later["published"], later["skipped"], len(hub.commits)) == (3, published["skipped"], 3)
TEST_REPO = "test-user/private-trajectories"
SECRET = "-----BEGIN PRIVATE KEY-----\nprivate-sensitive-body\n-----END PRIVATE KEY-----"
def _pinned(status: api.UploadStatus) -> str:
    assert status.revision is not None
    return status.revision
def _digest(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()
def test_offline_queue_retry_download_and_immutable_history(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    hub, store = FakeDatasetHub(), LocalRecordStore(tmp_path / "source")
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
    assert all((shard["path"], shard["sha256"], shard["count"], shard["bytes"]) == (
        f"{kind}/{_digest(tree[shard['path']])}.jsonl", _digest(tree[shard['path']]), 1, len(tree[shard["path"]]))
        for kind, (shard,) in manifest["shards"].items())
    downloaded = api.download_snapshot(TEST_REPO, _pinned(result), tmp_path / "download", backend=hub)
    before, source = read_records(downloaded), read_records(store)
    assert ((before.runs, before.observations), effective_judgment(before, "run-1", "item:1")["disposition"],
        stat.S_IMODE(downloaded.root.stat().st_mode)) == ((source.runs, source.observations), "accepted", 0o700)
    store.append_observation(observation("later", observed_at="2026-10-04T14:00:00Z"))
    store.commit_run(run_record("leaked", provenance={"key": SECRET}))
    hub.reads.clear()
    with monkeypatch.context() as earlier_scanner:
        earlier_scanner.setattr(api, "_scan", lambda _record: None)
        later = publisher.upload()
    again = publisher.upload()
    assert (later.published, len(hub.commits), again.revision, again.error, again.published, set(hub.reads)) == (
        4, 2, later.revision, None, 4, {MANIFEST_PATH})
    leaked = api.download_snapshot(TEST_REPO, _pinned(later), tmp_path / "leaked", backend=hub)
    old = api.download_snapshot(TEST_REPO, _pinned(result), tmp_path / "old", backend=hub)
    assert (len(read_records(leaked).runs), read_records(old).observations) == (2, before.observations)
def _faulty_store(root: Path, fault: str) -> tuple[LocalRecordStore, Path]:
    store = LocalRecordStore(root / "records")
    store.commit_run(run_record("kept"))
    provenance = {"nested": SECRET} if fault == "secret" else {"pad": "x" * 4096} if fault == "oversized" else {}
    store.commit_run(run_record(provenance=provenance))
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
    ("partial", "malformed_or_interrupted_record"), ("missing", None)])
def test_rejected_records_are_skipped_with_safe_errors(tmp_path: Path, fault: str, expected: str | None) -> None:
    hub = FakeDatasetHub()
    store, shard = _faulty_store(tmp_path, fault)
    publisher = api.DatasetUploader(store, TEST_REPO, backend=hub, max_shard_bytes=2048)
    result = publisher.upload()
    refused = () if expected is None else (api.SkippedRecord("runs", _digest(b"run-1"), expected),)
    assert (shard.exists() != (fault == "missing"), "private-sensitive-body" not in str(result),
        (result.queued, result.published, result.failed, result.error), result.skipped) == (
        True, True, (1 + len(refused), 1, 1 + len(refused), None),
        (api.SkippedRecord("observations", _digest(b"judgment-1"), "unknown_run_reference"), *refused))
    manifest = json.loads(hub.trees[hub.revision][MANIFEST_PATH])
    assert [record["identity"] for kind in ("runs", "observations") for shard_entry in manifest["shards"][kind]
        for record in shard_entry["records"]] == ["kept"]
    assert (publisher.upload().skipped, len(hub.commits)) == (result.skipped, 1)
@pytest.mark.parametrize(("fault", "expected"), [("path", "unsafe_storage_path"), ("unknown", "unknown_shard")])
def test_unsafe_store_entries_abort_publication(tmp_path: Path, fault: str, expected: str) -> None:
    hub = FakeDatasetHub()
    store, _shard = _faulty_store(tmp_path, fault)
    result = api.DatasetUploader(store, TEST_REPO, backend=hub, max_shard_bytes=2048).upload()
    assert (result.error, result.published, hub.commits) == (expected, 0, [])
def test_bounded_publication_keeps_whole_records_and_never_resends_published_identities(tmp_path: Path) -> None:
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
    bound, empty = 2 * max(path.stat().st_size for path in (store.root / "runs").iterdir()), hub.revision
    result = api.DatasetUploader(store, TEST_REPO, backend=hub, max_shard_records=2, max_shard_bytes=bound,
        max_commit_bytes=bound).upload()
    manifest = json.loads(hub.trees[_pinned(result)][MANIFEST_PATH])
    assert (sorted(shard["count"] for shard in manifest["shards"]["runs"]), result.published, len(hub.commits)) == (
        [1, 1, 2, 2], 6, 4)
    for parent, child in itertools.pairwise([empty, *hub.commits]):
        added = set(hub.trees[child]) - set(hub.trees[parent]) - {MANIFEST_PATH}
        assert 0 < sum(len(hub.trees[child][path]) for path in added) <= bound
    rival = LocalRecordStore(tmp_path / "rival")
    rival.commit_run(run_record("run-0", outcome="failed"))
    rival.append_observation(observation("rival-judgment", run_id="run-0"))
    conflicting = api.DatasetUploader(rival, TEST_REPO, backend=hub).upload()
    assert ((conflicting.published, conflicting.queued, len(hub.commits)), conflicting.skipped) == (
        (1, 1, 4), (api.SkippedRecord("observations", _digest(b"rival-judgment"), "run_differs_from_published"),))
    def publication_peak(history: int) -> int:
        stored, remote = LocalRecordStore(tmp_path / f"history-{history}"), FakeDatasetHub()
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
    few = publication_peak(2)
    assert publication_peak(8) - few < 32768
def _published_pin(root: Path, *, orphan: bool = False) -> tuple[FakeDatasetHub, dict[str, bytes], dict[str, Any]]:
    hub, store = FakeDatasetHub(), LocalRecordStore(root / "records")
    store.commit_run(run_record())
    if orphan:
        store.append_observation(observation())
    result = api.DatasetUploader(store, TEST_REPO, backend=hub).upload()
    tree = dict(hub.trees[_pinned(result)])
    return hub, tree, json.loads(tree[MANIFEST_PATH])
def _assert_download_refused(root: Path, hub: FakeDatasetHub, tree: dict[str, bytes], manifest: dict[str, Any],
    code: str, *, drop: str | None = None) -> None:
    tree[MANIFEST_PATH] = json.dumps(manifest).encode()
    revision = hub.commit(TEST_REPO, tree, hub.revision)
    if drop is not None:
        hub.trees[revision].pop(drop)
    with pytest.raises(StoreError, match=code):
        api.download_snapshot(TEST_REPO, revision, root / "download", backend=hub)
    assert not (root / "download" / "runs").exists()
@pytest.mark.parametrize("fault", ["duplicate", "count", "schemas", "orphan"])
def test_corrupt_pinned_manifests_never_expose_records(tmp_path: Path, fault: str) -> None:
    hub, tree, manifest = _published_pin(tmp_path, orphan=fault == "orphan")
    shard = manifest["shards"]["runs"][0] if fault != "orphan" else None
    if fault == "duplicate":
        manifest["shards"]["runs"].append(shard)
    if shard is not None:
        shard["count"] += fault == "count"
    if fault == "schemas":
        manifest["record_schemas"]["runs"] = ["daydream.run.v9"]
    if fault == "orphan":
        manifest["shards"]["runs"] = []
    _assert_download_refused(tmp_path, hub, tree, manifest,
        "unknown_run_reference" if fault == "orphan" else "invalid_or_unknown_manifest")
_SHARD_REWRITES = {"partial": lambda data: data[:-1], "record": lambda data: data.replace(b'"success"', b'"failed"'),
    "version": lambda data: data.replace(b"daydream.run.v6", b"daydream.run.v9")}
@pytest.mark.parametrize(("fault", "code"), [
    ("digest", "shard_digest_mismatch"), ("missing", "missing_shard"), ("partial", "malformed_or_interrupted_shard"),
    ("record", "shard_record_identity_mismatch"), ("version", "invalid_or_unknown_record_schema")])
def test_corrupt_pinned_shards_never_expose_records(tmp_path: Path, fault: str, code: str) -> None:
    hub, tree, manifest = _published_pin(tmp_path)
    shard = manifest["shards"]["runs"][0]
    if fault == "digest":
        tree[shard["path"]] += b"broken\n"
    if fault in _SHARD_REWRITES:
        data = _SHARD_REWRITES[fault](tree.pop(shard["path"]))
        shard.update(sha256=_digest(data), bytes=len(data), path=f"runs/{_digest(data)}.jsonl")
        tree[shard["path"]] = data
    _assert_download_refused(tmp_path, hub, tree, manifest, code, drop=shard["path"] if fault == "missing" else None)
def test_interruption_after_remote_commit_recovers_from_content_identity(tmp_path: Path) -> None:
    class InterruptedHub(FakeDatasetHub):
        interrupt = True
        def read_file(self, repo_id: str, path: str, revision: str) -> bytes | None:
            if self.commits and self.interrupt:
                self.interrupt = False
                return None
            return super().read_file(repo_id, path, revision)
    hub, store = InterruptedHub(), LocalRecordStore(tmp_path / "records")
    store.commit_run(run_record())
    assert api.DatasetUploader(store, TEST_REPO, backend=hub).upload().error == "publication_not_confirmed"
    restarted = api.DatasetUploader(LocalRecordStore(store.root), TEST_REPO, backend=hub)
    assert (restarted.status().queued, restarted.status().published, restarted.upload().published) == (1, 0, 1)
    published = store.root / "runs" / record_name("run-1")
    published.write_bytes(published.read_bytes().replace(b"daydream.run.v6", b"daydream.run.v9"))
    store.commit_run(run_record("after"))
    after = restarted.upload()
    assert (len(hub.commits), after.published, after.error, after.skipped) == (2, 2, None, ())
def test_download_refuses_unrelated_destination_data(tmp_path: Path) -> None:
    hub, source, destination = FakeDatasetHub(), LocalRecordStore(tmp_path / "source"), LocalRecordStore(
        tmp_path / "destination")
    source.commit_run(run_record())
    destination.commit_run(run_record("unrelated"))
    result = api.DatasetUploader(source, TEST_REPO, backend=hub).upload()
    with pytest.raises(StoreError, match="download_destination_conflict"):
        api.download_snapshot(TEST_REPO, _pinned(result), destination.root, backend=hub)
    assert [record["run_id"] for record in read_records(destination).runs] == ["unrelated"]
def test_download_rejects_concurrent_destination_capture_before_pinning_source(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,) -> None:
    source, hub = LocalRecordStore(tmp_path / "source"), FakeDatasetHub()
    source.commit_run(run_record("pinned"))
    result = api.DatasetUploader(source, TEST_REPO, backend=hub).upload()
    destination, original = tmp_path / "download", LocalRecordStore.commit_run
    def capture_during_install(store: LocalRecordStore, record: dict[str, Any]) -> CommitResult:
        committed = original(store, record)
        if store.root == destination.absolute():
            original(store, run_record("concurrent-unrelated"))
        return committed
    monkeypatch.setattr(LocalRecordStore, "commit_run", capture_during_install)
    with pytest.raises(StoreError, match="download_destination_conflict"):
        api.download_snapshot(TEST_REPO, _pinned(result), destination, backend=hub)
    assert not (destination / "source.json").exists()
def test_supported_publication_refuses_historical_manifests_without_rewriting_history(tmp_path: Path) -> None:
    hub, store = FakeDatasetHub(), LocalRecordStore(tmp_path / "records")
    store.commit_run(run_record())
    publisher = api.DatasetUploader(store, TEST_REPO, backend=hub)
    previous = json.loads(hub.trees[_pinned(publisher.upload())][MANIFEST_PATH])
    previous["schema_version"] = "daydream.hub.v2"
    old_pin = hub.commit(TEST_REPO, {MANIFEST_PATH: json.dumps(previous).encode()}, hub.revision)
    before = dict(hub.trees[old_pin])
    with pytest.raises(StoreError):
        api.download_snapshot(TEST_REPO, old_pin, tmp_path / "old", backend=hub)
    store.append_observation(observation())
    assert (publisher.upload().failed > 0, hub.revision, hub.trees[old_pin]) == (True, old_pin, before)
REPO, HEAD, NEXT = "test-user/private-trajectories", "a" * 40, "b" * 40
class FakeApi:
    def __init__(self) -> None:
        self.info = SimpleNamespace(private=True, sha=HEAD)
        self.error: Exception | None = None
        self.result = SimpleNamespace(oid=NEXT)
        self.download: Path | None = None
        self.calls: list[tuple[str, dict[str, Any]]] = []
    def _check(self, method: str, kwargs: dict[str, Any]) -> None:
        self.calls.append((method, kwargs))
        if self.error is not None:
            raise self.error
    def repo_info(self, **kwargs: object) -> SimpleNamespace:
        self._check("repo_info", kwargs)
        return self.info
    def create_commit(self, **kwargs: object) -> SimpleNamespace:
        self._check("create_commit", kwargs)
        return self.result
    def hf_hub_download(self, **kwargs: object) -> str:
        self._check("download", kwargs)
        assert self.download is not None
        return str(self.download)
def install_sdk(monkeypatch: pytest.MonkeyPatch, operation: Callable[..., object] = SimpleNamespace,
    ) -> tuple[HfDatasetHub, FakeApi]:
    api = FakeApi()
    sdk = SimpleNamespace(HfApi=lambda **_kwargs: api, CommitOperationAdd=operation)
    monkeypatch.setattr(boundary, "_load_hf", lambda: (sdk, errors))
    return boundary.HfDatasetHub(), api
def http_error(status: int, text: str = "SECRET payload failure") -> HfHubHTTPError:
    request = httpx2.Request("POST", "https://huggingface.co/api/datasets/private/commit/main")
    return HfHubHTTPError(text, response=httpx2.Response(status, request=request))
def test_private_revision_is_a_private_dataset_pin_and_bad_pins_fail_closed(monkeypatch: pytest.MonkeyPatch) -> None:
    client, api = install_sdk(monkeypatch)
    assert client.private_revision(REPO) == HEAD
    assert api.calls == [("repo_info", {"repo_id": REPO, "repo_type": "dataset", "revision": "main"})]
    for visibility in (False, 1):
        client, api = install_sdk(monkeypatch)
        api.info.private = visibility
        with pytest.raises(HubError, match=r"^public_destination$"):
            client.private_revision(REPO)
    client, api = install_sdk(monkeypatch)
    api.info.sha = "A" * 40
    with pytest.raises(HubError, match=r"^invalid_revision$"):
        client.private_revision(REPO)
    client, api = install_sdk(monkeypatch)
    with pytest.raises(HubError, match=r"^invalid_revision$"):
        client.read_file(REPO, "manifest.json", "A" * 40)
    with pytest.raises(HubError, match=r"^invalid_revision$"):
        client.commit(REPO, {"manifest.json": b"{}\n"}, "main")
def test_commit_installs_complete_bytes_in_one_guarded_dataset_commit(monkeypatch: pytest.MonkeyPatch) -> None:
    client, api = install_sdk(monkeypatch)
    files: Mapping[str, bytes] = {"runs/one.jsonl": b'{"run":1}\n', "manifest.json": b'{"count":1}\n'}
    assert client.commit(REPO, files, HEAD) == NEXT
    call = api.calls[0][1]
    assert (call["repo_id"], call["repo_type"], call["parent_commit"], call["revision"], call["create_pr"],
        call["run_as_future"], len(api.calls)) == (REPO, "dataset", HEAD, "main", False, False, 1)
    assert {op.path_in_repo: op.path_or_fileobj for op in call["operations"]} == files
    api.error = http_error(412)
    with pytest.raises(HubConflict) as conflict:
        client.commit(REPO, {"manifest.json": b"{}\n"}, HEAD)
    assert "SECRET" not in str(conflict.value)
    api.error = http_error(409)
    actions: list[Callable[[], Any]] = [
        lambda: client.private_revision(REPO), lambda: client.read_file(REPO, "manifest.json", HEAD),
        lambda: client.commit(REPO, {"manifest.json": b"{}\n"}, HEAD)]
    for action in actions:
        with pytest.raises(HubError) as failure:
            action()
        assert (failure.value.code, str(failure.value), failure.value.__cause__) == (
            "network_failed", "network_failed", None)
    def reject_operation(**_kwargs: object) -> None:
        raise http_error(412)
    client, api = install_sdk(monkeypatch, reject_operation)
    with pytest.raises(HubError, match=r"^network_failed$"):
        client.commit(REPO, {"manifest.json": b"{}\n"}, HEAD)
def test_reads_exact_revision_and_only_regular_cache_files(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    client, api = install_sdk(monkeypatch)
    blob = tmp_path / "blob"
    blob.write_bytes(b'{"complete":true}\n')
    snapshot = tmp_path / "snapshot"
    snapshot.symlink_to(blob)
    api.download = snapshot
    assert client.read_file(REPO, "runs/one.jsonl", HEAD) == blob.read_bytes()
    assert api.calls == [("download", {"repo_id": REPO, "filename": "runs/one.jsonl",
        "repo_type": "dataset", "revision": HEAD})]
    directory, dangling = tmp_path / "directory", tmp_path / "dangling"
    directory.mkdir()
    dangling.symlink_to(tmp_path / "absent")
    for source in (directory, dangling):
        api.download = source
        with pytest.raises(HubError, match=r"^network_failed$"):
            client.read_file(REPO, "manifest.json", HEAD)
    request = httpx2.Request("GET", "https://huggingface.co/private/resolve/file")
    api.error = RemoteEntryNotFoundError("SECRET absent", response=httpx2.Response(404, request=request))
    assert client.read_file(REPO, "manifest.json", HEAD) is None
def test_missing_extra_reports_a_sanitized_diagnostic(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setitem(sys.modules, "huggingface_hub", None)
    with pytest.raises(HubError, match=r"^missing_hub_dependency$"):
        HfDatasetHub()
