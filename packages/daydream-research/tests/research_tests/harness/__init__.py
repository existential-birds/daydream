
import hashlib
from typing import TYPE_CHECKING, Any, TypedDict, Unpack

from daydream_research.cli import main
from daydream_research.hub import HfDatasetHub, HubConflict, HubError
from daydream_research.observation import reply_evidence_digest, semantic_evidence_digest
from daydream_research.store import LocalRecordStore, SnapshotRecords
from daydream_research.training.adjudication.judgments import effective_adjudication
from daydream_research.training.corpus import BuildFrozenCorpusConfig
from daydream_research.training.models import record_finding_id
from daydream_research.training.reply_classifier import classify_reply

from daydream.run_record.model import StoreError
from tests.harness.dataset import run_record
from tests.harness.trajectory import portable_document

if TYPE_CHECKING:
    from collections.abc import Callable, Mapping
    from pathlib import Path


def observation(observation_id: str = "judgment-1", **overrides: object) -> dict[str, Any]:
    return {"schema_version": "daydream.observation.v4", "observation_id": observation_id, "run_id": "run-1",
        "item_uid": "item:1", "valid_at": "2026-10-04T11:00:00Z", "observed_at": "2026-10-04T12:00:00Z",
        "source": "manual", "author": "alice", "role": "rater", "policy_version": "policy-1",
        "rubric_version": "rubric-1", "evidence_digest": semantic_evidence_digest({"reply": "confirmed"}),
        "semantic_evidence": {"reply": "confirmed"},
        "payload": {"type": "finding-judgment", "disposition": "accepted", "rationale": "reproduced"}, **overrides}
def read_records(store: LocalRecordStore) -> SnapshotRecords:
    return store.read_snapshot(store.select_snapshot(observed_before="2100-01-01T00:00:00Z")["snapshot_id"])
def cli_main(argv: list[str]) -> int:
    try:
        return main(argv)
    except SystemExit as exc:
        return int(exc.code or 0)
class FakeDatasetHub(HfDatasetHub):
    def __init__(self) -> None:
        self.fail_before = False
        self.before_commit: Callable[[], None] | None = None
        self.commits: list[str] = []
        self.reads: list[str] = []
        self.trees: dict[str, dict[str, bytes]] = {}
        self.revision = self._save({})
    def _save(self, tree: Mapping[str, bytes]) -> str:
        digest = hashlib.sha256()
        for path, content in sorted(tree.items()):
            encoded = path.encode()
            digest.update(len(encoded).to_bytes(8, "big") + encoded + len(content).to_bytes(8, "big") + content)
        revision = digest.hexdigest()[:40]
        self.trees[revision] = dict(tree)
        return revision
    def _offline(self) -> None:
        if self.fail_before:
            raise HubError("network_failed")
    def private_revision(self, repo_id: str) -> str:
        del repo_id
        self._offline()
        return self.revision
    def read_file(self, repo_id: str, path: str, revision: str) -> bytes | None:
        del repo_id
        self._offline()
        if revision not in self.trees:
            raise HubError("unknown_revision")
        self.reads.append(path)
        return self.trees[revision].get(path)
    def commit(self, repo_id: str, files: Mapping[str, bytes], parent_revision: str) -> str:
        del repo_id
        self._offline()
        callback, self.before_commit = self.before_commit, None
        if callback is not None:
            callback()
        if parent_revision != self.revision:
            raise HubConflict("concurrent_update")
        self.revision = self._save({**self.trees[self.revision], **files})
        self.commits.append(self.revision)
        return self.revision
CAPTURED_AT, VALID_AT, AS_OF = "2026-10-04T10:00:00Z", "2026-10-04T11:00:00Z", "2026-10-05T00:00:00+00:00"
class ProjectionRunFields(TypedDict, total=False):
    run_id: str
    dispositions: tuple[str, ...]
    repo_slug: str | None
    siblings: int
    profile: str
    original_task: object
def projection_run(run_id: str = "sess-a", *, dispositions: tuple[str, ...] = ("accepted", "rejected", "ambiguous"),
    repo_slug: str | None = "owner/repo-a", profile: str = "deep-review", siblings: int = 0,
    **overrides: object) -> dict[str, Any]:
    items = [{"item_uid": f"item:{index}", "source_uids": [],
        "fingerprint": hashlib.sha256(f"{run_id}:{index}".encode()).hexdigest(),
        "body": f"{disposition} finding body"} for index, disposition in enumerate(dispositions)]
    diff = f"diff --git a/{run_id}.py b/{run_id}.py\n-pass\n+fixed\n"
    children = [f"{run_id}:fix-{index}" for index in range(siblings)]
    documents = [portable_document(trajectory_id, session_id=run_id,
        steps=({"step_id": 1, "source": "agent", "message": "review"},),
        parent=None if trajectory_id == run_id else run_id,
        subtrajectories=tuple({"trajectory_id": c} for c in children) if trajectory_id == run_id else ())
        for trajectory_id in (run_id, *children)]
    sections = {"provenance": {"profile": {"profile_schema_version": 2, "profile_name": profile,
        "profile_source_kind": "builtin", "profile_digest": "d" * 64}},
        "original_task": {"status": "available", "value": {
        "analyzed_revision": {"head_sha": "2" * 40, "merge_base_sha": "1" * 40, "diff_key": f"diff-{run_id}",
        "pr_base_sha": None}, "diff": diff, "diff_sha256": hashlib.sha256(diff.encode()).hexdigest(),
        "repository": {"repo_slug": repo_slug, "remote_url": None, "host": "github.com"},
        "pr": {"number": 1, "repo": repo_slug}, "changed_files": [f"{run_id}.py"], "input_scope": "committed",
        "dirty_tracked": False, "untracked_files_included": False}}, "trajectories": {"status": "available", "value": {
        "documents": documents, "root_trajectory_id": run_id, "status": "complete", "cutoff_at": CAPTURED_AT}},
        "findings": {"status": "available", "value": {"items": items, "terminal_coverage": None}}}
    return run_record(run_id, **{**sections, **overrides})
def append_projection_evidence(store: LocalRecordStore, run: dict[str, Any], *,
    dispositions: tuple[str, ...] = ("accepted", "rejected", "ambiguous")) -> None:
    run_id = run["run_id"]
    for item, disposition in zip(run["findings"]["value"]["items"], dispositions, strict=False):
        evidence = ([{"reply_id": item["item_uid"], "classifier_label": disposition, "valid_at": VALID_AT,
            "created_at": VALID_AT, "body": "confirmed"}] if disposition in {"accepted", "rejected"} else [])
        store.append_observation(observation(
            f"{run_id}:{item['item_uid']}:judgment", run_id=run_id, item_uid=item["item_uid"], role="rater",
            valid_at=VALID_AT, semantic_evidence=evidence, evidence_digest=semantic_evidence_digest(evidence),
            payload={"type": "finding-judgment", "disposition": disposition, "rationale": "fixture judgment"}))
def seed_projection_store(root: Path, **fields: Unpack[ProjectionRunFields]) -> LocalRecordStore:
    store = LocalRecordStore(root / "records")
    add_projection_run(store, **fields)
    return store
def add_projection_run(store: LocalRecordStore, **fields: Unpack[ProjectionRunFields]) -> dict[str, Any]:
    run = projection_run(**fields)
    store.commit_run(run)
    append_projection_evidence(store, run,
        dispositions=fields.get("dispositions", ("accepted", "rejected", "ambiguous")))
    return run
def projection_config(store: LocalRecordStore, root: Path, *, out_dir: Path | None = None, as_of: str | None = None,
    max_repo_share: float | None = None, max_profile_share: float | None = None) -> BuildFrozenCorpusConfig:
    snapshot = store.select_snapshot(observed_before=AS_OF, valid_before=AS_OF)
    return BuildFrozenCorpusConfig(store_dir=store.root, snapshot_id=snapshot["snapshot_id"],
        out_dir=out_dir or root / "out", as_of=as_of, max_repo_share=max_repo_share,
        max_profile_share=max_profile_share)
def reply_evidence(reply_id: str, text: str) -> tuple[dict[str, Any], dict[str, Any]]:
    source_hash = hashlib.sha256(text.encode()).hexdigest()
    semantic = {"reply_id": reply_id, "author": "alice", "author_association": "MEMBER",
        "created_at": "2026-10-04T11:00:00Z", "body_sha256": source_hash, "reason": "assoc:MEMBER",
        "classifier_label": classify_reply({"body": text, "user": {"login": "alice", "type": "User"},
        "author_association": "MEMBER"})}
    return semantic, {"status": "available", "source_reply_id": reply_id, "body_sha256": source_hash,
        "text": text, "captured_sha256": source_hash}
def record_store(root: Path, dispositions: tuple[str, ...] = ("unanswered", "ambiguous"), *,
    retain_replies: bool = True) -> LocalRecordStore:
    store = LocalRecordStore(root)
    run = projection_run("run-1", dispositions=dispositions, profile="pr_review")
    store.commit_run(run)
    for item, disposition in zip(run["findings"]["value"]["items"], dispositions, strict=False):
        semantic, capture = reply_evidence(item["item_uid"], "context")
        evidence = [semantic]
        extra = {"reply_captures": [capture]} if retain_replies else {}
        store.append_observation(observation(
            item["item_uid"], role="automatic", evidence_digest=reply_evidence_digest(evidence),
            evidence_digest_scheme="reply-evidence-v1", semantic_evidence=evidence, item_uid=item["item_uid"],
            payload={"type": "finding-judgment", "disposition": disposition, "rationale": "observed replies"}, **extra))
    return store
def append_replies(store: LocalRecordStore, replies: tuple[tuple[str, str], ...] = (("9", "edited reply"),), *,
    observation_id: str = "edited", observed_at: str = "2026-10-06T12:00:00Z", retain_replies: bool = True) -> None:
    original = store.read_records()["observations"][0]
    evidence, captures = zip(*(reply_evidence(reply_id, text) for reply_id, text in replies), strict=False)
    value = {**original, "observation_id": observation_id, "observed_at": observed_at,
        "semantic_evidence": list(evidence), "evidence_digest": reply_evidence_digest(list(evidence))}
    value.pop("reply_captures", None)
    if retain_replies:
        value["reply_captures"] = list(captures)
    store.append_observation(value)
def snapshot_id(store: LocalRecordStore, *, observed_before: str = "2100-01-01T00:00:00Z",
    valid_before: str | None = None) -> str:
    return str(store.select_snapshot(observed_before=observed_before, valid_before=valid_before)["snapshot_id"])
def judgment(store: LocalRecordStore, disposition: str = "accepted", *, author: str = "alice",
    role: str = "rater", item_index: int = 0, observed_at: str = "2026-10-05T10:00:00Z") -> dict[str, Any]:
    records = store.read_records()
    run, item = records["runs"][0], records["runs"][0]["findings"]["value"]["items"][item_index]
    automatic = max((o for o in records["observations"]
        if o.get("item_uid") == item["item_uid"] and o["role"] == "automatic"),
        key=lambda o: (o["observed_at"], o["observation_id"]))
    return observation(
        f"{author}:{disposition}:{item['item_uid']}:{observed_at}", role=role, author=author, observed_at=observed_at,
        valid_at="2026-10-04T11:00:00Z", item_uid=item["item_uid"], semantic_evidence=automatic["semantic_evidence"],
        evidence_digest=automatic["evidence_digest"], evidence_digest_scheme="reply-evidence-v1",
        payload={"type": "finding-judgment", "disposition": disposition, "rationale": "reproduced",
        "record_id": record_finding_id(run["run_id"], run["run_id"], run["run_id"], item["item_uid"])})
def effective_judgment(records: SnapshotRecords, run_id: str, item_uid: str) -> dict[str, Any]:
    history = [{**record, **record["payload"], "record_id": item_uid, "labeler": record["author"],
        "evidence": record["semantic_evidence"]} for record in records.eligible_observations
        if record["run_id"] == run_id and record.get("item_uid") == item_uid
        and record["payload"]["type"] == "finding-judgment"]
    if not history:
        raise StoreError("missing_eligible_finding_judgment")
    return effective_adjudication(history)
