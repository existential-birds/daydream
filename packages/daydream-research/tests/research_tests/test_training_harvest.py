
import hashlib
import json
import os
import re
import shutil
from collections.abc import Callable, Mapping
from pathlib import Path
from types import SimpleNamespace
from typing import Any, TypedDict, Unpack

import httpx
import pytest
from daydream_research.store import LocalRecordStore
from daydream_research.training import backfill_cache, models
from daydream_research.training.applied_signals import (
    FixAppliedSignal,
    LocalCommitAppliedSignal,
    fix_applied_signal,
    local_commit_applied_signal,
)
from daydream_research.training.backfill_cache import CACHE_TTL_SECONDS, BackfillCache
from daydream_research.training.harvest_types import HarvestRow
from daydream_research.training.labeler_signals import (
    CommentResolutionSignal,
    PerFindingDisposition,
    PerFindingResolution,
    PRMergeSignal,
    comment_resolution_signal,
    per_finding_resolution_signal,
    pr_link_signal,
    pr_merge_signal,
)
from daydream_research.training.record_evidence import sessions_from_snapshot
from daydream_research.training.reply_classifier import classify_reply, qualification_reason
from daydream_research.training.rubric import LocalBranchRubric, NoPosteriorRubric, PrReviewRubric, derive_outcome_label

from daydream.git.models import GitError, RateLimitError
from daydream.review_publish.models import DAYDREAM_FOOTER, DEFAULT_RENDERERS, PRInfo, finding_marker
from daydream.review_publish.publish import ReviewSubmission, review_body
from research_tests.harness import cli_main, projection_run, snapshot_id
from tests.harness.fake_clock import sequential_iso_clock
from tests.harness.git_helpers import commit, git, repo_with_main
from tests.harness.trajectory import diff_adding

type GitHubResponder = Callable[..., Any]
def serve_github(monkeypatch: pytest.MonkeyPatch, request: GitHubResponder) -> None:
    def handle(http: httpx.Request) -> httpx.Response:
        endpoint = http.url.raw_path.decode().split("?")[0].lstrip("/")
        try:
            return httpx.Response(200, json=request("owner/repo", endpoint, paginate="per_page" in str(http.url)))
        except RateLimitError:
            return httpx.Response(429, json={"message": "rate limit"}, headers={"retry-after": "0"})
        except GitError as exc:
            status = re.search(r"HTTP (\d{3})", str(exc))
            return httpx.Response(int(status.group(1)) if status else 500, json={"message": str(exc)})
    monkeypatch.setenv("GH_TOKEN", "test-token")
    monkeypatch.setattr("daydream.git.github.TRANSPORT", httpx.MockTransport(handle))
class RunShape(TypedDict, total=False):
    number: int | None
    dispositions: tuple[str, ...]
    source_path: Path
    remote_url: str
    head_sha: str
    recommended_patch: str
def store_run(root: Path, run_id: str = "run-1", **shape: Unpack[RunShape]) -> LocalRecordStore:
    store, repo, number = LocalRecordStore(root), "owner/repo", shape.get("number", 1)
    run = projection_run(run_id, dispositions=shape.get("dispositions", ("unanswered",)), repo_slug=repo)
    task = run["original_task"]["value"]
    task["repository"]["remote_url"] = shape.get("remote_url")
    if head_sha := shape.get("head_sha"):
        task["analyzed_revision"]["head_sha"] = head_sha
    if (recommended_patch := shape.get("recommended_patch")) is not None:
        run["recommended_patch"] = {"status": "available", "value": {
            "patch": recommended_patch, "sha256": hashlib.sha256(recommended_patch.encode()).hexdigest(),
            "capture": None}}
    task["pr"] = {"repo": repo if number else None, "number": number}
    source_path = shape.get("source_path")
    run["provenance"]["repository_context"] = {"branch": "feature", "base_branch": "main",
        "source_path": str(source_path) if source_path is not None else None}
    store.commit_run(run)
    return store
def _thread(index: int, fingerprint: str, reply: str | None) -> list[dict[str, Any]]:
    top = {"id": index, "user": {"login": "daydream-runner"},
        "body": f"Finding\n{finding_marker(fingerprint)}\n{DAYDREAM_FOOTER}"}
    return [top] if reply is None else [top, {
        "id": 100 + index, "in_reply_to_id": index, "user": {"login": "alice"}, "author_association": "OWNER",
        "body": reply, "created_at": "2026-10-04T11:00:00Z", "updated_at": "2026-10-05T12:00:00Z"}]
def github(store: LocalRecordStore, replies: tuple[str | None, ...] = (None,), *, state: str = "merged",
    merged_at: str = "2026-10-04T13:00:00Z", run_id: str | None = None,) -> GitHubResponder:
    runs = store.read_records()["runs"]
    run = next(run for run in runs if run["run_id"] == run_id) if run_id is not None else runs[0]
    comments = [comment for index, (item, reply) in
        enumerate(zip(run["findings"]["value"]["items"], replies, strict=False), start=1)
        for comment in _thread(index, item["fingerprint"], reply)]
    pull = {"merged": state == "merged", "state": state if state != "merged" else "closed", "merged_at": merged_at}
    def response(_repo: str, endpoint: str, **_kwargs: object) -> object:
        assert "/license" not in endpoint, f"harvest requested removed license endpoint: {endpoint}"
        if endpoint.endswith("/comments"):
            return comments
        if endpoint.endswith("/reviews"):
            return [{"user": {"login": "alice"}}]
        return [] if "/commits/" in endpoint else pull
    return response
def _comment(cid: int, parent: int, login: str, body: object, assoc: str = "MEMBER", **extra: object) -> dict[str, Any]:
    return {"id": cid, "in_reply_to_id": parent, "user": {"login": login}, "author_association": assoc,
        "body": body, **extra}
def test_cli_harvest_retains_every_scoped_reply_and_explicit_content_availability(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,) -> None:
    store = store_run(tmp_path / "records", dispositions=("unanswered", "unanswered", "unanswered"))
    before = store.read_records()["runs"]
    response = github(store, (None, None, None))
    comments = response("owner/repo", "repos/owner/repo/pulls/1/comments")
    comments.extend([_comment(101, 1, "alice", "Applied\nπ 👩🏽‍💻\n", "OWNER", created_at="2026-10-04T11:00:00Z",
        updated_at="2026-10-05T12:00:00Z", html_url="https://github.com/owner/repo/pull/1#discussion_r101"),
        _comment(102, 1, "alice", "False positive", "OWNER"),
        _comment(103, 1, "visitor[bot]", "Applied by visitor\n", "NONE"),
        _comment(201, 2, "alice", "", "OWNER"), _comment(202, 2, "alice", None, "OWNER"),
        _comment(203, 2, "alice", {"bad": 1}, "OWNER"),
        {"id": 204, "in_reply_to_id": 2, "user": {"login": "alice"}, "author_association": "OWNER"},
        _comment(301, 3, "visitor[bot]", "Applied", "NONE", user={"login": "visitor[bot]", "type": "Bot"}),
        _comment(302, 3, "daydream-agent", "Applied", is_self_reply=True),
        _comment(303, 3, "visitor", "Applied", "NONE"), _comment(304, 3, "", "Applied", "NONE"),
        _comment(305, 3, "daydream-agent", "Applied"),
        {"id": 4, "user": {"login": "visitor"}, "body": f"{finding_marker('f' * 64)}\n{DAYDREAM_FOOTER}"},
        _comment(401, 4, "alice", "Outside run", "OWNER")])
    serve_github(monkeypatch, response)
    assert harvest_cli(store, tmp_path / "cache") == 0
    judgments = {o["item_uid"]: o for o in store.read_records()["observations"]
        if o["payload"]["type"] == "finding-judgment"}
    assert [judgments[f"item:{i}"]["payload"]["disposition"] for i in range(3)] == [
        "ambiguous", "ambiguous", "unanswered"]
    assert {str(reply["reply_id"]): (reply["reason"], reply["classifier_label"])
        for reply in judgments["item:2"]["semantic_evidence"]} == {
        "301": ("excluded:bot", "ambiguous"), "302": ("excluded:self-reply", "ambiguous"),
        "303": ("excluded:non-qualifying", "accepted"), "304": ("excluded:bot", "ambiguous"),
        "305": ("excluded:bot", "ambiguous")}
    assert judgments["item:2"]["valid_at"] == "2026-10-04T13:00:00Z"
    captures = [capture for judgment in judgments.values() for capture in judgment["reply_captures"]]
    assert {capture["source_reply_id"] for capture in captures} == {
        "101", "102", "103", "201", "202", "203", "204", "301", "302", "303", "304", "305"}
    by_id = {capture["source_reply_id"]: capture for capture in captures}
    assert judgments["item:0"]["valid_at"] == "2026-10-04T13:00:00Z"
    assert [by_id["101"][key] for key in ("text", "created_at", "updated_at", "html_url")] == [
        "Applied\nπ 👩🏽‍💻\n", "2026-10-04T11:00:00Z", "2026-10-05T12:00:00Z",
        "https://github.com/owner/repo/pull/1#discussion_r101"]
    assert (by_id["103"]["text"], by_id["201"]["status"], by_id["201"]["text"], by_id["201"]["captured_sha256"]) == (
        "Applied by visitor\n", "available", "", "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855")
    assert {reply_id: [by_id[reply_id][key] for key in ("status", "reason", "text", "captured_sha256")]
            for reply_id in ("202", "203", "204")} == {
        "202": ["unproduced", "reply_body_missing", None, None],
        "203": ["unavailable", "reply_body_malformed", None, None],
        "204": ["unproduced", "reply_body_missing", None, None]}
    for judgment in judgments.values():
        assert len(judgment["evidence_digest"]) == 64
        assert set(judgment["evidence_digest"]) <= set("0123456789abcdef")
        for capture in judgment["reply_captures"]:
            source = next(reply for reply in judgment["semantic_evidence"]
                if str(reply["reply_id"]) == capture["source_reply_id"])
            assert source["body_sha256"] == capture["body_sha256"]
            assert "text" not in source
            assert "updated_at" not in source
    annotations = [o for o in store.read_records()["observations"] if o["payload"]["type"] == "harvest-annotation"]
    assert "reply_captures" not in annotations[0]["semantic_evidence"]["rubric_json"]
    frozen = store.read_records()
    comments.reverse()
    assert harvest_cli(store, tmp_path / "fresh-cache") == 0
    assert (store.read_records(), store.read_records()["runs"]) == (frozen, before)
def test_cli_invalid_reply_binding_is_row_isolated_without_fabricating_content(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str],
) -> None:
    """One acquired population retains valid siblings without masking each row's rejection reason."""
    run_ids = [
        "missing-id", "string-id", "zero-id", "bool-id", "404", "422", "401", "500",
        "open", "closed", "merged", "reviewer",
    ]
    responses: dict[str, Any] = {}
    store: LocalRecordStore | None = None
    for number, run_id in enumerate(run_ids, 1):
        store = store_run(tmp_path / "records", run_id, number=number)
        base = f"repos/owner/repo/pulls/{number}"
        responder = github(store, run_id=run_id)
        for suffix in ("", "/comments", "/reviews"):
            responses[base + suffix] = responder("owner/repo", base + suffix)
    assert store is not None
    for number, reply_id in enumerate((None, "101", 0, True), 1):
        endpoint = f"repos/owner/repo/pulls/{number}/comments"
        responses[endpoint] = github(store, ("applied",), run_id=run_ids[number - 1])("owner/repo", endpoint)
        responses[endpoint][1]["id"] = reply_id
    responses.update({f"repos/owner/repo/pulls/{n}": GitError(f"HTTP {code}") for n, code in
                      ((5, 404), (6, 422), (7, 401), (8, 500))})
    for number, state in ((9, "open"), (10, "closed")):
        responses[f"repos/owner/repo/pulls/{number}"].update(merged=False, state=state)
    reviewer = "repos/owner/repo/pulls/12"
    responses[reviewer + "/comments"] = github(store, ("applied",), run_id="reviewer")(
        "owner/repo", reviewer + "/comments",
    )
    responses[reviewer + "/reviews"] = GitError("HTTP 503")
    def request(_repo: str, endpoint: str, **_kwargs: object) -> object:
        result = responses[endpoint]
        if isinstance(result, Exception):
            raise result
        return result
    original = store.read_records()["runs"]
    cache = tmp_path / "cache"
    monkeypatch.setenv("COLUMNS", "240")
    serve_github(monkeypatch, request)
    assert harvest_cli(store, cache) == 1
    output = " ".join(capsys.readouterr().out.split())
    assert str({
        "considered": 12, "annotated": 6, "would_annotate": 0, "skipped": 0, "errors": 6, "aborted": 0,
    }) in output
    invalid = "ValueError: acquired reply has missing or invalid source reply ID"
    assert {run_id: reason.strip() for run_id, reason in re.findall(
        r"harvest: session (\S+) failed: ([^│]+)", output,
    )} == {
        "missing-id": invalid, "string-id": invalid, "zero-id": invalid, "bool-id": invalid,
        "401": "GitHubHTTPError: GitHub GET repos/owner/repo/pulls/7 failed: HTTP 401: HTTP 401",
        "500": "GitHubHTTPError: GitHub GET repos/owner/repo/pulls/8 failed: HTTP 500: HTTP 500",
    }
    history = store.read_records()["observations"]
    annotations = {o["run_id"]: o["payload"]["annotation"] for o in history
                   if o["payload"]["type"] == "harvest-annotation"}
    merge_time, reply_time = "2026-10-04T13:00:00Z", "2026-10-04T11:00:00Z"
    assert {run_id: (a["labels"], a["pr_state"], a["valid_at"])
            for run_id, a in annotations.items()} == {
        "404": ([], None, None), "422": ([], None, None),
        "open": ([], "open", None), "closed": ([], "closed", None),
        "merged": ([], "merged", merge_time), "reviewer": (["accepted"], "merged", reply_time),
    }
    judgments = {o["run_id"]: o for o in history if o["payload"]["type"] == "finding-judgment"}
    assert (len(history), set(judgments)) == (12, {"404", "422", "open", "closed", "merged", "reviewer"})
    assert [(c["source_reply_id"], c["text"]) for c in judgments["reviewer"]["reply_captures"]] == [("101", "applied")]
    assert {o["valid_at"] for o in history if o["run_id"] == "merged"} == {merge_time}
    assert sorted(json.loads(line)["session_id"] for line in (cache / "progress.jsonl").read_text().splitlines()) == [
        "404", "422", "closed", "merged", "open", "reviewer",
    ]
    assert store.read_records()["runs"] == original


def test_cli_interruption_keeps_captured_replies_and_resumes_remaining_rows(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,) -> None:
    store = store_run(tmp_path / "records", "one")
    store_run(store.root, "two", number=2)
    first, second = github(store, ("applied\nFirst reply π",), run_id="one"), github(
        store, ("not applicable\nSecond reply",), run_id="two")
    def interrupted(repo: str, endpoint: str, **kwargs: object) -> object:
        if "/pulls/2" in endpoint:
            raise KeyboardInterrupt
        return first(repo, endpoint, **kwargs)
    cache = tmp_path / "cache"
    serve_github(monkeypatch, interrupted)
    assert harvest_cli(store, cache) == 130
    completed = [o for o in store.read_records()["observations"] if o["payload"]["type"] == "finding-judgment"]
    assert (len(completed), completed[0]["reply_captures"][0]["text"]) == (1, "applied\nFirst reply π")
    progress = [json.loads(line) for line in (cache / "progress.jsonl").read_text().splitlines()]
    assert [entry["session_id"] for entry in progress] == ["one"]
    assert all(set(entry) == {"session_id", "labeler_policy_version", "completed_at"} for entry in progress)
    serve_github(monkeypatch, second)
    assert harvest_cli(store, cache) == 0
    judgments = [o for o in store.read_records()["observations"] if o["payload"]["type"] == "finding-judgment"]
    assert (len(judgments), completed[0] in judgments) == (2, True)
    assert next(o for o in judgments if o["run_id"] == "two")["reply_captures"][0]["text"] == (
        "not applicable\nSecond reply")
    frozen = store.read_records()
    assert harvest_cli(store, cache) == 0
    assert store.read_records() == frozen
def test_harvest_record_idempotence_policy_bump_and_dry_run(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str],) -> None:
    store = store_run(tmp_path / "records")
    respond, requests = github(store, ("applied",)), []
    def recorded(repo: str, endpoint: str, **_kwargs: object) -> object:
        requests.append(endpoint)
        return respond(repo, endpoint)
    serve_github(monkeypatch, recorded)
    before = store.read_records()
    assert harvest_cli(store, tmp_path / "dry-run-cache", "--dry-run") == 0
    assert "'would_annotate': 1" in capsys.readouterr().out
    assert requests.count("repos/owner/repo/pulls/1/comments") == 1
    assert (store.read_records(), (tmp_path / "dry-run-cache").exists()) == (before, False)
    with monkeypatch.context() as patch:
        patch.setattr(LocalRecordStore, "read_records", lambda _self: pytest.fail("harvest re-read the store"))
        assert harvest_cli(store, tmp_path / "first-cache") == 0
    assert "'annotated': 1" in capsys.readouterr().out
    before = store.read_records()
    assert harvest_cli(store, tmp_path / "unchanged-cache") == 0
    assert "'skipped': 1" in capsys.readouterr().out
    assert store.read_records() == before
    monkeypatch.setattr(models, "LABELER_POLICY_VERSION", "new-policy")
    assert harvest_cli(store, tmp_path / "new-policy-cache") == 0
    assert "'annotated': 1" in capsys.readouterr().out
    assert len([o for o in store.read_records()["observations"] if o["payload"]["type"] == "harvest-annotation"]) == 2
def test_harvest_row_refuses_nonrecord_collection_shapes() -> None:
    for field_name, value in (("changed_files", '["file.py"]'), ("findings_fingerprints", [1])):
        with pytest.raises(ValueError, match=field_name):
            HarvestRow.from_mapping({"session_id": "run", field_name: value}, row_number=1)
def test_harvest_rate_limit_preserves_successful_record_progress(tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
    ) -> None:
    store = store_run(tmp_path / "records", "one")
    second = projection_run("two")
    second["original_task"]["value"]["pr"]["number"] = 2
    store.commit_run(second)
    original = store.read_records()["runs"]
    successful = github(store, ("applied\nCaptured before rate limit",), run_id="one")
    def request(repo: str, endpoint: str, **kwargs: object) -> object:
        if "/pulls/2" in endpoint:
            raise RateLimitError("rate_limit", status=429, retry_after=0)
        return successful(repo, endpoint, **kwargs)
    serve_github(monkeypatch, request)
    monkeypatch.setattr("daydream_research.training.harvest.time.sleep", lambda _seconds: None)
    assert harvest_cli(store, tmp_path / "cache") == 1
    assert [json.loads(line)["session_id"] for line in
        (tmp_path / "cache" / "progress.jsonl").read_text().splitlines()] == ["one"]
    judgments = [o for o in store.read_records()["observations"] if o["payload"]["type"] == "finding-judgment"]
    assert (len(judgments), judgments[0]["run_id"]) == (1, "one")
    assert judgments[0]["reply_captures"][0]["text"] == "applied\nCaptured before rate limit"
    assert store.read_records()["runs"] == original
def harvest_cli(store: LocalRecordStore, cache: Path, *extra: str) -> int:
    return cli_main(["harvest", "--store", str(store.root), "--snapshot-id", snapshot_id(store),
        "--cache-dir", str(cache), "--gh-spacing-sec", "0", *extra])
def test_cli_orphan_relink_is_enrichment_without_rewriting_capture(tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
    ) -> None:
    store = store_run(tmp_path / "records", number=None)
    head = store.read_records()["runs"][0]["original_task"]["value"]["analyzed_revision"]["head_sha"]
    original, responder = store.read_records()["runs"], github(store, ("applied",))
    def request(repo: str, endpoint: str, **kwargs: object) -> object:
        return ([{"number": 7, "head": {"sha": head}}] if "/commits/" in endpoint
            else responder(repo, endpoint, **kwargs))
    serve_github(monkeypatch, request)
    assert harvest_cli(store, tmp_path / "cache") == 0
    history = store.read_records()["observations"]
    pr = next(o for o in history if o["payload"]["type"] == "enrichment" and o["payload"]["kind"] == "pr")
    assert pr["payload"]["evidence"]["value"] == {"number": 7, "repo": "owner/repo"}
    assert next(o["payload"]["annotation"]["labels"] for o in history
        if o["payload"]["type"] == "harvest-annotation") == ["accepted"]
    assert store.read_records()["runs"] == original
@pytest.mark.parametrize("landed", [True, False])
def test_cli_local_commit_signal_labels_without_pr(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, *, landed: bool,
    ) -> None:
    repo = repo_with_main(tmp_path)
    (repo / "app.py").write_text("existing\n")
    git(repo, "add", "app.py")
    head = commit(repo, "app baseline")
    git(repo, "checkout", "-b", "feature")
    if landed:
        (repo / "app.py").write_text("existing\nguarded = True\n")
        git(repo, "add", "app.py")
        commit(repo, "apply suggested guard")
    store = store_run(tmp_path / "records", number=None, source_path=repo, head_sha=head,
        recommended_patch=diff_adding("guarded = True"))
    serve_github(monkeypatch, lambda *_args, **_kwargs: [])
    assert harvest_cli(store, tmp_path / "cache") == 0
    annotation = next(o["payload"]["annotation"] for o in store.read_records()["observations"]
        if o["payload"]["type"] == "harvest-annotation")
    assert annotation["labels"] == (["accepted"] if landed else ["rejected"])
@pytest.mark.parametrize(("remote", "clone_root", "expected"), [
    ("https://token-value@github.com/owner/repo.git", "clones", Path("clones/owner/repo")),
    ("https://evil.example/owner/repo.git", None, None)])
def test_cli_clone_uses_allowed_credential_free_identity(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, remote: str, clone_root: str | None, expected: Path | None,
    ) -> None:
    repo = repo_with_main(tmp_path)
    store = store_run(tmp_path / "records", remote_url=remote)
    destinations: list[Path] = []
    def clone(url: str, target: Path, *, token: str | None, **_kwargs: object) -> None:
        assert (url, token) == ("https://github.com/owner/repo", "out-of-band-token")
        destinations.append(target)
        shutil.copytree(repo, target)
    monkeypatch.setenv("DAYDREAM_GIT_TOKEN", "out-of-band-token")
    monkeypatch.setattr("daydream_research.training.harvest.clone", clone)
    serve_github(monkeypatch, github(store, ("applied",)))
    extra = ("--repo-clone-root", str(tmp_path / clone_root)) if clone_root is not None else ()
    assert harvest_cli(store, tmp_path / "cache", *extra) == 0
    assert destinations == ([tmp_path / expected] if expected is not None else [])
    assert (tmp_path / expected / ".git").is_dir() if expected is not None else not (
        tmp_path / "cache" / "repos" / "owner" / "repo").exists()
def test_cli_edited_automatic_evidence_becomes_new_generation_and_requeues_old_human_label(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,) -> None:
    monkeypatch.setattr("daydream_research.training.harvest._now_iso", sequential_iso_clock())
    store = store_run(tmp_path / "records")
    serve_github(monkeypatch, github(store, ("Needs investigation.",)))
    assert harvest_cli(store, tmp_path / "first-cache") == 0
    state = tmp_path / "state"
    def build() -> int:
        return cli_main(["adjudicate", "build", "--store", str(store.root),
            "--snapshot-id", snapshot_id(store), "--state-dir", str(state)])
    assert build() == 0
    assert cli_main(["adjudicate", "label", "--state-dir", str(state), "--batch", "1", "--disposition",
        "accepted", "--rationale", "human confirmed", "--labeler", "alice"]) == 0
    serve_github(monkeypatch, github(store, ("applied",)))
    assert harvest_cli(store, tmp_path / "accepted-cache") == 0
    old_snapshot = snapshot_id(store)
    serve_github(monkeypatch, github(store, ("not applicable",)))
    assert harvest_cli(store, tmp_path / "fresh-cache") == 0
    selected = store.read_snapshot(snapshot_id(store))
    digests = {o["payload"]["disposition"]: o["evidence_digest"] for o in selected.observations
        if o["role"] == "automatic" and o["payload"]["type"] == "finding-judgment"}
    assert (set(digests), len(set(digests.values()))) == ({"ambiguous", "accepted", "rejected"}, 3)
    resolution = sessions_from_snapshot(selected)[0]["resolutions"][0]
    assert (resolution["disposition"], resolution["conflict"]) == ("rejected", False)
    assert sessions_from_snapshot(store.read_snapshot(old_snapshot))[0]["resolutions"][0]["disposition"] == "accepted"
    assert build() == 0
    queue = json.loads((state / "queue.json").read_text())
    assert (len(queue), queue[0]["status"], queue[0]["prior_disposition"]) == (1, "reopened", "accepted")
def _fake_gh_responder(responses: Mapping[tuple[str, str], object]) -> Callable[..., object]:
    def responder(repo: str, endpoint: str, **_kwargs: object) -> object:
        return responses[(repo, endpoint)]
    return responder
def _row(**overrides: object) -> dict[str, Any]:
    return {"repo_slug": "org/repo", "head_sha": "abc", "recommended_patch": "", **overrides}
def test_reviewed_commit_line_does_not_break_daydream_footer_detection() -> None:
    pr = PRInfo(number=1, head_sha="f" * 40, base_sha="0" * 40, base_ref="main", head_ref="feature",
        owner="acme", repo="widgets", url="https://github.com/acme/widgets/pull/1")
    body = review_body(ReviewSubmission(pr=pr, placements=(), run_info="Fixture run info",
        renderers=DEFAULT_RENDERERS), ())
    assert ("- **Reviewed commit:**" in body, body.count(DAYDREAM_FOOTER)) == (True, 1)
    gh = _fake_gh_responder({("acme/widgets", "repos/acme/widgets/pulls/1/comments"): [
        _gh_comment(1, body), _gh_comment(2, "Acknowledged", in_reply_to=1)]})
    assert comment_resolution_signal({"pr_repo": "acme/widgets", "pr_number": 1}, gh_api=gh) == (
        CommentResolutionSignal(total=1, replied=1, unresolved=0))
def test_fix_applied_signal_verdicts(tmp_path: Path) -> None:
    def signal(patch: str, file_text: str) -> FixAppliedSignal:
        return fix_applied_signal(
            _row(recommended_patch=patch, base_branch="main"), changed_files=["app.py"], repo_clone=tmp_path,
            diff_fetcher=lambda _repo, _base, _head: ["app.py"],
            commits_in_window_fetcher=lambda _repo, _base, _head: ["c1"],
            file_at_fetcher=lambda _repo, _path, _sha: file_text)
    assert signal(diff_adding("foo = 1"), "").verdict == "not_applied"
    patch = ("diff --git a/app.py b/app.py\n--- a/app.py\n+++ b/app.py\n"
        "@@ -1,1 +1,2 @@\n existing\n+foo = 1\n@@ -10,1 +11,2 @@\n existing\n+bar = 2\n"
        "@@ -20,1 +21,2 @@\n existing\n+baz = 3\n")
    sig = signal(patch, "foo = 1\nbar = 2\n")
    assert (sig.verdict, sig.hunks_applied, sig.hunks_total) == ("applied", 2, 3)
    disjoint = fix_applied_signal(_row(recommended_patch=patch, base_branch="main"), changed_files=["app.py"],
        repo_clone=tmp_path, diff_fetcher=lambda *_a: ["other.py"], commits_in_window_fetcher=lambda *_a: ["c1"],
        file_at_fetcher=lambda *_a: "foo = 1\nbar = 2\n")
    assert disjoint.verdict == "not_applied"
def _constant_file(text: str) -> Callable[[Path, str, str], str]:
    def lookup(_repo: Path, _path: str, _ref: str) -> str:
        return text
    return lookup
def test_local_commit_applied_signal_unreadable_window_returns_unknown(tmp_path: Path) -> None:
    for patch, file_text in ((diff_adding("foo = 1"), ""), ("", "anything at all\n")):
        sig = local_commit_applied_signal(
            _row(recommended_patch=patch, branch="feat/squashed-away", base_branch="main"), repo_clone=tmp_path,
            commits_since_fetcher=lambda _repo, _branch, _since_sha: None,
            file_at_fetcher=_constant_file(file_text))
        assert sig == LocalCommitAppliedSignal(verdict="unknown")
def test_local_commit_applied_signal_base_branch_fallback(tmp_path: Path) -> None:
    seen_refs: list[str] = []
    def _file_at(_repo: Path, _path: str, ref: str) -> str:
        seen_refs.append(ref)
        return "existing\nfoo = 1\n" if ref == "main" else ""
    sig = local_commit_applied_signal(
        _row(recommended_patch=diff_adding("foo = 1"), branch="feat/squashed-away", base_branch="main"),
        repo_clone=tmp_path, commits_since_fetcher=lambda _repo, _branch, _since_sha: None, file_at_fetcher=_file_at)
    assert (sig, seen_refs) == (LocalCommitAppliedSignal(verdict="applied"), ["origin/main", "main"])
def test_local_commit_applied_signal_uses_recommended_patch(tmp_path: Path) -> None:
    row = {"repo_slug": "org/repo", "head_sha": "abc", "branch": "feature",
        "recommended_patch": diff_adding("recommended = 1")}
    sig = local_commit_applied_signal(
        row, repo_clone=tmp_path, commits_since_fetcher=lambda _repo, _branch, _since: ["c1"],
        file_at_fetcher=lambda _repo, _path, _sha: "existing\nreviewed = 2\n")
    assert sig.verdict == "rejected"
def test_pr_link_signal_matches_pr_by_head_sha() -> None:
    pulls = [{"number": 5, "head": {"sha": "other"}}, {"number": 7, "head": {"sha": "abc123"}}]
    row = {"repo_slug": "org/repo", "branch": "feat/x", "head_sha": "abc123", "pr_number": None}
    gh = _fake_gh_responder({("org/repo", "repos/org/repo/commits/abc123/pulls"): pulls})
    assert pr_link_signal(row, gh_api=gh) == (7, "org/repo")
    assert pr_link_signal({"repo_slug": "org/repo"}, gh_api=gh) is None
def _gh_comment(cid: int, body: str, in_reply_to: int | None = None) -> dict[str, Any]:
    return {"id": cid, "in_reply_to_id": in_reply_to, "user": {"login": "alice", "type": "User"},
        "author_association": "MEMBER", "body": body, "created_at": "2026-08-01T00:00:00Z"}
def test_per_finding_resolution_signal_deleted_comment() -> None:
    fp_a, fp_c = "a" * 64, "c" * 64
    comment = {"id": 1, "in_reply_to_id": None, "user": {"login": "daydream-runner"},
        "body": f"A finding.\n\n{finding_marker(fp_a)}\n\n{DAYDREAM_FOOTER}"}
    gh = _fake_gh_responder({("org/repo", "repos/org/repo/pulls/42/comments"): [comment]})
    result = per_finding_resolution_signal({"pr_repo": "org/repo", "pr_number": 42},
        recorded_fingerprints=[fp_a, fp_c], gh_api=gh)
    assert [(r.fingerprint, r.comment_id, r.disposition) for r in result] == [
        (fp_a, 1, "unanswered"), (fp_c, None, "missing")]
def test_pr_merge_signal_legacy_payload_defaults() -> None:
    gh = _fake_gh_responder({("org/repo", "repos/org/repo/pulls/3"): {"merged": False, "merged_at": None}})
    sig = pr_merge_signal({"pr_repo": "org/repo", "pr_number": 3}, gh_api=gh)
    assert (sig.state, sig.draft) == ("unknown", False)
def _res(disp: PerFindingDisposition) -> PerFindingResolution:
    return PerFindingResolution(fingerprint="a" * 64, comment_id=1 if disp != "missing" else None,
        disposition=disp, evidence=[], evidence_digest="x")
MERGED = PRMergeSignal(merged=True, merged_at="2026-01-01T00:00:00Z", state="merged", author_login="author")
FIX = FixAppliedSignal("unknown", 0, 0, ("c1",))
COMMENTS = CommentResolutionSignal(1, 1, 0)
def _pr(*resolutions: PerFindingResolution) -> PrReviewRubric:
    return PrReviewRubric(pr_merge=MERGED, fix_applied=FIX, comment_resolution=COMMENTS,
        per_finding_resolutions=list(resolutions) or None)
def test_run_label_and_rubric_json_follow_the_posterior_source() -> None:
    assert derive_outcome_label(_pr(_res("accepted"), _res("unanswered"), _res("missing"))) == "contested"
    assert derive_outcome_label(_pr(_res("rejected"))) == "rejected"
    no_posterior = NoPosteriorRubric(pr_merge=MERGED, fix_applied=FIX, comment_resolution=COMMENTS,
        per_finding_resolutions=[_res("accepted")])
    assert derive_outcome_label(no_posterior) == "unknown"
    local = LocalBranchRubric(pr_merge=MERGED, fix_applied=FIX, comment_resolution=COMMENTS,
        local_commit_applied=LocalCommitAppliedSignal("applied"), per_finding_resolutions=[_res("missing")])
    assert derive_outcome_label(local) == "accepted"
    assert local.to_json() == (
        '{"posterior_source": "local_branch", "pr_merge": {"merged": true, "merged_at": "2026-01-01T00:00:00Z", '
        '"state": "merged", "draft": false}, "fix_applied": {"verdict": "unknown", "hunks_applied": 0, '
        '"hunks_total": 0, "window_commits": ["c1"]}, "comment_resolution": {"total": 1, "replied": 1, '
        '"unresolved": 0}, "local_commit_applied": {"verdict": "applied"}, "per_finding_resolutions": '
        '[{"fingerprint": "' + "a" * 64 + '", "comment_id": null, "disposition": "missing", "evidence": [], '
        '"evidence_digest": "x", "reply_captures": []}], "per_finding_outcomes": ["unknown"]}')
    assert json.loads(_pr().to_json()).keys() == {"posterior_source", "pr_merge", "fix_applied", "comment_resolution"}
_FROZEN_EPOCH = 1_760_000_000.0
def test_cache_refetches_stale_response(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(backfill_cache, "time", SimpleNamespace(time=lambda: _FROZEN_EPOCH))
    calls: list[tuple[str, str]] = []
    def gh(repo: str, endpoint: str, **_kwargs: object) -> dict[str, object]:
        calls.append((repo, endpoint))
        return {"merged": True, "n": len(calls)}
    cache = BackfillCache(cache_dir=tmp_path, inner=gh)
    first = cache("org/repo", "repos/org/repo/pulls/42")
    path = next(tmp_path.glob("*.json"))
    os.utime(path, (_FROZEN_EPOCH, _FROZEN_EPOCH))
    assert first == cache("org/repo", "repos/org/repo/pulls/42") == {"merged": True, "n": 1}
    assert cache("org/repo", "pulls/43") == {"merged": True, "n": 2}
    relative_path = next(candidate for candidate in tmp_path.glob("*.json") if candidate != path)
    assert (relative_path.name.startswith("org__repo__pulls__43__"), len(list(tmp_path.glob("*.json")))) == (True, 2)
    old = _FROZEN_EPOCH - CACHE_TTL_SECONDS - 60
    os.utime(path, (old, old))
    assert cache("org/repo", "repos/org/repo/pulls/42") == {"merged": True, "n": 3}
    assert calls == [("org/repo", "repos/org/repo/pulls/42"), ("org/repo", "pulls/43"),
        ("org/repo", "repos/org/repo/pulls/42")]
def _reply(body: str, login: str = "maintainer", assoc: str = "MEMBER", bot: str = "User") -> dict[str, Any]:
    return {"user": {"login": login, "type": bot}, "author_association": assoc, "body": body}
def test_qualifying_author_rules() -> None:
    assert qualification_reason(_reply("x", assoc="OWNER"), {"someone"}) == "assoc:OWNER"
    assert qualification_reason(_reply("x", assoc="COLLABORATOR"), set()) == "assoc:COLLABORATOR"
    assert qualification_reason(_reply("x", login="alice", assoc="NONE"), {"alice"}) == "pr_author"
    assert qualification_reason(_reply("x", assoc="NONE"), set(), {"bob"}) == "excluded:non-qualifying"
    assert qualification_reason(_reply("x", login="bob", assoc="NONE"), set(), {"bob"}) == "review_author"
    assert qualification_reason(_reply("x", bot="Bot", login="ci[bot]"), set()) == "excluded:bot"
    assert classify_reply(_reply("Good catch.\n\n   \nApplied in the next commit.")) == "accepted"
