"""CLI bootstrap uses local identity before any authenticated GitHub request."""
import asyncio
import json
import os
from typing import TYPE_CHECKING, Any, cast

import jwt as pyjwt
import pytest
from cryptography.hazmat.primitives import serialization

from daydream import cli
from daydream.committed_review import CommittedReviewRequest, run_committed_review
from daydream.evidence.models import RUN_DOCUMENT_NAME
from daydream.review_profile import build_default_profile
from daydream.review_publish.models import finding_marker
from daydream.run_spec import RunSpec
from tests.harness.dataset import read_runs
from tests.harness.git_helpers import bare_remote, generate_rsa_pem, git
from tests.harness.stub_backend import StubBackend
from tests.harness.trajectory import read_trajectory

if TYPE_CHECKING:
    from pathlib import Path

    from cryptography.hazmat.primitives.asymmetric import rsa

    from tests.harness.fake_gh import FakeGitHubClient
_TOKEN, _AMBIENT = "ghs_scoped_installation_test_token", "ghp_unusable_ambient_test_token"
@pytest.fixture
def gh(fake_gh: FakeGitHubClient, feature_branch_repo: Path, monkeypatch: pytest.MonkeyPatch) -> FakeGitHubClient:
    fake_gh.set_response("GET", "app/installations", [
        {"id": 99, "account": {"login": "another-owner"}, "app_slug": "unrelated-app"},
        {"id": 71, "account": {"login": "AcMe"}, "app_slug": "review-app"}])
    fake_gh.set_response("POST", "app/installations/71/access_tokens", {"token": _TOKEN,
                         "expires_at": "2099-01-01T00:00:00Z"})
    fake_gh.set_response("GET", "user", {"login": "ambient-user"})
    fake_gh.serve_open_pr(feature_branch_repo)
    monkeypatch.delenv("GH_REPO", raising=False)
    monkeypatch.delenv("GH_HOST", raising=False)
    monkeypatch.setenv("GH_TOKEN", _AMBIENT)
    monkeypatch.setenv("GITHUB_TOKEN", "ambient-alternate-token")
    monkeypatch.setenv("DAYDREAM_APP_ID", "42")
    monkeypatch.setenv("DAYDREAM_APP_PRIVATE_KEY", generate_rsa_pem())
    monkeypatch.setattr("daydream.run_session.create_backend", lambda *_a, **_kw: StubBackend(feature_branch_repo))
    return fake_gh
def _run(repo: Path, trajectory: Path, *flags: str) -> int | str | None:
    capture = () if "--capture-data" in flags else ("--no-capture-data",)
    with pytest.raises(SystemExit) as result:
        cli.main([str(repo), "--non-interactive", "--trajectory", str(trajectory), *capture, *flags])
    return result.value.code
def _assert_app_requests(gh: FakeGitHubClient) -> None:
    listing, exchange = gh.records[:2]
    public = cast("rsa.RSAPublicKey", serialization.load_pem_private_key(
        os.environ["DAYDREAM_APP_PRIVATE_KEY"].encode(), password=None).public_key())
    for record in (listing, exchange):
        decoded = pyjwt.decode(record.token or "", public, algorithms=["RS256"])
        assert (decoded["iss"], decoded["exp"] - decoded["iat"]) == ("42", 600)
    assert ((listing.method, listing.endpoint), (exchange.method, exchange.endpoint, exchange.payload),
            all(r.token not in (_AMBIENT, "ambient-alternate-token") for r in gh.records),
            (os.environ["GH_TOKEN"], os.environ["GITHUB_TOKEN"])) == (
        ("GET", "app/installations"), ("POST", "app/installations/71/access_tokens", {"repositories": ["widgets"]}),
        True, (_AMBIENT, "ambient-alternate-token"))
@pytest.mark.parametrize("bad_key", [False, True], ids=["refused-exchange", "invalid-key"])
def test_cli_app_failure_aborts_redacted_without_ambient_fallback(
    feature_branch_repo: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, gh: FakeGitHubClient,
    capsys: pytest.CaptureFixture[str], *, bad_key: bool,
) -> None:
    git(feature_branch_repo, "remote", "add", "origin", "https://github.com/acme/widgets.git")
    secret = "malformed-private-key-secret" if bad_key else "ghs_sensitive_installation_response_token"
    if bad_key:
        monkeypatch.setenv("DAYDREAM_APP_PRIVATE_KEY", secret)
    else:
        gh.set_response("POST", "app/installations/71/access_tokens", {"__error__": secret})
    assert _run(feature_branch_repo, tmp_path / RUN_DOCUMENT_NAME, "--comment", "--verbose") == 1
    output = "".join(capsys.readouterr())
    assert ("App token resolution failed" in output, secret in output,
            not (feature_branch_repo / ".review-output.md").exists()) == (True, False, True)
    if bad_key:
        assert gh.records == []
    else:
        _assert_app_requests(gh)
def test_cli_without_app_records_the_selected_repository_using_the_ambient_token(
    feature_branch_repo: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, gh: FakeGitHubClient,
) -> None:
    monkeypatch.delenv("DAYDREAM_APP_ID")
    monkeypatch.delenv("DAYDREAM_APP_PRIVATE_KEY")
    git(feature_branch_repo, "remote", "add", "origin", "https://github.com/contributor/widgets.git")
    git(feature_branch_repo, "remote", "add", "upstream", "https://github.com/acme/widgets.git")
    output = tmp_path / RUN_DOCUMENT_NAME
    assert _run(feature_branch_repo, output, "--review", "--base", "main") == 0
    assert read_trajectory(output)["extra"]["pr_repo"] == "acme/widgets"
    assert (feature_branch_repo / ".review-output.md").is_file()
    assert not gh.calls("POST", "app/installations/71/access_tokens")
    assert {record.token for record in gh.records} == {_AMBIENT}
def _push_requested_branch(repo: Path, tmp_path: Path, gh: FakeGitHubClient) -> tuple[str, str, str]:
    current_head, base = git(repo, "rev-parse", "HEAD"), git(repo, "rev-parse", "main")
    git(repo, "checkout", "-b", "requested", "main")
    (repo / "main.py").write_text("def hello(): return 'galaxy'\n")
    (repo / "table.py").write_text("".join(f"VALUE_{number} = {number}\n" for number in range(1001)))
    git(repo, "add", "main.py", "table.py")
    git(repo, "commit", "-m", "requested branch change")
    requested_head = git(repo, "rev-parse", "HEAD")
    git(repo, "checkout", "feature")
    remote = bare_remote(tmp_path / "origin.git")
    git(repo, "remote", "add", "origin", str(remote))
    git(repo, "push", "origin", "main", "feature", "requested")
    pulls = [gh.serve_pull("acme/widgets", number, head=(ref, head), base=("main", base), head_repo="acme/widgets")
             for number, ref, head in ((73, "requested", requested_head), (7, "feature", current_head))]
    gh.set_response("GET", "repos/acme/widgets/pulls", pulls)
    return current_head, base, requested_head
def test_cli_requested_branch_ignores_current_checkout_pr(
    feature_branch_repo: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, gh: FakeGitHubClient,
) -> None:
    repo = feature_branch_repo
    monkeypatch.setenv("GH_REPO", "acme/widgets")
    current_head, base, requested_head = _push_requested_branch(repo, tmp_path, gh)
    stub = StubBackend(repo)
    stub.review_claims = [
        {"title": "Sample issue", "file": "main.py", "line": 1, "severity": "high"},
        {"title": "Removed return", "file": "main.py", "line": 2, "side": "old", "severity": "low"}]
    monkeypatch.setattr("daydream.run_session.create_backend", lambda *_a, **_kw: stub)
    output, store = tmp_path / RUN_DOCUMENT_NAME, tmp_path / "records"
    assert _run(repo, output, "--comment", "--branch", "requested", "--base", "main", "--approve-on-clean",
                "--capture-data", "--dataset-store", str(store)) == 0
    assert read_trajectory(output)["extra"]["pr_number"] == 73
    sealed = json.loads((repo / ".daydream/deep/committed-review.json").read_text())
    assert (sealed["subject"]["head_sha"], sealed["terminal_result"]["analysis_state"],
            [a["kind"] for a in sealed["attempts"]]) == (requested_head, "complete", ["discovery", "challenge"])
    _assert_tiered_limits(sealed)
    assert "**Severity:** high" in (repo / ".daydream/deep/review-output.md").read_text()
    inline, on_file = _assert_publication(gh, requested_head)
    (captured,) = read_runs(store)
    items = captured["findings"]["value"]["items"]
    assert ([(i["description"], i["line"], i["severity"]) for i in items], finding_marker(items[0]["fingerprint"])
            in inline["body"], finding_marker(items[1]["fingerprint"]) in on_file["body"],
            [i["item_uid"] for i in items] == [f["item_uid"] for f in sealed["findings"]],
            captured["findings"]["value"]["terminal_coverage"] == sealed["terminal_result"],
            gh.calls("POST", "repos/acme/widgets/pulls/7/reviews") == []) == ([
                ("Sample issue", 1, "high"), ("Removed return", None, "low")], True, True, True, True, True)
    _assert_app_requests(gh)
    assert {c.token for c in gh.calls("GET", "repos/acme/widgets/pulls")} == {_TOKEN}
    assert (git(repo, "branch", "--show-current"), git(repo, "rev-parse", "HEAD")) == ("feature", current_head)
    _assert_standalone_plan_matches(repo, base, sealed)
def _assert_tiered_limits(sealed: dict[str, Any]) -> None:
    pipeline = build_default_profile().pipeline
    window = min(pipeline.reviewer_investigation_budget_s * 3 + 120, pipeline.review_wall_budget_s * 3)
    limits = sealed["settings"]["limits"]
    assert ((limits["scale"], limits["tool_calls"], limits["effective_tool_calls"]),
            (limits["effective_investigation_s"], limits["protected_finalization_s"]),
            [(f["title"], f["payload"]["line"]) for f in sealed["findings"]]) == (
        (3, pipeline.reviewer_tool_call_budget, 3 * pipeline.reviewer_tool_call_budget),
        (pytest.approx(window - 120), 120), [("Sample issue", 1), ("Removed return", 2)])
def _assert_publication(gh: FakeGitHubClient, head: str) -> tuple[dict[str, Any], dict[str, Any]]:
    (review,) = gh.calls("POST", "repos/acme/widgets/pulls/73/reviews")
    (inline,) = review.payload["comments"]
    (on_file,) = [c.payload for c in gh.calls("POST", "repos/acme/widgets/pulls/73/comments")]
    assert ((review.payload["commit_id"], review.payload["event"],
             "- **Severity:** 1 high, 1 low" in review.payload["body"],
             "Verify Recommendations" in review.payload["body"]), (inline["path"], inline["line"],
             "**Severity:** high" in inline["body"]), (sorted(on_file), on_file["path"], on_file["subject_type"],
             "**Removed return**" in on_file["body"], "**Severity:** low" in on_file["body"])) == (
        (head, "COMMENT", True, False), ("main.py", 1, True),
        (["body", "commit_id", "path", "subject_type"], "main.py", "file", True, True))
    return inline, on_file
def _assert_standalone_plan_matches(repo: Path, base: str, sealed: dict[str, Any]) -> None:
    git(repo, "checkout", "requested")
    standalone: dict[str, Any] = asyncio.run(
        run_committed_review(CommittedReviewRequest(repo, base, spec=RunSpec()))).to_dict()
    unbound = {"historical_context", "limits"}
    assert (standalone["settings"]["limits"] == pytest.approx(sealed["settings"]["limits"]),
            {k: v for k, v in standalone["settings"].items() if k not in unbound} == {
                k: v for k, v in sealed["settings"].items() if k not in unbound},
            [(a["kind"], a["allocation"]) for a in standalone["attempts"]] == [
                (a["kind"], a["allocation"]) for a in sealed["attempts"]]) == (True, True, True)
