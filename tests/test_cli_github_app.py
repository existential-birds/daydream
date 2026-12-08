"""CLI bootstrap uses local identity before any authenticated GitHub request.

Real Git, CLI event loop, workspace, JWT signing and artifacts; only GitHub's
subprocess transport and the model Backend are fake.
"""

from __future__ import annotations

import asyncio
import json
import os
from dataclasses import dataclass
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
from tests.harness.git_helpers import bare_remote, git
from tests.harness.github import generate_rsa_pem
from tests.harness.stub_backend import StubBackend
from tests.harness.trajectory import read_trajectory

if TYPE_CHECKING:
    from pathlib import Path

    from cryptography.hazmat.primitives.asymmetric import rsa

    from tests.harness.fake_gh import FakeGh

_TOKEN = "ghs_scoped_installation_test_token"
_AMBIENT = "ghp_unusable_ambient_test_token"


@dataclass
class _Transport:
    gh: FakeGh


@pytest.fixture
def transport(fake_gh: FakeGh, feature_branch_repo: Path, monkeypatch: pytest.MonkeyPatch) -> _Transport:
    fake_gh.set_response(
        "GET",
        "app/installations",
        [
            {"id": 99, "account": {"login": "another-owner"}, "app_slug": "unrelated-app"},
            {"id": 71, "account": {"login": "AcMe"}, "app_slug": "review-app"},
        ],
    )
    fake_gh.set_response(
        "POST",
        "app/installations/71/access_tokens",
        {
            "token": _TOKEN,
            "expires_at": "2099-01-01T00:00:00Z",
        },
    )
    fake_gh.set_response("GET", "user", {"login": "ambient-user"})
    fake_gh.serve_open_pr(feature_branch_repo)
    for name in ("GH_REPO", "GH_HOST", "DAYDREAM_APP_ID", "DAYDREAM_APP_PRIVATE_KEY"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("GH_TOKEN", _AMBIENT)
    monkeypatch.setenv("GITHUB_TOKEN", "ambient-alternate-token")
    monkeypatch.setenv("DAYDREAM_APP_ID", "42")
    monkeypatch.setenv("DAYDREAM_APP_PRIVATE_KEY", generate_rsa_pem())
    monkeypatch.setattr("daydream.run_session.create_backend", lambda *_a, **_kw: StubBackend(feature_branch_repo))
    return _Transport(fake_gh)


def _run(repo: Path, trajectory: Path, *flags: str) -> int | str | None:
    with pytest.raises(SystemExit) as result:
        cli.main(
            [
                str(repo),
                "--non-interactive",
                "--trajectory",
                str(trajectory),
                *(() if "--capture-data" in flags else ("--no-capture-data",)),
                *flags,
            ]
        )
    return result.value.code


def _assert_app_requests(transport: _Transport) -> None:
    """The App JWT lists installations and mints a widgets-scoped token; nothing uses ambient credentials."""
    listing, exchange = transport.gh.records[:2]
    assert (listing["method"], listing["endpoint"]) == ("GET", "app/installations")
    assert (exchange["method"], exchange["endpoint"]) == ("POST", "app/installations/71/access_tokens")
    assert exchange["payload"] == {"repositories": ["widgets"]}
    private_key = serialization.load_pem_private_key(os.environ["DAYDREAM_APP_PRIVATE_KEY"].encode(), password=None)
    # Each request mints its own JWT, so two straddling a second boundary differ only in their times.
    for record in (listing, exchange):
        decoded = pyjwt.decode(
            record["token"], cast("rsa.RSAPublicKey", private_key.public_key()), algorithms=["RS256"]
        )
        assert decoded["iss"] == "42"
        assert decoded["exp"] - decoded["iat"] == 600
    assert all(record.get("token") not in (_AMBIENT, "ambient-alternate-token") for record in transport.gh.records)
    assert os.environ["GH_TOKEN"] == _AMBIENT
    assert os.environ["GITHUB_TOKEN"] == "ambient-alternate-token"


def test_cli_app_failure_is_redacted_without_ambient_fallback(
    feature_branch_repo: Path,
    tmp_path: Path,
    transport: _Transport,
    capsys: pytest.CaptureFixture[str],
) -> None:
    git(feature_branch_repo, "remote", "add", "origin", "https://github.com/acme/widgets.git")
    secret = "ghs_sensitive_installation_response_token"
    transport.gh.set_response("POST", "app/installations/71/access_tokens", {"__error__": secret})

    assert _run(feature_branch_repo, tmp_path / RUN_DOCUMENT_NAME, "--comment", "--verbose") == 1

    captured = capsys.readouterr()
    assert "App token resolution failed" in captured.out + captured.err
    assert secret not in captured.out + captured.err
    _assert_app_requests(transport)
    assert not (feature_branch_repo / ".review-output.md").exists()


def test_cli_invalid_app_key_aborts_without_exposing_secret(
    feature_branch_repo: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    transport: _Transport,
    capsys: pytest.CaptureFixture[str],
) -> None:
    git(feature_branch_repo, "remote", "add", "origin", "https://github.com/acme/widgets.git")
    secret = "malformed-private-key-secret"
    monkeypatch.setenv("DAYDREAM_APP_PRIVATE_KEY", secret)

    assert _run(feature_branch_repo, tmp_path / RUN_DOCUMENT_NAME, "--comment", "--verbose") == 1

    captured = capsys.readouterr()
    assert "App token resolution failed" in captured.out + captured.err
    assert secret not in captured.out + captured.err
    assert transport.gh.records == []
    assert not (feature_branch_repo / ".review-output.md").exists()


def test_cli_without_app_records_the_selected_repository_using_the_ambient_token(
    feature_branch_repo: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    transport: _Transport,
) -> None:
    """Without App credentials the run records the locally selected base repository and calls GitHub
    only with the ambient token (remote-order selection is proven in test_git_repository_resolution)."""
    monkeypatch.delenv("DAYDREAM_APP_ID")
    monkeypatch.delenv("DAYDREAM_APP_PRIVATE_KEY")
    git(feature_branch_repo, "remote", "add", "origin", "https://github.com/contributor/widgets.git")
    git(feature_branch_repo, "remote", "add", "upstream", "https://github.com/acme/widgets.git")
    output = tmp_path / RUN_DOCUMENT_NAME

    assert _run(feature_branch_repo, output, "--review", "--base", "main") == 0

    assert read_trajectory(output)["extra"]["pr_repo"] == "acme/widgets"
    assert (feature_branch_repo / ".review-output.md").is_file()
    assert not transport.gh.calls("POST", "app/installations/71/access_tokens")
    assert {record["token"] for record in transport.gh.records} == {_AMBIENT}


def _push_requested_branch(repo: Path, tmp_path: Path, transport: _Transport) -> tuple[str, str, str]:
    """Push a ``requested`` branch beside the checked-out ``feature``, each with its own open PR."""
    current_head = git(repo, "rev-parse", "HEAD")
    base = git(repo, "rev-parse", "main")
    git(repo, "checkout", "-b", "requested", "main")
    (repo / "main.py").write_text("def hello(): return 'galaxy'\n")
    # Over 1,000 changed lines: the second diff tier, which every route scales the allowances by.
    (repo / "table.py").write_text("".join(f"VALUE_{number} = {number}\n" for number in range(1001)))
    git(repo, "add", "main.py", "table.py")
    git(repo, "commit", "-m", "requested branch change")
    requested_head = git(repo, "rev-parse", "HEAD")
    git(repo, "checkout", "feature")
    remote = bare_remote(tmp_path / "origin.git")
    git(repo, "remote", "add", "origin", str(remote))
    git(repo, "push", "origin", "main", "feature", "requested")
    pulls = [
        transport.gh.serve_pull("acme/widgets", number, head=(ref, head), base=("main", base), head_repo="acme/widgets")
        for number, ref, head in ((73, "requested", requested_head), (7, "feature", current_head))
    ]
    transport.gh.set_response("GET", "repos/acme/widgets/pulls", pulls)
    return current_head, base, requested_head


def test_cli_requested_branch_ignores_current_checkout_pr(
    feature_branch_repo: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    transport: _Transport,
) -> None:
    """CLI branch selection must bind capture and publication before detached review.

    Direct runner tests omit CLI provenance discovery, which can otherwise turn
    the current checkout's different PR into an explicit target for this run.
    """
    repo = feature_branch_repo
    monkeypatch.setenv("GH_REPO", "acme/widgets")
    current_head, base, requested_head = _push_requested_branch(repo, tmp_path, transport)
    stub = StubBackend(repo)
    # The second claim sits on a line that only the base side has.
    stub.review_claims = [
        {"title": "Sample issue", "file": "main.py", "line": 1, "severity": "high"},
        {"title": "Removed return", "file": "main.py", "line": 2, "side": "old", "severity": "low"},
    ]
    monkeypatch.setattr("daydream.run_session.create_backend", lambda *_a, **_kw: stub)
    output = tmp_path / RUN_DOCUMENT_NAME
    store = tmp_path / "records"
    assert (
        _run(
            repo,
            output,
            "--comment",
            "--branch",
            "requested",
            "--base",
            "main",
            "--approve-on-clean",
            "--capture-data",
            "--dataset-store",
            str(store),
        )
        == 0
    )

    assert read_trajectory(output)["extra"]["pr_number"] == 73
    # The sealed review, not the fake, attests which commit discovery and its fresh challenge analyzed.
    sealed = json.loads((repo / ".daydream/deep/committed-review.json").read_text())
    assert sealed["subject"]["head_sha"] == requested_head
    assert [attempt["kind"] for attempt in sealed["attempts"]] == ["discovery", "challenge"]
    assert sealed["terminal_result"]["analysis_state"] == "complete"
    _assert_tiered_limits(sealed)
    assert "**Severity:** high" in (repo / ".daydream/deep/review-output.md").read_text()
    inline, on_file = _assert_publication(transport, requested_head)
    # Capture and publication read the same canonical items, so they agree on each identity and line.
    (captured,) = read_runs(store)
    items = captured["findings"]["value"]["items"]
    assert [(item["description"], item["line"], item["severity"]) for item in items] == [
        ("Sample issue", 1, "high"),
        ("Removed return", None, "low"),
    ]
    assert finding_marker(items[0]["fingerprint"]) in inline["body"]
    assert finding_marker(items[1]["fingerprint"]) in on_file["body"]
    assert [item["item_uid"] for item in items] == [finding["item_uid"] for finding in sealed["findings"]]
    assert captured["findings"]["value"]["terminal_coverage"] == sealed["terminal_result"]
    assert not transport.gh.calls("POST", "repos/acme/widgets/pulls/7/reviews")
    _assert_app_requests(transport)
    # Branch PR discovery uses the session's minted authentication.
    lookups = [call.token for call in transport.gh.calls("GET", "repos/acme/widgets/pulls")]
    assert lookups
    assert set(lookups) == {_TOKEN}
    assert git(repo, "branch", "--show-current") == "feature"
    assert git(repo, "rev-parse", "HEAD") == current_head
    _assert_standalone_plan_matches(repo, base, sealed)


def _assert_tiered_limits(sealed: dict[str, Any]) -> None:
    # The tier triples the default profile's allowances and its wall; review work stops before the
    # reserved finalization time.
    pipeline = build_default_profile().pipeline
    window = min(pipeline.reviewer_investigation_budget_s * 3 + 120, pipeline.review_wall_budget_s * 3)
    limits = sealed["settings"]["limits"]
    assert (limits["scale"], limits["tool_calls"], limits["effective_tool_calls"]) == (
        3,
        pipeline.reviewer_tool_call_budget,
        3 * pipeline.reviewer_tool_call_budget,
    )
    assert limits["effective_investigation_s"] == pytest.approx(window - 120)
    assert limits["protected_finalization_s"] == 120
    assert [(finding["title"], finding["payload"]["line"]) for finding in sealed["findings"]] == [
        ("Sample issue", 1),
        ("Removed return", 2),
    ]


def _assert_publication(transport: _Transport, head: str) -> tuple[dict[str, Any], dict[str, Any]]:
    """One head-bound COMMENT review with the inline finding; the old-side finding is placed on its file."""
    reviews = transport.gh.calls("POST", "repos/acme/widgets/pulls/73/reviews")
    assert len(reviews) == 1
    assert reviews[0].payload["commit_id"] == head
    # A high finding withholds the opted-in approval, and every comment shows the reviewer's severity.
    assert reviews[0].payload["event"] == "COMMENT"
    assert "- **Severity:** 1 high, 1 low" in reviews[0].payload["body"]
    # Run details never name a recommendation verification this review-only run never made.
    assert "Verify Recommendations" not in reviews[0].payload["body"]
    (inline,) = reviews[0].payload["comments"]
    assert (inline["path"], inline["line"]) == ("main.py", 1)
    assert "**Severity:** high" in inline["body"]
    # The old-side line is never offered as a head line: that finding is placed on the file, text intact.
    (on_file,) = [call.payload for call in transport.gh.calls("POST", "repos/acme/widgets/pulls/73/comments")]
    assert sorted(on_file) == ["body", "commit_id", "path", "subject_type"]
    assert (on_file["path"], on_file["subject_type"]) == ("main.py", "file")
    assert "**Removed return**" in on_file["body"]
    assert "**Severity:** low" in on_file["body"]
    return inline, on_file


def _assert_standalone_plan_matches(repo: Path, base: str, sealed: dict[str, Any]) -> None:
    # The standalone program plans the same change exactly as the flow's review step did.
    git(repo, "checkout", "requested")
    standalone: dict[str, Any] = asyncio.run(
        run_committed_review(CommittedReviewRequest(repo, base, spec=RunSpec()))).to_dict()
    # Durations carved from the monotonic clock differ by rounding alone.
    assert standalone["settings"]["limits"] == pytest.approx(sealed["settings"]["limits"])
    unbound = {"historical_context", "limits"}
    assert {key: value for key, value in standalone["settings"].items() if key not in unbound} == {
        key: value for key, value in sealed["settings"].items() if key not in unbound
    }
    assert [(attempt["kind"], attempt["allocation"]) for attempt in standalone["attempts"]] == [
        (attempt["kind"], attempt["allocation"]) for attempt in sealed["attempts"]
    ]
