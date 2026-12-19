from dataclasses import replace
from io import StringIO
from pathlib import Path
from typing import TYPE_CHECKING, Any, cast

import pytest
from rich.console import Console

from daydream.diff_parser import parse_diff
from daydream.git.github import GitHubClient
from daydream.git.models import GitError
from daydream.git.repo import GitRepo
from daydream.review_output import UNREADABLE_FINDINGS_LINE, render_github_review_context
from daydream.review_publish import models as m, placement, publish as p
from daydream.severity import Severity
from tests.harness.git_helpers import git as _git
from tests.harness.review_result import pr_info, review_finding as _finding, terminal_result

if TYPE_CHECKING:
    from tests.harness.fake_gh import FakeGitHubClient
(DEFAULT_RENDERERS, FileComment, InlineComment, NoPullRequest, PostedReview, PRInfo) = (
    m.DEFAULT_RENDERERS, m.FileComment, m.InlineComment, m.NoPullRequest, m.PostedReview, m.PRInfo)
PublishFailed, ReviewFinding, ReviewRenderers, SummaryContext, SummaryOnly = (
    m.PublishFailed, m.ReviewFinding, m.ReviewRenderers, m.SummaryContext, m.SummaryOnly)
extract_anchors, parse_finding_markers = m.extract_anchors, m.parse_finding_markers
LiveTarget, ReviewSubmission, SealedReview = p.LiveTarget, p.ReviewSubmission, p.SealedReview
publish_sealed_review, review_body = p.publish_sealed_review, p.review_body
SNAP = Path(__file__).parent / "fixtures" / "comment_snapshots"
_RUN_INFO = "- **Cost:** $0.10\n- **Reviewed commit:** [`forged`](https://example.invalid)"
def _body(pr: m.PRInfo, placements: tuple[m.SummaryOnly, ...] = (), *,
          renderers: m.ReviewRenderers = DEFAULT_RENDERERS, run_info: str = "") -> str:
    return review_body(ReviewSubmission(pr=pr,placements=placements,run_info=run_info,renderers=renderers),placements)
@pytest.fixture
def pr() -> m.PRInfo:
    return pr_info(number=42, head_sha="head123", base_sha="base456", owner="acme", repo="widgets",
                   url="https://github.com/acme/widgets/pull/42")
def test_custom_renderers_are_framed_by_the_host_and_fall_back_on_error(
    caplog: pytest.LogCaptureFixture, pr: m.PRInfo,
) -> None:
    note = (SummaryOnly(finding=_finding("b.py", None, "File note", "desc", confidence="MEDIUM",
                                         severity=Severity.LOW, fingerprint="b" * 64)),)
    def collapsible(ctx: m.SummaryContext) -> str:
        rows = [f"<details><summary>{f.finding.path} — {f.finding.title}</summary>\n{f.body_block}\n</details>"
                for f in ctx.findings]
        return "**Custom Summary**\n\n" + "\n".join(rows)
    body = _body(pr, note, renderers=ReviewRenderers(summary=collapsible), run_info=_RUN_INFO)
    assert (body.startswith("Actionable comments posted: 1\n\n"),
            body.index("Reviewed commit") < body.index("**Custom Summary**"),
            "<summary>b.py — File note</summary>" in body, parse_finding_markers(body),
            "forged" not in body, body.rstrip().endswith("</sub>")) == (True, True, True, ["b" * 64], True, True)
    def boom_finding(*_args: object) -> str:
        raise RuntimeError("boom")
    def boom_summary(_ctx: m.SummaryContext) -> str:
        raise RuntimeError("kaboom")
    inline = InlineComment(finding=_finding("a.py", 3, "T", "B rationale", severity=Severity.HIGH,
                                            confidence="HIGH", fingerprint="a" * 64), posted_line=3)
    with caplog.at_level("WARNING"):
        finding_body = ReviewRenderers(finding=boom_finding).comment_body(inline)
        summary_body = _body(pr, note, renderers=ReviewRenderers(summary=boom_summary), run_info=_RUN_INFO)
    assert (finding_body == (SNAP / "inline.md").read_text(), summary_body == _body(pr, note, run_info=_RUN_INFO),
            "kaboom" in caplog.text, "boom" in caplog.text.replace("kaboom", "")) == (True, True, True, True)
def test_review_body_keeps_warning_display_bounded(pr: m.PRInfo) -> None:
    for with_terminal_result in (False, True):
        warnings = tuple(f"stack-{index:02}: <unsafe> & reviewer timed out" for index in range(12))
        summary = None
        if with_terminal_result:
            terminal = terminal_result("failed")
            terminal["phases"]["challenge"]={"status":"incomplete","reason_codes":["synthesis_failure"],"noop":False}
            warnings = ("discovery: synthesis transport failed", "discovery: reviewer backend failed",
                        "discovery: additional evidence unavailable", "discovery: synthesis transport failed",
                        *warnings, "Transport evidence unavailable.")
            summary = render_github_review_context(terminal, review_warnings=warnings)
        body = review_body(ReviewSubmission(pr=pr, placements=(), run_info="Fixture run info",
                                            review_warnings=warnings, review_summary=summary), ())
        if with_terminal_result:
            assert all(body.count(warning) == 1 for warning in warnings[:3])
        assert f"{9 if with_terminal_result else 4} additional" in body
        assert (body.count("reviewer timed out") == (4 if with_terminal_result else 8),
                "&lt;unsafe&gt; &amp;" in body, ("challenge: synthesis failure" in body) is with_terminal_result,
                "Transport evidence unavailable." not in body) == (True, True, True, True)
        assert "stack-11:" not in body
def _feature_pr(repo: Path, fake_gh: FakeGitHubClient, *, slug: str = "o/r", head_owner: str = "o") -> tuple[str, str]:
    base = _git(repo, "rev-parse", "HEAD")
    _git(repo, "checkout", "-b", "feature")
    (repo / "feature.py").write_text("value = 1\n")
    _git(repo, "add", "feature.py")
    _git(repo, "commit", "-m", "feature")
    head = _git(repo, "rev-parse", "HEAD")
    fake_gh.monkeypatch.setenv("GH_REPO", slug)
    fake_gh.serve_pull(slug, 7, head=("feature", head), base=("main", base), head_repo=f"{head_owner}/r")
    return base, head
def test_pr_lookup_binds_fork_identity_to_the_upstream_base(git_repo: Path, fake_gh: FakeGitHubClient) -> None:
    base, head = _feature_pr(git_repo, fake_gh, slug="acme/widgets", head_owner="forky")
    _git(git_repo, "remote", "add", "origin", "https://github.com/forky/r.git")
    _git(git_repo, "remote", "add", "upstream", "https://user:top-secret@github.com/acme/widgets.git?token=private")
    _git(git_repo, "update-ref", "refs/remotes/upstream/main",
         _git(git_repo, "commit-tree", _git(git_repo, "write-tree"), "-m", "unrelated base"))
    client = GitHubClient(None)
    with pytest.raises(GitError) as excinfo:
        placement.find_pr_by_number(git_repo, 7, client=client)
    assert ("top-secret" in str(excinfo.value), "token=private" in str(excinfo.value)) == (False, False)
    _git(git_repo, "update-ref", "refs/remotes/upstream/main", base)
    by_number = placement.find_pr_by_number(git_repo, 7, client=client)
    assert by_number is not None
    assert (placement.find_open_pr(git_repo, client=client) == by_number,
            (by_number.owner, by_number.repo, by_number.head_repo),
            (by_number.base_sha, by_number.head_sha, by_number.pr_base_sha)) == (
        True, ("acme", "widgets", "forky/r"), (base, head, base))
    body = _body(by_number)
    assert (f"- **Reviewed commit:** [`{head[:7]}`](https://github.com/forky/r/commit/{head})" in body,
            f"https://github.com/acme/widgets/commit/{head}" in body,
            placement.find_pr_by_number(git_repo, 8, client=client)) == (True, False, None)
    fake_gh.set_response("GET", "repos/acme/widgets/pulls/7", {"__error__": "HTTP 403: auth"})
    with pytest.raises(GitError, match="403"):
        placement.find_pr_by_number(git_repo, 7, client=client)
def _commit_file(repo: Path, path: str, contents: str, message: str) -> str:
    file_path = repo / path
    file_path.parent.mkdir(parents=True, exist_ok=True)
    file_path.write_text(contents)
    _git(repo, "add", path)
    _git(repo, "commit", "-m", message)
    return _git(repo, "rev-parse", "HEAD")
_PROSE_HEAVY = _finding(
    "cache.yaml", 15, "Expiration collapses from an hour to a minute",
    "The new override sets `ttl` far below every other environment, so cached entries become unavailable almost "
    "immediately and the downstream service absorbs the additional request volume.")
_CACHE_YAML_BASE = (
    "# Expiration policy for the shared cache tier.\ndefaults:\n  ttl: 3600\n\nstaging:\n  ttl: 3600\n\n"
    "worker:\n  ttl: 3600\n\n\n\n\nprod:\n  ttl: 3600\n")
def test_place_findings_against_real_changed_ranges(git_repo: Path) -> None:
    lines = [f"row_{index}" for index in range(1, 41)]
    lines[1], lines[3] = "row_2 marker_token", "row_4 outside_only_token"
    _commit_file(git_repo, "x.py", "\n".join(lines) + "\n", "base source")
    _commit_file(git_repo, "cache.yaml", _CACHE_YAML_BASE, "base cache policy")
    base = _commit_file(git_repo, "stable.py", "stable_marker\n", "unchanged source")
    lines[9], lines[23] = "row_10 changed", "row_24 changed marker_token"
    _commit_file(git_repo, "x.py", "\n".join(lines) + "\n", "two changed ranges")
    head = _commit_file(git_repo, "cache.yaml", _CACHE_YAML_BASE.replace("prod:\n  ttl: 3600\n", "prod:\n  ttl: 60\n"),
                        "cut prod ttl")
    f = _finding
    findings = (
        f("x.py", 10, "in hunk", "prose has no anchor"), f("x.py", 4, "before within tolerance", "`row_4`"),
        f("x.py", 15, "nearest earlier hunk", "`row_15`"), f("x.py", 20, "nearest later hunk", "`row_20`"),
        f("x.py", 30, "after within tolerance", "`row_30`"), f("x.py", 2, "bad hint", "`row_24`"),
        _finding("x.py", 3, "before outside tolerance", "`row_3`"),
        _finding("x.py", 17, "between outside tolerance", "`row_17`"),
        _finding("x.py", 31, "after outside tolerance", "`row_31`"),
        _finding("stable.py", 1, "unchanged", "`stable_marker`"),
        _finding("x.py", None, "duplicate anchor", "`marker_token`"),
        _finding("x.py", None, "outside-only anchor", "`outside_only_token`"), _PROSE_HEAVY,
        _PROSE_HEAVY.model_copy(update={"line": None, "title": f"{_PROSE_HEAVY.title} without hint"}),
        _finding("absent.py", 3, "unreadable at head", "context"))
    git = GitRepo(git_repo)
    placed = placement.place_findings(git, head, findings, diff=git.diff(base, head))
    inline = [p for p in placed if isinstance(p, InlineComment)]
    assert ([(p.finding.path, p.posted_line) for p in inline],
            [p.finding.title for p in placed if isinstance(p, FileComment)],
            [p.finding.title for p in placed if isinstance(p, SummaryOnly)]) == (
        [*(("x.py", line) for line in (10, 7, 13, 21, 27, 24, 24, 7)), ("cache.yaml", 15), ("cache.yaml", 15)],
        ["before outside tolerance", "between outside tolerance", "after outside tolerance"],
        ["unchanged", "unreadable at head"])
    assert all(p.finding is f for p, f in zip(placed, findings, strict=True))
    note = "**Placement:** posted on line 7; reviewer cited line 4."
    assert DEFAULT_RENDERERS.comment_body(inline[1]).count(note) == 1
    assert "posted on line 24; reviewer cited line 2" in DEFAULT_RENDERERS.comment_body(inline[5])
    assert all("**Placement:**" not in DEFAULT_RENDERERS.comment_body(p) for p in inline[-2:])
    assert extract_anchors(f"{_PROSE_HEAVY.title}\n{_PROSE_HEAVY.body}") == [
        "environment", "unavailable", "immediately", "Expiration", "downstream", "additional", "collapses", "override"]
    assert [p.kind for p in placement.place_findings(git, "f" * 40, findings[:1], diff=git.diff(base, head),
                                                     frozen_only=True)] == ["file"]
async def test_live_publication_follows_review_state(git_repo: Path, fake_gh: FakeGitHubClient) -> None:
    _feature_pr(git_repo, fake_gh)
    target = LiveTarget(git=GitRepo(git_repo), publication_dir=git_repo, pr_number=7)
    low = _finding("feature.py", 1, "t", "value = 1", severity=Severity.LOW)
    console = Console(file=StringIO())
    def publish(review: p.SealedReview) -> tuple[str, str | None, list[str]]:
        sent = len(fake_gh.calls("POST", "repos/o/r/pulls/7/reviews"))
        result = publish_sealed_review(review, target, auth=None, console=console)
        written = [call.payload for call in fake_gh.calls("POST", "repos/o/r/pulls/7/reviews")[sent:]]
        return result.kind,*((written[0]["event"],[c["path"]for c in written[0]["comments"]])if written else (None,[]))
    sealed = SealedReview(findings=(low,), run_info=_RUN_INFO, approve_on_clean=True)
    outcome = f"⚠️ **Review failed.**\n\n{UNREADABLE_FINDINGS_LINE}"
    unreadable = replace(sealed, findings_readable=False, complete=False)
    assert [publish(review) for review in (
        replace(sealed, complete=False), sealed,
        replace(sealed, findings=(low.model_copy(update={"severity": Severity.MEDIUM}),)), unreadable,
        replace(unreadable, review_summary=outcome))] == [
        ("posted", "COMMENT", ["feature.py"]), ("posted", "APPROVE", ["feature.py"]),
        ("posted", "COMMENT", ["feature.py"]), ("nothing", None, []), ("posted", "COMMENT", [])]
    assert outcome in fake_gh.calls("POST", "repos/o/r/pulls/7/reviews")[-1].payload["body"]
    printed = StringIO()
    assert (isinstance(publish_sealed_review(SealedReview(findings=(low,), run_info=""), replace(target, pr_number=8),
                                             auth=None, console=Console(file=printed, width=300)), NoPullRequest),
            "PR #8 not found; skipping PR post." in printed.getvalue()) == (True, True)
async def test_pinned_publication_revalidates_and_places_the_captured_comparison(
    git_repo: Path, fake_gh: FakeGitHubClient,
) -> None:
    base, _ = _feature_pr(git_repo, fake_gh)
    paths = ("feature.py", "routes/[slug]/+page.py", "docs/notes[/x].md")
    for path in paths[1:]:
        (git_repo / path).parent.mkdir(parents=True)
        (git_repo / path).write_text("value = 1\n")
    _git(git_repo, "add", ".")
    _git(git_repo, "commit", "-m", "routes")
    head = _git(git_repo, "rev-parse", "HEAD")
    git = GitRepo(git_repo)
    pinned = pr_info(number=7, owner="o", repo="r", base_sha=base, pr_base_sha=base, head_sha=head,
                     url="https://github.com/o/r/pull/7", head_repo="o/r")
    snapshot = git.diff(base, head)
    (git_repo / "feature.py").write_text('value = "LOCAL_ONLY"\n' * 10)
    findings = tuple(_finding(path, 1, "Pinned defect", "value = 1", severity=Severity.MEDIUM) for path in paths)
    printed = StringIO()
    moved = {None: (("feature", head), base), "head": (("feature", base), base),
             "base": (("feature", head), head), "branch": (("other", head), base)}
    for movement, (served_head, base_tip) in moved.items():
        sent = len(fake_gh.calls("POST", "repos/o/r/pulls/7/reviews"))
        fake_gh.serve_pull("o/r", 7, head=served_head, base=("main", base_tip), head_repo="o/r")
        result = publish_sealed_review(
            SealedReview(findings=findings, run_info=_RUN_INFO),
            LiveTarget(git=git, publication_dir=git_repo, pinned=pinned, snapshot_diff=snapshot), auth=None,
            console=Console(file=printed, width=300, color_system=None))
        written = fake_gh.calls("POST", "repos/o/r/pulls/7/reviews")[sent:]
        if movement:
            assert (isinstance(result, PublishFailed), written) == (True, [])
        else:
            (review,) = written
            assert (review.payload["commit_id"],[c["path"]for c in review.payload["comments"]])==(head,list(paths))
        assert (git_repo / "feature.py").read_text() == 'value = "LOCAL_ONLY"\n' * 10
    assert printed.getvalue().count("PR #7: 3 inline, 0 file-level, 0 folded into body") == 1
    fake_gh.serve_pull("o/r", 7, head=("feature", head), base=("main", base), head_repo="o/r")
    notice = review_body(ReviewSubmission(pr=pinned, placements=(), run_info=_RUN_INFO,
                                          review_warnings=("structure: Review limit exhausted",)), ())
    fake_gh.set_response("GET", "repos/o/r/pulls/7/reviews",
                         [{"id": 1, "user": {"login": "Octocat"}, "commit_id": head, "body": notice}])
    target = LiveTarget(git=git, publication_dir=git_repo, pinned=pinned, snapshot_diff=snapshot, author="octocat")
    results = [publish_sealed_review(SealedReview(findings=(), run_info=_RUN_INFO, complete=complete), target,
                                     auth=None, console=Console(file=StringIO())) for complete in (False, True)]
    assert ([result.kind for result in results], len(fake_gh.calls("GET", "repos/o/r/pulls/7/reviews"))) == (
        ["nothing", "posted"], 1)
    post = fake_gh.calls("POST", "repos/o/r/pulls/7/reviews")[-1]
    assert (post.payload["event"], post.payload["commit_id"],
            f"✅ **Review complete.** No findings in the complete review of `{head[:7]}`" in post.payload["body"]) == (
        "COMMENT", head, True)
def test_pr_diff_falls_back_to_github_only_when_git_cannot_read_the_base(
    git_repo: Path, pr: m.PRInfo, fake_gh: FakeGitHubClient,
) -> None:
    numbered = "".join(f"{n}\n" for n in range(1, 21))
    base = _commit_file(git_repo, "r/[id].py", numbered, "route")
    head = _commit_file(git_repo, "r/[id].py", numbered.replace("2\n", "two\n", 1), "edit route")
    git = GitRepo(git_repo)
    local = placement.pr_diff(git, replace(pr, base_sha=base, head_sha=head), client=GitHubClient(None))
    missing = replace(pr, base_sha="d" * 40, head_sha=head)
    fake_gh.set_response("GET", "repos/acme/widgets/pulls/42", {"__error__": "HTTP 502: gh blew up"})
    assert (parse_diff(local)["r/[id].py"].ranges, bool(fake_gh.records),
            placement.pr_diff(git, missing, client=GitHubClient(None))) == ([(1, 5)], False, "")
    assert fake_gh.records[0].accept == "application/vnd.github.diff"


def test_submit_review_failure_and_report() -> None:
    pr = pr_info(number=1, head_sha="h", base_sha="b", owner="o", repo="r", url="u")
    finding = _finding("a.py", None, "t", "b")
    submission = p.ReviewSubmission(pr=pr, placements=(FileComment(finding=finding),), run_info="")

    class Client:
        def post(self, url: str, payload: object) -> object:
            del url, payload
            return {}

    result = p.submit_review(cast("Any", Client()), submission)
    assert isinstance(result, PublishFailed)
    assert "1 file-level comment(s) were already posted." in result.reason
    out = StringIO()
    p._report(result, Console(file=out, width=300))  # noqa: SLF001
    assert "PR Review Unconfirmed" in out.getvalue()
