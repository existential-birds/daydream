"""Review publication: rendering, PR identity, placement and the live publication route."""

from __future__ import annotations

from dataclasses import replace
from io import StringIO
from pathlib import Path
from typing import Any

import pytest
from rich.console import Console

from daydream.diff_parser import parse_diff
from daydream.git.github import GitHubClient
from daydream.git.models import GitError
from daydream.git.repo import GitRepo
from daydream.github_app import GitHubIdentity
from daydream.review_publish import placement
from daydream.review_publish.models import (
    FileComment,
    InlineComment,
    NoPullRequest,
    NothingToPost,
    PostedReview,
    PRInfo,
    PublishFailed,
    ReviewFinding,
    SummaryOnly,
    extract_anchors,
    parse_finding_markers,
)
from daydream.review_publish.publish import (
    DEFAULT_RENDERERS,
    LiveTarget,
    ReviewRenderers,
    ReviewSubmission,
    SealedReview,
    publish_sealed_review,
    review_body,
)
from daydream.review_reporting import UNREADABLE_FINDINGS_LINE, render_github_review_context
from daydream.run_context import InteractionPolicy, RunContext, bind_run_context
from daydream.severity import Severity
from tests.harness.fake_gh import FakeGh
from tests.harness.git_helpers import git as _git
from tests.harness.review_payload import payload_for, recording_submit
from tests.harness.review_profile import sample_pr
from tests.harness.review_result import review_coverage

SNAP = Path(__file__).parent / "fixtures" / "comment_snapshots"
_RUN_INFO = "- **Cost:** $0.10\n- **Reviewed commit:** [`forged`](https://example.invalid)"


def _finding(path: str = "a.py", line: int | None = 1, title: str = "t", body: str = "b", **extra: Any,
             ) -> ReviewFinding:
    return ReviewFinding(path=path, line=line, title=title, body=body, fingerprint=extra.pop("fingerprint", "f" * 64),
                         **extra)


@pytest.fixture
def pr() -> PRInfo:
    return sample_pr()


def test_custom_renderers_are_framed_by_the_host_and_fall_back_on_error(
    caplog: pytest.LogCaptureFixture, pr: PRInfo,
) -> None:
    """A working summary renderer is framed with host count, commit, markers and footer; it owns diagrams.

    A failing finding or summary renderer falls back to the built-in output and warns.
    """
    note = (SummaryOnly(finding=_finding("b.py", None, "File note", "desc", confidence="MEDIUM",
                                         severity=Severity.LOW, fingerprint="b" * 64)),)

    def collapsible(ctx: Any) -> str:
        rows = [f"<details><summary>{f.finding.path} — {f.finding.title}</summary>\n{f.body_block}\n</details>"
                for f in ctx.findings]
        return "**Custom Summary**\n\n" + "\n".join(rows)

    body = payload_for(pr, note, renderers=ReviewRenderers(summary=collapsible), run_info=_RUN_INFO)["body"]
    assert body.startswith("Actionable comments posted: 1\n\n")
    assert body.index("Reviewed commit") < body.index("**Custom Summary**")
    assert "<summary>b.py — File note</summary>" in body
    assert parse_finding_markers(body) == ["b" * 64]
    assert "forged" not in body  # only validated PR identity names the reviewed commit
    assert body.rstrip().endswith("</sub>")

    blocks = "<details><summary><h3>Flowchart</h3></summary>\nX\n</details>"
    seen: list[str | None] = []
    for keep in (True, False):
        def diagram_renderer(ctx: Any, keep: bool = keep) -> str:
            seen.append(ctx.diagrams)
            return f"**Custom**\n\n{ctx.diagrams}" if keep else "**Custom**"
        rendered = payload_for(pr, diagram_blocks=blocks, renderers=ReviewRenderers(summary=diagram_renderer),
                               run_info=_RUN_INFO)["body"]
        assert (blocks in rendered) is keep  # the host cannot restore blocks a renderer omits
    assert seen == [blocks, blocks]

    def boom_finding(finding: Any, ctx: Any) -> str:
        raise RuntimeError("boom")

    def boom_summary(ctx: Any) -> str:
        raise RuntimeError("kaboom")

    inline = InlineComment(finding=_finding("a.py", 3, "T", "B rationale", severity=Severity.HIGH,
                                            confidence="HIGH", fingerprint="a" * 64), posted_line=3)
    with caplog.at_level("WARNING"):
        finding_body = ReviewRenderers(finding=boom_finding).comment_body(inline)
        summary_body = payload_for(pr, note, renderers=ReviewRenderers(summary=boom_summary),
                                   run_info=_RUN_INFO)["body"]
    assert finding_body == (SNAP / "inline.md").read_text()
    assert summary_body == payload_for(pr, note, renderers=DEFAULT_RENDERERS, run_info=_RUN_INFO)["body"]
    assert "boom" in caplog.text and "kaboom" in caplog.text


def test_review_body_keeps_warning_display_bounded(pr: PRInfo) -> None:
    """Body assembly must not restore diagnoses omitted by the bounded summary."""
    for with_terminal_result in (False, True):
        warnings = tuple(f"stack-{index:02}: <unsafe> & reviewer timed out" for index in range(12))
        summary = None
        if with_terminal_result:
            coverage = review_coverage(scope_ids=("structural",), phases=("structural", "merge"))
            coverage.record_scope("structural", "failed", reasons=("backend_failure",))
            coverage.record_phase("structural", "failed", reasons=("synthesis_failure",))
            coverage.record_phase("merge", "failed", reasons=("synthesis_failure",))
            warnings = ("structural: synthesis transport failed", "structural: reviewer backend failed",
                        "structural: additional evidence unavailable", "structural: synthesis transport failed",
                        *warnings, "Transport evidence unavailable.")
            summary = render_github_review_context(coverage.finalize("failed"), review_warnings=warnings)
        body = review_body(ReviewSubmission(pr=pr, placements=(), run_info="Fixture run info",
                                            review_warnings=warnings, review_summary=summary), ())
        if with_terminal_result:
            for warning in warnings[:3]:
                assert body.count(warning) == 1
        assert body.count("reviewer timed out") == (4 if with_terminal_result else 8)
        assert f"{9 if with_terminal_result else 4} additional" in body
        assert "&lt;unsafe&gt; &amp;" in body
        assert ("merge: synthesis failure" in body) is with_terminal_result
        assert "stack-11:" not in body
        assert "Transport evidence unavailable." not in body


def _feature_pr(repo: Path, fake_gh: FakeGh, *, head_owner: str = "o") -> tuple[str, str]:
    """Commit a feature branch and serve it as PR #7; return (base, head)."""
    base = _git(repo, "rev-parse", "HEAD")
    _git(repo, "checkout", "-b", "feature")
    (repo / "feature.py").write_text("value = 1\n")
    _git(repo, "add", "feature.py")
    _git(repo, "commit", "-m", "feature")
    head = _git(repo, "rev-parse", "HEAD")
    fake_gh.serve_pr_view({"number": 7, "headRefOid": head, "headRefName": "feature", "baseRefName": "main",
                           "url": "https://github.com/o/r/pull/7",
                           "headRepository": {"name": "r", "nameWithOwner": f"{head_owner}/r"},
                           "headRepositoryOwner": {"login": head_owner}}, base_sha=base)
    return base, head


def test_pr_lookup_binds_fork_identity_to_the_upstream_base(git_repo: Path, fake_gh: FakeGh, pr: PRInfo) -> None:
    """Both lookup routes agree; a fork PR posts to the base repository but links its own commits.

    Base-remote matching never echoes remote credentials, and lookup failures are hard errors.
    """
    base, head = _feature_pr(git_repo, fake_gh, head_owner="forky")
    _git(git_repo, "remote", "add", "origin", "https://github.com/forky/r.git")
    _git(git_repo, "remote", "add", "upstream", "https://user:top-secret@github.com/acme/widgets.git?token=private")
    unrelated = _git(git_repo, "commit-tree", _git(git_repo, "write-tree"), "-m", "unrelated base")
    _git(git_repo, "update-ref", "refs/remotes/upstream/main", unrelated)
    fake_gh.set_response("repo-view", value="acme/widgets")
    client = GitHubClient(None)
    with pytest.raises(GitError) as excinfo:
        placement.find_pr_by_number(git_repo, 7, client=client)
    assert "top-secret" not in str(excinfo.value) and "token=private" not in str(excinfo.value)

    _git(git_repo, "update-ref", "refs/remotes/upstream/main", base)
    by_number = placement.find_pr_by_number(git_repo, 7, client=client)
    assert by_number is not None and placement.find_open_pr(git_repo, client=client) == by_number
    assert (by_number.owner, by_number.repo, by_number.head_repo) == ("acme", "widgets", "forky/r")
    assert (by_number.base_sha, by_number.head_sha, by_number.pr_base_sha) == (base, head, base)
    body = payload_for(by_number, renderers=DEFAULT_RENDERERS)["body"]
    assert f"- **Reviewed commit:** [`{head[:7]}`](https://github.com/forky/r/commit/{head})" in body
    assert f"https://github.com/acme/widgets/commit/{head}" not in body

    assert placement.find_pr_by_number(git_repo, 8, client=client) is None
    fake_gh.set_response("pr-view", value={"__error__": "HTTP 403: auth"})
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
    "The new override sets `ttl` far below every other environment, so cached "
    "entries become unavailable almost immediately and the downstream service "
    "absorbs the additional request volume.",
)
# `prod:`'s TTL drops on line 15; `ttl` occurs on four lines and `Expiration` sits on line 1, outside the hunk.
_CACHE_YAML_BASE = (
    "# Expiration policy for the shared cache tier.\n"
    "defaults:\n  ttl: 3600\n\nstaging:\n  ttl: 3600\n\nworker:\n  ttl: 3600\n"
    "\n\n\n\n"  # Earlier ttl hits stay outside prod's three-line diff context.
    "prod:\n  ttl: 3600\n"
)


def test_place_findings_against_real_changed_ranges(git_repo: Path) -> None:
    """A two-hunk diff owns tolerance, nearest-boundary, anchor search and non-inline placement."""
    lines = [f"row_{index}" for index in range(1, 41)]
    lines[1], lines[3] = "row_2 marker_token", "row_4 outside_only_token"
    _commit_file(git_repo, "x.py", "\n".join(lines) + "\n", "base source")
    _commit_file(git_repo, "cache.yaml", _CACHE_YAML_BASE, "base cache policy")
    base = _commit_file(git_repo, "stable.py", "stable_marker\n", "unchanged source")
    lines[9] = "row_10 changed"
    lines[23] = "row_24 changed marker_token"
    _commit_file(git_repo, "x.py", "\n".join(lines) + "\n", "two changed ranges")
    head = _commit_file(git_repo, "cache.yaml", _CACHE_YAML_BASE.replace("prod:\n  ttl: 3600\n",
                                                                         "prod:\n  ttl: 60\n"), "cut prod ttl")
    findings = (
        _finding("x.py", 10, "in hunk", "prose has no anchor"),
        _finding("x.py", 4, "before within tolerance", "`row_4`"),
        _finding("x.py", 15, "nearest earlier hunk", "`row_15`"),
        _finding("x.py", 20, "nearest later hunk", "`row_20`"),
        _finding("x.py", 30, "after within tolerance", "`row_30`"),
        _finding("x.py", 2, "bad hint", "`row_24`"),
        _finding("x.py", 3, "before outside tolerance", "`row_3`"),
        _finding("x.py", 17, "between outside tolerance", "`row_17`"),
        _finding("x.py", 31, "after outside tolerance", "`row_31`"),
        _finding("stable.py", 1, "unchanged", "`stable_marker`"),
        _finding("x.py", None, "duplicate anchor", "`marker_token`"),
        _finding("x.py", None, "outside-only anchor", "`outside_only_token`"),
        _PROSE_HEAVY,
        _PROSE_HEAVY.model_copy(update={"line": None, "title": f"{_PROSE_HEAVY.title} without hint"}),
        # A path Git cannot read at the head is left unplaced rather than failing the whole placement.
        _finding("absent.py", 3, "unreadable at head", "context"),
    )
    git = GitRepo(git_repo)
    placed = placement.place_findings(git, head, findings, diff=git.diff(base, head))
    inline = [p for p in placed if isinstance(p, InlineComment)]
    assert [(p.finding.path, p.posted_line) for p in inline] == [
        *(("x.py", line) for line in (10, 7, 13, 21, 27, 24, 24, 7)), ("cache.yaml", 15), ("cache.yaml", 15)]
    assert [p.finding.title for p in placed if isinstance(p, FileComment)] == [
        "before outside tolerance", "between outside tolerance", "after outside tolerance"]
    assert [p.finding.title for p in placed if isinstance(p, SummaryOnly)] == ["unchanged", "unreadable at head"]
    assert all(p.finding is f for p, f in zip(placed, findings, strict=True))  # placement never rewrites
    note = "**Placement:** posted on line 7; reviewer cited line 4."
    assert DEFAULT_RENDERERS.comment_body(inline[1]).count(note) == 1
    assert "posted on line 24; reviewer cited line 2" in DEFAULT_RENDERERS.comment_body(inline[5])
    assert all("**Placement:**" not in DEFAULT_RENDERERS.comment_body(p) for p in inline[-2:])
    # Default anchor ordering feeds persisted fingerprints; rationale prose still crowds `ttl` out of the cap.
    assert extract_anchors(f"{_PROSE_HEAVY.title}\n{_PROSE_HEAVY.body}") == [
        "environment", "unavailable", "immediately", "Expiration", "downstream", "additional", "collapses", "override",
    ]
    # Frozen placement from the captured diff alone never reads head objects.
    assert [p.kind for p in placement.place_findings(git, "f" * 40, findings[:1], diff=git.diff(base, head),
                                                     frozen_only=True)] == ["file"]


async def test_live_publication_follows_review_state(
    monkeypatch: pytest.MonkeyPatch, git_repo: Path, fake_gh: FakeGh,
) -> None:
    """Approval gating, unreadable findings, diagram-only reviews and the missing-PR route."""
    _feature_pr(git_repo, fake_gh)
    fake_gh.set_response("repo-view", value="o/r")
    captured: dict[str, ReviewSubmission] = {}
    monkeypatch.setattr("daydream.review_publish.publish.submit_review", recording_submit(captured))
    target = LiveTarget(git=GitRepo(git_repo), publication_dir=git_repo, pr_number=7, interactive=False)
    low = _finding("feature.py", 1, "t", "value = 1", severity=Severity.LOW)
    blocks = "<details><summary><h3>Flowchart</h3></summary>\nX\n</details>"
    console = Console(file=StringIO())

    def publish(**fields: Any) -> object:
        captured.clear()
        return publish_sealed_review(replace(SealedReview(findings=(low,), run_info=_RUN_INFO), **fields), target,
                                     auth=None, console=console)

    for complete in (False, True):
        assert isinstance(publish(approve_on_clean=True, complete=complete), PostedReview)
        assert captured["plan"].approve is complete
        assert [p.kind for p in captured["plan"].placements] == ["inline"]
    assert isinstance(publish(findings=(low.model_copy(update={"severity": Severity.MEDIUM}),),
                              approve_on_clean=True), PostedReview)
    assert captured["plan"].approve is False
    # Unusable merged items never post findings; a failed review posts its sealed outcome findings-free.
    outcome = f"⚠️ **Review failed.**\n\n{UNREADABLE_FINDINGS_LINE}"
    assert isinstance(publish(findings_readable=False, complete=False, approve_on_clean=True,
                              diagram_blocks=blocks), NothingToPost) and not captured
    assert isinstance(publish(findings_readable=False, complete=False, approve_on_clean=True, diagram_blocks=blocks,
                              review_summary=outcome), PostedReview)
    plan = captured["plan"]
    assert (plan.placements, plan.approve, plan.review_summary, plan.diagram_blocks) == ((), False, outcome, blocks)
    # An empty report posts only when it carries diagrams.
    assert isinstance(publish(findings=()), NothingToPost) and not captured
    assert isinstance(publish(findings=(), diagram_blocks=blocks), PostedReview)
    printed = StringIO()
    assert isinstance(publish_sealed_review(SealedReview(findings=(low,), run_info=""), replace(target, pr_number=8),
                                            auth=None, console=Console(file=printed, width=300)), NoPullRequest)
    assert "PR #8 not found; skipping PR post." in printed.getvalue()


async def test_pinned_publication_revalidates_and_places_the_captured_comparison(
    monkeypatch: pytest.MonkeyPatch, git_repo: Path, fake_gh: FakeGh,
) -> None:
    """Real placement covers dirty bytes and bracketed paths; any moved PR identity refuses to post."""
    base, _ = _feature_pr(git_repo, fake_gh)
    fake_gh.set_response("repo-view", value="o/r")
    paths = ("feature.py", "routes/[slug]/+page.py", "docs/notes[/x].md")
    for path in paths[1:]:
        (git_repo / path).parent.mkdir(parents=True)
        (git_repo / path).write_text("value = 1\n")
    _git(git_repo, "add", ".")
    _git(git_repo, "commit", "-m", "routes")
    head = _git(git_repo, "rev-parse", "HEAD")
    git = GitRepo(git_repo)
    pinned = PRInfo(number=7, owner="o", repo="r", base_sha=base, pr_base_sha=base, head_sha=head,
                    base_ref="main", head_ref="feature", url="https://github.com/o/r/pull/7", head_repo="o/r")
    snapshot = git.diff(base, head)
    (git_repo / "feature.py").write_text('value = "LOCAL_ONLY"\n' * 10)
    findings = tuple(_finding(path, 1, "Pinned defect", "value = 1", severity=Severity.MEDIUM) for path in paths)
    printed = StringIO()
    captured: dict[str, ReviewSubmission] = {}
    monkeypatch.setattr("daydream.review_publish.publish.submit_review", recording_submit(captured))
    moved = {None: {}, "head": {"headRefOid": base}, "base": {"base_sha": head}, "branch": {"headRefName": "other"}}
    for movement, change in moved.items():
        captured.clear()
        row = {"number": 7, "headRefOid": head, "headRefName": "feature", "baseRefName": "main",
               "url": pinned.url, "headRepository": {"name": "r", "nameWithOwner": "o/r"},
               "headRepositoryOwner": {"login": "o"}}
        fake_gh.serve_pr_view({**row, **{k: v for k, v in change.items() if k != "base_sha"}},
                              base_sha=change.get("base_sha", base))
        result = publish_sealed_review(
            SealedReview(findings=findings, run_info=_RUN_INFO),
            LiveTarget(git=git, publication_dir=git_repo, pinned=pinned, snapshot_diff=snapshot, interactive=False),
            auth=None, console=Console(file=printed, width=300, color_system=None))
        if movement:
            assert isinstance(result, PublishFailed) and not captured, movement
        else:
            assert isinstance(result, PostedReview)
            assert captured["plan"].pr == pinned
            assert [(p.kind, p.finding.path) for p in captured["plan"].placements] == [("inline", p) for p in paths]
        assert (git_repo / "feature.py").read_text() == 'value = "LOCAL_ONLY"\n' * 10
    # A moved PR fails before placement, so only the unmoved run reports a plan.
    assert printed.getvalue().count("PR #7: 3 inline, 0 file-level, 0 folded into body") == 1


async def test_complete_pinned_comment_review_supersedes_its_unfinished_notice(
    git_repo: Path, fake_gh: FakeGh,
) -> None:
    """A complete, findings-free pinned review answers its author's own unfinished notice through the real fake."""
    base, head = _feature_pr(git_repo, fake_gh)
    fake_gh.set_response("repo-view", value="o/r")
    pinned = PRInfo(number=7, owner="o", repo="r", base_sha=base, pr_base_sha=base, head_sha=head,
                    base_ref="main", head_ref="feature", url="https://github.com/o/r/pull/7", head_repo="o/r")
    notice = review_body(ReviewSubmission(pr=pinned, placements=(), run_info=_RUN_INFO,
                                          review_warnings=("structure: Review limit exhausted",)), ())
    fake_gh.set_response("GET", "repos/o/r/pulls/7/reviews",
                         [{"id": 1, "user": {"login": "Octocat"}, "commit_id": head, "body": notice}])
    target = LiveTarget(git=GitRepo(git_repo), publication_dir=git_repo, pinned=pinned,
                        snapshot_diff=GitRepo(git_repo).diff(base, head))
    context = RunContext(InteractionPolicy(assume="yes"), github_identity=GitHubIdentity("octocat"))
    def publish(complete: bool) -> object:
        with bind_run_context(context):
            return publish_sealed_review(SealedReview(findings=(), run_info=_RUN_INFO, complete=complete), target,
                                         auth=None, console=Console(file=StringIO()))

    assert isinstance(publish(complete=False), NothingToPost)
    assert not fake_gh.calls("GET", "repos/o/r/pulls/7/reviews")
    assert isinstance(publish(complete=True), PostedReview)
    (post,) = fake_gh.calls("POST", "repos/o/r/pulls/7/reviews")
    assert post.payload["event"] == "COMMENT" and post.payload["commit_id"] == head
    assert f"✅ **Review complete.** No findings in the complete review of `{head[:7]}`" in post.payload["body"]


def test_pr_diff_falls_back_to_github_only_when_git_cannot_read_the_base(git_repo: Path, pr: PRInfo,
                                                                          fake_gh: FakeGh) -> None:
    """Local objects win; an unreachable base asks GitHub, and a GitHub failure degrades to no diff."""
    numbered = "".join(f"{n}\n" for n in range(1, 21))
    base = _commit_file(git_repo, "r/[id].py", numbered, "route")
    head = _commit_file(git_repo, "r/[id].py", numbered.replace("2\n", "two\n", 1), "edit route")
    git = GitRepo(git_repo)
    local = placement.pr_diff(git, replace(pr, base_sha=base, head_sha=head), client=GitHubClient(None))
    assert parse_diff(local)["r/[id].py"].ranges == [(1, 5)]
    assert not fake_gh.requests()
    missing = replace(pr, base_sha="d" * 40, head_sha=head)
    fake_gh.set_response("GET", "repos/acme/widgets/pulls/42", {"__error__": "HTTP 502: gh blew up"})
    assert placement.pr_diff(git, missing, client=GitHubClient(None)) == ""
    (request,) = fake_gh.requests()
    assert request["accept"] == "application/vnd.github.diff"
