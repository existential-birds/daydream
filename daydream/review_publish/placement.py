"""PR identity lookup and finding placement against the PR's changed head-side ranges.

A finding posts inline on a changed line, else as a file comment on a changed file,
else in the review body. Placement never rewrites the finding.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from daydream.diff_parser import changed_files, parse_diff, range_distance
from daydream.git.github import GHPullRequest, open_pull_requests, pull_request, resolve_repository
from daydream.git.models import GitError, RepoId, RepoProvenance
from daydream.git.repo import GitRepo
from daydream.review_publish.models import (
    FileComment,
    FindingPlacement,
    InlineComment,
    PRInfo,
    ReviewFinding,
    SummaryOnly,
    extract_anchors,
)

if TYPE_CHECKING:
    from collections.abc import Sequence
    from pathlib import Path

    from daydream.git.github import GitHubClient

#: Max distance from a hunk boundary that still snaps onto the hunk.
HUNK_TOLERANCE = 3
_HINT_WINDOW = 5


def base_repository(target_dir: Path) -> RepoId:
    """The base repository PR lookups and posting address, resolved locally."""
    repo = resolve_repository(target_dir)
    if repo is None:
        raise GitError(f"no unambiguous github.com repository for {target_dir}")
    return repo


def pr_info(target_dir: Path, repo: RepoId, pull: GHPullRequest) -> PRInfo:
    """Bind a GitHub PR to this checkout: validated refs and the merge base against agreeing base remotes."""
    git = GitRepo(target_dir)
    git.validate_branch_name(pull.head.ref)
    git.validate_branch_name(pull.base.ref)
    head_repo = pull.head.repo.full_name if pull.head.repo is not None else None
    if head_repo is not None and RepoId.parse(head_repo) is None:
        raise GitError("invalid PR: malformed head repository slug")
    remotes = []
    for remote, url in git.remote_urls().items():
        provenance = RepoProvenance.from_remote_url(url)
        if provenance is not None and provenance.repository is not None \
                and provenance.repository.slug.lower() == repo.slug.lower():
            remotes.append(f"refs/remotes/{remote}/{pull.base.ref}")
    base_sha = git.resolve_pr_merge_base(remotes, f"refs/heads/{pull.base.ref}", pull.head.sha)
    return PRInfo(number=pull.number, head_sha=pull.head.sha, base_sha=base_sha, base_ref=pull.base.ref,
                  head_ref=pull.head.ref, owner=repo.owner, repo=repo.name, url=pull.html_url,
                  head_repo=head_repo, pr_base_sha=pull.base.sha)


def find_pr_by_number(target_dir: Path, number: int, *, client: GitHubClient) -> PRInfo | None:
    """An explicit PR without branch fallback; None when GitHub proves it absent."""
    repo = base_repository(target_dir)
    pull = pull_request(client, repo, number)
    return None if pull is None else pr_info(target_dir, repo, pull)


def find_open_pr(target_dir: Path, *, client: GitHubClient, branch: str | None = None) -> PRInfo | None:
    """The branch's open PR (the current branch by default); None when there is none."""
    branch = GitRepo(target_dir).current_branch() if branch is None else branch
    if not branch:
        return None
    repo = base_repository(target_dir)
    pulls = open_pull_requests(client, repo, branch)
    return pr_info(target_dir, repo, pulls[0]) if pulls else None


def pr_diff(git: GitRepo, pr: PRInfo, *, client: GitHubClient) -> str:
    """The PR's diff from local objects, else GitHub's when the base is unreachable here."""
    try:
        return git.diff(pr.base_sha, pr.head_sha)
    except GitError:
        pass
    try:
        return client.text(f"/repos/{pr.slug}/pulls/{pr.number}")
    except GitError:
        return ""


def resolve_line(lines: Sequence[str], finding: ReviewFinding, hunks: Sequence[tuple[int, int]]) -> int | None:
    """Locate a finding at head: keep an in-hunk hint, verify an out-of-hunk hint by nearby anchors,
    else search anchors over the file preferring changed lines. None when nothing matches.
    """
    hint = finding.line if finding.line is not None and 1 <= finding.line <= len(lines) else None
    if hint is not None and any(start <= hint <= end for start, end in hunks):
        return hint
    anchors = extract_anchors(f"{finding.title}\n{finding.body}", prefer_quoted=True)
    if hint is not None:
        window = lines[max(0, hint - 1 - _HINT_WINDOW):hint + _HINT_WINDOW]
        if any(anchor in line for anchor in anchors for line in window):
            return hint
    matches = [number for anchor in anchors for number, line in enumerate(lines, start=1) if anchor in line]
    return next((number for number in matches if any(start <= number <= end for start, end in hunks)),
                matches[0] if matches else None)


def snap_to_hunk(line: int, hunks: Sequence[tuple[int, int]], tolerance: int = HUNK_TOLERANCE) -> int | None:
    """Keep an in-hunk line; snap a nearby one to the closest boundary within ``tolerance``."""
    best: tuple[int, int] | None = None
    for start, end in hunks:
        distance = range_distance(line, start, end)
        if distance == 0:
            return line
        if distance <= tolerance and (best is None or distance < best[0]):
            best = (distance, start if line < start else end)
    return None if best is None else best[1]


def place_findings(git: GitRepo, head_sha: str, findings: Sequence[ReviewFinding], *, diff: str,
                   frozen_only: bool = False) -> tuple[FindingPlacement, ...]:
    """Place each finding inline, else on its changed file, else in the body.

    ``frozen_only`` places from the captured diff alone when the head's objects are unavailable.
    """
    files, changed = parse_diff(diff), set(changed_files(diff))
    placements: list[FindingPlacement] = []
    for finding in findings:
        line = None if frozen_only else _head_line(git, head_sha, finding, files[finding.path].ranges
                                                   if finding.path in files else [])
        if line is not None:
            placements.append(InlineComment(finding=finding, posted_line=line))
        elif finding.path in changed:
            placements.append(FileComment(finding=finding))
        else:
            placements.append(SummaryOnly(finding=finding))
    return tuple(placements)


def _head_line(git: GitRepo, head_sha: str, finding: ReviewFinding, hunks: list[tuple[int, int]]) -> int | None:
    try:
        lines = git.show(head_sha, finding.path).decode(errors="replace").splitlines()
    except GitError:
        return None  # deleted or renamed away at head
    line = resolve_line(lines, finding, hunks)
    return None if line is None else snap_to_hunk(line, hunks)

