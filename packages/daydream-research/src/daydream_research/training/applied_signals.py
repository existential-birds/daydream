"""Applied-change signals: whether captured recommended hunks landed upstream or on a local branch.

Every added line in a hunk must appear verbatim in the inspected file; fetcher errors propagate.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Literal

from daydream.diff_parser import parse_diff

if TYPE_CHECKING:
    from collections.abc import Callable, Sequence
    from pathlib import Path


@dataclass(frozen=True)
class FixAppliedSignal:
    """Recommended hunks found at the end of an oldest-to-newest commit window.

    Applied means at least half the captured recommendation landed;
    an empty window is unknown."""

    verdict: Literal["applied", "not_applied", "unknown"]
    hunks_applied: int
    hunks_total: int
    window_commits: Sequence[str] = field(default_factory=list)


@dataclass(frozen=True)
class LocalCommitAppliedSignal:
    """Posterior signal for PR-less runs (local branch only).

    Attributes:
        verdict: ``"applied"`` if a later local commit contains the
            recommended diff content; ``"rejected"`` if no qualifying
            commit exists; ``"unknown"`` if the repo clone is missing or
            the commit window could not be read.
    """

    verdict: Literal["applied", "rejected", "unknown"]


# Diff parsing helpers


@dataclass(frozen=True)
class _Hunk:
    """One hunk parsed from a unified diff."""

    file: str
    added_lines: tuple[str, ...]


def _parse_diff_hunks(patch_text: str) -> list[_Hunk]:
    """Group the shared diff parser's added lines by file and owning hunk.

    Preserve new-line order and omit hunks without additions."""
    hunks: list[_Hunk] = []
    for path, meta in parse_diff(patch_text).items():
        grouped: dict[int, list[str]] = {}
        for hunk_index, text in meta.added_text.values():
            grouped.setdefault(hunk_index, []).append(text)
        hunks.extend(_Hunk(file=path, added_lines=tuple(added)) for added in grouped.values())
    return hunks


def _hunk_lines_present(added_lines: tuple[str, ...], post_content: str) -> bool:
    """Return ``True`` if every added line appears verbatim in ``post_content``."""
    if not added_lines:
        return False
    # Match Git's LF-only boundaries without inventing a line in empty content.
    haystack_lines = set(post_content.removesuffix('\n').split('\n')) if post_content else set()
    return all(line in haystack_lines for line in added_lines)


def _count_present_hunks(
    repo_clone: Path,
    hunks: list[_Hunk],
    ref: str,
    file_at_fetcher: Callable[[Path, str, str], str],
    *,
    only_files: set[str] | None = None,
) -> int:
    """Count hunks whose added lines appear verbatim in each file at *ref*.

    Each distinct file is fetched once. ``only_files`` restricts the walk to a
    subset of paths (the fix-applied cascade's changed-file overlap).
    """
    present = 0
    cache: dict[str, str] = {}
    for hunk in hunks:
        if only_files is not None and hunk.file not in only_files:
            continue
        content = cache.get(hunk.file)
        if content is None:
            content = file_at_fetcher(repo_clone, hunk.file, ref)
            cache[hunk.file] = content
        if _hunk_lines_present(hunk.added_lines, content):
            present += 1
    return present


def fix_applied_signal(
    row: dict[str, Any],
    *,
    changed_files: list[str],
    repo_clone: Path,
    diff_fetcher: Callable[[Path, str, str], list[str]],
    commits_in_window_fetcher: Callable[[Path, str, str], list[str]],
    file_at_fetcher: Callable[[Path, str, str], str],
) -> FixAppliedSignal:
    """Check whether at least half the recommended hunks landed upstream.

    Read the recommended patch, then fetch oldest-to-newest commits in head..base.
    An empty window is unknown. Otherwise inspect the last commit, restricting
    reads to the intersection of changed_files and the fetched diff paths. With
    no overlap or fewer than half the hunks present, return not_applied.
    Every added line in a hunk must appear verbatim. Missing row keys, patch
    read errors, and fetcher failures propagate; counts always describe the patch."""
    head_sha = row["head_sha"]
    base_branch = row["base_branch"]
    diff_patch = row["recommended_patch"]
    hunks = _parse_diff_hunks(diff_patch)
    hunks_total = len(hunks)

    window = commits_in_window_fetcher(repo_clone, head_sha, base_branch)
    hunks_applied = 0
    verdict: Literal["applied", "not_applied", "unknown"] = "unknown"
    if window:
        touched = diff_fetcher(repo_clone, head_sha, base_branch)
        overlap = set(changed_files) & set(touched)
        if overlap:
            hunks_applied = _count_present_hunks(repo_clone, hunks, window[-1], file_at_fetcher, only_files=overlap)
        verdict = "applied" if hunks_total > 0 and hunks_applied / hunks_total >= 0.5 else "not_applied"
    return FixAppliedSignal(
        verdict=verdict,
        hunks_applied=hunks_applied,
        hunks_total=hunks_total,
        window_commits=list(window),
    )


def _default_branch_applied(
    row: dict[str, Any],
    *,
    repo_clone: Path,
    hunks: list[_Hunk],
    file_at_fetcher: Callable[[Path, str, str], str],
) -> LocalCommitAppliedSignal:
    """Check the base tip when a deleted/squashed branch has no readable window.

    Try origin/<base> before the possibly stale local ref. Any present hunk is
    applied; absence is unknown because squash edits may defeat verbatim matching.
    An unresolvable ref yields empty content and falls through."""
    base_branch = row.get("base_branch")
    if not base_branch or not hunks:
        return LocalCommitAppliedSignal(verdict="unknown")

    for ref in (f"origin/{base_branch}", base_branch):
        if _count_present_hunks(repo_clone, hunks, ref, file_at_fetcher):
            return LocalCommitAppliedSignal(verdict="applied")

    return LocalCommitAppliedSignal(verdict="unknown")


def local_commit_applied_signal(
    row: dict[str, Any],
    *,
    repo_clone: Path,
    commits_since_fetcher: Callable[[Path, str, str], list[str] | None],
    file_at_fetcher: Callable[[Path, str, str], str],
) -> LocalCommitAppliedSignal:
    """Check local commits after head_sha for any complete recommended hunk.

    A missing clone is unknown; a readable window with no matching commit is
    rejected. An unreadable branch window falls back to the base tip, which can
    establish applied or unknown but never rejection. Patch reads follow the
    recommendation-support rule; missing keys and read/fetch errors propagate."""
    if not repo_clone.is_dir():
        return LocalCommitAppliedSignal(verdict="unknown")

    diff_patch = row["recommended_patch"]
    hunks = _parse_diff_hunks(diff_patch)

    commits = commits_since_fetcher(repo_clone, row["branch"], row["head_sha"])
    if commits is None:
        # Branch ref unreadable — the usual cause is a squash merge, which
        # deletes the branch. The question the posterior actually asks ("did
        # the recommended change land?") survives that, so ask it of the
        # default branch instead of giving up.
        return _default_branch_applied(row, repo_clone=repo_clone, hunks=hunks, file_at_fetcher=file_at_fetcher)
    if not commits:
        return LocalCommitAppliedSignal(verdict="rejected")

    for commit in commits:
        if _count_present_hunks(repo_clone, hunks, commit, file_at_fetcher):
            return LocalCommitAppliedSignal(verdict="applied")

    return LocalCommitAppliedSignal(verdict="rejected")
