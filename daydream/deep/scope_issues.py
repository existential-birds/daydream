"""Authorized fix-footprint enforcement and residual-edit issue filing.

Canonical finding paths are admitted by :class:`AuthorizedFixFootprint` even
when they are outside the reviewed diff. Edits outside that run-wide footprint
are restored here and, when ``scope_issue_filing`` is enabled, filed as tracked
GitHub issues with cross-run fingerprint deduplication.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

from daydream.agent import console
from daydream.fix_footprint import AuthorizedFixFootprint, FixFootprintAction
from daydream.git import worktree_state as ws
from daydream.git.github import GitHubClient, create_issue, list_issues
from daydream.git.models import GitError, GitHubAuth, GitPathState, RepoId
from daydream.git.repo import GitRepo, literal
from daydream.ui import print_warning

if TYPE_CHECKING:
    from daydream.workspace import WorkContext


@dataclass(frozen=True)
class ScopeEnforcementResult:
    """Outcome of one strict run-wide authorization enforcement boundary."""

    retained_paths: frozenset[str]
    mutated: bool


def enforce_authorized_fix_footprint(
    work: WorkContext,
    stable_ref: str,
    footprint: AuthorizedFixFootprint,
    *,
    preexisting_untracked: dict[str, GitPathState],
    preexisting_gitlinks: tuple[GitPathState, ...] = (),
    phase: str,
    round_number: int | None,
    file_scope_issues: bool = False,
    auth: GitHubAuth | None = None,
    repository: str | None = None,
) -> ScopeEnforcementResult:
    """Restore every run-external edit while preserving authorized siblings.

    Enumeration, capture, restoration, and verification are strict. Protected
    pre-existing untracked paths are compared by their stored blob/type/mode
    state and restored even though they remain untracked throughout the run.
    The index is snapshotted at entry and restored byte-for-byte after the
    worktree-only recovery operation.
    """
    repo = work.repo
    index_before = ws.snapshot_index(repo)
    tracked_changed = set(GitRepo(repo).changed_paths(stable_ref))
    gitlink_baseline = {state.path: state for state in preexisting_gitlinks}
    current_gitlinks = {
        state.path: state
        for state in ws.snapshot_worktree_paths(repo, gitlink_baseline)
    }
    mutated_gitlinks = {
        path
        for path, baseline in gitlink_baseline.items()
        if current_gitlinks[path] != baseline
    }
    current_untracked = ws.snapshot_untracked_paths(repo, include_runtime_artifacts=False)
    current_protected: dict[str, GitPathState] = {}
    for path in preexisting_untracked:
        if path in current_untracked:
            current_protected[path] = current_untracked[path]
        else:
            current_protected[path] = ws.snapshot_worktree_paths(repo, [path])[0]
    mutated_protected = {
        path
        for path, baseline in preexisting_untracked.items()
        if current_protected[path] != baseline
    }
    new_untracked = set(current_untracked) - set(preexisting_untracked)
    residual_tracked = tracked_changed - set(footprint.run_allowed_paths)
    # A pre-run checkout different from the superproject entry is owner state,
    # not a run-created residual.  Preserve it unless the run changed it.
    residual_tracked -= {
        path
        for path, baseline in gitlink_baseline.items()
        if current_gitlinks[path] == baseline
    }
    residual_new = new_untracked - set(footprint.run_allowed_paths)
    protected_gitlink_mutations = mutated_gitlinks - set(footprint.run_allowed_paths)
    to_restore = (
        residual_tracked
        | residual_new
        | mutated_protected
        | protected_gitlink_mutations
    )

    filing_evidence: list[tuple[str, str]] = []
    if file_scope_issues:
        paths_to_file = sorted(
            residual_tracked - set(preexisting_untracked),
            key=lambda value: value.encode("utf-8", "surrogateescape"),
        )
        for path in paths_to_file:
            try:
                patch = GitRepo(repo).diff(stable_ref, paths=[literal(path)])
            except Exception:  # noqa: BLE001 -- optional evidence must not block restoration
                print_warning(
                    console,
                    "Could not capture optional out-of-scope edit evidence; "
                    "continuing to restoration without filing.",
                )
            else:
                filing_evidence.append((path, patch))

    if to_restore:
        stable_states = ws.snapshot_commit_paths(
            repo,
            stable_ref,
            residual_tracked - set(preexisting_untracked) - set(gitlink_baseline),
        )
        rollback = ws.WorktreeRollbackSnapshot(
            ref=stable_ref,
            index=index_before,
            path_states=tuple(
                (
                    *stable_states,
                    *(gitlink_baseline[path] for path in protected_gitlink_mutations),
                )
            ),
            untracked={path: preexisting_untracked[path] for path in mutated_protected},
        )
        ws.restore_group_from_snapshot(repo, rollback, to_restore)

        for path in sorted(to_restore, key=lambda value: value.encode("utf-8", "surrogateescape")):
            if path in residual_new and path not in preexisting_untracked:
                action: FixFootprintAction = "remove"
                reason = "removed a new untracked path outside the authorized run footprint"
            else:
                action = "restore"
                reason = (
                    "restored protected pre-existing untracked state"
                    if path in preexisting_untracked
                    else (
                        "restored protected pre-existing gitlink checkout"
                        if path in gitlink_baseline
                        else "restored tracked content outside the authorized run footprint"
                    )
                )
            footprint.record_git_event(
                action=action,
                path=path,
                origin="guard",
                phase=phase,
                round_number=round_number,
                reason=reason,
            )

    if ws.snapshot_index(repo) != index_before:
        raise GitError("scope enforcement changed the repository index")
    untracked_after = ws.snapshot_untracked_paths(repo, include_runtime_artifacts=False)
    for path, baseline in preexisting_untracked.items():
        current = (
            untracked_after[path]
            if path in untracked_after
            else ws.snapshot_worktree_paths(repo, [path])[0]
        )
        if current != baseline:
            raise GitError("scope enforcement did not restore protected untracked state")
    remaining_tracked = set(GitRepo(repo).changed_paths(stable_ref))
    final_gitlinks = {
        state.path: state
        for state in ws.snapshot_worktree_paths(repo, gitlink_baseline)
    }
    for path, baseline in gitlink_baseline.items():
        if path in protected_gitlink_mutations and final_gitlinks[path] != baseline:
            raise GitError("scope enforcement did not restore protected gitlink state")
        if final_gitlinks[path] == baseline:
            remaining_tracked.discard(path)
    remaining_untracked = set(untracked_after) - set(preexisting_untracked)
    residual_after = (remaining_tracked | remaining_untracked) - set(footprint.run_allowed_paths)
    if residual_after:
        raise GitError("scope enforcement left paths outside the authorized run footprint")
    retained = ((remaining_tracked | remaining_untracked) & set(footprint.run_allowed_paths)) - set(
        preexisting_untracked
    )
    if filing_evidence:
        file_scope_evidence(filing_evidence, auth, repository)
    return ScopeEnforcementResult(retained_paths=frozenset(retained), mutated=bool(to_restore))


def file_scope_evidence(evidence: list[tuple[str, str]], auth: GitHubAuth | None, repository: str | None) -> None:
    """File each restored edit best-effort; the restore stands whatever GitHub answers."""
    target = RepoId.parse(repository) if repository is not None else None
    if target is None:
        print_warning(console, "Out-of-scope edits were restored but no GitHub repository is known to file them.")
        return
    client = GitHubClient(auth)
    for path, patch in evidence:
        try:
            _file_reverted_edit_issue(client, target, path, patch)
        except Exception:  # noqa: BLE001 -- all issue filing is best-effort
            print_warning(console, "Could not file optional out-of-scope edit evidence after restoration.")


def _file_scope_issue(
    client: GitHubClient,
    repository: RepoId,
    *,
    title: str,
    body: str,
    noun: str,
    ident: str,
) -> None:
    """File a residual-edit issue best-effort; failures warn and leave the restore intact."""
    try:
        url = create_issue(client, repository, title=title, body=body).html_url
        print_warning(console, f"Filed out-of-scope {noun} as issue: {url}")
    except Exception as exc:  # noqa: BLE001 -- best-effort issue filing
        print_warning(console, f"Could not file out-of-scope {noun} '{ident}' as issue: {exc}")


def _scope_already_filed(client: GitHubClient, repository: RepoId, marker: str) -> bool:
    """Find an open issue carrying the caller's edit fingerprint marker.

    A failed lookup yields no match so the edit is filed rather than silently lost.
    """
    try:
        issues = list_issues(client, repository, state="open")
    except GitError as exc:
        print_warning(console, f"Could not list existing out-of-scope issues: {type(exc).__name__}")
        return False
    return any(marker in issue.body for issue in issues)


def _scope_edit_fingerprint(path: str, patch: str) -> str:
    """Hash the path and changed content, excluding volatile hunk offsets and context.

    The scope-edit namespace is separate from finding fingerprints; identical edits
    at shifted lines retain their cross-run dedup identity.
    """
    from daydream.review_publish.models import compute_fingerprint

    changed_lines = [
        line
        for line in patch.splitlines()
        if (line.startswith("+") or line.startswith("-")) and not line.startswith(("+++", "---"))
    ]
    return compute_fingerprint(path, "\n".join(changed_lines), "")


def _scope_edit_marker(fingerprint: str) -> str:
    """Hidden HTML comment embedding an edit fingerprint in an issue body.

    The distinct ``daydream-scope-edit`` prefix prevents collisions with the
    PR-comment finding store.
    """
    return f"<!-- daydream-scope-edit: {fingerprint} -->"


def _file_reverted_edit_issue(client: GitHubClient, repository: RepoId, path: str, patch: str) -> None:
    """File restored out-of-scope work, with its diff and a cross-run fingerprint.

    An existing open issue suppresses duplicates. Creation failure only warns; the
    revert stands regardless.
    """
    # Compute the fingerprint marker once and thread it into both the dedup
    # lookup and the issue body, rather than recomputing it for each.
    marker = _scope_edit_marker(_scope_edit_fingerprint(path, patch))
    if _scope_already_filed(client, repository, marker):
        return
    title = f"[daydream] out-of-scope edit reverted: {path}"
    body = (
        f"The fix pass edited `{path}`, which is outside the reviewed diff. "
        f"The edit was reverted and is filed here for review.\n\n"
        f"```diff\n{patch}\n```\n\n"
        "Filed by daydream fix loop: out of scope for PR.\n"
        f"{marker}"
    )
    _file_scope_issue(client, repository, title=title, body=body, noun="edit", ident=path)
