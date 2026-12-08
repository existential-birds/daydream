"""One accepted fix cycle's edit authorization, baseline, retained tree, and run-wide mutation confinement.

``stable_ref`` (HEAD plus pre-gate tracked edits) is the authority for attribution,
rollback and test identity; commit selection is relative to the original HEAD.
Confinement restores every edit outside the run's authorized footprint, every edit to
existing generated output, and all protected pre-existing untracked and gitlink state,
leaving the index byte-identical. It is the only generated-file guard.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field, replace
from typing import TYPE_CHECKING, Literal

from daydream.config import REVIEW_OUTPUT_FILE
from daydream.generated_files import is_generated_file, related_manifest_paths
from daydream.git import worktree_state as ws
from daydream.git.models import GitError, GitPathState, PathAbsentError
from daydream.git.repo import GitRepo
from daydream.quote_scrub import scrub_smart_quotes_changed_files
from daydream.repository_paths import (
    InvalidRepositoryFilePath,
    canonicalize_repository_file_path,
    git_observed_path_is_confined,
    strip_dot_slash,
)

if TYPE_CHECKING:
    from pathlib import Path

    from daydream.fix.models import FixItem, TestPassed
    from daydream.workspace import WorkContext

type FixFootprintAction = Literal[
    "authorize", "approve_generated", "approve_scope", "rejected_retarget", "restore", "remove", "stage",
]
type FixFootprintOrigin = Literal[
    "reviewed", "primary", "related", "generated", "guard", "retarget", "staging", "scope_request",
]


def _byte_order(path: str) -> bytes:
    return path.encode("utf-8", errors="surrogateescape")


@dataclass(frozen=True, kw_only=True)
class FixFootprintEvent:
    """One ordered authorization or enforcement decision; ``model`` paths came from model text."""

    action: FixFootprintAction
    path: str
    origin: FixFootprintOrigin
    phase: str
    reason: str
    round_number: int | None = None
    item_uid: str | None = None
    path_kind: Literal["model", "git"] = "git"
    sequence: int = 0


@dataclass
class AuthorizedFixFootprint:
    """Run-wide and per-item edit authorization; ``policy_revision`` counts real widenings.

    The run union applies only after parallel work joins; each fix group gets the exact
    union of its own items through :meth:`group_paths`.
    """

    run_allowed_paths: frozenset[str] = frozenset()
    policy_revision: int = 1
    items: dict[str, FixItem] = field(default_factory=dict, repr=False)
    events: list[FixFootprintEvent] = field(default_factory=list, repr=False)

    @classmethod
    def build(cls, repo: Path, reviewed_paths: set[str], items: list[FixItem]) -> AuthorizedFixFootprint:
        """Fail closed: reviewed paths and item targets keep their native Git spelling but must be confined."""
        footprint = cls()
        for path in sorted({strip_dot_slash(path) for path in reviewed_paths}, key=_byte_order):
            if not git_observed_path_is_confined(repo, path):
                raise InvalidRepositoryFilePath("invalid reviewed repository path")
            footprint.record(FixFootprintEvent(action="authorize", path=path, origin="reviewed",
                                               phase="initialization", reason="path is part of the reviewed change"))
        for item in items:
            if item.item_uid in footprint.items or not git_observed_path_is_confined(repo, item.file):
                raise InvalidRepositoryFilePath("fix footprint requires unique item_uid values and confined paths")
            related = tuple(canonicalize_repository_file_path(repo, value) for value in item.related_files or ())
            footprint.items[item.item_uid] = item.model_copy(update={"related_files": related})
            footprint.record(FixFootprintEvent(action="authorize", path=item.file, origin="primary",
                                               item_uid=item.item_uid, phase="initialization",
                                               reason="finding primary path"))
            for path in related:
                footprint.record(FixFootprintEvent(action="authorize", path=path, origin="related", path_kind="model",
                                                   item_uid=item.item_uid, phase="initialization",
                                                   reason="finding related path"))
        footprint.run_allowed_paths = frozenset(event.path for event in footprint.events)
        return footprint

    def item_paths(self, item_uid: str) -> frozenset[str]:
        """The exact edit paths authorized to one durable item identity."""
        item = self.items[item_uid]
        return frozenset({item.file, *(item.related_files or ())})

    def group_paths(self, items: list[FixItem]) -> frozenset[str]:
        return frozenset(path for item in items for path in self.item_paths(item.item_uid))

    def accept_retarget(self, repo: Path, item_uid: str, candidate: str | None, *, round_number: int) -> str | None:
        """Accept a verifier's retarget only when it names a path already authorized to this item."""
        try:
            path = canonicalize_repository_file_path(repo, candidate)
        except InvalidRepositoryFilePath:
            path, accepted = self.items[item_uid].file, False
            reason = "retarget path is invalid; original target retained"
        else:
            accepted = path in self.item_paths(item_uid)
            reason = ("retarget selected an existing item-authorized path; policy unchanged" if accepted
                      else "retarget is outside the item's authorized paths; original target retained")
        self.record(FixFootprintEvent(action="authorize" if accepted else "rejected_retarget", path=path,
                                      origin="retarget", item_uid=item_uid, path_kind="model", phase="fix",
                                      round_number=round_number, reason=reason))
        return path if accepted else None

    def widen(self, repo: Path, event: FixFootprintEvent) -> None:
        """Canonicalize ``event.path`` and add it to the run union once, bumping the policy revision."""
        path = canonicalize_repository_file_path(repo, event.path)
        if path not in self.run_allowed_paths:
            self.run_allowed_paths, self.policy_revision = self.run_allowed_paths | {path}, self.policy_revision + 1
            self.record(replace(event, path=path, path_kind="model"))

    def record(self, event: FixFootprintEvent) -> None:
        self.events.append(replace(event, sequence=len(self.events) + 1))

    def audit_payload(self, session_id: str, evidence_key: dict[str, object]) -> dict[str, object]:
        """The complete session-bound JSON audit."""
        return {"session_id": session_id, "policy_revision": self.policy_revision,
                "run_allowed_paths": sorted(self.run_allowed_paths, key=_byte_order),
                "item_paths": {uid: sorted(self.item_paths(uid), key=_byte_order) for uid in sorted(self.items)},
                "events": [asdict(event) for event in self.events], "evidence_key": evidence_key}


def require_empty_index(work: WorkContext) -> ws.IndexSnapshot:
    """Capture the pre-run index, rejecting any staged entry before mutation."""
    snapshot = ws.snapshot_index(work.repo)
    if snapshot.paths:
        raise GitError("Cannot start the fix cycle with staged changes. Unstage or commit "
                       "them first; Daydream did not modify the worktree.")
    return snapshot


@dataclass(frozen=True)
class RetainedTree:
    """The authorized patch relative to HEAD plus the run-relative full tree key."""

    paths: frozenset[str]
    states: tuple[GitPathState, ...]
    tree_key: str
    patch: bytes


@dataclass(frozen=True)
class Baseline:
    """The tree the cycle started from: a stash-or-HEAD ref, HEAD, the empty index and owner-held paths."""

    stable_ref: str
    stable_head: str
    initial_index: ws.IndexSnapshot
    preexisting_untracked: dict[str, GitPathState]
    preexisting_gitlinks: dict[str, GitPathState]


@dataclass
class FixCycle:
    """One accepted fix gate's stable baseline, authorization and latest evidence."""

    work: WorkContext
    session_id: str
    base: Baseline
    footprint: AuthorizedFixFootprint
    retained: RetainedTree | None = None
    test_evidence: TestPassed | None = None
    verified_tree: tuple[str, int] | None = None
    targets: dict[str, str] = field(default_factory=dict)

    @classmethod
    def open(cls, work: WorkContext, session_id: str, *, reviewed: set[str], items: list[FixItem]) -> FixCycle:
        """Snapshot the baseline and build the footprint; any failure leaves the tree untouched."""
        initial_index, git = require_empty_index(work), GitRepo(work.repo)
        head = git.head_sha()
        base = Baseline(stable_ref=git.stash_create() or head, stable_head=head, initial_index=initial_index,
                        preexisting_untracked=ws.snapshot_untracked_paths(work.repo, include_runtime_artifacts=False),
                        preexisting_gitlinks={state.path: state for state in ws.snapshot_worktree_gitlinks(work.repo)})
        return cls(work=work, session_id=session_id, base=base,
                   footprint=AuthorizedFixFootprint.build(work.repo, reviewed, items))

    def tree_key(self) -> str:
        """The full run-relative delta key, including untracked additions and gitlinks."""
        return ws.tree_key(ws.snapshot_worktree_delta(
            self.work.repo, self.base.stable_ref, preexisting_untracked=self.base.preexisting_untracked,
            preexisting_gitlinks=tuple(self.base.preexisting_gitlinks.values())))

    def evidence_key(self, tree_key: str) -> dict[str, object]:
        return {"tree_key": tree_key, "policy_revision": self.footprint.policy_revision}

    def capture(self) -> RetainedTree:
        """Capture the authorized HEAD delta; pre-existing untracked owner files are never enrolled."""
        changed = set(GitRepo(self.work.repo).confined_changed_paths(self.base.stable_head))
        paths = frozenset((changed & self.footprint.run_allowed_paths) - set(self.base.preexisting_untracked))
        return RetainedTree(paths=paths, states=ws.snapshot_worktree_paths(self.work.repo, paths),
                            tree_key=self.tree_key(),
                            patch=ws.build_recommended_patch_strict(self.work.repo, self.base.stable_head, paths))

    def verified(self, tree_key: str) -> bool:
        """Whether the verifier already judged this tree under the current policy revision."""
        return self.verified_tree == (tree_key, self.footprint.policy_revision)


def _guard_event(action: FixFootprintAction, path: str, reason: str, *, origin: FixFootprintOrigin = "guard",
                 phase: str, round_number: int | None) -> FixFootprintEvent:
    return FixFootprintEvent(action=action, path=path, origin=origin, phase=phase, round_number=round_number,
                             reason=reason)


def _approve_generated(cycle: FixCycle, path: str, *, phase: str, round_number: int | None) -> None:
    current = cycle.work.repo / path
    if current.is_file() and is_generated_file(path, current.read_bytes()):
        cycle.footprint.widen(cycle.work.repo, _guard_event(
            "approve_generated", path, "new generated output approved by generated-file policy", origin="generated",
            phase=phase, round_number=round_number))


def restore_generated(cycle: FixCycle, *, phase: str, round_number: int | None) -> list[str]:
    """Restore edits to existing generated output and its lockfile manifests; approve new generated files."""
    git, ref, restores = GitRepo(cycle.work.repo), cycle.base.stable_ref, set[str]()
    for path in git.confined_changed_paths(ref):
        if path.startswith(".daydream/") or path == REVIEW_OUTPUT_FILE:
            continue
        try:
            baseline = git.show(ref, path)
        except PathAbsentError:
            _approve_generated(cycle, path, phase=phase, round_number=round_number)
            continue
        if is_generated_file(path, baseline):
            restores.update((path, *related_manifest_paths(path)))
    if restores:
        ws.restore_worktree_paths_from_ref(cycle.work.repo, ref, sorted(restores))
    for path in sorted(restores):
        cycle.footprint.record(_guard_event("restore", path, "restored an edit to existing generated output or its "
                                            "manifest", phase=phase, round_number=round_number))
    return sorted(restores)


def _residuals(cycle: FixCycle) -> tuple[set[str], set[str], set[str], set[str]]:
    """Out-of-footprint tracked and new paths, mutated protected untracked state, mutated gitlinks."""
    repo, allowed, base = cycle.work.repo, cycle.footprint.run_allowed_paths, cycle.base
    current_links = {state.path: state for state in ws.snapshot_worktree_paths(repo, base.preexisting_gitlinks)}
    untracked = ws.snapshot_untracked_paths(repo, include_runtime_artifacts=False)
    # A pre-run checkout different from its superproject entry is owner state unless the run changed it.
    unchanged_links = {path for path, state in base.preexisting_gitlinks.items() if current_links[path] == state}
    tracked = set(GitRepo(repo).changed_paths(base.stable_ref)) - allowed - unchanged_links
    new = set(untracked) - set(base.preexisting_untracked) - allowed
    mutated = {path for path, state in base.preexisting_untracked.items()
               if (untracked[path] if path in untracked else ws.snapshot_worktree_paths(repo, [path])[0]) != state}
    return tracked, new, mutated, set(base.preexisting_gitlinks) - unchanged_links - allowed


def _reason(base: Baseline, path: str, new: set[str]) -> tuple[Literal["remove", "restore"], str]:
    if path in base.preexisting_untracked:
        return "restore", "restored protected pre-existing untracked state"
    if path in new:
        return "remove", "removed a new untracked path outside the authorized run footprint"
    if path in base.preexisting_gitlinks:
        return "restore", "restored protected pre-existing gitlink checkout"
    return "restore", "restored tracked content outside the authorized run footprint"


def enforce_footprint(cycle: FixCycle, *, phase: str, round_number: int | None) -> bool:
    """Restore every run-external edit while preserving authorized siblings; return whether anything moved."""
    repo, base, index_before = cycle.work.repo, cycle.base, ws.snapshot_index(cycle.work.repo)
    tracked, new, mutated, links = _residuals(cycle)
    if to_restore := tracked | new | mutated | links:
        ws.restore_group_from_snapshot(repo, ws.WorktreeRollbackSnapshot(
            ref=base.stable_ref, index=index_before,
            path_states=(*ws.snapshot_commit_paths(repo, base.stable_ref, tracked - set(base.preexisting_untracked)
                                                   - set(base.preexisting_gitlinks)),
                         *(base.preexisting_gitlinks[path] for path in links)),
            # A protected untracked file the run staged is restored from its own bytes, never deleted.
            untracked={path: base.preexisting_untracked[path]
                       for path in mutated | (tracked & set(base.preexisting_untracked))}), to_restore)
    for path in sorted(to_restore, key=_byte_order):
        action, reason = _reason(base, path, new)
        cycle.footprint.record(_guard_event(action, path, reason, phase=phase, round_number=round_number))
    if ws.snapshot_index(repo) != index_before:
        raise GitError("scope enforcement changed the repository index")
    if any(_residuals(cycle)):
        raise GitError("scope enforcement left paths outside the authorized run footprint or protected state")
    return bool(to_restore)


def confine(cycle: FixCycle, *, phase: str, round_number: int | None) -> bool:
    """Generated-file guard, footprint enforcement, then quote scrub; return whether the tree changed."""
    before = cycle.tree_key()
    restored = restore_generated(cycle, phase=phase, round_number=round_number)
    moved = enforce_footprint(cycle, phase=phase, round_number=round_number)
    retained = set(GitRepo(cycle.work.repo).confined_changed_paths(cycle.base.stable_ref)) & (
        cycle.footprint.run_allowed_paths - set(cycle.base.preexisting_untracked))
    scrub_smart_quotes_changed_files(cycle.work.repo, sorted(retained), pre_fix_ref=cycle.base.stable_ref)
    return bool(restored) or moved or before != cycle.tree_key()
