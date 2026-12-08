"""Fix prompts and the bounded, isolated fan-out of footprint groups.

Items whose authorized footprints overlap form one group. Each group gets a disposable
checkout, tries one batched turn, falls back to per-finding turns, and publishes only
after every writer has joined. Group wall time and serial-call count bound dispatch.
"""

from __future__ import annotations

import stat
import tempfile
from contextlib import asynccontextmanager
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import TYPE_CHECKING

import anyio

from daydream import agent, config, ui
from daydream.backends import effective_fanout_concurrency
from daydream.evidence.lifecycle import dispatch_scope, maybe_fork, partial_or_failed_terminal
from daydream.evidence.models import DaydreamPhase
from daydream.evidence.recorder import get_current_recorder
from daydream.file_group_budget import FileGroupBudget
from daydream.fix.confine import FixFootprintEvent
from daydream.fix.testing import recipe_prompt
from daydream.generated_files import GENERATED_FILES_PROMPT_RULE
from daydream.git import worktree_state as ws
from daydream.git.models import GitError, MissingPath
from daydream.git.repo import GitRepo
from daydream.review_budget import BudgetLedger, ReasonCode

if TYPE_CHECKING:
    from collections.abc import AsyncIterator, Iterable

    from rich.text import Text

    from daydream.backends import Backend
    from daydream.fix.confine import AuthorizedFixFootprint
    from daydream.fix.models import FixItem, TestRecipe
    from daydream.git.models import GitPathState
    from daydream.workspace import WorkContext

SCOPE_REQUEST_BEGIN = "BEGIN SCOPE REQUEST"
SCOPE_REQUEST_END = "END SCOPE REQUEST"
BUDGET_STOP = "file_group_budget_exceeded"
_CONCISE = ("\nCONCISE MODE: Apply the fix directly. Do not explain your reasoning unless blocked. Output only "
            "the tool calls needed to apply the fix.\n")
GUARDRAILS = f"""
Do NOT change error handling semantics unless the issue explains why the current strategy is wrong.
Anchor the change to what this finding names; do NOT make gratuitous edits to adjacent code.
If the finding conflicts with an explicit in-code contract (a schema, a type signature, a documented
intent), the contract wins: stop and report the conflict. Treat low/medium-confidence findings skeptically.
Preserve ASCII quotes verbatim; never introduce typographic smart quotes.
Never run `git add`, `git stash`, `git checkout`, `git reset`, or `git commit`: report why instead.
{GENERATED_FILES_PROMPT_RULE}
"""
_ADVICE = {"contradicts": "Do NOT apply the recommendation literally; preserve the cited spec or stop and report.\n",
           "uncertain": "The verifier could not confirm this recommendation: apply the minimal fix or stop and "
                        "report.\n"}


def concise(backend: Backend) -> str:
    return _CONCISE if backend.capabilities.concise_fix_prompts else ""


def scope_clause(edit: frozenset[str], read: frozenset[str]) -> str:
    """The edit list is the enforcement contract; a path outside it is reachable only by asking for it."""
    return (f"\nAuthorized edit scope (ONLY these repository-relative paths): {', '.join(sorted(edit)) or '(none)'}\n"
            f"Run-readable context (read-only): {', '.join(sorted(read - edit)) or '(none)'}\n"
            "If a correct fix needs a path you are not authorized to edit, do NOT edit it. End your final message "
            f"with exactly one block naming every path you need and the file:line evidence for each:\n"
            f"{SCOPE_REQUEST_BEGIN}\n"
            '{"paths": ["relative/path.py"], "evidence": {"relative/path.py": "file:line -- why"}}\n'
            f"{SCOPE_REQUEST_END}\n")


def _guidance(item: FixItem) -> str:
    """Prior-round fix-verify verdicts, else advisory recommendation verdicts."""
    if item.previous is not None:
        reason = f" Verifier reason: {item.previous.reason}." if item.previous.reason else ""
        return f"\nPrevious round fix-verify verdict: {item.previous.verdict}.{reason} Re-address it accordingly."
    if item.verifier_verdict is None:
        return ""
    assumptions = "; ".join(item.unverified_assumptions)
    return (f"\nVerifier verdict: {item.verifier_verdict}. Evidence: {item.evidence}.\n"
            + (f"Unverified assumptions: {assumptions}.\n" if assumptions else "")
            + _ADVICE.get(item.verifier_verdict, ""))


def _finding(repo: Path, number: int, item: FixItem) -> str:
    path = repo / item.file
    lines = [f"\n{number}. {item.description}", f"   File: {path if path.is_file() else item.file}",
             *([f"   Line: {item.line}"] if item.line is not None else []),
             *([f"   Evidence: {item.evidence}"] if item.evidence else []),
             *([f"   Related files: {', '.join(item.related_files)}"] if item.related_files else [])]
    return "\n".join(lines) + "\n"


def fix_prompt(repo: Path, items: list[FixItem], scope: tuple[frozenset[str], frozenset[str]],
               recipe: TestRecipe) -> str:
    """One prompt for one finding or a footprint group, with its edit scope and verifier guidance."""
    findings = "".join(_finding(repo, number, item) for number, item in enumerate(items, 1))
    guidance = "".join(f"\nVerifier guidance for finding {number}:{text}"
                       for number, item in enumerate(items, 1) if (text := _guidance(item)))
    prompt = (f"Fix these {len(items)} issue(s):\n{findings}\nMake the minimal changes needed to address ALL of "
              f"them in one coherent patch.\n{GUARDRAILS}{scope_clause(*scope)}{guidance}")
    return recipe_prompt(prompt, recipe)


def group_items(items: list[FixItem], footprint: AuthorizedFixFootprint) -> list[list[FixItem]]:
    """Transitively union items whose authorized paths overlap, keeping severity order within and across groups."""
    groups: list[tuple[frozenset[str], list[FixItem]]] = []
    for item in items:
        paths = footprint.item_paths(item.item_uid)
        joined = [group for group in groups if group[0] & paths]
        groups = [group for group in groups if not group[0] & paths]
        groups.append((paths.union(*(g[0] for g in joined)), [*(i for g in joined for i in g[1]), item]))
    order = {item.item_uid: index for index, item in enumerate(items)}
    members = [sorted(group[1], key=lambda item: order[item.item_uid]) for group in groups]
    return sorted(members, key=lambda group: order[group[0].item_uid])


def _real_directories(root: Path, paths: Iterable[str]) -> dict[str, int]:
    """Every existing parent directory of ``paths`` with its mode; a non-directory ancestor fails closed."""
    directories: dict[str, int] = {}
    for ancestor in {parent for path in paths for parent in (root / path).parents if parent.is_relative_to(root)}:
        try:
            mode = ancestor.lstat().st_mode
        except FileNotFoundError:
            continue
        if not stat.S_ISDIR(mode):
            raise GitError("fix baseline ancestor is not a real directory")
        if ancestor != root:
            directories[str(ancestor.relative_to(root))] = stat.S_IMODE(mode)
    return directories


def _snapshot(repo: Path, paths: Iterable[str], untracked: dict[str, GitPathState]) -> ws.WorktreeRollbackSnapshot:
    return ws.WorktreeRollbackSnapshot(ref=GitRepo(repo).head_sha(), index=ws.snapshot_index(repo), untracked=untracked,
                                       path_states=ws.snapshot_worktree_paths(repo, paths, allow_leaf_symlink=True))


def _changed(repo: Path, paths: Iterable[str], baseline: Iterable[GitPathState]) -> list[str]:
    """The ``paths`` whose current state differs from ``baseline`` (a path absent there was missing)."""
    known = {state.path: state for state in baseline}
    return [state.path for state in ws.snapshot_worktree_paths(repo, paths, allow_leaf_symlink=True)
            if state != known.get(state.path, MissingPath(path=state.path))]


class FixIsolationRound:
    """Keep every fix group away from shared source and index state.

    Not a filesystem sandbox: a shell may address the original checkout, so the parent
    is restored after *all* agents join and before any group's authorized result is
    imported. Failed or cancelled groups never publish their disposable checkout.
    """

    def __init__(self, work: WorkContext, footprint: AuthorizedFixFootprint) -> None:
        self.work, self.footprint = work, footprint
        self._temporary = tempfile.TemporaryDirectory(prefix="daydream-fix-")
        self.root = Path(self._temporary.name).resolve()
        self._published: list[tuple[Path, frozenset[str]]] = []
        try:
            self._raw_index = ws.snapshot_raw_index(work.repo)
            git = GitRepo(work.repo)
            untracked = {**ws.snapshot_untracked_paths(work.repo, include_runtime_artifacts=False),
                         **ws.snapshot_ignored_owner_paths(work.repo)}
            paths = {*git.ls_files(), *git.tree_paths("HEAD")}
            self.parent = _snapshot(work.repo, paths, untracked)
            self._directories = _real_directories(work.repo, (*paths, *untracked))
            ws.writable_copy(work.repo, self.root / "baseline", include_untracked=True)
        except BaseException:
            self._temporary.cleanup()
            raise

    def create_group(self, paths: Iterable[str]) -> tuple[WorkContext, ws.WorktreeRollbackSnapshot]:
        """An independently writable repository at the round baseline, with its rollback point."""
        destination = self.root / str(len(list(self.root.iterdir())))
        ws.writable_copy(self.root / "baseline", destination, include_untracked=True)
        untracked = ws.snapshot_untracked_paths(destination, include_runtime_artifacts=False)
        return replace(self.work, repo=destination, is_ephemeral=True), _snapshot(destination, paths, untracked)

    def retain_group(self, repo: Path, paths: frozenset[str], snapshot: ws.WorktreeRollbackSnapshot) -> None:
        """Queue a successful group's assigned paths; audit everything else it wrote as discarded."""
        admitted = paths - set(self.parent.untracked)
        self.audit_group(repo, snapshot, admitted=admitted)
        self._published.append((repo, admitted))

    def audit_group(self, repo: Path, snapshot: ws.WorktreeRollbackSnapshot, *,
                    admitted: frozenset[str] = frozenset()) -> None:
        """Record discarded writes even when a group never succeeds."""
        changed = GitRepo(repo).confined_changed_paths(snapshot.ref, runtime_artifacts=False)
        for path in _changed(repo, changed, (*self.parent.path_states, *snapshot.path_states,
                                             *snapshot.untracked.values())):
            if path not in admitted:
                self._audit(path, "discarded isolated fixer write outside its assigned footprint")

    def _audit(self, path: str, reason: str) -> None:
        self.footprint.record(FixFootprintEvent(action="restore", path=path, origin="guard", phase="fix_group",
                                                reason=reason))

    def restore_parent(self) -> None:
        """Undo direct parent writes, never following a replaced parent directory, then the raw index."""
        repo = self.work.repo
        try:
            for relative, mode in sorted(self._directories.items(), key=lambda item: (item[0].count("/"), item[0])):
                directory = repo / relative
                if directory.is_symlink() or (directory.exists() and not directory.is_dir()):
                    directory.unlink()
                    self._audit(relative, "removed replacement of a parent directory without following it")
                directory.mkdir(mode=mode, exist_ok=True)
                directory.chmod(mode)
            paths = {*GitRepo(repo).confined_changed_paths(self.parent.ref, runtime_artifacts=False),
                     *self.parent.untracked, *(state.path for state in self.parent.path_states),
                     *ws.snapshot_ignored_owner_paths(repo)}
            changed = _changed(repo, paths, (*self.parent.path_states, *self.parent.untracked.values()))
            if changed:
                ws.restore_group_worktree_from_snapshot(repo, self.parent, changed, allow_leaf_type_replacement=True)
            for path in sorted(changed):
                self._audit(path, "restored a direct parent write before importing isolated fixes")
        finally:
            ws.restore_raw_index(repo, self._raw_index)

    def publish(self) -> None:
        """Import only retained assigned states, after every writer has joined."""
        for source, paths in self._published:
            ws.copy_worktree_paths(source, self.work.repo, paths)

    def close(self) -> None:
        self._temporary.cleanup()


@asynccontextmanager
async def isolated_round(work: WorkContext, footprint: AuthorizedFixFootprint) -> AsyncIterator[FixIsolationRound]:
    """Join isolated writers, restore direct parent writes, then import fixes; restoration also follows failure."""
    isolation = FixIsolationRound(work, footprint)
    try:
        try:
            yield isolation
        except BaseException as fanout_error:
            try:
                isolation.restore_parent()
                isolation.publish()
            except BaseException as restore_error:  # noqa: BLE001 - both failures are re-raised together
                raise BaseExceptionGroup("fix fan-out failed and parent restoration also failed",
                                         [fanout_error, restore_error]) from None
            raise
        isolation.restore_parent()
        isolation.publish()
    finally:
        isolation.close()


def _print(text: Text) -> None:
    """Plain line output: concurrent groups must not each drive a Rich Live renderer."""
    agent.console.print(text)


@dataclass(frozen=True)
class _Group:
    """One footprint group's isolated checkout and rollback point."""

    key: str
    items: list[FixItem]
    edit: frozenset[str]
    work: WorkContext
    snapshot: ws.WorktreeRollbackSnapshot
    isolation: FixIsolationRound

    def restore(self) -> None:
        self.isolation.audit_group(self.work.repo, self.snapshot)
        ws.restore_group_worktree_from_snapshot(self.work.repo, self.snapshot, self.edit)


@dataclass
class FanOut:
    """One round's shared dispatch state: backend, recipe, bounds and the failures it records."""

    backend: Backend
    footprint: AuthorizedFixFootprint
    recipe: TestRecipe
    group_wall_s: float = config.DEFAULT_GROUP_MAX_WALL_S
    group_items: int = config.DEFAULT_GROUP_MAX_SERIAL_ITEMS
    numbers: dict[str, int] = field(default_factory=dict)
    failures: dict[str, str] = field(default_factory=dict)
    succeeded: set[str] = field(default_factory=set)

    async def turn(self, group: _Group, items: list[FixItem], budget: FileGroupBudget) -> ReasonCode | None:
        """One fix turn whose wall allowance scales with its size, inside the group deadline."""
        for item in items:
            ui.print_fix_progress(agent.console, self.numbers[item.item_uid], len(self.numbers), item.description)
        prompt = fix_prompt(group.work.repo, items, (group.edit, self.footprint.run_allowed_paths), self.recipe)
        outcome = await agent.run_agent(
            self.backend, group.work.repo, prompt + concise(self.backend), phase=DaydreamPhase.FIX,
            progress_callback=_print,
            budget=BudgetLedger("fix", wall_s=config.DEFAULT_WALL_BUDGET_S * len(items), deadline=budget.deadline))
        stop = agent.stop_of(outcome)
        return None if stop is None else stop.code

    def stop(self, group: _Group, reason: str, budget: FileGroupBudget) -> None:
        """Record a group budget stop; edits completed before it are kept."""
        if (recorder := get_current_recorder()) is not None:
            recorder.emit_phase_event(DaydreamPhase.FIX, BUDGET_STOP, metadata={
                "file": group.key, "reason": reason, "items_processed": budget.items_processed,
                "items_skipped": len(group.items) - budget.items_processed, "elapsed_s": budget.elapsed_s()})
        self.failures[group.key] = f"{BUDGET_STOP}: {reason}"
        ui.print_warning(agent.console, f"File group '{group.key}' budget exceeded ({reason}) after "
                                        f"{budget.items_processed} item(s); skipping the rest.")

    async def serially(self, group: _Group, budget: FileGroupBudget) -> None:
        """Per-finding turns; a wall cut mid-turn restores the group, a pre-dispatch stop keeps prior edits."""
        for item in group.items:
            if (reason := budget.check()) is not None:
                return self.stop(group, reason, budget)
            if await self.turn(group, [item], budget) is ReasonCode.HOST_WALL_BUDGET_EXHAUSTION:
                group.restore()
                if self.group_wall_s <= config.DEFAULT_WALL_BUDGET_S or budget.remaining() <= 0:
                    return self.stop(group, "group_wall_budget_exceeded", budget)
            budget.record_item()
            self.succeeded.add(group.key)
        return None

    async def _batched(self, group: _Group, budget: FileGroupBudget) -> bool:
        try:
            return await self.turn(group, group.items, budget) is None
        except Exception:  # noqa: BLE001 - a failed batch falls back to per-finding turns from a clean group
            return False

    async def run_group(self, group: _Group) -> None:
        """A batched turn, falling back to per-finding turns; any failure restores the whole group."""
        budget = FileGroupBudget(max_wall_seconds=self.group_wall_s, max_serial_items=self.group_items)
        try:
            if len(group.items) > 1 and budget.check() is None:
                if await self._batched(group, budget):
                    budget.record_item()
                    self.succeeded.add(group.key)
                    return
                group.restore()
            await self.serially(group, budget)
        except Exception as exc:  # noqa: BLE001 - one group's failure is isolated from its siblings
            self.succeeded.discard(group.key)
            failure: Exception = exc
            try:
                group.restore()
            except Exception as restore_failure:  # noqa: BLE001 - recorded in place of the original failure
                failure = restore_failure
            self.failures[group.key] = f"{type(failure).__name__}: {failure}"
            ui.print_warning(agent.console, f"Fixes for '{group.key}' failed ({self.failures[group.key]}); its "
                                            "group was restored and successful sibling-group edits were preserved.")


async def fix_round(work: WorkContext, items: list[FixItem], fan: FanOut) -> dict[str, str]:
    """Fix every footprint group concurrently; return the group-key-to-reason failures."""
    fan.numbers = {item.item_uid: number for number, item in enumerate(items, 1)}
    groups = {members[0].file: members for members in group_items(items, fan.footprint)}
    recorder = get_current_recorder()
    limiter = anyio.CapacityLimiter(effective_fanout_concurrency(10, fan.backend))
    slug = {key: "fix-" + key.replace("/", "-").replace("\\", "-") for key in groups}
    async with (dispatch_scope(recorder, phase=DaydreamPhase.FIX, descriptors=tuple(slug.values())) as dispatch,
                isolated_round(work, fan.footprint) as isolation):
        # Every checkout exists before any backend starts, so cloning never eats a sibling's wall budget.
        prepared = [_Group(key, members, edit, *isolation.create_group(edit), isolation)
                    for key, members in groups.items() for edit in [fan.footprint.group_paths(members)]]

        async def run(group: _Group) -> None:
            async with limiter, maybe_fork(recorder, slug[group.key], dispatch=dispatch):
                await fan.run_group(group)
                if group.key in fan.succeeded:
                    isolation.retain_group(group.work.repo, group.edit, group.snapshot)

        async with anyio.create_task_group() as tasks:
            for group in prepared:
                tasks.start_soon(run, group)
        if dispatch is not None and fan.failures:
            dispatch.finish(*partial_or_failed_terminal(fan.succeeded))
    return fan.failures
