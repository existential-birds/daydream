"""Fix prompts and the bounded, isolated fan-out of footprint groups.

Items whose authorized footprints overlap form one group. Each group gets a disposable
checkout, tries one batched turn, falls back to per-finding turns, and publishes only
after every writer has joined. Group wall time and serial-call count bound dispatch.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

import anyio

from daydream import agent, config, ui
from daydream.backends import effective_fanout_concurrency
from daydream.evidence.lifecycle import dispatch_scope, maybe_fork, partial_or_failed_terminal
from daydream.evidence.models import DaydreamPhase
from daydream.evidence.recorder import get_current_recorder
from daydream.file_group_budget import FileGroupBudget
from daydream.fix.isolation import isolated_round
from daydream.fix.testing import recipe_prompt
from daydream.generated_files import GENERATED_FILES_PROMPT_RULE
from daydream.git.worktree_state import WorktreeRollbackSnapshot, restore_group_worktree_from_snapshot
from daydream.review_budget import BudgetLedger, ReasonCode

if TYPE_CHECKING:
    from pathlib import Path

    from rich.text import Text

    from daydream.backends import Backend
    from daydream.fix.footprint import AuthorizedFixFootprint
    from daydream.fix.isolation import FixIsolationRound
    from daydream.fix.models import TestRecipe
    from daydream.workspace import WorkContext

SCOPE_REQUEST_BEGIN = "BEGIN SCOPE REQUEST"
SCOPE_REQUEST_END = "END SCOPE REQUEST"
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


def _guidance(item: dict[str, Any]) -> str:
    """Prior-round fix-verify verdicts, else advisory recommendation verdicts."""
    if item.get("fix_verify_verdict"):
        reason = f" Verifier reason: {item['fix_verify_reason']}." if item.get("fix_verify_reason") else ""
        return f"\nPrevious round fix-verify verdict: {item['fix_verify_verdict']}.{reason} Re-address it accordingly."
    verdict = item.get("verifier_verdict")
    if not verdict:
        return ""
    text = f"\nVerifier verdict: {verdict}. Evidence: {item.get('evidence', '')}.\n"
    if assumptions := item.get("unverified_assumptions"):
        text += f"Unverified assumptions: {'; '.join(map(str, assumptions))}.\n"
    if verdict == "contradicts":
        text += "Do NOT apply the recommendation literally; preserve the cited spec or stop and report.\n"
    elif verdict == "uncertain":
        text += "The verifier could not confirm this recommendation: apply the minimal fix or stop and report.\n"
    return text


def _finding(repo: Path, number: int, item: dict[str, Any]) -> str:
    path = repo / item["file"]
    lines = [f"\n{number}. {item['description']}", f"   File: {path if path.is_file() else item['file']}"]
    lines += [f"   Line: {item['line']}"] if item.get("line") is not None else []
    lines += [f"   Evidence: {item['evidence']}"] if item.get("evidence") else []
    lines += [f"   Related files: {', '.join(item['related_files'])}"] if item.get("related_files") else []
    return "\n".join(lines) + "\n"


def fix_prompt(repo: Path, items: list[dict[str, Any]], scope: tuple[frozenset[str], frozenset[str]],
               recipe: TestRecipe) -> str:
    """One prompt for one finding or a footprint group, with its edit scope and verifier guidance."""
    findings = "".join(_finding(repo, number, item) for number, item in enumerate(items, 1))
    guidance = "".join(f"\nVerifier guidance for finding {number}:{text}"
                       for number, item in enumerate(items, 1) if (text := _guidance(item)))
    prompt = (f"Fix these {len(items)} issue(s):\n{findings}\nMake the minimal changes needed to address ALL of "
              f"them in one coherent patch.\n{GUARDRAILS}{scope_clause(*scope)}{guidance}")
    return recipe_prompt(prompt, recipe)


def group_items(items: list[dict[str, Any]], footprint: AuthorizedFixFootprint) -> list[list[dict[str, Any]]]:
    """Transitively union items whose authorized paths overlap, keeping severity order within and across groups."""
    groups: list[tuple[set[str], list[dict[str, Any]]]] = []
    for item in items:
        paths = set(footprint.item_paths(item["item_uid"]))
        joined = [group for group in groups if group[0] & paths]
        groups = [group for group in groups if not group[0] & paths]
        groups.append((paths.union(*(group[0] for group in joined)), [*(i for g in joined for i in g[1]), item]))
    order = {item["item_uid"]: index for index, item in enumerate(items)}
    members = [sorted(group[1], key=lambda item: order[item["item_uid"]]) for group in groups]
    return sorted(members, key=lambda group: order[group[0]["item_uid"]])


def _print(text: Text) -> None:
    """Plain line output: concurrent groups must not each drive a Rich Live renderer."""
    agent.console.print(text)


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

    async def turn(self, work: WorkContext, items: list[dict[str, Any]], edit: frozenset[str],
                   budget: FileGroupBudget) -> ReasonCode | None:
        """One fix turn whose wall allowance scales with its size, inside the group deadline."""
        for item in items:
            ui.print_fix_progress(agent.console, self.numbers[item["item_uid"]], len(self.numbers), item["description"])
        prompt = fix_prompt(work.repo, items, (edit, self.footprint.run_allowed_paths), self.recipe)
        outcome = await agent.run_agent(
            self.backend, work.repo, prompt + concise(self.backend), phase=DaydreamPhase.FIX, progress_callback=_print,
            budget=BudgetLedger("fix", wall_s=config.DEFAULT_WALL_BUDGET_S * len(items), deadline=budget.deadline))
        stop = agent.stop_of(outcome)
        return None if stop is None else stop.code

    def stop(self, key: str, reason: str, budget: FileGroupBudget, size: int) -> None:
        """Record a group budget stop; edits completed before it are kept."""
        recorder = get_current_recorder()
        if recorder is not None:
            recorder.emit_phase_event(DaydreamPhase.FIX, "file_group_budget_exceeded", metadata={
                "file": key, "reason": reason, "items_processed": budget.items_processed,
                "items_skipped": size - budget.items_processed, "elapsed_s": budget.elapsed_s()})
        self.failures[key] = f"file_group_budget_exceeded: {reason}"
        ui.print_warning(agent.console, f"File group '{key}' budget exceeded ({reason}) after "
                                        f"{budget.items_processed} item(s); skipping the rest.")

    async def serially(self, key: str, group: _Group, budget: FileGroupBudget) -> None:
        """Per-finding turns; a wall cut mid-turn restores the group, a pre-dispatch stop keeps prior edits."""
        for item in group.items:
            if (reason := budget.check()) is not None:
                return self.stop(key, reason, budget, len(group.items))
            code = await self.turn(group.work, [item], group.edit, budget)
            if code is ReasonCode.HOST_WALL_BUDGET_EXHAUSTION:
                group.restore()
                if not (self.group_wall_s > config.DEFAULT_WALL_BUDGET_S and budget.remaining() > 0):
                    return self.stop(key, "group_wall_budget_exceeded", budget, len(group.items))
            budget.record_item()
            self.succeeded.add(key)
        return None

    async def run_group(self, key: str, group: _Group) -> None:
        """A batched turn, falling back to per-finding turns; any failure restores the whole group."""
        budget = FileGroupBudget(max_wall_seconds=self.group_wall_s, max_serial_items=self.group_items)
        try:
            if len(group.items) == 1:
                await self.serially(key, group, budget)
            elif (reason := budget.check()) is not None:
                self.stop(key, reason, budget, len(group.items))
            else:
                await self._batch(key, group, budget)
        except Exception as exc:  # noqa: BLE001 - one group's failure is isolated from its siblings
            self.succeeded.discard(key)
            failure: Exception = exc
            try:
                group.restore()
            except Exception as restore_failure:  # noqa: BLE001 - recorded in place of the original failure
                failure = restore_failure
            self.failures[key] = f"{type(failure).__name__}: {failure}"
            ui.print_warning(agent.console, f"Fixes for '{key}' failed ({self.failures[key]}); its group was "
                                            "restored and successful sibling-group edits were preserved.")

    async def _batch(self, key: str, group: _Group, budget: FileGroupBudget) -> None:
        try:
            stopped = await self.turn(group.work, group.items, group.edit, budget) is not None
        except Exception:  # noqa: BLE001 - a failed batch falls back to per-finding turns from a clean group
            stopped = True
        if stopped:
            group.restore()
            await self.serially(key, group, budget)
            return
        budget.record_item()
        self.succeeded.add(key)


@dataclass(frozen=True)
class _Group:
    """One footprint group's isolated checkout and rollback point."""

    items: list[dict[str, Any]]
    edit: frozenset[str]
    work: WorkContext
    snapshot: WorktreeRollbackSnapshot
    isolation: FixIsolationRound

    def restore(self) -> None:
        self.isolation.audit_group(self.work.repo, self.snapshot)
        restore_group_worktree_from_snapshot(self.work.repo, self.snapshot, self.edit)


async def fix_round(work: WorkContext, items: list[dict[str, Any]], fan: FanOut) -> dict[str, str]:
    """Fix every footprint group concurrently; return the group-key-to-reason failures."""
    groups = group_items(items, fan.footprint)
    fan.numbers = {item["item_uid"]: number for number, item in enumerate(items, 1)}
    keys = [group[0]["file"] for group in groups]
    recorder = get_current_recorder()
    limiter = anyio.CapacityLimiter(effective_fanout_concurrency(10, fan.backend))
    slug = {key: "fix-" + key.replace("/", "-").replace("\\", "-") for key in keys}
    async with (dispatch_scope(recorder, phase=DaydreamPhase.FIX, descriptors=tuple(slug.values())) as dispatch,
                isolated_round(work, fan.footprint) as isolation):
        # Every checkout exists before any backend starts, so cloning never eats a sibling's wall budget.
        prepared = {}
        for key, members in zip(keys, groups, strict=True):
            edit = fan.footprint.group_paths(members)
            prepared[key] = _Group(members, edit, *isolation.create_group(edit), isolation)

        async def run(key: str) -> None:
            async with limiter, maybe_fork(recorder, slug[key], dispatch=dispatch):
                group = prepared[key]
                await fan.run_group(key, group)
                if key in fan.succeeded:
                    isolation.retain_group(group.work.repo, group.edit, group.snapshot)

        async with anyio.create_task_group() as tasks:
            for key in keys:
                tasks.start_soon(run, key)
        if dispatch is not None and fan.failures:
            dispatch.finish(*partial_or_failed_terminal(fan.succeeded))
    return fan.failures
