"""Run the canonical suite and offer bounded, confined repair turns after a failure.

Every repair outcome is confined before anything reruns. A turn that ends on its own
reruns the suite; a turn a host budget cut short earns one bounded rerun of its confined
partial work; anything else aborts with a deterministic Markdown handoff. Only a passing
suite proceeds, except an operator's explicit ignore when no repair touched the tree.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Literal

from daydream import agent, clock, config, ui
from daydream.evidence.models import DaydreamPhase
from daydream.fix.confine import confine
from daydream.fix.dispatch import SCOPE_REQUEST_BEGIN, SCOPE_REQUEST_END, concise, scope_clause
from daydream.fix.footprint import FixFootprintEvent
from daydream.fix.models import (
    RepairAborted,
    RepairBudgetCut,
    RepairRecord,
    RepairTurnDone,
    TestBlocked,
    TestFailed,
    TestPassed,
)
from daydream.fix.testing import recipe_prompt, run_suite, tail
from daydream.generated_files import GENERATED_FILES_PROMPT_RULE
from daydream.git.models import GitError
from daydream.git.repo import GitRepo
from daydream.redaction import redact_text
from daydream.repository_paths import InvalidRepositoryFilePath, canonicalize_repository_file_path
from daydream.review_budget import BUDGET_REASON_CODES, BudgetLedger, StopRecord
from daydream.run_context import resolve_gate, resolve_run_context

if TYPE_CHECKING:
    from pathlib import Path

    from daydream.backends import Backend
    from daydream.fix.confine import FixCycle
    from daydream.fix.models import RepairTurnResult, TestRecipe, TestRun

type HealOutcome = Literal["passed", "ignored", "failed", "blocked"]
type _Action = Literal["retry", "repair", "ignore", "abort"]
_EXCERPT_CHARS = 2000


@dataclass
class HealResult:
    """Every suite run and repair turn, and whether the retained tree may proceed."""

    outcome: HealOutcome = "failed"
    runs: list[TestRun] = field(default_factory=list)
    repairs: list[RepairTurnResult] = field(default_factory=list)


def _next_action(*, repaired: bool) -> _Action:
    """``--yes`` allows one repair then aborts; unattended runs abort; interactive runs choose."""
    context = resolve_run_context()
    decision = resolve_gate(assume=context.policy.assume, interactive=context.policy.interactive, safe_default=False)
    if decision is not None:
        return "repair" if decision and not repaired else "abort"
    ui.print_menu(agent.console, "What would you like to do?", [
        ("1", "Retry tests (run again without fixes)"), ("2", "Fix and retry (launch agent to fix issues)"),
        ("3", "Ignore and continue (failure still recorded)"), ("4", "Abort (exit with failure)")])
    choice = context.choice("Choice", default="2", safe_default="4", console=agent.console)
    actions: dict[str, _Action] = {"1": "retry", "2": "repair", "3": "ignore"}
    return actions.get(choice, "abort")


def scope_request(output: str) -> dict[str, Any] | None:
    """The one structured block a turn may end with; anything unparseable requests nothing."""
    if SCOPE_REQUEST_BEGIN not in output:
        return None
    body = output.split(SCOPE_REQUEST_BEGIN, 1)[1]
    if SCOPE_REQUEST_END not in body:
        return None
    try:
        payload = json.loads(body.split(SCOPE_REQUEST_END, 1)[0])
    except ValueError:
        return None
    return payload if isinstance(payload, dict) and isinstance(payload.get("paths"), list) else None


@dataclass
class Healer:
    """One fix cycle's test step: the suite, its repair backend and the handoff destination."""

    cycle: FixCycle
    recipe: TestRecipe
    backend: Backend
    items: list[dict[str, Any]]
    handoff: Path
    wall_s: float = config.DEFAULT_WALL_BUDGET_S
    result: HealResult = field(default_factory=HealResult)
    continued: bool = False

    async def run(self) -> HealResult:
        """Test, then repair or retry until a pass, an ignore, a block, or an abort."""
        ui.print_phase_hero(agent.console, "AWAKEN", "testing the vision")
        while True:
            run = await run_suite(self.cycle.work.repo, self.recipe, session_id=self.cycle.session_id,
                                  tree_key=self.cycle.tree_key)
            self.result.runs.append(run)
            if isinstance(run, TestBlocked):
                ui.print_error(agent.console, "Test configuration: no execution", run.command.message)
                return self._end("blocked")
            if isinstance(run, TestPassed):
                ui.print_success(agent.console, "Tests passed")
                return self._end("passed")
            action = await self._after_failure(run)
            if action == "abort":
                return self._abort(run)
            if action == "ignore":
                return self._end("ignored")

    async def _after_failure(self, run: TestFailed) -> _Action:
        """Choose and perform the next step; a repair the host cannot rerun against becomes an abort."""
        ui.print_warning(agent.console, "Tests failed.")
        if agent.is_environmental_failure(run.output):
            ui.print_warning(agent.console, "Test failure looks environmental; skipping the heal loop.")
            return "abort"
        action = _next_action(repaired=bool(self.result.repairs))
        if action == "ignore" and self.result.repairs:
            ui.print_warning(agent.console, "A repaired tree proceeds only on a passing suite; aborting.")
            return "abort"
        return await self._repair_and_rerun(run) if action == "repair" else action

    async def _repair_and_rerun(self, run: TestFailed) -> _Action:
        turn = await self.repair(run)
        self.result.repairs.append(turn)
        match turn:
            case RepairAborted():
                ui.print_warning(agent.console, f"Repair turn aborted ({turn.reason}); not rerunning tests.")
                return "abort"
            case RepairBudgetCut() if self.continued:
                ui.print_warning(agent.console, "A second repair turn was cut short; its bounded rerun is spent.")
                return "abort"
            case RepairBudgetCut():
                self.continued = True
                ui.print_info(agent.console, "Repair turn was cut short; validating its confined edits once.")
            case RepairTurnDone():
                pass
        return "repair"

    def _end(self, outcome: HealOutcome) -> HealResult:
        self.result.outcome = outcome
        return self.result

    def _abort(self, run: TestFailed) -> HealResult:
        ui.print_error(agent.console, "Tests failed", "Aborting heal loop (no further auto-retries)")
        body = handoff_markdown(self.cycle, run, self.result.repairs)
        try:
            self.handoff.parent.mkdir(parents=True, exist_ok=True)
            self.handoff.write_text(body, encoding="utf-8")
            ui.print_info(agent.console, f"Handoff written: {self.handoff}")
        except OSError as exc:
            ui.print_warning(agent.console, f"Failed to write the handoff ({exc}); printing it so it is not lost.")
            agent.console.print(body, markup=False, highlight=False)
        return self._end("failed")

    def _prompt(self, run: TestFailed, wall_s: float) -> str:
        text, truncated = tail(run.output)
        dropped = f" (truncated to its last {text.count(chr(10)) + 1} lines)" if truncated else ""
        files = sorted({item["file"] for item in self.items})
        evidence = [str(item["evidence"]) for item in self.items if item.get("evidence")]
        allowed = self.cycle.footprint.run_allowed_paths
        prompt = (f"The tests failed. Here is the test output{dropped}:\n\n{text}\n\n"
                  "Finding target files (not a diff of what changed):\n" + "".join(f"- {f}\n" for f in files)
                  + "".join(f"Evidence exemplar: {value}\n" for value in evidence)
                  + "\nAnalyze the failures and fix them, starting with the files above."
                  + scope_clause(allowed, allowed)
                  + f"\nTurn budget: {wall_s:g}s of wall clock; reaching it ends the turn mid-work and keeps the "
                    "partial edits. Land the most likely root-cause fix first.\n\n"
                  + GENERATED_FILES_PROMPT_RULE + concise(self.backend))
        return recipe_prompt(prompt, self.recipe)

    async def repair(self, run: TestFailed) -> RepairTurnResult:
        """One bounded repair turn; the host, not the turn, decides what happened to the tree."""
        git, started = GitRepo(self.cycle.work.repo), clock.monotonic()
        base, before = git.stash_create() or git.head_sha(), self.cycle.tree_key()
        wall_s = self.wall_s
        ui.print_info(agent.console, "Launching agent to fix test failures...")
        try:
            outcome = await agent.run_agent(self.backend, self.cycle.work.repo, self._prompt(run, wall_s),
                                            phase=DaydreamPhase.FIX, budget=BudgetLedger("test-repair", wall_s=wall_s))
        except Exception:
            self._confine()
            raise
        output = outcome.output if isinstance(outcome.output, str) else ""
        diagnostics = [] if (error := self._confine()) is None else [f"confinement_failed: {error}"]
        requested = self._widen(scope_request(output), diagnostics)
        try:
            changed = tuple(path for path in git.confined_changed_paths(base)
                            if path not in self.cycle.base.preexisting_untracked)
        except (GitError, OSError) as exc:
            changed, diagnostics = (), [*diagnostics, f"changed_paths_unavailable: {exc}"]
        stop = agent.stop_of(outcome)
        record = RepairRecord(
            turn=len(self.result.repairs) + 1, stop_code=None if stop is None else stop.code.value,
            backend=type(self.backend).__name__.removesuffix("Backend").lower(), model=self.backend.model,
            elapsed_s=clock.monotonic() - started, input_tree_key=before, output_tree_key=self.cycle.tree_key(),
            changed_paths=changed, requested_paths=requested, diagnostics=tuple(diagnostics),
            excerpt=redact_text(tail(output)[0])[-_EXCERPT_CHARS:] if output.strip() else "")
        return classify_repair(record, stop, error)

    def _confine(self) -> str | None:
        try:
            confine(self.cycle, phase="test_heal", round_number=None)
        except Exception as exc:  # noqa: BLE001 - a failed confinement is recorded as data on the turn
            return f"{type(exc).__name__}: {exc}"
        return None

    def _widen(self, request: dict[str, Any] | None, diagnostics: list[str]) -> tuple[str, ...]:
        """Grant a turn's own evidenced scope request after confinement, for later turns only."""
        if request is None:
            return ()
        evidence = request.get("evidence") if isinstance(request.get("evidence"), dict) else {}
        repo, paths = self.cycle.work.repo, []
        try:
            paths = sorted({canonicalize_repository_file_path(repo, value) for value in request["paths"]})
        except InvalidRepositoryFilePath as exc:
            diagnostics.append(f"scope_request_rejected: {exc}")
            return ()
        for path in paths:
            note = evidence.get(path) if isinstance(evidence, dict) else None
            self.cycle.footprint.widen(repo, FixFootprintEvent(
                action="approve_scope", path=path, origin="scope_request", phase="test_heal",
                reason=redact_text(note)[-500:] if isinstance(note, str) and note.strip()
                else "a repair turn requested this path from the failure it worked on"))
        return tuple(paths)


def classify_repair(record: RepairRecord, stop: StopRecord | None, confinement_error: str | None) -> RepairTurnResult:
    if confinement_error is not None:
        return RepairAborted(record=record, reason=f"confinement failed: {confinement_error}")
    if stop is None:
        return RepairTurnDone(record=record)
    if stop.code in BUDGET_REASON_CODES:
        return RepairBudgetCut(record=record)
    return RepairAborted(record=record, reason=f"turn stopped: {stop.code.value}")


def handoff_markdown(cycle: FixCycle, run: TestFailed, repairs: list[RepairTurnResult]) -> str:
    """A paste-ready handoff of verified facts only: no model prose, no private paths."""
    try:
        changed = GitRepo(cycle.work.repo).changed_paths("HEAD", untracked=True, runtime_artifacts=False)
    except GitError:
        changed = []
    output, _ = tail(run.output)
    lines = ["# Daydream handoff", "", "## Verified facts", "",
             f"- The canonical test command `{' '.join(run.key.argv)}` did not pass ({run.outcome}); "
             "the heal loop aborted.",
             f"- {len(changed)} file(s) differ from HEAD in the working tree (git).", "",
             "Tail of the failing test output:", "", "```", output, "```", "", "## Changed files", "",
             *(f"- {path}" for path in changed or ["_(none detected)_"]), ""]
    if repairs:
        lines += ["## Test repair attempts (host record)", ""]
        lines += [f"{turn.record.turn}. {turn.kind}: stop {turn.record.stop_code or '(none)'}, changed "
                  f"{', '.join(turn.record.changed_paths) or '(none observed)'}"
                  + (f"; diagnostics: {'; '.join(turn.record.diagnostics)}" if turn.record.diagnostics else "")
                  for turn in repairs]
        lines.append("")
    lines += ["## Instructions for the next agent", "",
              "The cause is UNKNOWN: derive it from evidence (read-only git and Read) before proposing anything. "
              "Propose an idiomatic root-cause fix in the project's existing patterns; never stub assertions, skip "
              "tests, or hardcode values to make a check pass.", ""]
    return "\n".join(lines)
