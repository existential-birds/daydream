"""Read-only verifier turns and the host checks that substantiate deterministic regression claims.

Recommendation verdicts are advisory. Post-fix verdicts route the fix rounds and gate the
commit; a ``regressed`` verdict that names a check is confirmed or refuted by running only
a repository-declared command, never model shell text.
"""

from __future__ import annotations

import contextlib
import re
import shlex
from typing import TYPE_CHECKING, Literal, get_args

from pydantic import BaseModel, ConfigDict, ValidationError

from daydream import agent, config
from daydream.evidence.lifecycle import phase_scope
from daydream.evidence.models import DaydreamPhase
from daydream.fix.models import CheckResult, FixVerdict, ResolvedCommand
from daydream.fix.testing import recipe_prompt, run_command
from daydream.git import worktree_state as ws
from daydream.git.models import GitError
from daydream.git.repo import GitRepo
from daydream.output_schema import strict_model_schema
from daydream.prompts.grounding import CWD_GROUNDING_INSTRUCTION, render_bash_allowlist
from daydream.repository_paths import path_is_confined
from daydream.review_budget import BudgetLedger

if TYPE_CHECKING:
    from pathlib import Path

    from daydream.backends import Backend
    from daydream.fix.confine import RetainedTree
    from daydream.fix.loop import FixRun
    from daydream.fix.models import FixItem, TestRecipe

type CheckKind = Literal["lint", "typecheck", "test", "build", "check"]
_MAKE_TARGETS = frozenset({"lint", "check", "test", "typecheck", "build", "validate", "verify"})
_CHECK_WALL_S = 60.0
_READ_ONLY = ("Read-only contract (MANDATORY): use Read, Grep, Glob, and Bash restricted to non-mutating commands "
              f"({render_bash_allowlist()}). Do NOT write, edit, move files, or run any state-changing git command.")


class Recommendation(BaseModel):
    """One advisory verdict on a finding's recommendation."""
    issue_id: int
    verdict: Literal["consistent", "contradicts", "uncertain"]
    evidence: str
    unverified_assumptions: list[str]


class _Recommendations(BaseModel):
    verdicts: list[Recommendation]


class Claim(BaseModel):
    """The verifier's wire verdict; the check fields select host-known checks, never shell text."""
    issue_id: int
    verdict: Literal["resolved", "unresolved", "wrong_target", "regressed"]
    path: str | None
    reason: str
    check_command: str | None
    check_kind: CheckKind | None
    check_only: bool


class _Claims(BaseModel):
    verdicts: list[Claim]


class _Envelope(BaseModel):
    model_config = ConfigDict(extra="ignore")
    verdicts: list[object]


class CheckClaimUnavailable(RuntimeError):
    """A deterministic regression claim could not obtain complete host evidence."""


def _report(items: list[FixItem]) -> str:
    lines = [f"{i.id}. [{i.file if i.line is None else f'{i.file}:{i.line}'}] {i.description}" for i in items]
    return "# Review\n\n## Issues\n" + "\n".join(lines) + "\n" if items else "# Review\n"


async def _ask[M: BaseModel](backend: Backend, repo: Path, prompt: str, wire: type[BaseModel],
                             model: type[M]) -> list[M]:
    """One read-only structured turn; each returned verdict is validated on its own, dropping malformed ones."""
    outcome = await agent.run_agent(backend, repo, prompt, output_schema=strict_model_schema(wire),
                                    budget=BudgetLedger("verify", wall_s=config.DEFAULT_WALL_BUDGET_S),
                                    phase=DaydreamPhase.VERIFY, read_only=True)
    try:
        raw = (_Envelope.model_validate_json(outcome.output) if isinstance(outcome.output, str)
               else _Envelope.model_validate(outcome.output)).verdicts
    except ValidationError:
        return []
    entries: list[M] = []
    for entry in raw:
        with contextlib.suppress(ValidationError):
            entries.append(model.model_validate(entry))
    return entries


async def verify_recommendations(backend: Backend, repo: Path, items: list[FixItem], *,
                                 strategy: str, recipe: TestRecipe) -> list[Recommendation]:
    """Classify each recommendation against its interface, siblings and docs; keep only asked-for ids."""
    prompt = (f"{strategy}\n\n{CWD_GROUNDING_INSTRUCTION.format(cwd=repo)}\nThe numbered findings to verify (each "
              f"`issue_id` MUST match the finding's leading number):\n\n{_report(items)}\nDo NOT re-run any reviews."
              f"\n\n{_READ_ONLY}\n\nBefore any verdict, quote the file:line and cited code you read in THIS turn; "
              "a verdict without that echo is invalid. For each finding, locate the interface the changed code "
              "participates in, every sibling implementation, and the doc-comment specifying the behavior. Verdicts: "
              "`consistent` (aligns with the doc and a sibling; cite one line), `contradicts` (would diverge from "
              "them; cite the conflict), `uncertain` (list the assumption that would need to hold). List any "
              "transitive properties the recommendation assumes about code it does not modify in "
              "`unverified_assumptions`. With no numbered findings, return an empty `verdicts` array.")
    asked = {item.id for item in items}
    entries = await _ask(backend, repo, recipe_prompt(prompt, recipe), _Recommendations, Recommendation)
    return [entry for entry in entries if entry.issue_id in asked]


def _fix_verify_prompt(repo: Path, items: list[FixItem], patch: str, pass_number: int) -> str:
    return (f"You are the post-fix verifier. Audit the complete retained result and return EXACTLY one verdict per "
            f"finding. This is a READ-ONLY pass.\n\nVerification pass {pass_number}.\n\n"
            f"{CWD_GROUNDING_INSTRUCTION.format(cwd=repo)}\nAudit this complete current retained patch:\n\n"
            f"<changed-hunks>\n{patch if patch.strip() else '(no hunks provided)'}\n</changed-hunks>\n\n"
            f"Audit all canonical findings (each `issue_id` MUST match the finding's leading number):\n\n"
            f"{_report(items)}\nVerdicts: `resolved` (the defect is gone), `unresolved` (still present), "
            "`wrong_target` (it lives in a file the finding did not name; set `path`), `regressed` (the retained "
            "result contains a NEW instance; set `path`). Only those two carry `path`. An omitted finding is "
            f"`unresolved`.\n\n{_READ_ONLY} Inspect the retained patch's files; do not roam the tree.\n"
            "If `regressed` relies on a deterministic check failure, set check_kind to its category "
            f"({', '.join(get_args(CheckKind.__value__))}) and check_command to the repository-declared command, "
            "each null otherwise. Set check_only true only when the verdict rests solely on that check.\n")


async def verify_fixes(backend: Backend, repo: Path, items: list[FixItem], *, patch: str,
                       pass_number: int, recipe: TestRecipe) -> list[FixVerdict]:
    """One verdict per item, in order; a missing verdict is ``unresolved`` and check claims are substantiated."""
    if not items:
        return []
    prompt = recipe_prompt(_fix_verify_prompt(repo, items, patch, pass_number), recipe)
    claims = {claim.issue_id: claim for claim in await _ask(backend, repo, prompt, _Claims, Claim)}
    results: dict[tuple[str, ...], CheckResult] = {}
    return [FixVerdict(verdict="unresolved", issue_id=item.id, reason="no verifier verdict")
            if (claim := claims.get(item.id)) is None else await _substantiate(repo, claim, recipe, results)
            for item in items]


def _make_target(repo: Path, target: str) -> tuple[str, ...] | None:
    """``make <target>`` for a conventional validation target declared in the makefile make itself reads."""
    name = next((name for name in ("GNUmakefile", "makefile", "Makefile") if (repo / name).is_file()), None)
    declared = (target in _MAKE_TARGETS and name is not None and path_is_confined(repo, name)
                and re.search(rf"(?m)^{re.escape(target)}\s*:(?![=])", (repo / name).read_text()) is not None)
    return ("make", target) if declared else None


def _named(repo: Path, command: str, canonical: tuple[str, ...] | None) -> tuple[str, ...]:
    """A claim's check_command, admitted only as the canonical suite or a declared make target."""
    try:
        argv = tuple(shlex.split(command))
    except ValueError as exc:
        raise CheckClaimUnavailable("Deterministic check unavailable: malformed check_command") from exc
    if argv != canonical and (len(argv) != 2 or argv[0] != "make" or _make_target(repo, argv[1]) is None):
        raise CheckClaimUnavailable(f"Deterministic check unavailable: not repository-declared: {argv}")
    return argv


def _of_kind(repo: Path, kind: CheckKind, canonical: tuple[str, ...] | None) -> tuple[str, ...]:
    if (argv := _make_target(repo, kind) or (canonical if kind == "test" else None)) is None:
        raise CheckClaimUnavailable(f"Deterministic {kind} check unavailable: none declared")
    return argv


def _checks(repo: Path, claim: Claim, recipe: TestRecipe) -> list[tuple[str, ...]]:
    """The repository-declared commands a regression claim names; the canonical suite when only check_only."""
    canonical = recipe.command.argv if isinstance(recipe.command, ResolvedCommand) else None
    command = (claim.check_command or "").strip()
    commands = [_named(repo, command, canonical)] if command else []
    if claim.check_kind is not None:
        commands.append(_of_kind(repo, claim.check_kind, canonical))
    if not commands and claim.check_only:
        if canonical is None:
            raise CheckClaimUnavailable("Deterministic check unavailable: no repository-declared command")
        commands.append(canonical)
    return list(dict.fromkeys(commands))


def _source_key(repo: Path) -> tuple[str, str, ws.IndexSnapshot]:
    """HEAD, the full source tree (tracked modes, untracked, ignored owner files) and the index."""
    tracked = ws.snapshot_worktree_paths(repo, GitRepo(repo).ls_files(), allow_leaf_symlink=True)
    states = (*tracked, *ws.snapshot_untracked_paths(repo, include_runtime_artifacts=False).values(),
              *ws.snapshot_ignored_owner_paths(repo).values())
    return GitRepo(repo).head_sha(), ws.tree_key(states), ws.snapshot_index(repo)


async def _run_check(repo: Path, argv: tuple[str, ...]) -> CheckResult:
    """Run one declared check, refusing incomplete evidence or a check that mutated the source tree."""
    try:
        before = _source_key(repo)
        result = await run_command(argv, cwd=repo, wall_s=_CHECK_WALL_S)
        mutated = _source_key(repo) != before
    except (OSError, GitError) as exc:
        raise CheckClaimUnavailable(f"Deterministic check unavailable: {shlex.join(argv)}: {exc}") from exc
    if mutated or result.timed_out or result.truncated:
        raise CheckClaimUnavailable(f"Deterministic check unavailable: {shlex.join(argv)} mutated the source "
                                    "tree or produced incomplete evidence")
    return CheckResult(command=argv, passed=result.passed, exit_status=result.exit_status, output=result.output)


async def _substantiate(repo: Path, claim: Claim, recipe: TestRecipe,
                        results: dict[tuple[str, ...], CheckResult]) -> FixVerdict:
    """Type the claim; a check-only regression that every named check refutes becomes ``unresolved``."""
    commands = _checks(repo, claim, recipe) if claim.verdict == "regressed" else []
    for argv in commands:
        results[argv] = results.get(argv) or await _run_check(repo, argv)
    checks = tuple(results[argv] for argv in commands)
    if checks and claim.check_only and all(check.passed for check in checks):
        named = ", ".join(shlex.join(argv) for argv in commands)
        return FixVerdict(verdict="unresolved", issue_id=claim.issue_id, checks=checks,
                          reason=f"Unsupported regression claim: {named} passed under repository configuration. "
                                 f"Original finding remains unconfirmed. Verifier claim: {claim.reason}")
    retargeted = claim.verdict in ("wrong_target", "regressed")
    return FixVerdict(verdict=claim.verdict, issue_id=claim.issue_id, reason=claim.reason, checks=checks,
                      path=(claim.path or "").strip() or None if retargeted else None)


async def verify_tree(run: FixRun, tree: RetainedTree, pass_number: int) -> dict[str, FixVerdict]:
    """Verify every finding against the retained tree, record the verdicts, and return the previous ones."""
    assert run.recipe is not None
    async with phase_scope(DaydreamPhase.VERIFY):
        verdicts = await verify_fixes(run.session.backend_for("verify"), run.session.work.repo, run.findings,
                                      patch=tree.patch.decode("utf-8", errors="replace"), pass_number=pass_number,
                                      recipe=run.recipe)
    previous, policy = run.record.outcomes, run.cycle.footprint.policy_revision
    run.record.outcomes = {item.item_uid: verdict if verdict.actionable else verdict.model_copy(
        update={"path": run.cycle.targets.get(item.item_uid)}) for item, verdict in zip(run.findings, verdicts,
                                                                                         strict=True)}
    run.cycle.verified_tree = (tree.tree_key, policy)
    run.record_outcomes(tree.tree_key)
    run.audit(tree.tree_key)
    return previous
