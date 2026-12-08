"""Read-only verifier turns and the host checks that substantiate deterministic regression claims.

Recommendation verdicts are advisory. Post-fix verdicts route the fix rounds and gate the
commit; a ``regressed`` verdict that names a check is confirmed or refuted by running only
a repository-declared command, never model shell text.
"""

from __future__ import annotations

import json
import re
import shlex
from typing import TYPE_CHECKING, Any, Literal, get_args

from pydantic import BaseModel, ValidationError

from daydream import agent, config
from daydream.evidence.models import DaydreamPhase
from daydream.fix.models import FixResolved, FixRetargeted, FixUnresolved, FixVerdict, ResolvedCommand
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
    from daydream.fix.models import TestRecipe

type CheckKind = Literal["lint", "typecheck", "test", "build", "check"]
_MAKE_TARGETS = frozenset({"lint", "check", "test", "typecheck", "build", "validate", "verify"})
_CHECK_WALL_S = 60.0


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


class CheckClaimUnavailable(RuntimeError):
    """A deterministic regression claim could not obtain complete host evidence."""


_READ_ONLY = ("Read-only contract (MANDATORY): use Read, Grep, Glob, and Bash restricted to non-mutating commands "
              f"({render_bash_allowlist()}). Do NOT write, edit, move files, or run any state-changing git command.")


def _report(items: list[dict[str, Any]]) -> str:
    lines = [f"{i['id']}. [{i['file'] if i.get('line') is None else f'{i['file']}:{i['line']}'}] {i['description']}"
             for i in items]
    return "# Review\n\n## Issues\n" + "\n".join(lines) + "\n" if items else "# Review\n"


def _entries[M: BaseModel](output: object, model: type[M]) -> list[M]:
    """Validate each returned verdict on its own, dropping malformed entries."""
    if isinstance(output, str):
        try:
            output = json.loads(output)
        except ValueError:
            return []
    raw = output.get("verdicts") if isinstance(output, dict) else None
    entries: list[M] = []
    for entry in raw if isinstance(raw, list) else []:
        try:
            entries.append(model.model_validate(entry))
        except ValidationError:
            continue
    return entries


async def _ask(backend: Backend, repo: Path, prompt: str, wire: type[BaseModel]) -> object:
    outcome = await agent.run_agent(backend, repo, prompt, output_schema=strict_model_schema(wire),
                                    budget=BudgetLedger("verify", wall_s=config.DEFAULT_WALL_BUDGET_S),
                                    phase=DaydreamPhase.VERIFY, read_only=True)
    return outcome.output


async def verify_recommendations(backend: Backend, repo: Path, items: list[dict[str, Any]], *,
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
    asked = {item["id"] for item in items}
    output = await _ask(backend, repo, recipe_prompt(prompt, recipe), _Recommendations)
    return [entry for entry in _entries(output, Recommendation) if entry.issue_id in asked]


def _fix_verify_prompt(repo: Path, items: list[dict[str, Any]], patch: str, pass_number: int) -> str:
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


async def verify_fixes(backend: Backend, repo: Path, items: list[dict[str, Any]], *, patch: str,
                       pass_number: int, recipe: TestRecipe) -> list[FixVerdict]:
    """One verdict per item, in order; a missing verdict is ``unresolved`` and check claims are substantiated."""
    if not items:
        return []
    prompt = recipe_prompt(_fix_verify_prompt(repo, items, patch, pass_number), recipe)
    claims = {claim.issue_id: claim for claim in _entries(await _ask(backend, repo, prompt, _Claims), Claim)}
    verdicts: list[FixVerdict] = []
    results: dict[tuple[str, ...], dict[str, Any]] = {}
    for item in items:
        claim = claims.get(item["id"])
        if claim is None:
            verdicts.append(FixUnresolved(issue_id=item["id"], reason="no verifier verdict"))
        else:
            verdicts.append(await _substantiate(repo, claim, recipe, results))
    return verdicts


def _declared_make_target(repo: Path, target: str) -> bool:
    """Only conventional validation targets in the makefile make itself would read."""
    if target not in _MAKE_TARGETS:
        return False
    name = next((name for name in ("GNUmakefile", "makefile", "Makefile") if (repo / name).is_file()), None)
    return (name is not None and path_is_confined(repo, name)
            and re.search(rf"(?m)^{re.escape(target)}\s*:(?![=])", (repo / name).read_text()) is not None)


def _named(repo: Path, command: str, canonical: tuple[str, ...] | None) -> tuple[str, ...]:
    """A claim's check_command, admitted only as the canonical suite or a declared make target."""
    try:
        argv = tuple(shlex.split(command))
    except ValueError as exc:
        raise CheckClaimUnavailable("Deterministic check unavailable: malformed check_command") from exc
    if argv != canonical and not (len(argv) == 2 and argv[0] == "make" and _declared_make_target(repo, argv[1])):
        raise CheckClaimUnavailable(f"Deterministic check unavailable: not repository-declared: {argv}")
    return argv


def _of_kind(repo: Path, kind: CheckKind, canonical: tuple[str, ...] | None) -> tuple[str, ...]:
    if _declared_make_target(repo, kind):
        return ("make", kind)
    if kind == "test" and canonical is not None:
        return canonical
    raise CheckClaimUnavailable(f"Deterministic {kind} check unavailable: none declared")


def _checks(repo: Path, claim: Claim, recipe: TestRecipe) -> list[tuple[str, ...]]:
    """The repository-declared commands a regression claim names; the canonical suite when only check_only."""
    canonical = recipe.command.argv if isinstance(recipe.command, ResolvedCommand) else None
    commands: list[tuple[str, ...]] = []
    if claim.check_command and claim.check_command.strip():
        commands.append(_named(repo, claim.check_command, canonical))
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


async def _run_check(repo: Path, argv: tuple[str, ...]) -> dict[str, Any]:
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
    return {"command": list(argv), "status": "passed" if result.passed else "failed",
            "exit_status": result.exit_status, "output": result.output}


async def _substantiate(repo: Path, claim: Claim, recipe: TestRecipe,
                        results: dict[tuple[str, ...], dict[str, Any]]) -> FixVerdict:
    """Type the claim; a check-only regression that every named check refutes becomes ``unresolved``."""
    if claim.verdict == "resolved":
        return FixResolved(issue_id=claim.issue_id, reason=claim.reason)
    if claim.verdict == "unresolved":
        return FixUnresolved(issue_id=claim.issue_id, reason=claim.reason)
    path = claim.path.strip() if claim.path and claim.path.strip() else None
    commands = _checks(repo, claim, recipe) if claim.verdict == "regressed" else []
    for argv in commands:
        if argv not in results:
            results[argv] = await _run_check(repo, argv)
    checks = [results[argv] for argv in commands]
    failed = next((check for check in checks if check["status"] == "failed"), None)
    evidence = {**(failed or checks[0]), "checks": checks} if checks else None
    if checks and failed is None and claim.check_only:
        named = ", ".join(shlex.join(argv) for argv in commands)
        return FixUnresolved(issue_id=claim.issue_id, check_evidence=evidence,
                             reason=f"Unsupported regression claim: {named} passed under repository configuration. "
                                    f"Original finding remains unconfirmed. Verifier claim: {claim.reason}")
    return FixRetargeted(verdict=claim.verdict, issue_id=claim.issue_id, reason=claim.reason, path=path,
                         check_evidence=evidence)
