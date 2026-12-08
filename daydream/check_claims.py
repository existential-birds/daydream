"""Executable evidence for deterministic post-fix regression claims.

Model prose cannot establish that a repository gate fails, and it never selects
a check: the verifier's typed ``check_command``/``check_kind``/``check_only``
fields do. Only an exact published test recipe or a declared Makefile
validation target may be run; model-provided shell text is never executed.
"""

from __future__ import annotations

import re
import shlex
from pathlib import Path
from typing import Any

from daydream.git.models import GitError
from daydream.git.repo import GitRepo
from daydream.git.worktree_state import (
    snapshot_ignored_owner_paths,
    snapshot_index,
    snapshot_untracked_paths,
    snapshot_worktree_paths,
    tree_key,
)
from daydream.repository_paths import path_is_confined
from daydream.test_execution import TestRecipe, run_test_command

_VALIDATION_TARGETS = frozenset({"lint", "check", "test", "typecheck", "build", "validate", "verify"})
type _Command = tuple[tuple[str, ...], Path]


class CheckClaimUnavailable(RuntimeError):
    """A deterministic regression claim could not obtain complete host evidence."""


def _declared_make_target(repo: Path, target: str) -> bool:
    """Admit only conventional validation targets declared by this repository."""
    if target not in _VALIDATION_TARGETS:
        return False
    for name in ("GNUmakefile", "makefile", "Makefile"):
        path = repo / name
        if not path.is_file():
            continue
        if not path_is_confined(repo, name):
            return False
        # Make uses the first existing makefile; do not authorize a target from
        # a lower-priority file that make would never read.
        return bool(re.search(rf"(?m)^{re.escape(target)}\s*:(?![=])", path.read_text()))
    return False


def _requested_command(repo: Path, requested: str, canonical: _Command | None) -> _Command:
    """Admit a verifier-named command only when it equals a repository-declared one."""
    try:
        argv = tuple(shlex.split(requested))
    except ValueError as exc:
        raise CheckClaimUnavailable("Deterministic check unavailable: malformed check_command") from exc
    if canonical is not None and argv == canonical[0]:
        return canonical
    if len(argv) == 2 and argv[0] == "make" and _declared_make_target(repo, argv[1]):
        return argv, repo
    raise CheckClaimUnavailable(f"Deterministic check unavailable: command is not repository-declared: {requested}")


def _kind_command(repo: Path, kind: str, canonical: _Command | None) -> _Command:
    """Resolve a typed ``check_kind`` to the repository's own command for that category.

    A kind names a declared validation make target; ``test`` alone may fall back to the
    canonical test recipe. A kind is never shell text.
    """
    if _declared_make_target(repo, kind):
        return ("make", kind), repo
    if kind == "test" and canonical is not None:
        return canonical
    raise CheckClaimUnavailable(f"Deterministic {kind} check unavailable: no repository-declared command")


def _commands_for_claim(repo: Path, entry: dict[str, Any], recipe: TestRecipe | None) -> list[_Command]:
    """Select host-resolved checks from the typed claim fields; prose never selects one."""
    requested, kind = entry.get("check_command"), entry.get("check_kind")
    has_request = isinstance(requested, str) and bool(requested.strip())
    if not has_request and not isinstance(kind, str) and entry.get("check_only") is not True:
        return []
    package_cwd = repo / recipe.package.cwd_relative if recipe is not None else repo
    if not path_is_confined(repo, str(package_cwd), directory_scope=True, allow_absolute=True):
        raise CheckClaimUnavailable("Deterministic check unavailable: package working directory escapes repository")
    argv = recipe.command.value if recipe is not None else None
    canonical = (argv, package_cwd) if isinstance(argv, tuple) else None
    commands = [_requested_command(repo, str(requested), canonical)] if has_request else []
    if isinstance(kind, str):
        commands.append(_kind_command(repo, kind, canonical))
    if commands:
        return list(dict.fromkeys(commands))
    if canonical is not None:
        return [canonical]
    raise CheckClaimUnavailable("Deterministic check unavailable: no repository-declared validation command")


def _source_tree_key(repo: Path) -> str:
    """Include clean tracked modes and user symlinks as well as Git deltas."""
    tracked = snapshot_worktree_paths(repo, GitRepo(repo).ls_files(), allow_leaf_symlink=True)
    untracked = snapshot_untracked_paths(repo, include_runtime_artifacts=False)
    ignored = snapshot_ignored_owner_paths(repo)
    return tree_key((*tracked, *untracked.values(), *ignored.values()))


async def _run_check(repo: Path, command: _Command, wall_budget_s: float) -> dict[str, Any]:
    """Run one host-resolved check, refusing incomplete evidence or a mutated source tree."""
    argv, cwd = command
    try:
        head, index, before_key = GitRepo(repo).head_sha(), snapshot_index(repo), _source_tree_key(repo)
        result = await run_test_command(list(argv), cwd=cwd, wall_budget_s=wall_budget_s)
        if (GitRepo(repo).head_sha() != head or snapshot_index(repo) != index
                or _source_tree_key(repo) != before_key):
            raise CheckClaimUnavailable(
                f"Deterministic check unavailable: {shlex.join(argv)} mutated the source tree or index"
            )
    except (OSError, GitError) as exc:
        raise CheckClaimUnavailable(f"Deterministic check unavailable: {shlex.join(argv)}: {exc}") from exc
    if result.incomplete:
        raise CheckClaimUnavailable(
            f"Deterministic check unavailable: {shlex.join(argv)} produced incomplete evidence "
            f"(timed_out={result.timed_out}, output_truncated={result.output_truncated})"
        )
    return {
        "command": list(argv), "cwd_relative": cwd.relative_to(repo).as_posix(),
        "status": "passed" if result.passed else "failed",
        "exit_status": result.exit_status, "output": result.merged_output,
    }


def _record_evidence(entry: dict[str, Any], commands: list[_Command], checks: list[dict[str, Any]]) -> None:
    """Attach evidence; a check-only claim refuted by green checks becomes unresolved."""
    failed = next((check for check in checks if check["status"] == "failed"), None)
    entry["check_evidence"] = {**(failed or checks[0]), "checks": checks}
    if failed is not None:
        return
    if not isinstance(entry.get("check_only"), bool):
        raise CheckClaimUnavailable(
            "Unsupported deterministic regression claim: repository checks passed, but sole-check/semantic "
            "classification is unavailable (missing check_only)"
        )
    if entry["check_only"]:
        entry["verdict"] = "unresolved"
        entry.pop("path", None)
        entry["reason"] = (
            f"Unsupported regression claim: {', '.join(shlex.join(cmd) for cmd, _ in commands)} "
            "passed under repository configuration. "
            f"Original finding remains unconfirmed. Verifier claim: {entry.get('reason') or ''}"
        )


async def substantiate_check_claims(
    repo: Path,
    verdicts: list[dict[str, Any]],
    *,
    recipe: TestRecipe | None,
    wall_budget_s: float = 60.0,
) -> list[dict[str, Any]]:
    """Confirm check-based regressions; refuted claims remain honestly unresolved.

    Semantic regressions retain their blocking verdict. Unavailable commands,
    timeouts, and incomplete output raise a verification failure rather than
    masquerading as either a confirmed regression or a clean check.
    """
    results: dict[_Command, dict[str, Any]] = {}
    output: list[dict[str, Any]] = []
    for original in verdicts:
        entry = dict(original)
        output.append(entry)
        commands = _commands_for_claim(repo, entry, recipe) if entry.get("verdict") == "regressed" else []
        if not commands:
            continue
        for command in commands:
            if command not in results:
                results[command] = await _run_check(repo, command, wall_budget_s)
        _record_evidence(entry, commands, [dict(results[command]) for command in commands])
    return output
