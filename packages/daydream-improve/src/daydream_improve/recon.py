"""Reconnaissance: services, stacks, planned audit coverage, and host-verified repository commands.

A repository command reaches a plan only after the host re-reads its evidence: a model may claim
only ``literal-command`` evidence whose slice contains the exact command, and Make targets and
package scripts are host-derived declarations.
"""

from __future__ import annotations

import json
import re
import shlex
from collections import Counter
from dataclasses import replace
from typing import TYPE_CHECKING, Any

from pydantic import ValidationError

from daydream.agent import console, run_agent
from daydream.config import DEFAULT_WALL_BUDGET_S
from daydream.diff_parser import changed_files, iter_diff_blocks
from daydream.evidence.lifecycle import phase_scope
from daydream.evidence.models import DaydreamPhase, HostEvent
from daydream.evidence.recorder import get_current_recorder
from daydream.git.repo import GitRepo
from daydream.output_schema import strict_model_schema
from daydream.redaction import redact_value
from daydream.repository_paths import (
    canonicalize_directory_scope,
    canonicalize_working_directory,
    path_is_confined,
    valid_repository_file_path,
)
from daydream.review_budget import BudgetLedger
from daydream.run_session import Stop
from daydream.ui import print_error, print_warning
from daydream_improve.coverage import Coverage, Partition, PartitionGroup, build_partitions, group_partitions
from daydream_improve.detection import GENERIC_STACK, StackAssignment, detect_stacks
from daydream_improve.models import AuthoredCommand, Discovery, ReconCommand
from daydream_improve.prompts import build_recon_prompt
from daydream_improve.services import Service, enumerate_services, filter_scope

if TYPE_CHECKING:
    from collections.abc import Iterable, Iterator
    from pathlib import Path

    from daydream_improve.state import ImproveState

PARTITION_MAX_FILES = 400


def _plan_coverage(state: ImproveState, files: list[str], services: list[Service],
                   stacks: list[StackAssignment]) -> Coverage:
    stack_of = {path: stack.stack_name for stack in stacks for path in stack.files}
    if state.focus == "branch" or state.effort == "quick":
        whole = Partition("branch" if state.focus == "branch" else "repository", ".", None, tuple(sorted(files)))
        counts = Counter(stack_of.get(path, GENERIC_STACK) for path in files)
        dominant = min(sorted(counts), key=lambda stack: -counts[stack]) if counts else GENERIC_STACK
        return Coverage((whole,), (PartitionGroup("group-01", dominant, (whole,)),))
    config = state.session.repo.improve
    limit = config.partition_max_files or PARTITION_MAX_FILES
    partitions = build_partitions(files, services, limit=limit)
    groups, omitted = group_partitions(partitions, stack_of, limit=limit,
                                       max_groups=config.max_partition_groups or state.tier.max_partition_groups)
    return Coverage(tuple(partitions), tuple(groups), tuple(omitted))


_ARROW = re.compile(r"[←-⇿⟰-⟿⤀-⥿]|->|=>")
_NARRATIVE = re.compile(r"(?i)^(?:run|execute|use|command|build|test|lint|ci|continuous integration|"
                        r"pre-?push hook)\b[^;&|]*:\s+\S")


def has_shell_composition(literal: str) -> bool:
    """Substitution, redirection, pipes, lists or grouping: never a single literal command."""
    if re.search(r"\$\(|`|[<>]\(", literal):
        return True
    try:
        lexer = shlex.shlex(literal, posix=True, punctuation_chars="()|&;<>")
        lexer.whitespace_split, lexer.commenters = True, ""
        return any(re.fullmatch(r"[|&;<>()]+", token) for token in lexer)
    except ValueError:
        return True


def malformed_command(literal: str, *, suffix: bool = False) -> bool:
    """Prose, placeholders, labels or shell composition instead of one executable invocation.

    An appended argument ``suffix`` may start with an option but never contains a ``${`` expansion.
    """
    try:
        argv = shlex.split(literal)
    except ValueError:
        return True
    return (not argv or literal != literal.strip() or any(ord(char) < 32 or ord(char) == 127 for char in literal)
            or has_shell_composition(literal) or any(token.casefold() in {"...", "todo", "tbd", "${todo}"}
                                                     for token in argv)
            or ("${" in literal if suffix else bool(_ARROW.search(literal) or _NARRATIVE.search(literal))
                or argv[0].startswith(("-", "$", "#")) or ":" in argv[0]))


_RECON_CODES = {"id": "RECON_COMMAND_ID_INVALID", "command": "RECON_MALFORMED_COMMAND",
                "working_directory": "RECON_WORKING_DIRECTORY_INVALID", "applicability": "RECON_APPLICABILITY_INVALID",
                "evidence": "RECON_EVIDENCE_INVALID"}


def _command_rejection(command: ReconCommand, repo: Path, ids: Counter[str]) -> tuple[str, str] | None:
    """Host gates for one schema-valid command: the literal, its unique id, confined paths, and evidence."""
    if malformed_command(command.command):
        return "RECON_MALFORMED_COMMAND", "/command"
    if ids[command.id] > 1:
        return "RECON_COMMAND_ID_INVALID", "/id"
    directory = command.working_directory
    if not path_is_confined(repo, directory, allow_absolute=True) or not (repo / directory).is_dir():
        return "RECON_WORKING_DIRECTORY_INVALID", "/working_directory"
    return _scope_rejection(command, repo) or _evidence_rejection(command, repo)


def _scope_rejection(command: ReconCommand, repo: Path) -> tuple[str, str] | None:
    scope = command.applicability.scope
    paths = scope.paths if scope.kind == "in-scope-paths" else []
    for index, path in enumerate(paths):
        if not path_is_confined(repo, path, directory_scope=True) or not (repo / path.rstrip("/")).exists():
            return "RECON_APPLICABILITY_INVALID", f"/applicability/scope/paths/{index}"
    if len({canonicalize_directory_scope(path) for path in paths}) != len(paths):
        return "RECON_APPLICABILITY_INVALID", "/applicability/scope/paths"
    return None


def _evidence_rejection(command: ReconCommand, repo: Path) -> tuple[str, str] | None:
    """The host re-reads the cited slice; a literal citation must contain the exact command."""
    evidence = command.evidence
    source = read_source(repo, evidence.source_path)
    if source is None:
        return "RECON_EVIDENCE_INVALID", "/evidence"
    lines = source.splitlines()[evidence.line_anchor.start_line - 1:evidence.line_anchor.end_line]
    if evidence.line_anchor.end_line > len(source.splitlines()) or not lines or (
            evidence.kind == "literal-command" and command.command not in "\n".join(lines)):
        return "RECON_EVIDENCE_MISMATCH", "/evidence"
    return None


def _parse_command(item: object, *, host: bool) -> ReconCommand:
    """Schema-validate one record; a non-string excerpt is only a hint, so it is cleared rather than refused."""
    evidence = item.get("evidence") if isinstance(item, dict) else None
    if isinstance(item, dict) and isinstance(evidence, dict) and not isinstance(evidence.get("verbatim_excerpt"), str):
        item = {**item, "evidence": {**evidence, "verbatim_excerpt": None}}
    return ReconCommand.model_validate((ReconCommand if host else AuthoredCommand).model_validate(item).model_dump())


def _canonical(command: ReconCommand, repo: Path) -> ReconCommand:
    """Store the host-read excerpt and canonical scope paths."""
    anchor = command.evidence.line_anchor
    excerpt = "\n".join((read_source(repo, command.evidence.source_path) or "").splitlines()[
        anchor.start_line - 1:anchor.end_line])
    scope = command.applicability.scope
    canonical = scope.model_copy(update={"paths": [canonicalize_directory_scope(path) for path in scope.paths]}) \
        if scope.kind == "in-scope-paths" else scope
    return command.model_copy(update={
        "evidence": command.evidence.model_copy(update={"verbatim_excerpt": excerpt}),
        "applicability": command.applicability.model_copy(update={"scope": canonical})})


def validate_commands(raw: object, repo: Path, *, host: bool = False) -> tuple[list[ReconCommand], list[str]]:
    """Validate each record independently; rejections are ``CODE@/pointer`` without model prose."""
    prefix = "/host_commands" if host else "/commands"
    if not isinstance(raw, list):
        return [], [f"RECON_COMMANDS_INVALID@{prefix}"]
    ids = Counter(identity for item in raw if isinstance(item, dict) and isinstance(identity := item.get("id"), str))
    accepted, rejected = [], []
    for index, item in enumerate(raw):
        try:
            parsed = _parse_command(item, host=host)
        except ValidationError as exc:
            field = next(iter(exc.errors()[0]["loc"]), "")
            rejected.append(f"{_RECON_CODES.get(str(field), 'RECON_COMMANDS_INVALID')}@{prefix}/{index}")
            continue
        rejection = _command_rejection(parsed, repo, ids)
        if rejection is None:
            accepted.append(_canonical(parsed, repo))
        else:
            rejected.append(f"{rejection[0]}@{prefix}/{index}{rejection[1]}")
    return accepted, rejected


def read_source(repo: Path, path: str) -> str | None:
    """A confined repository file's text, or ``None`` when it is unsafe or unreadable."""
    if not valid_repository_file_path(path) or not path_is_confined(repo, path):
        return None
    try:
        return (repo / path).read_text(encoding="utf-8", errors="replace")
    except (OSError, ValueError):
        return None


_VERIFY = {"build", "check", "ci", "compile", "lint", "test", "tests", "typecheck", "validate", "validation", "verify",
           "verification"}
_MUTATE = {"bootstrap", "clean", "deploy", "fix", "format", "generate", "generation", "hook", "hooks", "init",
           "install", "migrate", "postinstall", "postpublish", "preinstall", "prepare", "publish", "release",
           "report", "seed", "setup", "update", "upgrade", "write"}


def _gate_name(name: str) -> bool:
    """Declarations hide their effects, so only verification-named, non-mutating names qualify."""
    words = set(re.split(r"[^a-z0-9]+", name.lower())) - {""}
    return bool(words & _VERIFY) and not words & _MUTATE


def _declaration(directory: str, source: str, line: int, excerpt: str, command: str, label: str) -> dict[str, Any]:
    scope = {"kind": "whole-repository"} if directory == "." else {"kind": "in-scope-paths", "paths": [directory]}
    return {"id": re.sub(r"[^a-z0-9]+", "-", command.casefold()).strip("-"), "purpose": f"Run the {label}",
            "command": command, "working_directory": directory,
            "expected_success": {"exit_code": 0, "observable_result": f"exit 0 and the {label} completes"},
            "applicability": {"scope": scope, "preconditions": [],
                              "rationale": f"The host read this command declaration from {source}."},
            "evidence": {"kind": "host-derived", "source_path": source,
                         "line_anchor": {"start_line": line, "end_line": line}, "verbatim_excerpt": excerpt}}


_MAKE_TARGETS = re.compile(r"^([A-Za-z0-9][\w.-]*(?:[ \t]+[A-Za-z0-9][\w.-]*)*)[ \t]*::?(?!=)")
_LOCKFILES = {"pnpm-lock.yaml": "pnpm", "yarn.lock": "yarn", "bun.lock": "bun", "bun.lockb": "bun"}


def _make_targets(repo: Path, directory: str, relative: str) -> Iterator[dict[str, Any]]:
    source = f"{relative}Makefile"
    for number, line in enumerate((read_source(repo, source) or "").splitlines(), start=1):
        match = _MAKE_TARGETS.match(line)
        for target in dict.fromkeys(match.group(1).split() if match else ()):
            if _gate_name(target):
                yield _declaration(directory, source, number, line, f"make {target}", f"Make target {target}")


def _package_scripts(repo: Path, directory: str, relative: str) -> Iterator[dict[str, Any]]:
    source = f"{relative}package.json"
    text = read_source(repo, source) or "{}"
    try:
        scripts = json.loads(text).get("scripts")
    except (json.JSONDecodeError, AttributeError):
        return
    lines = text.splitlines()
    manager = next((tool for name, tool in _LOCKFILES.items() if (repo / relative / name).is_file()), "npm")
    runner = f"{manager} run" if manager in {"npm", "bun"} else manager
    for script in scripts if isinstance(scripts, dict) else {}:
        if _gate_name(script):
            number = next((i for i, line in enumerate(lines, start=1) if f'"{script}"' in line), 1)
            yield _declaration(directory, source, number, lines[number - 1], f"{runner} {script}",
                               f"{script} package script")


def enumerate_commands(repo: Path, directories: Iterable[str], reserved: set[str]) -> list[dict[str, Any]]:
    """Verification-named Make targets and package.json scripts, in directory and source order."""
    records: list[dict[str, Any]] = []
    for directory in directories:
        relative = "" if directory == "." else f"{directory}/"
        records.extend(_make_targets(repo, directory, relative))
        records.extend(_package_scripts(repo, directory, relative))
    for record in records:
        base, suffix = record["id"], 2
        while record["id"] in reserved:
            record["id"], suffix = f"{base}-{suffix}", suffix + 1
        reserved.add(record["id"])
    return records


def _scoped_services(state: ImproveState, services: list[Service]) -> list[Service] | None:
    """Apply ``--scope``; an invalid scope reports and returns ``None``."""
    if not state.scope or state.description is not None:
        return services
    try:
        return filter_scope(services, state.scope, state.session.repo.improve.service_groups)
    except ValueError as exc:
        print_error(console, "Invalid Improve Scope", str(exc))
        return None


def _branch_diff(state: ImproveState, services: list[Service]) -> str:
    """The pinned merge-base diff, restricted to scoped services so prompts cannot expose others."""
    audit, work = state.session.audit_workspace, state.session.work
    if audit is None or audit.branch_base_sha is None or work.head_sha is None:
        raise RuntimeError("branch-focus improve has no pinned audit diff base")
    diff = GitRepo(state.audit_repo).branch_diff(audit.branch_base_sha, work.head_sha)
    if not state.scope:
        return diff
    return "".join(block for path, block in iter_diff_blocks(diff) if any(s.contains(path) for s in services))


async def _discover(state: ImproveState, tracked: list[str]) -> None:
    """The one combined survey turn, then host validation of its commands plus host-enumerated ones."""
    repo = state.audit_repo
    roots = sorted({root for group in state.recon.groups for root in group.roots if root != "."})
    async with phase_scope(DaydreamPhase.RECON, stage="combined"):
        output = (await run_agent(
            state.session.backend_for("recon"), repo,
            build_recon_prompt(repo, [f"{s.name}: {s.root.as_posix()}" for s in state.recon.services], roots, tracked),
            phase=DaydreamPhase.RECON, output_schema=strict_model_schema(Discovery), read_only=True,
            persist_session=False, validate_structured_output=False,
            budget=BudgetLedger("recon", wall_s=DEFAULT_WALL_BUDGET_S, limit=50))).output
    facts = redact_value(output) if isinstance(output, dict) else {}
    commands, errors = validate_commands(facts.get("commands") if facts else None, repo)
    candidates = len(facts["commands"]) if isinstance(facts.get("commands"), list) else 0
    directories = [".", *sorted({part.root for group in state.recon.groups for part in group.partitions} - {"."}
                                | {s.root.as_posix() for s in state.recon.services} - {"."})]
    try:
        cited = {(c.command, canonicalize_working_directory(repo, c.working_directory)) for c in commands}
        host = [record for record in enumerate_commands(repo, directories, {c.id for c in commands})
                if (record["command"], record["working_directory"]) not in cited]
    except Exception as exc:  # noqa: BLE001 - enumeration failure keeps the model's commands
        print_warning(console, f"Host command enumeration failed; continuing with model commands. "
                               f"{type(exc).__name__}: {exc}")
        host, errors = [], [*errors, "HOST_COMMAND_ENUMERATION_FAILED@/host_commands"]
    host_commands, host_errors = validate_commands(host, repo, host=True)
    state.recon.commands, errors = [*commands, *host_commands], [*errors, *host_errors]
    state.recon.facts = {key: value for key in ("languages", "conventions", "intent_docs", "guidelines")
                   if isinstance(value := facts.get(key), list) and all(isinstance(item, str) for item in value)}
    _record_commands(state, candidates + len(host), errors)


def _record_commands(state: ImproveState, candidates: int, errors: list[str]) -> None:
    reasons = Counter(error.partition("@")[0] for error in errors)
    rejections = [{"code": code, "pointer": pointer} for code, _, pointer in (e.partition("@") for e in errors)]
    state.write("recon.json", {"artifact_type": "daydream.improve-recon", **state.recon.facts,
                               "commands": [command.model_dump() for command in state.recon.commands],
                               "command_rejections": rejections}, phase=DaydreamPhase.RECON)
    if (recorder := get_current_recorder()) is not None:
        recorder.emit_phase_event(HostEvent(phase=DaydreamPhase.RECON, event="command_validation", metadata={"counts": {
            "total_candidates": candidates, "accepted": len(state.recon.commands),
            "rejected": candidates - len(state.recon.commands)}, "reasons": dict(sorted(reasons.items()))}))
    if not state.recon.commands:
        summary = ", ".join(f"{code}: {count}" for code, count in sorted(reasons.items())) or "none returned"
        print_warning(console, f"No repository command survived validation ({candidates} candidates; {summary}). "
                               "Audit and planning continue without executable verification commands; see "
                               "`command_rejections` in .daydream/improve/recon.json.")


def _plan_audit(state: ImproveState, files: list[str], services: list[Service]) -> None:
    """Detect stacks (restricted to the service scope), then plan and record audit coverage."""
    recon = state.recon
    recon.stacks = detect_stacks(files, target_dir=state.audit_repo)
    if state.scope:
        recon.stacks = [StackAssignment(stack.stack_name, kept, stack.is_docs_only) for stack in recon.stacks
                        if (kept := [path for path in stack.files if any(s.contains(path) for s in services)])]
        files = sorted({path for stack in recon.stacks for path in stack.files})
    recon.coverage = _plan_coverage(state, files, services, recon.stacks)
    recon.groups = list(recon.coverage.groups)
    state.write("coverage.json", recon.coverage.ledger(), phase=DaydreamPhase.RECON)


def _tracked(state: ImproveState, *, required: bool) -> list[str]:
    """Tracked snapshot files; a branch or description run continues without them."""
    try:
        return GitRepo(state.audit_repo).ls_files()
    except Exception:
        if required:
            raise
        return []


async def step_recon(state: ImproveState) -> Stop | None:
    """Enumerate services and stacks, plan audit coverage, and survey conventions and commands."""
    work, branch, recon = state.session.work, state.focus == "branch", state.recon
    if branch and work.head_branch is not None and work.head_branch == work.base_branch:
        print_error(console, "Branch Focus Requires a Feature Branch",
                    f"cwd is on the base branch {work.base_branch!r} -- there are no branch changes to audit.")
        return Stop(1)
    describing = state.description is not None
    recon.all_services = [] if describing else enumerate_services(state.audit_repo,
                                                                  state.session.repo.improve.service_roots)
    services = _scoped_services(state, recon.all_services)
    if services is None:
        return Stop(1)
    branch_files: list[str] = []
    if branch:
        recon.branch_diff = _branch_diff(state, services)
        branch_files = changed_files(recon.branch_diff)
        services = [s for s in services if any(s.contains(path) for path in branch_files)] or services
        state.tier = replace(state.tier, categories=None)
    recon.services = services
    tracked = _tracked(state, required=not (branch or describing))
    if not describing:
        _plan_audit(state, branch_files if branch else tracked, services)
    await _discover(state, tracked)
    return None
