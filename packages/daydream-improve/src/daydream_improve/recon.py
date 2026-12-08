"""Reconnaissance: audit partitions and their coverage ledger, and host-verified repository commands.

Every file has one primary owner group, so agent budgets count only the files it audits. A
repository command reaches a plan only after the host re-reads its evidence: a model may claim
only ``literal-command`` evidence whose slice contains the exact command, and Make targets and
package scripts are host-derived declarations.
"""

from __future__ import annotations

import json
import re
import shlex
from collections import Counter, defaultdict
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, Any

from pydantic import ValidationError

from daydream.agent import console, run_agent
from daydream.config import DEFAULT_WALL_BUDGET_S
from daydream.diff_parser import changed_files, iter_diff_blocks
from daydream.evidence.lifecycle import phase_scope
from daydream.evidence.models import DaydreamPhase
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
from daydream_improve.detection import GENERIC_STACK, StackAssignment, detect_stacks
from daydream_improve.models import AuthoredCommand, Discovery, ReconCommand
from daydream_improve.prompts import build_recon_prompt
from daydream_improve.services import Service, enumerate_services, filter_scope

if TYPE_CHECKING:
    from collections.abc import Iterable, Iterator, Sequence
    from pathlib import Path

    from daydream_improve.state import ImproveState

PARTITION_MAX_FILES = 400


@dataclass(frozen=True)
class Partition:
    """A bounded, disjoint file slice named for its service or directory; root ``.`` is residue."""

    name: str
    root: str
    service: str | None
    files: tuple[str, ...]


@dataclass(frozen=True)
class PartitionGroup:
    """A stack-homogeneous bundle of owned partition slices for one audit agent."""

    name: str
    stack: str
    partitions: tuple[Partition, ...]

    @property
    def primary_files(self) -> tuple[str, ...]:
        return tuple(sorted(path for partition in self.partitions for path in partition.files))

    @property
    def roots(self) -> tuple[str, ...]:
        return tuple(sorted(partition.root for partition in self.partitions))


def _split(root: str, files: Sequence[str], limit: int) -> list[tuple[str, tuple[str, ...]]]:
    """Split one subtree by child directory until each chunk fits; a flat oversized directory stays whole."""
    children: dict[str, list[str]] = defaultdict(list)
    direct: list[str] = []
    for path in sorted(files):
        head, separator, _ = path[len(root) + 1:].partition("/") if root else path.partition("/")
        (children[head] if separator else direct).append(path)
    if len(files) <= limit or not children:
        return [(root, tuple(sorted(files)))]
    chunks = [(root, tuple(direct))] if direct else []
    for child in sorted(children):
        chunks.extend(_split(f"{root}/{child}" if root else child, children[child], limit))
    return chunks


def _owner(path: str, ordered: Sequence[Service]) -> tuple[str, str | None] | None:
    """The deepest service root owning ``path``, else its top directory; ``None`` for root-level residue."""
    for service in ordered:
        root = service.root.as_posix()
        if root == "." or path.startswith(f"{root}/"):
            return root, service.name
    top, separator, _ = path.partition("/")
    return (top, None) if separator else None


def _chunks(base: str, service: str | None, paths: list[str], limit: int) -> Iterator[Partition]:
    """One owner's bounded chunks, named by service and relative subtree, else by directory."""
    for chunk, files in _split(base, paths, limit):
        relative = chunk[len(base):].lstrip("/")
        name = (f"{service}/{relative}" if relative else service) if service else chunk
        yield Partition(name, chunk or ".", service, files)


def build_partitions(files: Sequence[str], services: Sequence[Service], *, limit: int) -> list[Partition]:
    """Cover every file once: the deepest service root owns it, else its top directory, else residue."""
    ordered = sorted(services, key=lambda service: -len(service.root.parts))
    owned: dict[tuple[str, str | None], list[str]] = defaultdict(list)
    residue: list[str] = []
    for path in sorted(set(files)):
        owner = _owner(path, ordered)
        (residue if owner is None else owned[owner]).append(path)
    partitions = [partition for (root, service), paths in sorted(owned.items(), key=lambda item: item[0][0])
                  for partition in _chunks("" if root == "." else root, service, paths, limit)]
    return [*partitions, *([Partition("residue", ".", None, tuple(residue))] if residue else [])]


def group_partitions(partitions: Sequence[Partition], stack_of: dict[str, str], *, limit: int,
                     max_groups: int | None) -> tuple[list[PartitionGroup], list[tuple[Partition, str]]]:
    """Pack stack slices first-fit in sibling order; past ``max_groups`` the smallest bins are omitted."""
    slices: dict[str, list[Partition]] = defaultdict(list)
    for partition in partitions:
        by_stack: dict[str, list[str]] = defaultdict(list)
        for path in partition.files:
            by_stack[stack_of.get(path, GENERIC_STACK)].append(path)
        for stack, paths in by_stack.items():
            slices[stack].append(replace(partition, files=tuple(paths)))
    bins: list[tuple[str, list[Partition]]] = []
    for stack in sorted(slices):
        stack_bins: list[list[Partition]] = []
        for part in sorted(slices[stack], key=lambda item: (item.root.rpartition("/")[0], -len(item.files))):
            target = next((members for members in stack_bins
                           if sum(len(member.files) for member in members) + len(part.files) <= limit), None)
            if target is None:
                stack_bins.append(target := [])
            target.append(part)
        bins.extend((stack, members) for members in stack_bins)
    by_size = sorted(range(len(bins)), key=lambda i: -sum(len(part.files) for part in bins[i][1]))
    keep = set(by_size[:max_groups] if max_groups else by_size)
    groups = [PartitionGroup(f"group-{number:02d}", stack, tuple(sorted(members, key=lambda part: part.name)))
              for number, (stack, members) in enumerate((bins[i] for i in sorted(keep)), start=1)]
    return groups, [(part, bins[i][0]) for i in range(len(bins)) if i not in keep for part in bins[i][1]]


@dataclass(frozen=True)
class Coverage:
    """Owned files per partition, the audit groups, and the slices the group ceiling omitted."""

    partitions: tuple[Partition, ...]
    groups: tuple[PartitionGroup, ...]
    omitted: tuple[tuple[Partition, str], ...] = ()

    def ledger(self, categories: Sequence[str] = (), failures: dict[str, str] | None = None,
               submodules: dict[str, str] | None = None) -> dict[str, Any]:
        """Planned before dispatch; afterwards a group is audited only if every category succeeded."""
        failures = failures or {}
        groups = [self._group_entry(group, categories, failures) for group in self.groups]
        incomplete = [entry for partition in self.partitions
                      if (entry := self._incomplete_entry(partition, groups)) is not None]
        return {"artifact_type": "daydream.improve-coverage", "stage": "audited" if categories else "planned",
                "categories_run": list(categories), "groups": groups, "incomplete": incomplete,
                "failed_assignments": dict(sorted(failures.items())),
                "unavailable_submodule_contents": [{"path": path, "commit": commit} for path, commit
                                                   in sorted((submodules or {}).items())]}

    @staticmethod
    def _group_entry(group: PartitionGroup, categories: Sequence[str], failures: dict[str, str]) -> dict[str, Any]:
        failed = [category for category in categories if f"{category}:{group.name}" in failures]
        status = "planned" if not categories else "failed" if len(failed) == len(categories) else (
            "partial" if failed else "audited")
        return {"name": group.name, "stack": group.stack, "file_count": len(group.primary_files),
                "primary_files": list(group.primary_files), "status": status, "failed_categories": failed,
                "partitions": [part.name for part in group.partitions]}

    def _incomplete_entry(self, partition: Partition, groups: list[dict[str, Any]]) -> dict[str, Any] | None:
        omitted = [stack for part, stack in self.omitted if part.name == partition.name]
        failed = [entry["name"] for entry in groups
                  if entry["failed_categories"] and partition.name in entry["partitions"]]
        if not (omitted or failed):
            return None
        reason = "group-ceiling-and-failed" if omitted and failed else "group-ceiling" if omitted else "group-failed"
        return {"partition": partition.name, "root": partition.root, "file_count": len(partition.files),
                "reason": reason, "omitted_stacks": omitted, "failed_groups": failed}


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
    roots = sorted({root for group in state.groups for root in group.roots if root != "."})
    async with phase_scope(DaydreamPhase.RECON, stage="combined"):
        output = (await run_agent(
            state.session.backend_for("recon"), repo,
            build_recon_prompt(repo, [f"{s.name}: {s.root.as_posix()}" for s in state.services], roots, tracked),
            phase=DaydreamPhase.RECON, output_schema=strict_model_schema(Discovery), read_only=True,
            persist_session=False, validate_structured_output=False,
            budget=BudgetLedger("recon", wall_s=DEFAULT_WALL_BUDGET_S, limit=50))).output
    facts = redact_value(output) if isinstance(output, dict) else {}
    commands, errors = validate_commands(facts.get("commands") if facts else None, repo)
    candidates = len(facts["commands"]) if isinstance(facts.get("commands"), list) else 0
    directories = [".", *sorted({part.root for group in state.groups for part in group.partitions} - {"."}
                                | {s.root.as_posix() for s in state.services} - {"."})]
    try:
        cited = {(c.command, canonicalize_working_directory(repo, c.working_directory)) for c in commands}
        host = [record for record in enumerate_commands(repo, directories, {c.id for c in commands})
                if (record["command"], record["working_directory"]) not in cited]
    except Exception as exc:  # noqa: BLE001 - enumeration failure keeps the model's commands
        print_warning(console, f"Host command enumeration failed; continuing with model commands. "
                               f"{type(exc).__name__}: {exc}")
        host, errors = [], [*errors, "HOST_COMMAND_ENUMERATION_FAILED@/host_commands"]
    host_commands, host_errors = validate_commands(host, repo, host=True)
    state.commands, errors = [*commands, *host_commands], [*errors, *host_errors]
    state.facts = {key: value for key in ("languages", "conventions", "intent_docs", "guidelines")
                   if isinstance(value := facts.get(key), list) and all(isinstance(item, str) for item in value)}
    _record_commands(state, candidates + len(host), errors)


def _record_commands(state: ImproveState, candidates: int, errors: list[str]) -> None:
    reasons = Counter(error.partition("@")[0] for error in errors)
    rejections = [{"code": code, "pointer": pointer} for code, _, pointer in (e.partition("@") for e in errors)]
    state.write("recon.json", {"artifact_type": "daydream.improve-recon", **state.facts,
                               "commands": [command.model_dump() for command in state.commands],
                               "command_rejections": rejections}, phase=DaydreamPhase.RECON)
    if (recorder := get_current_recorder()) is not None:
        recorder.emit_phase_event(DaydreamPhase.RECON, "command_validation", metadata={"counts": {
            "total_candidates": candidates, "accepted": len(state.commands),
            "rejected": candidates - len(state.commands)}, "reasons": dict(sorted(reasons.items()))})
    if not state.commands:
        summary = ", ".join(f"{code}: {count}" for code, count in sorted(reasons.items())) or "none returned"
        print_warning(console, f"No repository command survived validation ({candidates} candidates; {summary}). "
                               "Audit and planning continue without executable verification commands; see "
                               "`command_rejections` in .daydream/improve/recon.json.")


async def step_recon(state: ImproveState) -> Stop | None:
    """Enumerate services and stacks, plan audit coverage, and survey conventions and commands."""
    work, branch = state.session.work, state.focus == "branch"
    if branch and work.head_branch is not None and work.head_branch == work.base_branch:
        print_error(console, "Branch Focus Requires a Feature Branch",
                    f"cwd is on the base branch {work.base_branch!r} -- there are no branch changes to audit.")
        return Stop(1)
    describing = state.description is not None
    state.all_services = [] if describing else enumerate_services(state.audit_repo,
                                                                    state.session.repo.improve.service_roots)
    services = _scoped_services(state, state.all_services)
    if services is None:
        return Stop(1)
    branch_files: list[str] = []
    if branch:
        state.branch_diff = _branch_diff(state, services)
        branch_files = changed_files(state.branch_diff)
        services = [s for s in services if any(s.contains(path) for path in branch_files)] or services
        state.tier = replace(state.tier, categories=None)
    state.services = services
    try:
        tracked = GitRepo(state.audit_repo).ls_files()
    except Exception:
        if not (branch or describing):
            raise
        tracked = []
    if not describing:
        files = branch_files if branch else tracked
        state.stacks = detect_stacks(files, target_dir=state.audit_repo)
        if state.scope:
            state.stacks = [StackAssignment(stack.stack_name, kept, stack.is_docs_only) for stack in state.stacks
                            if (kept := [path for path in stack.files if any(s.contains(path) for s in services)])]
            files = sorted({path for stack in state.stacks for path in stack.files})
        state.coverage = _plan_coverage(state, files, services, state.stacks)
        state.groups = list(state.coverage.groups)
        state.write("coverage.json", state.coverage.ledger(), phase=DaydreamPhase.RECON)
    await _discover(state, tracked)
    return None
