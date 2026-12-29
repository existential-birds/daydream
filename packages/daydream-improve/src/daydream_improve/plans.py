"""Selection, the durable plan index, host checks of authored plans, and incremental plan landing.

``daydream_plans/.index.json`` (``PlanIndex``) is the single source of plan and rejection state;
README.md is regenerated from it. Plans land at the snapshot HEAD they were written against,
stamped ``planned_at``; numbers are reserved in selection order, independent of writer completion.
"""

from __future__ import annotations

import ast
import hashlib
import json
import re
from functools import partial
from typing import TYPE_CHECKING, Any

from pydantic import ValidationError

from daydream.agent import console, run_agent, stop_of
from daydream.agent_stream import ToolSupervisorFailure
from daydream.backends import effective_fanout_concurrency
from daydream.evidence.models import DaydreamPhase
from daydream.evidence.recorder import current_session_id
from daydream.output_schema import strict_model_schema
from daydream.redaction import redact_value
from daydream.repository_paths import is_test_path, path_is_confined
from daydream.run_context import resolve_run_context
from daydream.ui import print_info, print_success, print_warning
from daydream_improve.models import Finding, PlanAuthoring, digest
from daydream_improve.outcomes import (
    AssemblyIssue,
    BlockedPlan,
    PlanAttemptResult,
    PlanEntry,
    PlanIndex,
    SkippedPlan,
    WrittenPlan,
    validation_issues,
)
from daydream_improve.prompts import build_plan_prompt, build_repair_prompt
from daydream_improve.recon import malformed_command, read_source
from daydream_improve.render import findings_table, plan_slug, render_plan, render_readme
from daydream_improve.state import fanout_phase

if TYPE_CHECKING:
    from collections.abc import Iterator, Sequence
    from pathlib import Path

    from daydream.backends import Backend
    from daydream.run_context import RunContext
    from daydream_improve.models import CaseSpec, Change, CoverageRef, Exemplar, Scope
    from daydream_improve.state import ImproveState

INDEX_FILENAME = ".index.json"
PLAN_WRITE_MAX_CONCURRENCY = 2
_PLAN_FILE = re.compile(r"^(\d{3})-[a-z0-9-]+\.md$")
_TRANSPORT_CODES = {"RATE_LIMIT", "TIMEOUT", "STREAM_DROP", "PROCESS_EXIT", "AUTH_CONFIG", "SPENDING_LIMIT"}


def load_index(plans_dir: Path) -> PlanIndex:
    """The durable index; an absent or invalid one is empty (numbering still respects plan files on disk)."""
    try:
        return PlanIndex.model_validate_json((plans_dir / INDEX_FILENAME).read_text(encoding="utf-8"))
    except (OSError, UnicodeError, ValidationError):
        return PlanIndex()


def save_index(state: ImproveState) -> None:
    """Write the index, then its generated README view."""
    state.plans_dir.mkdir(exist_ok=True)
    index, unattended = state.result.index, state.result.selection_mode in {"non-interactive-default",
                                                                            "automatic-publishing"}
    (state.plans_dir / INDEX_FILENAME).write_text(index.model_dump_json(indent=2) + "\n", encoding="utf-8")
    (state.plans_dir / "README.md").write_text(render_readme(index, run_id=current_session_id(),
                                                             unattended=unattended), encoding="utf-8")


def parse_selection(raw: str, *, total: int) -> list[int] | None:
    """Comma-separated 1-based numbers and inclusive ranges; ``None`` when any part is invalid."""
    selected: list[int] = []
    for token in (part.strip() for part in raw.split(",")) if raw.strip() else ():
        start, _, end = token.partition("-")
        try:
            numbers = range(int(start), int(end or start) + 1)
        except ValueError:
            return None
        if not token or not numbers or numbers[0] < 1 or numbers[-1] > total:
            return None
        selected.extend(number for number in numbers if number not in selected)
    return selected


def _ask(context: RunContext, findings: list[Finding], numbers: list[int]) -> list[int]:
    """The operator's choice, asked twice at most; the default stands after a second invalid answer."""
    default = f"1-{len(numbers)}" if len(numbers) > 1 else "1"
    prompt = f"Choose findings to turn into plans (comma-separated numbers or ranges).\n\n{findings_table(findings)}"
    for question in (prompt, "Invalid selection; try once more"):
        answer = context.choice(question, default=default, safe_default=default, console=console)
        if (parsed := parse_selection(answer, total=len(findings))) is not None:
            return parsed
    return numbers


async def step_select(state: ImproveState) -> None:
    """Record the operator's selection, or the unattended default (every finding when publishing)."""
    result, context = state.result, resolve_run_context()
    findings, interactive = result.findings, context.policy.interactive
    publish_all = not interactive and state.publish_issues
    numbers = list(range(1, (len(findings) if publish_all else min(5, len(findings))) + 1))
    result.selection_mode = "interactive" if interactive else (
        "automatic-publishing" if publish_all else "non-interactive-default")
    if not findings:
        print_success(console, "No vetted defect findings -- done.")
    elif interactive:
        numbers = _ask(context, findings, numbers)
    result.selected = [findings[number - 1] for number in numbers]
    state.write("selected.json", {"mode": result.selection_mode, "selected": [item.id for item in result.selected]},
                phase=DaydreamPhase.PLAN_WRITE)


def _declares_test(path: str, source: str, symbol: str) -> bool:
    """An exact test declaration: a Python ``test*`` function, else a whole-word or quoted-title declaration."""
    if not is_test_path(path) or not symbol or "\n" in symbol:
        return False
    if path.endswith(".py") and symbol.isidentifier():
        try:
            tree = ast.parse(source)
        except SyntaxError:
            return False
        return symbol.startswith("test") and any(
            isinstance(node, ast.FunctionDef | ast.AsyncFunctionDef) and node.name == symbol for node in ast.walk(tree))
    escaped = re.escape(symbol)
    declared = rf"(?m)^[ \t]*(?:[\w$<>\[\],.?]+[ \t]+)*{escaped}(?![\w$])[ \t]*(?:\(|=|:)" if re.fullmatch(
        r"[A-Za-z_$][\w$]*", symbol) else None
    quoted = rf"(?m)^[ \t]*(?:it|scenario|specify|test|describe)\s*\(?\s*(['\"]){escaped}\1"
    return bool((declared and re.search(declared, source)) or re.search(quoted, source))


def _not_applicable_allowed(change: Change) -> bool:
    """Omitted tests fit documentation, exact comment cleanup, or deleting a test; never production behavior."""
    documentation = re.search(r"(?i)(?:^|/)(?:docs?|documentation)/|\.(?:md|mdx|rst|adoc|txt)$|(?:^|/)(?:readme|"
                              r"changelog|contributing|license|security)(?:\.|$)", change.path)
    kind = re.compile(r"(?i)\b(?:comment|docstring)\b")
    outcome = re.compile(r"(?i)\b(?:absent|deleted?|removed?|no longer|unchanged|identical)\b")
    comment = (change.operation in {"modify", "delete"} and kind.search(f"{change.symbol} {change.instruction}")
               and kind.search(change.target_state) and outcome.search(change.target_state))
    return bool(documentation or comment or (change.operation == "delete" and is_test_path(change.path)))


type _Issue = tuple[str, str, str | None]


def _scope_issues(plan: PlanAuthoring, repo: Path) -> Iterator[_Issue]:
    scope, quoted = plan.scope, {entry.path for entry in plan.context_excerpts}
    if not scope.existing_paths and not scope.new_paths:
        yield "EMPTY_SCOPE", "/scope", None
    for index, entry in enumerate(scope.existing_paths):
        pointer = f"/scope/existing_paths/{index}/path"
        if not path_is_confined(repo, entry.path) or not (repo / entry.path).is_file():
            yield "EXISTING_PATH_MISSING", pointer, "name an existing, confined repository file"
        elif entry.path not in quoted:
            yield "EXISTING_PATH_NOT_QUOTED", pointer, "anchor the lines this plan changes in context_excerpts"
    yield from _undeclared_path_issues(scope, repo)


def _undeclared_path_issues(scope: Scope, repo: Path) -> Iterator[_Issue]:
    for index, entry in enumerate(scope.new_paths):
        if not path_is_confined(repo, entry.path) or (repo / entry.path).exists():
            yield "NEW_PATH_ALREADY_EXISTS", f"/scope/new_paths/{index}/path", "a new path must be confined and absent"
    for index, outside in enumerate(scope.out_of_scope_paths):
        if not path_is_confined(repo, outside.path, directory_scope=True):
            yield "PATH_OUTSIDE_REPOSITORY", f"/scope/out_of_scope_paths/{index}/path", None


def _excerpt_issues(plan: PlanAuthoring, repo: Path) -> Iterator[_Issue]:
    for index, excerpt in enumerate(plan.context_excerpts):
        lines = None if (source := read_source(repo, excerpt.path)) is None else len(source.splitlines())
        if lines is None or not excerpt.start_line <= excerpt.end_line or excerpt.end_line > lines:
            yield "EXCERPT_ANCHOR_INVALID", f"/context_excerpts/{index}", f"the file has {lines or 0} readable lines"


def _change_issues(plan: PlanAuthoring) -> Iterator[_Issue]:
    declared = {"create": {e.path for e in plan.scope.new_paths}}
    existing = {e.path for e in plan.scope.existing_paths}
    unsafe = plan.test_plan.mode == "not-applicable"
    changes = ((f"/steps/{s}/changes/{c}", change) for s, step in enumerate(plan.steps)
               for c, change in enumerate(step.changes))
    for pointer, change in changes:
        created = change.operation == "create"
        if change.path not in declared.get(change.operation, existing):
            yield ("CREATE_PATH_NOT_NEW" if created else "CHANGE_PATH_NOT_EXISTING", f"{pointer}/path",
                   f"declare the path in scope.{'new_paths' if created else 'existing_paths'}")
        if unsafe and not _not_applicable_allowed(change):
            yield ("TEST_PLAN_NOT_APPLICABLE_UNSAFE", f"{pointer}/operation",
                   "production behavior needs existing-coverage or new-or-updated-tests")


def _test_issues(plan: PlanAuthoring, repo: Path) -> Iterator[_Issue]:
    test_plan = plan.test_plan
    if test_plan.mode == "not-applicable":
        yield from _non_test_issues({criterion.kind for criterion in plan.done_criteria})
        return
    cited: Sequence[CoverageRef | Exemplar] = test_plan.existing_coverage \
        if test_plan.mode == "existing-coverage" else test_plan.exemplars
    field = "existing_coverage" if test_plan.mode == "existing-coverage" else "exemplars"
    for index, entry in enumerate(cited):
        if (source := read_source(repo, entry.path)) is None or not _declares_test(entry.path, source, entry.symbol):
            yield ("TEST_REFERENCE_INVALID", f"/test_plan/{field}/{index}",
                   "cite an existing test path and its exact declared symbol")
    if test_plan.mode == "new-or-updated-tests":
        scope = {entry.path for entry in (*plan.scope.existing_paths, *plan.scope.new_paths)}
        yield from _case_issues(test_plan.cases, repo, scope)


def _non_test_issues(kinds: set[str]) -> Iterator[_Issue]:
    if "test-gate" in kinds:
        yield "TEST_PLAN_MODE_CONFLICT", "/done_criteria", "not-applicable mode must not claim a test gate"
    if not kinds & {"static-invariant", "step-gate"}:
        yield "NON_TEST_VERIFICATION_REQUIRED", "/done_criteria", "add a static-invariant or step-gate criterion"


def _case_issues(cases: Sequence[CaseSpec], repo: Path, scope: set[str]) -> Iterator[_Issue]:
    seen: set[tuple[str, str]] = set()
    for index, case in enumerate(cases):
        if (not path_is_confined(repo, case.test_file) or case.test_file not in scope
                or (case.test_file, case.test_symbol) in seen):
            yield ("TEST_CASE_INVALID", f"/test_plan/cases/{index}", "use a confined test file declared in scope "
                   "and one symbol per behavior (parameterize same-behavior cases)")
        seen.add((case.test_file, case.test_symbol))


def _reference_issues(plan: PlanAuthoring, menu: set[str]) -> Iterator[_Issue]:
    for pointer, ref in plan.command_refs():
        if ref.recon_command_id not in menu:
            yield ("RECON_COMMAND_UNKNOWN", f"{pointer}/recon_command_id",
                   "valid ids: " + ", ".join(sorted(menu)) if menu else "no verified commands exist; use null")
        if ref.appended_args is not None and malformed_command(ref.appended_args, suffix=True):
            yield "MALFORMED_APPENDED_ARGS", f"{pointer}/appended_args", None
    known = {e.path for e in (*plan.scope.existing_paths, *plan.scope.new_paths)} | {
        e.path.rstrip("/") for e in plan.scope.out_of_scope_paths}
    for index, path in enumerate(plan.false_assumption.related_paths):
        if path not in known:
            yield "STOP_PATH_UNKNOWN", f"/false_assumption/related_paths/{index}", "declare the path in scope first"


def check_plan(plan: PlanAuthoring, finding: Finding, state: ImproveState) -> list[AssemblyIssue]:
    """Semantic checks of a schema-valid plan against the snapshot and the verified command menu."""
    covered = [] if sorted(plan.covered_ids) == sorted(finding.member_ids) else [
        ("COVERED_IDS_MISMATCH", "/covered_ids", "replace with exactly: " + ", ".join(finding.member_ids))]
    repo = state.audit_repo
    found = [*covered, *_scope_issues(plan, repo), *_excerpt_issues(plan, repo),
             *_change_issues(plan), *_test_issues(plan, repo),
             *_reference_issues(plan, {command.id for command in state.recon.commands})]
    return [AssemblyIssue(code=code, pointer=pointer, stage="semantic", hint=hint) for code, pointer, hint in found]


def assess(output: object, finding: Finding, state: ImproveState) -> PlanAuthoring | list[AssemblyIssue]:
    """Validate the authored object; schema defects are the author's, repository claims are semantic."""
    if not isinstance(output, dict):
        return [AssemblyIssue(code="NO_STRUCTURED_OBJECT", pointer="/", stage="transport")]
    try:
        plan = PlanAuthoring.model_validate(output)
    except ValidationError as exc:
        return validation_issues(exc)
    return check_plan(plan, finding, state) or plan


def _diagnostic(finding: Finding, disposition: str, issues: list[AssemblyIssue], received: object) -> dict[str, Any]:
    """Sanitized attempt metadata: codes, pointers and the received shape, never model content."""
    serialized = json.dumps(received, sort_keys=True, default=str).encode()
    return {"finding": {"id": finding.id, "title": finding.title}, "disposition": disposition,
            "errors": [issue.model_dump(exclude_none=True) for issue in issues],
            "received": {"type": type(received).__name__, "sha256": hashlib.sha256(serialized).hexdigest(),
                         "serialized_length": len(serialized)}}


async def _generate(state: ImproveState, backend: Backend, prompt: str) -> tuple[object, list[AssemblyIssue]]:
    """One generation, replacing one crashed generation; a ledger stop is a transport issue."""
    for crash_retry in (True, False):
        try:
            outcome = await run_agent(backend, state.audit_repo, prompt, phase=DaydreamPhase.PLAN_WRITE,
                                      output_schema=strict_model_schema(PlanAuthoring), read_only=True,
                                      persist_session=False, validate_structured_output=False)
        except ToolSupervisorFailure:
            raise
        except Exception as exc:
            if not crash_retry or getattr(exc, "retryable", False):
                raise
            continue
        stop = stop_of(outcome)
        stopped = [AssemblyIssue(code=str(stop.code).upper(), pointer="/", stage="transport")] if stop else []
        return redact_value(outcome.output), stopped
    raise AssertionError("unreachable")


async def author(state: ImproveState, backend: Backend, finding: Finding,
                 diagnostics: list[dict[str, Any]]) -> PlanAuthoring | list[AssemblyIssue]:
    """Generate, then one complete repair naming every issue; the second failure blocks the plan."""
    original = build_plan_prompt(finding=finding, recon=state.recon_summary(), commands=state.recon.commands,
                                 cwd=state.audit_repo)
    prompt = original
    for repair in (True, False):
        output, stopped = await _generate(state, backend, prompt)
        result = stopped or assess(output, finding, state)
        if isinstance(result, PlanAuthoring) or stopped or not repair:
            if not isinstance(result, PlanAuthoring):
                diagnostics.append(_diagnostic(finding, "blocked", result, output))
            return result
        diagnostics.append(_diagnostic(finding, "retried", result, output))
        prompt = build_repair_prompt(original, result)
    raise AssertionError("unreachable")


def reserve(state: ImproveState, finding: Finding, next_number: list[int]) -> tuple[int | None, PlanEntry | None]:
    """A new or reused number, or ``None`` with the existing entry when the finding is planned or rejected."""
    members = set(finding.member_ids)
    covering = [entry for entry in state.result.index.plans if members <= set(entry.member_ids)]
    retryable = [entry for entry in covering if not entry.slug and entry.status.startswith("BLOCKED (PLAN_")]
    durable = {i for entry in state.result.index.plans if entry not in retryable for i in entry.member_ids}
    if members <= durable | {rejection.id for rejection in state.result.index.rejected}:
        landed = [entry for entry in covering if entry not in retryable]
        return None, landed[0] if len(landed) == 1 else None
    if retryable:  # fileless host-blocked attempts are retried under their lowest number
        number = min(entry.number for entry in retryable)
        state.result.index = state.result.index.model_copy(update={"plans": [
            entry for entry in state.result.index.plans if entry not in retryable or entry.number == number]})
        return number, None
    next_number[0] += 1
    return next_number[0], None


def _land(state: ImproveState, finding: Finding, number: int, result: PlanAuthoring | list[AssemblyIssue],
          planned_at: str) -> PlanAttemptResult:
    """Write one finished plan (or its blocked entry) and the index immediately, so slow siblings never delay it."""
    path, issues = None, result if isinstance(result, list) else []
    if isinstance(result, PlanAuthoring):
        try:
            text = render_plan(result, finding, state, number=number, planned_at=planned_at)
        except Exception:  # noqa: BLE001 - a render failure blocks only this plan
            issues = [AssemblyIssue(code="RENDER_FAILED", pointer="/", stage="render")]
        else:
            path = f"{number:03d}-{plan_slug(result.title)}.md"
            (state.plans_dir / path).write_text(text, encoding="utf-8")
    codes = [issue.code for issue in issues]
    status = "TODO" if path else (f"BLOCKED (PLAN_WRITER_FAILED: {codes[0]})" if issues[0].stage == "transport"
                                  else f"BLOCKED (PLAN_VALIDATION_FAILED: {','.join(dict.fromkeys(codes))})")
    entry = PlanEntry(number=number, slug=path[4:-3] if path else "", status=status, planned_at=planned_at,
                      title=result.title if isinstance(result, PlanAuthoring) else finding.title,
                      package_id=finding.id, member_ids=finding.member_ids, priority=finding.priority,
                      effort=finding.effort)
    plans = sorted([*(e for e in state.result.index.plans if e.number != number), entry], key=lambda e: e.number)
    state.result.index = state.result.index.model_copy(update={"plans": plans})
    save_index(state)
    if path:
        print_success(console, f"Plan {number:03d} written to daydream_plans/{path}.")
        return WrittenPlan(finding=finding, number=number, path=path)
    print_warning(console, f"Plan blocked for {finding.title}: " + ", ".join(
        f"{issue.code} at {issue.pointer}" for issue in issues) + ".")
    return BlockedPlan(finding=finding, number=number, issues=issues)


def description_finding(description: str) -> Finding:
    """A requested change as one plan-writer input; its identity is the request itself."""
    identity = "r-" + digest(description.strip())[:40]
    return Finding(title=description, category="requested", path="", line=None, body=(
        f"Investigate the repository and write a single implementation plan for this requested change: {description}"),
        impact="MED", effort="M", risk="MED", confidence="HIGH", evidence=[], maintenance_signals=[],
        change_shape="unknown", reuse_target=None, provenance=None, id=identity, member_ids=[identity])


async def _write_one(state: ImproveState, backend: Backend, finding: Finding, number: int, planned_at: str,
                     diagnostics: list[dict[str, Any]]) -> PlanAttemptResult:
    try:
        result = await author(state, backend, finding, diagnostics)
    except Exception as exc:  # noqa: BLE001 - a crashed writer blocks only its own plan
        category = getattr(exc, "category", "UNKNOWN")
        result = [AssemblyIssue(code=category if category in _TRANSPORT_CODES else "UNKNOWN", pointer="/",
                                stage="transport")]
        diagnostics.append(_diagnostic(finding, "blocked", result, None))
    return _land(state, finding, number, result, planned_at)


def _attempt(finding: Finding, number: int | None, existing: PlanEntry | None,
             results: Iterator[PlanAttemptResult | str]) -> PlanAttemptResult:
    """A skipped reservation, or the next fan-out result with a crash string blocked in place."""
    if number is None:
        return SkippedPlan(finding=finding, number=existing.number if existing else None,
                           path=existing.path if existing else None)
    result = next(results)
    return result if not isinstance(result, str) else BlockedPlan(finding=finding, number=number, issues=[
        AssemblyIssue(code="UNKNOWN", pointer="/", stage="transport", detail=result)])


async def step_write_plans(state: ImproveState) -> None:
    """Reserve numbers in selection order, then land each plan as its writer finishes."""
    if state.description is not None:
        state.result.selected, state.result.selection_mode = [description_finding(state.description)], "description"
    work = state.session.work
    selected = state.result.selected
    if work.is_unborn or work.head_sha is None:
        issue = AssemblyIssue(code="UNBORN_PLAN_ANCHOR_UNAVAILABLE", pointer="/planned_at", stage="transport")
        state.result.attempts = [BlockedPlan(finding=finding, number=None, issues=[issue]) for finding in selected]
        state.write("plan-write-diagnostics.json", {"attempts": [_diagnostic(finding, "blocked", [issue], None)
                                                             for finding in selected]},
                    phase=DaydreamPhase.PLAN_WRITE)
        state.exit_code = 1 if selected else 0
        return
    planned_at = work.head_sha
    state.plans_dir.mkdir(exist_ok=True)
    on_disk = [int(m.group(1)) for p in state.plans_dir.glob("*.md") if (m := _PLAN_FILE.match(p.name))]
    next_number = [max([*on_disk, *(entry.number for entry in state.result.index.plans)], default=0)]
    reservations = [reserve(state, finding, next_number) for finding in selected]
    backend, diagnostics = state.session.backend_for("plan_write"), list[dict[str, Any]]()
    jobs = [(f"plan-{plan_slug(finding.title)}-{index:03d}",
             partial(_write_one, state, backend, finding, number, planned_at, diagnostics))
            for index, (finding, (number, _)) in enumerate(zip(selected, reservations, strict=True), start=1)
            if number is not None]
    results = iter(await fanout_phase(DaydreamPhase.PLAN_WRITE, jobs, limit=effective_fanout_concurrency(
        PLAN_WRITE_MAX_CONCURRENCY, backend), incomplete=lambda result: isinstance(result, BlockedPlan)))
    state.result.attempts = attempts = [_attempt(finding, number, existing, results)
                                        for finding, (number, existing) in zip(selected, reservations, strict=True)]
    save_index(state)
    state.write("plan-write-diagnostics.json", {"attempts": diagnostics}, phase=DaydreamPhase.PLAN_WRITE)
    skipped = sum(attempt.status == "skipped" for attempt in attempts)
    blocked = sum(attempt.status == "blocked" for attempt in attempts)
    if skipped:
        print_info(console, f"Skipped {skipped} already planned or rejected finding(s).")
    state.exit_code = 1 if blocked and blocked == len(attempts) - skipped else 0
