"""Pure Markdown views: handoff plans, the plan index README, the findings table and the run report.

A plan is rendered from validated authoring plus host facts only: commands come from the recon
menu, excerpts are re-read from the snapshot, and the boilerplate gates are the host's.
"""

from __future__ import annotations

import re
import shlex
from collections import Counter, defaultdict
from datetime import UTC, datetime
from typing import TYPE_CHECKING, Any

from daydream.evidence.recorder import current_session_id
from daydream.redaction import redact_text

if TYPE_CHECKING:
    from collections.abc import Sequence

    from daydream_improve.models import (
        Change,
        CommandRef,
        Finding,
        PlanAuthoring,
        PlanIndex,
        ReconCommand,
    )
    from daydream_improve.state import ImproveState


def plan_slug(title: str) -> str:
    """A plan's filename and branch slug."""
    return re.sub(r"[^a-z0-9]+", "-", title.lower()).strip("-")[:60].rstrip("-") or "plan"


def cell(value: object) -> str:
    """A value safe inside a Markdown table cell."""
    return redact_text(str(value if value not in (None, "") else "—")).replace("|", "\\|").replace("\n", " ")


def _paths(paths: Sequence[str]) -> str:
    return ", ".join(f"`{path}`" for path in paths) or "none"


def _run_from(directory: str) -> str:
    return "the repository root" if directory in {".", "./"} else f"`{directory}`"


def expand(ref: CommandRef | None, commands: dict[str, ReconCommand]) -> dict[str, Any] | None:
    """A reference resolved against the verified recon menu; appended arguments are a plain suffix."""
    if ref is None:
        return None
    base = commands[ref.recon_command_id]
    return {"purpose": base.purpose, "working_directory": base.working_directory, "note": ref.note,
            "command": base.command if ref.appended_args is None else f"{base.command} {ref.appended_args}",
            "observable_result": base.expected_success.observable_result}


def _command_lines(command: dict[str, Any], indent: str) -> list[str]:
    return [f"{indent}- **Purpose**: {command['purpose']}", f"{indent}- **Run from**: "
            f"{_run_from(command['working_directory'])}", f"{indent}- **Command**: `{command['command']}`",
            f"{indent}- **Expected**: exit 0; {command['observable_result']}",
            *([f"{indent}- **Why this gate**: {command['note']}"] if command["note"] else [])]


def _target_checks(changes: Sequence[Change]) -> str:
    return "\n".join(
        (f"- **Deletion check**: confirm `{change.symbol}` is absent from `{change.path}` (a whole-file deletion "
         f"passes when the path no longer exists). Required target state: {change.target_state}")
        if change.operation == "delete" else
        f"- **Target-state check**: re-read `{change.path}` and confirm: {change.target_state}"
        for change in changes)


def _step_verify(command: dict[str, Any] | None, changes: Sequence[Change], scope: list[str]) -> str:
    if command is None:
        return ("No repository command was verified during planning for this step. Confirm every target state "
                f"by hand:\n\n{_target_checks(changes)}\n\nFrom the repository root run `git status --porcelain`. "
                f"Expected: every listed path is one of {_paths(scope)}, earlier steps' edits included. A failed "
                'check is a failed verification: apply the "repeated-verification-failure" STOP condition.')
    return (f"Confirm every target state before running the repository gate:\n\n{_target_checks(changes)}\n\n"
            "Run this now, before starting the next step.\n\n" + "\n".join(_command_lines(command, "")))


def _verification(command: dict[str, Any] | None, path: str, symbol: str) -> str:
    if command is not None:
        return "\n".join(_command_lines(command, "    "))
    return (f"    - **Check**: run only `{symbol}` in `{path}` with this repository's own test runner and confirm it "
            "passes. If you cannot determine the runner command from the repository, stop and report; never guess.")


def _done_criteria(plan: PlanAuthoring, scope: list[str]) -> list[tuple[str, str, CommandRef | None]]:
    """The authored criteria plus host-injected behavior, test, deletion and scope-integrity gates."""
    criteria: list[tuple[str, str, CommandRef | None]] = [
        (item.kind, item.description, item.verification) for item in plan.done_criteria]
    kinds = {item.kind for item in plan.done_criteria}
    if "behavior" not in kinds:
        criteria.insert(0, ("behavior", f"The plan's intended outcome holds: "
                                        f"{plan.why_this_matters.intended_outcome}", None))
    test_plan = plan.test_plan
    if "test-gate" not in kinds and test_plan.mode != "not-applicable":
        symbols = [item.symbol for item in test_plan.existing_coverage] if test_plan.mode == "existing-coverage" \
            else [case.test_symbol for case in test_plan.cases]
        criteria.append(("test-gate", f"Every cited test passes: {', '.join(symbols)}.", None))
    criteria.extend(("static-invariant", f"`{change.symbol}` is absent from `{change.path}`. Target state: "
                                         f"{change.target_state}", None)
                    for step in plan.steps for change in step.changes if change.operation == "delete")
    if "scope-integrity" not in kinds:
        criteria.append(("scope-integrity", f"Only the declared in-scope paths change: {', '.join(scope)}.", None))
    return criteria


def _criterion_check(kind: str, scope: list[str]) -> str:
    if kind == "scope-integrity":
        return ("**Check**: from the repository root run `git status --porcelain`. **Expected**: every listed path "
                f"is one of {_paths(scope)}, and no other path appears.")
    return ("**Check**: confirm the exact statement above by re-reading the files it names; a deleted target is "
            "verified by its absence. If the files alone cannot confirm it, stop and report.")


def _test_plan(plan: PlanAuthoring, commands: dict[str, ReconCommand]) -> str:
    test_plan = plan.test_plan
    header = f"- **Mode**: `{test_plan.mode}`\n- **Rationale**: {test_plan.rationale}\n\n"
    if test_plan.mode == "existing-coverage":
        return header + "No test-code change is required. Run and preserve these exact existing tests:\n\n" + \
            "\n\n".join(f"- `{item.path}::{item.symbol}`\n  - Already proves: {item.behavior}\n  - Verification:\n"
                        + _verification(expand(item.verification, commands), item.path, item.symbol)
                        for item in test_plan.existing_coverage)
    if test_plan.mode == "not-applicable":
        return header + "No test-code change is required; the step gates and done criteria verify the change."
    exemplars = ("Copy the shape of these existing tests; do not invent a new style.\n\n" + "\n".join(
        f"- `{item.path}` — `{item.symbol}`: {item.pattern_to_copy}" for item in test_plan.exemplars)
        if test_plan.exemplars else "This repository has no existing test to copy; write each case from its own "
                                    "specification only.")
    cases = "\n\n".join(
        f"- **{case.name}** — `{case.test_file}::{case.test_symbol}` ({case.kind})\n  - Setup: {case.setup}\n"
        f"  - Action: {case.action}\n" + "\n".join(f"  - Assert: {assertion}" for assertion in case.assertions)
        + "\n  - Verification:\n" + _verification(expand(case.verification, commands), case.test_file,
                                                    case.test_symbol)
        for case in test_plan.cases)
    return (header + "Where a step above already creates one of these tests, this section is its specification — "
            f"write it once.\n\n### Exemplars\n\n{exemplars}\n\n### Named cases\n\n{cases}")


def _stop_conditions(plan: PlanAuthoring, scope: list[str]) -> str:
    existing = [entry.path for entry in plan.scope.existing_paths]
    false = plan.false_assumption
    rows = [
        ("drift", "Before editing a file, read the exact line range quoted for it under Current state; it does not "
                  "match character for character.", "the file, the quoted excerpt and the current content", existing),
        ("repeated-verification-failure", "A verification fails, you make exactly one correction, and it fails "
                                          "again. Do not attempt a third time.",
         "both failing outputs and the attempted correction", []),
        ("out-of-scope-change", "Completing a step requires editing a path not declared in scope.",
         "the required path and why the declared scope is insufficient", scope),
        ("false-assumption", false.condition, false.evidence_to_report, false.related_paths),
    ]
    return "\n".join(f"- **{kind}** — {condition} STOP and report: {evidence}."
                     + (f" (paths: {_paths(paths)})" if paths else "") for kind, condition, evidence, paths in rows)


def render_plan(plan: PlanAuthoring, finding: Finding, state: ImproveState, *, number: int, planned_at: str) -> str:
    """One self-contained executor handoff; every repository fact is re-read by the host."""
    commands, repo, run_id = {command.id: command for command in state.commands}, state.audit_repo, current_session_id()
    scope = [entry.path for entry in (*plan.scope.existing_paths, *plan.scope.new_paths)]
    branch, quoted = f"improve/{plan_slug(plan.title)}", " ".join(shlex.quote(path) for path in scope)
    excerpts = []
    for entry in plan.context_excerpts:
        lines = (repo / entry.path).read_text(encoding="utf-8", errors="replace").splitlines()
        excerpts.append(f"- `{entry.path}:{entry.start_line}-{entry.end_line}` — {entry.file_role}\n\n```text\n"
                        f"{redact_text(chr(10).join(lines[entry.start_line - 1:entry.end_line]))}\n```")
    used = list({command["command"]: command for command in (
        expand(ref, commands) for _, ref in plan.command_refs()) if command is not None}.values())
    table = "\n".join(["| Purpose | Run from | Command | Expected on success |", "|---|---|---|---|", *(
        f"| {cell(command['purpose'])} | {_run_from(command['working_directory'])} | `{command['command']}` | "
        f"exit 0; {cell(command['observable_result'])} |" for command in used)]) if used else \
        "No host-verified repository commands were available during planning."
    steps = "\n\n".join(
        f"### Step {index}: {step.title}\n\n" + "\n".join(
            f"- `{change.path}` — `{change.symbol}` ({change.operation}): {change.instruction} Target state: "
            f"{change.target_state}" for change in step.changes)
        + "\n\n**Verify**\n\n" + _step_verify(expand(step.verification, commands), step.changes, scope)
        for index, step in enumerate(plan.steps, start=1))
    done = "\n".join(
        f"- [ ] **done-{index} ({kind})**: {description}\n" + (
            "\n".join(_command_lines(command, "  ")) if (command := expand(ref, commands))
            else f"  - {_criterion_check(kind, scope)}")
        for index, (kind, description, ref) in enumerate(_done_criteria(plan, scope), start=1))
    why, workflow = plan.why_this_matters, plan.git_workflow
    text = f"""# Plan {number:03d}: {plan.title}

> **Executor instructions**: Do the "Before you start" checks first, then work through the Steps in
> order. After each step run its **Verify** block and confirm the expected result before the next step.
> Change only the files listed under "In scope". If anything in "STOP conditions" occurs, stop and
> report it — do not improvise. When every done criterion is checked, follow "Finishing".

## Status

- **Priority**: {finding.priority}
- **Effort**: {finding.effort}
- **Risk**: {finding.risk}
- **Category**: {finding.category}
- **Covered findings**: {_paths(plan.covered_ids)}
- **Planned at**: commit `{planned_at}`, {datetime.now(UTC).date().isoformat()}
{f"{chr(10)}Daydream run: `{run_id}`{chr(10)}" if run_id else ""}
## Before you start

This plan was written against commit `{planned_at}`; a HEAD that has moved on is normal. Only the files
this plan edits matter, which check 3 covers.

1. `git cat-file -e {planned_at}^{{commit}}` — expected: exit 0 and no output. Otherwise this clone lacks
   the planned-at commit; stop and report.
2. `git status --porcelain` — expected: no output. Otherwise stop and report the output.
3. `git diff --name-only {planned_at} HEAD -- {quoted}` — expected: no output. A listed path
   changed since planning: re-read its quoted range before editing; a mismatch is the `drift` STOP condition.
4. `git switch --create {branch}` — expected: `Switched to a new branch '{branch}'`. If the branch
   exists, stop and report; do not reuse or delete it.

## Why this matters

- **Problem**: {why.problem}
- **Cost of leaving it**: {why.concrete_cost}
- **Intended outcome (does not describe the code today)**: {why.intended_outcome}

## Current state

{chr(10).join(excerpts) or "No excerpts were needed."}

## Commands you will need

{table}

## Scope

**In scope**

{chr(10).join([*(f"- `{e.path}` (existing) — {e.role}" for e in plan.scope.existing_paths),
               *(f"- `{e.path}` (create) — {e.role}" for e in plan.scope.new_paths)])}

**Out of scope**

{chr(10).join([*(f"- `{e.path}` — {e.reason}" for e in plan.scope.out_of_scope_paths),
               *(f"- {e.behavior} — {e.reason}" for e in plan.scope.out_of_scope_behaviors)])}

## Git workflow

- **Branch**: {branch} (from your current HEAD)
- **Commit boundaries**: {workflow.commit_boundaries}
- **Commit example**: `{workflow.commit_message_example}`
- **Push / pull request**: never without operator instruction

## Steps

{steps}

## Test plan

{_test_plan(plan, commands)}

## Done criteria

Every box must be checked before the plan is done.

{done}

## STOP conditions

If any of these happens, stop immediately and report it; never work around it.

{_stop_conditions(plan, scope)}

## Finishing

1. Make one commit per commit boundary above, staging only that commit's in-scope paths with `git add -- <paths>`
   (never `git add -A` or `git add .`). For a single commit: `git add -- {quoted}`, then
   `git commit -m "{workflow.commit_message_example}"`.
2. `git status --porcelain` — expected: no output.
4. Do not push and do not open a pull request.
"""
    return redact_text(text)


def render_readme(index: PlanIndex, *, run_id: str | None, unattended: bool) -> str:
    """The generated view of ``.index.json``; status edits belong in the index, never here."""
    rows = [f"| {f'[{entry.number:03d}]({entry.path})' if entry.path else f'{entry.number:03d}'} | {cell(entry.title)} "
            f"| {cell(entry.priority)} | {cell(entry.effort)} | {cell(entry.status)} |" for entry in index.plans]
    rejected = [f"- {cell(entry.title)}: {cell(entry.reason)}" for entry in index.rejected]
    return (f"# Implementation Plans\n\nGenerated by daydream improve on {datetime.now(UTC).date().isoformat()}. "
            "Execute in the order below. Read each plan fully and honor its STOP conditions.\n\n"
            "This file is generated from `.index.json`, the single source of plan state: record status changes "
            "there (TODO | IN PROGRESS | DONE | BLOCKED (reason) | REJECTED (rationale)).\n"
            + (f"\nDaydream run: `{run_id}`\n" if run_id else "")
            + ("\nThe non-interactive default selected the top vetted findings by leverage.\n" if unattended else "")
            + "\n## Execution order & status\n\n| Plan | Title | Priority | Effort | Status |\n"
            "|------|-------|----------|--------|--------|\n"
            + ("\n".join(rows) or "| — | No plans written. | — | — | — |")
            + "\n\n## Findings considered and rejected\n\n" + ("\n".join(rejected) or "- None.") + "\n")


def findings_table(findings: Sequence[Finding], *, start: int = 1) -> str:
    lines = ["| # | Finding | Category | Change | Impact | Effort | Risk | Confidence | Evidence |",
             "|---:|---|---|---|---|---|---|---|---|"]
    lines.extend(f"| {number} | {cell(item.title)} | {cell(item.category)} | {cell(item.change_shape)} | "
                 f"{cell(item.impact)} | {cell(item.effort)} | {cell(item.risk)} | {cell(item.confidence)} | "
                 f"{'<br>'.join(cell(entry) for entry in item.evidence) or '—'} |"
                 for number, item in enumerate(findings, start=start))
    return "\n".join(lines if findings else [*lines, "| — | No vetted findings. | — | — | — | — | — | — | — |"])


def _publication(publication: dict[str, Any] | None) -> str:
    if publication is None or not publication["enabled"]:
        return "- Automatic issue publishing was disabled."
    dispositions = Counter(entry["disposition"] for entry in publication["published"])
    stages = Counter(entry["stage"] for entry in publication["failed"])
    return (f"- Issues created: {dispositions['created']}\n- Existing issues reused: {dispositions['existing']}\n"
            f"- Ambiguous creates reconciled: {dispositions['reconciled']}\n"
            f"- Packages without a validated local plan: {sum(stages.values()) - stages['github']}\n"
            f"- GitHub publication failures: {stages['github']}")


def _plans(state: ImproveState) -> str:
    statuses = Counter(attempt.status for attempt in state.attempts)
    blocked = [f"  - **{cell(attempt.finding.title)}** — " + ", ".join(
        f"`{issue.code}` at `{issue.pointer}` ({issue.stage})" for issue in attempt.issues)
        for attempt in state.attempts if attempt.status == "blocked"]
    return (f"- Plans written: {statuses['written']}\n- Findings skipped as already planned or rejected: "
            f"{statuses['skipped']}\n- Plans blocked: {statuses['blocked']}\n"
            + ("\n".join(["- Blocked attempts (see `.daydream/improve/plan-write-diagnostics.json`):", *blocked])
               if blocked else ""))


def _coverage(state: ImproveState) -> str:
    ledger = state.coverage.ledger(state.categories, state.failed_assignments, state.submodules) \
        if state.coverage else {"incomplete": [], "unavailable_submodule_contents": []}
    lines = [f"  - **{entry['partition']}** — `{entry['root']}` ({entry['file_count']} files; {entry['reason']})"
             for entry in ledger["incomplete"]]
    text = ("- Partitions not fully audited (raise `max-partition-groups` for ceiling omissions):\n"
            + "\n".join(lines)) if lines else "- Every planned partition was audited."
    if submodules := ledger["unavailable_submodule_contents"]:
        text += "\n- Submodule contents were not audited:\n" + "\n".join(
            f"  - `{entry['path']}` at `{entry['commit']}`" for entry in submodules)
    return text


def _report_table(findings: Sequence[Finding], *, branch: bool) -> str:
    if not branch:
        return findings_table(findings)
    introduced = [item for item in findings if item.provenance == "introduced"]
    return (f"### Introduced by this branch\n\n{findings_table(introduced)}\n\n### Inherited from the base\n\n"
            f"{findings_table([i for i in findings if i not in introduced], start=len(introduced) + 1)}")


def render_report(state: ImproveState, *, run_id: str | None) -> str:
    """The operator report: findings, pressure, coverage truthfully incomplete, filtering, plans and issues."""
    provenance = f"\nDaydream run: `{run_id}`\n" if run_id else ""
    if state.description is not None:
        return (f"# Improve Report\n{provenance}\n## What ran\n\n- Read-only repository reconnaissance\n"
                f"- Targeted plan writing from the supplied description\n\n## Plan writing\n\n{_plans(state)}\n\n"
                f"## GitHub issues\n\n{_publication(state.publication)}\n")
    findings, counts = state.findings, Counter(state.counts)
    table = _report_table(findings, branch=state.focus == "branch")
    shapes = Counter(item.change_shape for item in findings)
    owners: dict[str, float] = defaultdict(float)
    for finding, owner in ((item, owner) for item in findings
                           for owner in dict.fromkeys([*item.services, *([item.partition] if item.partition else [])])):
        owners[owner] += finding.leverage
    unaudited = [service for service in state.all_services if service not in state.services] if state.scope else []
    return f"""# Improve Report
{provenance}
## Findings

{table}

## Cleanup pressure

- Subtractive packages (delete/reuse/consolidate): {shapes['delete'] + shapes['reuse'] + shapes['consolidate']}
- Neutral or unknown packages: {shapes['neutral'] + shapes['unknown']}
- Additive packages: {shapes['additive']}

## Services

{chr(10).join(f"- **{s.name}** — `{s.root.as_posix()}`" for s in state.services) or "- No service roots detected."}

## Top offenders

{chr(10).join(f"- **{name}** — summed leverage {total:.2f}" for name, total in
              sorted(owners.items(), key=lambda item: (-item[1], item[0]))) or "- No findings were located."}

## Stacks

{chr(10).join(f"- **{stack.stack_name}**" for stack in state.stacks) or "- No stacks detected."}

## What ran

- Read-only repository reconnaissance
- Read-only audits across {len(state.categories)} categories ({state.effort} effort)

## What was not audited

- {f"Service scope `{state.scope}`; not audited: " + (", ".join(f"`{s.name}`" for s in unaudited) or "none")
   if state.scope else "No explicit service scope slicing was requested."}
{_coverage(state)}

### Failed audit assignments

{chr(10).join(f"- **{key.replace(':', ' / ')}** — {reason}" for key, reason in
              sorted(state.failed_assignments.items())) or "- None."}

## Audit filtering

- Findings without `path:line` evidence discarded: {counts['discarded_no_evidence']}
- Findings rejected during vetting: {counts['rejected']}
- Findings dropped without a usable vet verdict: {counts['undecided']}
- Findings prefiltered by System 1 triage: {counts['system1_prefiltered']}
- Non-HIGH-confidence findings dropped by tier: {counts['dropped_low_confidence']}
- Lowest-leverage findings dropped by tier cap: {counts['dropped_by_cap']}
- Previously rejected findings suppressed: {counts['previously_rejected']}

## Plan writing

{_plans(state)}

## GitHub issues

{_publication(state.publication)}
"""
