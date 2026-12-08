"""The operator run report: findings, cleanup pressure, truthful coverage, filtering, plans and issues."""

from __future__ import annotations

from collections import Counter, defaultdict
from typing import TYPE_CHECKING, Any

from daydream_improve.render import cell, findings_table

if TYPE_CHECKING:
    from collections.abc import Sequence

    from daydream_improve.models import Finding
    from daydream_improve.state import ImproveState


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
    statuses = Counter(attempt.status for attempt in state.result.attempts)
    blocked = [f"  - **{cell(attempt.finding.title)}** — " + ", ".join(
        f"`{issue.code}` at `{issue.pointer}` ({issue.stage})" for issue in attempt.issues)
        for attempt in state.result.attempts if attempt.status == "blocked"]
    return (f"- Plans written: {statuses['written']}\n- Findings skipped as already planned or rejected: "
            f"{statuses['skipped']}\n- Plans blocked: {statuses['blocked']}\n"
            + ("\n".join(["- Blocked attempts (see `.daydream/improve/plan-write-diagnostics.json`):", *blocked])
               if blocked else ""))


def _coverage(state: ImproveState) -> str:
    recon, result = state.recon, state.result
    ledger = recon.coverage.ledger(result.categories, result.failed_assignments, recon.submodules) \
        if recon.coverage else {"incomplete": [], "unavailable_submodule_contents": []}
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


_REPORT = """# Improve Report
{provenance}
## Findings

{table}

## Cleanup pressure

- Subtractive packages (delete/reuse/consolidate): {subtractive}
- Neutral or unknown packages: {neutral}
- Additive packages: {shapes[additive]}

## Services

{services}

## Top offenders

{offenders}

## Stacks

{stacks}

## What ran

- Read-only repository reconnaissance
- Read-only audits across {categories} categories ({effort} effort)

## What was not audited

- {scope}
{coverage}

### Failed audit assignments

{failed}

## Audit filtering

- Findings without `path:line` evidence discarded: {counts[discarded_no_evidence]}
- Findings rejected during vetting: {counts[rejected]}
- Findings dropped without a usable vet verdict: {counts[undecided]}
- Findings prefiltered by System 1 triage: {counts[system1_prefiltered]}
- Non-HIGH-confidence findings dropped by tier: {counts[dropped_low_confidence]}
- Lowest-leverage findings dropped by tier cap: {counts[dropped_by_cap]}
- Previously rejected findings suppressed: {counts[previously_rejected]}

## Plan writing

{plans}

## GitHub issues

{publication}
"""


def _offenders(findings: Sequence[Finding]) -> str:
    owners: dict[str, float] = defaultdict(float)
    for item in findings:
        for owner in dict.fromkeys([*item.services, *([item.partition] if item.partition else [])]):
            owners[owner] += item.leverage
    return "\n".join(f"- **{name}** — summed leverage {total:.2f}" for name, total in
                     sorted(owners.items(), key=lambda item: (-item[1], item[0]))) or "- No findings were located."


def _scope_line(state: ImproveState) -> str:
    if not state.scope:
        return "No explicit service scope slicing was requested."
    unaudited = [service for service in state.recon.all_services if service not in state.recon.services]
    return f"Service scope `{state.scope}`; not audited: " + (", ".join(f"`{s.name}`" for s in unaudited) or "none")


def render_report(state: ImproveState, *, run_id: str | None) -> str:
    """The operator report: findings, pressure, coverage truthfully incomplete, filtering, plans and issues."""
    provenance, recon, result = f"\nDaydream run: `{run_id}`\n" if run_id else "", state.recon, state.result
    if state.description is not None:
        return (f"# Improve Report\n{provenance}\n## What ran\n\n- Read-only repository reconnaissance\n"
                f"- Targeted plan writing from the supplied description\n\n## Plan writing\n\n{_plans(state)}\n\n"
                f"## GitHub issues\n\n{_publication(result.publication)}\n")
    shapes = Counter(item.change_shape for item in result.findings)
    return _REPORT.format(
        provenance=provenance, table=_report_table(result.findings, branch=state.focus == "branch"), shapes=shapes,
        subtractive=shapes["delete"] + shapes["reuse"] + shapes["consolidate"],
        neutral=shapes["neutral"] + shapes["unknown"], offenders=_offenders(result.findings),
        services="\n".join(f"- **{s.name}** — `{s.root.as_posix()}`" for s in recon.services)
        or "- No service roots detected.",
        stacks="\n".join(f"- **{stack.stack_name}**" for stack in recon.stacks) or "- No stacks detected.",
        categories=len(result.categories), effort=state.effort, scope=_scope_line(state), coverage=_coverage(state),
        failed="\n".join(f"- **{key.replace(':', ' / ')}** — {reason}" for key, reason in
                         sorted(result.failed_assignments.items())) or "- None.",
        counts=Counter(result.counts), plans=_plans(state), publication=_publication(result.publication))
