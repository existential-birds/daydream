"""Category audits over owned partition groups, grounding, System 1 triage, xhigh vetting, work packages.

Every finding must cite confined ``path:line`` evidence the host re-reads; vetting fails
closed (no verdict, no finding); and confirmed rejections persist in the plan index.
"""

from __future__ import annotations

import contextlib
import hashlib
import json
import re
import tempfile
from collections import defaultdict
from functools import partial
from pathlib import Path
from typing import TYPE_CHECKING, Any

import anyio
from pydantic import ValidationError

from daydream.agent import console, run_agent
from daydream.backends import effective_fanout_concurrency
from daydream.diff_parser import iter_diff_blocks
from daydream.evidence.lifecycle import phase_scope
from daydream.evidence.models import DaydreamPhase
from daydream.first_message_context import extract_claim_enclosing_source
from daydream.git.models import GitlinkPath
from daydream.git.worktree_state import snapshot_index_paths
from daydream.output_schema import strict_model_schema
from daydream.prompt_budget import prepare_sanctioned_inputs
from daydream.redaction import redact_value
from daydream.repository_paths import git_observed_path_is_confined, strip_dot_slash
from daydream.run_session import Stop
from daydream.system1 import NoulQuestion, ScoreQuestion, usable, with_injection_guard
from daydream.system1_clients import resolve_system1_client
from daydream.ui import print_error
from daydream_improve.models import (
    AUDIT_CATEGORIES,
    AuditFinding,
    AuditFindings,
    Finding,
    Rejection,
    VetVerdict,
    VetVerdicts,
    digest,
    member_id,
    normalize_title,
)
from daydream_improve.plans import save_index
from daydream_improve.prompts import build_audit_prompt, build_vet_prompt
from daydream_improve.recon import read_source
from daydream_improve.state import fanout_phase

if TYPE_CHECKING:
    from collections.abc import Sequence

    from daydream.backends import Backend
    from daydream.system1 import Decided
    from daydream_improve.models import EffortTier
    from daydream_improve.recon import PartitionGroup
    from daydream_improve.state import ImproveState

_EVIDENCE = re.compile(r"^`?(.+?):(\d+)(?::(\d+))?(?:`|\b)")
_REUSE_TARGET = re.compile(r"^(?:repo:[^#\s]+#\S+|stdlib:\S+|dep:[^:\s]+:\S+)$")
MANIFEST_INLINE_MAX_BYTES = 8192
MANIFEST_MAX_BYTES = 1_048_576
VET_BATCH_MAX_FINDINGS = 20
PACKAGE_MAX_MEMBERS = 5
PACKAGE_MAX_PATHS = 8
_CORRECTABLE = ("impact", "effort", "risk", "confidence", "path", "line", "maintenance_signals", "change_shape",
                "provenance")


def resolve_categories(tier: EffortTier, focus: str | None) -> tuple[str, ...]:
    """A single-category focus narrows the audit; otherwise the tier's categories, else all."""
    if focus in {"security", "performance", "tests"}:
        return (focus,)
    return tier.categories or AUDIT_CATEGORIES


def _reuse_target(value: str | None) -> str | None:
    return value if value is not None and _REUSE_TARGET.fullmatch(value) else None


def _evidence_paths(repo: Path, evidence: Sequence[str]) -> list[str] | None:
    """Every entry must anchor an existing line range in a confined file; else the finding is ungrounded."""
    paths = []
    for entry in evidence:
        match = _EVIDENCE.match(entry.strip())
        source = None if match is None else read_source(repo, match.group(1).strip("`"))
        if match is None or source is None:
            return None
        start, end = int(match.group(2)), int(match.group(3) or match.group(2))
        if not 1 <= start <= end <= len(source.splitlines()):
            return None
        paths.append(strip_dot_slash(match.group(1).strip("`")))
    return paths or None


def ground(raw: AuditFinding, category: str, state: ImproveState) -> Finding | None:
    """Stamp a grounded finding with its category, owning partition, services and member identity."""
    paths = _evidence_paths(state.audit_repo, raw.evidence)
    if paths is None:
        return None
    partitions = sorted(state.coverage.partitions if state.coverage else (), key=lambda part: -len(part.root))
    owner = next((part.name for part in partitions if part.root == "." or paths[0].startswith(f"{part.root}/")), None)
    base = raw.model_copy(update={
        "category": category, "reuse_target": _reuse_target(raw.reuse_target),
        "maintenance_signals": list(dict.fromkeys(raw.maintenance_signals)),
        "provenance": raw.provenance if state.focus == "branch" else None})
    identity = member_id(base)
    services = [service.name for service in state.services if any(service.contains(path) for path in paths)]
    return Finding(**base.model_dump(), id=identity, member_ids=[identity], partition=owner, services=services)


def _manifest(state: ImproveState, group: PartitionGroup, deleted: frozenset[str], spill: Path) -> dict[str, Any]:
    """Persist one bounded ownership manifest; one too large to inline spills to a snapshot file."""
    repo, files = state.audit_repo, group.primary_files
    candidates = [path for path in files if path not in deleted and not (repo / path).is_file()]
    references = {entry.path: entry.digest for entry in snapshot_index_paths(repo, candidates)
                  if isinstance(entry, GitlinkPath)}
    state.submodules.update(references)
    for path in files:
        if (not git_observed_path_is_confined(repo, path, allow_leaf_symlink=True)
                or not (repo / path).resolve().is_relative_to(repo.resolve())
                or (path not in deleted and path not in references and not (repo / path).is_file())):
            raise ValueError("primary manifest contains an unreadable repository path")
    payload: dict[str, Any] = {"primary_files": [path for path in files if path not in deleted | references.keys()]}
    if removed := sorted(set(files) & deleted):
        payload["deleted_files"] = removed
    if linked := sorted(set(files) & references.keys() - deleted):
        payload["submodule_references"] = [{"path": path, "commit": references[path]} for path in linked]
    # ASCII escapes keep unusual tracked names as data; one path per line survives paginated reads.
    text = json.dumps(payload, ensure_ascii=True, separators=(",", ":")).replace("<", "\\u003c") + "\n"
    spilled = len(text) > MANIFEST_INLINE_MAX_BYTES
    if spilled:
        text = json.dumps(payload, ensure_ascii=True, indent=2).replace("<", "\\u003c") + "\n"
    if len(text) > MANIFEST_MAX_BYTES:
        raise ValueError("primary manifest exceeds the byte limit")
    durable = state.improve_dir / "primary-manifests"
    durable.mkdir(exist_ok=True)
    (durable / f"{group.name}.json").write_text(text, encoding="utf-8")
    if not spilled:
        return payload
    with (spill / f"{group.name}.json").open("x", encoding="utf-8") as stream:
        stream.write(text)
    return {"path": (spill / f"{group.name}.json").relative_to(repo).as_posix(),
            "sha256": hashlib.sha256(text.encode()).hexdigest(), "file_count": len(files),
            "line_count": text.count("\n")}


def _prepare_manifests(state: ImproveState, spill: Path, inputs: Path) -> dict[str, Path | str]:
    """Each group's sanctioned descriptor file, or the error that fails only that group's assignments."""
    deletions: set[str] = set()
    surviving: set[str] = set()
    for path, block in iter_diff_blocks(state.branch_diff or ""):
        removed = "\n+++ /dev/null\n" in block or "\ndeleted file mode " in block
        (deletions if removed else surviving).add(path)
    deleted = frozenset(deletions - surviving)  # a type change also emits a surviving block
    prepared: dict[str, Path | str] = {}
    for group in state.groups:
        try:
            manifest = _manifest(state, group, deleted, spill)
        except Exception as exc:  # noqa: BLE001 - fails only this group's assignments
            prepared[group.name] = f"{type(exc).__name__}: {exc}"
            continue
        descriptor = inputs / f"primary-input-{group.name}.txt"
        encoded = json.dumps(manifest, ensure_ascii=True, separators=(",", ":")).replace("<", "\\u003c")
        descriptor.write_text(f"<primary_manifest>\n{encoded}\n</primary_manifest>", encoding="utf-8")
        prepared[group.name] = descriptor
    return prepared


def _scope_note(state: ImproveState, group: PartitionGroup) -> str:
    note = f"Audit the {group.stack} stack in this group."
    if state.scope:
        note += (f"\nService scope slice: `{state.scope}`. Slicing bounds where you search, never what you may "
                 "read; cross-service boundary findings (traffic and data flow between services) remain in scope.")
    if state.focus == "branch":
        note += ("\nThis is a branch-focused audit. Limit findings to the changed-file scope above. Tag every finding "
                 '`provenance: "introduced"` when the supplied diff is evidence that the branch introduced it; '
                 f'otherwise `provenance: "inherited"`.\nMerge-base diff:\n```diff\n{state.branch_diff}\n```')
    return note


def _parse(model: type[AuditFinding] | type[VetVerdict], output: object, key: str) -> list[Any]:
    """Validate each item independently so one malformed item cannot discard its siblings."""
    items = output.get(key) if isinstance(output, dict) else None
    parsed = []
    for item in items if isinstance(items, list) else []:
        with contextlib.suppress(ValidationError):
            parsed.append(model.model_validate(redact_value(item)))
    return parsed


async def _audit(state: ImproveState, backend: Backend, category: str, group: PartitionGroup,
                 descriptor: Path | str) -> list[AuditFinding]:
    if isinstance(descriptor, str):
        raise RuntimeError(descriptor)  # noqa: TRY004 - a preparation failure, reported as this assignment's
    group_text = json.dumps({"name": group.name, "stack": group.stack, "file_count": len(group.primary_files),
                             "partitions": [{"name": part.name, "root": part.root, "file_count": len(part.files),
                                             "service": part.service} for part in group.partitions]}, indent=2)
    prompt = build_audit_prompt(
        category=category, strategy=state.strategy(f"improve.audit.{category}"), recon=state.recon_summary(),
        assignment=(f"Assigned group:\n```json\n{group_text}\n```\n", _scope_note(state, group)),
        cwd=state.audit_repo, tier=state.tier)
    inputs = prepare_sanctioned_inputs(backend, state.audit_repo, {"primary_manifest": descriptor}, read_only=True)
    output = (await run_agent(backend, state.audit_repo, prompt, phase=DaydreamPhase.AUDIT,
                              output_schema=strict_model_schema(AuditFindings), read_only=True, persist_session=False,
                              sanctioned_inputs=inputs)).output
    return _parse(AuditFinding, output, "findings")


def _cap(findings: list[Finding], limit: int | None, counts: dict[str, int]) -> list[Finding]:
    ordered = sorted(findings, key=Finding.rank)
    counts["dropped_by_cap"] += max(0, len(ordered) - limit) if limit is not None else 0
    return ordered[:limit]


async def step_audit(state: ImproveState) -> Stop | None:
    """Fan out every category over every owned group, then keep grounded, tier-eligible findings."""
    state.categories = resolve_categories(state.tier, state.focus)
    assignments = [(category, group) for category in state.categories for group in state.groups]
    backend = state.session.backend_for("audit")
    with (tempfile.TemporaryDirectory(prefix=".daydream-audit-inputs-", dir=state.audit_repo) as spill,
          tempfile.TemporaryDirectory(prefix="primary-inputs-", dir=state.improve_dir) as inputs):
        descriptors = _prepare_manifests(state, Path(spill), Path(inputs))
        jobs = [(f"audit-{category}-{group.name}", partial(_audit, state, backend, category, group,
                                                           descriptors[group.name])) for category, group in assignments]
        results = await fanout_phase(DaydreamPhase.AUDIT, jobs,
                                     limit=effective_fanout_concurrency(state.tier.max_concurrency, backend))
    state.failed_assignments = {f"{category}:{group.name}": result
                                for (category, group), result in zip(assignments, results, strict=True)
                                if isinstance(result, str)}
    assert state.coverage is not None  # recon planned coverage before any audit
    state.write("coverage.json", state.coverage.ledger(state.categories, state.failed_assignments, state.submodules),
                phase=DaydreamPhase.AUDIT)
    counts = state.counts
    counts.update(discarded_no_evidence=0, dropped_low_confidence=0, dropped_by_cap=0)
    per_group: dict[str, list[Finding]] = defaultdict(list)
    seen: set[str] = set()
    for (category, group), result in zip(assignments, results, strict=True):
        for raw in [] if isinstance(result, str) else result:
            finding = ground(raw, category, state)
            if finding is None:
                counts["discarded_no_evidence"] += 1
            elif state.tier.high_confidence_only and finding.confidence != "HIGH":
                counts["dropped_low_confidence"] += 1
            elif finding.id not in seen:  # lenses can rediscover one defect; the first assignment keeps it
                seen.add(finding.id)
                per_group[group.name].append(finding)
    # Cap per group first so one noisy group cannot consume the whole tier budget.
    state.findings = _cap([finding for group in state.groups
                           for finding in _cap(per_group[group.name], state.tier.max_findings, counts)],
                          state.tier.max_findings, counts)
    state.write("audit-findings.json", {"categories_run": list(state.categories),
                                        "failed": dict(sorted(state.failed_assignments.items())),
                                        "findings": [finding.model_dump() for finding in state.findings]},
                phase=DaydreamPhase.AUDIT)
    if assignments and len(state.failed_assignments) == len(assignments):
        print_error(console, "Improve audit failed", "every audit assignment failed")
        return Stop(1)
    return None


_TRIAGE_QUESTIONS = with_injection_guard({
    "speculative_noise": NoulQuestion(
        "Is this audit candidate clearly speculative, purely stylistic/nitpicky, or unsupported by the cited "
        "source excerpt?",
        "Clearly speculative, stylistic preference without real failure mode, or contradicted by the cited "
        "source excerpt.",
        "Plausible, concrete maintainability, correctness, security, or performance issue warranting deep "
        "verification."),
    "concrete_impact": ScoreQuestion([
        "Noise or unsupported speculation", "Minimal/cosmetic impact only", "Moderate localized improvement",
        "Strong concrete issue with clear trigger", "High-leverage correctness, security, or architectural risk",
    ], "Rate the concrete engineering impact and trigger strength of this audit candidate."),
})
PREFILTER_IMPACT_MAX = 1.0


def _triage_key(decided: Decided | None, index: int) -> tuple[float, float, int]:
    """Unscored candidates first (they need vetting most), then highest impact, then least noise."""
    if decided is None:
        return (-5.0, 0.0, index)
    impact, noise = decided.score("concrete_impact"), decided.noul("speculative_noise")
    return (-(2.0 if impact is None else impact.score), 0.5 if noise is None else noise, index)


async def triage(state: ImproveState, candidates: list[Finding]) -> list[Finding]:
    """System 1 orders candidates for vetting; the opt-in prefilter records clear noise and never vets it.

    Reads only bounded excerpts confined to the snapshot and fails open to the original order.
    """
    client = resolve_system1_client() if candidates else None
    ready = client.with_remaining_budget() if client is not None else None
    if ready is None:
        return candidates
    repo, gates = state.audit_repo, ready.config.gates
    async with phase_scope(DaydreamPhase.VET, stage="system1-vet-triage"):
        states = await anyio.to_thread.run_sync(lambda: [{
            **finding.model_dump(include={"category", "title", "path", "line", "confidence", "body", "evidence"}),
            "source_excerpt": extract_claim_enclosing_source(repo, finding.path, finding.line, radius=20,
                                                             max_bytes=3072)} for finding in candidates])
        outcomes = await ready.evaluate_many([(entry, _TRIAGE_QUESTIONS) for entry in states],
                                             phase=DaydreamPhase.VET, session_id=state.session.work.run_id)
    keyed, prefiltered = [], []
    for index, (finding, outcome) in enumerate(zip(candidates, outcomes, strict=True)):
        decided = usable(outcome)
        noise = None if decided is None else decided.noul("speculative_noise")
        impact = None if decided is None else decided.score("concrete_impact")
        if (decided is not None and gates.improve_prefilter and noise is not None and impact is not None
                and noise >= gates.improve_reject_threshold and impact.score <= PREFILTER_IMPACT_MAX):
            prefiltered.append({"id": finding.id, "title": finding.title, "path": finding.path,
                                "p_noise": round(noise, 4), "concrete_impact": round(impact.score, 4),
                                "threshold": gates.improve_reject_threshold, "model": decided.response.model})
        else:
            keyed.append((_triage_key(decided, index), finding))
    if prefiltered:
        state.write("vet-system1-prefilter.json", {"prefiltered": prefiltered}, phase=DaydreamPhase.VET)
    state.counts["system1_prefiltered"] = len(prefiltered)
    return [finding for _, finding in sorted(keyed, key=lambda item: item[0])]


def _relocate(state: ImproveState, finding: Finding) -> Finding | None:
    """Point the primary evidence at a vetted location correction, then ground it again."""
    evidence = list(finding.evidence)
    for index, entry in enumerate(evidence):
        if (match := _EVIDENCE.match(entry.strip())) is not None:
            location = f"{finding.path}:{finding.line if finding.line is not None else match.group(2)}"
            evidence[index] = (f"`{location}`" if entry.lstrip().startswith("`") else location) + \
                entry.strip()[match.end():]
            break
    raw = AuditFinding(**finding.model_dump(include=set(AuditFinding.model_fields)) | {"evidence": evidence})
    return ground(raw, finding.category, state)


def _correct(state: ImproveState, finding: Finding, verdict: VetVerdict, *, branch: bool) -> Finding | None:
    """Apply a keep verdict's corrections; a moved location is re-grounded or the finding is dropped."""
    update = {name: value for name in _CORRECTABLE if (value := getattr(verdict, name)) is not None}
    # Unlike the other corrections, null is meaningful here: it retracts an audit-time reuse target.
    update["reuse_target"] = _reuse_target(verdict.reuse_target)
    update["provenance"] = (update.get("provenance") or finding.provenance or "inherited") if branch else None
    corrected = finding.model_copy(update=update)
    return _relocate(state, corrected) if "path" in update or "line" in update else corrected


def _apply(state: ImproveState, batch: Sequence[Finding], output: object) -> tuple[list[Finding], list[Rejection],
                                                                                   bool]:
    """Match 1-based ``vet_id`` verdicts; a missing verdict drops its finding, never keeps it."""
    verdicts = {verdict.vet_id: verdict for verdict in _parse(VetVerdict, output, "verdicts")}
    branch = state.focus == "branch"
    kept, rejected = [], []
    for vet_id, finding in enumerate(batch, start=1):
        verdict = verdicts.get(vet_id)
        if verdict is None:
            continue
        if not verdict.keep:
            rejected.append(Rejection(id=finding.id, title=finding.title, path=finding.path,
                                      reason=verdict.reason or "vet rejected finding",
                                      rejected_at=state.session.work.head_sha))
            continue
        corrected = _correct(state, finding, verdict, branch=branch)
        kept.extend([corrected] if corrected is not None else [])
    return kept, rejected, set(verdicts) != set(range(1, len(batch) + 1))


async def _vet(state: ImproveState, backend: Backend, batch: list[Finding]) -> tuple[list[Finding], list[Rejection],
                                                                                      bool]:
    prompt = build_vet_prompt(strategy=state.strategy("improve.vetting"), findings=batch, cwd=state.audit_repo,
                              branch_diff=state.branch_diff if state.focus == "branch" else None)
    output = (await run_agent(backend, state.audit_repo, prompt, phase=DaydreamPhase.VET,
                              output_schema=strict_model_schema(VetVerdicts), read_only=True,
                              persist_session=False)).output
    return _apply(state, batch, output)


async def step_vet(state: ImproveState) -> Stop | None:
    """Re-verify every new candidate in bounded per-category batches and persist confirmed rejections."""
    previous = {rejection.id for rejection in state.index.rejected}
    candidates = [finding for finding in state.findings if finding.id not in previous]
    state.counts["previously_rejected"] = len(state.findings) - len(candidates)
    candidates = await triage(state, candidates)
    by_category: dict[str, list[Finding]] = defaultdict(list)
    for finding in candidates:
        by_category[finding.category].append(finding)
    batches = [(category, members[offset:offset + VET_BATCH_MAX_FINDINGS])
               for category, members in by_category.items()
               for offset in range(0, len(members), VET_BATCH_MAX_FINDINGS)]
    backend = state.session.backend_for("vet")
    results = await fanout_phase(
        DaydreamPhase.VET, [(f"vet-{category}-{index:02d}", partial(_vet, state, backend, batch))
                            for index, (category, batch) in enumerate(batches)],
        limit=effective_fanout_concurrency(state.tier.max_concurrency, backend), incomplete=lambda result: result[2])
    kept = [finding for result in results if not isinstance(result, str) for finding in result[0]]
    rejected = [entry for result in results if not isinstance(result, str) for entry in result[1]]
    state.index = state.index.model_copy(update={"rejected": [*state.index.rejected, *rejected]})
    if rejected:
        save_index(state)
    state.findings = sorted(package(kept), key=Finding.rank)
    state.counts.update(rejected=len(rejected), undecided=len(candidates) - len(kept) - len(rejected))
    state.write("vetted-findings.json", {"findings": [finding.model_dump() for finding in state.findings]},
                phase=DaydreamPhase.VET)
    if candidates and state.counts["undecided"] == len(candidates):
        print_error(console, "Improve vetting failed", "no audit finding received a usable vet verdict")
        return Stop(1)
    return None


def _bigrams(title: str) -> set[str]:
    text = normalize_title(title)
    return {text[i:i + 2] for i in range(len(text) - 1)} if len(text) > 1 else {text} - {""}


def _compatible(left: Finding, right: Finding) -> bool:
    """Two findings form one coherent implementation unit: one reuse migration, or a corroborated similar title."""
    if left.reuse_target and right.reuse_target:
        return left.reuse_target.casefold() == right.reuse_target.casefold()
    a, b = _bigrams(left.title), _bigrams(right.title)
    similarity = len(a & b) / len(a | b) if a and b else 0.0
    corroborated = left.path == right.path or bool(set(left.maintenance_signals) & set(right.maintenance_signals))
    localities = {*left.services, left.partition} - {None}, {*right.services, right.partition} - {None}
    distinct = bool(localities[0] and localities[1] and not localities[0] & localities[1])
    if left.category == right.category and similarity >= 0.5:
        return corroborated or distinct
    return similarity >= 0.7 and corroborated


def _merge(members: list[Finding]) -> Finding:
    """One package: the strongest member's prose, conservative axes, and every member's identity."""
    lead = members[0]
    if len(members) == 1:
        return lead
    order = {"LOW": 0, "MED": 1, "HIGH": 2}
    shapes = {member.change_shape for member in members}
    shape = next(iter(shapes)) if len(shapes) == 1 else next(
        (candidate for candidate in ("additive", "unknown", "neutral") if candidate in shapes), "consolidate")
    units = sum({"S": 1, "M": 2, "L": 3}[member.effort] for member in members)
    targets = {member.reuse_target for member in members} - {None}
    locations = "\n".join(f"- `{member.path}:{member.line}` — {member.title}" for member in members)
    member_ids = sorted(identity for member in members for identity in member.member_ids)
    return lead.model_copy(update={
        "id": "p-" + digest(member_ids)[:40], "member_ids": member_ids,
        "body": f"{lead.body.rstrip()}\n\nCombined work-package locations:\n{locations}",
        "evidence": sorted({entry for member in members for entry in member.evidence}),
        "services": sorted({service for member in members for service in member.services}),
        "maintenance_signals": sorted({signal for member in members for signal in member.maintenance_signals}),
        "reuse_target": next(iter(targets)) if len(targets) == 1 else None, "change_shape": shape,
        "impact": max((member.impact for member in members), key=order.__getitem__),
        "risk": max((member.risk for member in members), key=order.__getitem__),
        "confidence": min((member.confidence for member in members), key=order.__getitem__),
        "effort": "S" if units <= 1 else "M" if units <= 3 else "L"})


def package(findings: Sequence[Finding]) -> list[Finding]:
    """Issue-sized work packages: each member is compatible with every other, never transitively bridged."""
    groups: list[list[Finding]] = []
    for finding in sorted(findings, key=lambda item: (*item.rank(), item.id)):
        target = next((group for group in groups if len(group) < PACKAGE_MAX_MEMBERS
                       and len({member.path for member in [*group, finding]}) <= PACKAGE_MAX_PATHS
                       and all(_compatible(finding, member) for member in group)), None)
        if target is None:
            groups.append([finding])
        else:
            target.append(finding)
    return [_merge(group) for group in groups]
