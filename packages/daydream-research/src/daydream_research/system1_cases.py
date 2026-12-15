"""Shadow calibration cases replayed from archived review runs or frozen ``LocalRecordStore`` snapshots.

Replay inputs stay separate from labels and recorded probabilities. A harvested finding judgment
never changes the System 2 decision used in a gate's threshold sweep.
"""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from pydantic import ValidationError

from daydream.committed_review_model import HOST_SYSTEM1_ATTEMPT
from daydream.diff_parser import iter_diff_blocks
from daydream.first_message_context import claim_context
from daydream.prompt_budget import truncate_utf8_to_budget
from daydream.repo_config import StrictModel
from daydream.repository_paths import path_is_hard_denied
from daydream.review_stage_inputs import plan_targets
from daydream.run_record.model import evidence_document_view
from daydream.system1 import Probability
from daydream.system1_triage import (
    CROSS_SUMMARY_DIFF_PER_BATCH_BYTES,
    build_claim_triage_state,
    build_cross_assignment_state,
)
from daydream_research.store import LocalRecordStore
from daydream_research.training.record_evidence import section_value, sessions_from_snapshot

_HOST_PRE_SKIP_STATUSES = frozenset({"host_binary", "host_non_behavioral", "host_cached_unchanged"})


class Prediction(StrictModel):
    """A gate probability and the conditions other than the threshold that govern eligibility."""

    model: str
    probability: Probability
    eligible: bool
    injection_flagged: bool


def _prediction(meta: Mapping[str, Any], row: Mapping[str, Any], field: str) -> Prediction | None:
    probability = row.get(field)
    model = meta.get("requested_model") or meta.get("model")
    if probability is None or not model:
        return None
    reasons = row.get("reasons", [])
    try:
        return Prediction(model=model, probability=probability, injection_flagged=row.get("injection_flagged", False),
                          eligible=isinstance(reasons, list) and all(
                              reason in ("gate_disabled", "below_threshold") for reason in reasons))
    except ValidationError:
        # Optional score metadata can be redacted independently of otherwise usable replay inputs.
        return None


class ShadowCase(StrictModel):
    """One replayable System 1 question: the live wire state, its ground truth, and data-side eligibility.

    Host-pre-skipped target files (``host_binary``, ``host_non_behavioral`` and ``host_cached_unchanged``)
    are omitted because live System 1 target triage never receives them; ``gateable`` is False for
    hard-denied target paths and for cross-assignment boundaries with unfinished targets or recorded
    cross-batch import edges, which live gating never skips.
    """

    run_id: str
    state: dict[str, Any]
    positive: bool
    gateable: bool = True
    recorded: Prediction | None = None
    outcome: str | None = None


class ShadowDataset(StrictModel):
    run_ids: tuple[str, ...] = ()
    targets: tuple[ShadowCase, ...] = ()
    claims: tuple[ShadowCase, ...] = ()
    cross_assignments: tuple[ShadowCase, ...] = ()

    @classmethod
    def merge(cls, datasets: Sequence[ShadowDataset]) -> ShadowDataset:
        return cls(
            run_ids=tuple(r for ds in datasets for r in ds.run_ids),
            targets=tuple(t for ds in datasets for t in ds.targets),
            claims=tuple(c for ds in datasets for c in ds.claims),
            cross_assignments=tuple(x for ds in datasets for x in ds.cross_assignments),
        )


def _records(value: object) -> list[Mapping[str, Any]]:
    """Mapping entries of an archived JSON list; anything else is ignored."""
    return [item for item in value if isinstance(item, Mapping)] if isinstance(value, list) else []


def _diff_blocks_by_file(diff_text: str) -> dict[str, str]:
    blocks: dict[str, list[str]] = {}
    for path, block in iter_diff_blocks(diff_text):
        blocks.setdefault(path, []).append(block)
    return {path: "".join(parts) for path, parts in blocks.items()}


def _target_file_map(sealed: Mapping[str, Any]) -> dict[str, str]:
    return {
        str(target["target_id"]): str(target["file"])
        for target in _records(sealed.get("targets"))
        if target.get("target_id") and target.get("file")
    }


def _host_pre_skipped_files(sealed: Mapping[str, Any]) -> set[str]:
    """Files whose every recorded target decision was host-pre-skipped before System 1 triage."""
    decisions = sealed.get("decisions")
    if not isinstance(decisions, Mapping):
        return set()
    target_file = _target_file_map(sealed)
    statuses_by_file: dict[str, set[object]] = {}
    for target_id, decision in decisions.items():
        status = decision.get("status") if isinstance(decision, Mapping) else None
        statuses_by_file.setdefault(target_file.get(str(target_id), str(target_id)), set()).add(status)
    return {path for path, statuses in statuses_by_file.items() if statuses <= _HOST_PRE_SKIP_STATUSES}


def _target_cases(
    run_id: str, by_target: Mapping[str, tuple[str, str]], confirmed: set[str],
    triage: Mapping[str, Any] | None = None,
) -> tuple[ShadowCase, ...]:
    meta = triage or {}
    rows = {row["target_id"]: row for row in _records(meta.get("decisions")) if isinstance(row.get("target_id"), str)}
    return tuple(
        ShadowCase(run_id=run_id, state={"path": path, "diff": block}, positive=tid in confirmed,
                   gateable=not path_is_hard_denied(path),
                   recorded=_prediction(meta, rows.get(tid, {}), "p_non_behavioral"))
        for tid, (path, block) in by_target.items()
        if not rows or (tid in rows and rows[tid].get("decision") != "skip")
    )


def _claim_cases(
    run_id: str, claims: Sequence[Mapping[str, Any]], diff_by_file: Mapping[str, str],
    *, triage: Mapping[str, Any] | None = None, outcomes: Mapping[str, str] | None = None,
) -> list[ShadowCase]:
    cases: list[ShadowCase] = []
    meta = triage or {}
    rows = {(row["uid"], row["revision"]): row for row in _records(meta.get("decisions"))
            if isinstance(row.get("uid"), str) and type(row.get("revision")) is int}
    for claim in claims:
        disposition = claim.get("disposition")
        if disposition not in ("confirmed", "rejected"):
            continue
        verdicts = _records(claim.get("challenge_verdicts", claim.get("verdicts")))
        if any(v.get("attempt_id") == HOST_SYSTEM1_ATTEMPT and v.get("revision") == claim.get("revision")
               for v in verdicts):
            continue
        payload = claim.get("payload") or {}
        cited_diff, _ = claim_context(Path(), payload, diff_by_file, read_side=lambda _side, _path: None)
        state = build_claim_triage_state({"title": claim.get("title"), "payload": payload}, cited_diff=cited_diff)
        row = rows.get((claim.get("uid"), claim.get("revision")), {})
        cases.append(ShadowCase(run_id=run_id, state=state, positive=disposition == "confirmed",
                                recorded=_prediction(meta, row, "p_invalid"),
                                outcome=(outcomes or {}).get(claim.get("item_uid", ""))))
    return cases


def _discovery_batches(attempts: Sequence[Mapping[str, Any]], target_file: Mapping[str, str]) -> list[list[str]]:
    seen_targets: set[str] = set()
    batch_files: list[list[str]] = []
    for attempt in attempts:
        if attempt.get("kind") != "discovery":
            continue
        new_targets = [str(tid) for tid in (attempt.get("targets") or []) if str(tid) not in seen_targets]
        if new_targets:
            seen_targets.update(new_targets)
            batch_files.append(list(dict.fromkeys(target_file.get(tid, tid) for tid in new_targets)))
    return batch_files


def _cross_state(
    groups: Sequence[Sequence[tuple[str, str]]], local_claims: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    files = [list(dict.fromkeys(path for path, _ in group)) for group in groups]
    excerpts = [truncate_utf8_to_budget("\n".join(diff for _, diff in group), CROSS_SUMMARY_DIFF_PER_BATCH_BYTES)
                for group in groups]
    return build_cross_assignment_state(files, excerpts, {}, local_claims)


def _cross_case(run_id: str, sealed: Mapping[str, Any], diff_by_file: Mapping[str, str]) -> ShadowCase:
    """Replay the decomposed run's discovery batches as the live PR-level cross-assignment state."""
    attempts = _records(sealed.get("attempts"))
    attempt_kind = {str(a.get("attempt_id")): str(a.get("kind")) for a in attempts}
    batch_files = _discovery_batches(attempts, _target_file_map(sealed))
    local_claims = [
        c for c in _records(sealed.get("claims")) if attempt_kind.get(str(c.get("attempt_id"))) != "cross_assignment"
    ]
    decisions = sealed.get("decisions")
    unfinished = any(
        isinstance(d, Mapping) and d.get("status") == "not_reviewed"
        for d in (decisions.values() if isinstance(decisions, Mapping) else ())
    )
    cross_meta = (sealed.get("settings") or {}).get("system1_cross_assignment")
    edges = cross_meta.get("cross_batch_edges") if isinstance(cross_meta, Mapping) else None
    return ShadowCase(
        run_id=run_id,
        state=_cross_state([[(f, diff_by_file.get(f, "")) for f in batch] for batch in batch_files], local_claims),
        positive=any(
            attempt_kind.get(str(item.get("attempt_id"))) == "cross_assignment"
            for item in _records(sealed.get("findings"))
        ),
        gateable=not unfinished and not (type(edges) is int and edges > 0),
    )


def _find_existing(*candidates: Path) -> Path | None:
    return next((candidate for candidate in candidates if candidate.is_file()), None)


def _find_committed_review(run_dir: Path) -> Path | None:
    return _find_existing(run_dir / "deep" / "committed-review.json", run_dir / "committed-review.json")


def discover_run_dirs(paths: Sequence[Path]) -> list[Path]:
    """Resolve explicit run directories or archive roots into sorted, unique run directories."""
    found: set[Path] = set()
    for root in paths:
        resolved = root.expanduser().resolve()
        if not resolved.is_dir():
            continue
        if _find_committed_review(resolved) is not None:
            found.add(resolved)
            continue
        for match in sorted(resolved.rglob("committed-review.json")):
            found.add(match.parent.parent if match.parent.name == "deep" else match.parent)
    return sorted(found)


def _load_run(run_dir: Path) -> ShadowDataset:
    review_path = _find_committed_review(run_dir)
    if review_path is None:
        return ShadowDataset()
    sealed = json.loads(review_path.read_text(encoding="utf-8"))
    run_id = str(sealed.get("run_id") or run_dir.name)
    diff_path = _find_existing(run_dir / "diff.patch", run_dir / "committed" / "diff.patch")
    diff = diff_path.read_text(encoding="utf-8") if diff_path is not None else ""
    diff_by_file = _diff_blocks_by_file(diff)
    excluded = _host_pre_skipped_files(sealed)
    by_file = {path: (path, block) for path, block in sorted(diff_by_file.items())
               if path not in excluded and not ("\nBinary files " in block and "\n@@ " not in block)}
    confirmed_files = {
        item["payload"]["file"]
        for item in _records(sealed.get("findings"))
        if isinstance(item.get("payload"), Mapping) and item["payload"].get("file")
    }
    decomposed = ((sealed.get("settings") or {}).get("assignment_policy") or {}).get("decomposed")
    return ShadowDataset(
        run_ids=(run_id,),
        targets=_target_cases(run_id, by_file, confirmed_files),
        claims=tuple(_claim_cases(run_id, _records(sealed.get("claims")), diff_by_file)),
        cross_assignments=(_cross_case(run_id, sealed, diff_by_file),) if decomposed else (),
    )


def load_shadow_cases_from_runs(paths: Sequence[Path]) -> ShadowDataset:
    """Extract target, claim, and cross-assignment calibration cases from archived review runs."""
    return ShadowDataset.merge([_load_run(run_dir) for run_dir in discover_run_dirs(paths)])


def _dispatches(run: Mapping[str, Any]) -> tuple[list[list[object]], dict[str, str]]:
    """The root schedule also exists on snapshots predating the optional System 1 fields."""
    trajectories = section_value(run, "trajectories") or {}
    root = next((d for d in trajectories.get("documents", [])
                 if d["trajectory_id"] == trajectories["root_trajectory_id"]), None)
    if root is None:
        return [], {}
    view: dict[str, Any] = evidence_document_view(root)
    batches: list[list[object]] = []
    attempts: dict[str, str] = {}
    for event in _records(view.get("extra", {}).get("phase_events")):
        match event.get("event"), event.get("metadata"):
            case "review_plan", {"decomposed": True, "work_items": items}:
                batches = [work["targets"] for work in _records(items) if isinstance(work.get("targets"), list)]
            case "work_dispatch", {"attempt_id": str() as attempt, "kind": str() as kind}:
                attempts[attempt] = kind
            case _:
                continue
    return batches, attempts


def _store_cross(
    run: Mapping[str, Any], findings: Mapping[str, Any], claims: Sequence[Mapping[str, Any]],
    by_target: Mapping[str, tuple[str, str]],
) -> tuple[ShadowCase, ...]:
    coverage = findings.get("terminal_coverage") or {}
    phase = coverage.get("phases", {}).get("cross_assignment", {})
    meta = findings.get("system1_cross_assignment", {})
    if phase.get("noop") or phase.get("status") == "incomplete" or meta.get("action") == "noop":
        return ()
    batches, attempts = _dispatches(run)
    if not batches or "cross_assignment" not in attempts.values():
        return ()
    groups = [[by_target[t] for t in group if isinstance(t, str) and t in by_target] for group in batches]
    local = [c for c in claims if attempts.get(c.get("attempt_id", "")) in {"discovery", "follow_up"}]
    positive = any(c.get("survived") and attempts.get(c.get("attempt_id", "")) == "cross_assignment"
                   for c in claims)
    return (ShadowCase(
        run_id=run["run_id"], state=_cross_state(groups, local),
        positive=positive, recorded=_prediction(meta, meta, "p_cross_needed"),
        gateable=meta.get("import_graph_complete") is True and meta.get("cross_batch_edges") == 0
        and meta.get("unfinished_targets") == 0,
    ),)


def _confirmed_targets(findings: Mapping[str, Any], by_target: Mapping[str, tuple[str, str]]) -> set[str]:
    """Whole-file targets use the reported path. Split targets use the confirmed claim's assigned hunk IDs."""
    confirmed = {item.get("path") or item.get("file") for item in findings["items"]}
    for claim in _records(findings.get("candidate_claims")):
        if claim.get("survived"):
            # An assigned old-side source on a rename carries the old path, but its target owns the new path.
            for ref in _records(claim.get("evidence_refs")):
                tid = ref.get("target_id")
                if isinstance(tid, str) and tid in by_target and by_target[tid][0] == claim.get("file"):
                    confirmed.add(tid)
    return {target for target in confirmed if isinstance(target, str)}


def load_shadow_cases_from_store(store_dir: Path, snapshot_id: str) -> ShadowDataset:
    """Join the immutable review and the snapshot's effective, temporally eligible finding outcomes."""
    records = LocalRecordStore(store_dir).read_snapshot(snapshot_id)
    datasets: list[ShadowDataset] = []
    for run, session in zip(records.runs, sessions_from_snapshot(records), strict=True):
        task = section_value(run, "original_task") or {}
        findings = section_value(run, "findings")
        diff = task.get("diff")
        if not findings or not isinstance(diff, str) or not diff.strip():
            continue
        run_id = run["run_id"]
        by_target = {t.target_id: (t.file, block) for t, block in plan_targets(diff, task["changed_files"])
                     if not t.binary}
        blocks: dict[str, str] = {}
        for path, block in by_target.values():
            blocks[path] = blocks.get(path, "") + block
        claims = [{**c, "payload": c} for c in _records(findings.get("candidate_claims"))]
        outcomes = {r["item_uid"]: r["disposition"] for r in session["resolutions"]
                    if r["disposition"] in {"accepted", "rejected"} and not r["evidence_after_as_of"]}
        datasets.append(ShadowDataset(
            run_ids=(run_id,),
            targets=_target_cases(run_id, by_target, _confirmed_targets(findings, by_target),
                                  findings.get("system1_triage")),
            claims=tuple(_claim_cases(run_id, claims, blocks, triage=findings.get("system1_challenge_triage"),
                                      outcomes=outcomes)),
            cross_assignments=_store_cross(run, findings, claims, by_target),
        ))
    return ShadowDataset.merge(datasets)
