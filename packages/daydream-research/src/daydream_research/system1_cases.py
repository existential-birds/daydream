"""Shadow calibration cases replayed from archived review runs or frozen ``LocalRecordStore`` snapshots.

Each case carries the live System 1 wire state built by ``daydream.system1_triage`` /
``daydream.system1_cross``, its ground truth, and its data-side gate eligibility.
"""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from typing import TYPE_CHECKING, Any

from daydream.diff_parser import iter_diff_blocks
from daydream.prompt_budget import truncate_utf8_to_budget
from daydream.repo_config import StrictModel
from daydream.system1 import path_is_hard_denied
from daydream.system1_cross import CROSS_SUMMARY_DIFF_PER_BATCH_BYTES, build_cross_assignment_state
from daydream.system1_triage import build_claim_triage_state
from daydream_research.store import LocalRecordStore

if TYPE_CHECKING:
    from pathlib import Path


class ShadowCase(StrictModel):
    """One replayable System 1 question: the live wire state, its ground truth, and data-side eligibility.

    ``gateable`` is False for hard-denied target paths and for cross-assignment boundaries with
    unfinished targets or recorded cross-batch import edges, which live gating never skips.
    """

    run_id: str
    state: dict[str, Any]
    positive: bool
    gateable: bool = True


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


def _target_cases(run_id: str, diff_by_file: Mapping[str, str], confirmed_files: set[str]) -> list[ShadowCase]:
    cases: list[ShadowCase] = []
    for path, block in sorted(diff_by_file.items()):
        lines = block.splitlines()
        if any(ln.startswith("Binary files ") for ln in lines) and not any(ln.startswith("@@ ") for ln in lines):
            continue
        cases.append(
            ShadowCase(
                run_id=run_id,
                state={"path": path, "diff": block},
                positive=path in confirmed_files,
                gateable=not path_is_hard_denied(path),
            )
        )
    return cases


def _claim_cases(run_id: str, claims: Sequence[Mapping[str, Any]], diff_by_file: Mapping[str, str]) -> list[ShadowCase]:
    cases: list[ShadowCase] = []
    for claim in claims:
        disposition = claim.get("disposition")
        if disposition not in ("confirmed", "rejected"):
            continue
        payload = claim.get("payload") or {}
        cited_diff = diff_by_file.get(str(payload.get("file") or ""), "")
        state = build_claim_triage_state({"title": claim.get("title"), "payload": payload}, cited_diff=cited_diff)
        cases.append(ShadowCase(run_id=run_id, state=state, positive=disposition == "confirmed"))
    return cases


def _cross_case(run_id: str, sealed: Mapping[str, Any], diff_by_file: Mapping[str, str]) -> ShadowCase:
    """Replay the decomposed run's discovery batches as the live PR-level cross-assignment state."""
    attempts = _records(sealed.get("attempts"))
    attempt_kind = {str(a.get("attempt_id")): str(a.get("kind")) for a in attempts}
    targets = _records(sealed.get("targets"))
    target_file = {str(t["target_id"]): str(t["file"]) for t in targets if t.get("target_id") and t.get("file")}
    batch_files = [
        list(dict.fromkeys(target_file.get(str(tid), str(tid)) for tid in (a.get("targets") or [])))
        for a in attempts
        if a.get("kind") == "discovery"
    ]
    batch_excerpts = [
        truncate_utf8_to_budget(
            "\n".join(diff_by_file[f] for f in files if f in diff_by_file), CROSS_SUMMARY_DIFF_PER_BATCH_BYTES
        )
        for files in batch_files
    ]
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
        state=build_cross_assignment_state(batch_files, batch_excerpts, {}, local_claims),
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
    diff_by_file = _diff_blocks_by_file(diff_path.read_text(encoding="utf-8")) if diff_path is not None else {}
    confirmed_files = {
        item["payload"]["file"]
        for item in _records(sealed.get("findings"))
        if isinstance(item.get("payload"), Mapping) and item["payload"].get("file")
    }
    decomposed = ((sealed.get("settings") or {}).get("assignment_policy") or {}).get("decomposed")
    return ShadowDataset(
        run_ids=(run_id,),
        targets=tuple(_target_cases(run_id, diff_by_file, confirmed_files)),
        claims=tuple(_claim_cases(run_id, _records(sealed.get("claims")), diff_by_file)),
        cross_assignments=(_cross_case(run_id, sealed, diff_by_file),) if decomposed else (),
    )


def load_shadow_cases_from_runs(paths: Sequence[Path]) -> ShadowDataset:
    """Extract target, claim, and cross-assignment calibration cases from archived review runs."""
    return ShadowDataset.merge([_load_run(run_dir) for run_dir in discover_run_dirs(paths)])


def load_shadow_cases_from_store(store_dir: Path, snapshot_id: str) -> ShadowDataset:
    """Extract target shadow cases from a frozen ``LocalRecordStore`` snapshot."""
    datasets: list[ShadowDataset] = []
    for run in LocalRecordStore(store_dir).read_snapshot(snapshot_id).runs:
        task_ev = run.get("original_task") or {}
        findings_ev = run.get("findings") or {}
        if task_ev.get("status") != "available" or findings_ev.get("status") != "available":
            continue
        diff_text = (task_ev.get("value") or {}).get("diff")
        if not isinstance(diff_text, str) or not diff_text.strip():
            continue
        run_id = str(run["run_id"])
        items = _records((findings_ev.get("value") or {}).get("items"))
        confirmed_files = {str(item["file"]) for item in items if item.get("file")}
        targets = _target_cases(run_id, _diff_blocks_by_file(diff_text), confirmed_files)
        datasets.append(ShadowDataset(run_ids=(run_id,), targets=tuple(targets)))
    return ShadowDataset.merge(datasets)
