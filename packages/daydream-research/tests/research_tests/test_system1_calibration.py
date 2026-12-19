"""Offline System 1 shadow calibration over archived runs and frozen record snapshots."""

from __future__ import annotations

import hashlib
import json
from typing import TYPE_CHECKING, Any

import anyio
import pytest
from daydream_research.store import LocalRecordStore
from daydream_research.system1_calibration import run_shadow_calibration
from daydream_research.system1_cases import (
    ShadowCase,
    ShadowDataset,
    discover_run_dirs,
    load_shadow_cases_from_runs,
    load_shadow_cases_from_store,
)

from daydream.config import DEFAULT_SYSTEM1_MODEL
from daydream.review_stage_inputs import TARGET_MAX_BYTES, plan_targets
from daydream.review_system1 import TARGET_TRIAGE_QUESTIONS
from daydream.system1_triage import CLAIM_TRIAGE_QUESTIONS, CROSS_ASSIGNMENT_QUESTIONS
from research_tests.harness.cli import cli_main
from research_tests.harness.record_projection import append_projection_evidence, projection_run
from tests.harness.dataset import run_record
from tests.harness.fake_clock import FakeClock
from tests.harness.trajectory import portable_document
from tests.test_system1 import (
    _claim_ans,
    _claim_record,
    _noul,
    _patch_s1,
    _s1_503,
    _s1_client,
    _s1_response,
    _target_ans,
)

if TYPE_CHECKING:
    from collections.abc import Callable
    from pathlib import Path

    import httpx


def _seed_archived_run(run_dir: Path, *, run_id: str, decomposed: bool = True) -> Path:
    (run_dir / "deep").mkdir(parents=True, exist_ok=True)
    diff = (
        "diff --git a/README.md b/README.md\n"
        "--- a/README.md\n+++ b/README.md\n@@ -1,1 +1,1 @@\n-old doc\n+new doc\n"
        "diff --git a/src/auth/login.py b/src/auth/login.py\n"
        "--- a/src/auth/login.py\n+++ b/src/auth/login.py\n@@ -1,1 +1,1 @@\n-check()\n+pass\n"
        "diff --git a/src/billing.py b/src/billing.py\n"
        "--- a/src/billing.py\n+++ b/src/billing.py\n@@ -1,1 +1,1 @@\n-x = 1\n+x = 0\n"
        "diff --git a/assets/logo.png b/assets/logo.png\n"
        "Binary files a/assets/logo.png and b/assets/logo.png differ\n"
    )
    (run_dir / "diff.patch").write_text(diff, encoding="utf-8")
    confirmed_claim = {
        **_claim_record(
            f"{run_id}:claim:1",
            "src/billing.py",
            1,
            "high",
            "Division by zero in billing",
            claim="x is zero",
            trigger="call charge()",
            consequence="ZeroDivisionError",
            grounds="line 1 sets x = 0",
        ),
        "disposition": "confirmed",
        "attempt_id": "attempt:cross" if decomposed else "attempt:1",
    }
    rejected_claim = {
        **_claim_record(
            f"{run_id}:claim:2",
            "README.md",
            1,
            "low",
            "Minor doc nit",
            claim="Word choice",
            trigger="read",
            consequence="none",
            grounds="stylistic",
        ),
        "disposition": "rejected",
        "attempt_id": "attempt:1",
    }
    unresolved_claim = {
        "uid": f"{run_id}:claim:3",
        "title": "Unresolved",
        "disposition": "unresolved",
        "attempt_id": "attempt:1",
        "payload": {"file": "src/billing.py", "line": 1, "severity": "medium"},
    }
    sealed = {
        "run_id": run_id,
        "claims": [confirmed_claim, rejected_claim, unresolved_claim],
        "findings": [confirmed_claim],
        "targets": [
            {"target_id": "README.md", "file": "README.md"},
            {"target_id": "src/billing.py#0", "file": "src/billing.py"},
        ],
        "attempts": [
            {"attempt_id": "attempt:0", "kind": "discovery", "route": "one_shot_escalated",
             "targets": ["README.md", "src/billing.py#0"]},
            {"attempt_id": "attempt:1", "kind": "discovery", "targets": ["src/billing.py#0"]},
            {"attempt_id": "attempt:cross", "kind": "cross_assignment", "targets": []},
        ],
        "settings": {"assignment_policy": {"decomposed": decomposed}},
    }
    (run_dir / "deep" / "committed-review.json").write_text(json.dumps(sealed), encoding="utf-8")
    return run_dir


def _seed_archive(tmp_path: Path) -> Path:
    archive_root = tmp_path / "archive"
    _seed_archived_run(archive_root / "run-1", run_id="run-1", decomposed=True)
    _seed_archived_run(archive_root / "run-2", run_id="run-2", decomposed=False)
    return archive_root


def _request(request: httpx.Request) -> tuple[set[str], dict[str, Any]]:
    body = json.loads(request.content.decode("utf-8"))
    return set(body["questions"]), body["state"]


def _by_question(
    target: Callable[[dict[str, Any]], dict[str, Any]],
    claim: Callable[[dict[str, Any]], dict[str, Any]],
    cross: Callable[[dict[str, Any]], dict[str, Any]],
) -> Callable[[httpx.Request], httpx.Response]:
    """Answer each System 1 rubric from its wire state."""

    def handler(request: httpx.Request) -> httpx.Response:
        qkeys, state = _request(request)
        answer = {
            frozenset(TARGET_TRIAGE_QUESTIONS): target,
            frozenset(CLAIM_TRIAGE_QUESTIONS): claim,
            frozenset(CROSS_ASSIGNMENT_QUESTIONS): cross,
        }[frozenset(qkeys)]
        return _s1_response(answer(state), tokens=100, cost=0.0000042)

    return handler


def _shadow_target(state: dict[str, Any]) -> dict[str, Any]:
    if state["path"] == "README.md":
        return _target_ans(non_behavioral=0.99, cross_file=0.01, tier="mechanical", risk=0.1)
    if state["path"] == "src/auth/login.py":
        return _target_ans(non_behavioral=0.99, cross_file=0.01, tier="high_critical", risk=3.5)
    return _target_ans(non_behavioral=0.05, cross_file=0.60, tier="high_critical", risk=3.8)


def _shadow_claim(state: dict[str, Any]) -> dict[str, Any]:
    # Wire shape must match live prepare_challenge_triage (flat fields + cited_diff + enclosing_source).
    assert set(state) == {
        "title",
        "file",
        "line",
        "severity",
        "claim",
        "trigger",
        "consequence",
        "grounds",
        "cited_diff",
        "enclosing_source",
    }
    assert state["cited_diff"]
    is_nit = state["title"] == "Minor doc nit"
    return _claim_ans(invalid=0.97 if is_nit else 0.04, search=0.05, severity="low" if is_nit else "high")


def _shadow_cross(state: dict[str, Any]) -> dict[str, Any]:
    # Wire shape must match live prepare_cross_assignment_plan.
    assert set(state) == {"batches", "cross_batch_import_edges", "admitted_local_claims"}
    assert state["batches"][0]["diff_excerpt"]
    return _cross_ans(0.85)


def _cross_ans(needed: float, injection: float = 0.01) -> dict[str, Any]:
    return {"cross_boundary_needed": _noul(needed), "prompt_injection_attempt": _noul(injection)}


_shadow_handler = _by_question(_shadow_target, _shadow_claim, _shadow_cross)


def _target_case(index: int, *, positive: bool, prefix: str = "f") -> ShadowCase:
    return ShadowCase(
        run_id=f"{prefix}{index}",
        state={"path": f"{prefix}{index}.py", "diff": f"+x = {index}\n"},
        positive=positive,
    )


def _rewrite_review(run_dir: Path, **changes: object) -> None:
    review_path = run_dir / "deep" / "committed-review.json"
    review_path.write_text(json.dumps({**json.loads(review_path.read_text(encoding="utf-8")), **changes}))


def _seed_preskipped_run(run_dir: Path) -> Path:
    (run_dir / "deep").mkdir(parents=True, exist_ok=True)
    plain = ("README.md", "bin_only.dat", "cached.py", "fmt.py", "mixed.py", "s1_skip.py")
    early_hunk = "@@ -1,1 +1,120 @@\n-old\n" + "".join(f"+pad_{i:03d} = '{'x' * 55}'\n" for i in range(120))
    late_hunk = "@@ -500,1 +500,1 @@\n-safe()\n+late_bug()\n"
    billing_diff = (
        f"diff --git a/src/billing.py b/src/billing.py\n--- a/src/billing.py\n+++ b/src/billing.py\n"
        f"{early_hunk}{late_hunk}"
    )
    diff = (
        "".join(f"diff --git a/{p} b/{p}\n--- a/{p}\n+++ b/{p}\n@@ -1,1 +1,1 @@\n-a\n+b\n" for p in plain)
        + billing_diff
    )
    (run_dir / "diff.patch").write_text(diff, encoding="utf-8")
    sealed = {
        "run_id": "run-preskip",
        "targets": [
            {"target_id": "part:000001", "file": "fmt.py"},
            {"target_id": "part:000002", "file": "fmt.py"},
            {"target_id": "part:000003", "file": "mixed.py"},
            {"target_id": "part:000004", "file": "mixed.py"},
            {"target_id": "src/billing.py", "file": "src/billing.py"},
        ],
        "decisions": {
            "README.md": {"status": "host_non_behavioral", "category": "documentation"},
            "bin_only.dat": {"status": "host_binary"},
            "cached.py": {"status": "host_cached_unchanged"},
            "part:000001": {"status": "host_non_behavioral", "category": "ast_equivalent"},
            "part:000002": {"status": "host_non_behavioral", "category": "ast_equivalent"},
            "part:000003": {"status": "host_non_behavioral", "category": "ast_equivalent"},
            "part:000004": {"status": "reviewed", "reason": ""},
            "s1_skip.py": {"status": "system1_skipped"},
            "src/billing.py": {"status": "reviewed", "reason": ""},
        },
        "claims": [
            {
                **_claim_record(
                    "run-preskip:claim:1", "src/billing.py", 500, "high", "Late hunk bug",
                    claim="calls late_bug()", trigger="run", consequence="crash", grounds="line 500",
                ),
                "disposition": "confirmed",
                "attempt_id": "attempt:1",
            }
        ],
        "findings": [],
        "attempts": [],
        "settings": {"assignment_policy": {"decomposed": False}},
    }
    (run_dir / "deep" / "committed-review.json").write_text(json.dumps(sealed), encoding="utf-8")
    return run_dir


def test_shadow_inputs_load_from_archives_snapshots_and_cli(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Archived runs and frozen snapshots become live-shaped cases; the CLI validates, merges and reports them."""
    archive_root = _seed_archive(tmp_path)
    run1 = archive_root / "run-1"
    assert discover_run_dirs([archive_root, run1, tmp_path / "missing"]) == [run1, archive_root / "run-2"]
    dataset = load_shadow_cases_from_runs([archive_root])
    assert dataset.run_ids == ("run-1", "run-2")
    # Binary blocks are skipped; hard-denied auth paths load but are never gateable.
    assert (len(dataset.targets), sum(not t.gateable for t in dataset.targets), len(dataset.claims)) == (6, 2, 4)
    assert [
        (c.positive, c.gateable, [batch["files"] for batch in c.state["batches"]]) for c in dataset.cross_assignments
    ] == [(True, True, [["README.md", "src/billing.py"]])]

    # Unfinished targets or recorded cross-batch import edges make a cross-assignment boundary ungateable.
    unfinished = _seed_archived_run(tmp_path / "inelig" / "unfin", run_id="unfin")
    _rewrite_review(
        unfinished,
        findings=[],
        decisions={
            "README.md": {"status": "not_reviewed", "reason": "budget"},
            "src/billing.py#0": {"status": "reviewed", "reason": "read"},
        },
    )
    edged = _seed_archived_run(tmp_path / "inelig" / "edged", run_id="edged")
    _rewrite_review(
        edged,
        findings=[],
        settings={"assignment_policy": {"decomposed": True}, "system1_cross_assignment": {"cross_batch_edges": 2}},
    )
    cross = load_shadow_cases_from_runs([tmp_path / "inelig"]).cross_assignments
    assert [(c.run_id, c.positive, c.gateable) for c in cross] == [("edged", False, False), ("unfin", False, False)]
    # Host-pre-skipped files are omitted; mixed/reviewed/S1-skipped stay, and claims extract their cited late hunk.
    preskip_ds = load_shadow_cases_from_runs([_seed_preskipped_run(tmp_path / "preskip")])
    assert (
        [c.state["path"] for c in preskip_ds.targets],
        "+late_bug()" in preskip_ds.claims[0].state["cited_diff"],
        "+pad_000" in preskip_ds.claims[0].state["cited_diff"],
        preskip_ds.claims[0].state["enclosing_source"],
    ) == (["mixed.py", "s1_skip.py", "src/billing.py"], True, False, "")

    store = LocalRecordStore(tmp_path / "store")
    rec = projection_run("store-run-1", dispositions=("accepted",))
    rec["findings"]["value"]["items"][0]["file"] = "store-run-1.py"
    store.commit_run(rec)
    store.commit_run(run_record("store-run-no-diff"))
    snapshot_id = store.select_snapshot(observed_before="2100-01-01T00:00:00Z")["snapshot_id"]
    store_targets = load_shadow_cases_from_store(store.root, snapshot_id).targets
    assert [(t.state["path"], t.positive) for t in store_targets] == [("store-run-1.py", True)]

    assert cli_main(["calibrate-system1"]) == 2
    assert cli_main(["calibrate-system1", "--store", str(store.root)]) == 2
    assert cli_main(["calibrate-system1", "--run-dir", str(run1), "--target-recall-floor", "0"]) == 2
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
    assert cli_main(["calibrate-system1", "--run-dir", str(run1)]) == 1
    monkeypatch.setenv("OPENROUTER_API_KEY", "sk-or-test")
    assert cli_main(["calibrate-system1", "--run-dir", str(run1), "--model", "   "]) == 1
    _patch_s1(monkeypatch, _shadow_handler, "daydream_research.cli.System1Client")
    out_file = tmp_path / "calibration.json"
    assert (
        cli_main(
            [
                "calibrate-system1",
                "--run-dir",
                str(archive_root),
                "--store",
                str(store.root),
                "--snapshot-id",
                snapshot_id,
                "--model",
                DEFAULT_SYSTEM1_MODEL,
                "--out",
                str(out_file),
            ]
        )
        == 0
    )
    written = json.loads(out_file.read_text(encoding="utf-8"))
    assert (written["runs_scanned"], written["model"]) == (3, DEFAULT_SYSTEM1_MODEL)
    capsys.readouterr()
    assert cli_main(["calibrate-system1", "--run-dir", str(run1)]) == 0
    assert json.loads(capsys.readouterr().out)["runs_scanned"] == 1


def test_frozen_renamed_hunk_is_confirmed_by_its_old_side_ref(tmp_path: Path) -> None:
    run = projection_run("new", dispositions=("accepted",))
    task = run["original_task"]["value"]
    diff = (
        "diff --git a/context.py b/context.py\n--- a/context.py\n+++ b/context.py\n@@ -1 +1 @@\n-x\n+y\n"
        "diff --git a/old.py b/new.py\nrename from old.py\nrename to new.py\n--- a/old.py\n+++ b/new.py\n"
        "@@ -1 +1 @@\n-old_guard()\n+pass\n"
        f"@@ -10 +10 @@\n-old\n+{'x' * TARGET_MAX_BYTES}\n"
    )
    task.update(changed_files=["context.py", "new.py"], diff=diff,
                diff_sha256=hashlib.sha256(diff.encode()).hexdigest())
    (context, _), (guard, _), *replayed = plan_targets(diff, task["changed_files"])
    assert len(replayed) == 2  # The >24 KiB hunk splits into a deletion and an addition target.
    refs = [t.source_options[0].model_dump(mode="json") for t in (guard, context)]
    assert refs[0]["path"] == "old.py"
    findings = run["findings"]["value"]
    findings["items"][0]["path"] = "new.py"
    findings["candidate_claims"] = [{"file": "new.py", "line": None, "evidence_refs": refs, "survived": True,
                                     "disposition": "confirmed", "title": "Missing guard", "item_uid": "item:0"}]
    store = LocalRecordStore(tmp_path / "records")
    store.commit_run(run)
    snapshot = store.select_snapshot(observed_before="2100-01-01T00:00:00Z")
    targets = load_shadow_cases_from_store(store.root, snapshot["snapshot_id"]).targets
    assert [(t.state["path"], t.positive) for t in targets] == [
        ("context.py", False), ("new.py", True), ("new.py", False), ("new.py", False)]


def test_frozen_claims_and_cross_assignment_use_recorded_scores_and_distinct_labels(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str],
) -> None:
    """Replay the captured model, never giving the host its own verdict as a ground-truth label."""
    store = LocalRecordStore(tmp_path / "records")
    run = projection_run("example", dispositions=("rejected",))
    findings = run["findings"]["value"]
    findings["items"][0]["path"] = "example.py"
    claim = {"uid": "a", "revision": 1, "item_uid": "item:0", "title": "Bug", "file": "example.py",
             "disposition": "confirmed", "survived": True, "attempt_id": "x"}
    rejected = {**claim, "uid": "b", "item_uid": "item:1", "attempt_id": "d",
                "disposition": "rejected", "survived": False}
    findings["candidate_claims"] = [
        claim, rejected, {**rejected, "uid": "c", "disposition": "duplicate"},
        {**rejected, "uid": "d", "challenge_verdicts": [{"revision": 1, "attempt_id": "host:system1"}]},
    ]

    def event(name: str, **metadata: object) -> dict[str, Any]:
        return {"phase": "review", "event": name, "timestamp": "2026-10-04T10:00:00Z", "metadata": metadata}

    events = [event("review_plan", decomposed=True, work_items=[{"targets": ["example.py"]}, {"targets": ["b"]}]),
              event("work_round", kind="discovery", attempt_ids=["d"], allocations=[],
                    shared_calls=12, minimum_per_assignment=2),
              event("work_dispatch", attempt_id="old"),
              event("work_dispatch", kind="discovery", attempt_id="d", assignment_id="d", allocation=None),
              event("work_dispatch", kind="cross_assignment", attempt_id="x", allocation=4)]
    run["trajectories"]["value"]["documents"] = [
        portable_document("example", session_id="example", extra={"phase_events": events})]
    store.commit_run(run)
    snapshot_id = store.select_snapshot(observed_before="2100-01-01T00:00:00Z")["snapshot_id"]
    old = load_shadow_cases_from_store(store.root, snapshot_id)
    assert [(c.state["file"], c.positive) for c in old.claims] == [("example.py", True), ("example.py", False)]
    assert old.targets[0].positive
    assert old.cross_assignments[0].positive
    assert old.cross_assignments[0].state["admitted_local_claims"][0]["file"] == "example.py"

    # A separate store has the new optional v6 evidence. A stale claim revision has no usable score.
    store = LocalRecordStore(tmp_path / "scored")
    findings["system1_triage"] = {"model": DEFAULT_SYSTEM1_MODEL, "decisions": [
        "[REDACTED]", {},
        {"target_id": "example.py", "p_non_behavioral": 0.25, "reasons": ["gate_disabled", "below_threshold"]}]}
    findings["system1_challenge_triage"] = {"model": DEFAULT_SYSTEM1_MODEL, "decisions": [
        {"uid": "a", "revision": 1, "p_invalid": 0.10, "reasons": ["gate_disabled", "below_threshold"]},
        {"uid": "b", "revision": 1, "p_invalid": "[REDACTED]"},
        {"uid": "b", "revision": 2, "p_invalid": 0.01, "reasons": ["gate_disabled"]}, {}]}
    findings["system1_cross_assignment"] = {"model": DEFAULT_SYSTEM1_MODEL, "p_cross_needed": 0.80,
                                              "action": "focused", "cross_batch_edges": 1}
    store.commit_run(run)
    before = store.select_snapshot(observed_before="2100-01-01T00:00:00Z")["snapshot_id"]
    append_projection_evidence(store, run, dispositions=("rejected",))
    after = store.select_snapshot(observed_before="2100-01-01T00:00:00Z")["snapshot_id"]
    assert load_shadow_cases_from_store(store.root, before).claims[0].outcome is None
    current = load_shadow_cases_from_store(store.root, after)
    assert [c.outcome for c in current.claims] == ["rejected", None]
    assert not current.cross_assignments[0].gateable
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
    assert cli_main(["calibrate-system1", "--store", str(store.root), "--snapshot-id", after, "--recorded",
                     "--model", DEFAULT_SYSTEM1_MODEL]) == 0
    report = json.loads(capsys.readouterr().out)
    assert report["total_calls"] == 0
    assert (report["target_skip"]["brier_score"], report["cross_assignment_noop"]["ece"]) == (0.0625, 0.2)
    assert (report["claim_fast_reject"]["evaluated_cases"], report["claim_fast_reject"]["brier_score"]) == (1, 0.01)
    assert (report["finding_outcomes"]["evaluated_negatives"], report["finding_outcomes"]["brier_score"]) == (1, 0.81)
    assert cli_main(["calibrate-system1", "--store", str(store.root), "--snapshot-id", after, "--recorded",
                     "--model", "other"]) == 0
    assert json.loads(capsys.readouterr().out)["finding_outcomes"]["evaluated_cases"] == 0


def test_shadow_calibration_matches_live_gates_and_recommends_conservatively(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Recommendations honor live eligibility, recall floors, coverage, injection and conservative tie-breaks."""
    dataset = load_shadow_cases_from_runs([_seed_archive(tmp_path)])
    report = anyio.run(run_shadow_calibration, dataset, _s1_client(_shadow_handler))
    assert (report.runs_scanned, report.total_calls, report.fallback_calls, report.total_input_tokens) == (
        2,
        11,
        0,
        1100,
    )
    assert report.total_cost_usd == pytest.approx(11 * 0.0000042)
    assert None not in (
        report.p50_latency_ms,
        report.p95_latency_ms,
        report.target_skip.brier_score,
        report.target_skip.ece,
    )
    # Conservative tie-break selects the highest valid threshold preserving gated_fraction & recall.
    target, claim = report.target_skip, report.claim_fast_reject
    assert (target.hard_denied_cases, target.recommended_threshold) == (2, 0.99)
    assert target.recommended_gated_fraction == pytest.approx(2 / 6, abs=1e-5)
    assert (claim.recommended_threshold, claim.recommended_gated_fraction) == (0.95, 0.5)
    assert report.cross_assignment_noop.recommended_threshold is None

    # Live eligibility: non-mechanical targets, search-heavy claims and ungateable boundaries are never gated.
    parity = anyio.run(
        run_shadow_calibration,
        dataset,
        _s1_client(
            _by_question(
                lambda _: _target_ans(non_behavioral=0.99, cross_file=0.01, tier="low", risk=0.2),
                lambda _: _claim_ans(invalid=0.99, search=0.50, severity="low"),
                lambda _: _cross_ans(0.01),
            )
        ),
    )
    assert (parity.target_skip.recommended_threshold, parity.claim_fast_reject.recommended_threshold) == (None, None)
    batch = {
        "batches": [{"batch": 0, "files": ["a.py"], "diff_excerpt": "+x"}],
        "cross_batch_import_edges": [],
        "admitted_local_claims": [],
    }
    cross_only = ShadowDataset(
        cross_assignments=(
            ShadowCase(run_id="unfin", state={**batch, "batches": []}, positive=False, gateable=False),
            ShadowCase(run_id="edged", state={**batch, "batches": []}, positive=False, gateable=False),
            ShadowCase(run_id="neg", state={**batch, "batches": []}, positive=False),
            ShadowCase(run_id="pos", state=batch, positive=True),
        )
    )
    cross_report = anyio.run(
        run_shadow_calibration,
        cross_only,
        _s1_client(
            _by_question(
                _shadow_target,
                _shadow_claim,
                lambda state: _cross_ans(0.85 if state["batches"] else 0.01),
            )
        ),
    )
    # Only the gateable negative is skipped, at the lowest (most conservative) tied threshold.
    noop = cross_report.cross_assignment_noop
    assert (noop.recommended_threshold, noop.recommended_gated_fraction) == (0.02, 0.25)

    # Injection-flagged responses are counted and never gated.
    injected = anyio.run(
        run_shadow_calibration,
        dataset,
        _s1_client(
            _by_question(
                lambda _: _target_ans(non_behavioral=0.99, cross_file=0.0, tier="mechanical", risk=0.0, injection=0.95),
                lambda _: _claim_ans(invalid=0.99, search=0.0, severity="low", injection=0.95),
                lambda _: _cross_ans(0.01, injection=0.95),
            )
        ),
    )
    gates = (injected.target_skip, injected.claim_fast_reject, injected.cross_assignment_noop)
    assert [(g.injection_flagged_cases, g.recommended_threshold) for g in gates] == [(6, None), (4, None), (1, None)]

    # Disabled-client fallbacks are accounted per gate; an empty dataset reports no metrics.
    fallback = anyio.run(run_shadow_calibration, dataset, _s1_client(_s1_503, enabled=False))
    assert (
        fallback.fallback_calls,
        fallback.target_skip.fallback_cases,
        fallback.claim_fast_reject.fallback_cases,
        fallback.cross_assignment_noop.fallback_cases,
    ) == (11, 6, 4, 1)
    empty = anyio.run(run_shadow_calibration, ShadowDataset(), _s1_client(_shadow_handler))
    assert (empty.p50_latency_ms, empty.total_cost_usd, empty.target_skip.brier_score) == (None, None, None)

    # Chunked replay: max_concurrency=1 -> chunk_size=2; each 2-item chunk advances 8s < 10s, whereas an
    # unchunked 6-item replay exhausts the 10s batch deadline after 3 items (12s) and times out items 3-5.
    clock = FakeClock().install(monkeypatch)

    def paced_target(state: dict[str, Any]) -> dict[str, Any]:
        clock.advance(4.0)
        positive = state["path"] == "f5.py"
        return _target_ans(
            non_behavioral=0.05 if positive else 0.99,
            cross_file=0.01,
            tier="high_critical" if positive else "mechanical",
            risk=3.5 if positive else 0.1,
        )

    chunked = anyio.run(
        run_shadow_calibration,
        ShadowDataset(targets=tuple(_target_case(i, positive=i == 5) for i in range(6))),
        _s1_client(
            _by_question(paced_target, _shadow_claim, _shadow_cross),
            max_concurrency=1,
            batch_timeout_s=10.0,
            timeout_s=10.0,
        ),
    )
    assert (chunked.target_skip.evaluated_cases, chunked.target_skip.fallback_cases) == (6, 0)
    assert chunked.target_skip.recommended_threshold == 0.99

    # Unanswered fallback positives cannot inflate recall; <50% evaluation coverage withholds recommendations.
    partial = ShadowDataset(targets=tuple(_target_case(i, positive=i >= 2, prefix="p") for i in range(6)))
    mechanical = _target_ans(non_behavioral=0.99, cross_file=0.01, tier="mechanical", risk=0.1)
    risky = _target_ans(non_behavioral=0.05, cross_file=0.01, tier="high_critical", risk=3.5)
    for answered, evaluated, recall in (
        ({"p0.py": mechanical, "p1.py": mechanical, "p2.py": mechanical}, 3, 0.0),
        ({"p0.py": mechanical, "p2.py": risky}, 2, 1.0),
    ):

        def handler(request: httpx.Request, answered: dict[str, Any] = answered) -> httpx.Response:
            state = _request(request)[1]
            return _s1_response(answered[state["path"]]) if state["path"] in answered else _s1_503()

        gate = anyio.run(run_shadow_calibration, partial, _s1_client(handler)).target_skip
        assert (gate.evaluated_cases, gate.sweep[-1].recall) == (evaluated, recall)
        assert (gate.recommended_threshold, gate.recommended_gated_fraction) == (None, None)
