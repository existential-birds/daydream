"""Benchmark report CLI contracts, with only the external gh boundary substituted.

These cases protect the persisted evidence used for acceptance: dispatch substitution,
misleading medians and treatment identity drift.
"""

from __future__ import annotations

import json
import runpy
import sys
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import TYPE_CHECKING, Any
from uuid import UUID

import pytest

from tests.harness.fake_clock import FakeClock

if TYPE_CHECKING:
    from collections.abc import Callable

_SCRIPT = Path(__file__).resolve().parents[1] / "scripts/ci_benchmark.py"
_REPO = "acme/widgets"
_SHA = "a" * 40
_DISPATCH_ID = "cc40ab14-9829-457d-9916-2b858e645c60"
type Sample = tuple[int, dict[str, Any], list[dict[str, Any]]]


def _time(seconds: int) -> str:
    return (datetime(2026, 10, 19, tzinfo=UTC) + timedelta(seconds=seconds)).isoformat()


def _job(name: str, start: int, end: int, **fields: object) -> dict[str, Any]:
    return {"name": name, "status": "completed", "conclusion": "success", "labels": ["ubuntu-24.04"],
            "started_at": _time(start), "completed_at": _time(end), "steps": [], **fields}


def _sample(run_id: int, count: int, gate: int, *, durations: list[int] | None = None, **run_fields: object) -> Sample:
    run = {"id": run_id, "head_sha": _SHA, "head_branch": "benchmark", "event": "workflow_dispatch",
           "path": ".github/workflows/ci.yml", "repository": {"full_name": _REPO}, "run_attempt": 1,
           "html_url": f"https://github.com/{_REPO}/actions/runs/{run_id}", "created_at": _time(0),
           "status": "completed", "conclusion": "success", **run_fields}
    durations = durations or {1: [120], 2: [60, 40], 4: [40, 30, 20, 10]}.get(count, [30] * count)
    jobs = [_job("plan", 10, 20)] + ([] if count == 1 else [_job("static-checks", 25, 45)])
    jobs += [_job("legacy-check" if count == 1 else f"test-shard ({index})", 30, 42 + duration, steps=[
        {"name": "Run tests" if count == 1 else "Run pytest shard",
         "started_at": _time(40), "completed_at": _time(40 + duration)}]) for index, duration in enumerate(durations)]
    jobs += [] if count == 1 else [_job("coverage", 45 + max(durations), 55 + max(durations))]
    # A skipped job has no runner cost and must not affect queue/overlap metrics.
    jobs += [_job("check", gate - 2, gate), _job("static-checks" if count == 1 else "legacy-check", 1, 999,
                                               conclusion="skipped")]
    return count, run, jobs


def _incomplete(run_id: int, count: int, status: str, conclusion: str | None) -> Sample:
    _, run, jobs = _sample(run_id, count, 120, status=status, conclusion=conclusion)
    jobs[2].update(status=status, conclusion=conclusion)
    return count, run, jobs


class _Gh:
    """Serve gh calls in-process: API reads, paginated job pages and workflow dispatch."""

    def __init__(self) -> None:
        self.responses: dict[str, object] = {}
        self.dispatches: list[list[str]] = []
        self.on_runs: Callable[[], dict[str, Any]] | None = None

    def __call__(self, *args: str) -> str:
        if args[:2] == ("workflow", "run"):
            self.dispatches.append(list(args))
            return ""
        endpoint = args[-1]
        if "/actions/workflows/ci.yml/runs?" in endpoint and self.on_runs is not None:
            return json.dumps(self.on_runs())
        return json.dumps(self.responses[endpoint.split("?", 1)[0] if "--paginate" not in args else endpoint])


type Bench = tuple[_Gh, Callable[..., None]]


@pytest.fixture
def bench(monkeypatch: pytest.MonkeyPatch) -> Bench:
    namespace = runpy.run_path(str(_SCRIPT))
    gh = _Gh()
    globals_ = namespace["main"].__globals__
    monkeypatch.setitem(globals_, "gh", gh)
    # Discovery polling advances a virtual clock rather than spending wall time.
    clock = FakeClock()
    monkeypatch.setitem(globals_, "time", type("Clock", (), {
        "monotonic": staticmethod(clock.monotonic), "sleep": staticmethod(clock.advance)}))

    def invoke(*args: str) -> None:
        monkeypatch.setattr(sys, "argv", [str(_SCRIPT), *args])
        namespace["main"]()

    return gh, invoke


def _report(tmp_path: Path, bench: Bench, samples: list[Sample], *, dispatch_id: str | None = None) -> Path:
    gh, invoke = bench
    entries = []
    for count, run, jobs in samples:
        endpoint = f"repos/{_REPO}/actions/runs/{run['id']}"
        gh.responses[endpoint] = run
        # Two pages exercise the report's actual flattening of --paginate --slurp.
        gh.responses[endpoint + "/jobs?per_page=100"] = [{"jobs": jobs[:2]}, {"jobs": jobs[2:]}]
        identity = {} if dispatch_id is None else {"dispatch_id": dispatch_id}
        entries.append({"id": run["id"], "jobs": count, "attempt": 1, **identity})
    tmp_path.mkdir(parents=True, exist_ok=True)
    manifest = tmp_path / "manifest.json"
    manifest.write_text(json.dumps({"schema": 1, "repository": _REPO, "ref": "benchmark", "sha": _SHA,
                                    "runs": entries}))
    invoke("report", "--manifest", str(manifest), "--output", str(tmp_path / "report"))
    return tmp_path / "report"


def _treatments(groups: dict[int, list[int]]) -> list[Sample]:
    return [_sample(run_id, count, gate) for run_id, (count, gate) in
            enumerate(((count, gate) for count, gates in groups.items() for gate in gates), 1)]


def test_report_measures_same_revision_treatments_and_preserves_raw_evidence(tmp_path: Path, bench: Bench) -> None:
    samples = _treatments({1: [210, 190, 250], 2: [120, 120, 120], 4: [100, 100, 100], 20: [95, 90, 105]})
    output = _report(tmp_path, bench, samples)
    report = (output / "report.md").read_text()
    for row in ("| 1 / 8 | 3 | 210.0 | 2.4 | 0.0% |", "| 2 / 4 | 3 | 120.0 | 2.8 | 42.9% |",
                "| 4 / 4 | 3 | 100.0 | 3.2 | 52.4% |", "| 20 / 4 | 3 | 95.0 | 14.7 | 54.8% |",
                "Timing sample requirement: satisfied."):
        assert row in report
    measurements = json.loads((output / "measurements.json").read_text())["measurements"]
    two, four, twenty = measurements[3], measurements[6], measurements[9]
    assert (two["initial_queue_seconds"], two["peak_job_overlap"]) == (10, 3)
    assert two["runner_minutes"] == pytest.approx(166 / 60)
    assert two["imbalance_max_over_mean"] == pytest.approx(1.2)
    assert two["shards"][0] == {"name": "test-shard (0)", "job_seconds": 72, "pytest_seconds": 60,
                                "setup_seconds": 10, "dispatch_wait_seconds": 10}
    assert (four["peak_job_overlap"], four["imbalance_max_over_mean"]) == (5, pytest.approx(1.6))
    assert (len(twenty["shards"]), twenty["peak_job_overlap"]) == (20, 21)
    assert twenty["runner_minutes"] == pytest.approx(882 / 60)
    assert json.loads((output / "run-4.json").read_text()) == {"run": samples[3][1], "jobs": samples[3][2]}


def test_report_retains_failed_and_active_runs_without_counting_them_as_successes(
    tmp_path: Path, bench: Bench,
) -> None:
    """Failed/active samples cannot make a newly measured group ready, and alone render as pending."""
    samples = _treatments({1: [190, 210, 250], 2: [190, 210, 250], 4: [190, 210, 250], 20: [100, 120]})
    samples += [_incomplete(len(samples) + 1, 20, "completed", "failure"),
                _incomplete(len(samples) + 2, 20, "in_progress", None)]
    output = _report(tmp_path / "mixed", bench, samples)
    report = (output / "report.md").read_text()
    for line in ("Timing sample requirement: PENDING", "20 jobs: failure.", "20 jobs: in progress."):
        assert line in report
    measurements = json.loads((output / "measurements.json").read_text())["measurements"]
    assert [(row["conclusion"], row["complete"]) for row in measurements[-2:]] == [("failure", True), (None, False)]
    assert all("gate_seconds" not in row for row in measurements[-2:])
    assert (output / f"run-{len(samples)}.json").is_file()
    output = _report(tmp_path / "only-incomplete", bench, [_incomplete(1, 4, "completed", "failure"),
                                                          _incomplete(2, 4, "in_progress", None)])
    assert "| 4 / 4 | 0 | pending | pending | pending |" in (output / "report.md").read_text()


def test_report_rejects_foreign_revision_attempt_runner_or_dispatch(tmp_path: Path, bench: Bench) -> None:
    title = f"CI benchmark {_DISPATCH_ID}"
    output = _report(tmp_path / "owned", bench, [_sample(1, 4, 100, display_title=title)], dispatch_id=_DISPATCH_ID)
    assert json.loads((output / "measurements.json").read_text())["measurements"][0]["id"] == 1
    # fault -> (run fields, manifest dispatch id, expected error)
    faults: dict[str, tuple[dict[str, object], str | None, str]] = {
        "sha": ({"head_sha": "b" * 40}, None, "does not match the benchmark identity"),
        "attempt": ({"run_attempt": 2}, None, "does not match the benchmark identity"),
        "runner": ({}, None, "used a different runner class"),
        "foreign": ({"display_title": "CI benchmark foreign"}, _DISPATCH_ID, "dispatch"),
        "missing-title": ({}, _DISPATCH_ID, "dispatch"),
        "invalid-uuid": ({"display_title": "CI benchmark invalid"}, "invalid", "dispatch"),
    }
    for fault, (run_fields, dispatch, expected) in faults.items():
        _, run, jobs = _sample(1, 4, 100)
        run.update(run_fields)
        if fault == "runner":
            jobs[1]["labels"] = ["paid-larger-runner"]
        with pytest.raises(ValueError, match=expected):
            _report(tmp_path / fault, bench, [(4, run, jobs)], dispatch_id=dispatch)
        # Raw evidence is retained; no report is published for a rejected treatment.
        assert (tmp_path / fault / "report/run-1.json").exists()
        assert not (tmp_path / fault / "report/report.md").exists()


def test_launch_ignores_foreign_dispatch_until_its_persisted_marker_is_visible(tmp_path: Path, bench: Bench) -> None:
    """Same-SHA, same-size treatments must still belong to this invocation."""
    gh, invoke = bench
    manifest = tmp_path / "manifest.json"
    gh.responses[f"repos/{_REPO}/commits/benchmark"] = {"sha": _SHA}
    foreign = {"id": 222, "head_sha": _SHA, "run_attempt": 1, "html_url": "https://github.test/222",
               "display_title": "CI benchmark somebody-else"}
    polls: list[int] = []

    def runs() -> dict[str, Any]:
        items = [foreign] if gh.dispatches else []
        if gh.dispatches and polls:
            # The persisted pending marker must already name the dispatched UUID.
            marker = json.loads(manifest.read_text())["pending"]["dispatch_id"]
            items.append({**foreign, "id": 111, "display_title": "CI benchmark " + marker})
        polls.extend([1] if gh.dispatches else [])
        return {"workflow_runs": items}

    gh.on_runs = runs
    invoke("launch", "--repo", _REPO, "--ref", "benchmark", "--sha", _SHA, "--jobs", "20", "--manifest", str(manifest))
    recorded = json.loads(manifest.read_text())
    (sent,) = gh.dispatches
    marker = recorded["runs"][0]["dispatch_id"]
    assert UUID(marker).version == 4
    assert {f"benchmark_id={marker}", "test_jobs=20"} <= set(sent)
    assert recorded == {"schema": 1, "repository": _REPO, "ref": "benchmark", "sha": _SHA,
                        "runs": [{"id": 111, "jobs": 20, "attempt": 1, "dispatch_id": marker}]}


def test_resolve_records_only_the_proven_owned_dispatch(tmp_path: Path, bench: Bench) -> None:
    gh, invoke = bench
    candidates: list[dict[str, Any]] = []
    gh.on_runs = lambda: {"workflow_runs": candidates}
    owned = _sample(1, 4, 100, display_title=f"CI benchmark {_DISPATCH_ID}")[1]
    other_title = {**owned, "display_title": "CI benchmark cc40ab14-9829-457d-9916-2b858e645c61"}
    untitled = {key: value for key, value in owned.items() if key != "display_title"}
    # scenario -> (visible runs, pending dispatch id or None, --run-id)
    scenarios: dict[str, tuple[list[dict[str, Any]], str | None, list[str]]] = {
        "foreign": ([other_title], _DISPATCH_ID, []),
        "missing-title": ([untitled], _DISPATCH_ID, []),
        "explicit-foreign": ([other_title], _DISPATCH_ID, ["--run-id", "1"]),
        "ambiguous": ([owned, {**owned, "id": 2}], _DISPATCH_ID, []),
        "legacy-pending": ([owned], None, []),
        "owned": ([owned], _DISPATCH_ID, ["--run-id", "1"]),
    }
    for scenario, (runs, dispatch, run_id) in scenarios.items():
        candidates[:] = runs
        pending = {"jobs": 4, "before": [], **({} if dispatch is None else {"dispatch_id": dispatch})}
        manifest = tmp_path / f"{scenario}.json"
        original = json.dumps({"repository": _REPO, "ref": "benchmark", "sha": _SHA, "runs": [], "pending": pending})
        manifest.write_text(original)
        if scenario == "owned":
            invoke("resolve", "--manifest", str(manifest), *run_id)
            assert json.loads(manifest.read_text()) == {"repository": _REPO, "ref": "benchmark", "sha": _SHA, "runs": [
                {"id": 1, "jobs": 4, "attempt": 1, "dispatch_id": _DISPATCH_ID}]}
            continue
        with pytest.raises(ValueError, match="dispatch"):
            invoke("resolve", "--manifest", str(manifest), *run_id)
        assert manifest.read_text() == original, scenario
