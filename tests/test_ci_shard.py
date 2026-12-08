"""CI shard CLI contracts: duration partition, real pytest receipts, and combined coverage.

One real shard run proves the pytest plugin and coverage persistence; the shard split and
every combine rejection then run in-process against copies of that evidence, since each
real run starts several interpreters.
"""

from __future__ import annotations

import hashlib
import json
import os
import runpy
import shutil
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any

import pytest
from coverage import CoverageData

if TYPE_CHECKING:
    from collections.abc import Callable

_SCRIPT = Path(__file__).resolve().parents[1] / "scripts/ci_shard.py"
_PROFILE = "scripts/ci_test_durations.json"
_WEIGHTS = dict(zip("abcdefgh", [28.0, 1.0, 40.0, 1.0, 32.0, 1.0, 36.0, 1.0], strict=True))


def _write_profile(repo: Path, durations: dict[str, object], *, fallback: object = 2.0) -> None:
    (repo / _PROFILE).write_text(json.dumps({"schema": 1, "fallback_seconds": fallback, "durations": durations}))


def _git(repo: Path, *args: str) -> None:
    subprocess.run(["git", "-c", "user.name=CI", "-c", "user.email=ci@example.invalid", *args],
                   cwd=repo, check=True, capture_output=True)


def _project(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> tuple[Path, dict[str, Any]]:
    """Commit a tiny project with weighted, unknown and skipped tests; load its script copy."""
    repo = tmp_path / "project"
    (repo / "scripts").mkdir(parents=True)
    shutil.copyfile(_SCRIPT, repo / "scripts/ci_shard.py")
    _write_profile(repo, {f"tests/test_sample.py::test_{name}": weight for name, weight in _WEIGHTS.items()})
    (repo / "sample").mkdir()
    (repo / "sample/__init__.py").write_text(
        "def positive(value):\n    if value > 0:\n        return 1\n    return 0\n"
        "def negative(value):\n    if value < 0:\n        return -1\n    return 0\n"
    )
    (repo / "tests").mkdir()
    # Each test records actual invocation order, separate from controller report order.
    (repo / "tests/test_sample.py").write_text(
        "import pytest\nfrom pathlib import Path\nfrom sample import positive, negative\n"
        "def _record(name):\n"
        "    with Path('execution-order.txt').open('a') as stream:\n"
        "        stream.write('tests/test_sample.py::' + name + '\\n')\n"
        "    assert (positive(1), negative(-1)) == (1, -1)\n"
        + "".join(f"def test_{name}(): _record('test_{name}')\n" for name in _WEIGHTS)
        # Full branch coverage needs every selected test, including the unknown-duration one.
        + "def test_z0():\n    _record('test_z0')\n    assert (positive(0), negative(0)) == (0, 0)\n"
        + "@pytest.mark.skip(reason='same selection includes skips')\ndef test_z1(): pass\n"
    )
    (repo / ".gitignore").write_text("execution-order*.txt\nartifacts/\ncoverage.xml\n.coverage*\n")
    (repo / "pyproject.toml").write_text(
        '[tool.pytest.ini_options]\ntestpaths = ["tests"]\n'
        '[tool.coverage.run]\nbranch = true\nrelative_files = true\nsource = ["sample"]\n'
        '[tool.coverage.report]\nfail_under = 99\n'
    )
    for name in ("GITHUB_SHA", "COVERAGE_FILE", "DAYDREAM_CI_SHARD", "PYTEST_ADDOPTS", "PYTHONPATH"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("GITHUB_RUN_ID", "100")
    monkeypatch.setenv("GITHUB_RUN_ATTEMPT", "1")
    _git(repo, "init", "-b", "main")
    _git(repo, "add", ".")
    _git(repo, "commit", "-m", "fixture")
    monkeypatch.chdir(repo)
    return repo, runpy.run_path(str(repo / "scripts/ci_shard.py"))


def _cli(namespace: dict[str, Any], monkeypatch: pytest.MonkeyPatch, *args: str) -> None:
    monkeypatch.setattr(sys, "argv", ["ci_shard.py", *args])
    namespace["main"]()


def _rejects(namespace: dict[str, Any], monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str],
             *args: str) -> str:
    with pytest.raises(SystemExit) as exited:
        _cli(namespace, monkeypatch, *args)
    assert exited.value.code == 1
    return capsys.readouterr().err


def test_partition_balances_estimates_and_admits_unknown_tests(tmp_path: Path) -> None:
    """Count balance misses costly skew; timing hints must still admit unknown tests."""
    namespace = runpy.run_path(str(_SCRIPT))
    load, partition = namespace["load_timing_profile"], namespace["partition"]
    (tmp_path / "scripts").mkdir()
    _write_profile(tmp_path, {f"t::{name}": weight for name, weight in _WEIGHTS.items()})
    profile = load(tmp_path / _PROFILE)
    assert profile.sha256 == hashlib.sha256((tmp_path / _PROFILE).read_bytes()).hexdigest()
    collection = sorted([f"t::{name}" for name in _WEIGHTS] + ["t::z0", "t::z1"])
    for count in (1, 2, 4, 8):
        shards = partition(collection, count, profile)
        assert shards == partition(list(reversed(collection)), count, profile)
        assert sorted(node for shard in shards for node in shard) == collection
        for shard in shards:
            costs = [profile.durations.get(node, profile.fallback_seconds) for node in shard]
            assert costs == sorted(costs, reverse=True), costs
    two = partition(collection, 2, profile)
    loads = [sum(profile.durations.get(node, profile.fallback_seconds) for node in shard) for shard in two]
    # An independent load bound rejects the lexical round-robin split without copying a partition.
    assert max(loads) <= sum(loads) / 2 + profile.fallback_seconds, loads
    for invalid, count in ((["t::a"] * 2, 1), (["t::a", ""], 1), (collection, len(collection) + 1)):
        with pytest.raises(ValueError, match=r"collection|shard count"):
            partition(invalid, count, profile)
    # A zero fallback hides future work; invalid costs cannot define a reproducible layout.
    invalid_profiles: tuple[tuple[dict[str, object], float], ...] = (
        ({}, 0), ({"t::a": -1.0}, 1.0), ({"t::a": float("nan")}, 1.0), ({"t::a": True}, 1.0), ({"": 1.0}, 1.0))
    for durations, fallback in invalid_profiles:
        _write_profile(tmp_path, durations, fallback=fallback)
        with pytest.raises(ValueError, match="timing"):
            load(tmp_path / _PROFILE)


def _rewrite_coverage(shard: Path, manifest: dict[str, Any], *, lines: bool = False) -> None:
    """Replace a shard's database with valid, re-checksummed line-only or low branch data."""
    (shard / "coverage").unlink()
    data = CoverageData(basename=str(shard / "coverage"))
    if lines:
        data.add_lines({"sample/__init__.py": {1}})
    else:
        data.add_arcs({"sample/__init__.py": {(-1, 1), (1, -1)}})
    data.write()
    manifest["coverage_sha256"] = hashlib.sha256((shard / "coverage").read_bytes()).hexdigest()


_FIELD_FAULTS: dict[str, tuple[str, object]] = {
    "wrong-checksum": ("coverage_sha256", "wrong"), "wrong-profile": ("partition_profile_sha256", "0" * 64),
    "wrong-head": ("head", "wrong"), "wrong-run": ("run_id", "wrong"), "wrong-index": ("index", "wrong"),
    "wrong-selection": ("selected", []), "worker-crash": ("errors", ["worker died"]),
}


def _corrupt_files(fault: str, artifacts: Path, manifest: dict[str, Any]) -> None:
    shard = artifacts / "shard-0"
    match fault:
        case "missing-shard":
            shutil.rmtree(artifacts / "shard-1")
        case "unexpected-shard":
            (artifacts / "shard-2").mkdir()
        case "missing-coverage":
            (shard / "coverage").unlink()
        case "corrupt-coverage":
            (shard / "coverage").write_bytes(b"not sqlite")
            manifest["coverage_sha256"] = hashlib.sha256(b"not sqlite").hexdigest()
        case "line-only":
            _rewrite_coverage(shard, manifest, lines=True)
        case "low-coverage":
            # Valid, checksummed branch data that misses the project's coverage floor.
            other = json.loads((artifacts / "shard-1/manifest.json").read_text())
            _rewrite_coverage(artifacts / "shard-1", other)
            (artifacts / "shard-1/manifest.json").write_text(json.dumps(other))
            _rewrite_coverage(shard, manifest)
        case _:
            raise AssertionError(fault)


def _corrupt(fault: str, artifacts: Path, other_selected: str) -> None:
    manifest = json.loads((artifacts / "shard-0/manifest.json").read_text())
    first, reports = manifest["selected"][0], manifest["reports"]
    match fault:
        case "different-collection":
            # Change an unselected node while keeping this shard internally consistent.
            manifest["collection"][manifest["collection"].index(other_selected)] += "_changed"
        case "missing-test":
            reports.pop(first)
        case "missing-call":
            reports[first].pop("call")
        case "failed-test":
            reports[first]["call"]["outcome"] = "failed"
        case _ if fault in _FIELD_FAULTS:
            key, value = _FIELD_FAULTS[fault]
            manifest[key] = value
        case _:
            _corrupt_files(fault, artifacts, manifest)
    (artifacts / "shard-0/manifest.json").write_text(json.dumps(manifest))


_COMBINE_FAULTS = (
    "missing-shard", "unexpected-shard", "missing-coverage", "corrupt-coverage", "wrong-checksum", "wrong-profile",
    "wrong-head", "wrong-run", "wrong-index", "different-collection", "wrong-selection", "missing-test",
    "missing-call", "failed-test", "worker-crash", "line-only", "low-coverage",
)


def test_shards_execute_every_selected_test_and_combine_real_branch_data(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str],
) -> None:
    repo, namespace = _project(tmp_path, monkeypatch)
    profile, partition = namespace["load_timing_profile"](), namespace["partition"]
    # One real CLI round drives a real pytest-xdist worker through the shipped plugin.
    result = subprocess.run([sys.executable, "scripts/ci_shard.py", "run", "--index", "0", "--count", "1",
                             "--workers", "1", "--output", "real/shard-0"], capture_output=True, text=True, check=False)
    assert result.returncode == 0, result.stdout + result.stderr
    real = json.loads((repo / "real/shard-0/manifest.json").read_text())
    collection = real["collection"]
    assert (len(collection), real["selected"]) == (10, partition(collection, 1, profile)[0])
    assert (real["partition_algorithm"], real["partition_profile_sha256"]) == ("duration-lpt-v1", profile.sha256)
    assert (set(real["reports"]), real["exitstatus"], real["errors"]) == (set(collection), 0, [])
    # Workers run the selection heaviest-first, and skips still report every phase.
    executed = (repo / "execution-order.txt").read_text().splitlines()
    assert executed == [node for node in real["selected"] if not node.endswith("test_z1")]
    assert real["reports"]["tests/test_sample.py::test_z1"]["setup"]["outcome"] == "skipped"
    # The plugin keeps exactly its shard, in partition order, and returns the full collection.
    shards = partition(collection, 2, profile)
    state = namespace["_STATE"]
    for index in range(2):
        state.update(index=index, count=2, profile=profile, collections=[])
        items = [SimpleNamespace(nodeid=node) for node in reversed(collection)]
        namespace["pytest_collection_modifyitems"](SimpleNamespace(), items)
        assert [item.nodeid for item in items] == shards[index]
        assert state["collections"] == [collection]
    state.clear()
    # Split the real receipt into the two shards CI would publish, sharing its real coverage database.
    for index, selected in enumerate(shards):
        shard = repo / f"artifacts/shard-{index}"
        shard.mkdir(parents=True)
        shutil.copyfile(repo / "real/shard-0/coverage", shard / "coverage")
        (shard / "manifest.json").write_text(json.dumps({
            **real, "index": index, "count": 2, "selected": selected,
            "reports": {node: real["reports"][node] for node in selected},
        }))
    _cli(namespace, monkeypatch, "combine", "--count", "2", "--input", "artifacts")
    assert '"coverage": 100.0' in capsys.readouterr().out
    assert 'branch-rate="1"' in (repo / "coverage.xml").read_text()
    # CI's diagnostic mode must reject each corrupt receipt from the real execution.
    for fault in _COMBINE_FAULTS:
        shutil.copytree(repo / "artifacts", tmp_path / fault)
        _corrupt(fault, tmp_path / fault, shards[1][0])
        error = _rejects(namespace, monkeypatch, capsys, "combine", "--count", "2", "--input", str(tmp_path / fault),
                         "--diagnostic")
        assert error.startswith("ci-shard:"), (fault, error)
        if fault in {"failed-test", "worker-crash"}:
            # A complete failed suite keeps aggregate XML while the gate remains red.
            assert "diagnostic coverage only" in error
            assert 'branch-rate="1"' in (repo / "coverage.xml").read_text()
        elif fault != "low-coverage":
            assert not (repo / "coverage.xml").exists(), fault
    # Outside diagnostic mode a failed suite publishes no coverage report at all.
    failed = str(tmp_path / "failed-test")
    error = _rejects(namespace, monkeypatch, capsys, "combine", "--count", "2", "--input", failed)
    assert "unsuccessful execution" in error
    assert not (repo / "coverage.xml").exists()


def test_run_cannot_publish_success_without_complete_unchanged_execution(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str],
) -> None:
    repo, namespace = _project(tmp_path, monkeypatch)
    real_run = subprocess.run
    pytest_effect: list[Callable[[], None]] = []

    def run(command: list[str], **kwargs: object) -> subprocess.CompletedProcess[str]:
        if command[1:3] == ["-m", "pytest"]:
            # Stand in for pytest only; the identity and receipt checks stay real.
            # Group dispatch lets the heaviest-first order spread across workers.
            assert "--dist=loadgroup" in command
            pytest_effect[0]()
            return subprocess.CompletedProcess(command, 0)
        return real_run(command, **kwargs)  # type: ignore[call-overload,no-any-return]

    monkeypatch.setitem(namespace["main"].__globals__, "subprocess", SimpleNamespace(
        run=run, check_output=subprocess.check_output, CompletedProcess=subprocess.CompletedProcess))

    def mutate_source() -> None:
        source = repo / "sample/__init__.py"
        source.write_text(source.read_text() + "# changed\n")

    def must_not_run() -> None:
        raise AssertionError("pytest ran from a dirty checkout")

    def run_shard(output: str, effect: Callable[[], None] = lambda: None) -> str:
        pytest_effect[:] = [effect]
        error = _rejects(namespace, monkeypatch, capsys, "run", "--index", "0", "--count", "1", "--workers", "1",
                         "--output", output)
        assert not (repo / output / "manifest.json").exists()
        return error

    assert "did not publish an execution receipt" in run_shard("no-receipt")
    # Source mutated while pytest ran: the post-run identity check rejects the evidence.
    assert "tracked checkout differs" in run_shard("mutated", mutate_source)
    assert "tracked checkout differs" in run_shard("dirty", must_not_run)
    _git(repo, "checkout", "--", "sample/__init__.py")
    (repo / "stale").mkdir()
    (repo / "stale/sentinel").write_text("prior run")
    assert "must be empty" in run_shard("stale")
    assert (repo / "stale/sentinel").read_text() == "prior run"
    _write_profile(repo, {}, fallback=0)
    _git(repo, "commit", "-am", "invalid timing")
    assert "finite and positive" in run_shard("invalid-timing")


def test_final_gate_propagates_dependency_outcomes(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str],
) -> None:
    namespace = runpy.run_path(str(_SCRIPT))
    # (mode, baseline, static, shards, coverage, success); every mismatch is one table comparison.
    for mode, baseline, static, shards, coverage, success in (
        ("full", "skipped", "success", "success", "success", True),
        ("basic", "skipped", "success", "skipped", "skipped", True),
        ("reuse", "skipped", "success", "skipped", "skipped", True),
        ("baseline", "success", "skipped", "skipped", "skipped", True),
        ("unknown", "skipped", "success", "skipped", "skipped", False),
        ("full", "skipped", "success", "success", "failure", False),
        ("basic", "success", "success", "skipped", "skipped", False),
    ):
        args = ("gate", "--mode", mode, "--baseline-result", baseline, "--static-result", static,
                "--shard-result", shards, "--coverage-result", coverage)
        if success:
            _cli(namespace, monkeypatch, *args)
        else:
            assert _rejects(namespace, monkeypatch, capsys, *args).startswith("ci-shard:"), args
    # The final status job runs with plain python3 and no installed dependencies.
    result = subprocess.run([sys.executable, "-S", str(_SCRIPT), "gate", "--mode", "full", "--static-result",
                             "success", "--shard-result", "success", "--coverage-result", "success"],
                            capture_output=True, text=True, check=False, env={"PATH": os.environ["PATH"]})
    assert result.returncode == 0, result.stderr
