"""Run deterministic pytest shards and reject incomplete CI gate evidence.

Loaded as a pytest plugin only by the ``run`` subcommand. Timing hints balance
the complete collection; every worker independently verifies the same selection.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import shutil
import subprocess
import sys
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType
from typing import TYPE_CHECKING, Any, Protocol

if TYPE_CHECKING:
    from collections.abc import Mapping

    import pytest

_CONFIG_ENV = "DAYDREAM_CI_SHARD"
_PARTITION_ALGORITHM = "duration-lpt-v1"
_STATE: dict[str, Any] = {}
# mode -> required (legacy baseline, static, shard, coverage) job results
_GATES = {
    "baseline": ("success", "skipped", "skipped", "skipped"),
    "full": ("skipped", "success", "success", "success"),
    "basic": ("skipped", "success", "skipped", "skipped"),
    "reuse": ("skipped", "success", "skipped", "skipped"),
}


class _Worker(Protocol):
    """The xdist worker controller fields the controller-side hook reads."""

    workeroutput: dict[str, object]


def _digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


@dataclass(frozen=True)
class TimingProfile:
    """Immutable estimates and the identity of the exact bytes defining them."""

    durations: Mapping[str, float]
    fallback_seconds: float
    sha256: str


def load_timing_profile(path: Path | None = None) -> TimingProfile:
    """Read committed hints; unknown tests always receive a positive estimate."""
    content = (path or Path(__file__).with_name("ci_test_durations.json")).read_bytes()
    profile = json.loads(content)
    if not isinstance(profile, dict) or profile.get("schema") != 1:
        raise ValueError("unsupported timing profile schema")

    def seconds(value: object) -> float:
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value <= 0:
            raise ValueError("timing estimates must be finite and positive")
        return float(value)

    fallback = seconds(profile["fallback_seconds"])
    durations = profile["durations"]
    if not isinstance(durations, dict) or any(not isinstance(node, str) or not node for node in durations):
        raise ValueError("invalid timing profile node IDs")
    estimates = {node: seconds(value) for node, value in durations.items()}
    return TimingProfile(MappingProxyType(estimates), fallback, hashlib.sha256(content).hexdigest())


def partition(collection: list[str], count: int, profile: TimingProfile | None = None) -> list[list[str]]:
    """Place longest estimates first into the lightest shard, breaking ties by ID/index.

    Collection alone owns membership. Old profile nodes are ignored and new nodes
    use the fallback; estimates promise neither test omission nor a runtime bound.
    Returned order also puts expensive work at the front of each xdist queue.
    """
    if count < 1 or count > len(collection):
        raise ValueError("invalid shard count or empty shard selection")
    nodes: tuple[object, ...] = tuple(collection)
    if any(not isinstance(node, str) or not node for node in nodes) or len(set(collection)) != len(collection):
        raise ValueError("collection must contain unique nonempty node IDs")
    hints = profile or load_timing_profile()
    shards: list[list[str]] = [[] for _ in range(count)]
    loads = [0.0] * count
    for node in sorted(collection, key=lambda node: (-hints.durations.get(node, hints.fallback_seconds), node)):
        index = min(range(count), key=lambda index: (loads[index], index))
        shards[index].append(node)
        loads[index] += hints.durations.get(node, hints.fallback_seconds)
    return shards


def _identity() -> dict[str, str]:
    head = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    if subprocess.run(["git", "diff", "--quiet", "HEAD", "--"], check=False).returncode != 0:
        raise ValueError("tracked checkout differs from HEAD")
    tree = subprocess.check_output(["git", "rev-parse", "HEAD^{tree}"], text=True).strip()
    if os.environ.get("GITHUB_SHA", head) != head:
        raise ValueError("checkout HEAD differs from GITHUB_SHA")
    return {"head": head, "tree": tree, "run_id": os.environ.get("GITHUB_RUN_ID", "local"),
            "run_attempt": os.environ.get("GITHUB_RUN_ATTEMPT", "local")}


def _selection(collection: list[str], index: int, count: int, profile: TimingProfile) -> list[str]:
    if count < 1 or not 0 <= index < count:
        raise ValueError("invalid shard index/count")
    if not collection or collection != sorted(set(collection)):
        raise ValueError("collection must be nonempty, sorted, and unique")
    return partition(collection, count, profile)[index]


def pytest_configure() -> None:
    if _CONFIG_ENV not in os.environ:
        return
    _STATE.clear()
    _STATE.update(json.loads(os.environ[_CONFIG_ENV]))
    profile = load_timing_profile(Path(_STATE["profile_path"]))
    if (_STATE["partition_algorithm"] != _PARTITION_ALGORITHM
            or _STATE["partition_profile_sha256"] != profile.sha256):
        raise ValueError("pytest timing profile differs from the shard command")
    _STATE["profile"] = profile
    _STATE.update(collections=[], reports={}, errors=[])


def pytest_collection_modifyitems(config: pytest.Config, items: list[pytest.Item]) -> None:
    if not _STATE:
        return
    collection = sorted(item.nodeid for item in items)
    selected = _selection(collection, _STATE["index"], _STATE["count"], _STATE["profile"])
    workeroutput = getattr(config, "workeroutput", None)
    if workeroutput is not None:
        workeroutput["ci_collection"] = collection
    else:
        _STATE["collections"].append(collection)
    positions = {node: index for index, node in enumerate(selected)}
    items[:] = sorted((item for item in items if item.nodeid in positions), key=lambda item: positions[item.nodeid])


def pytest_testnodedown(node: _Worker, error: object) -> None:
    if not _STATE:
        return
    if error is not None:
        _STATE["errors"].append(str(error))
    collection = node.workeroutput.get("ci_collection")
    if not isinstance(collection, list):
        _STATE["errors"].append("worker did not return its full collection")
    else:
        _STATE["collections"].append(collection)


def pytest_runtest_logreport(report: pytest.TestReport) -> None:
    if not _STATE:
        return
    phases = _STATE["reports"].setdefault(report.nodeid, {})
    if report.when in phases:
        _STATE["errors"].append(f"duplicate {report.when} report: {report.nodeid}")
    phases[report.when] = {"outcome": report.outcome, "seconds": report.duration}


def pytest_sessionfinish(session: pytest.Session, exitstatus: int) -> None:
    if not _STATE or hasattr(session.config, "workerinput"):
        return
    receipt = {key: _STATE[key] for key in (
        "collections", "reports", "errors", "partition_algorithm", "partition_profile_sha256",
    )}
    receipt["exitstatus"] = int(exitstatus)
    Path(_STATE["receipt"]).write_text(json.dumps(receipt), encoding="utf-8")


def _check_phases(nodeid: str, phases: object, outcomes: set[str]) -> None:
    if not isinstance(phases, dict) or not {"setup", "teardown"} <= phases.keys():
        raise ValueError(f"incomplete execution: {nodeid}")
    if set(phases) - {"setup", "call", "teardown"}:
        raise ValueError(f"unexpected execution phase: {nodeid}")
    if any(phase["outcome"] not in outcomes for phase in phases.values()):
        raise ValueError(f"unsuccessful execution: {nodeid}")
    if not all(isinstance(phase["seconds"], (int, float)) and 0 <= phase["seconds"] < float("inf")
               for phase in phases.values()):
        raise ValueError(f"invalid duration: {nodeid}")
    if phases["setup"]["outcome"] == "passed" and "call" not in phases:
        raise ValueError(f"missing test call: {nodeid}")


def _execution(
    manifest: dict[str, Any], count: int, index: int, profile: TimingProfile, *, allow_failure: bool = False,
) -> list[str]:
    if (manifest["partition_algorithm"] != _PARTITION_ALGORITHM
            or manifest["partition_profile_sha256"] != profile.sha256):
        raise ValueError("shard partition algorithm/profile differs from this checkout")
    collection = manifest["collection"]
    if not isinstance(collection, list) or any(not isinstance(item, str) for item in collection):
        raise ValueError("invalid collection")
    selected = _selection(collection, index, count, profile)
    if manifest["selected"] != selected:
        raise ValueError("inconsistent shard selection")
    if not allow_failure and (manifest["exitstatus"] != 0 or manifest["errors"]):
        raise ValueError("failed shard execution")
    reports = manifest["reports"]
    if not isinstance(reports, dict) or set(reports) != set(selected):
        raise ValueError("execution does not match shard selection")
    outcomes = {"passed", "skipped", "failed"} if allow_failure else {"passed", "skipped"}
    for nodeid, phases in reports.items():
        _check_phases(nodeid, phases, outcomes)
    return collection


def _receipt(receipt: Path, returncode: int) -> dict[str, Any]:
    """The plugin's receipt, once every worker agreed on the collection and the exit status matches."""
    if not receipt.is_file():
        raise ValueError("pytest did not publish an execution receipt")
    evidence: dict[str, Any] = json.loads(receipt.read_text(encoding="utf-8"))
    collections = evidence["collections"]
    if not collections or any(collection != collections[0] for collection in collections):
        raise ValueError("workers did not agree on the full collection")
    if returncode != evidence["exitstatus"]:
        raise ValueError("pytest process and receipt exit status differ")
    return evidence


def _run(args: argparse.Namespace) -> None:
    identity = _identity()
    profile_path = Path(__file__).with_name("ci_test_durations.json").resolve()
    profile = load_timing_profile(profile_path)
    if args.workers < 1 or args.count < 1 or not 0 <= args.index < args.count:
        raise ValueError("invalid shard index/count/workers")
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    if list(output.iterdir()):
        raise ValueError("shard output directory must be empty")
    receipt = output / "execution.json"
    raw_coverage = output / ".coverage"
    config = {"index": args.index, "count": args.count, "receipt": str(receipt),
              "profile_path": str(profile_path), "partition_algorithm": _PARTITION_ALGORITHM,
              "partition_profile_sha256": profile.sha256}
    env = {**os.environ, _CONFIG_ENV: json.dumps(config), "COVERAGE_FILE": str(raw_coverage)}
    started = time.monotonic()
    result = subprocess.run([
        sys.executable, "-m", "pytest", "-p", "scripts.ci_shard", "-n", str(args.workers),
        "--dist=loadgroup",
        "--cov", "--cov-branch", "--cov-report=", "--cov-fail-under=0",
    ], env=env, check=False)
    elapsed = time.monotonic() - started
    if _identity() != identity:
        raise ValueError("checkout identity changed while pytest was running")
    if _digest(profile_path) != profile.sha256:
        raise ValueError("timing profile changed while pytest was running")
    evidence = _receipt(receipt, result.returncode)
    collections = evidence.pop("collections")
    manifest = {"schema": 1, **identity, "index": args.index, "count": args.count, "workers": args.workers,
                "collection": collections[0],
                "selected": _selection(collections[0], args.index, args.count, profile),
                "elapsed_seconds": elapsed, **evidence}
    # Preserve complete failed executions for diagnostic coverage without admitting them as success.
    _execution(manifest, args.count, args.index, profile, allow_failure=True)
    if not raw_coverage.is_file():
        raise ValueError("pytest did not produce coverage data")
    coverage = output / "coverage"
    raw_coverage.rename(coverage)
    manifest["coverage_sha256"] = _digest(coverage)
    (output / "manifest.json").write_text(json.dumps(manifest, sort_keys=True), encoding="utf-8")
    receipt.unlink()
    _execution(manifest, args.count, args.index, profile)


def _shard_manifest(shard: Path, index: int, count: int, identity: dict[str, str]) -> dict[str, Any]:
    if not shard.is_dir() or {path.name for path in shard.iterdir()} != {"manifest.json", "coverage"}:
        raise ValueError("unexpected or missing shard files")
    manifest: dict[str, Any] = json.loads((shard / "manifest.json").read_text(encoding="utf-8"))
    if manifest["schema"] != 1 or manifest["index"] != index or manifest["count"] != count:
        raise ValueError("incorrect shard identity")
    if any(manifest.get(key) != value for key, value in identity.items()):
        raise ValueError("shard belongs to a different checkout/run/attempt")
    if _digest(shard / "coverage") != manifest["coverage_sha256"]:
        raise ValueError("coverage checksum mismatch")
    return manifest


def _check_coverage(path: Path) -> None:
    # The dependency-free gate subcommand runs without coverage installed.
    from coverage import CoverageData  # noqa: PLC0415
    from coverage.exceptions import CoverageException  # noqa: PLC0415

    data = CoverageData(basename=str(path))
    try:
        data.read()
        if not data.has_arcs() or not data.measured_files():
            raise ValueError("shard lacks branch coverage data")
    except CoverageException as error:
        raise ValueError(f"invalid coverage database: {error}") from error


def _combine_coverage(staging: Path) -> tuple[float, float]:
    from coverage import Coverage  # noqa: PLC0415

    combined = Coverage()
    combined.combine(data_paths=[str(staging)], strict=True, keep=True)
    combined.save()
    total = combined.report(show_missing=True)
    combined.xml_report(outfile="coverage.xml")
    return total, combined.config.fail_under


def _combine(args: argparse.Namespace) -> None:
    identity = _identity()
    # A failed validation must not leave a previous report available for publication.
    Path("coverage.xml").unlink(missing_ok=True)
    profile = load_timing_profile()
    root = args.input.resolve()
    if args.count < 1 or {path.name for path in root.iterdir()} != {f"shard-{i}" for i in range(args.count)}:
        raise ValueError("coverage artifacts do not match the complete expected shard set")
    collections: list[list[str]] = []
    durations: list[float] = []
    execution_errors: list[str] = []
    with tempfile.TemporaryDirectory(prefix="daydream-coverage-") as temporary:
        staging = Path(temporary)
        for index in range(args.count):
            shard = root / f"shard-{index}"
            manifest = _shard_manifest(shard, index, args.count, identity)
            collections.append(_execution(manifest, args.count, index, profile, allow_failure=args.diagnostic))
            if args.diagnostic:
                try:
                    _execution(manifest, args.count, index, profile)
                except ValueError as error:
                    execution_errors.append(f"shard-{index}: {error}")
            if collections[-1] != collections[0]:
                raise ValueError("shards disagree on the full collection")
            _check_coverage(shard / "coverage")
            shutil.copyfile(shard / "coverage", staging / f".coverage.shard-{index}")
            durations.append(manifest["elapsed_seconds"])
        total, floor = _combine_coverage(staging)
    if execution_errors:
        raise ValueError("diagnostic coverage only; " + "; ".join(execution_errors))
    if total < floor:
        raise ValueError(f"combined coverage {total:.2f} is below {floor}")
    print(json.dumps({"shards": args.count, "tests": len(collections[0]),
                      "shard_seconds": durations, "coverage": total}, sort_keys=True))


def _gate(args: argparse.Namespace) -> None:
    if args.mode not in _GATES:
        raise ValueError("unknown CI gate mode")
    observed = (args.baseline_result, args.static_result, args.shard_result, args.coverage_result)
    if observed != _GATES[args.mode]:
        raise ValueError(f"{args.mode} gate requires baseline/static/shard/coverage results "
                         f"{_GATES[args.mode]}, observed {observed}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    run = commands.add_parser("run")
    run.add_argument("--index", type=int, required=True)
    run.add_argument("--count", type=int, required=True)
    run.add_argument("--workers", type=int, required=True)
    run.add_argument("--output", type=Path, required=True)
    combine = commands.add_parser("combine")
    combine.add_argument("--count", type=int, required=True)
    combine.add_argument("--input", type=Path, required=True)
    combine.add_argument("--diagnostic", action="store_true",
                         help="write complete failed-suite coverage, then reject unsuccessful execution")
    gate = commands.add_parser("gate")
    gate.add_argument("--mode", required=True)
    gate.add_argument("--baseline-result", default="skipped")
    gate.add_argument("--static-result", required=True)
    gate.add_argument("--shard-result", required=True)
    gate.add_argument("--coverage-result", required=True)
    args = parser.parse_args()
    try:
        {"run": _run, "combine": _combine, "gate": _gate}[args.command](args)
    except (KeyError, TypeError, ValueError, OSError) as error:
        parser.exit(1, f"ci-shard: {error}\n")


if __name__ == "__main__":
    main()
