"""Offline memory characterization of evidence recording and finalization consumers (#1714, #1719).

A standalone ``EvidenceRecorder`` receives synthetic backend events, with no models:
``--forks`` completed children of ``--turns`` turns whose tool result is ``--body-kb`` KB,
plus ``--root-invocations`` root invocations. Each scenario runs in a fresh subprocess.
Per stage it reports the tracemalloc peak above the stage's starting allocation (Python
heap), the kernel RSS high-water delta (``/proc/self/clear_refs``; includes native
pydantic-core buffers), bytes read (``/proc/self/io`` rchar; the table prints the bundle
stage's) and seconds:

- ``record``: recording every event, appending evidence as each invocation finishes;
- ``write``: the root's seal on recorder exit (and the snapshot callback);
- ``summarize``: run info over the written run directory (``daydream summarize``);
- ``bundle``: ``write_run_bundle``, the ``--dump-artifacts`` projection of the frozen run;
- ``capture``: ``capture_run_record`` (trajectory evidence only; no review sidecars).

RSS and bytes read need Linux ``/proc`` and read 0 elsewhere. After:
``uv run --frozen python scripts/measure_finalization_memory.py``. Before: extract the base with
``git archive <base> daydream | tar -x -C <base tree>``, then, from outside the checkout,
``PYTHONPATH=<base tree> uv run --frozen --project <checkout> python <checkout>/scripts/<this file>``.
Add ``--forks 10 --body-kb 1 --turns 1000`` for a metadata-heavy row.
"""

from __future__ import annotations

import argparse
import json
import resource
import subprocess
import sys
import tempfile
import time
import tracemalloc
from pathlib import Path
from types import SimpleNamespace
from typing import TYPE_CHECKING

import anyio

# Import lazily loaded consumers up front so stage figures exclude module loading.
import daydream.git.snapshot
import daydream.immutable_review
import daydream.producer_provenance
import daydream.retry  # noqa: F401
from daydream.artifacts.models import ArtifactTreeSnapshot
from daydream.backends import TextEvent, ToolResultEvent, ToolStartEvent, TurnEndEvent
from daydream.evidence.accumulator import accumulate
from daydream.evidence.journal import read_document_view
from daydream.evidence.lifecycle import fork_scope
from daydream.evidence.models import (
    DAYDREAM_DIRNAME,
    DOCUMENT_SUFFIX,
    RUN_DOCUMENT_NAME,
    DaydreamPhase,
    DaydreamRunFlow,
    collect_trajectory_paths,
    run_directory,
    run_document_path,
)
from daydream.evidence.recorder import EvidenceRecorder
from daydream.repo_config import RepoConfig
from daydream.review_profile import ResolvedProfile, build_default_profile
from daydream.review_publish.models import render_run_info, usage_from_documents
from daydream.run_bundle import write_run_bundle
from daydream.run_record.capture import capture_run_record
from daydream.run_record.store import commit_run
from daydream.run_session import BackendPool, RunSession
from daydream.run_spec import EvidenceOptions, ModelChoice, ModelPolicy, RunSpec

if TYPE_CHECKING:
    from daydream.evidence.accumulator import AttemptAccumulator
    from daydream.evidence.journal import RunWriteSnapshot

MIB = 1024 * 1024
SESSION = "0d1714aa-0000-4000-8000-000000000000"
STAGES = ("record", "write", "summarize", "bundle", "capture")


PROC = Path("/proc/self")


def _proc_value(path: str, field: str) -> int:
    if not PROC.is_dir():
        return 0
    for line in Path(path).read_text().splitlines():
        if line.startswith(field + ":"):
            return int(line.split()[1])
    raise RuntimeError(f"{path} has no {field}")


class Stage:
    """Python heap peak, RSS high-water delta, bytes read and seconds for one stage."""

    def __init__(self, result: dict[str, float], name: str) -> None:
        self.result, self.name = result, name

    def __enter__(self) -> Stage:
        if PROC.is_dir():
            (PROC / "clear_refs").write_text("5")  # reset VmHWM to the current VmRSS
        self.rss = _proc_value("/proc/self/status", "VmRSS")
        self.traced = tracemalloc.get_traced_memory()[0]
        tracemalloc.reset_peak()
        self.read = _proc_value("/proc/self/io", "rchar")
        self.started = time.perf_counter()
        return self

    def __exit__(self, *exc: object) -> None:
        self.result[f"{self.name}_s"] = time.perf_counter() - self.started
        self.result[f"{self.name}_peak"] = (tracemalloc.get_traced_memory()[1] - self.traced) / MIB
        self.result[f"{self.name}_rss"] = (_proc_value("/proc/self/status", "VmHWM") - self.rss) / 1024
        self.result[f"{self.name}_read"] = (_proc_value("/proc/self/io", "rchar") - self.read) / MIB


def _drive(inv: AttemptAccumulator, turns: int, body: str) -> None:
    for turn in range(turns):
        inv.observe(TextEvent(text=f"turn {turn}"))
        inv.observe(ToolStartEvent(id=f"t{turn}", name="Read", input={"file_path": f"f{turn}.py"}))
        inv.observe(ToolResultEvent(id=f"t{turn}", output=body, is_error=False))
        inv.observe(TurnEndEvent(message_id=f"m{turn}"))


def _record(frozen: Path, forks: int, turns: int, root_invocations: int, body: str,
            result: dict[str, float]) -> RunWriteSnapshot:
    """Record the synthetic run into *frozen* and return the root's final write snapshot."""
    snapshots: list[RunWriteSnapshot] = []

    async def record() -> None:
        recorder = EvidenceRecorder(
            path=run_document_path(run_directory(frozen / DAYDREAM_DIRNAME, SESSION)), run_flow=DaydreamRunFlow.DEEP,
            target_dir=frozen, agent_model_name="synthetic", session_id=SESSION,
            on_write=lambda _recorder, snapshot: snapshots.append(snapshot),
        )
        write = Stage(result, "write")
        async with recorder:
            cpu = time.process_time()
            with Stage(result, "record"):
                for index in range(forks):
                    async with fork_scope(recorder, f"reviewer-{index}") as child, \
                            accumulate(child, DaydreamPhase.REVIEW) as inv:
                        _drive(inv, turns, body)
                for _ in range(root_invocations):
                    async with accumulate(recorder, DaydreamPhase.REVIEW) as inv:
                        _drive(inv, turns, body)
            result["record_cpu_s"] = time.process_time() - cpu
            write.__enter__()
        write.__exit__()

    anyio.run(record)
    return snapshots[-1]


def _consume(tmp: Path, frozen: Path, final: RunWriteSnapshot, result: dict[str, float]) -> None:
    """Measure the summarize, bundle and capture consumers over the written run."""
    with Stage(result, "summarize"):
        paths = collect_trajectory_paths(run_directory(frozen / DAYDREAM_DIRNAME, SESSION))
        render_run_info(usage_from_documents((read_document_view(path.read_bytes()) for path in paths), {}))
    (tmp / "source").mkdir()
    artifacts = ArtifactTreeSnapshot(SESSION, frozen, (), final)
    bundle = tmp / "bundle"
    with Stage(result, "bundle"):
        write_run_bundle(bundle, artifacts=artifacts, trajectories=final)
    assert (bundle / RUN_DOCUMENT_NAME).is_file()
    # identity=None skips review sidecars; a captured source supplies the final head without Git.
    work = SimpleNamespace(source=tmp / "source", repo=tmp / "source", head_sha="0" * 40, head_branch="main",
                           base_branch="main", captured_source=SimpleNamespace(source_id=None))
    with Stage(result, "capture"):
        capture_run_record(
            artifacts=artifacts,
            artifact_session=SimpleNamespace(code_workspace=None, owner=SimpleNamespace(root=tmp / "owner")),  # type: ignore[arg-type]
            original_task=None, identity=None, outcome="success",
            session=RunSession(
                spec=RunSpec(evidence=EvidenceOptions(store_path=tmp / "store")), repo=RepoConfig(),
                work=work,  # type: ignore[arg-type]
                profile=ResolvedProfile(build_default_profile(), "default"),
                backends=BackendPool(ModelPolicy(ModelChoice(), RepoConfig())),
            ),
        )
    assert len(list((tmp / "store" / "runs").glob("*.jsonl"))) == 1


def scenario(forks: int, body_kb: int, turns: int, root_invocations: int) -> dict[str, float]:
    result: dict[str, float] = {}
    with tempfile.TemporaryDirectory() as raw:
        tmp = Path(raw).resolve()  # macOS temp dirs sit under the /var symlink
        frozen = tmp / "run" / "frozen"  # the dataset store must not overlap the frozen tree's parent
        tracemalloc.start()
        final = _record(frozen, forks, turns, root_invocations, "x" * (body_kb * 1024), result)
        written = sorted(frozen.glob(f".daydream/runs/*/**/*{DOCUMENT_SUFFIX}"))
        result["docs"] = len(final.documents)
        result["run_mib"] = sum(path.stat().st_size for path in written) / MIB
        result["largest_mib"] = max(path.stat().st_size for path in written) / MIB
        _consume(tmp, frozen, final, result)
        tracemalloc.stop()
    result["maxrss"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    parser.add_argument("--forks", type=int, nargs="+", default=[10, 40])
    parser.add_argument("--body-kb", type=int, nargs="+", default=[10, 50])
    parser.add_argument("--turns", type=int, default=20)
    parser.add_argument("--root-invocations", type=int, default=4)
    parser.add_argument("--scenario", nargs=2, type=int, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.scenario:
        store_defaults = commit_run.__kwdefaults__
        assert store_defaults is not None
        store_defaults["max_record_bytes"] = 1 << 34  # admit every scenario
        forks, body_kb = args.scenario
        print(json.dumps(scenario(forks, body_kb, args.turns, args.root_invocations)))
        return
    header = ["forks", "body KB", "docs", "run MiB", "largest MiB"]
    header += [f"{stage} {kind}" for stage in STAGES for kind in ("peak MiB", "RSS MiB", "s")]
    header += ["record CPU s", "bundle read MiB", "maxrss MiB"]
    print("| " + " | ".join(header) + " |")
    print("|" + "---|" * len(header))
    for body_kb in args.body_kb:
        for forks in args.forks:
            output = subprocess.run(
                [sys.executable, __file__, "--scenario", str(forks), str(body_kb), "--turns", str(args.turns),
                 "--root-invocations", str(args.root_invocations)],
                check=True, capture_output=True, text=True,
            ).stdout.strip().splitlines()[-1]
            row = json.loads(output)
            cells = [str(forks), str(body_kb), f"{row['docs']:.0f}", f"{row['run_mib']:.2f}",
                     f"{row['largest_mib']:.2f}"]
            for stage in STAGES:
                cells += [f"{row[stage + '_peak']:.2f}", f"{row[stage + '_rss']:.1f}", f"{row[stage + '_s']:.3f}"]
            cells += [f"{row['record_cpu_s']:.3f}", f"{row['bundle_read']:.2f}", f"{row['maxrss']:.1f}"]
            print("| " + " | ".join(cells) + " |")


if __name__ == "__main__":
    main()
