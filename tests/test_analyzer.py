"""Trajectory resolution, finding/location arithmetic, and source-quality metrics."""

import json
import math
import os
import subprocess
from contextlib import ExitStack
from pathlib import Path
from typing import Any, Literal

import pytest

from daydream import _tree_sitter_safety as safety
from daydream.archive import finalize_archive_run
from daydream.archive.manifest import archive_recorder_provenance_from_snapshot
from daydream.artifact_visibility import ArtifactEvidenceProvenance, ArtifactTreeSnapshot, ArtifactVisibilityError
from daydream.artifacts.filesystem import manifest_tree
from daydream.artifacts.ownership import CodeWorkspace
from daydream.backends import MetricsEvent, ResultEvent, TextEvent
from daydream.deep.records import RECORD_SOURCE_UIDS_KEY
from daydream.eval import quality as quality_mod
from daydream.eval.analyzer import (
    _agent_label,
    analyze_costs,
    analyze_findings,
    analyze_location,
    analyze_quality,
    analyze_session,
    analyze_shipped_duplication,
)
from daydream.git_ops import search_files
from daydream.run_snapshot import ArchiveRunSnapshot, ManifestRunIdentity, RunPhaseCapabilities
from daydream.trajectory import (
    DOCUMENT_SUFFIX,
    RUN_DOCUMENT_NAME,
    DaydreamPhase,
    DaydreamRunFlow,
    EvidenceRecorder,
    RunWriteSnapshot,
    summarize_run,
)
from tests.harness.git_helpers import git
from tests.harness.trajectory import evidence_reference, make_recorder


def _snapshot(store: Path, root: dict[str, Any], *forks: dict[str, Any], cutoff_at: str = "2026-01-01T00:00:10Z",
    status: Literal["complete", "partial"] = "complete",
) -> RunWriteSnapshot:
    """Freeze explicitly identified fixture documents in *store*, each named by its ``_source_file``."""
    documents = [evidence_reference(payload, store / f"{index}{DOCUMENT_SUFFIX}",
                                    logical_path=Path(payload["_source_file"]))
                 for index, payload in enumerate((root, *forks))]
    return RunWriteSnapshot(status=status, cutoff_at=cutoff_at, root_trajectory_id=root["trajectory_id"],
                            documents=tuple(documents))


def _finalize_strict_archive(recorder: EvidenceRecorder, snapshot: RunWriteSnapshot, config: Any, target: Path,
) -> None:
    """Run strict finalization; the re-attested target tree must exclude the archive directory."""
    session_id = recorder.session_id
    finalize_archive_run(run=ArchiveRunSnapshot(recorder_provenance=archive_recorder_provenance_from_snapshot(
                write_snapshot=snapshot, run_flow=recorder.run_flow,
            ),
            identity=ManifestRunIdentity(backend="claude", review_backend=None, review_model=None,
                fix_backend="claude" if recorder.run_flow is DaydreamRunFlow.NORMAL else None,
                test_backend="claude" if recorder.run_flow is DaydreamRunFlow.NORMAL else None,
                review_only=False, profile=None,
                phases=RunPhaseCapabilities(merge=recorder.run_flow is DaydreamRunFlow.NORMAL,
                    fix=recorder.run_flow is DaydreamRunFlow.NORMAL, test=recorder.run_flow is DaydreamRunFlow.NORMAL,
                    push=False, remote_ci=False,
                ),
            ), trajectories=snapshot,
        ),
        artifacts=ArtifactTreeSnapshot(
            session_id=session_id, workspace_key="workspace", root=target, manifest=manifest_tree(target),
            destinations=(),
        ),
        artifact_provenance=ArtifactEvidenceProvenance(
            workspace_key="workspace", session_id=session_id, public_source=target,
            # Live-root-relative routes retain their paths inside the frozen copy.
            live_root=target,
        ), config=config, work=None,
    )


def test_evaluation_uses_frozen_bytes_status_and_cutoff(tmp_path: Path) -> None:
    root: dict[str, Any] = {"session_id": "frozen", "trajectory_id": "frozen", "_source_file": RUN_DOCUMENT_NAME,
        "steps": [{"timestamp": "2026-01-01T00:00:02Z"}, {"timestamp": "2026-01-01T00:00:03Z"}],
        "final_metrics": {"total_cost_usd": 0.5},
        "extra": {"partial": False, "run_started_at": "2026-01-01T00:00:00Z",
            "run_ended_at": "2026-01-01T00:00:10Z", "snapshot_at": "2026-01-01T00:00:04Z"},
    }
    snapshot = _snapshot(tmp_path / "evidence", root, status="partial", cutoff_at="2026-01-01T00:00:10Z")
    snapshot.validate("frozen")
    live_path = tmp_path / ".daydream" / "runs" / "frozen" / RUN_DOCUMENT_NAME
    root["final_metrics"]["total_cost_usd"] = 99.0
    root["extra"]["run_ended_at"] = "2026-01-01T00:01:00Z"
    del root["extra"]["snapshot_at"]
    evidence_reference(root, live_path)

    result = analyze_session(tmp_path / ".daydream", summary=summarize_run(snapshot))

    assert result["cost"]["total_cost_usd"] == 0.5
    assert result["timing"]["total_wall_clock_seconds"] is None
    assert result["timing"]["by_agent"] == [{"agent": "main", "duration_seconds": 1.0}]


def test_training_signals_preserve_independent_fork_outcomes_in_archive(tmp_path: Path, archive_dir: Path) -> None:
    from daydream.run_config import RunConfig

    call = {"tool_call_id": "call-1", "function_name": "Read", "arguments": {}}
    step = {"step_id": 1, "tool_calls": [call]}
    completed = {"source_call_id": "call-1", "content": "output"}
    population: dict[str, list[dict[str, Any]]] = {
        "failed": [step | {"observation": {"results": [completed | {"extra": {"is_error": True}}]}}],
        "interrupted": [step | {"observation": {"results": [completed | {"extra": {"status": "interrupted"}}]}}],
        "cancelled": [step | {"observation": {"results": [completed | {"extra": {"cancelled": True}}]}}],
        "unpaired": [step | {"observation": {"results": [{"source_call_id": None, "content": "interrupted",
            "extra": {"is_error": True, "status": "interrupted"}}]}}],
        "step-local": [step, {"step_id": 2,
            "observation": {"results": [completed | {"extra": {"is_error": False}}]}}],
        "explicit-unmatched": [{"step_id": 1, "extra": {"unmatched_tool_results": ["another"]}}],
        "legacy-missing": [step | {"observation": {"results": [completed]}}],
        "legacy-empty": [step | {"observation": {"results": [completed | {"extra": {}}]}}],
        "legacy-error-string": [step | {"observation": {"results": [completed | {"extra": {"is_error": "true"}}]}}],
        "legacy-cancel-int": [step | {"observation": {"results": [completed | {"extra": {"cancelled": 1}}]}}],
        "legacy-list": [step | {"observation": {"results": [completed | {"extra": []}]}}],
        "content": [step | {"timestamp": "2026-01-01T00:00:01Z", "source": "agent", "message": "four",
                            "reasoning_content": "abc", "observation": {"results": [completed | {"content": " "}]}},
                    {"step_id": 2, "timestamp": "2026-01-01T00:00:02Z", "source": "agent", "message": "x"},
                    {"step_id": 3, "timestamp": "2026-01-01T00:00:04Z", "source": "user", "message": "unscored"}],
    }
    target = tmp_path / "workspace"
    target.mkdir()
    recorder = make_recorder(target, session_id="training-outcomes")
    root = _root_trajectory(recorder.session_id)
    snapshot = _snapshot(tmp_path / "evidence", root, *(
        root | {"_source_file": f"{name}{DOCUMENT_SUFFIX}", "trajectory_id": name, "steps": steps}
        for name, steps in population.items()
    ))
    _finalize_strict_archive(recorder, snapshot, RunConfig(run_eval=True, archive=True), target)
    evaluation = json.loads((archive_dir / "runs/training-outcomes/evaluation.json").read_text())
    result = evaluation["training_signals"]
    assert {row["trajectory"]: (row["noise_flags"], row["training_quality"]) for row in result["trajectories"]} == {
        "failed": (["failed_tool_result"], "review"),
        "interrupted": (["incomplete_tool_call"], "review"),
        "cancelled": (["incomplete_tool_call"], "review"),
        "unpaired": (["incomplete_tool_call"], "review"),
        "step-local": (["incomplete_tool_call", "unmatched_tool_result"], "review"),
        "explicit-unmatched": (["unmatched_tool_result"], "review"),
        "legacy-missing": ([], "clean"), "legacy-empty": ([], "clean"), "legacy-error-string": ([], "clean"),
        "legacy-cancel-int": ([], "clean"), "legacy-list": ([], "clean"), "content": (["empty_tool_result"], "review"),
    }
    content = next(row for row in result["trajectories"] if row["trajectory"] == "content")
    assert (content["steps"], content["has_reasoning"], content["tool_calls"], content["reasoning_fraction"]) == (
        3, True, 1, 0.375)
    assert evaluation["timing"]["by_agent"] == [{"agent": "content", "duration_seconds": 3.0}]
    assert (result["total_trajectories"], result["clean_for_training"], result["needs_review"]) == (12, 5, 7)


def test_analyze_costs_aggregates_legacy_fork_metrics(tmp_path: Path) -> None:
    """A root without the whole-run metric scope bills its rows by summing every document's own totals."""
    root = _root_trajectory("legacy") | {"final_metrics": {"total_cost_usd": 1.0}}
    fork = root | {"_source_file": f"fork{DOCUMENT_SUFFIX}", "trajectory_id": "fork",
                   "final_metrics": {"total_cost_usd": 0.5}}

    result = analyze_costs(summarize_run(_snapshot(tmp_path / "evidence", root, fork)))

    assert result["total_cost_usd"] == 1.5
    assert [(row["agent"], row["cost_usd"]) for row in result["by_agent"]] == [("main", 1.0), ("fork", 0.5)]
    # A fork document is labeled by its descriptor without the fork identity digest.
    assert _agent_label(f"deep-python--{'a' * 64}{DOCUMENT_SUFFIX}") == "deep-python"


async def test_analyze_costs_assigns_nested_forks_their_own_metrics(tmp_path: Path, archive_dir: Path) -> None:
    """One recorded workload owns raw-tool accounting, transitive billing and persisted evaluation.

    Regressions in alias classification or fork subtraction must change this run's exact histogram,
    cache ratio or index row; isolated analyzer dictionaries cannot prove the recorder's folded scope.
    """
    from daydream.backends import DiagnosticEvent, ToolResultEvent, ToolStartEvent
    from daydream.run_config import RunConfig

    workspace = tmp_path / "workspace"
    workspace.mkdir()
    daydream_dir = workspace / ".daydream"
    snapshots: list[RunWriteSnapshot] = []
    recorder = make_recorder(
        workspace,
        on_write=lambda _rec, snapshot: snapshots.append(snapshot),
        path=daydream_dir / "runs" / "nested-forks" / RUN_DOCUMENT_NAME,
        agent_model_name="opus",
        session_id="nested-forks",
    )
    tool_names = (
        "Write", "write", "Edit", "edit", "MultiEdit", "multiedit", "NotebookEdit", "notebookedit",
        "patch", "apply_patch", "Read", "read", "shell", "bash", "custom",
    )
    async with recorder:
        async with recorder.invocation(phase=DaydreamPhase.REVIEW) as inv:
            inv.observe(TextEvent(text="main"))
            # One native event stream contains aliases from the supported adapters; production
            # records and analyzes the mixed workload together, preserving the original names.
            for index, name in enumerate(tool_names):
                inv.observe(ToolStartEvent(str(index), name, {}))
                inv.observe(ToolResultEvent(str(index), "recorded output", False))
            inv.observe(MetricsEvent("main", 140, 14, 14, 0.00006))
            inv.observe(ResultEvent(structured_output=None, continuation=None))
        async with recorder.fork("empty-child") as empty:
            pass
        async with recorder.fork("outer") as outer:
            async with outer.invocation(phase=DaydreamPhase.DEEP) as inv:
                inv.observe(TextEvent(text="outer"))
                inv.observe(DiagnosticEvent("codex_parser_coverage", "bounded parser evidence", {}))
                inv.observe(DiagnosticEvent("arbitrary_backend_note", "retained raw evidence", {}))
                inv.observe(DiagnosticEvent("codex_transport_coverage", "bounded transport evidence", {}))
                inv.observe(DiagnosticEvent("codex_parser_coverage", "repeated parser evidence", {}))
                inv.observe(MetricsEvent("outer", 20, 2, 2, 0.2))
                inv.observe(ResultEvent(structured_output=None, continuation=None))
            async with outer.fork("inner") as inner:
                async with inner.invocation(phase=DaydreamPhase.DEEP) as inv:
                    inv.observe(TextEvent(text="inner"))
                    inv.observe(MetricsEvent("inner", 30, 3, 3, 0.3))
                    inv.observe(ResultEvent(structured_output=None, continuation=None))
    snapshot = snapshots[-1]
    snapshot.validate(recorder.session_id)
    assert not empty.path.exists()
    root = snapshot.documents[0].validated_payload(recorder.session_id)
    assert root["final_metrics"]["total_prompt_tokens"] == 190
    assert root["final_metrics"]["total_cost_usd"] == pytest.approx(0.50006)
    # Phase shares fold with their forks, nested ones included, and sum to the root total.
    assert {phase: (share.prompt, share.cached, share.cost) for phase, share in recorder.usage.phases.items()} == {
        "review": (140, 14, 0.00006), "deep": (50, 5, 0.5)}
    assert not any(item.get("descriptor") == "empty-child" for item in root["extra"]["subtrajectories"])

    _finalize_strict_archive(recorder, snapshot, RunConfig(run_eval=True, archive=True), workspace)
    archived = archive_dir / "runs" / recorder.session_id
    result = json.loads((archived / "evaluation.json").read_text())
    assert not {"coverage", "grounding", "exploration_utilization"} & result.keys()
    costs = result["cost"]
    by_agent = {agent["agent"]: agent for agent in costs["by_agent"]}
    assert {name: agent["cost_usd"] for name, agent in by_agent.items()} == {
        "main": pytest.approx(0.00006),
        "outer": pytest.approx(0.2),
        "inner": pytest.approx(0.3),
    }
    assert {name: agent["steps"] for name, agent in by_agent.items()} == {"main": 1, "outer": 1, "inner": 1}
    assert costs["total_cost_usd"] == pytest.approx(0.50006)
    assert costs["total_input_tokens"] == costs["total_prompt_tokens_raw"] == 190
    assert costs["total_completion_tokens"] == 19
    assert costs["total_cached_tokens"] == 19 and costs["cache_hit_rate"] == 0.1
    assert sum(agent["cost_usd"] for agent in by_agent.values()) == pytest.approx(costs["total_cost_usd"])
    expected_tools = dict.fromkeys(tool_names, 1)
    assert result["tools"] == {
        "total_calls": 15,
        "by_type": expected_tools,
        "by_agent": {"main": expected_tools, "outer": {}, "inner": {}},
        "write_ratio": 0.6667,
    }
    outer_signals = next(row for row in result["training_signals"]["trajectories"] if row["trajectory"] == "outer")
    assert outer_signals["noise_flags"] == ["incomplete_telemetry", "parser_coverage_gap"]
    manifest = json.loads((archived / "manifest.json").read_text())
    assert manifest["metrics"]["total_cost_usd"] == pytest.approx(0.50006)
    import sqlite3
    from contextlib import closing

    with closing(sqlite3.connect(archive_dir / "index.db")) as connection:
        assert connection.execute("SELECT total_cost_usd, total_prompt_tokens FROM runs").fetchone() == (
            pytest.approx(0.50006),
            190,
        )


def _artifact_provenance(
    *, public_source: Path, private_base: Path, workspace_key: str = "workspace-key", session_id: str = "session-id",
) -> Any:
    """Construct exact current-owner provenance without assuming a default root."""

    live = private_base / workspace_key / "runs" / session_id / "live"
    return ArtifactEvidenceProvenance(
        workspace_key=workspace_key, session_id=session_id, public_source=public_source, live_root=live,
    )


def _deep_dirs(tmp_path: Path) -> tuple[Path, Path]:
    """Create and return ``(daydream_dir, deep_dir)`` under ``tmp_path``."""
    dd = tmp_path / ".daydream"
    deep = dd / "deep"
    deep.mkdir(parents=True)
    return dd, deep


def _root_trajectory(session_id: str) -> dict[str, Any]:
    """A minimal root document view ``analyze_session`` accepts as frozen input."""
    return {"_source_file": RUN_DOCUMENT_NAME, "session_id": session_id, "trajectory_id": session_id,
        "agent": {"name": "daydream", "model_name": "test"}, "steps": [], "final_metrics": {},
    }


def _quality_workspace(tmp_path: Path, files: dict[str, str], name: str = "workspace") -> Path:
    """Create a temp workspace with the given ``{relative_path: content}`` files."""
    ws = tmp_path / name
    ws.mkdir(parents=True)
    for rel, content in files.items():
        target = ws / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(content)
    return ws


def _quality(tmp_path: Path, files: dict[str, str], *, name: str = "workspace", **kwargs: Any,) -> dict[str, Any]:
    """Build a workspace with ``files`` and analyze its ``.daydream`` quality."""
    return analyze_quality(_quality_workspace(tmp_path, files, name) / ".daydream", **kwargs)


def _big_function(max_x: int) -> str:
    """Build an if/elif chain with max_x+1 complexity and 2*max_x+2 SLOC."""
    lines = ["def big(x):", "    if x == 1:", "        return 1"]
    for i in range(2, max_x + 1):
        lines.append(f"    elif x == {i}:")
        lines.append(f"        return {i}")
    lines.append("    return 0")
    return "\n".join(lines) + "\n"


def test_quality_excludes_vendored_and_internal_dirs(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Standalone candidate scope prunes excluded trees and generated candidates before traversal."""
    ws = _quality_workspace(tmp_path,
        {
            "app.py": "def f(x):\n    return x\n",
            ".daydream/deep/fixture.py": "def g(x):\n    return x\n",
            "node_modules/pkg/index.py": "def h(x):\n    return x\n",
            "sub/venv/lib/x.py": "def i(x):\n    return x\n",
            "daydream/atif/models.py": "def j(x):\n    return x\n",
            "sub/vendor/lib/x.py": "def k(x):\n    return x\n",
            "vendorish/mod.py": "VALUE = 1\n",
            "eligible.py/child.py": "CHILD = 2\n",
            "api_generated.py": "GENERATED = 3\n", "svc.pb.py": "PROTOBUF = 4\n",
            "third_party/lib/t.py": "THIRD_PARTY = 5\n", "migrations/0001_init.py": "MIGRATION = 6\n",
            "gen_tool.py": "# Code generated by protoc. DO NOT EDIT.\nGENERATED = 7\n",
        },
    )
    outside = tmp_path / "external"
    outside.mkdir()
    (outside / "external.py").write_text("EXTERNAL = 3\n")
    (ws / "linked.py").symlink_to(outside, target_is_directory=True)
    (ws / "linked_file.py").symlink_to(outside / "external.py")
    excluded = {ws / ".daydream", ws / "node_modules", ws / "sub/venv", ws / "daydream/atif", ws / "sub/vendor"}
    excluded.add(ws / "linked.py")
    scandir = os.scandir

    def scan(path: Any) -> Any:
        if isinstance(path, (str, bytes, os.PathLike)) and Path(os.fsdecode(path)) in excluded:
            raise AssertionError(f"excluded subtree must be pruned before traversal: {path!r}")
        return scandir(path)

    monkeypatch.setattr(os, "scandir", scan)
    result = analyze_quality(ws / ".daydream", candidate_paths={"app.py", "api_generated.py"})
    assert result["scoped_files"] == 1
    assert list(result["per_file"]) == ["app.py"]


def test_quality_git_scope_confines_targets_and_clone_peers(
    git_repo: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Git membership owns reads and clones in a linked worktree; standalone peer tests cannot
    detect ignored pollution."""
    workspace = tmp_path / "linked"
    git(git_repo, "worktree", "add", "--detach", str(workspace), "HEAD")
    block = "    if x > 1:\n        return 1\n    return 0\n"
    solo_block = "    if y > 7:\n        return 8\n    return 9\n"
    contents = {
        "app.py": "def app(x):\n" + block,
        "solo.py": "def solo(y):\n" + solo_block,
        "peer.py": "def peer(x):\n" + block,
        "deps/tracked.py": "def tracked(x):\n" + block,
        ".rules/hidden.py": "HIDDEN = 2\n",
        "ignored/artifact.py": "def artifact(y):\n" + solo_block,
        "cache/dependency.py": "def dependency(y):\n" + solo_block,
        "vendor/excluded.py": "VENDOR = 3\n",
        "generated.py": "# Code generated by protoc. DO NOT EDIT.\nGENERATED = 4\n",
        "replaced/secret.py": "SECRET = 5\n",
    }
    (workspace / ".gitignore").write_text("deps/\nignored/\ncache/\n")
    for relative, content in contents.items():
        target = workspace / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(content)
    git(workspace, "add", "app.py", "solo.py", ".rules", "vendor", "generated.py", "replaced")
    git(workspace, "add", "-f", "deps/tracked.py")
    outside = tmp_path / "external-source"
    outside.mkdir()
    (outside / "secret.py").write_text("SECRET = 99\n")
    (workspace / "linked.py").symlink_to(outside / "secret.py")
    git(workspace, "add", "linked.py")
    (workspace / "replaced/secret.py").unlink()
    (workspace / "replaced").rmdir()
    (workspace / "replaced").symlink_to(outside, target_is_directory=True)
    os.mkfifo(workspace / "pipe.py")

    allowed_reads = {"app.py", "solo.py", "peer.py", "deps/tracked.py", ".rules/hidden.py", "generated.py"}
    reads: list[str] = []
    open_path, scandir = Path.open, os.scandir

    def open_source(path: Path, *args: Any, **kwargs: Any) -> Any:
        if path.is_relative_to(workspace) and path.suffix == ".py":
            relative = str(path.relative_to(workspace))
            assert relative in allowed_reads, f"out-of-scope Python read: {relative}"
            reads.append(relative)
        return open_path(path, *args, **kwargs)

    def scan(path: Any) -> Any:
        if isinstance(path, (str, bytes, os.PathLike)):
            assert not Path(os.fsdecode(path)).is_relative_to(workspace), "Git quality must not recursively traverse"
        return scandir(path)

    monkeypatch.setattr(Path, "open", open_source)
    monkeypatch.setattr(os, "scandir", scan)
    result = analyze_quality(workspace / ".daydream")
    expected = [".rules/hidden.py", "app.py", "deps/tracked.py", "peer.py", "solo.py"]
    assert result["scoped_files"] == len(expected)
    assert list(result["per_file"]) == expected
    assert sorted(reads) == sorted(allowed_reads)
    assert result["per_file"]["app.py"]["verbosity"] == 0.75
    assert result["per_file"]["solo.py"]["verbosity"] == 0.0

    (workspace / "peer.py").write_text("PEER = 6\n")
    assert analyze_quality(workspace / ".daydream", candidate_paths={"app.py"})["verbosity"] == 0.75
    (workspace / "deps/tracked.py").write_text("TRACKED = 7\n")
    assert analyze_quality(workspace / ".daydream", candidate_paths={"app.py"})["verbosity"] == 0.0


@pytest.mark.parametrize("source_state", ["missing", "symlink"])
def test_quality_reattests_workspace_after_git_inventory(
    git_repo: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, source_state: str,
) -> None:
    """Root changes around real Git inventory remain unavailable or unsafe, without widening scope."""
    (git_repo / "app.py").write_bytes(b"ORIGINAL = 1\n")
    moved = tmp_path / "moved-source"
    replacement = tmp_path / "replacement"
    replacement.mkdir()
    (replacement / "app.py").write_bytes(b"REPLACEMENT = 2\n")
    inventory = search_files

    def enumerate_then_change(*args: Any, **kwargs: Any) -> list[str]:
        paths = inventory(*args, **kwargs)
        git_repo.rename(moved)
        if source_state == "symlink":
            git_repo.symlink_to(replacement, target_is_directory=True)
        return paths

    monkeypatch.setattr(quality_mod, "search_files", enumerate_then_change)
    with pytest.raises(ArtifactVisibilityError) as caught:
        analyze_quality(tmp_path / "frozen/.daydream", code_workspace=git_repo)
    if source_state == "missing":
        assert type(caught.value).__name__ == "ArtifactSourceUnavailableError"
    else:
        assert type(caught.value) is ArtifactVisibilityError
    assert (moved / "app.py").read_bytes() == b"ORIGINAL = 1\n"
    assert (replacement / "app.py").read_bytes() == b"REPLACEMENT = 2\n"
    if source_state == "missing":
        assert not git_repo.exists()


def test_analyze_session_reads_quality_from_explicit_code_workspace(tmp_path: Path,) -> None:
    """Analyze one package before/after source edits, independently of its frozen review root.

    Literal per-file metrics expose rule regressions within a mixed source tree. The later edits
    prove post-fix measurement rather than cached pre-fix results or reconstructed public artifacts.
    """
    from textwrap import dedent

    files = {
        "pkg/views.py": dedent("""\
            def copied(items):
                return [item for item in items]
            def streamed(items):
                return (item for item in items)
            def filtered(items):
                return [item for item in items if item > 0]
            def paired(left, right):
                return [item for item in left for other in right]
            def selected_list(values):
                return [x for x in values FILTERS]
            def selected_set(values):
                return {x for x in values FILTERS}
            def selected_dict(values):
                return {x: x for x in values FILTERS}
            def selected_stream(values):
                return (x for x in values FILTERS)
            """).replace("FILTERS", _TEN_COMPREHENSION_FILTERS),
        "pkg/forward.py": dedent("""\
            def add(left, right):
                return left + right
            def documented(left, right):
                "Pass through."
                return add(left, right)
            def plain(left, right):


                return add(left, right)
            def annotated(left: int, right: int):
                return add(left, right)
            def with_literal(left):
                return add(left, 42)
            def with_keywords(left, right):
                return add(left=left, right=right)
            def with_splat(*values):
                return add(*values)
            def with_default(left=1, right=2):
                return add(left, right)
            """),
        "pkg/queue.py": dedent("""\
            def process(items):
                for item in items:
                    if len(items) == 0:
                        return None
                    consume(item)
            def nonempty(items):
                while items:
                    if not items:
                        break
            def counted(items):
                while len(items) > 0:
                    if not items:
                        break
            def conditional(items):
                while should_continue(items):
                    if not items:
                        break
            def draining(items):
                while items:
                    item = items.pop()
                    if not items:
                        break
            def clearing(items):
                while items:
                    items.clear()
                    if not items:
                        break
            def watched(items):
                while items:
                    observed = inspect()
                    if not items:
                        break
            def ladder(a, b, c):
                if a:
                    if b:
                        if c:
                            return 1
                return 0
            def repeated_first(value):
                if value > 1:
                    return 1
                return 0
            def repeated_second(value):
                if value > 1:
                    return 1
                return 0
            """),
        "pkg/calculate.py": dedent("""\
            def simple(x):
                pending = x + 1
                return pending * 2
            def same_row(x):
                local = x + 1; return local * 2
            def same_and_later(x):
                candidate = x + 1; print(candidate)
                return candidate * 2
            def reassigned(x):
                updated = x + 1
                updated = x + 2
                return updated * 2
            def with_nested(x):
                outer = x + 1
                def nested(default=outer):
                    return outer
                return outer * 2
            def with_shadow(x):
                staged = x + 1
                def nested(y):
                    staged = y + 2
                    return staged * 2
                return staged * 3
            def with_decorator(x):
                context = x + 1
                @decorate(context)
                def nested():
                    return context
                return context * 2
            def multiline(x):
                intermediate = (
                    x + intermediate
                )
                return x * 2
            """),
        "pkg/dispatch.py": "def fallback(value):\n    match value:\n        case _:\n            return 0\n\n"
        + "def dispatch(value):\n    match value:\n"
        + "".join(f"        case {index}:\n            return {index}\n" for index in range(1, 12)),
    }
    workspace = _quality_workspace(tmp_path, files, name="operational")
    public_source = tmp_path / "public-source"
    frozen = tmp_path / "frozen" / ".daydream"
    snapshot = _snapshot(tmp_path / "evidence", _root_trajectory("quality-split"))
    provenance = _artifact_provenance(
        public_source=public_source, private_base=tmp_path / "private", workspace_key="workspace",
        session_id="quality-split",
    )
    result = analyze_session(
        frozen, summary=summarize_run(snapshot), artifact_provenance=provenance, code_workspace=workspace,
    )
    quality = result["quality"]
    assert quality["scoped_files"] == 5
    assert quality["per_file"] == {
        "pkg/views.py": {"erosion": 0.8276, "verbosity": 0.125, "sloc": 16, "functions": 8, "high_cc_functions": 4},
        "pkg/forward.py": {"erosion": 0.0, "verbosity": 0.4118, "sloc": 17, "functions": 8, "high_cc_functions": 0},
        "pkg/queue.py": {"erosion": 0.0, "verbosity": 0.3478, "sloc": 46, "functions": 10, "high_cc_functions": 0},
        "pkg/calculate.py": {"erosion": 0.0, "verbosity": 0.2059, "sloc": 34, "functions": 11, "high_cc_functions": 0},
        "pkg/dispatch.py": {"erosion": 0.9671, "verbosity": 0.0, "sloc": 28, "functions": 2, "high_cc_functions": 1},
    }
    # Independent function-span/decision arithmetic, including nested functions and blank rows.
    high_mass = 48 * math.sqrt(2) + 12 * math.sqrt(24)
    mass = 67 * math.sqrt(2) + 4 * math.sqrt(3) + 32 + 14 * math.sqrt(5) + 6 * math.sqrt(6) + 12 * math.sqrt(24)
    assert quality["erosion"] == round(high_mass / mass, 4)
    assert quality["verbosity"] == round(32 / 141, 4)
    assert quality["calibration"] == {"human_verbosity": 0.19, "human_erosion": 0.34, "paper": "arXiv:2603.24755"}
    assert result["daydream_dir"] == str(public_source / ".daydream")

    (workspace / "pkg/dispatch.py").write_text(_big_function(13))
    eroded = analyze_session(frozen, summary=summarize_run(snapshot), code_workspace=workspace)["quality"]
    assert eroded["erosion"] > quality["erosion"]
    for path in workspace.rglob("*.py"):
        path.write_text("def value():\n    return 1\n")
    cleaned = analyze_session(frozen, summary=summarize_run(snapshot), code_workspace=workspace)["quality"]
    assert cleaned["erosion"] == cleaned["verbosity"] == 0.0
    assert cleaned["scoped_files"] == 5


_TEN_COMPREHENSION_FILTERS = " ".join(f"if x != {i}" for i in range(10))


def test_quality_reuses_eligibility_bytes_for_parsing(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Eligibility and parsing share one read, including peers and failed inputs."""
    block = "    if x > 1:\n        return 1\n    return 0\n"
    ws = _quality_workspace(tmp_path, {
        "app.py": "def a():\n" + block,
        "peer.py": "def b():\n" + block,
        "broken.py": "def broken(:\n" + block,
        "gen_tool.py": "# Code generated by protoc. DO NOT EDIT.\ndef c():\n    return 3\n",
        "denied.py": "def denied():\n    return 4\n",
    })
    (ws / "undecodable.py").write_bytes(b'def byte_string():\n    return "\xff"\n')
    opens: dict[str, int] = {}
    open_path = Path.open

    def open_source(path: Path, *args: Any, **kwargs: Any) -> Any:
        if path.parent == ws and path.suffix == ".py":
            opens[path.name] = opens.get(path.name, 0) + 1
            if path.name == "denied.py":
                raise PermissionError("source is unreadable")
        return open_path(path, *args, **kwargs)

    monkeypatch.setattr(Path, "open", open_source)
    candidate_paths = {"app.py"}
    result = analyze_quality(ws / ".daydream", candidate_paths=candidate_paths)

    assert opens == {name: 1 for name in (
        "app.py", "peer.py", "broken.py", "gen_tool.py", "denied.py", "undecodable.py",
    )}
    assert result["scoped_files"] == 1
    assert list(result["per_file"]) == ["app.py"]
    assert result["per_file"]["app.py"] == {
        "erosion": 0.0, "verbosity": 0.75, "sloc": 4, "functions": 1, "high_cc_functions": 0,
    }
    assert result["erosion"] == 0.0
    assert result["verbosity"] == 0.75
    # Remove the valid clone peer while leaving the broken file's identical body in place.
    # A malformed tree must not create a false clone in either workspace or candidate scope.
    (ws / "peer.py").write_text("PEER = 7\n")
    opens.clear()
    changed = analyze_quality(ws / ".daydream", candidate_paths=candidate_paths)
    assert changed["per_file"]["app.py"]["verbosity"] == 0.0
    assert "broken.py" not in changed["per_file"]
    assert opens == {
        name: 1 for name in ("app.py", "peer.py", "broken.py", "gen_tool.py", "denied.py", "undecodable.py")
    }


def test_quality_parser_failure_keeps_scope_without_metrics(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Binding failure excludes metrics without pretending the eligible source was absent."""
    # A zero nonblank denominator remains undefined in file and workspace verbosity.
    blank = _quality(tmp_path / "blank", {"blank.py": "\n\n\n"})
    assert blank["per_file"]["blank.py"]["verbosity"] is None
    assert blank["per_file"]["blank.py"]["sloc"] == 0
    assert blank["verbosity"] is None

    class FailedParser:
        def __init__(self, raises: bool) -> None:
            self.raises = raises

        def parse(self, _source: bytes) -> None:
            if self.raises:
                raise ValueError("native parser failed")
            return None

    for name, parser in (("unavailable", None), ("empty-tree", FailedParser(False)),
                         ("exception", FailedParser(True))):
        monkeypatch.setattr(quality_mod, "_quality_python_parser", lambda parser=parser: parser)
        result = _quality(tmp_path / name, {"app.py": "def f(x):\n    return x\n"})
        assert result == {
            "erosion": None,
            "verbosity": None,
            "per_file": {},
            "calibration": {"human_verbosity": 0.19, "human_erosion": 0.34, "paper": "arXiv:2603.24755"},
            "scoped_files": 1,
        }
    # The direct analyzer raises the typed guard error for a known-bad native install.
    monkeypatch.setattr(safety, "installed_tree_sitter_version", lambda: "0.26.0")
    with pytest.raises(safety.TreeSitterBadVersionError):
        _quality(tmp_path / "bad", {"mod.py": "def f():\n    return 1\n"})


# Count authoritative merged items, falling back to review text.


def test_analyze_session_shipped_metrics_match_a80b9373(tmp_path: Path) -> None:
    """One persisted finding population owns canonical counts and each missing-artifact fallback.

    Files that only earlier builds wrote (stack records, alternatives, routing) count for nothing."""
    sid = "a80b9373-56d6-4062-9ab5-4c75e475ab67"
    dd, deep = _deep_dirs(tmp_path)
    snapshot = _snapshot(tmp_path / "evidence", _root_trajectory(sid) | {"final_metrics": {"total_cost_usd": 18.2056}})
    shipped = [_item(i, file="a.py", line=i + 1, description=f"high-{i}", confidence="HIGH", severity="high")
        for i in range(4)
    ]
    shipped += [_item(4 + i, file="b.py", line=i + 1, description=f"med-{i}") for i in range(4)]
    seed_merged_items(deep, shipped)
    (deep / "stack-python-records.json").write_text(json.dumps({"issues": [{"id": 0, "confidence": "HIGH"}]}))
    (deep / "alternatives.json").write_text(json.dumps([{"id": 0}]))
    (deep / "latency-routing.json").write_text(json.dumps({"profile": {"selected": "forensic"}}))
    res = analyze_session(dd, summary=summarize_run(snapshot))
    assert res["findings"]["total"] == 8
    assert res["findings"]["by_confidence"] == {"HIGH": 4, "MEDIUM": 4}
    assert sorted(res["findings"]) == ["by_confidence", "merged_review", "shipped_duplication", "total"]
    assert "latency_profile" not in res and "routing" not in res
    assert res["derived"]["cost_per_finding_usd"] == pytest.approx(18.2056 / 8, rel=1e-4)
    # Shipped rendering wins over raw reviewer populations when canonical JSON is unavailable.
    (deep / "merged-items.json").unlink()
    (deep / "review-output.md").write_text("\n".join(f"{i}. [HIGH] finding {i}" for i in range(1, 9)) + "\n")
    rendered = analyze_session(dd, summary=summarize_run(snapshot))
    assert rendered["findings"]["total"] == 8 and rendered["findings"]["by_confidence"] == {}
    assert rendered["derived"]["cost_per_finding_usd"] == pytest.approx(18.2056 / 8, rel=1e-4)
    (deep / "review-output.md").unlink()
    unshipped = analyze_session(dd, summary=summarize_run(snapshot))
    assert unshipped["findings"]["total"] == 0 and unshipped["findings"]["by_confidence"] == {}
    assert unshipped["derived"]["cost_per_finding_usd"] is None


def test_analyze_session_preserves_frozen_analysis_when_quality_is_unavailable(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path,
) -> None:
    """Unavailable native/source inputs preserve frozen-only analysis rather than dropping the run.

    Existing inventory faults start after root acquisition. Loss during descriptor/Git discovery
    previously escaped as a generic failure; nested Git loss could read ignored files recursively.
    """
    for unavailable in ("git-metadata-before-inventory", "source-during-git-discovery",
                        "nested-git-metadata-at-inventory", "source-during-checkout-open", "denied-checkout-open"):
        with monkeypatch.context() as patch:
            _assert_frozen_analysis_survives(patch, tmp_path / unavailable, unavailable)


def _assert_frozen_analysis_survives(monkeypatch: pytest.MonkeyPatch, tmp_path: Path, unavailable: str) -> None:
    tmp_path.mkdir()
    with ExitStack() as held:

        ws = _quality_workspace(tmp_path, {"app.py": "def small(x):\n    return x * 2\n\n" + _big_function(11)},)
        daydream_dir, deep = _deep_dirs(tmp_path / "frozen")
        seed_merged_items(deep, [
            _item(0, file="a.py", line=1, description="high-0", confidence="HIGH", severity="high"),
        ])
        root = _root_trajectory("quality-unavailable")
        root["final_metrics"] = {"total_cost_usd": 0.5}
        root["steps"] = [{"timestamp": "2026-01-01T00:00:02Z"}, {"timestamp": "2026-01-01T00:00:03Z"}]
        child = _root_trajectory("quality-unavailable") | {"trajectory_id": "child", "_source_file": "child.json"}
        snapshot = _snapshot(tmp_path / "evidence", root, child)
        code_workspace: Path | CodeWorkspace = ws
        removed = False
        if unavailable in {"source-during-checkout-open", "denied-checkout-open"}:
            original_open = os.open

            def open_checkout(path: Any, flags: int, *args: Any, **kwargs: Any) -> int:
                if path == ws:
                    if unavailable == "source-during-checkout-open":
                        ws.rename(tmp_path / "removed-source")
                    else:
                        raise PermissionError("checkout descriptor is unavailable")
                return original_open(path, flags, *args, **kwargs)

            monkeypatch.setattr(os, "open", open_checkout)
        elif unavailable == "source-during-git-discovery":
            git(ws, "init")
            original_run = subprocess.run
            command = ["rev-parse", "--is-inside-work-tree"]

            def discover_after_loss(args: Any, **kwargs: Any) -> Any:
                if args == ["git", *command]:
                    ws.rename(tmp_path / "removed-source")
                return original_run(args, **kwargs)

            monkeypatch.setattr("daydream.git_ops.process.subprocess.run", discover_after_loss)
        elif unavailable == "nested-git-metadata-at-inventory":
            git(ws, "init")
            nested = ws / "service"
            nested.mkdir()
            (ws / "app.py").rename(nested / "app.py")
            (ws / ".gitignore").write_text("ignored/\n")
            ignored = nested / "ignored"
            ignored.mkdir()
            (ignored / "canary.py").write_text("SECRET = 1\n")
            code_workspace = held.enter_context(CodeWorkspace.standalone(nested))
            original_run, original_open_path = subprocess.run, Path.open
            removed = False

            def inventory_after_git_loss(args: Any, **kwargs: Any) -> Any:
                nonlocal removed
                if not removed and kwargs.get("cwd") == nested:
                    removed = True
                    (ws / ".git").rename(tmp_path / "removed-git")
                return original_run(args, **kwargs)

            def refuse_ignored_read(path: Path, *args: Any, **kwargs: Any) -> Any:
                assert not path.is_relative_to(ignored), "lost Git metadata must not widen Python reads"
                return original_open_path(path, *args, **kwargs)

            monkeypatch.setattr("daydream.git_ops.process.subprocess.run", inventory_after_git_loss)
            monkeypatch.setattr(Path, "open", refuse_ignored_read)
        else:
            git(ws, "init")
            code_workspace = held.enter_context(CodeWorkspace.standalone(ws))
            inventory = search_files

            def enumerate_then_remove_git(*args: Any, **kwargs: Any) -> list[str]:
                (ws / ".git").rename(tmp_path / "removed-git")
                return inventory(*args, **kwargs)

            monkeypatch.setattr(quality_mod, "search_files", enumerate_then_remove_git)

        result = analyze_session(
            daydream_dir, summary=summarize_run(snapshot), code_workspace=code_workspace,
        )

        quality = result["quality"]
        assert quality["unavailable"] is True
        assert quality["error"]
        assert quality["erosion"] is quality["verbosity"] is None
        assert quality["per_file"] == {}
        assert quality["scoped_files"] == 0
        assert quality["calibration"] == {"human_verbosity": 0.19, "human_erosion": 0.34, "paper": "arXiv:2603.24755"}
        assert result["session_id"] == "quality-unavailable"
        assert result["trajectory_count"] == 2
        assert result["cost"]["total_cost_usd"] == 0.5
        assert result["findings"]["total"] == 1
        assert result["timing"]["by_agent"] == [{"agent": "main", "duration_seconds": 1.0}]
        assert result["training_signals"]["total_trajectories"] == result["training_signals"]["clean_for_training"] == 1
        if unavailable.startswith("source-during-"):
            assert not ws.exists()
        if unavailable == "nested-git-metadata-at-inventory":
            assert removed and not (ws / ".git").exists()


# Seed the exact production artifact shapes for location and duplication analysis.

WORKED_A = "New helper duplicates the existing loader"
def seed_diff_patch(dd: Path, file: str = "svc/loader.py", *, start: int = 85, count: int = 8) -> None:
    """Write one hunk with inclusive new-side range [start, start+count-1]."""
    dd.mkdir(parents=True, exist_ok=True)
    (dd / "diff.patch").write_text(
        f"diff --git a/{file} b/{file}\n"
        f"--- a/{file}\n"
        f"+++ b/{file}\n"
        f"@@ -{start},{count} +{start},{count} @@ def load():\n"
        "-old\n"
        "+new\n"
    )


def seed_merged_items(deep: Path, items: list[dict[str, Any]]) -> None:
    """Write ``deep/merged-items.json`` from an explicit item list."""
    deep.mkdir(parents=True, exist_ok=True)
    (deep / "merged-items.json").write_text(json.dumps({"items": items}))


def _provenance(*uids: str) -> dict[str, Any]:
    """Provide a typed source_uids keyword payload for unpacking into _item.

    No arguments means explicit attribution refusal, distinct from an absent key."""
    return {RECORD_SOURCE_UIDS_KEY: list(uids)}


def _item(
    item_id: int, *, file: str = "svc/loader.py", line: Any = 88, description: str = WORKED_A,
    **extra: Any,
) -> dict[str, Any]:
    """A shipped ``merged-items.json`` item in the canonical shape."""
    item: dict[str, Any] = {
        "id": item_id, "file": file, "line": line, "severity": "medium", "confidence": "MEDIUM",
        "description": description, "rationale": f"see {file}", "evidence": f"{file}:{line}",
    }
    item.update(extra)
    return item


def _worked_example_dirs(tmp_path: Path) -> tuple[Path, Path]:
    """``(.daydream, .daydream/deep)`` with the issue's diff already seeded."""
    dd, deep = _deep_dirs(tmp_path)
    seed_diff_patch(dd)  # svc/loader.py, single hunk (85, 92)
    return dd, deep


def test_location_and_duplication_propagate_corrupt_merged_items(tmp_path: Path) -> None:
    """The shared loader's raise-on-corrupt contract holds for the new axes too.

    A bogus shipped set is never silently counted -- and never silently scored."""
    dd, deep = _worked_example_dirs(tmp_path)
    for payload, expected_error in (("{not json", json.JSONDecodeError), ("{}", ValueError)):
        (deep / "merged-items.json").write_text(payload)
        with pytest.raises(expected_error):
            analyze_findings(dd)
        with pytest.raises(expected_error):
            analyze_location(dd)
        with pytest.raises(expected_error):
            analyze_shipped_duplication(dd)


def test_analyze_session_reports_location_and_shipped_duplication(tmp_path: Path,) -> None:
    """Analyze one persisted shipped population with independently countable pair/location output.

    Mixed attribution and cited lines must survive the same join; unrelated
    findings cannot hide a wrong per-item tier or fabricated UID in an aggregate count.
    """
    dd, deep = _deep_dirs(tmp_path)
    seed_diff_patch(dd)  # This competing patch has only 85–92; the saved index is authoritative.
    (dd / "hunk-index.json").write_text(json.dumps({"svc/loader.py": {
        "hunks": [{"old_start": 200, "old_end": 210, "new_start": 200, "new_end": 210, "added": 1, "removed": 1}],
        "added_total": 1, "removed_total": 1,
    }}))
    items = [
        _item(1, line=205, description="Loader guard", uid="structure:3"),
        _item(
            2,
            line=212,
            description="Loader guards",
            **_provenance("python:1", "react:2"),
        ),
        _item(3, line=4, description="Missing mutex", **_provenance()),
        _item(4, file="other/untouched.py", line=205, description="ZIP checksum", uid="python:2"),
        _item(5, line=0, description="Loader guard", uid="structure:5"),
        _item(6, line="not-an-int", description=""),
        _item(7, line=True, description=""),
    ]
    assert all(RECORD_SOURCE_UIDS_KEY not in item for item in (items[0], items[3], items[4]))
    seed_merged_items(deep, items)
    result = analyze_session(
        dd, summary=summarize_run(_snapshot(tmp_path / "evidence", _root_trajectory("loc-session")))
    )
    location = result["location"]
    assert location["hunk_source"] == "hunk-index.json"
    assert (
        location["shipped_items"],
        location["scored_items"],
        location["unscorable_items"],
    ) == (7, 5, 2)
    assert location["tiers"] == {"in_hunk": 1, "within_tolerance": 1, "beyond_tolerance": 2, "file_absent": 1}
    assert location["tier_rates"] == {
        "in_hunk": 0.2,
        "within_tolerance": 0.2,
        "beyond_tolerance": 0.4,
        "file_absent": 0.2,
    }
    assert location["in_hunk_rate"] == 0.2
    assert [(row["id"], row["line"], row["tier"], row["distance"]) for row in location["items"]] == [
        (1, 205, "in_hunk", 0),
        (2, 212, "within_tolerance", 2),
        (3, 4, "beyond_tolerance", 196),
        (4, 205, "file_absent", None),
        (5, 0, "beyond_tolerance", 200),
    ]
    duplication = result["findings"]["shipped_duplication"]
    assert (
        duplication["shipped_items"],
        duplication["comparable_pairs"],
        duplication["near_duplicate_pairs"],
        duplication["same_file_pairs"],
        duplication["same_file_near_duplicate_pairs"],
    ) == (7, 10, 3, 6, 3)
    # 'loader guard' has 11 distinct character bigrams; its plural adds one. The other
    # two titles have disjoint bigrams, so the 10-pair mean is (1 +11/12 +11/12) /10.
    assert duplication["max_similarity"] == 1.0 and duplication["mean_similarity"] == 0.2833
    assert [(row["a_id"], row["b_id"], row["similarity"]) for row in duplication["pairs"]] == [
        ("1", "5", 1.0),
        ("1", "2", 0.9167),
        ("2", "5", 0.9167),
        ("1", "3", 0.0),
        ("1", "4", 0.0),
        ("2", "3", 0.0),
        ("2", "4", 0.0),
        ("3", "4", 0.0),
        ("3", "5", 0.0),
        ("4", "5", 0.0),
    ]
    sources = {"1": ["structure:3"], "2": ["python:1", "react:2"], "3": [], "4": ["python:2"], "5": ["structure:5"]}
    for row in duplication["pairs"]:
        assert row["a_source_uids"] == sources[row["a_id"]] and row["b_source_uids"] == sources[row["b_id"]]
        assert row["same_file"] == ("4" not in (row["a_id"], row["b_id"]))
