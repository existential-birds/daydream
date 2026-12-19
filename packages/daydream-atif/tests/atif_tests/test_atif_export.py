"""``daydream-atif export`` on evidence Daydream's recorder really writes, checked with Harbor's own validator.

The export of a real offline review is proven in the headless review contract test; these cases cover forks,
damaged documents and signal snapshots. A change to the evidence format that breaks the export fails here.
"""

from __future__ import annotations

import hashlib
import json
from typing import TYPE_CHECKING, Any

import pytest
from daydream_atif.cli import main
from harbor.utils.trajectory_utils import load_model_usage_from_trajectory
from harbor.utils.trajectory_validator import TrajectoryValidator

from daydream.backends import RequestControls, RequestEvent, TokenUsage, UsageEvent
from daydream.evidence.lifecycle import dispatch_scope, fork_scope
from daydream.evidence.models import DaydreamPhase, run_document_path
from daydream.evidence.recorder import flush_active_signal_recorders
from tests.harness.trajectory import make_recorder, observe_text_and_result, run_dir_documents, write_run_record

if TYPE_CHECKING:
    from pathlib import Path

    from daydream.evidence.journal import RunWriteSnapshot


def _validated_export(source: Path, out: Path) -> tuple[dict[str, Any], dict[str, Any]]:
    """Export *source*, validate every written file with Harbor, and return the root and flat subagent files."""
    assert main(["export", str(source), str(out)]) == 0
    files = sorted(out.glob("trajectory*.json"))
    for path in files:
        validator = TrajectoryValidator()
        assert validator.validate(path), validator.get_errors()
    root = json.loads((out / "trajectory.json").read_text())
    assert root["schema_version"] == "ATIF-v1.7"
    return root, {path.name: json.loads(path.read_text()) for path in files if path.name != "trajectory.json"}


def _fail_text_policy(_text: str, _literals: object = ()) -> str:
    raise RuntimeError("boom")


async def _forked_run(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """A finished run with a redacted fork, a nested challenge fork, and an orphan whose step-less parent fork
    kept no document."""
    run_dir = tmp_path / "runs" / "run"
    recorder = make_recorder(tmp_path, path=run_document_path(run_dir), session_id="run", artifact_run_dir=run_dir)
    async with recorder, dispatch_scope(recorder, phase=DaydreamPhase.REVIEW, descriptors=["a"]) as dispatch, \
            fork_scope(recorder, "a", dispatch) as child:
        async with child.invocation(phase=DaydreamPhase.REVIEW) as invocation:
            invocation.observe(RequestEvent(
                prompt="p", system_prompt="sys TOKEN=sk-harbor-prompt-secret",
                tools=[{"name": "read", "description": "Read", "parameters": {"type": "object"}}],
                controls=RequestControls(backend="pi", read_only=True)))
            invocation.observe(UsageEvent("turn", TokenUsage(10, 2), message_id="m", model_name="model-a"))
            observe_text_and_result(invocation, "child review OPENAI_API_KEY=sk-harbor-step-secret")
            with monkeypatch.context() as patcher:
                patcher.setattr("daydream.redaction._redact_plain", _fail_text_policy)
                observe_text_and_result(invocation, "failed step sk-harbor-fail-secret")
        async with fork_scope(child, "nested") as empty, fork_scope(empty, "orphan") as orphan, \
                orphan.invocation(phase=DaydreamPhase.CHALLENGE) as invocation:
            observe_text_and_result(invocation, "orphaned leaf")  # Its step-less parent keeps no document.
        async with fork_scope(child, "challenge") as nested, \
                nested.invocation(phase=DaydreamPhase.CHALLENGE) as invocation:
            observe_text_and_result(invocation, "nested challenge")
    return run_dir


async def test_export_embeds_forks_once_and_writes_flat_subagent_files(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str],
) -> None:
    """Forks nest under their parents (an orphan under the root) for usage and exist once as flat files for
    traces; both run-record forms export the same trajectories, and an export never replaces earlier files."""
    run_dir = await _forked_run(tmp_path, monkeypatch)
    root, subagents = _validated_export(run_dir, tmp_path / "export")
    assert capsys.readouterr().out == f"{tmp_path / 'export' / 'trajectory.json'}\n"
    assert "sk-harbor-" not in json.dumps(root) + json.dumps(subagents)
    assert [step["llm_call_count"] for step in root["steps"]] == [0]
    fork, orphan = root["subagent_trajectories"]
    assert (fork["trajectory_id"], orphan["trajectory_id"]) == ("run:dispatch:1:fork:1", "run:orphan")
    assert [nested["trajectory_id"] for nested in fork["subagent_trajectories"]] == ["run:challenge"]
    assert sorted(document["trajectory_id"] for document in subagents.values()) == [
        "run:challenge", "run:dispatch:1:fork:1", "run:orphan"]
    # The dispatch step's reference resolves to the flat file a trace viewer discovers.
    (ref,) = root["steps"][0]["observation"]["results"][0]["subagent_trajectory_ref"]
    flat_fork = subagents[ref["trajectory_path"]]
    assert flat_fork["trajectory_id"] == ref["trajectory_id"]
    # Usage lives on the fork's own steps exactly once; the root's folded total is not a step.
    metered = [step["metrics"] for document in (root, fork, *fork["subagent_trajectories"])
               for step in document["steps"] if step.get("metrics")]
    assert metered == [{"prompt_tokens": 10, "completion_tokens": 2}]
    assert root["final_metrics"]["total_prompt_tokens"] == 10
    # Exported ATIF carries extra.request_contexts and step.extra redaction flags, omitting them when absent.
    for exported_fork in (fork, flat_fork):
        (ctx_entry,) = exported_fork["extra"]["request_contexts"].values()
        assert ctx_entry["extra"] == {"redacted": True, "redacted_surfaces": ["system_prompt"]}
        first, failed = exported_fork["steps"][:2]
        assert first["extra"] == {**first["extra"], "redacted": True, "redacted_surfaces": ["message"]}
        assert "redaction_failed" not in first["extra"]
        assert (failed["message"], failed["extra"]["redaction_failed"]) == ("[REDACTION_FAILED]", True)
    (nested_exported,) = fork["subagent_trajectories"]
    assert "request_contexts" not in nested_exported["extra"]
    assert "redacted" not in nested_exported["steps"][0]["extra"]

    record = write_run_record(tmp_path / "run-record.jsonl", "run", run_dir_documents(run_dir))
    assert _validated_export(record, tmp_path / "export-record") == (root, subagents)
    envelope, *documents = (json.loads(line) for line in record.read_text().splitlines())
    envelope["trajectories"]["value"]["documents"] = documents[::-1]  # the embedded form, in any order
    embedded = tmp_path / "run-record.json"
    embedded.write_text(json.dumps(envelope))
    assert _validated_export(embedded, tmp_path / "export-embedded") == (root, subagents)
    for field, forged in (("sha256", "0" * 64), ("trajectory_id", "run:other")):  # bytes, then identity
        envelope["trajectories"]["value"]["documents"] = [{**documents[0], field: forged}, *documents[1:]]
        embedded.write_text(json.dumps(envelope))
        assert main(["export", str(embedded), str(tmp_path / f"export-{field}")]) == 1
    earlier = tmp_path / "export-earlier"
    earlier.mkdir()
    (earlier / next(iter(subagents))).write_text("earlier\n")
    assert main(["export", str(run_dir), str(earlier)]) == 1
    assert [path.name for path in earlier.iterdir()] == [next(iter(subagents))]  # nothing written beside it


async def test_export_keeps_reasoning_and_cache_write_in_final_metrics_extra_for_harbor(
    tmp_path: Path,
) -> None:
    """Harbor's strict validator accepts the seal only with reasoning/cache-write totals in extra."""
    run_dir = tmp_path / "runs" / "run"
    recorder = make_recorder(tmp_path, path=run_document_path(run_dir), session_id="run", artifact_run_dir=run_dir)
    async with recorder, recorder.invocation(phase=DaydreamPhase.REVIEW) as invocation:
        invocation.observe(UsageEvent(
            "turn", TokenUsage(10, 2, cached_tokens=4, cache_creation_tokens=3, reasoning_tokens=1),
            cost_usd=0.001, cost_source="reported", message_id="m1", model_name="model-a"))
        observe_text_and_result(invocation, "reviewed")
    root, subagents = _validated_export(run_dir, tmp_path / "export")
    assert subagents == {}
    metrics = root["final_metrics"]
    assert set(metrics) <= {
        "total_prompt_tokens", "total_completion_tokens", "total_cached_tokens",
        "total_cost_usd", "total_steps", "extra"}
    assert (metrics["total_prompt_tokens"], metrics["total_completion_tokens"], metrics["total_cached_tokens"]) == (
        10, 2, 4)
    assert metrics["extra"] == {"reasoning_tokens": 1, "cache_write_tokens": 3}
    usage = load_model_usage_from_trajectory(tmp_path / "export" / "trajectory.json")
    assert usage is not None
    assert {model: (use.n_input_tokens, use.n_output_tokens, use.n_cache_tokens)
            for model, use in usage.items()} == {"model-a": (10, 2, 4)}


@pytest.mark.parametrize("damage", ["truncated", "resequenced", "appended", "resealed"])
async def test_damaged_evidence_exports_as_partial_never_complete(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, damage: str,
) -> None:
    """A truncated line, a broken sequence, a record after the seal or a seal that does not match its bytes
    leaves the document unsealed."""
    run_dir = await _forked_run(tmp_path, monkeypatch)
    document = run_document_path(run_dir)
    lines = document.read_bytes().splitlines(keepends=True)
    if damage == "truncated":
        lines[-1] = lines[-1].rstrip(b"\n")
    elif damage == "resequenced":
        del lines[1]
    elif damage == "appended":  # a second seal, valid for every byte before it
        seal = {**json.loads(lines[-1]), "seq": len(lines), "record_count": len(lines),
                "sha256": hashlib.sha256(b"".join(lines)).hexdigest()}
        lines.append(json.dumps(seal).encode() + b"\n")
    else:
        lines[-1] = lines[-1].replace(b'"sha256":"', b'"sha256":"0')
    document.write_bytes(b"".join(lines))
    root, _subagents = _validated_export(run_dir, tmp_path / "export")
    assert root["extra"]["partial"] is True
    assert "run_ended_at" not in root["extra"]
    if damage == "resequenced":  # nothing after the gap is read: the dispatch step is lost with it
        assert [step["source"] for step in root["steps"]] == ["system"]


async def test_a_signal_snapshot_exports_its_in_flight_work_as_partial(tmp_path: Path) -> None:
    """A run record cut at a signal flush keeps the unfinished fork's steps, metered once; the root, whose
    dispatch never finished, exports one system snapshot step."""
    run_dir = tmp_path / "runs" / "partial-run"
    snapshots: list[RunWriteSnapshot] = []
    recorder = make_recorder(tmp_path, path=run_document_path(run_dir), session_id="partial-run",
                             artifact_run_dir=run_dir, on_write=lambda _r, snap: snapshots.append(snap))
    async with recorder, dispatch_scope(recorder, phase=DaydreamPhase.REVIEW, descriptors=["a"]) as dispatch, \
            fork_scope(recorder, "a", dispatch) as child, child.invocation(phase=DaydreamPhase.REVIEW) as invocation:
        invocation.observe(UsageEvent("turn", TokenUsage(7, 3), message_id="m2", model_name="model-b"))
        observe_text_and_result(invocation, "in-flight child")
        flush_active_signal_recorders()
        cut = snapshots[-1]
        documents = [document.validated("partial-run")[0] for document in cut.documents]
    record = write_run_record(tmp_path / "run-record.jsonl.partial", "partial-run", documents,
                              status="partial", cutoff_at=cut.cutoff_at, outcome="interrupted")
    root, subagents = _validated_export(record, tmp_path / "export")

    (fork,) = subagents.values()
    assert fork["trajectory_id"] == "partial-run:dispatch:1:fork:1"
    assert all(document["extra"]["partial"] and document["extra"]["snapshot_at"] for document in (root, fork))
    assert [step["message"] for step in fork["steps"] if step["source"] == "agent"] == ["in-flight child"]
    assert [step["extra"]["host_event"] for step in root["steps"]] == ["partial_snapshot"]
    usage = load_model_usage_from_trajectory(tmp_path / "export" / "trajectory.json")
    assert usage is not None
    assert {model: (use.n_input_tokens, use.n_output_tokens) for model, use in usage.items()} == {"model-b": (7, 3)}
    assert main(["export", str(tmp_path / "missing-run-record.jsonl"), str(tmp_path / "unused")]) == 1
