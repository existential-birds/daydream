"""Durable local evidence: lossless canonical JSONL records, verified seals, and truthful incompleteness."""
from __future__ import annotations

import json
import math
import os
from typing import TYPE_CHECKING

import pytest

from daydream.cli import main
from daydream.evidence.journal import JournalWriter, read_journal
from daydream.evidence.lifecycle import fork_scope
from daydream.evidence.models import DaydreamPhase, JsonObject, SealRecord, StepRecord, run_document_path
from tests.harness.trajectory import make_recorder, observe_text_and_result, run_dir_documents, write_run_record

if TYPE_CHECKING:
    from pathlib import Path
_SEAL = SealRecord(run_ended_at="2026-01-01T00:00:01Z", final_metrics={})
def _evidence(capsys: pytest.CaptureFixture[str], *argv: object) -> tuple[int | str | None, str]:
    with pytest.raises(SystemExit) as exited:
        main(["evidence", *map(str, argv)])
    return exited.value.code, capsys.readouterr().out
def test_only_a_verified_seal_makes_a_document_complete(tmp_path: Path) -> None:
    writer = JournalWriter(tmp_path / "evidence.jsonl")
    steps: list[JsonObject] = [{"index": index, "text": "caf\udce9 " + "x" * (index << 20), "none": None,
                                "flag": True, "nested": [{"b": 2, "a": [False, None]}]} for index in range(3)]
    for step in steps:
        assert writer.append(StepRecord(step=step))
    assert writer.seal(_SEAL)
    raw = writer.path.read_bytes()
    contents = read_journal(raw)
    assert (contents.complete, [r.step for r in contents.records[:3] if isinstance(r, StepRecord)] == steps,
            getattr(contents.seal, "record_count", None)) == (True, True, 3)
    assert all(json.loads(line)["kind"] in {"step", "seal"} for line in raw.splitlines())
    lines = raw.splitlines(keepends=True)
    for damaged, problem in ((b"".join(lines[:2]) + lines[2][:-10], "truncated"),
                             (raw.replace(b'"index":1', b'"index":7', 1), "seal does not match"),
                             (raw + lines[0], "sequence is broken"), (b"".join(lines[:3]), "not sealed")):
        contents = read_journal(damaged)
        assert (contents.complete, problem in str(contents.problem),
                [r.seq for r in contents.records if not isinstance(r, SealRecord)][:2] == [0, 1]) == (False, True, True)
@pytest.mark.parametrize("fault", ["write", "encoding"])
def test_write_and_encoding_faults_stop_capture_before_the_seal(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, fault: str,
) -> None:
    writer = JournalWriter(tmp_path / "evidence.jsonl")
    assert writer.append(StepRecord(step={"index": 0}))
    accepted = writer.reference()
    if fault == "write":
        def denied(_fd: int, _data: bytes) -> int:
            raise OSError("disk full")
        monkeypatch.setattr(os, "write", denied)
        assert not writer.append(StepRecord(step={"index": 1}))
        monkeypatch.undo()
    else:
        assert not writer.append(StepRecord(step={"ratio": math.nan}))
    assert writer.failure == ("OSError" if fault == "write" else "EvidenceEncodingError")
    assert (bool(writer.append(StepRecord(step={"index": 2}))), bool(writer.seal(_SEAL)),
            writer.reference() == accepted) == (False, False, True)
    contents = read_journal(writer.path.read_bytes())
    assert (contents.complete, [r.step for r in contents.records if isinstance(r, StepRecord)]) == (
        False, [{"index": 0}])
async def test_evidence_verify_reads_back_every_document(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    run_dir = tmp_path / "runs" / "run"
    recorder = make_recorder(tmp_path, path=run_document_path(run_dir), session_id="run", artifact_run_dir=run_dir)
    async with recorder, fork_scope(recorder, "reviewer") as child, \
            child.invocation(phase=DaydreamPhase.REVIEW) as invocation:
        observe_text_and_result(invocation)
    code, out = _evidence(capsys, "verify", run_dir)
    assert (code, json.loads(out)["complete"], [d["trajectory_id"] for d in json.loads(out)["documents"]]) == (
        0, True, ["run", "run:reviewer"])
    record_path = write_run_record(tmp_path / "run-record.jsonl", "run", run_dir_documents(run_dir))
    unpacked = tmp_path.resolve() / "unpacked"
    code, out = _evidence(capsys, "unpack", record_path, unpacked)
    assert (code, json.loads(out)) == (0, {"run_dir": str(unpacked), "complete": True, "documents": 2})
    code, out = _evidence(capsys, "verify", unpacked)
    verified = json.loads(out)
    assert (code, verified["complete"], [d["trajectory_id"] for d in verified["documents"]]) == (
        0, True, ["run", "run:reviewer"])
    (tmp_path / "bad.jsonl").write_text("{not-json\n")
    for source, target in ((record_path, unpacked), (tmp_path / "bad.jsonl", tmp_path.resolve() / "unused-1"),
                           (tmp_path / "missing.jsonl", tmp_path.resolve() / "unused-2")):
        assert _evidence(capsys, "unpack", source, target)[0] == 1
    child.path.write_bytes(child.path.read_bytes()[:-5])
    code, out = _evidence(capsys, "verify", run_dir)
    damaged = json.loads(out)["documents"][1]
    assert (code, damaged["complete"], "truncated" in damaged["problem"]) == (1, False, True)
