"""Codex JSONL replayed through Backend.execute reduces to evidence steps with redacted diagnostics,
command outcome metadata and interruption markers."""

from __future__ import annotations

import json
import os
from typing import TYPE_CHECKING, Any
from unittest.mock import patch

from daydream.backends import BackendExecutionInput
from daydream.backends.codex import CodexBackend
from daydream.evidence.models import RUN_DOCUMENT_NAME, DaydreamPhase
from tests.harness.codex_replay import make_mock_process_from_fixture
from tests.harness.process_replay import make_request
from tests.harness.trajectory import make_recorder, read_trajectory

if TYPE_CHECKING:
    from pathlib import Path


async def _codex_document(tmp_path: Path, fixture: str) -> dict[str, Any]:
    recorder = make_recorder(tmp_path, path=tmp_path / RUN_DOCUMENT_NAME, agent_model_name="codex-test-model")
    backend = CodexBackend("codex-test-model",
                           execution_input=BackendExecutionInput.from_environment(os.environ, backend="codex"))
    async with recorder, recorder.invocation(phase=DaydreamPhase.REVIEW) as inv:
        with patch("daydream.backends.driver.asyncio.create_subprocess_exec",
                   return_value=make_mock_process_from_fixture(fixture)):
            async for event in backend.execute(tmp_path, make_request("review")):
                inv.observe(event)
    return read_trajectory(recorder.path)


async def test_codex_diagnostics_survive_evidence_json_round_trip(tmp_path: Path) -> None:
    """Conditional transport/parser evidence reaches normalized Step.extra, bounded and redacted."""
    raw = await _codex_document(tmp_path, "parser_coverage_gaps.jsonl")
    diagnostics = [diagnostic for step in raw["steps"]
                   for diagnostic in (step.get("extra") or {}).get("backend_diagnostics", [])]
    assert [diagnostic["code"] for diagnostic in diagnostics] == [
        "codex_transport_coverage", "codex_parser_coverage", "codex_parser_coverage"]
    assert all(set(diagnostic) == {"code", "message", "metadata"} for diagnostic in diagnostics)
    assert diagnostics[0]["metadata"]["occurrences"] == 1
    serialized = json.dumps(raw)
    assert "opaque-parser-secret" not in serialized
    assert "/Users/private-person" not in serialized
    parser = diagnostics[-1]["metadata"]
    assert parser["unknown_event_types"] == {
        "total": 35, "labels": {f"unknown.{index:02d}": (2 if index == 0 else 1) for index in range(32)}, "overflow": 2,
    }
    assert parser["unknown_item_types"] == {
        "total": 3, "labels": {"mystery.item": 2, 'token="[REDACTED_CREDENTIAL]"': 1}, "overflow": 0,
    }
    assert parser["malformed_shapes"] == {"event_not_object": 2, "event_type_not_scalar": 1, "item_not_object": 1}


async def test_issue_1126_failure_status_and_incomplete_marker(tmp_path: Path) -> None:
    """Nonzero command exits retain failure metadata; uncompleted calls receive interruption markers."""
    document = await _codex_document(tmp_path, "command_failures_issue1126.jsonl")
    steps = [s for s in document["steps"] if s["source"] == "agent" and (s.get("observation") or {}).get("results")]
    failed, ok = steps[0]["observation"]["results"][:2]
    for result, expected in ((failed, {"is_error": True, "exit_code": 128, "status": "completed"}),
                             (ok, {"is_error": False, "exit_code": 0, "status": "completed"})):
        extra = result["extra"]
        assert {k: extra[k] for k in expected} == expected
        assert type(extra["duration_ns"]) is int
        assert extra["duration_ns"] >= 0
        assert all(isinstance(extra[key], str) and extra[key] for key in ("started_at", "completed_at"))
    dangling = steps[-1]["observation"]["results"][-1]
    assert "source_call_id" not in dangling
    assert dangling["content"] == "[interrupted: call did not complete before invocation ended]"
    assert dangling["extra"] == {"is_error": True, "status": "interrupted"}
