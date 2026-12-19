import json
import os
from typing import TYPE_CHECKING, Any
from unittest.mock import patch

from daydream.backends import BackendExecutionInput
from daydream.backends.codex import CodexBackend
from daydream.evidence.models import RUN_DOCUMENT_NAME, DaydreamPhase
from tests.harness.fake_cli_process import make_mock_process_from_fixture, make_request
from tests.harness.trajectory import make_recorder, read_trajectory

if TYPE_CHECKING:
    from pathlib import Path
async def _codex_document(tmp_path:Path,fixture:str)->dict[str,Any]:
    recorder=make_recorder(tmp_path,path=tmp_path/RUN_DOCUMENT_NAME,agent_model_name="codex-test-model")
    backend=CodexBackend("codex-test-model",execution_input=BackendExecutionInput.from_environment(os.environ,backend=
        "codex"))
    async with recorder,recorder.invocation(phase=DaydreamPhase.REVIEW)as inv:
        with patch("daydream.backends.driver.asyncio.create_subprocess_exec",return_value=make_mock_process_from_fixture
            (fixture)):
            async for event in backend.execute(tmp_path,make_request("review")):
                inv.observe(event)
    return read_trajectory(recorder.path)
async def test_codex_diagnostics_survive_evidence_json_round_trip(tmp_path:Path)->None:
    raw=await _codex_document(tmp_path,"parser_coverage_gaps.jsonl")
    diagnostics=[d for step in raw["steps"]for d in(step.get("extra")or{}).get("backend_diagnostics",[])]
    assert[d["code"]for d in diagnostics]==["codex_transport_coverage","codex_parser_coverage","codex_parser_coverage"]
    assert "opaque-parser-secret" not in json.dumps(raw)
