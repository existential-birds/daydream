"""Retain issue #1445 opt-out behavior through the Pi transport and host boundary."""

from __future__ import annotations

from typing import TYPE_CHECKING
from unittest.mock import patch

from daydream.agent import run_agent, stop_of
from daydream.backends.pi import PiBackend
from daydream.evidence.models import DaydreamPhase
from daydream.output_schema import result_array_schema
from tests.harness.pi_replay import make_mock_process_from_fixture

if TYPE_CHECKING:
    from pathlib import Path


async def test_pi_backend_honors_structured_output_opt_out(tmp_path: Path) -> None:
    """The host selects the largest span over Pi's text transport."""
    process = make_mock_process_from_fixture("issue1445_empty_results.jsonl")
    with patch("daydream.backends.driver.asyncio.create_subprocess_exec", return_value=process):
        outcome = await run_agent(
            PiBackend(model="glm-5.2"), tmp_path, "Parse", phase=DaydreamPhase.REVIEW,
            output_schema=result_array_schema("issues", {"id": {"type": "integer"}}),
            validate_structured_output=False,
        )
    assert (outcome.output, stop_of(outcome)) == (["module", "moduleVersion", "surface"], None)
