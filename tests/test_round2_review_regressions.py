"""Retain issue #1445 opt-out behavior through the Pi transport and host boundary."""
from __future__ import annotations

from typing import TYPE_CHECKING
from unittest.mock import patch

import daydream.agent as agent_module
from daydream.backends.pi import PiBackend
from daydream.evidence.models import DaydreamPhase
from tests.harness.fake_cli_process import PI_FIXTURES, make_mock_process_from_fixture

if TYPE_CHECKING:
    import pathlib

    from pydantic import JsonValue


async def test_pi_backend_honors_structured_output_opt_out(tmp_path: pathlib.Path) -> None:
    """The host selects the largest span over Pi's text transport."""
    item: dict[str, JsonValue] = {"type": "object", "additionalProperties": False, "required": ["id"],
                                  "properties": {"id": {"type": "integer"}}}
    schema: dict[str, JsonValue] = {"type": "object", "additionalProperties": False, "required": ["issues"],
                                    "properties": {"issues": {"type": "array", "items": item}}}
    process = make_mock_process_from_fixture("issue1445_empty_results.jsonl", PI_FIXTURES)
    with patch("daydream.backends.driver.asyncio.create_subprocess_exec", return_value=process):
        outcome = await agent_module.run_agent(PiBackend(model="glm-5.2"), tmp_path, "Parse",
                                               phase=DaydreamPhase.REVIEW, output_schema=schema,
                                               validate_structured_output=False)
    assert agent_module.stop_of(outcome) is None
    assert outcome.output == ["module", "moduleVersion", "surface"]
