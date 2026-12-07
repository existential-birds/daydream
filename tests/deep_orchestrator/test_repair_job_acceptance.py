"""Real-path acceptance proof for bounded repair jobs (issue #1210)."""

from __future__ import annotations

import json
from pathlib import Path

import anyio
import pytest

from daydream.config_file import DaydreamFileConfig
from daydream.run_config import RunConfig
from daydream.runner import run
from tests.harness.execution import host_test_command
from tests.harness.fake_clock import FakeClock
from tests.harness.stub_backend import install_stub_backend
from tests.test_deep_orchestrator import Mute, _silence


@pytest.mark.usefixtures("fake_gh")
async def test_operator_grant_resumes_the_same_job_without_erasing_history(
    multi_stack_target: Path, monkeypatch: pytest.MonkeyPatch, mute_side_effects: Mute,
) -> None:
    """An operator's grant resumes the same job; the history it already spent stays spent."""
    _silence(monkeypatch)
    fake = FakeClock(monotonic_value=100.0).install(monkeypatch)
    target = multi_stack_target
    stub = install_stub_backend(monkeypatch, target)
    stub.review_claims = [{"title": "Sample issue", "file": "api.py", "line": 1}]
    stub.heal_fix_partial = "PARTIAL-DIAGNOSIS-abc123"
    stub.heal_fix_authorized = "api.py"
    stub.heal_fix_authorized_line = "\n# candidate repair\n"
    stub.runaway_fix_tick = lambda: fake.advance(101.0)
    command = host_test_command(target.parent / "suite", mode="first")
    mute_side_effects(heal=False)

    with anyio.fail_after(90):
        exit_code = await run(RunConfig(
            target=str(target), non_interactive=True, cleanup=False, archive=False, assume="yes", output_mode="loop",
            test_command=command,
            file_config=DaydreamFileConfig(
                repair_execution_wall_s=100.0, repair_job_wall_s=100.0, repair_grant_job_wall_s=300.0,
            ),
        ))
    assert exit_code == 0, "the granted allowance let the bounded validation run"

    job = json.loads((target / ".daydream" / "deep" / "repair-job.json").read_text(encoding="utf-8"))
    assert job["state"] == "completed", job
    assert job["executions"] == 2, job
    assert job["granted_allowance_s"] == 300.0, job
    assert job["consumed_s"] == pytest.approx(101.0), job
    assert job["consumed_s"] < 300.0, job
    assert job["policy"]["job_total_s"] == 100.0, job
    assert any("operator granted 300s more" in note for note in job["diagnostics"]), job
    assert stub.test_suite_calls == 0
