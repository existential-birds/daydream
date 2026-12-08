"""Recorder write-callback failure isolation."""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

from daydream.evidence.models import RUN_DOCUMENT_NAME, DaydreamPhase
from tests.harness.trajectory import make_recorder, read_trajectory

if TYPE_CHECKING:
    from daydream.evidence.documents import RunWriteSnapshot
    from daydream.evidence.recorder import EvidenceRecorder


async def test_on_write_failure_does_not_raise(tmp_path: Path) -> None:
    def on_write_boom(recorder: EvidenceRecorder, snapshot: RunWriteSnapshot,) -> None:
        raise RuntimeError("callback exploded")
    recorder = make_recorder(tmp_path, on_write=on_write_boom)
    async with recorder:
        async with recorder.invocation(phase=DaydreamPhase.REVIEW) as invocation:
            invocation.observe_user_step("test prompt")
    traj_path = tmp_path / ".daydream" / RUN_DOCUMENT_NAME
    assert traj_path.exists()
    data = read_trajectory(traj_path)
    assert data["session_id"] == recorder.session_id
    assert len(data["steps"]) == 1
