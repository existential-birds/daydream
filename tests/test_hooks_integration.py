"""Run ``Hooks`` customizations through ``runner.run`` in real temporary repositories.

Only the backend seam is mocked; assert delivered findings, sealed evidence and exit codes."""
from __future__ import annotations

import json
from typing import TYPE_CHECKING, Any

import pytest

from daydream import runner
from daydream.dataset import LocalRecordStore
from daydream.hooks import Hooks, ToolDecision
from daydream.run_spec import EvidenceOptions
from tests.harness.dataset import read_records
from tests.harness.stub_backend import StubBackend

if TYPE_CHECKING:
    from collections.abc import Callable, Mapping
    from pathlib import Path

    from daydream.evidence.models import DaydreamPhase
    from daydream.review_result import FinalizedReview
    from daydream.run_spec import RunSpec

KEEP_ME = "KEEP_ME"
DROP_ME = "DROP_ME"


def _keep(items: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [dict(item, description=KEEP_ME) for item in items if item["description"] != DROP_ME]


@pytest.mark.usefixtures("fake_gh")
async def test_filter_findings_rewrites_items_before_the_review_is_sealed(
    multi_stack_target: Path, install_backend: Callable[[object], object], make_spec: Callable[..., RunSpec],
    capsys: pytest.CaptureFixture[str],
) -> None:
    """The hook rewrites the canonical items every later consumer reads; the sealed record keeps both."""
    backend = StubBackend(multi_stack_target)
    backend.review_claims = [{"title": "Greeting drift", "file": "api.py", "line": 1},
                             {"title": DROP_ME, "file": "App.tsx", "line": 1},
                             {"title": "Refuted drift", "file": "api.py", "line": 1, "verdict": "rejected"}]
    install_backend(backend)
    delivered: list[FinalizedReview] = []

    store = LocalRecordStore(multi_stack_target.parent / "records")
    spec = make_spec(multi_stack_target, evidence=EvidenceOptions(capture=True, store_path=store.root))
    assert await runner.run(spec, review_result_handler=delivered.append, hooks=Hooks(filter_findings=_keep)) == 0

    (review,) = delivered
    sealed = json.loads((multi_stack_target / ".daydream/deep/committed-review.json").read_text())
    assert [finding["title"] for finding in sealed["findings"]] == ["Greeting drift", DROP_ME]
    assert review.terminal_result == sealed["terminal_result"]
    assert review.terminal_result["projection_valid"]
    # Identity survives the rewrite; the embedded callback and the captured record agree on what was kept.
    assert [(item["description"], item["item_uid"]) for item in review.items] == [
        (KEEP_ME, sealed["findings"][0]["item_uid"])]
    (captured,) = read_records(store).runs
    assert [(item["description"], item["item_uid"]) for item in captured["findings"]["value"]["items"]] == [
        (KEEP_ME, sealed["findings"][0]["item_uid"])]
    # The summary counts what the sealed review cannot: the challenge's rejection and the hook's delivery.
    summary = json.loads((multi_stack_target / ".daydream/deep/review-summary.json").read_text())
    assert review.summary == summary
    assert summary["run_id"] == sealed["run_id"]
    assert summary["counts"]["claims"] == {"proposed": 3, "confirmed": 2, "rejected": 1, "unresolved": 0}
    assert summary["counts"]["findings"] == {"confirmed": 2, "delivered": 1}
    printed = " ".join(capsys.readouterr().out.replace("║", " ").split())
    assert "Review complete: 1 confirmed finding delivered (the reviewer confirmed 2)." in printed
    assert "Confirmed findings: 1." in (multi_stack_target / ".daydream/deep/review-output.md").read_text()


async def test_configured_and_hook_tool_supervisors_conflict_before_any_work(
    multi_stack_target: Path, make_spec: Callable[..., RunSpec], capsys: pytest.CaptureFixture[str],
) -> None:
    """The ``[fix.supervisor]`` rule supervisor and a hook supervisor cannot silently compose."""

    def allow(_name: str, _tool_input: Mapping[str, Any], _phase: DaydreamPhase) -> ToolDecision:
        return ToolDecision(veto=False)

    (multi_stack_target / ".daydream.toml").write_text('[fix.supervisor]\nmode = "rules"\n')

    assert await runner.run(make_spec(multi_stack_target), hooks=Hooks(tool_supervisor=allow)) == 1
    assert "tool supervisor conflict" in capsys.readouterr().out.lower()
