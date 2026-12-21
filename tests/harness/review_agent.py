"""A scripted committed-review model answering each dispatch through its real host binding."""

from __future__ import annotations

import inspect
import json
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, cast

from daydream import review_attempt_dispatch, review_enrichments
from daydream.host_tools import HostToolBinding, HostToolEndpoint
from tests.harness.backend import scripted_agent
from tests.harness.stub_backend import judge_answer, judge_packet

if TYPE_CHECKING:
    from pathlib import Path

    import pytest


def assignment_of(prompt: str) -> dict[str, Any]:
    """The dispatch's assignment, on the host-token line after the opening."""
    opening = f"{prompt.split(' ', 1)[0]} Committed review assignment: "
    return cast("dict[str, Any]", json.loads(next(line for line in prompt.split("\n") if line.startswith(opening))
                                             .removeprefix(opening)))


def lookup(binding: HostToolBinding, target_id: str) -> dict[str, Any]:
    result = binding.host_tools["review_source"].callback(
        {"target_id": target_id, "path": None, "historical_context": None, "cursor": None})
    return cast("dict[str, dict[str, Any]]", result)["target"]


def _claim_on(target: dict[str, Any]) -> dict[str, Any]:
    option = next(o for o in target["source_options"] if o["side"] == "new")
    return {"uid": "", "revision": 0, "title": f"Zero in {target['file']}", "payload": {
        "claim": "VALUE becomes zero.", "trigger": "A caller divides by VALUE.", "consequence": "Requests fail.",
        "grounds": "The captured change sets zero.", "file": target["file"],
        "line": (option["source_range"] or {"start": 1})["start"], "severity": "high",
        "evidence_refs": [{key: option[key] for key in ("source_id", "basis", "source_range")}]}}


type Hook = Callable[[HostToolBinding, dict[str, Any], int], dict[str, Any] | Awaitable[dict[str, Any]]]


@dataclass
class Reviewer:
    """A scripted model: reviews every target, claims on files *claimed* selects, confirms every claim."""

    claimed: Callable[[str], bool] = lambda file: file == "api.py"
    hooks: dict[str, Hook] = field(default_factory=dict)
    after: dict[str, Callable[[HostToolBinding], None]] = field(default_factory=dict)
    calls: list[dict[str, Any]] = field(default_factory=list)

    def kinds(self) -> list[str]:
        return [call["kind"] for call in self.calls]

    async def __call__(self, backend: object, cwd: Path, prompt: str,
                       **kwargs: Any) -> tuple[Any, None, None]:  # noqa: ANN401 -- run_agent keywords
        binding: HostToolBinding = kwargs["host_tools"]
        judged = judge_packet(prompt)
        work = None if judged is not None else assignment_of(prompt)
        kind = judged[0] if judged is not None else work["kind"]  # type: ignore[index]
        self.calls.append({"kind": kind, "backend": backend, "prompt": prompt, "work": work, "binding": binding,
                           "cwd": cwd, **kwargs})
        if judged is not None:
            value = judge_answer(*judged)
        elif kind == "challenge":
            value = {"claims": [], "verdicts": [  # confirm every judged claim
                {"uid": c["uid"], "revision": c["revision"], "verdict": "confirmed", "duplicate_of": None,
                 "grounds": "The caller divides by it.", "evidence_refs": []} for c in work["claims"]]}  # type: ignore[index]
        else:
            targets = [lookup(binding, t) for t in work["work"]["targets"]["ids"]]  # type: ignore[index]
            value = {"targets": [{"target_id": t["target_id"], "status": "reviewed", "reason": "Inspected.",
                                  "evidence_refs": []} for t in targets],
                     "claims": [_claim_on(t) for t in targets if self.claimed(t["file"]) and not t["binary"]]}
        call_id = f"submit-{len(self.calls)}"
        index = self.kinds().count(kind) - 1
        async with binding.attempt(HostToolEndpoint):
            hook = self.hooks.get(kind)
            if hook is not None:
                result = hook(binding, value, index)
                value = await result if inspect.isawaitable(result) else result
            binding.admit(call_id, "structured_output", value, terminal=True)
            accepted = binding.submit(call_id, value)
            binding.native_settled = True
        if kind in self.after:
            self.after[kind](binding)
        return accepted, None, None


def install(monkeypatch: pytest.MonkeyPatch, reviewer: Reviewer) -> None:
    fake = scripted_agent(reviewer)
    monkeypatch.setattr(review_attempt_dispatch, "agent", fake)
    monkeypatch.setattr(review_enrichments, "agent", fake)
