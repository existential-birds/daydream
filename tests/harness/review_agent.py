"""A scripted committed-review model answering each dispatch through its real host binding."""

from __future__ import annotations

import json
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, cast

from daydream import review_enrichments, review_scheduler
from daydream.host_tools import HostToolBinding, HostToolEndpoint
from tests.harness.backend import scripted_agent
from tests.harness.stub_backend import judge_answer, judge_packet

if TYPE_CHECKING:
    from pathlib import Path

    import pytest


def assignment_of(prompt: str) -> dict[str, Any]:
    """The dispatch's assignment, on the host-token line after the opening."""
    token = prompt.split(" ", 1)[0]
    line = next(line for line in prompt.split("\n") if line.startswith(f"{token} Committed review assignment: "))
    value: dict[str, Any] = json.loads(line.split(" Committed review assignment: ", 1)[1])
    return value


def lookup(binding: HostToolBinding, target_id: str) -> dict[str, Any]:
    result = binding.host_tools["review_source"].callback(
        {"target_id": target_id, "path": None, "historical_context": None, "cursor": None})
    return cast("dict[str, dict[str, Any]]", result)["target"]


def claim_on(target: dict[str, Any], title: str | None = None) -> dict[str, Any]:
    option = next(o for o in target["source_options"] if o["side"] == "new")
    return {"uid": "", "revision": 0, "title": title or f"Zero in {target['file']}", "payload": {
        "claim": "VALUE becomes zero.", "trigger": "A caller divides by VALUE.", "consequence": "Requests fail.",
        "grounds": "The captured change sets zero.", "file": target["file"],
        "line": (option["source_range"] or {"start": 1})["start"], "severity": "high",
        "evidence_refs": [{key: option[key] for key in ("source_id", "basis", "source_range")}]}}


def confirmations(claims: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """A challenge's verdicts confirming every claim it judges."""
    return [{"uid": c["uid"], "revision": c["revision"], "verdict": "confirmed", "duplicate_of": None,
             "grounds": "The caller divides by it.", "evidence_refs": []} for c in claims]


type Hook = Callable[[HostToolBinding, dict[str, Any], int], dict[str, Any]]


@dataclass
class Reviewer:
    """A scripted model: reviews every target, claims on files *claimed* selects, confirms every claim.

    ``hooks[kind]`` sees the binding, the planned answer and how many dispatches of that kind came
    before; it returns the answer to submit, or raises as a failing native turn would. ``after[kind]``
    runs once the turn settled. Each call records the backend, prompt, assignment (``work``, None for
    an enrichment judge), binding, cwd and the ``run_agent`` keyword arguments.
    """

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
            value = {"claims": [], "verdicts": confirmations(work["claims"])}  # type: ignore[index]
        else:
            targets = [lookup(binding, t) for t in work["work"]["targets"]["ids"]]  # type: ignore[index]
            value = {"targets": [{"target_id": t["target_id"], "status": "reviewed", "reason": "Inspected.",
                                  "evidence_refs": []} for t in targets],
                     "claims": [claim_on(t) for t in targets if self.claimed(t["file"]) and not t["binary"]]}
        async with binding.attempt(HostToolEndpoint):
            hook = self.hooks.get(kind)
            if hook is not None:
                value = hook(binding, value, self.kinds().count(kind) - 1)
            binding.admit(f"submit-{len(self.calls)}", "structured_output", value, terminal=True)
            accepted = binding.submit(f"submit-{len(self.calls)}", value)
            binding.native_settled = True
        if kind in self.after:
            self.after[kind](binding)
        return accepted, None, None


def install(monkeypatch: pytest.MonkeyPatch, reviewer: Reviewer) -> None:
    """Answer every review dispatch and enrichment judge with *reviewer*."""
    fake = scripted_agent(reviewer)
    monkeypatch.setattr(review_scheduler, "agent", fake)
    monkeypatch.setattr(review_enrichments, "agent", fake)
