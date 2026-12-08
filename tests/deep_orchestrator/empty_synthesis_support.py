"""External-provider fixture for real-run terminal review journeys."""

from __future__ import annotations

from collections.abc import AsyncIterator, Callable, Iterable
from pathlib import Path
from typing import Any

from daydream.backends import AgentEvent
from daydream.run_spec import EvidenceOptions, LocalCheckout, ReviewOptions, RunSpec
from tests.harness.specs import make_spec
from tests.harness.stub_backend import StubBackend


class EmptyReviewBackend(StubBackend):
    """Review without proposing a claim unless a test scripts one; a responder may act on or fail any prompt."""

    def __init__(
        self, target: Path, *, responder: Callable[[str], Iterable[AgentEvent | BaseException] | None] | None = None,
    ) -> None:
        super().__init__(target)
        self.review_claims = []
        self.responder = responder

    async def execute(self, cwd: Path, prompt: str, *args: Any, **kwargs: Any) -> AsyncIterator[AgentEvent]:
        events = self.responder(prompt) if self.responder is not None else None
        if events is not None:
            self.calls.append({"prompt": prompt, "model": self.model})
            for event in events:
                if isinstance(event, BaseException):
                    raise event
                yield event
            return
        async for event in super().execute(cwd, prompt, *args, **kwargs):
            yield event


def empty_review_spec(target: Path, trajectory: Path, **overrides: Any) -> RunSpec:
    """Use production review/report routing without a publishing or fix gate."""
    fields: dict[str, Any] = {
        "git": LocalCheckout(base="main"),
        "review": ReviewOptions(diagram="off"),
        "evidence": EvidenceOptions(trajectory_path=trajectory),
    }
    fields.update(overrides)
    return make_spec(target, **fields)
