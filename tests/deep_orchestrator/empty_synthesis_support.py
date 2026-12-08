"""External-provider fixture for real-run terminal review journeys."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from daydream.run_spec import EvidenceOptions, GitTarget, RunMode, RunSpec
from tests.harness.specs import make_spec
from tests.harness.stub_backend import StubBackend

if TYPE_CHECKING:
    from collections.abc import AsyncIterator, Callable, Iterable
    from pathlib import Path

    from daydream.backends import AgentEvent, AgentRequest
    from daydream.host_tools import HostToolBinding

    ReviewAnswer = Callable[[str, HostToolBinding], dict[str, Any]]
    ReviewScript = Callable[[ReviewAnswer, str, HostToolBinding], dict[str, Any]]


class EmptyReviewBackend(StubBackend):
    """Review without proposing a claim unless a test scripts one; a responder may act on or fail any prompt.

    ``review_script`` receives the scripted committed-review answer and may replace it or act on the binding.
    """

    def __init__(
        self, target: Path, *, responder: Callable[[str], Iterable[AgentEvent | BaseException] | None] | None = None,
    ) -> None:
        super().__init__(target)
        self.review_claims = []
        self.responder = responder
        self.review_script: ReviewScript | None = None

    def retarget(self, target: Path) -> None:
        """Follow a checkout the test moved."""
        self._target = target

    def _scripted_review(self, prompt: str, binding: HostToolBinding) -> dict[str, Any]:
        answer = super()._scripted_review
        return answer(prompt, binding) if self.review_script is None else self.review_script(answer, prompt, binding)

    def execute(self, cwd: Path, request: AgentRequest) -> AsyncIterator[AgentEvent]:
        events = self.responder(request.prompt) if self.responder is not None else None
        return super().execute(cwd, request) if events is None else self._respond(request.prompt, events)

    async def _respond(self, prompt: str, events: Iterable[AgentEvent | BaseException]) -> AsyncIterator[AgentEvent]:
        self.calls.append({"prompt": prompt, "model": self.model})
        for event in events:
            if isinstance(event, BaseException):
                raise event
            yield event


def empty_review_spec(target: Path, trajectory: Path, mode: RunMode, git: GitTarget) -> RunSpec:
    """Use production review/report routing without a publishing or fix gate."""
    return make_spec(target, mode, git=git, evidence=EvidenceOptions(trajectory_path=trajectory))
