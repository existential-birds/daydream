"""Recording Backend fake: each execute consumes one scripted turn (the last repeats) of events and exceptions."""

from __future__ import annotations

import inspect
import os
from collections.abc import AsyncGenerator, AsyncIterator, Awaitable, Callable, Iterable, Sequence
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any

from daydream import agent
from daydream.backends import AgentEvent, AgentRequest, BackendCapabilities, InputTransport, ResultEvent
from daydream.retry import RetryPolicy, retry_policy_from_environment

if TYPE_CHECKING:
    from pathlib import Path

Turn = Sequence[AgentEvent | BaseException]

# A per-call hook returning a turn, an async iterator, None (use the script), or an awaitable of those.
Responder = Callable[..., "Turn | AsyncIterator[AgentEvent] | Awaitable[Any] | None"]

_DEFAULT_TURN: Turn = (ResultEvent(structured_output=None, continuation=None),)


def harness_capabilities(backend: object) -> BackendCapabilities:
    """Capabilities from plain attributes; ``retry_policy`` wins over ``retry_*`` overrides of the ambient policy."""
    retry = getattr(backend, "retry_policy", None)
    if retry is None:
        ambient = retry_policy_from_environment(os.environ, backend="default")
        retry = RetryPolicy(getattr(backend, "retry_attempts", ambient.attempts),
                            getattr(backend, "retry_base_delay_s", ambient.base_delay_s),
                            getattr(backend, "retry_max_delay_s", ambient.max_delay_s))
    return BackendCapabilities(
        host_tools=getattr(backend, "supports_host_tools", False),
        review_instructions=getattr(backend, "supports_review_instructions", False),
        search_guidance=getattr(backend, "search_guidance", None),
        captured_source_reads=getattr(backend, "captured_source_reads", False),
        concise_fix_prompts=getattr(backend, "concise_fix_prompts", False),
        fanout_concurrency=getattr(backend, "fanout_concurrency", 4),
        retry=retry, audit_root=getattr(backend, "audit_root", None))


def scripted_agent(run: Callable[..., Awaitable[tuple[Any, Any, Any]]]) -> SimpleNamespace:
    """An ``agent`` module stand-in whose fake ``run_agent`` returns ``(output, continuation, stop)``."""
    async def run_agent(*args: object, **kwargs: object) -> agent.AgentOutcome:
        output, continuation, stop = await run(*args, **kwargs)
        return (agent.Completed(output, continuation) if stop is None
                else agent.Stopped(stop, output, continuation))

    return SimpleNamespace(run_agent=run_agent, console=agent.console, stop_of=agent.stop_of)


class ScriptedBackend:
    """Record execute arguments in ``calls`` and count cancellation separately."""

    input_transport = InputTransport.EXACT_PATHS

    def __init__(self, script: Sequence[Turn] | None = None, *, events: Turn | None = None,
        responder: Responder | None = None, model: str | None = "test-model", fanout_concurrency: int = 4,
        **attrs: object,
    ) -> None:
        """``script`` turns per call or ``events`` every call; a responder goes first; attrs set capabilities."""
        if script is not None and events is not None:
            raise ValueError("pass either script= or events=, not both")
        if events is not None:
            script = [events]
        self._script: list[Turn] = [list(turn) for turn in script] if script else [list(_DEFAULT_TURN)]
        self._responder = responder
        self.model: Any = model
        self.fanout_concurrency = fanout_concurrency
        for name, value in attrs.items():
            setattr(self, name, value)
        self.calls: list[dict[str, Any]] = []
        self.cancel_calls = 0

    @property
    def call_count(self) -> int:
        return len(self.calls)

    @property
    def prompts(self) -> list[str]:
        return [call["prompt"] for call in self.calls]

    @property
    def read_only_calls(self) -> list[bool]:
        return [call["read_only"] for call in self.calls]

    capabilities = property(harness_capabilities)

    def bind_review_context(self, _original_source: Path) -> dict[str, object]:
        return {"configuration_identity": "0" * 64}

    async def execute(self, cwd: Path, request: AgentRequest) -> AsyncGenerator[AgentEvent]:
        prompt, output_schema, continuation = request.prompt, request.schema, request.continuation
        read_only, persist_session = request.read_only, request.persist_session
        self.calls.append({"cwd": cwd, "prompt": prompt, "output_schema": output_schema, "continuation": continuation,
                           "read_only": read_only, "persist_session": persist_session, "request": request})
        responded: Any = None
        if self._responder is not None:
            responded = self._responder(cwd, prompt, output_schema, continuation, read_only, persist_session)
            if inspect.isawaitable(responded):
                responded = await responded
        if responded is None:
            responded = self._script[min(len(self.calls), len(self._script)) - 1]
        if isinstance(responded, AsyncIterator):
            try:
                async for event in responded:
                    yield event
            finally:
                aclose = getattr(responded, "aclose", None)
                if aclose is not None:
                    await aclose()
            return
        async for item in self._raise_or_yield(responded):
            yield item

    @staticmethod
    async def _raise_or_yield(turn: Iterable[AgentEvent | BaseException]) -> AsyncIterator[AgentEvent]:
        for item in turn:
            if isinstance(item, BaseException):
                raise item
            yield item

    async def cancel(self) -> None:
        self.cancel_calls += 1
