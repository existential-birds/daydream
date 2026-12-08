"""Recording Backend fake for orchestration tests.

Each execute consumes one scripted turn; the final turn repeats. Turns contain
events and exceptions, allowing partial output before failure. Schema matching
and responders support fan-out independent of completion order. Prompt-based
review/fix routing belongs to StubBackend."""

from __future__ import annotations

import inspect
import os
from collections.abc import AsyncGenerator, AsyncIterator, Awaitable, Callable, Iterable, Sequence
from pathlib import Path
from types import SimpleNamespace
from typing import Any

from daydream import agent
from daydream.backends import AgentEvent, AgentRequest, BackendCapabilities, InputTransport, ResultEvent
from daydream.retry import RetryPolicy, retry_policy_from_environment

Turn = Sequence[AgentEvent | BaseException]

# A per-call hook: returns a ``Turn`` to yield, an async iterator to stream,
# ``None`` to fall through to schema/script selection, or an awaitable of any
# of those (awaited before the turn — the rendezvous shape).
Responder = Callable[..., "Turn | AsyncIterator[AgentEvent] | None | Awaitable[Any]"]

# The default turn: a bare terminal ResultEvent. This is what the ~20 fakes that
# only existed to satisfy the protocol (model-line spies, minimal runner stubs)
# yielded.
_DEFAULT_TURN: Turn = (ResultEvent(structured_output=None, continuation=None),)


def harness_capabilities(backend: object) -> BackendCapabilities:
    """Capabilities a fake declares through plain attributes, so tests can toggle them per instance.

    ``retry_policy`` wins; otherwise ``retry_attempts``/``retry_base_delay_s``/``retry_max_delay_s``
    fill in the ambient policy, as the production defaults would.
    """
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
    async def run_agent(*args: Any, **kwargs: Any) -> agent.AgentOutcome:
        output, continuation, stop = await run(*args, **kwargs)
        return (agent.Completed(output, continuation) if stop is None
                else agent.Stopped(stop, output, continuation))

    return SimpleNamespace(run_agent=run_agent, console=agent.console, stop_of=agent.stop_of)


def turn_arguments(request: AgentRequest, *, host: bool = False) -> dict[str, Any]:
    """A request as the keyword arguments the fakes record; ``host`` adds instructions and the binding."""
    arguments: dict[str, Any] = {"output_schema": request.schema, "continuation": request.continuation,
                                 "read_only": request.read_only, "persist_session": request.persist_session}
    if host:
        arguments.update(review_instructions=request.instructions, host_tools=request.host_tools)
    return arguments


class ScriptedBackend:
    """Record execute arguments in calls and expose ordered prompt, schema and
    read-only projections. Count cancellation separately."""

    input_transport = InputTransport.EXACT_PATHS

    def __init__(self, script: Sequence[Turn] | None = None, *, events: Turn | None = None,
        responses_by_schema: Sequence[tuple[dict[str, Any] | None, Turn]] | None = None,
        responder: Responder | None = None, model: str | None = "test-model", fanout_concurrency: int = 4, **attrs: Any,
    ) -> None:
        """Choose either per-call script turns or an events turn repeated on every call.

        Selection order: responder, first equal non-None schema, None-schema fallback,
        then script. Schemas compare by equality without hashing. A responder receives
        all seven execute arguments and may return a turn, async iterator, None, or an
        awaitable of those. Async iterators close with their consumer. With no script,
        emit a bare ResultEvent. Extra attrs advertise optional Backend capabilities."""
        if script is not None and events is not None:
            raise ValueError("pass either script= or events=, not both")
        if events is not None:
            script = [events]
        self._script: list[Turn] = [list(turn) for turn in script] if script else [list(_DEFAULT_TURN)]
        self._responses_by_schema: list[tuple[dict[str, Any] | None, Turn]] = [
            (schema, list(turn)) for schema, turn in (responses_by_schema or [])
        ]
        self._responder = responder
        self.model: Any = model
        self.fanout_concurrency = fanout_concurrency
        for name, value in attrs.items():
            setattr(self, name, value)
        self.calls: list[dict[str, Any]] = []
        self.cancel_calls = 0

    # --- Observables ---------------------------------------------------------

    @property
    def call_count(self) -> int:
        return len(self.calls)

    @property
    def prompts(self) -> list[str]:
        return [call["prompt"] for call in self.calls]

    @property
    def last_prompt(self) -> str:
        """The most recent prompt, or ``""`` if never called."""
        return self.calls[-1]["prompt"] if self.calls else ""

    @property
    def schemas(self) -> list[dict[str, Any] | None]:
        return [call["output_schema"] for call in self.calls]

    @property
    def read_only_calls(self) -> list[bool]:
        return [call["read_only"] for call in self.calls]

    # --- Backend surface -----------------------------------------------------

    capabilities = property(harness_capabilities)

    def bind_review_context(self, _original_source: Path) -> dict[str, object]:
        return {"configuration_identity": "0" * 64}

    async def execute(self, cwd: Path, request: AgentRequest) -> AsyncGenerator[AgentEvent, None]:
        prompt, output_schema, continuation = request.prompt, request.schema, request.continuation
        read_only, persist_session = request.read_only, request.persist_session
        self.calls.append({"cwd": cwd, "prompt": prompt, "output_schema": output_schema, "continuation": continuation,
                "read_only": read_only, "persist_session": persist_session, "request": request,
            }
        )
        index = min(len(self.calls) - 1, len(self._script) - 1)
        responded: Any = None
        if self._responder is not None:
            responded = self._responder(
                cwd, prompt, output_schema, continuation, read_only, persist_session
            )
            if inspect.isawaitable(responded):
                responded = await responded
        if responded is None:
            turn = self._turn_for_schema(output_schema)
            if turn is None:
                turn = self._script[index]
            async for item in self._raise_or_yield(turn):
                yield item
            return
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
        """Raise scripted exceptions at their exact position in either selected or
        responder-provided turns."""
        for item in turn:
            if isinstance(item, BaseException):
                raise item
            yield item

    def _turn_for_schema(self, output_schema: dict[str, Any] | None) -> Turn | None:
        """Select the first equal schema, then the None-key fallback; otherwise use the script."""
        for schema, turn in self._responses_by_schema:
            if schema is not None and schema == output_schema:
                return turn
        for schema, turn in self._responses_by_schema:
            if schema is None:
                return turn
        return None

    async def cancel(self) -> None:
        self.cancel_calls += 1
