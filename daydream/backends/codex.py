"""Codex CLI adapter: ``codex exec --experimental-json`` on the shared JSONL driver.

Success requires the latest public ``turn.completed``, stdout EOF and an independently
observed zero exit, delivered only after bounded cleanup. After completion the
terminal-drain allowance is fixed once; any later expiry is non-retryable, so a
possibly completed mutation is never replayed. Read-only turns at a worktree root run
in a disposable checkout; host tools are served from this attempt's loopback MCP
server, registered through additive ``-c`` overrides and the child environment only.
"""

from __future__ import annotations

import asyncio
import json
import tempfile
from contextlib import AsyncExitStack, aclosing, contextmanager
from functools import partial
from pathlib import Path
from typing import TYPE_CHECKING

from daydream.backends import (
    AgentEvent,
    AgentRequest,
    BackendCapabilities,
    BackendExecutionInput,
    CodexSettings,
    ContinuationToken,
    InputTransport,
    RequestControls,
    RequestEvent,
    ResultEvent,
)
from daydream.backends.codex_stream import CodexCodec, CodexError, CodexLifecycleError
from daydream.backends.driver import SpawnSpec, SubprocessJsonlDriver, selection_identity
from daydream.backends.host_endpoint import HOST_SERVER, McpHostEndpoint, exempt_loopback_from_proxy
from daydream.backends.lifecycle import current_lifecycle
from daydream.config import DEFAULT_CODEX_MODEL
from daydream.disposable_checkout import DisposableCheckouts, isolated_child_environment, rebind_source_paths
from daydream.git.models import GitError
from daydream.git.repo import GitRepo

if TYPE_CHECKING:
    from collections.abc import AsyncGenerator, Iterator, Mapping

__all__ = ["CodexBackend", "CodexError", "CodexLifecycleError"]
# The child reads this attempt's callback secret from its environment, never from argv or a prompt.
_HOST_TOKEN_ENV = "DAYDREAM_HOST_TOOLS_TOKEN"


class CodexBackend:
    """Run ``codex exec`` per invocation and translate its public JSONL stream."""

    # Read-only turns run in a disposable checkout that cannot read host artifact paths.
    input_transport = InputTransport.INLINE_WHEN_READ_ONLY

    def __init__(self, model: str | None, *, reasoning_effort: str | None = None,
                 execution_input: BackendExecutionInput) -> None:
        self.model = model or DEFAULT_CODEX_MODEL
        self.reasoning_effort = reasoning_effort
        self._execution = execution_input
        settings = execution_input.settings
        self._settings = settings if isinstance(settings, CodexSettings) else CodexSettings()
        self.capabilities = BackendCapabilities(host_tools=True, fanout_concurrency=execution_input.fanout_concurrency,
                                                retry=execution_input.retry_policy)
        self._driver = SubprocessJsonlDriver("codex")
        self._checkouts = DisposableCheckouts("daydream-codex-read-only-")

    def bind_review_context(self, original_source: Path) -> dict[str, object]:
        """Identify the model and effort; native authentication and user configuration stay live."""
        del original_source
        return selection_identity(self.model, self.reasoning_effort)

    async def execute(self, cwd: Path, request: AgentRequest) -> AsyncGenerator[AgentEvent]:
        """Yield one invocation's events; read-only preparation failures raise CodexError, never fall back."""
        binding = request.host_tools
        if binding is not None and (request.continuation is not None or not request.read_only):
            raise ValueError("Codex host tools require a fresh read-only invocation without continuation")
        if binding is None and request.instructions is not None:
            raise ValueError("Codex review instructions are served only with host tools")
        lifecycle = current_lifecycle()
        if lifecycle is not None:
            lifecycle.activate("codex")
        async with AsyncExitStack() as stack:
            host = None
            if binding is not None and request.schema is not None:
                binding.configure_schema(request.schema)
                host = await stack.enter_async_context(binding.attempt(partial(McpHostEndpoint, native_owner="Codex")))
            checkout = await self._checkout(stack, cwd, request)
            schema_path = None if host is not None or request.schema is None else stack.enter_context(
                _schema_file(request.schema))
            request_event, spec = await self._prepare(cwd, checkout, request, host, schema_path)
            yield request_event
            codec = CodexCodec(spec, self._settings, idle_s=self._execution.stream_idle_timeout_s, host=host,
                                result=partial(self._result, request, isolated=checkout is not None))
            # The process is reaped before its endpoint's transport is released.
            stream = await stack.enter_async_context(aclosing(self._driver.run(codec)))
            async for event in stream:
                yield event

    def _result(self, request: AgentRequest, thread_id: str | None, *, isolated: bool) -> ResultEvent:
        # A disposable checkout is deleted and an ephemeral thread never stored: neither can resume.
        resumable = request.persist_session and thread_id and not isolated
        token = ContinuationToken("codex", {"thread_id": thread_id}) if resumable else None
        return ResultEvent(structured_output=None, continuation=token, model_name=self.model, session_id=thread_id)

    async def _checkout(self, stack: AsyncExitStack, cwd: Path, request: AgentRequest) -> Path | None:
        """Hold a shared disposable checkout for a read-only turn at a worktree root."""
        if not request.read_only:
            return None
        try:
            if not await asyncio.to_thread(GitRepo(cwd).is_worktree_root):
                return None
            if _resumed(request) is not None:
                # The thread retains its deleted checkout cwd; refuse rather than silently changing cwd.
                raise CodexError("read-only Codex sessions cannot be resumed: the thread's stored cwd is a per-call "
                                 "disposable clone deleted when the turn ends")
            return await stack.enter_async_context(self._checkouts.hold(cwd))
        except (GitError, OSError) as exc:
            raise CodexError("failed to create disposable read-only checkout") from exc

    async def _prepare(self, cwd: Path, checkout: Path | None, request: AgentRequest,
                       host: McpHostEndpoint | None, schema_path: str | None) -> tuple[RequestEvent, SpawnSpec]:
        prompt, instructions, environment = request.prompt, request.instructions, self._execution.child_environment()
        if checkout is not None:
            # No spelling of the caller's source path reaches the isolated child's stdin.
            prompt = rebind_source_paths(prompt, cwd, checkout)
            instructions = instructions and rebind_source_paths(instructions, cwd, checkout)
            # The bounded macOS xcrun probe must never stall concurrent fan-out on the event loop.
            environment = await asyncio.to_thread(isolated_child_environment, environment)
        resumed = _resumed(request)
        argv = ["codex", "exec", "--experimental-json", "--model", self.model, "--sandbox",
                "read-only" if request.read_only else "danger-full-access", "--cd", str(checkout or cwd),
                *(["--ephemeral"] if not request.persist_session else []),
                *(["-c", f'model_reasoning_effort="{self.reasoning_effort}"'] if self.reasoning_effort else []),
                *(["--output-schema", schema_path] if schema_path else [])]
        if host is not None:
            argv += _host_overrides(host, instructions)
            environment[_HOST_TOKEN_ENV] = host.token
            exempt_loopback_from_proxy(environment)  # a proxy must never see the callback or its secret
        if resumed is not None:
            argv += ["resume", resumed]
        controls = RequestControls(
            "codex", read_only=request.read_only, persist_session=request.persist_session,
            resumed=resumed is not None, native_schema=None if request.schema is None else False,
            host_tools=host is not None, isolation="clone" if checkout is not None else None)
        event = RequestEvent(prompt, controls, system_prompt=instructions, model_name=self.model, session_id=resumed,
                             reasoning_effort=self.reasoning_effort, output_schema=request.schema)
        return event, SpawnSpec(argv, environment, cwd=checkout, stdin=prompt.encode())

    async def cancel(self) -> None:
        """Terminate and reap every active Codex process."""
        await self._driver.cancel()


def _resumed(request: AgentRequest) -> str | None:
    """The thread to resume: only a persisted call resumes, since --ephemeral would still append to it."""
    token = request.continuation
    thread = token.data.get("thread_id") if token is not None and token.backend == "codex" else None
    return thread if request.persist_session and isinstance(thread, str) else None


def _host_overrides(host: McpHostEndpoint, instructions: str | None) -> list[str]:
    server = f"mcp_servers.{HOST_SERVER}"
    overrides = [
        f'{server}.url="{host.mcp_url}"', f'{server}.bearer_token_env_var="{_HOST_TOKEN_ENV}"',
        f"{server}.required=true",  # without it Codex runs the model with no host tools
        # codex exec refuses unapproved MCP calls; this approves only this server's tools.
        f'{server}.default_tools_approval_mode="approve"',
        f'shell_environment_policy.set.{_HOST_TOKEN_ENV}=""',  # model shell commands never inherit the secret
    ]
    if instructions:
        # A TOML basic string: JSON escaping plus DEL, which TOML forbids raw.
        overrides.append("developer_instructions=" + json.dumps(instructions, ensure_ascii=False).replace(
            "\x7f", "\\u007f"))
    return [part for override in overrides for part in ("-c", override)]


@contextmanager
def _schema_file(schema: Mapping[str, object]) -> Iterator[str]:
    """A temporary ``--output-schema`` file, removed after the child exits."""
    handle = tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", suffix=".json",  # noqa: SIM115
                                         prefix="daydream-schema-", delete=False)
    try:
        with handle:
            json.dump(schema, handle, separators=(",", ":"))
            handle.write("\n")
        yield handle.name
    finally:
        Path(handle.name).unlink(missing_ok=True)
