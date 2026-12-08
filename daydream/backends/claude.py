"""Claude Agent SDK backend: one declarative tool policy, the shared loopback MCP host and public SDK API only.

Every turn runs under ``bypassPermissions``, where preapproval restricts nothing, so one PreToolUse hook
evaluating the invocation's ``ToolPolicy`` is the boundary; SDK hooks fail open, so it always returns a
decision. Host tools are the attempt's loopback endpoint as an HTTP MCP server; the hook charges native starts.
"""

from __future__ import annotations

import asyncio
import json
import os
from contextlib import AsyncExitStack, suppress
from pathlib import Path
from typing import TYPE_CHECKING, Any, cast

import anyio
from claude_agent_sdk import ClaudeAgentOptions, ClaudeSDKClient, HookJSONOutput, HookMatcher, types as sdk
from claude_agent_sdk._version import __version__ as _sdk_version

from daydream import backends as core, clock
from daydream.backends.driver import selection_identity
from daydream.backends.host_endpoint import HOST_SERVER, McpHostEndpoint, exempt_loopback_from_proxy
from daydream.backends.lifecycle import current_lifecycle
from daydream.backends.policy import Deny, ToolPolicy, evaluate_tool_call, symlink_inventory
from daydream.config import DEFAULT_CLAUDE_MODEL, TEST_WALL_BUDGET_S
from daydream.host_tools import _MAX_RESULT_BYTES, HostToolFatal, HostToolRejected, UnsubmittedTurn

if TYPE_CHECKING:
    from collections.abc import AsyncGenerator, AsyncIterator

_BASH_TIMEOUT_MS = str(int(TEST_WALL_BUDGET_S * 1000))
# Background tasks are disabled: the host consumes final text and the CLI kills background work at turn end.
_CLI_ENV = {"CLAUDE_CODE_DISABLE_BACKGROUND_TASKS": "1", "BASH_DEFAULT_TIMEOUT_MS": _BASH_TIMEOUT_MS,
            "BASH_MAX_TIMEOUT_MS": _BASH_TIMEOUT_MS}
_BASH, _ORDINARY_TOOLS = {"Bash": "command"}, ["Read", "Write", "Edit", "Bash", "Glob", "Grep"]
_AUDIT_TOOLS, _HOST_NATIVE_TOOLS = ["Read", "Grep", "Glob", "StructuredOutput"], ["Read", "Grep", "Glob", "Bash"]
_HOST_PREFIX = f"mcp__{HOST_SERVER}__"
# Offer host tools directly, never behind tool search, and keep every bounded result inline.
_HOST_TOOL_META = {"anthropic/alwaysLoad": True, "anthropic/maxResultSizeChars": _MAX_RESULT_BYTES}
_READY_TIMEOUT_S, _EFFORTS = 5.0, frozenset({"low", "medium", "high", "xhigh", "max"})


class ClaudeAgentError(Exception):
    """An SDK ``is_error`` result: a failure, never a clean empty review."""


def _deny(reason: str) -> HookJSONOutput:
    return {"hookSpecificOutput": {"hookEventName": "PreToolUse", "permissionDecision": "deny",
                                   "permissionDecisionReason": reason}}


def _audit_cli_env(root: Path, base: dict[str, str]) -> dict[str, str]:  # every Git redirect to the snapshot
    git_dir = root / ".git"
    return {**base, **_CLI_ENV, "PWD": str(root), "OLDPWD": str(root), "GIT_DIR": str(git_dir),
            "GIT_WORK_TREE": str(root), "GIT_INDEX_FILE": str(git_dir / "index"),
            "GIT_OBJECT_DIRECTORY": str(git_dir / "objects"), "GIT_COMMON_DIR": str(git_dir),
            "GIT_ALTERNATE_OBJECT_DIRECTORIES": "", "GIT_CEILING_DIRECTORIES": str(root.parent), "GIT_PREFIX": ""}


def _usage(raw: dict[str, Any] | None, *, camel: bool = False) -> core.TokenUsage:
    """Anthropic input excludes cache reads/writes; fold both in while keeping the cached subsets."""
    keys = (("inputTokens", "outputTokens", "cacheReadInputTokens", "cacheCreationInputTokens") if camel else
            ("input_tokens", "output_tokens", "cache_read_input_tokens", "cache_creation_input_tokens"))
    values = [(raw or {}).get(key) for key in keys]
    total = None if values[0] is None else int(values[0]) + int(values[2] or 0) + int(values[3] or 0)
    return core.TokenUsage(input_tokens=total, output_tokens=values[1], cached_tokens=values[2],
                           cache_creation_tokens=values[3])


def _model_usage(raw: dict[str, Any]) -> tuple[dict[str, core.TokenUsage], str | None]:
    """Per-model totals keyed by canonical model, and the provider when exactly one served them."""
    providers = {usage.get("provider") for usage in raw.values()} - {None}
    return ({usage.get("canonicalModel") or model: _usage(usage, camel=True) for model, usage in raw.items()},
            str(next(iter(providers))) if len(providers) == 1 else None)


def _host_status(status: object) -> tuple[object, list[str]]:
    servers = status.get("mcpServers", []) if isinstance(status, dict) else []
    entries = [item for item in servers if isinstance(item, dict) and item.get("name") == HOST_SERVER]
    entry: dict[str, Any] = entries[0] if len(entries) == 1 else {}
    return entry.get("status"), sorted(str(tool.get("name")) for tool in entry.get("tools") or [])


async def _confirm_ready(client: ClaudeSDKClient, endpoint: McpHostEndpoint) -> None:
    """Before any provider request, require this exact server's tools/list and connected registration."""
    deadline = endpoint.binding.deadline
    state: object = None
    names: list[str] = []
    try:
        async with asyncio.timeout(min(_READY_TIMEOUT_S, max(0.0, deadline - clock.monotonic()))):
            while True:
                state, names = _host_status(await client.get_mcp_status())
                if state not in {None, "pending"} and (state != "connected" or endpoint.ready):
                    break
                await asyncio.sleep(0.02)
    except TimeoutError:
        if clock.monotonic() >= deadline:
            raise endpoint.fatal("Host-tool absolute deadline expired during native setup",
                                 code="deadline_expired") from None
    if state != "connected" or not endpoint.ready or names != sorted(endpoint.schemas()):
        raise endpoint.fatal(f"Claude did not register the host tools before provider work (status {state!r})",
                             code="native_readiness")


class _Invocation:
    """One execute call's options, policy hook and message translation."""

    def __init__(self, backend: ClaudeBackend, request: core.AgentRequest, options: ClaudeAgentOptions,
                 policy: ToolPolicy) -> None:
        self.request, self.options, self.policy, self.model = request, options, policy, backend.model
        self.audited = backend.audit_root is not None
        self.binding = request.host_tools
        self.endpoint: McpHostEndpoint | None = None
        self.terminal, self.failure = cast(core.ResultEvent | None, None), cast(Exception | None, None)
        self.session_id = self.stop_reason = self.last_model = cast(str | None, None)
        self.interrupted = False
        self._names: dict[str, str] = {}
        self._skipped: set[str] = set()
        options.hooks = {"PreToolUse": [HookMatcher(matcher=".*", hooks=[self.hook])]}

    def serve(self, endpoint: McpHostEndpoint) -> None:
        self.endpoint = endpoint
        exempt_loopback_from_proxy(self.options.env)
        self.options.mcp_servers = {HOST_SERVER: {"type": "http", "url": endpoint.mcp_url,
                                                  "headers": {"Authorization": "Bearer " + endpoint.token}}}

    def _host_served(self, name: object) -> bool:
        return (self.endpoint is not None and isinstance(name, str) and name.startswith(_HOST_PREFIX)
                and name.removeprefix(_HOST_PREFIX) in self.endpoint.schemas())

    def _admit(self, call_id: str | None, name: object, arguments: object) -> str | None:
        """Charge one native start before it runs; the MCP handler admits host calls itself."""
        endpoint = self.endpoint
        if endpoint is None or self._host_served(name):
            return None
        if not endpoint.current():
            return "This attempt's host-tool authority is closed; no further tool runs"
        if endpoint.binding.accepted:
            return "structured_output was accepted and this assignment has ended; make no further tool calls"
        try:
            endpoint.binding.admit(call_id, name, arguments if isinstance(arguments, dict) else {})
        except (HostToolRejected, HostToolFatal) as exc:
            return str(exc)
        return None

    async def hook(self, input_data: object, tool_use_id: str | None, context: object) -> HookJSONOutput:
        """The one PreToolUse decision; it never raises, because a raising SDK hook fails open."""
        del context
        try:
            payload = cast(dict[str, Any], input_data) if isinstance(input_data, dict) else {}
            name, arguments = payload.get("tool_name"), payload.get("tool_input")
            if (denial := self._admit(tool_use_id, name, arguments)) is not None:
                return _deny(denial)
            decision = evaluate_tool_call(self.policy, name, arguments)
            return _deny(decision.reason) if isinstance(decision, Deny) else {}
        except Exception as exc:  # noqa: BLE001 - a raising hook would fail open
            if self.endpoint is None:
                return _deny("the tool call could not be checked")
            failure = HostToolFatal("Host admission failed unexpectedly", code="callback_failed",
                                    preacceptance=not self.endpoint.binding.possibly_accepted)
            failure.__cause__ = exc
            return _deny(str(self.endpoint.fail(failure)))

    def request_event(self, effort: str | None) -> core.RequestEvent:
        request, options = self.request, self.options
        native = isinstance(request.output, core.JsonOutput)
        return core.RequestEvent(prompt=request.prompt, system_prompt=request.instructions, model_name=self.model,
                            session_id=options.resume, reasoning_effort=effort, output_schema=request.schema,
                            controls=core.RequestControls(
                                backend="claude", read_only=request.read_only,
                                persist_session="no-session-persistence" not in options.extra_args,
                                resumed=options.resume is not None,
                                tool_count=len(options.tools) if isinstance(options.tools, list) else None,
                                native_schema=False if native else None, host_tools=self.binding is not None,
                                isolation="audit_root" if self.audited else None))

    def translate(self, message: object) -> list[core.AgentEvent]:
        if isinstance(message, sdk.AssistantMessage):
            return self._assistant(message)
        if isinstance(message, sdk.UserMessage):
            return self._user(message)
        if isinstance(message, sdk.ResultMessage):
            return self._result(message)
        return []

    def _assistant(self, message: sdk.AssistantMessage) -> list[core.AgentEvent]:
        self.last_model = getattr(message, "model", None) or self.last_model
        self.stop_reason = getattr(message, "stop_reason", None) or self.stop_reason
        self.session_id = getattr(message, "session_id", None) or self.session_id
        events = [event for event in map(self._block, message.content) if event is not None]
        message_id = getattr(message, "message_id", "") or ""
        usage = _usage(getattr(message, "usage", None))
        if usage.input_tokens is not None and usage.output_tokens is not None:
            events.append(core.UsageEvent(scope="turn", usage=usage, model_name=self.last_model, message_id=message_id))
        return [*events, core.TurnEndEvent(message_id=message_id, model_name=self.last_model)]

    def _block(self, block: object) -> core.AgentEvent | None:
        if isinstance(block, sdk.TextBlock) and block.text:
            return core.TextEvent(text=block.text)
        if isinstance(block, sdk.ThinkingBlock) and block.thinking:
            return core.ThinkingEvent(text=block.thinking)
        if not isinstance(block, sdk.ToolUseBlock):
            return None
        self._names[block.id] = block.name
        if block.name == "StructuredOutput":  # the result arrives on the ResultMessage
            self._skipped.add(block.id)
            return None
        return core.ToolStartEvent(id=block.id, name=block.name, input=block.input or {})

    def _user(self, message: sdk.UserMessage) -> list[core.AgentEvent]:
        events: list[core.AgentEvent] = []
        for block in message.content:
            if not isinstance(block, sdk.ToolResultBlock):
                continue
            name = self._names.get(block.tool_use_id)
            if self.endpoint is not None and self.endpoint.current() and not self._host_served(name):
                # A start the CLI refused before PreToolUse still counts once; a failure is retained.
                with suppress(HostToolFatal):
                    self.endpoint.binding.observe_start(block.tool_use_id, name)
            if block.tool_use_id in self._skipped:
                continue
            content = block.content
            output = content if isinstance(content, str) else "" if content is None else json.dumps(
                content, ensure_ascii=False)
            events.append(core.ToolResultEvent(id=block.tool_use_id, output=output, is_error=bool(block.is_error)))
        return events

    def _result(self, message: sdk.ResultMessage) -> list[core.AgentEvent]:
        self.session_id = message.session_id or self.session_id
        models, provider = _model_usage(getattr(message, "model_usage", None) or {})
        if self.last_model is None and len(models) == 1:
            self.last_model = next(iter(models))
        events: list[core.AgentEvent] = []
        structured = message.structured_output
        if self.binding is not None:
            # Host acceptance is the result; native completion settles it separately.
            structured = self.binding.accepted_result
            self.binding.native_settled = self.binding.accepted and not message.is_error
        cost = message.total_cost_usd
        if cost is not None or message.usage is not None or models:
            events.append(core.UsageEvent(scope="total", usage=_usage(message.usage), cost_usd=cost,
                                     cost_source="reported" if cost is not None else None,
                                     model_name=self.last_model, provider_name=provider, models=models or None))
        self.terminal = self.result_event(structured, provider, message)
        if not message.is_error:
            return events
        fatal = self.binding.fatal_error if self.binding is not None else None
        detail = message.result or message.subtype or "unknown error"
        self.failure = fatal or ClaudeAgentError(f"Claude agent run failed: {detail}")
        return [*events, self.terminal]

    def result_event(self, structured: object, provider: str | None,
                     message: sdk.ResultMessage | None = None) -> core.ResultEvent:
        if message is None and self.binding is not None:
            structured = self.binding.accepted_result
        persisted = "no-session-persistence" not in self.options.extra_args
        ok = message is None or not message.is_error
        token = (core.ContinuationToken(backend="claude", data={"session_id": self.session_id})
                 if persisted and self.session_id and ok else None)
        reason = getattr(message, "stop_reason", None) or self.stop_reason or (message.subtype if message else None)
        return core.ResultEvent(
            structured_output=structured, continuation=token, model_name=self.last_model, provider_name=provider,
            session_id=self.session_id, finish_reason=reason, duration_ms=getattr(message, "duration_ms", None),
            duration_api_ms=getattr(message, "duration_api_ms", None))

    async def check(self, client: ClaudeSDKClient) -> None:
        """Raise a terminal error result; a terminal host failure interrupts the conversation, not instantly."""
        if self.failure is not None:
            raise self.failure
        failed = self.binding is not None and self.binding.fatal_error is not None
        if failed and not self.interrupted and self.terminal is None:
            self.interrupted = True
            await client.interrupt()

    async def abandon(self, client: ClaudeSDKClient, response: AsyncIterator[object], *, closing: bool) -> None:
        """Revoke the attempt and interrupt an unfinished turn, so the CLI exits on stdin EOF at once."""
        if self.binding is not None:
            self.binding.close_attempt()
        with anyio.move_on_after(_READY_TIMEOUT_S, shield=True):
            if self.terminal is None:
                await client.interrupt()
            if self.terminal is None and closing:
                _ = [message async for message in response]

    def final_error(self) -> Exception | None:
        binding = self.binding
        if binding is None or binding.fatal_error is not None or binding.closed:
            return None if binding is None else binding.fatal_error
        return UnsubmittedTurn("Claude completed its turn without an accepted structured_output submission")


class ClaudeBackend:
    """Translate Claude SDK messages into the unified AgentEvent stream."""

    def __init__(self, model: str | None = None, *, reasoning_effort: str | None = None,
                 execution_input: core.BackendExecutionInput | None = None, audit_root: Path | None = None,
                 audit_outward_symlinks: frozenset[Path] = frozenset()) -> None:
        if reasoning_effort is not None and reasoning_effort not in _EFFORTS:
            raise ValueError(f"Claude backend does not support reasoning effort {reasoning_effort!r}; "
                             f"expected one of {sorted(_EFFORTS)}")
        self.model = model or DEFAULT_CLAUDE_MODEL
        self.reasoning_effort = cast(sdk.EffortLevel | None, reasoning_effort)
        self._execution = execution_input or core.BackendExecutionInput.from_environment(os.environ, backend="claude")
        self.audit_root = audit_root.resolve(strict=True) if audit_root is not None else None
        links = frozenset(Path(os.path.abspath(path)) for path in audit_outward_symlinks)
        if self.audit_root is None and links:
            raise ValueError("audit_outward_symlinks requires audit_root")
        if self.audit_root is not None and any(not path.is_relative_to(self.audit_root) for path in links):
            raise ValueError("audit_outward_symlinks must be inside audit_root")
        self.audit_policy = None if self.audit_root is None else ToolPolicy(
            allowed=frozenset(_AUDIT_TOOLS), audit_root=str(self.audit_root),
            audit_symlinks=frozenset(map(str, links)) | symlink_inventory(self.audit_root))
        self.input_transport = core.InputTransport.INLINE if self.audit_root else core.InputTransport.EXACT_PATHS
        self.capabilities = core.BackendCapabilities(
            host_tools=True, fanout_concurrency=self._execution.fanout_concurrency,
            retry=self._execution.retry_policy, audit_root=self.audit_root)
        self._active_clients: set[ClaudeSDKClient] = set()

    def bind_review_context(self, original_source: Path) -> dict[str, object]:
        del original_source  # only the selected model, effort and pinned SDK; native auth stays live
        return selection_identity(self.model, self.reasoning_effort, _sdk_version)

    def _validate(self, cwd: Path, request: core.AgentRequest) -> None:
        host = request.host_tools
        if host is not None:
            if (self.audit_root is not None or request.continuation is not None or not request.read_only
                    or request.persist_session):
                raise ValueError("Claude host tools require a fresh, nonpersistent read-only invocation "
                                 "without audit isolation or continuation")
            host.configure_schema(request.schema or {})
        elif request.instructions is not None:
            raise ValueError("Claude review instructions are served only with host tools")
        if self.audit_root is None:
            return
        try:
            resolved = cwd.resolve(strict=True)
        except (OSError, RuntimeError, ValueError) as exc:
            raise ClaudeAgentError("audit isolation requires an existing canonical cwd") from exc
        if resolved != self.audit_root:
            raise ClaudeAgentError("audit isolation requires the bound audit root cwd")
        if not request.read_only or request.continuation is not None:
            raise ClaudeAgentError("audit isolation requires read_only=True and allows no continuation")

    def _options(self, cwd: Path, request: core.AgentRequest) -> tuple[ClaudeAgentOptions, ToolPolicy]:
        host, audit = request.host_tools, self.audit_root
        schema = request.schema if host is None and isinstance(request.output, core.JsonOutput) else None
        persist = request.persist_session and audit is None
        options = ClaudeAgentOptions(
            cwd=str(audit or cwd), permission_mode="bypassPermissions", model=self.model,
            output_format={"type": "json_schema", "schema": schema} if schema else None,
            max_buffer_size=10 * 1024 * 1024, effort=self.reasoning_effort,
            extra_args={} if persist else {"no-session-persistence": None},
            env={**self._execution.child_environment(), **_CLI_ENV})
        token = request.continuation
        if token is not None and token.backend == "claude" and token.data.get("session_id"):
            options.resume = token.data["session_id"]
        if audit is not None and self.audit_policy is not None:
            options.tools, options.allowed_tools = list(_AUDIT_TOOLS), list(_AUDIT_TOOLS)
            options.mcp_servers, options.strict_mcp_config, options.setting_sources = {}, True, []
            options.skills, options.plugins, options.agents = [], [], None
            options.env = _audit_cli_env(audit, self._execution.child_environment())
            return options, self.audit_policy
        options.allowed_tools, options.setting_sources = list(_ORDINARY_TOOLS), ["user"]
        if host is not None:
            # Exact host names beside the inspection tools; strict MCP config excludes user servers.
            names = [_HOST_PREFIX + name for name in (*sorted(host.host_tools), "structured_output")]
            options.tools, options.allowed_tools = list(_HOST_NATIVE_TOOLS), [*_HOST_NATIVE_TOOLS, *names]
            options.strict_mcp_config, options.system_prompt = True, request.instructions
            return options, ToolPolicy(allowed=frozenset(options.allowed_tools), shell_tools=_BASH,
                                       read_only_shell=True)
        if request.read_only:
            return options, ToolPolicy(allowed=frozenset({"Read", "Grep", "Glob", "Bash", "StructuredOutput"}),
                                       shell_tools=_BASH, read_only_shell=True)
        return options, ToolPolicy(shell_tools=_BASH)

    async def execute(self, cwd: Path, request: core.AgentRequest) -> AsyncGenerator[core.AgentEvent]:
        """Yield SDK events; an error raises after its terminal evidence. Only Claude tokens resume."""
        self._validate(cwd, request)
        invocation = _Invocation(self, request, *self._options(cwd, request))
        if (lifecycle := current_lifecycle()) is not None:
            lifecycle.activate("claude")
        yield invocation.request_event(self.reasoning_effort)
        async with AsyncExitStack() as attempt:
            binding = invocation.binding
            if binding is not None:
                invocation.serve(await attempt.enter_async_context(binding.attempt(
                    lambda bound: McpHostEndpoint(bound, native_owner="Claude", tool_meta=_HOST_TOOL_META))))
            client = await attempt.enter_async_context(ClaudeSDKClient(options=invocation.options))
            if binding is not None:
                # Unwinding revokes this attempt before the client disconnects: closure first.
                attempt.callback(binding.close_attempt)
            self._active_clients.add(client)
            attempt.callback(self._active_clients.discard, client)
            stream = self._converse(client, invocation)
            # Closing the conversation first interrupts and drains it before the client disconnects.
            attempt.push_async_callback(stream.aclose)
            async for event in stream:
                yield event

    async def _converse(self, client: ClaudeSDKClient, invocation: _Invocation) -> AsyncGenerator[core.AgentEvent]:
        response = client.receive_response()
        try:
            if invocation.endpoint is not None:
                await _confirm_ready(client, invocation.endpoint)
            await client.query(invocation.request.prompt)
            async for message in response:
                for event in invocation.translate(message):
                    yield event
                await invocation.check(client)
            yield invocation.terminal or invocation.result_event(None, None)
            if (error := invocation.final_error()) is not None:
                raise error
        except (GeneratorExit, asyncio.CancelledError) as stop:
            await invocation.abandon(client, response, closing=isinstance(stop, GeneratorExit))
            raise

    async def cancel(self) -> None:  # interrupt each active client; an interruption error propagates
        for client in list(self._active_clients):
            await client.interrupt()
