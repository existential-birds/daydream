"""Antigravity CLI (``agy``) adapter for daydream, registered as the ``antigravity`` backend.

One ``agy`` process per invocation runs headless ``stream-json``: the prompt is one
NDJSON user line on stdin and events arrive as NDJSON on stdout. Every invocation runs
a Daydream-owned custom agent behind a deny-by-default hook from a private per-run
directory (``run_directory``); the default agent never runs. The wire contract is the
one recorded on ``agy`` 1.5.15: other shapes are reported as parser coverage and never
count as success.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import re
from contextlib import AsyncExitStack
from functools import partial
from typing import TYPE_CHECKING

from daydream.backends import (
    AgentEvent,
    AgentRequest,
    BackendCapabilities,
    BackendExecutionInput,
    DiagnosticEvent,
    InputTransport,
    RequestControls,
    RequestEvent,
)
from daydream.backends.driver import SpawnSpec, SubprocessJsonlDriver
from daydream.backends.host_endpoint import McpHostEndpoint, exempt_loopback_from_proxy
from daydream.backends.lifecycle import current_lifecycle
from daydream.prompts.grounding import NO_SHELL_SEARCH_GUIDANCE
from daydream_backend_antigravity.codec import AgyCodec, AntigravityError
from daydream_backend_antigravity.run_directory import MCP_PERMISSION_SETTINGS, McpServer, create_run_directory

if TYPE_CHECKING:
    from collections.abc import AsyncGenerator
    from pathlib import Path

__all__ = ["AntigravityBackend", "AntigravityError"]

_AGY = "agy"
#: Oldest build whose headless contract Daydream has verified; older builds are refused.
VERSION_FLOOR = (1, 5, 15)
#: Newest verified build; newer ones proceed with a diagnostic (agy updates itself in the background).
VERIFIED_VERSION = (1, 5, 15)
_VERSION_LINE = re.compile(r"(\d+)\.(\d+)\.(\d+)")
_VERSION_TIMEOUT_S = 30.0
# The child runs with this directory as HOME: a dedicated agy home with its own sign-in.
HOME_ENV = "DAYDREAM_ANTIGRAVITY_HOME"
SEARCH_GUIDANCE = NO_SHELL_SEARCH_GUIDANCE.format(
    # Live agy offers some models read_file alone, whatever the agent's tool list names.
    tools="read_file, and grep_search, find_by_name and list_dir where your tool list offers them",
    limits="Host tools named in these instructions are served by the MCP server `daydream`. ",
)


def _version_text(version: tuple[int, ...]) -> str:
    return ".".join(str(part) for part in version)


def _refusal(reason: str) -> AntigravityError:
    return AntigravityError(f"{reason}. Daydream requires agy {_version_text(VERSION_FLOOR)} or newer; install or "
                            "update the Antigravity CLI and make sure `agy` is on PATH",
                            category="AUTH_CONFIG", retryable=False)


def _check_request(request: AgentRequest) -> None:
    if request.host_tools is not None and (request.continuation is not None or not request.read_only):
        raise ValueError("Antigravity host tools require a fresh read-only invocation with a terminal schema, "
                         "without continuation")
    if request.host_tools is None and request.instructions is not None:
        raise ValueError("Antigravity review instructions are served only with host tools")


class AntigravityBackend:
    """Backend wrapping ``agy`` in headless stream-json mode.

    ``persist_session=False`` cannot be honoured: agy always stores the conversation in
    its home. Such a call neither resumes nor returns a continuation.
    """

    input_transport = InputTransport.EXACT_PATHS

    def __init__(self, model: str | None = None, *, reasoning_effort: str | None = None,
                 execution_input: BackendExecutionInput) -> None:
        # Without a model agy uses its configured one; the generic label is replaced by init.model.
        self.model = model or "antigravity"
        self._model, self.reasoning_effort, self._execution = model, reasoning_effort, execution_input
        self.capabilities = BackendCapabilities(
            host_tools=True, search_guidance=SEARCH_GUIDANCE, fanout_concurrency=execution_input.fanout_concurrency,
            retry=execution_input.retry_policy)
        self._driver = SubprocessJsonlDriver(_AGY)
        self._version: tuple[int, int, int] | None = None
        self._version_lock = asyncio.Lock()

    def bind_review_context(self, original_source: Path) -> dict[str, object]:
        """Opaque identity of this adapter's native selection, without credentials or environment."""
        del original_source
        selection = json.dumps([self._model, self.reasoning_effort]).encode()
        return {"configuration_identity": hashlib.sha256(selection).hexdigest()}

    def _environment(self) -> dict[str, str]:
        """The run-owned environment, with the dedicated agy home as HOME when one is selected."""
        environment = self._execution.child_environment()
        if home := environment.get(HOME_ENV):
            environment["HOME"] = home
        return environment

    async def _checked_version(self, environment: dict[str, str]) -> tuple[int, int, int]:
        """Run ``agy --version`` once per backend instance and refuse builds below the floor."""
        async with self._version_lock:
            if self._version is None:
                try:
                    returncode, lines = await self._driver.probe(
                        [_AGY, "--version"], environment, cwd=None, timeout_s=_VERSION_TIMEOUT_S)
                except OSError as exc:
                    raise _refusal(f"agy could not be started ({type(exc).__name__})") from exc
                match = _VERSION_LINE.fullmatch(lines[0]) if len(lines) == 1 else None
                if returncode != 0 or match is None:
                    raise _refusal("`agy --version` did not report a bare X.Y.Z version")
                version = (int(match[1]), int(match[2]), int(match[3]))
                if version < VERSION_FLOOR:
                    raise _refusal(f"agy {_version_text(version)} is older than the verified floor")
                self._version = version
            return self._version

    def _argv(self, run_path: Path, agent: str, request: AgentRequest, resumed: str | None) -> list[str]:
        argv = [_AGY, "--input-format", "stream-json", "--output-format", "stream-json"]
        argv += ["--model", self._model] if self._model else []
        argv += ["--effort", self.reasoning_effort] if self.reasoning_effort else []
        argv += ["--add-dir", str(run_path), "--agent", agent]
        if request.host_tools is not None:
            # The only permission rule added: this attempt's own server. Its URL and bearer
            # live in the per-run directory, never in argv, the prompt or the child environment.
            argv += ["--settings", MCP_PERMISSION_SETTINGS]
        elif request.schema is not None:
            argv += ["--json-schema", json.dumps(request.schema, separators=(",", ":"))]
        argv += ["--conversation", resumed] if resumed is not None else []
        # The hook still receives, and can deny, every call under this flag.
        return argv if request.read_only else [*argv, "--dangerously-skip-permissions"]

    async def execute(self, cwd: Path, request: AgentRequest) -> AsyncGenerator[AgentEvent]:
        """Yield agy events; the process is reaped before the attempt's host endpoint closes.

        Host tools are served from a fresh loopback MCP server registered only in the per-run
        directory, and the request's instructions become the custom agent's system prompt. The
        result is then the host-accepted submission, never prose or agy's own schema output.
        """
        _check_request(request)
        binding = request.host_tools
        if binding is not None and request.schema is not None:
            binding.configure_schema(request.schema)
        environment = self._environment()
        version = await self._checked_version(environment)
        continuation = request.continuation
        conversation = continuation.data.get("conversation_id") if continuation is not None and (
            continuation.backend == "antigravity" and request.persist_session) else None
        resumed = conversation if isinstance(conversation, str) and conversation else None
        async with AsyncExitStack() as attempt:
            host = None if binding is None else await attempt.enter_async_context(
                binding.attempt(partial(McpHostEndpoint, native_owner="Antigravity")))
            if host is not None:
                exempt_loopback_from_proxy(environment)
            if (lifecycle := current_lifecycle()) is not None:
                lifecycle.activate("antigravity")
            native_schema = request.schema is not None and host is None
            run = create_run_directory(cwd, read_only=request.read_only, instructions=request.instructions,
                                       mcp=None if host is None else McpServer(host.mcp_url, host.token),
                                       native_schema=native_schema)
            attempt.callback(run.remove)  # the bearer and policy leave the disk with the attempt
            yield RequestEvent(
                prompt=request.prompt, system_prompt=request.instructions, model_name=self._model,
                output_schema=request.schema, reasoning_effort=self.reasoning_effort, session_id=resumed,
                controls=RequestControls(
                    backend="antigravity", read_only=request.read_only,
                    persist_session=True,  # agy always stores the conversation in its home
                    resumed=resumed is not None, tool_count=len(run.tools), native_schema=native_schema,
                    host_tools=host is not None, isolation="run_directory"))
            yield self._version_diagnostic(version)
            codec = AgyCodec(SpawnSpec(
                self._argv(run.path, run.agent, request, resumed), environment, cwd,
                stdin=(json.dumps({"event": "user", "message": {"content": request.prompt}}) + "\n").encode()),
                agent=run.agent, host=host, model=self._model, native_schema=native_schema,
                persist_session=request.persist_session, idle_timeout_s=self._execution.stream_idle_timeout_s)
            async for event in self._driver.run(codec):
                yield event

    @staticmethod
    def _version_diagnostic(version: tuple[int, int, int]) -> DiagnosticEvent:
        newer = version > VERIFIED_VERSION
        return DiagnosticEvent(
            code="antigravity_cli_version",
            message=(f"agy {_version_text(version)} is newer than the newest verified build "
                     f"{_version_text(VERIFIED_VERSION)}; its headless contract is unverified." if newer
                     else f"agy {_version_text(version)} is a verified build."),
            metadata={"observed": _version_text(version), "verified": _version_text(VERIFIED_VERSION),
                      "newer_than_verified": newer})

    async def cancel(self) -> None:
        """Terminate and reap every active agy process."""
        await self._driver.cancel()
