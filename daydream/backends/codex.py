"""Codex CLI adapter: ``codex exec --experimental-json`` on the shared JSONL driver.

Success requires the latest public ``turn.completed``, stdout EOF and an independently
observed zero exit, delivered only after bounded cleanup. After completion the
terminal-drain allowance is fixed once; any later expiry is non-retryable, so a
possibly completed mutation is never replayed. Read-only turns at a worktree root run
in a disposable checkout; host tools are served from this attempt's loopback MCP
server, registered through additive ``-c`` overrides and the child environment only.

A disposable checkout is a standalone clone of HEAD, index, tracked and nonignored untracked files,
without a source remote, shared by concurrent invocations of one cwd; it is path hiding, not a
filesystem sandbox. Its child environment drops paths back to the source (``PWD`` and Git
redirects) and, on Darwin, prepends real git so a sandbox never runs the xcrun shim.
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
import re
import subprocess
import sys
import tempfile
from contextlib import AsyncExitStack, aclosing, asynccontextmanager
from dataclasses import dataclass
from functools import partial
from pathlib import Path
from typing import TYPE_CHECKING

import anyio

from daydream.backends import (
    AgentEvent,
    AgentRequest,
    BackendCapabilities,
    BackendExecutionInput,
    CodexSettings,
    InputTransport,
    RequestControls,
    RequestEvent,
)
from daydream.backends.codex_stream import CodexCodec, CodexError, CodexLifecycleError
from daydream.backends.driver import SpawnSpec, SubprocessJsonlDriver, selection_identity
from daydream.backends.host_endpoint import HOST_SERVER, McpHostEndpoint, exempt_loopback_from_proxy
from daydream.backends.lifecycle import current_lifecycle
from daydream.backends.wire import private_file
from daydream.config import DEFAULT_CODEX_MODEL
from daydream.git.models import GitError
from daydream.git.repo import GitRepo
from daydream.git.worktree_state import writable_copy
from daydream.prompts import grounding

if TYPE_CHECKING:
    from collections.abc import AsyncGenerator, AsyncIterator, Mapping

__all__ = ["CodexBackend", "CodexError", "CodexLifecycleError"]
# The child reads this attempt's callback secret from its environment, never from argv or a prompt.
_HOST_TOKEN_ENV = "DAYDREAM_HOST_TOOLS_TOKEN"
_logger = logging.getLogger(__name__)
# Variables that would give an isolated child a handle on the caller's repository.
_SOURCE_HANDLES = ("PWD", "OLDPWD", "GIT_DIR", "GIT_WORK_TREE", "GIT_INDEX_FILE", "GIT_OBJECT_DIRECTORY",
                   "GIT_COMMON_DIR", "GIT_ALTERNATE_OBJECT_DIRECTORIES", "GIT_CEILING_DIRECTORIES", "GIT_PREFIX")
# A hung xcrun must fail open, never wedge the process.
_XCRUN_TIMEOUT_S = 5


def _real_git_dir(environment: Mapping[str, str]) -> str | None:
    """One bounded ``xcrun --find git`` probe; any failure leaves PATH unchanged."""
    try:
        proc = subprocess.run(["xcrun", "--find", "git"], capture_output=True, text=True, check=False,
                              timeout=_XCRUN_TIMEOUT_S, env=dict(environment))
    except (OSError, subprocess.SubprocessError) as exc:
        _logger.warning("could not resolve real git via 'xcrun --find git' (%s); leaving child PATH unchanged", exc)
        return None
    git_path = proc.stdout.strip()
    if proc.returncode != 0 or not git_path or not Path(git_path).is_file() or not os.access(git_path, os.X_OK):
        _logger.warning("could not resolve real git via 'xcrun --find git' (exit %s, target %r); leaving child "
                        "PATH unchanged", proc.returncode, git_path)
        return None
    return str(Path(git_path).parent)


def isolated_child_environment(environment: Mapping[str, str]) -> dict[str, str]:
    """A child environment for a checkout, without handles back to the source repository."""
    child = {name: value for name, value in environment.items() if name not in _SOURCE_HANDLES}
    if sys.platform == "darwin" and "PATH" in child and (real_git := _real_git_dir(child)):
        child["PATH"] = real_git + os.pathsep + child["PATH"]
    return child


def rebind_source_paths(text: str, source: Path, checkout: Path) -> str:
    """Replace every spelling of *source* at a path boundary, keeping the search helper's command.

    The helper's interpreter may live in an ignored environment under the source, which the checkout lacks.
    """
    helper = grounding.DAYDREAM_SEARCH_COMMAND
    parts = text.split(helper)
    for candidate in {str(source), str(source.resolve())}:
        pattern = re.escape(candidate).replace("/", "/+") + r"(?![\w.-])"
        parts = [re.sub(pattern, str(checkout), part) for part in parts]
    return helper.join(parts)


@dataclass
class _Checkout:
    path: Path
    temp_dir: tempfile.TemporaryDirectory[str]
    refs: int = 0


class DisposableCheckouts:
    """Reference-count one checkout per concurrent cwd; the last holder deletes it, so later calls rebuild."""

    def __init__(self, prefix: str) -> None:
        self._prefix = prefix
        self._lock = asyncio.Lock()
        self._checkouts: dict[Path, _Checkout] = {}

    @asynccontextmanager
    async def hold(self, cwd: Path) -> AsyncIterator[Path]:
        """The shared checkout of the worktree root *cwd*; raises GitError, OSError or shutil.Error."""
        async with self._lock:
            checkout = self._checkouts.get(cwd)
            if checkout is None:
                temp_dir = tempfile.TemporaryDirectory(prefix=self._prefix)
                try:
                    snapshot = await asyncio.to_thread(writable_copy, cwd, Path(temp_dir.name) / "repo",
                                                       include_untracked=True)
                except BaseException:
                    temp_dir.cleanup()
                    raise
                checkout = self._checkouts[cwd] = _Checkout(snapshot.repo, temp_dir)
            checkout.refs += 1
        try:
            yield checkout.path
        finally:
            with anyio.CancelScope(shield=True):
                async with self._lock:
                    checkout.refs -= 1
                    if checkout.refs <= 0:
                        self._checkouts.pop(cwd, None)
                        checkout.temp_dir.cleanup()


class CodexBackend:
    """Run ``codex exec`` per invocation and translate its public JSONL stream."""

    # Read-only turns run in a disposable checkout that cannot read host artifact paths.
    input_transport = InputTransport.INLINE_WHEN_READ_ONLY

    def __init__(self, model: str | None, *, reasoning_effort: str | None = None,
                 execution_input: BackendExecutionInput) -> None:
        self.model, self.reasoning_effort = model or DEFAULT_CODEX_MODEL, reasoning_effort
        self._execution, settings = execution_input, execution_input.settings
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
            schema = None if host is not None or request.schema is None else private_file(
                stack, json.dumps(request.schema, separators=(",", ":")) + "\n", prefix="daydream-schema-",
                suffix=".json")
            request_event, spec = await self._prepare(cwd, checkout, request, host, schema)
            yield request_event
            # A disposable checkout is deleted and an ephemeral thread never stored: neither can resume.
            codec = CodexCodec(spec, self._settings, idle_s=self._execution.stream_idle_timeout_s,
                                host=host, resumable=request.persist_session and checkout is None)
            # The process is reaped before its endpoint's transport is released.
            stream = await stack.enter_async_context(aclosing(self._driver.run(codec)))
            async for event in stream:
                yield event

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

    async def _prepare(self, cwd: Path, checkout: Path | None, request: AgentRequest, host: McpHostEndpoint | None,
                       schema: Path | None) -> tuple[RequestEvent, SpawnSpec]:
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
                *(["--output-schema", str(schema)] if schema else [])]
        if host is not None:
            argv += _host_overrides(host, instructions)
            environment[_HOST_TOKEN_ENV] = host.token
            exempt_loopback_from_proxy(environment)  # a proxy must never see the callback or its secret
        argv += ["resume", resumed] if resumed is not None else []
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
