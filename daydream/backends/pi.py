"""Translate ``pi --mode json`` (@earendil-works/pi-coding-agent) into AgentEvent on the shared driver.

Ordinary calls respect Pi's project/global defaultModel, else DEFAULT_PI_MODEL with the nous provider;
explicit model, PI_PROVIDER, PI_API_KEY and PI_THINKING override. Provider endpoints and credentials
belong to Pi's registry and auth files. Bound reviews let Pi resolve native defaults in the original
configuration context while its stock tools read the captured source. The packaged ``pi_extension.ts``
serves structured output, host tools, captured-source reads and wire diagnostics; the host stays the authority.
"""

from __future__ import annotations

import hashlib
import json
import logging
import math
import os
import shutil
import uuid
from contextlib import AsyncExitStack
from dataclasses import dataclass
from functools import partial
from importlib.resources import as_file, files
from pathlib import Path
from typing import TYPE_CHECKING, Annotated

from pydantic import JsonValue, StringConstraints, TypeAdapter, ValidationError

from daydream import clock
from daydream.backends import (
    AgentEvent,
    AgentRequest,
    BackendCapabilities,
    BackendExecutionInput,
    HostToolOutput,
    InputTransport,
    JsonOutput,
    PiSettings,
    RequestControls,
)
from daydream.backends._pi_codec import PiError, PiPlan, PiStream
from daydream.backends.driver import (
    Soft,
    SpawnSpec,
    StagedRequestEvent,
    SubprocessJsonlDriver,
    Wire,
    current_lifecycle,
    private_file,
    selection_identity,
)
from daydream.backends.host_endpoint import McpHostEndpoint
from daydream.backends.pi_hosted import (
    UnsupportedHostedPolicy,
    check_hosted_request,
    check_hosted_resources,
    hosted_agent_dir,
)
from daydream.config import DEFAULT_PI_MODEL
from daydream.host_tool_state import PI_VERSION
from daydream.host_tools import UnsubmittedTurn
from daydream.prompts.grounding import READ_ONLY_PI_SEARCH_GUIDANCE
from daydream.redaction import is_credential_field

if TYPE_CHECKING:
    from collections.abc import AsyncGenerator

__all__ = ["PiBackend", "PiError", "configured_pi_model"]
logger = logging.getLogger(__name__)
_READ_ONLY_TOOLS = ("read", "find", "ls", "grep")
_DEFAULT_PROVIDER = "nous"
_HOSTED_FLAGS = ("--no-approve", "--no-mcp", "--no-prompt-templates", "--no-themes")
_API_KEY_ENV = {"openrouter": "OPENROUTER_API_KEY", "zai": "ZAI_API_KEY", "nous": "NOUS_API_KEY"}
_AUTH = TypeAdapter(dict[str, Soft[dict[object, JsonValue]]])
_VERSION_PROBE_TIMEOUT_S = 60.0  # for each command: a fresh sandbox reads both binaries from a cold disk
_VERSION_CACHE: dict[tuple[str, str, int, int, int, int, str], str] = {}
_PREAMBLE = """\
You are an efficient coding agent.
Each call must resolve a specific unanswered question; every allowance is a ceiling, not a target.
Host tool results report live remaining capacity when host tools are active.

WORK STRATEGY:
- Use supplied exact file paths and diff context directly; locate unknown code with targeted grep/find/ls.
- Batch related reads, start from the diff, and reuse what is already in your context.
- Answer directly when the context already answers the question; stop exploring once you know enough.

GIT CONTEXT:
Read-only Pi has no Git execution tool. Captured before-side context for deleted or renamed files is
supplied as an ordinary file when available; never infer missing old-source contents.

Be concise: report findings and conclusions, not each exploration step."""
_REVIEW_SCOPE = (
    "\nKeep searches repository-scoped to the working directory and assigned files or their directly relevant "
    "dependencies. Use explicitly supplied review artifacts at their exact paths. Once a candidate is resolved, "
    "do not reopen it without new contradictory evidence; then emit the requested result immediately. An empty "
    "findings result is valid.")


class _NativeSettings(Wire):
    defaultModel: Soft[Annotated[str, StringConstraints(strip_whitespace=True, min_length=1)]] = None


def configured_pi_model(cwd: Path, agent_dir: Path | None) -> str | None:
    """Pi's own configured default model for *cwd*, if any, with project-over-global precedence."""
    model = None
    for path in [*([] if agent_dir is None else [agent_dir / "settings.json"]), cwd / ".pi" / "settings.json"]:
        try:
            model = _NativeSettings.model_validate_json(path.read_bytes()).defaultModel or model
        except (OSError, ValidationError):
            continue
    return model


def _auth_literals(agent_dir: Path, endpoint: McpHostEndpoint | None) -> frozenset[str]:
    """Pi's native credentials, harvested per invocation, plus each JSON-escaped spelling a JSONL line can add."""
    try:
        auth = _AUTH.validate_json((agent_dir / "auth.json").read_bytes())
    except (OSError, ValidationError):
        auth = {}
    secrets = {value for entry in auth.values() if entry for key, value in entry.items()
               if isinstance(value, str) and value.strip() and is_credential_field(key, entry)}
    if endpoint is not None:
        secrets.update((endpoint.token, endpoint.url))
    literals = set(secrets)
    for _ in range(3):
        secrets = {json.dumps(secret)[1:-1] for secret in secrets}
        literals |= secrets
    return frozenset(literals)


def _texts(request: AgentRequest, *, native: bool) -> tuple[str, str]:
    """Static appended system prompt (cache-stable across dispatches) and user prompt with call allocation."""
    system = _PREAMBLE
    if request.instructions:
        # Place static scope ahead of request.instructions so any trailing host-token line stays last.
        system += _REVIEW_SCOPE + "\n\nBOUNDED REPOSITORY REVIEW:\n" + request.instructions
    prompt = request.prompt
    if request.tool_call_budget is not None and not request.instructions:
        prompt += (f"\n\nAttempt tool-call allocation: {request.tool_call_budget} calls. Each call counts, including "
                   "failed calls, parallel batch members and structured submissions. Reserve one call for "
                   "structured_output when native submission is required.")
    if native:
        return system, f"{prompt}\n\nSubmit the final result using structured_output alone as your final action."
    if request.schema is None:
        return system, prompt
    return system, (f"{prompt}\n\nRespond with ONLY a single valid JSON object matching this JSON schema. Do "
                    "not include any prose, explanations, or markdown fences outside the JSON.\n"
                    + json.dumps(request.schema))


def _session(request: AgentRequest) -> tuple[str | None, str | None]:
    """The resumed native session, if any, and the session this invocation uses (None: no session)."""
    if not request.persist_session:
        return None, None
    token = request.continuation
    stored = token.data.get("session_id") if token is not None and token.backend == "pi" else None
    resume = stored if isinstance(stored, str) else None
    return resume, resume or str(uuid.uuid4())


def _digest(path: Path) -> str | None:
    try:
        return hashlib.sha256(path.read_bytes()).hexdigest()
    except FileNotFoundError:
        return None


def _version_cache_key(command: str, env: dict[str, str]) -> tuple[str, str, int, int, int, int, str] | None:
    """Stat-keyed identity of *command* on *env*'s PATH, or None when unresolvable."""
    path_env = env.get("PATH", "")
    found = shutil.which(command, path=path_env)
    if found is None or not Path(found).is_absolute():
        return None
    try:
        resolved = Path(found).resolve(strict=True)
        info = resolved.stat()
    except OSError:
        return None
    return (command, str(resolved), info.st_dev, info.st_ino, info.st_mtime_ns, info.st_size, path_env)


@dataclass(frozen=True)
class _ReviewContext:
    source: Path
    agent_dir: Path
    provider: str | None
    thinking: str | None
    inputs: tuple[tuple[Path, str | None], ...]


def _tool_paths(cwd: Path, context: _ReviewContext | None, *files: str) -> tuple[str, ...]:
    """Private launch paths that can recur inside dynamic tool descriptions and schemas."""
    if context is None:
        return files
    roots = (cwd.absolute(), cwd.resolve(), context.source, context.agent_dir)
    return (*files, *(str(root) for root in roots if root.name))


class PiBackend:
    """Run Pi invocations on the shared JSONL driver."""

    input_transport = InputTransport.DIFF_REFERENCE  # host-resident: reads its durable diff by path

    def __init__(self, model: str | None = None, *, cwd: Path | None = None, reasoning_effort: str | None = None,
                 execution_input: BackendExecutionInput | None = None) -> None:
        """Resolve the model before recording; explicit reasoning_effort overrides PI_THINKING."""
        self._execution = execution_input or BackendExecutionInput.from_environment(os.environ, backend="pi")
        settings = self._execution.settings
        self._settings = settings if isinstance(settings, PiSettings) else PiSettings()
        self._model_override, self.reasoning_effort = model, reasoning_effort
        self._configured = configured_pi_model(cwd, self._settings.agent_dir) if model is None and cwd else None
        self.model = model or self._configured or DEFAULT_PI_MODEL
        self._context: _ReviewContext | None = None
        self._driver = SubprocessJsonlDriver("pi")
        self.capabilities = BackendCapabilities(
            host_tools=True, review_instructions=True, search_guidance=READ_ONLY_PI_SEARCH_GUIDANCE,
            captured_source_reads=True, concise_fix_prompts=True,  # DeepSeek fix prompts run verbose
            fanout_concurrency=self._execution.fanout_concurrency, retry=self._execution.retry_policy)

    def bind_review_context(self, original_source: Path) -> dict[str, object]:
        """Bind native configuration context without resolving its model selection.

        Pi starts in the original project; stock tools and context files bind to the captured
        source. Configuration drift requires a new run; authentication stays live.
        """
        if self._context is None:
            environment, settings = self._execution.child_environment(), self._settings
            source = original_source.resolve(strict=True)
            agent_dir = settings.agent_dir or Path(environment.get("HOME", str(Path.home()))) / ".pi/agent"
            if settings.hosted_read_only:  # native settings/resource discovery never sees the reviewed project
                agent_dir = source = hosted_agent_dir(settings, environment, self._model_override, source)
                inputs = [agent_dir / name for name in ("settings.json", "models.json")]
            else:
                agent_dir = source / agent_dir  # an absolute agent directory stays itself
                inputs = [source / ".pi/settings.json",
                          *(agent_dir / name for name in ("settings.json", "models.json", "trust.json"))]
            self._context = _ReviewContext(source, agent_dir, settings.provider,
                                           self.reasoning_effort or settings.thinking,
                                           tuple((path, _digest(path)) for path in inputs))
            self.model = self._model_override or "pi-native"
        self._check_context()
        return selection_identity(*((str(path), digest) for path, digest in self._context.inputs))

    def _check_context(self) -> None:
        context, hosted = self._context, self._settings.hosted_read_only
        if context is not None and hosted:
            check_hosted_resources(context.agent_dir)
        if context is not None and any(_digest(path) != digest for path, digest in context.inputs):
            if hosted:
                raise UnsupportedHostedPolicy("Hosted Pi operator configuration changed after review binding")
            raise PiError("Pi configuration changed after review binding; start a new run", category="AUTH_CONFIG")

    async def validate_hosted_policy(self) -> None:
        """Verify the installed supported native baseline before review work begins."""
        if not self._settings.hosted_read_only or self._context is None:
            raise UnsupportedHostedPolicy("Hosted Pi preflight requires an operator-bound review context")
        self._check_context()
        await self._require_versions(math.inf, self._context.source)

    async def _require_versions(self, deadline: float, cwd: Path) -> None:
        """Pin the fail-closed extension loader (and Node, when hosted) before host authority is used."""
        hosted, env = self._settings.hosted_read_only, self._execution.child_environment()
        for command, expected in [*([("node", "v24.18.1")] if hosted else []), ("pi", PI_VERSION)]:
            observed = await self._mismatch(command, expected, env, cwd, deadline)
            message = f"`{command} --version` reported {observed}; expected {expected}"
            if observed is not None and hosted:
                raise UnsupportedHostedPolicy(
                    f"Hosted read-only policy requires official Pi {PI_VERSION} / Node 24.18.1; {message}")
            if observed is not None:
                raise PiError(f"Native host tools require Pi {PI_VERSION}; {message}", category="HOST_TOOLS")

    async def _mismatch(self, command: str, expected: str, env: dict[str, str], cwd: Path,
                        deadline: float) -> str | None:
        """What ``command --version`` reported, unless exactly *expected*; no answer in time is a ``TIMEOUT``."""
        key = _version_cache_key(command, env)
        if key is not None and (cached := _VERSION_CACHE.get(key)) is not None:
            return None if cached == expected else repr(cached[:64])
        timeout = max(0.0, min(_VERSION_PROBE_TIMEOUT_S, deadline - clock.monotonic()))
        try:
            code, lines = await self._driver.probe([command, "--version"], env, cwd=cwd, timeout_s=timeout)
        except (OSError, ValueError) as exc:
            return f"failed to start ({type(exc).__name__})"
        if code is None:
            raise PiError(f"`{command} --version` did not answer in time", category="TIMEOUT", retryable=False)
        if code == 0 and lines == [expected]:
            if key is not None:
                _VERSION_CACHE[key] = expected
            return None
        return f"exit {code}" if code else repr(" ".join(lines)[:64])

    def _selection(self, cwd: Path) -> tuple[list[str], str | None, str | None]:
        """Model/provider/thinking argv and the selected provider and thinking level."""
        context = self._context
        provider, thinking = (context.provider, context.thinking) if context else self._native_selection(cwd)
        explicit = self._model_override or (context is None and not self._configured)
        return [*(["--model", self.model] if explicit else []), *(["--provider", provider] if provider else []),
                *(["--thinking", thinking] if thinking else [])], provider, thinking

    def _native_selection(self, cwd: Path) -> tuple[str | None, str | None]:
        """Re-read Pi's configured model at execution; the default model brings the default provider."""
        if self._model_override is None:
            self._configured = configured_pi_model(cwd, self._settings.agent_dir)
            self.model = self._configured or DEFAULT_PI_MODEL
        provider = self._settings.provider or (None if self._configured else _DEFAULT_PROVIDER)
        return provider, self.reasoning_effort or self._settings.thinking

    def _environment(self, provider: str | None) -> dict[str, str]:
        env = self._execution.child_environment()
        env.pop("DAYDREAM_PI_PACKET", None)
        api_key = env.pop("PI_API_KEY", None)
        if self._context is not None:
            env["PI_CODING_AGENT_DIR"] = str(self._context.agent_dir)
            provider = provider or _DEFAULT_PROVIDER
        name = _API_KEY_ENV.get((provider or "").casefold())
        if api_key and name is None:
            logger.warning("PI_API_KEY could not be mapped to a native credential environment variable for provider "
                           "%r and is being ignored. Set the provider's native credential variable directly.", provider)
        elif api_key and name is not None:
            env[name] = api_key
        return env

    def _packet(self, cwd: Path, request: AgentRequest, endpoint: McpHostEndpoint | None,
                provider: str | None) -> dict[str, object]:
        """The extension's private packet: served schemas, host transport and source/hosted policy."""
        packet: dict[str, object] = {}
        if endpoint is not None:
            schemas, allowed = endpoint.schemas(), endpoint.binding.allowed_tools
            parallel = sorted(name for name, tool in endpoint.binding.host_tools.items() if not tool.mutating)
            packet.update(schemas=schemas, descriptions={name: endpoint.description(name) for name in schemas},
                          host={"url": endpoint.url, "authorization": "Bearer " + endpoint.token},
                          parallel_tools=parallel,
                          **({} if allowed is None else {"allowed_tools": sorted(allowed)}))
        elif isinstance(request.output, JsonOutput) and request.output.validate and request.schema is not None:
            packet.update(schemas={"structured_output": request.schema}, descriptions={
                "structured_output": "Submit the final result. Call this tool alone as your final action."})
        if self._context is not None:
            packet["source_root"] = str(cwd)
        if self._settings.hosted_read_only:
            packet.update(hosted_read_only=True, hosted_model={"provider": provider, "id": self.model})
        return packet

    def _scope(self, request: AgentRequest, tools: list[str], session: str | None, *, native: bool) -> list[str]:
        """Tool, session, skill and extension switches."""
        read_only = request.read_only
        return [*(["--tools", ",".join(tools)] if read_only else []),
                *(["--session-id", session] if session else ["--no-session"]), "--no-skills",
                *(["--no-extensions"] if read_only and (native or self._context) else [])]

    def _stream(self, cwd: Path, request: AgentRequest, endpoint: McpHostEndpoint | None,
                stack: AsyncExitStack) -> PiStream:
        context, hosted = self._context, self._settings.hosted_read_only
        native = isinstance(request.output, HostToolOutput) or (
            isinstance(request.output, JsonOutput) and request.output.validate)
        selection, provider, thinking = self._selection(cwd)
        system, prompt = _texts(request, native=native)
        tools = [*_READ_ONLY_TOOLS, *sorted(request.host_tools.host_tools if request.host_tools else ()),
                 *(["structured_output"] if native else [])]
        resume, session = _session(request)
        env = self._environment(provider)
        private = partial(private_file, stack, prefix="daydream-pi-", suffix=".txt")
        env["DAYDREAM_PI_PACKET"] = str(private(json.dumps(self._packet(cwd, request, endpoint, provider),
                                                           ensure_ascii=False)))
        extension = stack.enter_context(as_file(files("daydream.backends").joinpath("pi_extension.ts")))
        system_path, prompt_path = str(private(system)), str(private(prompt))
        argv = ["pi", "--mode", "json", *(_HOSTED_FLAGS if hosted else []), *selection,
                *(["--no-context-files"] if context else []), "--append-system-prompt", system_path,
                *self._scope(request, tools, session, native=native), "--extension", str(extension),
                f"@{prompt_path}"]
        controls = RequestControls("pi", read_only=request.read_only, persist_session=request.persist_session,
                                   resumed=resume is not None, tool_count=len(tools) if request.read_only else None,
                                   native_schema=None if request.schema is None else native,
                                   host_tools=request.host_tools is not None)
        event = StagedRequestEvent(
            prompt=prompt, controls=controls, system_prompt=system,
            private_tool_paths=_tool_paths(cwd, context, env["DAYDREAM_PI_PACKET"], system_path, prompt_path),
            model_name=self._model_override if context else self.model, provider_name=provider,
            session_id=session, reasoning_effort=thinking, output_schema=request.schema)
        process_cwd = context.source if context is not None else cwd
        agent_dir = env.get("PI_CODING_AGENT_DIR") or str(self._settings.agent_dir or Path.home() / ".pi/agent")
        literals = _auth_literals(process_cwd / agent_dir, endpoint)
        plan = PiPlan(SpawnSpec(argv, env, process_cwd, merge_stderr=True), event, literals, native, hosted,
                      (self._settings.response_idle_timeout_s, self._execution.stream_idle_timeout_s))
        return PiStream(plan, request, endpoint)

    async def execute(self, cwd: Path, request: AgentRequest) -> AsyncGenerator[AgentEvent]:
        """Yield Pi events; a turn error Pi does not resend raises PiError.

        Stdout silence raises StreamStalledError, but BudgetExhausted at the deadline and the turn's PiError while
        a failed turn awaits Pi's ruling."""
        lifecycle, binding = current_lifecycle(), request.host_tools
        if lifecycle is not None:
            lifecycle.activate("pi")
        if self._settings.hosted_read_only:
            check_hosted_request(request, bound=self._context is not None)
        self._check_context()
        async with AsyncExitStack() as stack:
            endpoint = None
            if binding is not None:
                assert isinstance(request.output, HostToolOutput)
                binding.configure_schema(request.output.schema)
                endpoint = await stack.enter_async_context(
                    binding.attempt(lambda b: McpHostEndpoint(b, native_owner="Pi")))
                await self._require_versions(binding.deadline, self._context.source if self._context else cwd)
            stream = self._stream(cwd, request, endpoint, stack)
            if binding is not None:
                binding.prompt_bytes = len(f"{stream.event.system_prompt}{stream.event.prompt}".encode())
            yield stream.event
            self._check_context()
            async for event in self._driver.run(stream):
                yield event
        if binding is not None and not binding.cleanup_complete:
            raise PiError("Native host endpoint cleanup did not complete", category="STREAM_TRUNCATION", retryable=True)
        if binding is not None and not binding.accepted:
            # A settled turn that neither submitted nor failed: one fresh retry, then missing_output.
            raise UnsubmittedTurn("Pi completed its turn without an accepted structured_output submission")

    async def cancel(self) -> None:
        """Terminate and reap every active Pi process."""
        await self._driver.cancel()
