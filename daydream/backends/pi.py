"""Translate ``pi --mode json`` (@earendil-works/pi-coding-agent) into AgentEvent on the shared driver.

Ordinary calls respect Pi's project/global defaultModel; without one, DEFAULT_PI_MODEL with
the nous provider. Explicit model, PI_PROVIDER, PI_API_KEY and PI_THINKING remain overrides.
Provider endpoints and credentials belong to Pi's registry and auth files; Daydream never
writes a models.json override. Bound reviews let Pi resolve native defaults in the original
configuration context while its stock read/search tools read the captured source. One
packaged extension (``pi_extension.ts``) serves structured output, host tools, captured-source
reads and response diagnostics; the host stays the authority for admission and acceptance.
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import tempfile
import uuid
from contextlib import AsyncExitStack
from dataclasses import dataclass
from importlib.resources import as_file, files
from pathlib import Path
from typing import TYPE_CHECKING, Any

from daydream import clock, host_tools as host_policy, hosted_review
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
    RequestEvent,
)
from daydream.backends._pi_codec import PiError, PiPlan, PiStream
from daydream.backends.driver import (
    SubprocessJsonlDriver,
)
from daydream.backends.host_endpoint import McpHostEndpoint
from daydream.backends.lifecycle import current_lifecycle
from daydream.config import DEFAULT_PI_MODEL
from daydream.host_tools import HostToolBinding, UnsubmittedTurn
from daydream.hosted_review import UnsupportedHostedPolicy
from daydream.prompts.grounding import READ_ONLY_PI_SEARCH_GUIDANCE
from daydream.redaction import is_credential_field

if TYPE_CHECKING:
    from collections.abc import AsyncGenerator

__all__ = ["PiBackend", "PiError", "configured_pi_model", "native_auth_literals", "render_pi_preamble"]
logger = logging.getLogger(__name__)
_READ_ONLY_TOOLS = ("read", "find", "ls", "grep")
_DEFAULT_PROVIDER = "nous"
_API_KEY_ENV = {"openrouter": "OPENROUTER_API_KEY", "zai": "ZAI_API_KEY", "nous": "NOUS_API_KEY"}
_SUBMIT_DESCRIPTION = "Submit the final result. Call this tool alone as your final action."
_RESPONSE_HEADERS = ("x-request-id", "request-id", "x-amzn-requestid", "x-amz-request-id", "cf-ray",
                     "retry-after", "retry-after-ms")
_MAX_PAYLOAD_BYTES = 128 * 1024
_PREAMBLE = """\
You are an efficient coding agent.
{allowance}
Each call must resolve a specific unanswered question; the allowance is a ceiling, not a target.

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


def native_pi_settings(cwd: Path, *, agent_dir: Path | None) -> dict[str, str]:
    """Project only nonsecret model defaults with Pi's project-over-global precedence."""
    result: dict[str, str] = {}
    for path in [*([] if agent_dir is None else [agent_dir / "settings.json"]), cwd / ".pi" / "settings.json"]:
        try:
            settings = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        for key in ("defaultModel", "defaultProvider", "defaultThinkingLevel"):
            value = settings.get(key) if isinstance(settings, dict) else None
            if isinstance(value, str) and value.strip():
                result[key] = value.strip()
    return result


def configured_pi_model(cwd: Path, agent_dir: Path | None) -> str | None:
    """Pi's own configured default model for *cwd*, if any."""
    return native_pi_settings(cwd, agent_dir=agent_dir).get("defaultModel")


def native_auth_literals(agent_dir: Path) -> frozenset[str]:
    """Pi's native credentials and their JSON-escaped spellings, scrubbed from every stdout line.

    Pi refreshes auth.json itself, so each invocation harvests it again.
    """
    try:
        auth = json.loads((agent_dir / "auth.json").read_text(encoding="utf-8"))
    except (OSError, UnicodeError, ValueError):
        return frozenset()
    entries = [entry for entry in auth.values() if isinstance(entry, dict)] if isinstance(auth, dict) else []
    secrets = [value for entry in entries for key, value in entry.items()
               if isinstance(value, str) and value.strip() and is_credential_field(key, entry)]
    literals: set[str] = set()
    for _ in range(4):  # raw, then each JSON string nesting a JSONL line can add
        literals.update(secrets)
        secrets = [json.dumps(secret)[1:-1] for secret in secrets]
    return frozenset(literals)


def render_pi_preamble(wall_budget_s: float | None, tool_call_budget: int | None) -> str:
    """The preamble stating the invocation's actual allowances; an uncapped turn is never called strict."""
    wall = "unbounded" if wall_budget_s is None else f"{float(wall_budget_s):g} seconds"
    calls = ("tool-call allocation is uncapped. Every call must earn the time it spends." if tool_call_budget is None
             else f"tool-call allocation is {int(tool_call_budget)} calls. Each call counts, including failed calls, "
             "parallel batch members and structured submissions. Reserve one call for structured_output when "
             "native submission is required.")
    return _PREAMBLE.format(allowance=f"Attempt dispatch-time snapshot: effective wall allowance is {wall}; {calls}")


def _schema_instruction(prompt: str, schema: dict[str, Any]) -> str:
    """Prose serialization text, unless a host stage contract already states this exact schema."""
    start = prompt.find("Host review stage:\n")
    if start >= 0:
        try:
            stage, _ = json.JSONDecoder().raw_decode(prompt[start + len("Host review stage:\n"):].lstrip())
            if isinstance(stage, dict) and (stage.get("response_contract") or {}).get("schema") == schema:
                return ""
        except (ValueError, TypeError, AttributeError):
            pass
    return ("\n\nRespond with ONLY a single valid JSON object matching this JSON schema. Do not include any prose, "
            "explanations, or markdown fences outside the JSON.\n" + json.dumps(schema))


def _digest(path: Path) -> str | None:
    try:
        return hashlib.sha256(path.read_bytes()).hexdigest()
    except FileNotFoundError:
        return None


@dataclass(frozen=True)
class _ReviewContext:
    source: Path
    agent_dir: Path
    provider: str | None
    thinking: str | None
    inputs: tuple[tuple[Path, str | None], ...]

    def identity(self) -> dict[str, object]:
        encoded = json.dumps([(str(path), digest) for path, digest in self.inputs]).encode()
        return {"configuration_identity": hashlib.sha256(encoded).hexdigest()}


def _native_output(request: AgentRequest) -> bool:
    """Whether the result is a native structured_output submission rather than prose."""
    output = request.output
    return isinstance(output, HostToolOutput) or (isinstance(output, JsonOutput) and output.validate)


def _texts(request: AgentRequest, *, native: bool) -> tuple[str, str]:
    """The appended system prompt and the user prompt."""
    wall = None if request.deadline is None else max(0.0, request.deadline - clock.monotonic())
    system = render_pi_preamble(wall, request.tool_call_budget)
    if request.instructions:
        system += "\n\nBOUNDED REPOSITORY REVIEW:\n" + request.instructions + _REVIEW_SCOPE
    prompt = request.prompt
    if native:
        prompt += "\n\nSubmit the final result using structured_output alone as your final action."
    elif request.schema is not None:
        prompt += _schema_instruction(prompt, request.schema)
    return system, prompt


def _session(request: AgentRequest) -> tuple[str | None, str | None]:
    """The resumed native session, if any, and the session this invocation uses (None: no session)."""
    if not request.persist_session:
        return None, None
    token = request.continuation
    resume = token.data.get("session_id") if token is not None and token.backend == "pi" else None
    return resume, resume or str(uuid.uuid4())


def _write_private(stack: AsyncExitStack, text: str) -> Path:
    """A closed private UTF-8 file removed with the invocation."""
    with tempfile.NamedTemporaryFile("w", encoding="utf-8", prefix="daydream-pi-", suffix=".txt",
                                     delete=False) as handle:
        handle.write(text)
    path = Path(handle.name).absolute()
    stack.callback(path.unlink, missing_ok=True)
    return path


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

        Pi starts in the original project; stock tools and context files bind to the
        captured source. Configuration drift requires a new run; authentication stays live.
        """
        if self._context is not None:
            self._check_context()
            return self._context.identity()
        environment, settings = self._execution.child_environment(), self._settings
        source = original_source.resolve(strict=True)
        agent_dir = settings.agent_dir or Path(environment.get("HOME", str(Path.home()))) / ".pi/agent"
        thinking = self.reasoning_effort or settings.thinking
        if settings.hosted_read_only:
            # Native settings/resource discovery never sees the reviewed project.
            agent_dir = source = hosted_review.hosted_agent_dir(settings, environment, self._model_override, source)
            inputs = tuple(agent_dir / name for name in ("settings.json", "models.json"))
        else:
            agent_dir = agent_dir if agent_dir.is_absolute() else source / agent_dir
            inputs = (source / ".pi/settings.json", *(agent_dir / name
                                                       for name in ("settings.json", "models.json", "trust.json")))
        self._context = _ReviewContext(source, agent_dir, settings.provider, thinking,
                                       tuple((path, _digest(path)) for path in inputs))
        self.model = self._model_override or "pi-native"
        return self._context.identity()

    def _check_context(self) -> None:
        context = self._context
        if context is None:
            return
        if self._settings.hosted_read_only:
            hosted_review.check_hosted_resources(context.agent_dir)
        if any(_digest(path) != digest for path, digest in context.inputs):
            if self._settings.hosted_read_only:
                raise UnsupportedHostedPolicy("Hosted Pi operator configuration changed after review binding")
            raise PiError("Pi configuration changed after review binding; start a new run", category="AUTH_CONFIG")

    async def validate_hosted_policy(self) -> None:
        """Verify the installed supported native baseline before review work begins."""
        if not self._settings.hosted_read_only or self._context is None:
            raise UnsupportedHostedPolicy("Hosted Pi preflight requires an operator-bound review context")
        self._check_context()
        await self._require_versions(self._context.source, self._execution.child_environment(),
                                     clock.monotonic() + host_policy.SETUP_TIMEOUT_S)

    async def _require_versions(self, cwd: Path, env: dict[str, str], deadline: float) -> None:
        """Pin the fail-closed extension loader (and Node, when hosted) before host authority is used."""
        hosted = self._settings.hosted_read_only
        for command, expected in [*([("node", "v24.18.1")] if hosted else []), ("pi", "1.6.0")]:
            timeout = max(0.0, min(host_policy.SETUP_TIMEOUT_S, deadline - clock.monotonic()))
            try:
                code, lines = await self._driver.probe([command, "--version"], env, cwd=cwd, timeout_s=timeout)
            except (OSError, ValueError) as exc:
                code, lines = -1, [f"failed ({type(exc).__name__})"]
            if code == 0 and lines == [expected]:
                continue
            observed = "timed out" if code is None else f"exit {code}" if code else repr(" ".join(lines)[:64])
            message = f"`{command} --version` reported {observed}; expected {expected}"
            if hosted:
                raise UnsupportedHostedPolicy(
                    f"Hosted read-only policy requires official Pi 1.6.0 / Node 24.18.1; {message}")
            raise PiError(f"Native host tools require Pi 1.6.0; {message}", category="HOST_TOOLS")

    def _selection(self, cwd: Path) -> tuple[list[str], str | None, str | None]:
        """Model/provider/thinking argv and the selected provider and thinking level."""
        context, settings = self._context, self._settings
        if context is not None:
            provider, thinking = context.provider, context.thinking
        else:
            provider = settings.provider or (None if self._configured else _DEFAULT_PROVIDER)
            thinking = self.reasoning_effort or settings.thinking
            if self._model_override is None:
                self._configured = configured_pi_model(cwd, settings.agent_dir)
                self.model = self._configured or DEFAULT_PI_MODEL
        argv = ["--model", self.model] if self._model_override or (context is None and not self._configured) else []
        argv += [*(["--provider", provider] if provider else []), *(["--thinking", thinking] if thinking else [])]
        return argv, provider, thinking

    def _environment(self, provider: str | None) -> dict[str, str]:
        env = self._execution.child_environment()
        env.pop("DAYDREAM_PI_PACKET", None)
        api_key = env.pop("PI_API_KEY", None)
        if self._context is not None:
            env["PI_CODING_AGENT_DIR"] = str(self._context.agent_dir)
        if api_key:
            selected = provider or (_DEFAULT_PROVIDER if self._context else None)
            name = _API_KEY_ENV.get(selected.casefold()) if selected else None
            if name is None:
                logger.warning("PI_API_KEY could not be mapped to a native credential environment variable for "
                               "provider %r and is being ignored. Set the provider's native credential variable "
                               "directly.", selected)
            else:
                env[name] = api_key
        return env

    def _packet(self, cwd: Path, request: AgentRequest, endpoint: McpHostEndpoint | None,
                provider: str | None) -> dict[str, Any]:
        """The extension's private packet: served schemas, host transport and source/hosted policy."""
        schema = request.schema
        packet: dict[str, Any] = {}
        if endpoint is not None:
            schemas = endpoint.schemas()
            packet.update(schemas=schemas, descriptions={name: endpoint.description(name) for name in schemas},
                          host={"url": endpoint.url, "authorization": "Bearer " + endpoint.token})
            if endpoint.binding.allowed_tools is not None:
                packet["allowed_tools"] = sorted(endpoint.binding.allowed_tools)
        elif isinstance(request.output, JsonOutput) and request.output.validate and schema is not None:
            packet.update(schemas={"structured_output": schema},
                          descriptions={"structured_output": _SUBMIT_DESCRIPTION})
        if self._context is not None:
            packet["source_root"] = str(cwd)
        if self._settings.hosted_read_only:
            packet.update(hosted_read_only=True, hosted_model={"provider": provider, "id": self.model})
        return packet

    def _plan(self, cwd: Path, request: AgentRequest, endpoint: McpHostEndpoint | None,
              stack: AsyncExitStack) -> PiPlan:
        native = _native_output(request)
        selection, provider, thinking = self._selection(cwd)
        system, prompt = _texts(request, native=native)
        tools = [*_READ_ONLY_TOOLS, *(sorted(request.host_tools.host_tools) if request.host_tools else ()),
                 *(["structured_output"] if native else [])]
        resume, session = _session(request)
        packet = self._packet(cwd, request, endpoint, provider)
        env = self._environment(provider)
        env["DAYDREAM_PI_PACKET"] = str(_write_private(stack, json.dumps(packet, ensure_ascii=False)))
        extension = stack.enter_context(as_file(files("daydream.backends").joinpath("pi_extension.ts")))
        hosted = ["--no-approve", "--no-mcp", "--no-prompt-templates", "--no-themes"]
        argv = ["pi", "--mode", "json", *(hosted if self._settings.hosted_read_only else []), *selection,
                *(["--no-context-files"] if self._context else []),
                "--append-system-prompt", str(_write_private(stack, system)),
                *(["--tools", ",".join(tools)] if request.read_only else []),
                *(["--session-id", session] if session else ["--no-session"]), "--no-skills",
                *(["--no-extensions"] if request.read_only and (native or self._context) else []),
                "--extension", str(extension), f"@{_write_private(stack, prompt)}"]
        controls = RequestControls("pi", read_only=request.read_only, persist_session=request.persist_session,
                                   resumed=resume is not None, tool_count=len(tools) if request.read_only else None,
                                   native_schema=None if request.schema is None else native,
                                   host_tools=request.host_tools is not None)
        event = RequestEvent(prompt=prompt, controls=controls, system_prompt=system,
                             model_name=self._model_override if self._context else self.model, provider_name=provider,
                             session_id=session, reasoning_effort=thinking, output_schema=request.schema)
        process_cwd = self._context.source if self._context is not None else cwd
        agent_dir = env.get("PI_CODING_AGENT_DIR") or str(self._settings.agent_dir or Path.home() / ".pi/agent")
        literals = native_auth_literals(process_cwd / agent_dir)
        return PiPlan(argv, env, process_cwd, prompt, system, packet, event, literals, native)

    async def execute(self, cwd: Path, request: AgentRequest) -> AsyncGenerator[AgentEvent]:
        """Yield Pi events; a turn error raises PiError and stdout silence a retryable StreamStalledError."""
        lifecycle = current_lifecycle()
        if lifecycle is not None:
            lifecycle.activate("pi")
        binding = request.host_tools
        if self._settings.hosted_read_only:
            hosted_review.check_hosted_request(request, bound=self._context is not None)
        self._check_context()
        async with AsyncExitStack() as stack:
            endpoint = await self._open_host(cwd, request, stack) if binding is not None else None
            plan = self._plan(cwd, request, endpoint, stack)
            if binding is not None:
                binding.prompt_bytes = len(plan.system_prompt.encode()) + len(plan.prompt.encode())
            yield plan.request
            self._check_context()
            stream = PiStream(plan, request, self._settings, idle_s=self._execution.stream_idle_timeout_s,
                               endpoint=endpoint)
            async for event in self._driver.run(stream):
                yield event
        if binding is not None:
            self._require_settled_host(binding)

    async def _open_host(self, cwd: Path, request: AgentRequest, stack: AsyncExitStack) -> McpHostEndpoint:
        binding = request.host_tools
        assert binding is not None
        assert isinstance(request.output, HostToolOutput)
        binding.configure_schema(request.output.schema)
        endpoint = await stack.enter_async_context(binding.attempt(lambda b: McpHostEndpoint(b, native_owner="Pi")))
        source = self._context.source if self._context is not None else cwd
        await self._require_versions(source, self._execution.child_environment(), binding.deadline)
        return endpoint

    @staticmethod
    def _require_settled_host(binding: HostToolBinding) -> None:
        if not binding.cleanup_complete:
            raise PiError("Native host endpoint cleanup did not complete", category="STREAM_TRUNCATION",
                          retryable=True)
        if not binding.accepted:
            # A settled turn that neither submitted nor failed: one fresh retry, then missing_output.
            raise UnsubmittedTurn("Pi completed its turn without an accepted structured_output submission")

    async def cancel(self) -> None:
        """Terminate and reap every active Pi process."""
        await self._driver.cancel()
