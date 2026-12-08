"""The Claude SDK adapter: options and guards, native event translation, and host tools through the real CLI."""

from __future__ import annotations

import asyncio
import hashlib
import itertools
import json
import shlex
import subprocess
import sys
import threading
from contextlib import suppress
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Annotated, Any, Literal, cast

import pytest
from claude_agent_sdk.types import ResultMessage
from pydantic import Field

from daydream import clock
from daydream.backends import (
    AgentEvent,
    AgentRequest,
    AuditIsolationError,
    BackendExecutionInput,
    ContinuationToken,
    HostToolOutput,
    JsonOutput,
    RequestEvent,
    ResultEvent,
    TextEvent,
    TextOutput,
    ToolResultEvent,
    ToolStartEvent,
    TurnEndEvent,
    UsageEvent,
    claude as claude_backend,
    create_backend,
)
from daydream.backends.claude import ClaudeAgentError, ClaudeBackend
from daydream.config import TEST_WALL_BUDGET_S
from daydream.host_tools import HostTool, HostToolBinding, HostToolEndpoint, HostToolFatal
from daydream.output_schema import strict_model_schema
from daydream.prompts import grounding
from daydream.repo_config import StrictModel
from daydream.retry import RetryPolicy
from daydream.review_budget import BudgetLedger
from tests.harness.claude_provider import MODEL, LoopbackProvider, Turn, claude_cli_env, tool
from tests.harness.claude_sdk import (
    MockAssistantMessage,
    MockResultMessage,
    MockTextBlock,
    MockThinkingBlock,
    MockToolResultBlock,
    MockToolUseBlock,
    MockUserMessage,
    patch_claude_sdk,
    scripted_client,
)
from tests.harness.fake_clock import FakeClock
from tests.harness.git_helpers import commit, init_repo, write_and_stage

if TYPE_CHECKING:
    from collections.abc import AsyncIterator, Sequence

    from claude_agent_sdk import ClaudeAgentOptions

    from daydream.backends.host_endpoint import McpHostEndpoint

type Payload = dict[str, Any]
type _Invocation = claude_backend._Invocation  # noqa: SLF001 - the SDK's hook callable and registration seam


def _capturing_backend(monkeypatch: pytest.MonkeyPatch, *, audit_root: Path | None = None,
                       audit_outward_symlinks: frozenset[Path] = frozenset()) -> tuple[ClaudeBackend, dict[str, Any]]:
    """Patch the SDK with a capturing client and build a backend sharing its capture."""
    captured: dict[str, Any] = {}
    patch_claude_sdk(monkeypatch, scripted_client(
        [MockAssistantMessage(content=[MockTextBlock(text="OK")]), MockResultMessage(total_cost_usd=0.01)],
        captured=captured))
    return ClaudeBackend(model="opus", audit_root=audit_root, audit_outward_symlinks=audit_outward_symlinks), captured


async def _run(backend: ClaudeBackend, cwd: Path, request: AgentRequest) -> list[AgentEvent]:
    return [event async for event in backend.execute(cwd, request)]


async def test_claude_backend_injected_environment_reaches_sdk_options_and_policy(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    captured: dict[str, Any] = {}
    patch_claude_sdk(monkeypatch, scripted_client(
        [MockAssistantMessage(content=[MockTextBlock(text="OK")]), MockResultMessage()], captured=captured))
    execution = BackendExecutionInput.from_environment({
        "HOME": str(tmp_path / "home"), "PATH": "/run/bin", "ANTHROPIC_API_KEY": "run-key",
        "DAYDREAM_FANOUT_CONCURRENCY": "4", "DAYDREAM_PI_RETRY_ATTEMPTS": "3"}, backend="claude")
    backend = ClaudeBackend(model="opus", execution_input=execution)
    await _run(backend, tmp_path, AgentRequest("review"))
    env = captured["options"].env
    assert (env["ANTHROPIC_API_KEY"], env["CLAUDE_CODE_DISABLE_BACKGROUND_TASKS"]) == ("run-key", "1")
    capabilities = backend.capabilities
    assert (capabilities.fanout_concurrency, capabilities.retry, capabilities.host_tools, capabilities.audit_root) == (
        4, RetryPolicy(3, 2.0, 120.0), True, None)
    # The selection identity names the model, effort and pinned SDK, never the environment.
    identity = backend.bind_review_context(tmp_path)
    assert identity == ClaudeBackend(model="opus").bind_review_context(tmp_path / "other")
    assert identity != ClaudeBackend(model="sonnet").bind_review_context(tmp_path)
    with pytest.raises(ValueError, match="does not support reasoning effort"):
        ClaudeBackend(model="opus", reasoning_effort="minimal")


async def test_execute_early_close_interrupts_and_drains_before_disconnect(monkeypatch: pytest.MonkeyPatch) -> None:
    lifecycle: list[str] = []
    base = scripted_client([MockAssistantMessage(content=[MockToolUseBlock("tool-1", "Read", {"file_path": "a.py"})]),
                            MockResultMessage()])

    class EarlyCloseClient(base):  # type: ignore[misc,valid-type]
        async def __aexit__(self, *args: object) -> None:
            lifecycle.append("disconnect")

        async def interrupt(self) -> None:
            lifecycle.append("interrupt")

        async def receive_response(self) -> AsyncIterator[object]:
            async for message in super().receive_response():
                if isinstance(message, ResultMessage):
                    lifecycle.append("terminal")
                yield message

    patch_claude_sdk(monkeypatch, EarlyCloseClient)
    backend = ClaudeBackend(model="opus")
    event_stream = backend.execute(Path("/tmp"), AgentRequest("Review this"))
    async for event in event_stream:
        if isinstance(event, ToolStartEvent):
            break
    await event_stream.aclose()
    assert lifecycle == ["interrupt", "terminal", "disconnect"]
    assert backend._active_clients == set()  # noqa: SLF001 - the shutdown registry must not leak


async def _collect_until_error(backend: ClaudeBackend, events: list[AgentEvent]) -> None:
    """Keep the events received before the raise: they are the evidence."""
    stream = backend.execute(Path("/tmp"), AgentRequest("Review this", persist_session=False))
    while True:
        events.append(await anext(stream))


async def test_error_result_raises_instead_of_clean_empty_result(monkeypatch: pytest.MonkeyPatch) -> None:
    """A billed SDK error raises after its native terminal and tool evidence."""
    usage = {"input_tokens": 10, "output_tokens": 5, "cache_read_input_tokens": 20, "cache_creation_input_tokens": 30}
    patch_claude_sdk(monkeypatch, scripted_client([
        MockAssistantMessage(content=[MockTextBlock("Invalid API key · Fix external API key"),
                                      MockToolUseBlock("read", "Read", {"file": "source.py"})],
                             model="actual-model", usage=usage),
        MockUserMessage(content=[MockToolResultBlock("read", [{"type": "text", "text": "structured tool output"}])]),
        MockResultMessage(total_cost_usd=0.02, is_error=True, result="Invalid API key · Fix external API key",
                          session_id="failed-session", usage=usage, duration_ms=120, duration_api_ms=100,
                          stop_reason="error"),
    ]))
    events: list[AgentEvent] = []
    with pytest.raises(ClaudeAgentError, match="Invalid API key"):
        await _collect_until_error(ClaudeBackend(model="opus"), events)
    total = next(e for e in events if isinstance(e, UsageEvent) and e.scope == "total")
    assert (total.usage.input_tokens, total.usage.output_tokens, total.usage.cached_tokens,
            total.usage.cache_creation_tokens, total.cost_usd, total.cost_source) == (60, 5, 20, 30, 0.02, "reported")
    tool_result = next(e for e in events if isinstance(e, ToolResultEvent))
    assert json.loads(tool_result.output) == [{"type": "text", "text": "structured tool output"}]
    result = next(e for e in events if isinstance(e, ResultEvent))
    assert (result.session_id, result.finish_reason, result.continuation, result.duration_ms,
            result.duration_api_ms) == ("failed-session", "error", None, 120, 100)


_CALL_IDS = itertools.count()


def _is_denied(decision: Payload) -> bool:
    return bool(decision.get("hookSpecificOutput", {}).get("permissionDecision") == "deny")


async def _decide(options: ClaudeAgentOptions, payload: object) -> Payload:
    """Mirror the SDK: run every registered hook; the first deny wins."""
    assert options.hooks is not None
    for matcher in options.hooks["PreToolUse"]:
        for hook in matcher.hooks:
            out = cast("Payload", await hook(cast("Any", payload), f"call-{next(_CALL_IDS)}", {"signal": None}))
            if _is_denied(out):
                return out
    return {}


async def _misjudged(options: ClaudeAgentOptions, cases: Sequence[tuple[object, bool]]) -> list[object]:
    """The payloads whose decision differs from the expected allow (True) or deny (False)."""
    return [payload for payload, allowed in cases if _is_denied(await _decide(options, payload)) is allowed]


def _read(path: object, **extra: object) -> Payload:
    return {"tool_name": "Read", "tool_input": {"file_path": path, **extra}}


def _bash(command: str, **extra: object) -> Payload:
    return {"tool_name": "Bash", "tool_input": {"command": command, **extra}}


async def test_audit_root_guard_allows_only_canonical_read_tools(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path,
) -> None:
    root, source = tmp_path / "audit root", tmp_path / "source"
    clean = root / "clean"
    clean.mkdir(parents=True)
    inside = clean / "inside.py"
    inside.write_text("needle\n", encoding="utf-8")
    source.mkdir()
    secret = source / "secret.txt"
    secret.write_text("secret\n", encoding="utf-8")
    outward = root / "escape"
    outward.symlink_to(source, target_is_directory=True)
    (root / "sub").mkdir()
    (root / "sub" / "loop").symlink_to("..", target_is_directory=True)
    backend, captured = _capturing_backend(monkeypatch, audit_root=root, audit_outward_symlinks=frozenset({outward}))
    events = await _run(backend, root, AgentRequest("audit", read_only=True))
    request = next(event for event in events if isinstance(event, RequestEvent))
    assert (request.controls.isolation, request.controls.persist_session) == ("audit_root", False)

    def grep(**tool_input: object) -> Payload:
        return {"tool_name": "Grep", "tool_input": {"pattern": "needle", **tool_input}}

    def glob(path: str | None, pattern: str) -> Payload:
        return {"tool_name": "Glob", "tool_input": {"pattern": pattern} | ({} if path is None else {"path": path})}

    allowed = [{"tool_name": "StructuredOutput", "tool_input": {"result": {}}}, _read("clean/inside.py"),
               grep(path=str(inside), output_mode="content", **{"-n": True}, head_limit=5), glob("clean", "**/*.py")]
    denied = [
        {}, {"tool_name": "Read", "tool_input": {}}, _read(7), _read("../source/secret.txt"),
        _read(str(clean / ".." / "clean" / "inside.py")), _read(str(secret)), _read("escape/secret.txt"),
        _read("clean/inside.py", pages="1"), grep(), grep(path="clean"), grep(path=str(secret)),
        grep(path=str(inside), output_mode=[]), grep(path=str(inside), output_mode={}),
        grep(path=str(inside), glob="*"), glob(None, "clean/*.py"), glob("clean", "../*.py"),
        glob("sub", "loop/escape/*"), glob("sub/loop/clean", "*.py"), glob("clean", "C:\\*"),
        glob("clean", "\\\\server\\share"), _bash("cat ../source/secret.txt"),
        {"tool_name": "Write", "tool_input": {"file_path": "x", "content": "x"}},
        *({"tool_name": name, "tool_input": {}} for name in ("Task", "Skill", "mcp__server__read", "FutureTool")),
    ]
    cases = [(payload, True) for payload in allowed] + [(payload, False) for payload in denied]
    assert await _misjudged(captured["options"], cases) == []


async def test_audit_execute_rejects_unsafe_invocation_before_client(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path,
) -> None:
    """Unsafe audit calls fail before any client; a safe one is bound to the snapshot root's Git identity."""
    root, other = tmp_path / "audit", tmp_path / "other"
    root.mkdir()
    other.mkdir()
    backend, captured = _capturing_backend(monkeypatch, audit_root=root)
    old = ContinuationToken(backend="claude", data={"session_id": "old"})
    for cwd, request in [(other, AgentRequest("audit", read_only=True)), (root, AgentRequest("audit")),
                         (root, AgentRequest("audit", read_only=True, continuation=old))]:
        with pytest.raises(ClaudeAgentError, match="audit isolation"):
            await _run(backend, cwd, request)
    # Host tools need a fresh, nonpersistent read-only call; Improve's audit root never serves them.
    ordinary = ClaudeBackend(model="opus")
    for refused_backend, read_only, persist, continuation in [
            (backend, True, False, None), (ordinary, True, False, old), (ordinary, False, False, None),
            (ordinary, True, True, None)]:
        binding = HostToolBinding(deadline=clock.monotonic() + 30, accept=dict)
        with pytest.raises(ValueError, match="Claude host tools require"):
            await _run(refused_backend, root, AgentRequest(
                "audit", output=HostToolOutput({"type": "object"}, binding), read_only=read_only,
                persist_session=persist, continuation=continuation))
        assert (binding.calls, binding.schema) == (0, None)
    with pytest.raises(ValueError, match="review instructions are served only with host tools"):
        await _run(ordinary, root, AgentRequest("audit", instructions="Assignment"))
    assert "options" not in captured
    # Only Claude has the snapshot-root tool boundary; the factory refuses every other audit backend.
    for name in ("codex", "pi", "antigravity"):
        with pytest.raises(AuditIsolationError) as refused:
            create_backend(name, audit_root=root)
        assert (refused.value.backend_name, refused.value.reason) == (name, "unsupported_backend")
    with pytest.raises(ValueError, match=r"Unknown backend: 'invalid'\. Expected one of: .*pi"):
        create_backend("invalid")
    # A safe audit pins every Git redirect to the snapshot root instead of ambient or source values.
    await _run(backend, root, AgentRequest("audit", read_only=True))
    env, git_dir = captured["options"].env, root / ".git"
    expected = {
        "PWD": str(root), "OLDPWD": str(root), "GIT_DIR": str(git_dir), "GIT_WORK_TREE": str(root),
        "GIT_INDEX_FILE": str(git_dir / "index"), "GIT_OBJECT_DIRECTORY": str(git_dir / "objects"),
        "GIT_COMMON_DIR": str(git_dir), "GIT_ALTERNATE_OBJECT_DIRECTORIES": "",
        "GIT_CEILING_DIRECTORIES": str(tmp_path), "GIT_PREFIX": "",
    }
    assert {key: env[key] for key in expected} == expected


_SEARCH = shlex.join((sys.executable, "-m", "daydream", "search"))
# A quoted interpreter path with a space is one word of its family.
_SPACED = shlex.join(("/opt/py env/bin/python", "-m", "daydream", "search"))
_READ_ONLY_COMMANDS = [
    ("git log --grep='fix|bug'", True), ("git log", True), ("git blame -L 10,10 src.py", True),
    ("git show 648a327 -- src.py", True), ("git diff HEAD~1 HEAD -- --output", True),
    (f"{_SEARCH} symbol src --expand deps/pkg --reason 'trace caller'", True), (f"{_SPACED} symbol src", True),
    ("git ls-files -z --cached --others --exclude-standard -- src", True), ("cat foo(1).txt", True),
    ("ls -la", True), ("git log '$(literal)'", True),
    ("git commit -m x", False), ("git reset --hard HEAD", False), ("rm -rf build", False), ("cat foo\rrm x", False),
    (f"{_SEARCH}-other symbol src", False), ("daydream search symbol src", False),
    ("/opt/py env/bin/python -m daydream search symbol src", False), (f"{_SEARCH} symbol src > evidence.json", False),
    ("git status && rm x", False), ("cat f | tee g", False), ("git log; rm x", False), ("echo $(rm x)", False),
    ('git log "$(rm x)"', False), ('git log "`rm x`"', False), ("git log foo# > status.txt", False),
    ("cat < README.md", False), ("git diff --output=diff.patch", False), ("git log --output log.txt", False),
    ("(rm x)", False), ("git log\nrm x", False), ("git log 'unclosed", False), ("git logfoo", False), ("", False),
]
_WRITABLE_COMMANDS = [
    ("find / -name y", False), ("grep -r pattern /", False), ("rm --force --recursive /", False),
    ("rm -f -r /", False), ("rm -Rf /", False), ("rm -i -r /*", False), ("rm -rf foo /", False),
    ("cd / && rm -rf --no-preserve-root /", False), ("echo ok || find / -name y", False),
    ("ls; grep -r pattern /", False), ("set -e\nrm -rf /", False), ("sudo -u root -n rm -rf /", False),
    ("env -i FOO=1 grep -r pattern /", False), ("LC_ALL=C FOO='a b' find / -name y", False),
    ("nice -n 10 rm -rf --no-preserve-root /", False), ("time -p grep -r pattern /", False),
    ("command -p find / -name y", False), ("exec -c -a sh rm -rf /", False),
    ("cd / && sudo env FOO=1 nice -10 rm -rf /", False), ('grep -r "a; b\nc" /', False),
    ("rm -rf /home/user/tmp", True), ("grep / file.txt", True), ("find core/osprey-tui -name agent.rs", True),
    ('sudo echo "rm -rf /"', True), ("rm -rf build && cd /", True), ("grep foo bar && cd /", True),
    ('git commit -m "fix\nfind / is blocked"', True), ("git diff | grep /", True), ("xargs grep /", True),
    ("command -v find /", True), ("sudo -r role rm /", True), ("env -C / rm -rf build", True),
]
# The read-only profile covers every tool and fails closed on mutating, unknown or malformed calls.
_READ_ONLY_PAYLOADS: list[tuple[object, bool]] = [
    (_read("x"), True), ({"tool_name": "Write", "tool_input": {"file_path": "x", "content": "y"}}, False),
    ({"tool_name": "FutureMutator", "tool_input": {}}, False), ({"tool_name": "Bash"}, False),
    ({"tool_name": "Bash", "tool_input": "malformed"}, False), (None, False),
]
# Both profiles: background Bash is blocked; malformed calls are denied, since a raising hook would fail open.
_SHARED_PAYLOADS: list[tuple[object, bool]] = [
    (_bash("git status &"), False), ({"tool_name": "Bash", "tool_input": {"run_in_background": True}}, False),
    ("garbage", False), (None, False), (_bash("git status", run_in_background=False), True),
    (_bash("git status"), True), (_read("x", run_in_background=True), True),
]


@pytest.mark.parametrize("profile", ["read-only", "writable"])
async def test_execute_registers_one_policy_guard_per_profile(
    monkeypatch: pytest.MonkeyPatch, profile: str,
) -> None:
    """The read-only allowlist or the catastrophic-command guard, plus the background-Bash guard, in one hook.

    The search helper is admitted only as the running interpreter's command the guidance names.
    """
    monkeypatch.setattr("daydream.backends.policy.READ_ONLY_BASH_ALLOWLIST",
                        (*grounding.READ_ONLY_BASH_ALLOWLIST, _SPACED))
    read_only = profile == "read-only"
    backend, captured = _capturing_backend(monkeypatch)
    await _run(backend, Path("/tmp"), AgentRequest("Go", read_only=read_only))
    options = captured["options"]
    expected_ms = str(int(TEST_WALL_BUDGET_S * 1000))
    assert (options.env["CLAUDE_CODE_DISABLE_BACKGROUND_TASKS"], options.env["BASH_DEFAULT_TIMEOUT_MS"],
            options.env["BASH_MAX_TIMEOUT_MS"]) == ("1", expected_ms, expected_ms)
    commands = _READ_ONLY_COMMANDS if read_only else _WRITABLE_COMMANDS
    cases = [(_bash(command), allowed) for command, allowed in commands]
    assert await _misjudged(options, cases + _SHARED_PAYLOADS + (_READ_ONLY_PAYLOADS if read_only else [])) == []
    reason = ("read-only guard" if read_only else "dangerous command blocked")
    assert [command for command, allowed in commands if command and not allowed and reason not in (
        await _decide(options, _bash(command)))["hookSpecificOutput"]["permissionDecisionReason"]] == []
    background = (await _decide(options, _bash("git status", run_in_background=True)))["hookSpecificOutput"]
    assert ("background command blocked" in background["permissionDecisionReason"],
            "foreground" in background["permissionDecisionReason"]) == (True, True)


async def test_sdk_conversation_records_native_tools_usage_and_resumed_request(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The SDK stream owns StructuredOutput suppression, partial usage and request provenance together."""
    monkeypatch.delenv("DAYDREAM_FANOUT_CONCURRENCY", raising=False)
    target = (tmp_path / "model cwd with spaces").resolve()
    target.mkdir()
    (target / "source.py").write_text("SOURCE_CANARY\n")
    captured: dict[str, Any] = {}
    client = scripted_client([
        MockAssistantMessage(content=[MockThinkingBlock("Inspect the file", "sig"), MockTextBlock("Checking"),
                                      MockToolUseBlock("read", "Read", {"file": "source.py"}),
                                      MockToolUseBlock("schema", "StructuredOutput", {"issues": []})],
                             model="sdk-model", message_id="initial"),
        MockUserMessage(content=[MockToolResultBlock("read", "file contents"),
                                 MockToolResultBlock("schema", '{"issues":[]}')]),
        MockAssistantMessage(content=[MockTextBlock("Partial")], model="sdk-model", message_id="partial",
                             usage={"input_tokens": 100}),
        MockResultMessage(total_cost_usd=None, usage={"input_tokens": 100, "output_tokens": 50},
                          structured_output={"issues": []}, session_id="native-session"),
    ], captured=captured)

    class ObservingClient(client):  # type: ignore[misc,valid-type]
        async def query(self, prompt: str) -> None:
            await super().query(prompt)
            captured["source"] = (Path(self.options.cwd) / "source.py").read_text()

    patch_claude_sdk(monkeypatch, ObservingClient)
    backend = ClaudeBackend(model="opus", reasoning_effort="max")
    assert backend.capabilities.fanout_concurrency == 8
    prompt = "Inspect the committed source only."
    first = await _run(backend, target, AgentRequest(prompt, output=JsonOutput({"type": "object"})))
    options = captured["options"]
    assert (Path(options.cwd), captured["source"], options.effort, options.permission_mode, options.allowed_tools,
            options.output_format) == (target, "SOURCE_CANARY\n", "max", "bypassPermissions",
                                       ["Read", "Write", "Edit", "Bash", "Glob", "Grep"],
                                       {"type": "json_schema", "schema": {"type": "object"}})
    assert hashlib.sha256(captured["prompt"].encode()).digest() == hashlib.sha256(prompt.encode()).digest()
    request = next(event for event in first if isinstance(event, RequestEvent))
    assert (request.controls.native_schema, request.controls.resumed, request.controls.host_tools) == (
        False, False, False)
    first_result = next(event for event in first if isinstance(event, ResultEvent))
    token = first_result.continuation
    assert token is not None
    assert (first_result.structured_output, token.data["session_id"], token.backend) == (
        {"issues": []}, "native-session", "claude")
    assert [event.text for event in first if isinstance(event, TextEvent)] == ["Checking", "Partial"]
    assert [(event.id, event.name, event.input) for event in first if isinstance(event, ToolStartEvent)] == [
        ("read", "Read", {"file": "source.py"})]
    assert [(event.id, event.output, event.is_error) for event in first if isinstance(event, ToolResultEvent)] == [
        ("read", "file contents", False)]
    assert [event.message_id for event in first if isinstance(event, TurnEndEvent)] == ["initial", "partial"]
    # Partial per-message usage emits no turn usage; the terminal total keeps unknown values unknown.
    (total,) = [event for event in first if isinstance(event, UsageEvent)]
    assert (total.scope, total.usage.input_tokens, total.usage.output_tokens, total.cost_usd, total.cost_source) == (
        "total", 100, 50, None, None)
    await _assert_resumed_and_foreign_continuations(monkeypatch, backend, target, token)


async def _assert_resumed_and_foreign_continuations(monkeypatch: pytest.MonkeyPatch, backend: ClaudeBackend,
                                                     target: Path, token: ContinuationToken) -> None:
    usage = {"input_tokens": 10, "output_tokens": 5, "cache_read_input_tokens": 20, "cache_creation_input_tokens": 30}
    captured: dict[str, Any] = {}
    patch_claude_sdk(monkeypatch, scripted_client([
        MockAssistantMessage(content=[MockTextBlock("Fixed")], model="sdk-model", message_id="billed", usage=usage),
        MockResultMessage(total_cost_usd=0.02, session_id="native-session", duration_ms=120, duration_api_ms=100,
                          stop_reason="end_turn", usage=usage),
    ], captured=captured))
    second = await _run(backend, target, AgentRequest("Apply the fix", continuation=token))
    request = next(event for event in second if isinstance(event, RequestEvent))
    assert (request.controls.resumed, request.session_id, captured["options"].resume) == (
        True, "native-session", "native-session")
    turn = next(event for event in second if isinstance(event, UsageEvent) and event.scope == "turn")
    assert (turn.message_id, turn.model_name, turn.usage.input_tokens, turn.usage.output_tokens,
            turn.usage.cache_creation_tokens) == ("billed", "sdk-model", 60, 5, 30)
    terminal = next(event for event in second if isinstance(event, ResultEvent))
    assert (terminal.session_id, terminal.finish_reason, terminal.duration_ms, terminal.duration_api_ms) == (
        "native-session", "end_turn", 120, 100)
    # A foreign token starts cold and an unpersisted session mints no continuation.
    patch_claude_sdk(monkeypatch, scripted_client([MockResultMessage(session_id="sess-9")], captured=captured))
    foreign = ContinuationToken(backend="codex", data={"thread_id": "th-1", "session_id": "foreign-session"})
    third = await _run(backend, target, AgentRequest("Review", continuation=foreign, persist_session=False,
                                                     output=TextOutput()))
    request = next(event for event in third if isinstance(event, RequestEvent))
    assert (captured["options"].resume, captured["options"].output_format,
            next(event for event in third if isinstance(event, ResultEvent)).continuation,
            request.controls.native_schema, request.controls.persist_session) == (None, None, None, None, False)


async def test_claude_reports_selected_native_model_usage(monkeypatch: pytest.MonkeyPatch) -> None:
    """Per-model totals keep provider attribution without becoming extra billing."""
    terminal = MockResultMessage(model_usage={"provider-model": {
        "inputTokens": 10, "outputTokens": 5, "cacheReadInputTokens": 20, "cacheCreationInputTokens": 30,
        "webSearchRequests": 0, "costUSD": 0.02, "contextWindow": 1000, "maxOutputTokens": 100,
        "canonicalModel": "actual-model", "provider": "bedrock"}})
    patch_claude_sdk(monkeypatch, scripted_client([terminal]))
    events = await _run(ClaudeBackend("requested-model"), Path("/tmp"), AgentRequest("prompt"))
    total = next(e for e in events if isinstance(e, UsageEvent))
    assert total.models is not None
    usage = total.models["actual-model"]
    assert (total.provider_name, usage.input_tokens, usage.cached_tokens, usage.cache_creation_tokens) == (
        "bedrock", 60, 20, 30)
    result = next(e for e in events if isinstance(e, ResultEvent))
    assert (result.model_name, result.provider_name) == ("actual-model", "bedrock")


# --- Host tools through the real bundled CLI and an offline loopback provider ---

class _Lookup(StrictModel):
    path: Annotated[str, Field(max_length=64)]


class _Batch(StrictModel):
    note: str


class _Verdict(StrictModel):
    verdict: Literal["clean", "concern"]


_LOOKUP, _BATCH, _VERDICT = strict_model_schema(_Lookup), strict_model_schema(_Batch), strict_model_schema(_Verdict)
_HOST_NAMES = ["mcp__daydream__review_admit", "mcp__daydream__review_source", "mcp__daydream__structured_output"]


def _host_binding(repo: Path, owner: str, installed: list[Payload], *, limit: int | None = None) -> HostToolBinding:
    """A binding whose lookup serves exact committed Git bytes and whose admissions are recorded."""
    def lookup(arguments: Payload) -> Payload:
        path = _Lookup.model_validate(arguments).path
        shown = subprocess.run(["git", "show", f"HEAD:{path}"], cwd=repo, capture_output=True, check=True)
        return {"path": path, "content": shown.stdout.decode()}

    def admit(value: Payload) -> Payload:
        installed.append(_Batch.model_validate(value).model_dump())
        return {"admitted": len(installed)}

    def accept(value: Payload) -> Payload:
        verdict = _Verdict.model_validate(value, strict=False).verdict
        installed.append(value)
        return {"final": verdict}

    return HostToolBinding(budget=BudgetLedger(owner, deadline=clock.monotonic() + 60, limit=limit), accept=accept,
                           host_tools={"review_source": HostTool(_LOOKUP, lookup),
                                       "review_admit": HostTool(_BATCH, admit, mutating=True)})


def _hosted(binding: HostToolBinding, instructions: str | None = None, prompt: str = "Inspect") -> AgentRequest:
    return AgentRequest(prompt, output=HostToolOutput(_VERDICT, binding), read_only=True, persist_session=False,
                        instructions=instructions)


def _tool_results(request: Payload) -> list[Payload]:
    content = request["messages"][-1]["content"]
    return [block for block in content if isinstance(block, dict) and block.get("type") == "tool_result"]


def _result_text(block: Payload) -> str:
    content = block["content"]
    return content if isinstance(content, str) else "".join(part.get("text", "") for part in content)


@dataclass
class _Provider:
    """Scripts the MAIN, SIBLING and FAILING conversations; MAIN continues only after its sibling closed."""

    route: str
    loop: asyncio.AbstractEventLoop
    steps: dict[str, int] = field(default_factory=dict)
    sibling_started: asyncio.Event = field(default_factory=asyncio.Event)
    sibling_closed: threading.Event = field(default_factory=threading.Event)
    sibling_release: threading.Event = field(default_factory=threading.Event)

    def respond(self, body: Payload) -> Turn:
        system = json.dumps(body.get("system"))
        (role,) = [role for role in ("MAIN", "SIBLING", "FAILING") if role in system]
        step = self.steps[role] = self.steps.get(role, 0) + 1
        if role == "SIBLING":
            self.loop.call_soon_threadsafe(self.sibling_started.set)
            if self.route == "failed":
                # Hold the first response until sibling cancellation completes so it cannot race turn completion.
                self.sibling_release.wait(60)
            return tool("other", "mcp__daydream__review_source", {"path": "source.py"}) if step == 1 else Turn(
                text="stopped")
        if role == "FAILING":
            return tool("missing-1", "mcp__daydream__review_source", {"path": "missing.py"}) if (
                step == 1) else Turn(text="stopped")
        if step == 2:
            assert self.sibling_closed.wait(60)
        failed = self.route == "failed"
        script = [
            tool("look", "mcp__daydream__review_source", {"path": "source.py"}),
            # The CLI refuses an unoffered tool before PreToolUse; a denied Bash reaches the policy hook.
            tool("write", "Write", {"file_path": "x", "content": "y"}) if failed else tool(
                "wipe", "Bash", {"command": "rm -rf /"}),
            tool("batch", "mcp__daydream__review_admit", {"note": "first batch"}),
            tool("invalid", "mcp__daydream__structured_output", {"verdict": "maybe"}),
            tool("final", "mcp__daydream__structured_output", {"verdict": "concern"}),
            *([Turn(error_status=400)] if failed else [
                tool("late", "mcp__daydream__review_source", {"path": "source.py"}), Turn(text="done")]),
        ]
        return script[min(step, len(script)) - 1]

    async def abandon_sibling(self, stream: AsyncIterator[AgentEvent]) -> None:
        """Close the sibling by its consumer (settled) or by task cancellation mid-stream (failed)."""
        try:
            if self.route == "settled":
                async for event in stream:
                    if isinstance(event, ToolStartEvent):
                        break
                await stream.aclose()  # type: ignore[attr-defined]
            else:
                consumer = asyncio.create_task(_drain(stream))
                await self.sibling_started.wait()
                consumer.cancel()  # CancelledError reaches the adapter mid-stream, not GeneratorExit.
                with suppress(asyncio.CancelledError):
                    await consumer
        finally:
            self.sibling_release.set()
            self.sibling_closed.set()


async def _drain(stream: AsyncIterator[AgentEvent]) -> None:
    async for _ in stream:
        pass


def _recording_client(captured: list[ClaudeAgentOptions], interrupted: list[object], other: HostToolBinding,
                      authority_at_disconnect: list[bool]) -> type:
    class Recording(claude_backend.ClaudeSDKClient):  # type: ignore[misc,name-defined]
        def __init__(self, *, options: ClaudeAgentOptions, **kwargs: object) -> None:
            captured.append(options)
            super().__init__(options=options, **kwargs)

        async def interrupt(self) -> None:
            interrupted.append(self.options.system_prompt)
            await super().interrupt()

        async def disconnect(self) -> None:
            if self.options.system_prompt == "SIBLING assignment":
                authority_at_disconnect.append(other.authority_open)
            await super().disconnect()

    return Recording


@pytest.mark.parametrize("route", ["settled", "failed"])
async def test_host_tools_complete_through_the_real_cli(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, route: str,
) -> None:
    """Real CLI journeys: readiness, exact schemas, inline captured bytes, guards and corrected acceptance.

    A sibling is abandoned before the main conversation continues: closed by its consumer on
    the settled route, by task cancellation on the failed route. The settled route settles
    after acceptance; the failed route fails natively after acceptance, stops on a host
    failure and refuses to start when its MCP server is not registered.
    """
    repo = tmp_path / "subject"
    init_repo(repo)
    # Near the bound result size: inline delivery needs the host's result-size hint.
    source = "".join(f"line {number:06d} \"quoted\" \\\\ value\n" for number in range(3300))
    write_and_stage(repo, "source.py", source)
    commit(repo, "source")
    FakeClock(monotonic_value=100.0).install(monkeypatch)
    script = _Provider(route, asyncio.get_running_loop())
    provider = LoopbackProvider(script.respond)
    backend = ClaudeBackend(model=MODEL, execution_input=BackendExecutionInput.from_environment(
        claude_cli_env(monkeypatch, provider, tmp_path / "home"), backend="claude"))
    captured: list[ClaudeAgentOptions] = []
    interrupted: list[object] = []
    authority_at_disconnect: list[bool] = []
    other = _host_binding(repo, "sibling", [], limit=8)
    monkeypatch.setattr(claude_backend, "ClaudeSDKClient",
                        _recording_client(captured, interrupted, other, authority_at_disconnect))
    installed: list[Payload] = []
    binding = _host_binding(repo, "host", installed, limit=8)
    main = _run(backend, repo, _hosted(binding, "MAIN assignment: review source.py with review_source.",
                                       "Review the captured source."))
    sibling = script.abandon_sibling(backend.execute(repo, _hosted(other, "SIBLING assignment")))
    with provider.serving():
        events, abandoned = await asyncio.gather(main, sibling, return_exceptions=True)
        assert abandoned is None
        if route == "settled":
            assert isinstance(events, list)
            result = next(event for event in events if isinstance(event, ResultEvent))
            total = next(event for event in events if isinstance(event, UsageEvent) and event.scope == "total")
            assert (result.structured_output, binding.native_settled, bool(total.usage.input_tokens)) == (
                {"final": "concern"}, True, True)
        else:
            assert isinstance(events, ClaudeAgentError)
            assert ("400" in str(events), binding.native_settled) == (True, False)
            await _assert_host_failures_end_the_invocation(monkeypatch, backend, repo, provider, interrupted)
    # The abandoned sibling revoked only its own attempt, before its client disconnected.
    assert (authority_at_disconnect, other.authority_open, other.accepted, other.native_settled,
            other.cleanup_complete) == ([False], False, False, False, True)
    _assert_main_journey(provider, binding, installed, route, source)
    # Only exact host names are preapproved; strict MCP config excludes every other server.
    options = captured[0]
    assert (set(options.allowed_tools), options.strict_mcp_config) == ({"Bash", "Glob", "Grep", "Read", *_HOST_NAMES},
                                                                       True)
    denied: list[Payload] = [{"tool_name": name, "tool_input": {}} for name in (
        "mcp__daydream__other", "mcp__external__review_source", "Write", "Task")]
    assert await _misjudged(options, [(payload, False) for payload in (
        *denied, _bash("rm -rf /"), _bash("git status", run_in_background=True))]) == []


async def _assert_host_failures_end_the_invocation(monkeypatch: pytest.MonkeyPatch, backend: ClaudeBackend,
                                                   repo: Path, provider: LoopbackProvider,
                                                   interrupted: list[object]) -> None:
    # An unexpected host callback failure is terminal: the conversation is interrupted
    # and the binding's own failure, not native completion, ends the invocation.
    failing = _host_binding(repo, "failing", [])
    with pytest.raises(HostToolFatal) as failed:
        await _run(backend, repo, _hosted(failing, "FAILING assignment"))
    assert (failed.value.code, failing.fatal_error is failed.value, failing.accepted, failing.cleanup_complete,
            "FAILING assignment" in interrupted) == ("callback_failed", True, False, True, True)
    # A registration fault leaves the model unstarted: no provider request is made.
    before = len(provider.requests)
    invocation = _Invocation.__value__
    serve = invocation.serve

    def misregistered(self: _Invocation, endpoint: McpHostEndpoint) -> None:
        serve(self, endpoint)
        self.options.mcp_servers = {"daydream": {"type": "http", "url": endpoint.mcp_url,
                                                 "headers": {"Authorization": "Bearer wrong"}}}

    monkeypatch.setattr(invocation, "serve", misregistered)
    unregistered = _host_binding(repo, "broken", [])
    with pytest.raises(HostToolFatal) as refused:
        await _run(backend, repo, _hosted(unregistered))
    assert (refused.value.code, len(provider.requests), unregistered.cleanup_complete, unregistered.calls) == (
        "native_readiness", before, True, 0)


def _assert_main_journey(provider: LoopbackProvider, binding: HostToolBinding, installed: list[Payload],
                         route: str, source: str) -> None:
    main_requests = [request for request in provider.requests if "MAIN assignment" in json.dumps(request.get("system"))]
    # The first provider request already offers exactly the bound host schemas beside the inspection tools.
    offered = {item["name"]: item.get("input_schema") for item in main_requests[0]["tools"]}
    assert set(offered) == {"Bash", "Glob", "Grep", "Read", *_HOST_NAMES}
    assert [offered[name] for name in _HOST_NAMES] == [_BATCH, _LOOKUP, _VERDICT]
    looked_up, refused_start, admitted, invalid, final = (_tool_results(request)[0] for request in main_requests[1:6])
    texts = [_result_text(block) for block in (looked_up, refused_start, admitted, invalid, final)]
    assert (source in texts[0], bool(looked_up.get("is_error")), refused_start["is_error"], invalid["is_error"]) == (
        True, False, True, True)
    assert ("No such tool" if route == "failed" else "blocked") in texts[1]
    assert ('"admitted":1' in texts[2], '"capacity"' in texts[2], 'at $["verdict"]: Input should be' in texts[3],
            '"final":"concern"' in texts[4]) == (True, True, True, True)
    # Every native start charged the one ledger: policy-denied, CLI-refused and rejected ones too.
    assert installed == [{"note": "first batch"}, {"verdict": "concern"}]
    assert (binding.accepted_result, binding.calls, binding.budget.charged, binding.cleanup_complete) == (
        {"final": "concern"}, 5, 5, True)
    if route == "settled":
        # A start after acceptance is denied, never charged.
        (late,) = _tool_results(main_requests[6])
        assert (late["is_error"], "assignment has ended" in _result_text(late)) == (True, True)


class _Endpoint(HostToolEndpoint):
    """The hook's view of an attempt; the shared MCP server is not under test here."""

    mcp_url, token = "http://127.0.0.1:9/mcp", "token"


async def test_policy_hook_charges_only_its_own_attempt_and_fails_closed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A retired attempt's hook cannot charge a newer attempt; acceptance and host defects deny, never allow.

    This drives the exact hook the SDK invokes; the real CLI journeys above prove readiness.
    """
    binding = HostToolBinding(deadline=clock.monotonic() + 30, accept=lambda value: {"final": value["verdict"]})
    backend = ClaudeBackend(model="opus")
    request = _hosted(binding)
    binding.configure_schema(_VERDICT)

    def invocation(request: AgentRequest) -> _Invocation:
        built: _Invocation = _Invocation.__value__(backend, request, *backend._options(tmp_path, request))  # noqa: SLF001
        return built

    read = _read("a.py")
    first, second = invocation(request), invocation(request)
    async with binding.attempt(_Endpoint) as one:
        first.serve(one)  # type: ignore[arg-type]  # the hook reads only HostToolEndpoint state
        assert await _decide(first.options, read) == {}
    async with binding.attempt(_Endpoint) as two:
        second.serve(two)  # type: ignore[arg-type]
        assert (_is_denied(await _decide(first.options, read)), binding.budget.charged, binding.authority_open) == (
            True, 1, True)
        # Host-served names are admitted by their own MCP call, never twice by the hook.
        assert await _decide(second.options, {"tool_name": "mcp__daydream__structured_output",
                                              "tool_input": {"verdict": "clean"}}) == {}
        assert binding.budget.charged == 1
        binding.admit("final", "structured_output", {"verdict": "clean"}, terminal=True)
        binding.submit("final", {"verdict": "clean"})
        binding.close_authority()
        assert (_is_denied(await _decide(second.options, read)), binding.budget.charged) == (True, 2)
    broken = HostToolBinding(deadline=clock.monotonic() + 30, accept=dict)
    broken.configure_schema(_VERDICT)
    third = invocation(_hosted(broken, prompt="x"))

    def unexpected(*_args: object, **_kwargs: object) -> None:
        raise RuntimeError("host defect")

    monkeypatch.setattr(broken, "admit", unexpected)
    async with broken.attempt(_Endpoint) as endpoint:
        third.serve(endpoint)  # type: ignore[arg-type]
        assert _is_denied(await _decide(third.options, read))
        assert broken.fatal_error is not None
        assert broken.fatal_error.code == "callback_failed"
