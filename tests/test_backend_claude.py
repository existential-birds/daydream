import asyncio
import hashlib
import itertools
import json
import shlex
import subprocess
import sys
import threading
from collections.abc import AsyncIterator
from contextlib import suppress
from pathlib import Path
from typing import TYPE_CHECKING, Any

import pytest
from claude_agent_sdk.types import ResultMessage

from daydream import clock
from daydream.backends import (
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
from daydream.prompts import grounding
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
    from claude_agent_sdk import ClaudeAgentOptions


@pytest.fixture
def patch_sdk(monkeypatch: pytest.MonkeyPatch) -> Any:
    def _patch(client_class: Any) -> None:
        patch_claude_sdk(monkeypatch, client_class)
    return _patch


def _capturing_backend(apply_patch: Any, **kwargs: Any) -> tuple[ClaudeBackend, dict[str, Any]]:
    """Patch the SDK with a capturing client and build a backend sharing its capture."""
    captured: dict[str, Any] = {}
    apply_patch(scripted_client(
        [MockAssistantMessage(content=[MockTextBlock(text="OK")]), MockResultMessage(total_cost_usd=0.01)],
        captured=captured,
    ))
    return ClaudeBackend(model="opus", **kwargs), captured


async def _run(backend: ClaudeBackend, cwd: Path, prompt: str, **kwargs: Any) -> list[Any]:
    return [event async for event in backend.execute(cwd, AgentRequest(prompt, **kwargs))]


async def test_claude_backend_injected_environment_reaches_sdk_options_and_policy(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    captured: dict[str, Any] = {}
    patch_claude_sdk(monkeypatch, scripted_client(
        [MockAssistantMessage(content=[MockTextBlock(text="OK")]), MockResultMessage()], captured=captured))
    execution = BackendExecutionInput.from_environment(
        {
            "HOME": str(tmp_path / "home"), "PATH": "/run/bin", "ANTHROPIC_API_KEY": "run-key",
            "DAYDREAM_FANOUT_CONCURRENCY": "4", "DAYDREAM_PI_RETRY_ATTEMPTS": "3",
        }, backend="claude",
    )
    backend = ClaudeBackend(model="opus", execution_input=execution)
    await _run(backend, tmp_path, "review")
    assert captured["options"].env["ANTHROPIC_API_KEY"] == "run-key"
    assert captured["options"].env["CLAUDE_CODE_DISABLE_BACKGROUND_TASKS"] == "1"
    assert backend.capabilities.fanout_concurrency == 4
    assert backend.capabilities.retry == RetryPolicy(3, 2.0, 120.0)
    assert backend.capabilities.host_tools and backend.capabilities.audit_root is None
    # The selection identity names the model, effort and pinned SDK, never the environment.
    identity = backend.bind_review_context(tmp_path)
    assert identity == ClaudeBackend(model="opus").bind_review_context(tmp_path / "other")
    assert identity != ClaudeBackend(model="sonnet").bind_review_context(tmp_path)


async def test_execute_early_close_interrupts_and_drains_before_disconnect(patch_sdk: Any) -> None:
    lifecycle: list[str] = []
    class EarlyCloseClient:
        def __init__(self, options: Any = None) -> None:
            self.options = options
        async def __aenter__(self) -> Any:
            return self
        async def __aexit__(self, *args: Any) -> None:
            lifecycle.append("disconnect")
        async def query(self, prompt: str) -> None:
            pass
        async def interrupt(self) -> None:
            lifecycle.append("interrupt")
        async def receive_response(self) -> AsyncIterator[Any]:
            yield MockAssistantMessage(
                content=[MockToolUseBlock(id="tool-1", name="Read", input={"file_path": "a.py"})]
            )
            lifecycle.append("terminal")
            yield MockResultMessage()
    patch_sdk(EarlyCloseClient)
    backend = ClaudeBackend(model="opus")
    event_stream = backend.execute(Path("/tmp"), AgentRequest("Review this"))
    async for event in event_stream:
        if isinstance(event, ToolStartEvent):
            break
    await event_stream.aclose()
    assert lifecycle == ["interrupt", "terminal", "disconnect"]
    assert backend._active_clients == set()  # noqa: SLF001 - the shutdown registry must not leak


async def test_error_result_raises_instead_of_clean_empty_result(patch_sdk: Any) -> None:
    """A billed SDK error raises after its native terminal and tool evidence."""
    usage = {"input_tokens": 10, "output_tokens": 5, "cache_read_input_tokens": 20,
             "cache_creation_input_tokens": 30}
    patch_sdk(
        scripted_client(
            [
                MockAssistantMessage(content=[MockTextBlock("Invalid API key · Fix external API key"),
                    MockToolUseBlock("read", "Read", {"file": "source.py"})], model="actual-model", usage=usage),
                MockUserMessage(content=[MockToolResultBlock("read", [  # type: ignore[arg-type]
                    {"type": "text", "text": "structured tool output"},
                ])]),
                MockResultMessage(total_cost_usd=0.02, is_error=True,
                    result="Invalid API key · Fix external API key", session_id="failed-session", usage=usage,
                    duration_ms=120, duration_api_ms=100, stop_reason="error"),
            ]
        )
    )
    backend = ClaudeBackend(model="opus")
    events = []
    with pytest.raises(ClaudeAgentError, match="Invalid API key"):
        async for event in backend.execute(Path("/tmp"), AgentRequest("Review this", persist_session=False)):
            events.append(event)
    total = next(e for e in events if isinstance(e, UsageEvent) and e.scope == "total")
    assert (total.usage.input_tokens, total.usage.output_tokens, total.usage.cached_tokens,
            total.usage.cache_creation_tokens, total.cost_usd, total.cost_source) == (60, 5, 20, 30, 0.02, "reported")
    tool_result = next(e for e in events if isinstance(e, ToolResultEvent))
    assert json.loads(tool_result.output) == [{"type": "text", "text": "structured tool output"}]
    result = next(e for e in events if isinstance(e, ResultEvent))
    assert (result.session_id, result.finish_reason, result.continuation) == ("failed-session", "error", None)
    assert (result.duration_ms, result.duration_api_ms) == (120, 100)


def test_unsupported_reasoning_effort_fails_at_construction() -> None:
    with pytest.raises(ValueError, match="does not support reasoning effort"):
        ClaudeBackend(model="opus", reasoning_effort="minimal")


_CALL_IDS = itertools.count()


def _is_denied(decision: Any) -> bool:
    return bool(decision.get("hookSpecificOutput", {}).get("permissionDecision") == "deny")


async def _decide(options: ClaudeAgentOptions, payload: Any) -> Any:
    # Mirror the SDK: run every registered hook; first deny wins.
    assert options.hooks is not None
    for matcher in options.hooks["PreToolUse"]:
        for hook in matcher.hooks:
            out = await hook(payload, f"call-{next(_CALL_IDS)}", {"signal": None})
            if _is_denied(out):
                return out
    return {}


async def test_audit_root_guard_allows_only_canonical_read_tools(patch_sdk: Any, tmp_path: Path) -> None:
    root = tmp_path / "audit root"
    clean = root / "clean"
    clean.mkdir(parents=True)
    inside = clean / "inside.py"
    inside.write_text("needle\n", encoding="utf-8")
    source = tmp_path / "source"
    source.mkdir()
    secret = source / "secret.txt"
    secret.write_text("secret\n", encoding="utf-8")
    outward = root / "escape"
    outward.symlink_to(source, target_is_directory=True)
    linked = root / "sub"
    linked.mkdir()
    (linked / "loop").symlink_to("..", target_is_directory=True)
    backend, captured = _capturing_backend(patch_sdk, audit_root=root, audit_outward_symlinks=frozenset({outward}))
    events = await _run(backend, root, "audit", read_only=True)
    options = captured["options"]
    request = next(event for event in events if isinstance(event, RequestEvent))
    assert request.controls.isolation == "audit_root" and request.controls.persist_session is False
    allowed = [
        {"tool_name": "StructuredOutput", "tool_input": {"result": {}}},
        {"tool_name": "Read", "tool_input": {"file_path": "clean/inside.py"}},
        {
            "tool_name": "Grep",
            "tool_input": {
                "pattern": "needle", "path": str(inside), "output_mode": "content", "-n": True, "head_limit": 5,
            },
        }, {"tool_name": "Glob", "tool_input": {"path": "clean", "pattern": "**/*.py"}},
    ]
    for payload in allowed:
        assert not _is_denied(await _decide(options, payload)), payload
    denied = [
        {}, {"tool_name": "Read", "tool_input": {}}, {"tool_name": "Read", "tool_input": {"file_path": 7}},
        {"tool_name": "Read", "tool_input": {"file_path": "../source/secret.txt"}},
        {"tool_name": "Read", "tool_input": {"file_path": str(clean / ".." / "clean" / "inside.py")}},
        {"tool_name": "Read", "tool_input": {"file_path": str(secret)}},
        {"tool_name": "Read", "tool_input": {"file_path": "escape/secret.txt"}},
        {"tool_name": "Read", "tool_input": {"file_path": "clean/inside.py", "pages": "1"}},
        {"tool_name": "Grep", "tool_input": {"pattern": "needle"}},
        {"tool_name": "Grep", "tool_input": {"pattern": "needle", "path": "clean"}},
        {"tool_name": "Grep", "tool_input": {"pattern": "needle", "path": str(secret)}},
        {"tool_name": "Grep", "tool_input": { "pattern": "needle", "path": str(inside), "output_mode": [], }},
        {"tool_name": "Grep", "tool_input": { "pattern": "needle", "path": str(inside), "output_mode": {}, }},
        {"tool_name": "Grep", "tool_input": {"pattern": "needle", "path": str(inside), "glob": "*"}},
        {"tool_name": "Glob", "tool_input": {"pattern": "clean/*.py"}},
        {"tool_name": "Glob", "tool_input": {"path": "clean", "pattern": "../*.py"}},
        {"tool_name": "Glob", "tool_input": {"path": "sub", "pattern": "loop/escape/*"}},
        {"tool_name": "Glob", "tool_input": {"path": "sub/loop/clean", "pattern": "*.py"}},
        {"tool_name": "Glob", "tool_input": {"path": "clean", "pattern": "C:\\*"}},
        {"tool_name": "Glob", "tool_input": {"path": "clean", "pattern": "\\\\server\\share"}},
        {"tool_name": "Bash", "tool_input": {"command": "cat ../source/secret.txt"}},
        {"tool_name": "Write", "tool_input": {"file_path": "x", "content": "x"}},
        {"tool_name": "Task", "tool_input": {}}, {"tool_name": "Skill", "tool_input": {}},
        {"tool_name": "mcp__server__read", "tool_input": {}}, {"tool_name": "FutureTool", "tool_input": {}},
    ]
    for payload in denied:
        assert _is_denied(await _decide(options, payload)), payload


async def test_audit_execute_rejects_unsafe_invocation_before_client(patch_sdk: Any, tmp_path: Path) -> None:
    """Unsafe audit calls fail before any client; a safe one is bound to the snapshot root's Git identity."""
    root = tmp_path / "audit"
    root.mkdir()
    other = tmp_path / "other"
    other.mkdir()
    backend, captured = _capturing_backend(patch_sdk, audit_root=root)
    unsafe_calls: list[tuple[Path, dict[str, Any]]] = [
        (other, {"read_only": True}),
        (root, {"read_only": False}),
        (root, {"read_only": True, "continuation": ContinuationToken(backend="claude", data={"session_id": "old"})}),
    ]
    for cwd, kwargs in unsafe_calls:
        with pytest.raises(ClaudeAgentError, match="audit isolation"):
            await _run(backend, cwd, "audit", **kwargs)
        assert "options" not in captured
    # Host tools need a fresh, nonpersistent read-only call; Improve's audit root never serves them.
    ordinary = ClaudeBackend(model="opus")
    host_refusals: list[tuple[ClaudeBackend, dict[str, Any]]] = [
        (backend, {"read_only": True, "persist_session": False}),
        (ordinary, {"read_only": True, "persist_session": False,
                    "continuation": ContinuationToken(backend="claude", data={"session_id": "old"})}),
        (ordinary, {"read_only": False, "persist_session": False}), (ordinary, {"read_only": True}),
    ]
    for refused_backend, kwargs in host_refusals:
        binding = HostToolBinding(deadline=clock.monotonic() + 30, accept=dict)
        with pytest.raises(ValueError, match="Claude host tools require"):
            await _run(refused_backend, root, "audit", output=HostToolOutput({"type": "object"}, binding), **kwargs)
        assert "options" not in captured and binding.calls == 0 and binding.schema is None
    with pytest.raises(ValueError, match="review instructions are served only with host tools"):
        await _run(ordinary, root, "audit", instructions="Assignment")
    # Only Claude has the snapshot-root tool boundary; the factory refuses every other audit backend.
    for name in ("codex", "pi", "antigravity"):
        with pytest.raises(AuditIsolationError) as refused:
            create_backend(name, audit_root=root)
        assert (refused.value.backend_name, refused.value.reason) == (name, "unsupported_backend")
    with pytest.raises(ValueError, match=r"Unknown backend: 'invalid'\. Expected one of: .*pi"):
        create_backend("invalid")
    # A safe audit pins every Git redirect to the snapshot root instead of ambient or source values.
    await _run(backend, root, "audit", read_only=True)
    env = captured["options"].env
    git_dir = root / ".git"
    assert {key: env[key] for key in ("PWD", "OLDPWD", "GIT_DIR", "GIT_WORK_TREE", "GIT_INDEX_FILE",
                                      "GIT_OBJECT_DIRECTORY", "GIT_COMMON_DIR", "GIT_ALTERNATE_OBJECT_DIRECTORIES",
                                      "GIT_CEILING_DIRECTORIES", "GIT_PREFIX")} == {
        "PWD": str(root), "OLDPWD": str(root), "GIT_DIR": str(git_dir), "GIT_WORK_TREE": str(root),
        "GIT_INDEX_FILE": str(git_dir / "index"), "GIT_OBJECT_DIRECTORY": str(git_dir / "objects"),
        "GIT_COMMON_DIR": str(git_dir), "GIT_ALTERNATE_OBJECT_DIRECTORIES": "",
        "GIT_CEILING_DIRECTORIES": str(tmp_path), "GIT_PREFIX": "",
    }


async def test_execute_registers_background_bash_guard(patch_sdk: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    """The one policy hook blocks background Bash in both profiles with foreground guidance.

    Foreground commands and non-Bash tools with the same key remain allowed; the read-only
    allowlist and the always-on catastrophic-command guard enforce each execution profile.
    The search helper is admitted only as the running interpreter's command the guidance names.
    """
    search = shlex.join((sys.executable, "-m", "daydream", "search"))
    # A quoted interpreter path with a space is one word of its family.
    spaced = shlex.join(("/opt/py env/bin/python", "-m", "daydream", "search"))
    monkeypatch.setattr("daydream.backends.policy.READ_ONLY_BASH_ALLOWLIST",
                        (*grounding.READ_ONLY_BASH_ALLOWLIST, spaced))
    profile_commands = {
        True: [
            ("git log --grep='fix|bug'", True), ("git log", True), ("git blame -L 10,10 src.py", True),
            ("git show 648a327 -- src.py", True), ("git diff HEAD~1 HEAD -- --output", True),
            (f"{search} symbol src --expand deps/pkg --reason 'trace caller'", True), (f"{spaced} symbol src", True),
            ("git ls-files -z --cached --others --exclude-standard -- src", True),
            ("cat foo(1).txt", True), ("ls -la", True),
            ("git commit -m x", False), ("git reset --hard HEAD", False), ("rm -rf build", False),
            ("cat foo\rrm x", False), (f"{search}-other symbol src", False),
            ("daydream search symbol src", False), ("/opt/py env/bin/python -m daydream search symbol src", False),
            (f"{search} symbol src > evidence.json", False), ("git status && rm x", False),
            ("cat f | tee g", False), ("git log; rm x", False), ("echo $(rm x)", False),
            ('git log "$(rm x)"', False), ('git log "`rm x`"', False), ("git log '$(literal)'", True),
            ("git log foo# > status.txt", False), ("cat < README.md", False),
            ("git diff --output=diff.patch", False), ("git log --output log.txt", False), ("(rm x)", False),
            ("git log\nrm x", False), ("git log 'unclosed", False), ("git logfoo", False), ("", False),
        ],
        False: [
            ("find / -name y", False), ("grep -r pattern /", False), ("rm --force --recursive /", False),
            ("rm -f -r /", False), ("rm -Rf /", False), ("rm -i -r /*", False), ("rm -rf foo /", False),
            ("cd / && rm -rf --no-preserve-root /", False), ("echo ok || find / -name y", False),
            ("ls; grep -r pattern /", False), ("set -e\nrm -rf /", False),
            ("sudo -u root -n rm -rf /", False),
            ("env -i FOO=1 grep -r pattern /", False), ("LC_ALL=C FOO='a b' find / -name y", False),
            ("nice -n 10 rm -rf --no-preserve-root /", False), ("time -p grep -r pattern /", False),
            ("command -p find / -name y", False), ("exec -c -a sh rm -rf /", False),
            ("cd / && sudo env FOO=1 nice -10 rm -rf /", False), ('grep -r "a; b\nc" /', False),
            ("rm -rf /home/user/tmp", True), ("grep / file.txt", True),
            ("find core/osprey-tui -name agent.rs", True), ('sudo echo "rm -rf /"', True),
            ("rm -rf build && cd /", True), ("grep foo bar && cd /", True),
            ('git commit -m "fix\nfind / is blocked"', True), ("git diff | grep /", True),
            ("xargs grep /", True), ("command -v find /", True),
            ("sudo -r role rm /", True), ("env -C / rm -rf build", True),
        ],
    }
    # The read-only profile covers every tool and fails closed on mutating, unknown or malformed calls.
    read_only_payloads: list[tuple[Any, bool]] = [
        ({"tool_name": "Read", "tool_input": {"file_path": "x"}}, True),
        ({"tool_name": "Write", "tool_input": {"file_path": "x", "content": "y"}}, False),
        ({"tool_name": "FutureMutator", "tool_input": {}}, False), ({"tool_name": "Bash"}, False),
        ({"tool_name": "Bash", "tool_input": "malformed"}, False), (None, False),
    ]
    for read_only, commands in profile_commands.items():
        backend, captured = _capturing_backend(patch_sdk)
        await _run(backend, Path("/tmp"), "Go", read_only=read_only)
        options = captured["options"]
        env = options.env
        assert env["CLAUDE_CODE_DISABLE_BACKGROUND_TASKS"] == "1"
        expected_ms = str(int(TEST_WALL_BUDGET_S * 1000))
        assert env["BASH_DEFAULT_TIMEOUT_MS"] == expected_ms
        assert env["BASH_MAX_TIMEOUT_MS"] == expected_ms
        payloads = [({"tool_name": "Bash", "tool_input": {"command": command}}, allowed)
                    for command, allowed in commands] + (read_only_payloads if read_only else [])
        for payload, allowed in payloads:
            response = await _decide(options, payload)
            assert _is_denied(response) is (not allowed), (read_only, payload)
            if not allowed and isinstance(payload, dict) and isinstance(payload.get("tool_input"), dict) and (
                    payload["tool_name"] == "Bash" and payload["tool_input"].get("command")):
                reason = response["hookSpecificOutput"]["permissionDecisionReason"]
                assert ("read-only guard" if read_only else "dangerous command blocked") in reason, payload
        background = await _decide(
            options, {"tool_name": "Bash", "tool_input": {"command": "git status", "run_in_background": True}})
        assert _is_denied(background)
        reason = background["hookSpecificOutput"]["permissionDecisionReason"]
        assert "background command blocked" in reason and "foreground" in reason
        assert _is_denied(await _decide(options, {"tool_name": "Bash", "tool_input": {"command": "git status &"}}))
        for allowed_payload in (
            {"tool_name": "Bash", "tool_input": {"command": "git status", "run_in_background": False}},
            {"tool_name": "Bash", "tool_input": {"command": "git status"}},
            {"tool_name": "Read", "tool_input": {"file_path": "x", "run_in_background": True}},
        ):
            assert await _decide(options, allowed_payload) == {}, allowed_payload
        # Malformed calls are denied rather than allowed: a raising or unsure hook would fail open.
        for malformed in ({"tool_name": "Bash", "tool_input": {"run_in_background": True}}, "garbage", None):
            assert _is_denied(await _decide(options, malformed)), malformed


async def test_sdk_conversation_records_native_tools_usage_and_resumed_request(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The SDK stream owns StructuredOutput suppression, partial usage and request provenance together."""
    monkeypatch.delenv("DAYDREAM_FANOUT_CONCURRENCY", raising=False)
    target = (tmp_path / "model cwd with spaces").resolve()
    target.mkdir()
    (target / "source.py").write_text("SOURCE_CANARY\n")
    captured: dict[str, Any] = {}
    client = scripted_client(
        [
            MockAssistantMessage(
                content=[
                    MockThinkingBlock("Inspect the file"),
                    MockTextBlock("Checking"),
                    MockToolUseBlock("read", "Read", {"file": "source.py"}),
                    MockToolUseBlock("schema", "StructuredOutput", {"issues": []}),
                ],
                model="sdk-model",
                message_id="initial",
            ),
            MockUserMessage(
                content=[MockToolResultBlock("read", "file contents"), MockToolResultBlock("schema", '{"issues":[]}')]
            ),
            MockAssistantMessage(
                content=[MockTextBlock("Partial")], model="sdk-model", message_id="partial", usage={"input_tokens": 100}
            ),
            MockResultMessage(
                total_cost_usd=None,
                usage={"input_tokens": 100, "output_tokens": 50},
                structured_output={"issues": []},
                session_id="native-session",
            ),
        ],
        captured=captured,
    )

    class ObservingClient(client):  # type: ignore[misc,valid-type]
        async def query(self, prompt: str) -> None:
            await super().query(prompt)
            assert Path(self.options.cwd) == target
            assert (Path(self.options.cwd) / "source.py").read_text() == "SOURCE_CANARY\n"
            captured["prompt_sha256"] = hashlib.sha256(prompt.encode()).hexdigest()

    patch_claude_sdk(monkeypatch, ObservingClient)
    backend = ClaudeBackend(model="opus", reasoning_effort="max")
    assert backend.capabilities.fanout_concurrency == 8
    prompt = "Inspect the committed source only."
    first = await _run(backend, target, prompt, output=JsonOutput({"type": "object"}))
    options = captured["options"]
    assert options.effort == "max" and options.permission_mode == "bypassPermissions"
    assert options.allowed_tools == ["Read", "Write", "Edit", "Bash", "Glob", "Grep"]
    assert options.output_format == {"type": "json_schema", "schema": {"type": "object"}}
    assert captured["prompt_sha256"] == hashlib.sha256(prompt.encode()).hexdigest()
    request = next(event for event in first if isinstance(event, RequestEvent))
    assert (request.controls.native_schema, request.controls.resumed, request.controls.host_tools) == (
        False, False, False)
    first_result = next(event for event in first if isinstance(event, ResultEvent))
    assert first_result.structured_output == {"issues": []}
    token = first_result.continuation
    assert token is not None and token.data["session_id"] == "native-session" and token.backend == "claude"
    assert [event.text for event in first if isinstance(event, TextEvent)] == ["Checking", "Partial"]
    assert [(event.id, event.name, event.input) for event in first if isinstance(event, ToolStartEvent)] == [
        ("read", "Read", {"file": "source.py"}),
    ]
    assert [(event.id, event.output, event.is_error) for event in first if isinstance(event, ToolResultEvent)] == [
        ("read", "file contents", False),
    ]
    assert [event.message_id for event in first if isinstance(event, TurnEndEvent)] == ["initial", "partial"]
    # Partial per-message usage emits no turn usage; the terminal total keeps unknown values unknown.
    assert [event.scope for event in first if isinstance(event, UsageEvent)] == ["total"]
    total = next(event for event in first if isinstance(event, UsageEvent))
    assert (total.usage.input_tokens, total.usage.output_tokens, total.cost_usd, total.cost_source) == (
        100, 50, None, None)
    patch_claude_sdk(
        monkeypatch,
        scripted_client(
            [
                MockAssistantMessage(
                    content=[MockTextBlock("Fixed")], model="sdk-model", message_id="billed",
                    usage={"input_tokens": 10, "output_tokens": 5, "cache_read_input_tokens": 20,
                           "cache_creation_input_tokens": 30},
                ),
                MockResultMessage(
                    total_cost_usd=0.02, session_id="native-session",
                    duration_ms=120, duration_api_ms=100, stop_reason="end_turn",
                    usage={"input_tokens": 10, "output_tokens": 5, "cache_read_input_tokens": 20,
                           "cache_creation_input_tokens": 30},
                ),
            ],
            captured=captured,
        ),
    )
    second = await _run(backend, target, "Apply the fix", continuation=token)
    request = next(event for event in second if isinstance(event, RequestEvent))
    assert request.controls.resumed and request.session_id == "native-session"
    assert captured["options"].resume == "native-session" and backend._active_clients == set()  # noqa: SLF001
    turn = next(event for event in second if isinstance(event, UsageEvent) and event.scope == "turn")
    assert (turn.message_id, turn.model_name, turn.usage.input_tokens, turn.usage.output_tokens,
            turn.usage.cache_creation_tokens) == ("billed", "sdk-model", 60, 5, 30)
    terminal = next(event for event in second if isinstance(event, ResultEvent))
    assert (terminal.session_id, terminal.finish_reason, terminal.duration_ms, terminal.duration_api_ms) == (
        "native-session", "end_turn", 120, 100,
    )

    # A foreign token starts cold and an unpersisted session mints no continuation.
    patch_claude_sdk(monkeypatch, scripted_client([
        MockAssistantMessage(content=[MockTextBlock("Partial")], usage={"input_tokens": 100}),
        MockResultMessage(total_cost_usd=0.001, session_id="sess-9", usage={"input_tokens": 100}),
    ], captured=captured))
    foreign = ContinuationToken(backend="codex", data={"thread_id": "th-1", "session_id": "foreign-session"})
    third = await _run(backend, target, "Review", continuation=foreign, persist_session=False, output=TextOutput())
    assert captured["options"].resume is None and captured["options"].output_format is None
    assert next(event for event in third if isinstance(event, ResultEvent)).continuation is None
    request = next(event for event in third if isinstance(event, RequestEvent))
    assert (request.controls.native_schema, request.controls.persist_session) == (None, False)


async def test_claude_reports_selected_native_model_usage(monkeypatch: pytest.MonkeyPatch) -> None:
    """Per-model totals keep provider attribution without becoming extra billing."""
    terminal = ResultMessage(
        subtype="success", duration_ms=10, duration_api_ms=8, is_error=False, num_turns=1,
        session_id="session", model_usage={
            "provider-model": {"inputTokens": 10, "outputTokens": 5, "cacheReadInputTokens": 20,
                               "cacheCreationInputTokens": 30, "webSearchRequests": 0, "costUSD": 0.02,
                               "contextWindow": 1000, "maxOutputTokens": 100,
                               "canonicalModel": "actual-model", "provider": "bedrock"},
        },
    )
    monkeypatch.setattr("daydream.backends.claude.ClaudeSDKClient", scripted_client([terminal]))
    events = await _run(ClaudeBackend("requested-model"), Path("/tmp"), "prompt")
    total = next(e for e in events if isinstance(e, UsageEvent))
    assert total.models is not None and total.provider_name == "bedrock"
    usage = total.models["actual-model"]
    assert (usage.input_tokens, usage.cached_tokens, usage.cache_creation_tokens) == (60, 20, 30)
    result = next(e for e in events if isinstance(e, ResultEvent))
    assert (result.model_name, result.provider_name) == ("actual-model", "bedrock")


# --- Host tools through the real bundled CLI and an offline loopback provider ---

_LOOKUP = {"type": "object", "properties": {"path": {"type": "string", "maxLength": 64}},
           "required": ["path"], "additionalProperties": False}
_BATCH = {"type": "object", "properties": {"note": {"type": "string"}}, "required": ["note"],
          "additionalProperties": False}
_VERDICT = {"type": "object", "properties": {"verdict": {"type": "string", "enum": ["clean", "concern"]}},
            "required": ["verdict"], "additionalProperties": False}
_HOST_NAMES = ["mcp__daydream__review_admit", "mcp__daydream__review_source", "mcp__daydream__structured_output"]


def _host_binding(repo: Path, ledger: BudgetLedger, installed: list[Any]) -> HostToolBinding:
    """A binding whose lookup serves exact committed Git bytes and whose admissions are recorded."""
    def lookup(arguments: dict[str, Any]) -> dict[str, Any]:
        shown = subprocess.run(["git", "show", f"HEAD:{arguments['path']}"], cwd=repo, capture_output=True, check=True)
        return {"path": arguments["path"], "content": shown.stdout.decode()}

    def admit(value: dict[str, Any]) -> dict[str, Any]:
        installed.append(value)
        return {"admitted": len(installed)}

    def accept(value: dict[str, Any]) -> dict[str, Any]:
        installed.append(value)
        return {"final": value["verdict"]}

    return HostToolBinding(budget=ledger, accept=accept, host_tools={
        "review_source": HostTool(_LOOKUP, lookup), "review_admit": HostTool(_BATCH, admit, mutating=True)})


def _hosted(binding: HostToolBinding, instructions: str) -> AgentRequest:
    return AgentRequest("Inspect", output=HostToolOutput(_VERDICT, binding), read_only=True, persist_session=False,
                        instructions=instructions)


def _tool_results(request: dict[str, Any]) -> list[dict[str, Any]]:
    content = request["messages"][-1]["content"]
    return [block for block in content if isinstance(block, dict) and block.get("type") == "tool_result"]


def _result_text(block: dict[str, Any]) -> str:
    content = block["content"]
    return content if isinstance(content, str) else "".join(part.get("text", "") for part in content)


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
    conversations: dict[str, int] = {}
    sibling_started, sibling_closed, sibling_release = asyncio.Event(), threading.Event(), threading.Event()
    loop = asyncio.get_running_loop()

    def respond(body: dict[str, Any]) -> Turn:
        system = json.dumps(body.get("system"))
        (role,) = [role for role in ("MAIN", "SIBLING", "FAILING") if role in system]
        step = conversations[role] = conversations.get(role, 0) + 1
        if role == "SIBLING":
            loop.call_soon_threadsafe(sibling_started.set)
            if route == "failed":
                # Hold the first response until sibling cancellation completes so it cannot race turn completion.
                sibling_release.wait(60)
            return tool("other", "mcp__daydream__review_source", {"path": "source.py"}) if step == 1 else Turn(
                text="stopped")
        if role == "FAILING":
            return tool("missing-1", "mcp__daydream__review_source", {"path": "missing.py"}) if (
                step == 1) else Turn(text="stopped")
        if step == 2:
            # The main conversation continues only after its sibling is fully closed.
            assert sibling_closed.wait(60)
        script = [
            tool("look", "mcp__daydream__review_source", {"path": "source.py"}),
            # The CLI refuses an unoffered tool before PreToolUse; a denied Bash reaches the policy hook.
            tool("write", "Write", {"file_path": "x", "content": "y"}) if route == "failed"
            else tool("wipe", "Bash", {"command": "rm -rf /"}),
            tool("batch", "mcp__daydream__review_admit", {"note": "first batch"}),
            tool("invalid", "mcp__daydream__structured_output", {"verdict": "maybe"}),
            tool("final", "mcp__daydream__structured_output", {"verdict": "concern"}),
            *([Turn(error_status=400)] if route == "failed" else [
                tool("late", "mcp__daydream__review_source", {"path": "source.py"}), Turn(text="done")]),
        ]
        return script[min(step, len(script)) - 1]

    provider = LoopbackProvider(respond)
    environment = claude_cli_env(monkeypatch, provider, tmp_path / "home")
    backend = ClaudeBackend(model=MODEL, execution_input=BackendExecutionInput.from_environment(
        environment, backend="claude"))
    captured: list[ClaudeAgentOptions] = []
    authority_at_disconnect: list[bool] = []
    interrupted: list[Any] = []
    other = _host_binding(repo, BudgetLedger("sibling", deadline=clock.monotonic() + 60, limit=8), [])

    class Recording(claude_backend.ClaudeSDKClient):  # type: ignore[misc,name-defined]
        def __init__(self, *, options: ClaudeAgentOptions, **kwargs: Any) -> None:
            captured.append(options)
            super().__init__(options=options, **kwargs)

        async def interrupt(self) -> None:
            interrupted.append(self.options.system_prompt)
            await super().interrupt()

        async def disconnect(self) -> None:
            if self.options.system_prompt == "SIBLING assignment":
                authority_at_disconnect.append(other.authority_open)
            await super().disconnect()

    monkeypatch.setattr(claude_backend, "ClaudeSDKClient", Recording)
    installed: list[Any] = []
    ledger = BudgetLedger("host", deadline=clock.monotonic() + 60, limit=8)
    binding = _host_binding(repo, ledger, installed)

    async def sibling() -> None:
        stream = backend.execute(repo, _hosted(other, "SIBLING assignment"))
        try:
            if route == "settled":
                async for event in stream:
                    if isinstance(event, ToolStartEvent):
                        break
                await stream.aclose()
            else:
                async def consume() -> None:
                    async for _ in stream:
                        pass

                consumer = asyncio.create_task(consume())
                await sibling_started.wait()
                consumer.cancel()  # CancelledError reaches the adapter mid-stream, not GeneratorExit.
                with suppress(asyncio.CancelledError):
                    await consumer
        finally:
            sibling_release.set()
            sibling_closed.set()

    async def main() -> list[Any]:
        return await _run(backend, repo, "Review the captured source.", output=HostToolOutput(_VERDICT, binding),
                          read_only=True, persist_session=False,
                          instructions="MAIN assignment: review source.py with review_source.")

    with provider.serving():
        if route == "settled":
            events, _ = await asyncio.gather(main(), sibling())
            result = next(event for event in events if isinstance(event, ResultEvent))
            assert result.structured_output == {"final": "concern"} and binding.native_settled
            total = next(event for event in events if isinstance(event, UsageEvent) and event.scope == "total")
            assert total.usage.input_tokens
        else:
            outcomes = await asyncio.gather(main(), sibling(), return_exceptions=True)
            assert isinstance(outcomes[0], ClaudeAgentError) and "400" in str(outcomes[0])
            assert outcomes[1] is None and not binding.native_settled
            # An unexpected host callback failure is terminal: the conversation is interrupted
            # and the binding's own failure, not native completion, ends the invocation.
            failing = _host_binding(repo, BudgetLedger("failing", deadline=clock.monotonic() + 60), [])
            with pytest.raises(HostToolFatal) as failed:
                await _run(backend, repo, "Inspect", output=HostToolOutput(_VERDICT, failing), read_only=True,
                           persist_session=False, instructions="FAILING assignment")
            assert failed.value.code == "callback_failed" and failing.fatal_error is failed.value
            assert not failing.accepted and failing.cleanup_complete and "FAILING assignment" in interrupted
            # A registration fault leaves the model unstarted: no provider request is made.
            before = len(provider.requests)
            serve = claude_backend._Invocation.serve  # noqa: SLF001 - registration fault seam

            def misregistered(self: Any, endpoint: Any) -> None:
                serve(self, endpoint)
                self.options.mcp_servers["daydream"]["headers"] = {"Authorization": "Bearer wrong"}

            monkeypatch.setattr(claude_backend._Invocation, "serve", misregistered)  # noqa: SLF001
            unregistered = _host_binding(repo, BudgetLedger("broken", deadline=clock.monotonic() + 60), [])
            with pytest.raises(HostToolFatal) as refused:
                await _run(backend, repo, "Inspect", output=HostToolOutput(_VERDICT, unregistered), read_only=True,
                           persist_session=False)
            assert refused.value.code == "native_readiness" and len(provider.requests) == before
            assert unregistered.cleanup_complete and unregistered.calls == 0
    # The abandoned sibling revoked only its own attempt, before its client disconnected.
    assert authority_at_disconnect == [False]
    assert (other.authority_open, other.accepted, other.native_settled, other.cleanup_complete) == (
        False, False, False, True)

    main_requests = [request for request in provider.requests
                     if "MAIN assignment" in json.dumps(request.get("system"))]
    first = main_requests[0]
    # The first provider request already offers exactly the bound host schemas beside the inspection tools.
    offered = {item["name"]: item.get("input_schema") for item in first["tools"]}
    assert set(offered) == {"Bash", "Glob", "Grep", "Read", *_HOST_NAMES}
    assert [offered[name] for name in _HOST_NAMES] == [_BATCH, _LOOKUP, _VERDICT]
    looked_up, refused_start, admitted, invalid, final = (_tool_results(request)[0]
                                                          for request in main_requests[1:6])
    assert source in _result_text(looked_up) and not looked_up.get("is_error")
    assert refused_start["is_error"] and ("No such tool" if route == "failed" else "blocked") in _result_text(
        refused_start)
    assert '"admitted":1' in _result_text(admitted) and '"capacity"' in _result_text(admitted)
    assert invalid["is_error"] and 'at $["verdict"]: choose an allowed value' in _result_text(invalid)
    assert '"final":"concern"' in _result_text(final)
    # Every native start charged the one ledger: policy-denied, CLI-refused and rejected ones too.
    # A start after acceptance is denied, never charged.
    assert installed == [{"note": "first batch"}, {"verdict": "concern"}]
    assert (binding.accepted_result, binding.calls, ledger.charged, binding.cleanup_complete) == (
        {"final": "concern"}, 5, 5, True)
    if route == "settled":
        (late,) = _tool_results(main_requests[6])
        assert late["is_error"] and "assignment has ended" in _result_text(late)
    # Only exact host names are preapproved; strict MCP config excludes every other server.
    options = captured[0]
    assert set(options.allowed_tools) == {"Bash", "Glob", "Grep", "Read", *_HOST_NAMES}
    assert options.strict_mcp_config
    for name, tool_input, allowed in [
        ("mcp__daydream__other", {}, False), ("mcp__external__review_source", {}, False), ("Write", {}, False),
        ("Task", {}, False), ("Bash", {"command": "rm -rf /"}, False),
        ("Bash", {"command": "git status", "run_in_background": True}, False),
    ]:
        decision = await _decide(options, {"tool_name": name, "tool_input": tool_input})
        assert _is_denied(decision) is (not allowed), (name, tool_input)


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
    request = AgentRequest("Inspect", output=HostToolOutput(_VERDICT, binding), read_only=True,
                           persist_session=False)
    binding.configure_schema(_VERDICT)

    def invocation() -> Any:
        return claude_backend._Invocation(  # noqa: SLF001 - the SDK's hook callable
            backend, request, *backend._options(tmp_path, request))  # noqa: SLF001

    read = {"tool_name": "Read", "tool_input": {"file_path": "a.py"}}
    first, second = invocation(), invocation()
    async with binding.attempt(_Endpoint) as one:
        first.serve(one)
        assert await _decide(first.options, read) == {}
    async with binding.attempt(_Endpoint) as two:
        second.serve(two)
        assert _is_denied(await _decide(first.options, read))
        assert (binding.budget.charged, binding.authority_open) == (1, True)
        # Host-served names are admitted by their own MCP call, never twice by the hook.
        assert await _decide(second.options, {"tool_name": "mcp__daydream__structured_output",
                                              "tool_input": {"verdict": "clean"}}) == {}
        assert binding.budget.charged == 1
        binding.admit("final", "structured_output", {"verdict": "clean"}, terminal=True)
        binding.submit("final", {"verdict": "clean"})
        binding.close_authority()
        assert _is_denied(await _decide(second.options, read)) and binding.budget.charged == 2
    broken = HostToolBinding(deadline=clock.monotonic() + 30, accept=dict)
    broken.configure_schema(_VERDICT)
    third = claude_backend._Invocation(  # noqa: SLF001
        backend, AgentRequest("x", output=HostToolOutput(_VERDICT, broken), read_only=True, persist_session=False),
        *backend._options(tmp_path, request))  # noqa: SLF001

    def unexpected(*_args: Any, **_kwargs: Any) -> Any:
        raise RuntimeError("host defect")

    monkeypatch.setattr(broken, "admit", unexpected)
    async with broken.attempt(_Endpoint) as endpoint:
        third.serve(endpoint)  # type: ignore[arg-type]  # the hook reads only HostToolEndpoint state
        assert _is_denied(await _decide(third.options, read))
        assert broken.fatal_error is not None and broken.fatal_error.code == "callback_failed"
