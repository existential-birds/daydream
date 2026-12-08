"""CodexBackend public-stream decoding, argv/isolation, failure classification and recorded evidence."""

import asyncio
import json
import logging
import os
import shlex
import subprocess
import sys
from pathlib import Path
from typing import TYPE_CHECKING, Any, NoReturn, cast
from unittest.mock import MagicMock, patch

import pytest

from daydream import clock
from daydream.agent import run_agent
from daydream.agent_stream import Completed, InvalidStructuredOutput, Stopped
from daydream.backends import (
    AgentEvent,
    AgentRequest,
    BackendExecutionInput,
    ContinuationToken,
    DiagnosticEvent,
    JsonOutput,
    RequestEvent,
    ResultEvent,
    TextEvent,
    ThinkingEvent,
    ToolResultEvent,
    ToolStartEvent,
    TurnEndEvent,
    UsageEvent,
)
from daydream.backends.codex import CodexBackend, CodexError
from daydream.disposable_checkout import isolated_child_environment
from daydream.evidence.models import DaydreamPhase
from daydream.fix.verify import Claim
from daydream.git.models import GitError
from daydream.git.repo import GitRepo
from daydream.hooks import Hooks, ToolDecision
from daydream.host_tools import HostToolBinding
from daydream.output_schema import strict_model_schema
from daydream.retry import FailureClass, classify_failure
from daydream.review_budget import BudgetLedger, ReasonCode
from daydream.run_context import InteractionPolicy, RunContext, bind_run_context
from tests.harness.codex_replay import make_mock_process, make_mock_process_from_fixture
from tests.harness.fake_cli_process import FakeCliProcess, ImmediateStdout, _ObservedStdout
from tests.harness.git_helpers import git as _git
from tests.harness.process_replay import make_request, replay_process
from tests.harness.trajectory import make_recorder, read_trajectory

if TYPE_CHECKING:
    from collections.abc import Mapping

    from pydantic import JsonValue

_SPAWN = "daydream.backends.driver.asyncio.create_subprocess_exec"
_TERMINAL = {"type": "turn.completed", "usage": {"input_tokens": 10, "output_tokens": 5}}


def _codex(model: str = "fixture-model", environment: Mapping[str, str] | None = None) -> CodexBackend:
    execution = BackendExecutionInput.from_environment(os.environ if environment is None else environment,
                                                       backend="codex")
    return CodexBackend(model, execution_input=execution)


def _lines(*rows: dict[str, Any]) -> list[str]:
    return [json.dumps(row) for row in rows]


def _of[E](events: list[AgentEvent], kind: type[E]) -> list[E]:
    return [event for event in events if isinstance(event, kind)]


async def _run(rows: list[str] | str, prompt: str | AgentRequest = "p", backend: CodexBackend | None = None,
               cwd: Path = Path("/tmp")) -> list[AgentEvent]:
    process = make_mock_process_from_fixture(rows) if isinstance(rows, str) else make_mock_process(rows)
    events, _ = await replay_process(backend or _codex(), process, cwd, prompt)
    return events


def _command(command: str, output: str) -> dict[str, Any]:
    return {"type": "command_execution", "command": command, "status": "completed", "exit_code": 0,
            "aggregated_output": output}


def _branches(repo: Path) -> list[str]:
    return _git(repo, "for-each-ref", "--format=%(refname:lstrip=2)", "refs/heads").split()


def _raise(error: Exception) -> NoReturn:
    raise error


async def _collect(prompt: str, observed: list[AgentEvent]) -> None:
    """Drain one execution into *observed*, keeping what arrived before a failure."""
    async for event in _codex().execute(Path("/tmp"), make_request(prompt)):
        observed.append(event)  # noqa: PERF401 - events before the raise must survive it


async def test_malformed_mcp_tool_name_is_string_safe_and_diagnosed() -> None:
    null_tool = {"id": "null-tool", "type": "mcp_tool_call", "tool": None, "arguments": {"path": "api.py"}}
    mapping_tool = {"id": "mapping-tool", "type": "mcp_tool_call", "tool": {"token": "private-value"},
                    "arguments": {"path": "cli.py"}}
    events = await _run(_lines(
        {"type": "item.started", "item": null_tool},
        {"type": "item.completed", "item": {**null_tool, "result": {"content": None}}},
        {"type": "item.started", "item": mapping_tool},
        {"type": "item.completed", "item": {**mapping_tool, "result": {"content": []}}},
        {"type": "turn.completed", "usage": {}},
    ))
    starts, diagnostics = _of(events, ToolStartEvent), _of(events, DiagnosticEvent)
    assert [(event.id, event.name) for event in starts] == [("null-tool", "unknown"), ("mapping-tool", "unknown")]
    assert [(event.id, event.output) for event in _of(events, ToolResultEvent)] == [
        ("null-tool", ""), ("mapping-tool", "")]
    assert [(event.code, cast("dict[str, Any]", event.metadata["warnings"])["reasons"]) for event in diagnostics] == [
        ("codex_parser_coverage", {"tool_not_string": 1}), ("codex_parser_coverage", {"tool_not_string": 2})]
    assert events.index(diagnostics[0]) < events.index(starts[0])
    assert "private-value" not in repr(diagnostics)


def _change(item_id: str, changes: object, **item: object) -> dict[str, Any]:
    return {"type": "item.completed", "item": {"type": "file_change", "id": item_id, "changes": changes, **item}}


_ABCD = (("a", "add"), ("b", "update"), ("c", "delete"), ("d", "move"))


async def test_file_changes_preserve_native_shapes_and_correlate_patch_results(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Each native file_change shape becomes a correlated patch start/result pair."""
    update_b = {"/tmp/spike-repo/b.py": {"type": "update"}}
    rows = _lines(
        _change("map", {f"/tmp/spike-repo/{name}.py": {"type": kind} for name, kind in _ABCD}),
        _change("list", [{"path": "/tmp/spike-repo/e.py", "type": "add"}]),
        _change("empty", []),
        _change("null-status", {"/tmp/spike-repo/f.py": {"type": "update"}}, status=None),
        _change("declined", update_b, status="declined", stderr="sandbox denied write"),
        _change("failed", update_b, status="failed", stderr="patch: failed to apply hunk at b.py:12"),
        {"type": "item.completed", "item": {"type": "file_change", "id": "legacy", "file_path": "main.py",
                                            "action": "modified"}},
        {"type": "item.completed", "item": {"type": "file_change", "stderr": "x" * 100_000}},
        _TERMINAL,
    )
    with caplog.at_level(logging.WARNING, logger="daydream.backends.codex"):
        events = await _run(rows, "Edit")
    starts, results = _of(events, ToolStartEvent), _of(events, ToolResultEvent)
    assert [event.id for event in starts] == [event.id for event in results]
    assert [event.id for event in starts[:7]] == ["map", "list", "empty", "null-status", "declined", "failed",
                                                  "legacy"]
    b_change = {"changes": [{"path": "spike-repo/b.py", "kind": "update"}], "file": "spike-repo/b.py",
                "action": "update"}
    assert [event.input for event in starts] == [
        {"changes": [{"path": f"spike-repo/{name}.py", "kind": kind} for name, kind in _ABCD],
         "file": "unknown", "action": "modified"},
        {"changes": [{"path": "spike-repo/e.py", "kind": "add"}], "file": "spike-repo/e.py", "action": "add"},
        {"changes": [], "file": "unknown", "action": "modified"},
        {"changes": [{"path": "spike-repo/f.py", "kind": "update"}], "file": "spike-repo/f.py", "action": "update"},
        b_change, b_change,
        {"changes": [{"path": "main.py", "kind": "modified"}], "file": "main.py", "action": "modified"},
        {"file_change": {"stderr": "x" * 100_000}},
    ]
    assert [(event.status, event.is_error) for event in results] == [
        ("completed", False), ("completed", False), ("completed", False), ("completed", False),
        ("declined", True), ("failed", True), ("completed", False), (None, True)]
    assert [event.output for event in results[:7]] == [
        "add: spike-repo/a.py, update: spike-repo/b.py, delete: spike-repo/c.py, move: spike-repo/d.py",
        "add: spike-repo/e.py", "", "update: spike-repo/f.py",
        "File change declined by sandbox: update: spike-repo/b.py\nstderr: sandbox denied write",
        "update: spike-repo/b.py\nstderr: patch: failed to apply hunk at b.py:12", "modified: main.py",
    ]
    unparseable = results[-1].output
    assert (unparseable.startswith("unparseable file_change"), "unknown" in unparseable) == (True, False)
    assert len(unparseable) < 600
    assert "unmatched tool result" not in caplog.text


@pytest.mark.parametrize("final_text", ['{"issues": [1]}', ""], ids=["final-json", "empty-final"])
@pytest.mark.parametrize("staged", [False, True])
async def test_codex_schema_output_comes_only_from_the_final_agent_message(
    tmp_path: Path, staged: bool, final_text: str,  # noqa: FBT001
) -> None:
    """A usage-only turn.completed leaves the final message as the result; an empty one never reuses planning JSON."""
    schema: dict[str, JsonValue] = {"type": "object", "properties": {"issues": {"type": "array"}},
                                   "required": ["issues"]}
    rows = _lines(
        {"type": "thread.started", "thread_id": "empty-final"},
        {"type": "item.completed", "item": {"type": "agent_message", "text": '{"issues": []}'}},
        {"type": "item.completed", "item": {"type": "agent_message", "text": final_text}}, _TERMINAL)
    budget = BudgetLedger("stage", deadline=clock.monotonic() + 300, limit=40, start_floor=1) if staged else None
    with patch(_SPAWN, return_value=make_mock_process(rows)):
        outcome = await run_agent(_codex(), tmp_path, "review", phase=DaydreamPhase.REVIEW, output_schema=schema,
                                  require_full_schema=True, budget=budget,
                                  review_system_instructions="Assignment" if staged else None)
    if final_text:
        assert isinstance(outcome, Completed)
        assert outcome.output == {"issues": [1]}
    else:
        assert isinstance(outcome, InvalidStructuredOutput)
        assert outcome.reason == "missing_output"
    assert outcome.continuation is not None
    assert outcome.continuation.data == {"thread_id": "empty-final"}


async def test_partial_terminal_usage_never_invents_output_tokens() -> None:
    events = await _run("turn_completed_partial_usage.jsonl")
    turn = _of(events, UsageEvent)[0].usage
    assert (turn.input_tokens, turn.output_tokens) == (200, None)


@pytest.mark.parametrize(("read_only", "persist_session"), [(False, True), (True, True), (False, False)])
async def test_continuation_token_resumes_only_persisted_sessions(
    tmp_path: Path, read_only: bool, persist_session: bool,  # noqa: FBT001
) -> None:
    """A persisted call resumes its thread; an ephemeral one starts fresh. Both keep the schema as native output."""
    schema = strict_model_schema(Claim)
    persisted: dict[str, Any] = {}
    process = make_mock_process_from_fixture("simple_text.jsonl")

    async def spawn(*args: str, **_kwargs: object) -> MagicMock:
        persisted.update(json.loads(Path(args[args.index("--output-schema") + 1]).read_text()))
        return process

    token = ContinuationToken(backend="codex", data={"thread_id": "th_prev"})
    request = AgentRequest("Continue", JsonOutput(schema), continuation=token, read_only=read_only,
                           persist_session=persist_session)
    with patch(_SPAWN, side_effect=spawn) as mock_exec:
        events = [event async for event in _codex().execute(tmp_path, request)]
    argv = list(mock_exec.call_args.args)
    assert ("resume" in argv, "th_prev" in argv, "--ephemeral" in argv) == (
        persist_session, persist_session, not persist_session)
    recorded = _of(events, RequestEvent)[0]
    assert (recorded.controls.persist_session, recorded.controls.resumed, recorded.controls.native_schema) == (
        persist_session, persist_session, False)
    assert recorded.output_schema == schema == persisted
    assert recorded.session_id == ("th_prev" if persist_session else None)
    result = _of(events, ResultEvent)[0]
    assert result.session_id == "th_abc123"
    assert (result.continuation.data["thread_id"] if result.continuation else None) == (
        "th_abc123" if persist_session else None)


async def test_codex_read_only_runs_in_a_disposable_clone(
    linked_worktree: tuple[Path, Path], monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A clone mirrors HEAD, index, tracked edits and untracked files without origin or the ignored venv;
    prompts are rebound and the clone is removed without changing the source."""
    _main, source = linked_worktree
    (source / "services/taste/parser.go").write_text("package taste\n\n// caller staged\nfunc CallerStaged() {}\n")
    _git(source, "add", "services/taste/parser.go")
    lexer, notes = source / "services/taste/lexer.go", source / "notes.md"
    lexer.write_text("package taste\n\n// caller unstaged\nfunc CallerUnstaged() {}\n")
    notes.write_text("untracked caller note\n")
    (source / ".gitignore").write_text(".venv/\n")
    interpreter = source / ".venv" / "bin" / "python"
    interpreter.parent.mkdir(parents=True)
    interpreter.symlink_to(sys.executable)
    helper = shlex.join((str(interpreter), "-m", "daydream", "search"))
    monkeypatch.setattr("daydream.prompts.grounding.DAYDREAM_SEARCH_COMMAND", helper)
    source_state = (GitRepo(source).head_sha(), GitRepo(source).staged_patch(), lexer.read_text(), notes.read_text())
    seen: dict[str, Any] = {}
    process = make_mock_process_from_fixture("simple_text.jsonl")

    async def fake_exec(*args: str, **_kwargs: object) -> MagicMock:
        clone = Path(args[args.index("--cd") + 1])
        repo = GitRepo(clone)
        seen.update(args=list(args), clone=clone, remote=repo.remote_url(), venv=(clone / ".venv").exists(),
                    branches=_branches(clone), state=(repo.head_sha(), repo.staged_patch(),
                                                      (clone / "services/taste/lexer.go").read_text(),
                                                      (clone / "notes.md").read_text()))
        repo.update_refs({"refs/heads/clone-only": repo.head_sha()})  # never reaches the source repository
        return process

    prompt = f"Audit repository at {source}\nSearch with `{helper} 'literal' services`"
    with patch(_SPAWN, fake_exec):
        events = [event async for event in _codex().execute(source, make_request(prompt, read_only=True))]
    clone, argv = seen["clone"], seen["args"]
    assert (argv[argv.index("--sandbox") + 1], clone != source, clone.exists()) == ("read-only", True, False)
    assert (seen["state"], seen["remote"], seen["venv"], seen["branches"]) == (
        source_state, None, False, _branches(source))
    assert {"main", "feature"} <= set(seen["branches"])
    written = process.stdin.write.call_args.args[0]
    assert written.decode() == f"Audit repository at {clone}\nSearch with `{helper} 'literal' services`"
    request = _of(events, RequestEvent)[0]
    assert request.prompt.encode() == written
    assert (request.controls.read_only, request.controls.isolation, request.controls.native_schema) == (
        True, "clone", None)
    result = _of(events, ResultEvent)[0]  # the native session stays observable, but its deleted cwd cannot resume
    assert (result.session_id, result.continuation) == ("th_abc123", None)
    assert ("clone-only" in _branches(source), interpreter.exists()) == (False, True)


async def test_overlapping_read_only_calls_share_one_clone_and_full_access_runs_in_place(
    linked_worktree: tuple[Path, Path],
) -> None:
    _main, source = linked_worktree
    arrived: list[Path] = []
    both_started = asyncio.Event()

    async def overlapping_exec(*args: str, **_kwargs: object) -> MagicMock:
        arrived.append(Path(args[args.index("--cd") + 1]))
        if len(arrived) == 2:
            both_started.set()
        await asyncio.wait_for(both_started.wait(), timeout=30)
        return make_mock_process_from_fixture("simple_text.jsonl")

    backend = _codex()

    async def audit() -> list[AgentEvent]:
        return [event async for event in backend.execute(source, make_request("Audit", read_only=True))]

    with patch(_SPAWN, overlapping_exec):
        await asyncio.gather(audit(), audit())
    assert (len(arrived), arrived[0] == arrived[1], arrived[0].exists()) == (2, True, False)
    process = make_mock_process_from_fixture("simple_text.jsonl")
    events, full_access = await replay_process(_codex(), process, source, "p")
    argv = list(full_access.call_args.args)
    assert (argv[argv.index("--sandbox") + 1], argv[argv.index("--cd") + 1]) == ("danger-full-access", str(source))
    assert _of(events, RequestEvent)[0].controls.isolation is None


@pytest.mark.parametrize("operation", ["clone", "update-ref"])
async def test_codex_read_only_preparation_failure_is_fail_closed(
    linked_worktree: tuple[Path, Path], monkeypatch: pytest.MonkeyPatch, operation: str,
) -> None:
    _main, source = linked_worktree
    (source / "services" / "taste" / "parser.go").write_text("package taste\n\n// staged\nfunc S() {}\n")
    _git(source, "add", "services/taste/parser.go")
    before = (GitRepo(source).head_sha(), GitRepo(source).staged_patch())
    run = GitRepo.run
    monkeypatch.setattr(GitRepo, "run", lambda self, *args, **kwargs: _raise(GitError(f"{operation} failure"))
                        if args[0] == operation else run(self, *args, **kwargs))
    stream = _codex().execute(source, make_request("Audit", read_only=True))
    with patch(_SPAWN) as spawn, pytest.raises(CodexError, match="failed to create disposable read-only") as failure:
        await anext(stream)
    assert isinstance(failure.value.__cause__, GitError)
    assert (GitRepo(source).head_sha(), GitRepo(source).staged_patch()) == before
    spawn.assert_not_called()


@pytest.mark.parametrize(("options", "error", "match"), [
    ({"read_only": True, "continuation": True}, CodexError, "cannot be resumed"),
    ({"host_tools": True}, ValueError, "fresh read-only invocation"),
    ({"host_tools": True, "read_only": True, "continuation": True}, ValueError, "fresh read-only invocation"),
    ({"review_instructions": "policy"}, ValueError, "only with host tools"),
])
async def test_unsupported_invocations_start_nothing(
    linked_worktree: tuple[Path, Path], options: dict[str, Any], error: type[Exception], match: str,
) -> None:
    """A read-only resume would reuse a deleted clone cwd; host tools require a fresh read-only call."""
    _main, source = linked_worktree
    binding = HostToolBinding(deadline=clock.monotonic() + 30, accept=lambda value: value)
    token = ContinuationToken("codex", {"thread_id": "th_prev"})
    arguments = {**options, **({"host_tools": binding} if "host_tools" in options else {}),
                 **({"continuation": token} if "continuation" in options else {})}
    request = make_request("Review", output_schema={"type": "object"}, **arguments)
    with patch(_SPAWN) as spawn, pytest.raises(error, match=match):
        await anext(_codex().execute(source, request))
    assert (spawn.call_count, binding.schema) == (0, None)


async def test_codex_prices_from_the_captured_environment_only(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Injected execution inputs resolve the captured HOME's price table; ambient files never leak in."""
    run_home = tmp_path / "run-home"
    (run_home / ".daydream").mkdir(parents=True)
    (run_home / ".daydream/prices.toml").write_text('[prices."captured-model"]\ninput = 4.0\noutput = 5.0\n')
    hostile = tmp_path / "ambient.toml"
    hostile.write_text('[prices."captured-model"]\ninput = 40.0\noutput = 50.0\n'
                       '[prices."ambient-model"]\ninput = 100.0\noutput = 200.0\n')
    monkeypatch.setenv("DAYDREAM_PRICES_FILE", str(hostile))
    rows = _lines({"type": "item.completed", "item": {"type": "agent_message", "text": "ok"}},
                  {"type": "turn.completed", "usage": {"input_tokens": 1_000_000, "output_tokens": 1_000_000}})
    costs = []
    for model, environment in (("captured-model", {"DAYDREAM_PRICES_FILE": "", "HOME": str(run_home)}),
                               ("ambient-model", {"PATH": "/run/bin"})):
        usage = _of(await _run(rows, backend=_codex(model, environment)), UsageEvent)
        costs.append([(event.cost_source, event.cost_usd) for event in usage])
    assert costs == [[("estimated", pytest.approx(9.0))], [("estimated", None)]]


async def test_idless_completions_consume_each_start_once(caplog: pytest.LogCaptureFixture) -> None:
    """Idless starts pair with completions in FIFO order; an extra completion is a deterministic orphan."""
    raw = '/bin/zsh -lc "ls -la"'
    rows = _lines(
        {"type": "item.started", "item": {"type": "command_execution", "command": "echo one"}},
        {"type": "item.started", "item": {"type": "command_execution", "command": raw}},
        {"type": "item.completed", "item": _command("echo one", "one")},
        {"type": "item.completed", "item": _command(raw, "ls")},
        {"type": "item.completed", "item": _command(raw, "ls (dup)")}, _TERMINAL)
    with caplog.at_level(logging.WARNING, logger="daydream.backends.codex"):
        events = await _run(rows)
    starts = _of(events, ToolStartEvent)
    assert [start.input["command"] for start in starts] == ["echo one", "ls -la"]
    assert [result.id for result in _of(events, ToolResultEvent)] == [start.id for start in starts] + [
        "codex-unmatched-0"]
    assert [r.getMessage() for r in caplog.records if r.levelno >= logging.WARNING] == [
        "codex parser warning: unmatched tool result"]


async def test_tool_supervisor_sees_cd_stripped_display_variant() -> None:
    """Supervisor ^make rules inspect the decoded, cd-stripped command, so a cd prefix cannot evade them."""
    raw = "/bin/zsh -lc cd /home/user/project && make test"
    rows = _lines({"type": "item.started", "item": {"type": "command_execution", "command": raw}},
                  {"type": "item.completed", "item": _command(raw, "ok")}, _TERMINAL)
    seen: list[tuple[str, str]] = []

    def supervisor(tool_name: str, tool_input: Mapping[str, Any], phase: DaydreamPhase) -> ToolDecision:
        del phase
        seen.append((tool_name, str(tool_input.get("command", ""))))
        return ToolDecision(veto=seen[-1][1].startswith("make"), reason="^make deny")

    with (bind_run_context(RunContext(InteractionPolicy(), hooks=Hooks(tool_supervisor=supervisor))),
          patch(_SPAWN, return_value=make_mock_process(rows))):
        outcome = await run_agent(_codex(), Path("/tmp"), "run", phase=DaydreamPhase.REVIEW)
    assert seen == [("shell", "make test")]
    assert isinstance(outcome, Stopped)
    assert outcome.stop.code is ReasonCode.POLICY_VETO


async def test_issue1124_stored_commands_are_replayable() -> None:
    """ToolStartEvent.input['command'] is the exact -lc argument, or the raw command when it cannot unwrap."""
    events = await _run("issue1124_unwrap.jsonl", "Run the commands")
    assert {event.id: event.input["command"] for event in _of(events, ToolStartEvent)} == {
        "cmd_1": "awk '{print $1}' file.txt", "cmd_2": 'echo "hi" and $HOME', "cmd_3": "echo $(date)",
        "cmd_4": "echo line1\nline2", "cmd_5": "cat <<EOF\nhello\nEOF", "cmd_6": 'python -c "print(1)"',
        "cmd_7": "/bin/zsh -lc 'unbalanced", "cmd_8": "make test", "cmd_9": '/bin/zsh -lc "cmd" extra_arg',
        "cmd_10": "/bin/zsh -lc", "cmd_11": "echo 'hello world'",
    }


_CAPACITY = "Selected model is at capacity. Please try a different model."


@pytest.mark.parametrize(("error", "expected"), [
    ({"message": _CAPACITY}, FailureClass.SERVER_ERROR),
    ({"message": "Try again later", "codex_error_info": "server_overloaded"}, FailureClass.SERVER_ERROR),
    ({"message": "Try again later", "code": "server_overloaded"}, FailureClass.SERVER_ERROR),
    ({"message": "Invalid API key", "codex_error_info": "server_overloaded"}, None),
    *[({"message": _CAPACITY, "code": code}, None)
      for code in ("unauthorized", "schema_validation", "tool_policy", "unknown_error")],
    ({"message": "The model has capacity planning advice."}, None),
    ({"message": "Try again later", "code": {"server_overloaded": True}}, None),
    ({"message": "authentication required. Run `codex login` to authenticate."}, FailureClass.AUTH_CONFIG),
])
async def test_public_turn_failure_preserves_metadata_and_normalizes_only_overload(
    error: dict[str, Any], expected: FailureClass | None,
) -> None:
    """Public turn.failed admits capacity retries only; unknown and permanent failures never retry."""
    with pytest.raises(CodexError) as failure:
        await _run(_lines({"type": "turn.failed", "error": error}))
    decision = classify_failure(failure.value)
    assert (decision.retries_allowed, failure.value.error_metadata, str(failure.value)) == (
        expected is FailureClass.SERVER_ERROR, error, error["message"])
    assert expected is None or decision.failure_class is expected


async def test_public_overload_after_completion_cannot_replay_completed_work() -> None:
    with pytest.raises(CodexError) as failure:
        await _run(_lines({"type": "turn.completed", "usage": {}},
                          {"type": "turn.failed", "error": {"message": "busy", "code": "server_overloaded"}}))
    assert classify_failure(failure.value).retries_allowed is False


def test_codex_authentication_diagnostic_precedes_transient_retry_hints() -> None:
    decision = classify_failure(CodexError(
        "authentication required. Run codex login to authenticate", retryable=True,
        category="SERVER_ERROR", error_metadata={"codex_error_info": "server_overloaded"}))
    assert (decision.failure_class, decision.retries_allowed) == (FailureClass.AUTH_CONFIG, False)


@pytest.mark.parametrize("error_code", [None, "model_error"])
async def test_turn_failed_flushes_current_aggregate_without_waiting_for_stdout(error_code: str | None) -> None:
    proc = FakeCliProcess(_lines(
        # A label is redacted as a whole credential before its 64-character cap.
        {"type": "future.one"}, {"type": "x" * 54 + " ghp_" + "y" * 12},
        {"type": "turn.failed", "error": {"message": "terminal failure", "code": error_code}}), hang=True)
    observed: list[AgentEvent] = []

    with patch(_SPAWN, return_value=proc), pytest.raises(CodexError, match="terminal failure") as failure:
        await asyncio.wait_for(_collect("Fail now", observed), timeout=15)
    parser = [event for event in _of(observed, DiagnosticEvent) if event.code == "codex_parser_coverage"]
    assert (failure.value.category, observed[-1]) == (None, parser[-1])
    unknown = [cast("dict[str, Any]", event.metadata["unknown_event_types"]) for event in parser]
    assert [counts["total"] for counts in unknown] == [1, 2]
    label = list(unknown[-1]["labels"])[1]
    assert (len(label) <= 64, "ghp_" in label, "[REDACTED" in label) == (True, False, True)
    assert isinstance(proc.stdout, _ObservedStdout)
    assert not proc.stdout.blocked.is_set()


async def test_nonzero_exit_counts_stdout_gaps_and_classifies_authentication() -> None:
    process = make_mock_process(["not-json stdout"])
    process.stderr = ImmediateStdout(["Error: authentication required. Run `codex login` to authenticate."])
    process.returncode = 1
    events: list[AgentEvent] = []
    with patch(_SPAWN, return_value=process), pytest.raises(CodexError, match="return code 1") as failure:
        await _collect("Fail", events)
    # The request and bounded parse gap precede the preserved process-exit failure; stderr is not counted.
    assert [type(event) for event in events] == [RequestEvent, DiagnosticEvent]
    assert [event.metadata["non_json_lines"] for event in _of(events, DiagnosticEvent)] == [1]
    assert "authentication required" in str(failure.value)
    assert classify_failure(failure.value).failure_class is FailureClass.AUTH_CONFIG


_CAUSE = ("required MCP servers failed to initialize: daydream: handshaking with MCP server failed: Send message "
          "error Transport [codex_rmcp_client::tool_list_changes::ToolListChanges<rmcp::transport::worker::"
          "WorkerTransport>] error: Client error: HTTP request failed: error sending request for url")
# Codex's real required-MCP failure: the cause twice, then a blank line and anyhow's backtrace. An earlier
# panic's backtrace ends at its first line that is not a frame.
_STDERR = [
    "Reading prompt from stdin...",
    *["not-json token=opaque-parser-secret /Users/private-person/.codex/config.toml " + "x" * 500] * 30,
    "thread 'tokio-runtime-worker' panicked at src/x.rs:1:1:", "stack backtrace:", "   0: rust_begin_unwind",
    "             at /rustc/abc/library/std/src/panicking.rs:665:5", "   1: <unknown>",
    f"2026-11-16T20:46:32.480714Z ERROR codex_core::session: Failed to create session: {_CAUSE}",
    f"Error: thread/start: thread/start failed: Fatal error: Failed to initialize session: {_CAUSE}", "",
    "Stack backtrace:", *[f"  {frame}: <unknown>" for frame in range(24)], "  24: std::rt::lang_start_internal",
    "             at /rustc/abc/library/std/src/rt.rs:1:1",
]


async def test_nonzero_process_exit_reports_stderr_cause_without_parser_gap() -> None:
    def spawn(*_argv: str, stderr: int, **_options: object) -> MagicMock:
        # Model the OS: merged stderr arrives on stdout, otherwise on its own pipe. Stdout is all JSON.
        process = make_mock_process(_STDERR if stderr == asyncio.subprocess.STDOUT else [])
        process.stderr, process.returncode = ImmediateStdout(_STDERR), 9
        return process

    observed: list[AgentEvent] = []
    with patch(_SPAWN, side_effect=spawn), pytest.raises(CodexError, match="return code 9") as failure:
        await _collect("Fail", observed)
    assert not _of(observed, DiagnosticEvent)  # stderr is not parser coverage
    message = str(failure.value)
    assert ("last 10 non-JSON lines" in message, message.count("required MCP servers failed to initialize")) == (
        True, 2)
    assert "thread 'tokio-runtime-worker' panicked" in message
    assert message.rsplit("\n", 1)[-1].startswith("Error: thread/start:")
    assert not any(text in message.casefold() for text in (
        "stack backtrace", "<unknown>", "rust_begin_unwind", "panicking.rs", "lang_start_internal",
        "opaque-parser-secret", "/users/private-person"))
    assert len(message) <= 3_000


def _install_xcrun(root: Path, *, label: str, exit_code: int = 0) -> tuple[dict[str, str], Path, Path]:
    bin_dir, git_dir = root / label / "shim-bin", root / label / "real-git-bin"
    bin_dir.mkdir(parents=True)
    git_dir.mkdir(parents=True)
    git = git_dir / "git"
    git.write_text("#!/bin/sh\n", encoding="utf-8")
    git.chmod(0o755)
    log, xcrun = root / f"{label}-probe.jsonl", bin_dir / "xcrun"
    xcrun.write_text(
        f"#!{sys.executable}\nimport json, os\n"
        "with open(os.environ['PROBE_LOG'], 'a', encoding='utf-8') as out:\n"
        "    out.write(json.dumps(dict(os.environ), sort_keys=True) + '\\n')\n"
        f"print({str(git)!r})\nraise SystemExit({exit_code})\n", encoding="utf-8")
    xcrun.chmod(0o755)
    return {"PATH": str(bin_dir), "HOME": str(root / label / "home"), "PROBE_LOG": str(log)}, git_dir, log


def test_isolated_child_environment_drops_source_handles_and_probes_its_own_git(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path,
) -> None:
    """Darwin (issue #1122): each environment probes xcrun with its own PATH after its source handles are
    dropped; a failed probe or a non-executable target leaves PATH unchanged. Elsewhere xcrun never runs."""
    monkeypatch.setattr("daydream.disposable_checkout.sys.platform", "darwin")
    first, first_git_dir, first_log = _install_xcrun(tmp_path, label="first")
    second, second_git_dir, _ = _install_xcrun(tmp_path, label="second")
    leaked = dict.fromkeys(("PWD", "OLDPWD", "GIT_DIR", "GIT_WORK_TREE", "GIT_INDEX_FILE"), "/leak")
    first_child = isolated_child_environment({**first, **leaked})
    assert first_child["PATH"] == f"{first_git_dir}{os.pathsep}{first['PATH']}"
    assert not leaked.keys() & first_child.keys()
    assert isolated_child_environment(second)["PATH"].startswith(f"{second_git_dir}{os.pathsep}")
    assert "GIT_DIR" not in json.loads(first_log.read_text().strip())
    failed, _, failed_log = _install_xcrun(tmp_path, label="failed", exit_code=1)
    assert (isolated_child_environment(failed)["PATH"], failed_log.exists()) == (failed["PATH"], True)
    missing = subprocess.CompletedProcess(args=[], returncode=0, stdout="/nonexistent/xx/git\n", stderr="")
    monkeypatch.setattr("daydream.disposable_checkout.subprocess.run", lambda *_a, **_k: missing)
    assert isolated_child_environment(first)["PATH"] == first["PATH"]
    monkeypatch.setattr("daydream.disposable_checkout.sys.platform", "linux")
    monkeypatch.setattr("daydream.disposable_checkout.subprocess.run",
                        lambda *_a, **_k: _raise(AssertionError("xcrun invoked on non-Darwin")))
    assert isolated_child_environment({**first, **leaked}) == first


async def test_real_golden_parses_to_expected_events() -> None:
    """The committed real Codex golden (scripts/capture-codex-golden.sh) parses into paired tools and usage."""
    events = await _run("real/golden.jsonl", "Read README.md then hello.py", backend=_codex("gpt-5.5"))
    starts, results = {event.id for event in _of(events, ToolStartEvent)}, _of(events, ToolResultEvent)
    assert (len(starts), sorted(event.id for event in results)) == (2, sorted(starts))
    assert (bool(_of(events, TextEvent)), bool(_of(events, ResultEvent)), _of(events, DiagnosticEvent)) == (
        True, True, [])
    usage = _of(events, UsageEvent)[0]
    assert all(value is not None and value > 0 for value in (
        usage.usage.input_tokens, usage.usage.output_tokens, usage.usage.cached_tokens, usage.cost_usd))
    assert usage.usage.reasoning_tokens is not None


def _item(kind: str, item: dict[str, Any]) -> dict[str, Any]:
    return {"type": kind, "item": item}


def _mcp(item_id: str, tool: str, **item: object) -> dict[str, Any]:
    return _item("item.completed", {"type": "mcp_tool_call", "id": item_id, "tool": tool, **item})


def _message(item_id: str, kind: str = "item.completed", **item: object) -> dict[str, Any]:
    return _item(kind, {"type": "agent_message", "id": item_id, **item})


def _blocks(*texts: str, kind: str = "text") -> list[dict[str, str]]:
    return [{"type": kind, "text": text} for text in texts]


_NATIVE_ROWS = [
    {"type": "thread.started", "thread_id": "native-thread"}, {"type": "turn.started"},
    _item("item.completed", {"type": "reasoning", "id": "reason", "text": "I will inspect"}),
    _item("item.started", {"type": "command_execution", "id": "shell", "command": "ls -la"}),
    _item("item.completed", {"type": "command_execution", "id": "shell", "command": "ls -la", "exit_code": 0,
                             "aggregated_output": "file.py\ntest.py"}),
    *[_item("item.started", {"type": "mcp_tool_call", "id": item_id, "tool": tool, "arguments": {}})
      for item_id, tool in (("read", "Read"), ("write", "Write"), ("refused", "Write"), ("lookup", "Lookup"))],
    _mcp("read", "Read", result={"content": "file contents", "structured_content": {"result": "file contents"}}),
    _mcp("write", "Write", error="permission denied", result={"content": [
        *_blocks("permission denied"), {"type": "image", "data": "aGk=", "mimeType": "image/png"}]}),
    # The CLI reports a result its MCP server marked as an error only through the status.
    _mcp("refused", "Write", server="user", error=None, status="failed",
         result={"content": _blocks("refused", "second"), "structured_content": None}),
    _mcp("lookup", "Lookup", result={"content": [], "structured_content": {"rows": [1]}}),
    _message("top", text='{"kind":"top"}', content=[*_blocks("WRONG"), *_blocks("ALSO WRONG", kind="output_text")]),
    _message("blocks", content=_blocks('{"kind":"blocks"}')),
    _message("stream", "item.started", content=[]),
    _message("stream", "item.updated", content=_blocks('{"kind":')),
    _message("stream", "item.updated", content=_blocks('"streamed"}')),
    _message("stream", content=[]),
    _message("output", content=_blocks('{"kind":"output"}', kind="output_text")),
    {"type": "turn.completed", "usage": {"input_tokens": 200, "output_tokens": 90, "cached_input_tokens": 50,
                                         "reasoning_output_tokens": 20}},
    {"type": "turn.started"},
    _message("verified", text="Verified"),
    # No observed build emits model, provider or finish_reason here; the adapter must not read them.
    {"type": "turn.completed", "model": "gpt-5.5-pro", "provider": "native-provider", "finish_reason": "stop",
     "usage": {"input_tokens": 100, "output_tokens": 30, "cached_input_tokens": 20, "reasoning_output_tokens": 10}},
]
_MCP_OUTPUTS = {
    "read": "file contents", "refused": "refused\nsecond", "shell": "file.py\ntest.py",
    "write": '[{"text":"permission denied","type":"text"},{"data":"aGk=","mimeType":"image/png","type":"image"}]',
    "lookup": '{"rows":[1]}',
}
_TEXTS = ['{"kind":"top"}', '{"kind":"blocks"}', '{"kind":"streamed"}', '{"kind":"output"}', "Verified"]


async def test_native_codex_conversation_records_delivery_shapes_and_correlated_tools(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """One native conversation: literal text/tool projections, per-turn estimated usage and no adapter result JSON."""
    monkeypatch.delenv("DAYDREAM_FANOUT_CONCURRENCY", raising=False)
    process, backend = make_mock_process(_lines(*_NATIVE_ROWS)), _codex("gpt-5.5")
    assert backend.capabilities.fanout_concurrency == 8
    recorder = make_recorder(tmp_path, agent_model_name="codex")
    events: list[AgentEvent] = []
    with patch(_SPAWN, return_value=process):
        async with recorder, recorder.invocation(phase=DaydreamPhase.REVIEW) as inv:
            inv.observe_user_step(prompt="Inspect")
            async for event in backend.execute(tmp_path, make_request("Inspect", output_schema={"type": "object"})):
                events.append(event)
                inv.observe(event)
    assert [event.text for event in _of(events, TextEvent)] == _TEXTS
    assert [event.text for event in _of(events, ThinkingEvent)] == ["I will inspect"]
    tool_ids = ["shell", "read", "write", "refused", "lookup"]
    assert [(event.id, event.name) for event in _of(events, ToolStartEvent)] == list(zip(
        tool_ids, ["shell", "Read", "Write", "Write", "Lookup"], strict=True))
    # MCP text blocks join with newlines; other content, or structured content without content, is canonical JSON.
    results = {event.id: event for event in _of(events, ToolResultEvent)}
    assert {key: (result.output, result.is_error, result.status) for key, result in results.items()} == {
        key: (_MCP_OUTPUTS[key], key in {"write", "refused"}, "failed" if key == "refused" else None)
        for key in tool_ids}
    (terminal,) = _of(events, ResultEvent)  # the host, not the adapter, resolves JSON from the final turn
    assert (terminal.structured_output, terminal.session_id, terminal.model_name, terminal.provider_name,
            terminal.finish_reason, len(_of(events, TurnEndEvent))) == (None, "native-thread", "gpt-5.5", None, None, 5)
    usage = _of(events, UsageEvent)
    assert [(u.scope, u.message_id, u.model_name, u.provider_name, u.usage.input_tokens, u.usage.output_tokens,
             u.usage.cached_tokens, u.usage.reasoning_tokens) for u in usage] == [
        ("turn", "", "gpt-5.5", None, 200, 90, 50, 20), ("turn", "", "gpt-5.5", None, 100, 30, 20, 10)]
    assert [event.cost_usd for event in usage] == pytest.approx([0.003475, 0.00131])
    (request,) = _of(events, RequestEvent)
    assert (request.model_name, request.provider_name, process.returncode) == ("gpt-5.5", None, 0)
    process.wait.assert_awaited()
    process.stdin.close.assert_called()
    process._transport.close.assert_called_once()  # noqa: SLF001 - the fake pipe transport is the observed seam
    document = read_trajectory(recorder.path)
    steps = [step for step in document["steps"] if step["source"] == "agent"]
    # The trajectory redactor re-serializes JSON content, so recorded JSON compares by value.
    assert [json.loads(step["message"]) for step in steps[:-1]] == [json.loads(text) for text in _TEXTS[:-1]]
    assert [call["tool_call_id"] for call in steps[0]["tool_calls"]] == tool_ids
    assert [(m["prompt_tokens"], m["completion_tokens"], m["cached_tokens"], m["extra"]["reasoning_tokens"])
            for m in (step["metrics"] for step in steps if step.get("metrics"))] == [(200, 90, 50, 20),
                                                                                     (100, 30, 20, 10)]
    assert document["final_metrics"]["total_cost_usd"] == pytest.approx(0.004785)
