import asyncio
import hashlib
import itertools
import json
import shlex
import sys
import threading
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any, cast

import pytest
from claude_agent_sdk.types import ResultMessage

import daydream.backends as _db
import tests.harness.claude_provider as _hc
from daydream import clock
from daydream.backends import claude as claude_backend
from daydream.backends.claude import ClaudeAgentError, ClaudeBackend
from daydream.config import TEST_WALL_BUDGET_S
from daydream.host_tools import HostTool, HostToolBinding, HostToolEndpoint, HostToolFatal
from daydream.prompts import grounding
from daydream.retry import RetryPolicy
from daydream.review_budget import BudgetLedger
from tests.harness.events import one as _one
from tests.harness.fake_cli_process import collect
from tests.harness.fake_clock import FakeClock

if TYPE_CHECKING:
    from collections.abc import AsyncIterator, Sequence

    from claude_agent_sdk import ClaudeAgentOptions
    from claude_agent_sdk.types import ModelUsage
    from pydantic import JsonValue

    from daydream.backends.host_endpoint import McpHostEndpoint
type Payload=dict[str,Any]
type _Invocation=claude_backend._Invocation  # noqa: SLF001 - the SDK's hook callable and registration seam
def _capturing_backend(monkeypatch:pytest.MonkeyPatch,*,audit_root:Path|None=None,audit_outward_symlinks:frozenset[Path]
    =frozenset())->tuple[ClaudeBackend,dict[str,Any]]:
    captured:dict[str,Any]={}
    _hc.patch_claude_sdk(monkeypatch,_hc.scripted_client([_hc.MockAssistantMessage(content=[_hc.MockTextBlock(text="OK")
        ]),_hc.MockResultMessage(total_cost_usd=0.01)],captured=captured))
    return ClaudeBackend(model="opus",audit_root=audit_root,audit_outward_symlinks=audit_outward_symlinks),captured
async def _run(backend:ClaudeBackend,cwd:Path,request:_db.AgentRequest)->list[_db.AgentEvent]:
    return[event async for event in backend.execute(cwd,request)]
async def test_execute_early_close_interrupts_and_drains_before_disconnect(monkeypatch: pytest.MonkeyPatch) -> None:
    lifecycle: list[str] = []
    base = _hc.scripted_client([
        _hc.MockAssistantMessage(content=[_hc.MockToolUseBlock("tool-1", "Read", {"file_path": "a.py"})]),
        _hc.MockResultMessage(),
    ])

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

    _hc.patch_claude_sdk(monkeypatch, EarlyCloseClient)
    backend = ClaudeBackend(model="opus")
    event_stream = backend.execute(Path("/tmp"), _db.AgentRequest("Review this"))
    async for event in event_stream:
        if isinstance(event, _db.ToolStartEvent):
            break
    await event_stream.aclose()
    assert lifecycle == ["interrupt", "terminal", "disconnect"]
    assert backend._active_clients == set()  # noqa: SLF001 - the shutdown registry must not leak


async def test_error_result_raises_instead_of_clean_empty_result(monkeypatch: pytest.MonkeyPatch) -> None:
    """A billed SDK error raises after its native terminal and tool evidence; per-model totals keep provider
    attribution without becoming extra billing."""
    usage = {"input_tokens": 10, "output_tokens": 5, "cache_read_input_tokens": 20, "cache_creation_input_tokens": 30}
    model_usage: dict[str, ModelUsage] = {"provider-model": {
        "inputTokens": 10, "outputTokens": 5, "cacheReadInputTokens": 20, "cacheCreationInputTokens": 30,
        "webSearchRequests": 0, "costUSD": 0.02, "contextWindow": 1000, "maxOutputTokens": 100,
        "canonicalModel": "actual-model", "provider": "bedrock"}}
    _hc.patch_claude_sdk(monkeypatch, _hc.scripted_client([
        _hc.MockAssistantMessage(content=[_hc.MockTextBlock("Invalid API key · Fix external API key"),
                                          _hc.MockToolUseBlock("read", "Read", {"file": "source.py"})],
                                 model="actual-model", usage=usage),
        _hc.MockUserMessage(content=[_hc.MockToolResultBlock(
            "read", [{"type": "text", "text": "structured tool output"}])]),
        _hc.MockResultMessage(total_cost_usd=0.02, is_error=True, result="Invalid API key · Fix external API key",
                              session_id="failed-session", usage=usage, duration_ms=120, duration_api_ms=100,
                              stop_reason="error", model_usage=model_usage),
    ]))
    events: list[_db.AgentEvent] = []
    with pytest.raises(ClaudeAgentError, match="Invalid API key"):
        await collect(ClaudeBackend(model="opus").execute(Path("/tmp"), _db.AgentRequest("Review this")), events)
    total = next(e for e in events if isinstance(e, _db.UsageEvent) and e.scope == "total")
    assert (total.usage.input_tokens, total.usage.output_tokens, total.usage.cached_tokens,
            total.usage.cache_creation_tokens, total.cost_usd, total.cost_source) == (60, 5, 20, 30, 0.02, "reported")
    assert total.models is not None
    assert (total.provider_name, total.models["actual-model"].input_tokens) == ("bedrock", 60)
    tool_result = next(e for e in events if isinstance(e, _db.ToolResultEvent))
    assert json.loads(tool_result.output) == [{"type": "text", "text": "structured tool output"}]
    result = next(e for e in events if isinstance(e, _db.ResultEvent))
    assert (result.session_id, result.finish_reason, result.continuation, result.duration_ms, result.duration_api_ms,
            result.model_name, result.provider_name) == ("failed-session", "error", None, 120, 100, "actual-model",
                                                         "bedrock")
_CALL_IDS=itertools.count()
def _is_denied(decision:Payload)->bool:
    return bool(decision.get("hookSpecificOutput",{}).get("permissionDecision")=="deny")
async def _decide(options:ClaudeAgentOptions,payload:object)->Payload:
    assert options.hooks is not None
    for matcher in options.hooks["PreToolUse"]:
        for hook in matcher.hooks:
            out=cast("Payload",await hook(cast("Any",payload),f"call-{next(_CALL_IDS)}",{"signal":None}))
            if _is_denied(out):
                return out
    return{}
async def _misjudged(options:ClaudeAgentOptions,cases:Sequence[tuple[object,bool]])->list[object]:
    return[payload for payload,allowed in cases if _is_denied(await _decide(options,payload))is allowed]
def _read(path:object,**extra:object)->Payload:
    return{"tool_name":"Read","tool_input":{"file_path":path,**extra}}
def _bash(command:str,**extra:object)->Payload:
    return{"tool_name":"Bash","tool_input":{"command":command,**extra}}
async def test_audit_root_guard_allows_only_canonical_read_tools(monkeypatch:pytest.MonkeyPatch,tmp_path:Path)->None:
    root,source=tmp_path/"audit root",tmp_path/"source"
    clean=root/"clean"
    clean.mkdir(parents=True)
    inside=clean/"inside.py"
    inside.write_text("needle\n",encoding="utf-8")
    source.mkdir()
    secret=source/"secret.txt"
    secret.write_text("secret\n",encoding="utf-8")
    outward=root/"escape"
    outward.symlink_to(source,target_is_directory=True)
    (root/"sub").mkdir()
    (root/"sub"/"loop").symlink_to("..",target_is_directory=True)
    backend,captured=_capturing_backend(monkeypatch,audit_root=root,audit_outward_symlinks=frozenset({outward}))
    events = await _run(backend, root, _db.AgentRequest("audit", read_only=True))
    request = _one(events, _db.RequestEvent)
    assert (request.controls.isolation, request.controls.persist_session) == ("audit_root", False)
    def grep(**tool_input:object)->Payload:
        return{"tool_name":"Grep","tool_input":{"pattern":"needle",**tool_input}}
    def glob(path:str|None,pattern:str)->Payload:
        return{"tool_name":"Glob","tool_input":{"pattern":pattern}|({}if path is None else{"path":path})}
    allowed=[{"tool_name":"StructuredOutput","tool_input":{"result":{}}},_read("clean/inside.py"),grep(path=str(inside),
        output_mode="content",**{"-n":True},head_limit=5),glob("clean","**/*.py")]
    denied=[{},{"tool_name":"Read","tool_input":{}},_read(7),_read("../source/secret.txt"),_read(str(clean/".."/"clean"/
        "inside.py")),_read(str(secret)),_read("escape/secret.txt"),_read("clean/inside.py",pages="1"),grep(),grep(path=
        "clean"),grep(path=str(secret)),grep(path=str(inside),output_mode=[]),grep(path=str(inside),output_mode={}),grep
        (path=str(inside),glob="*"),glob(None,"clean/*.py"),glob("clean","../*.py"),glob("sub","loop/escape/*"),glob(
        "sub/loop/clean","*.py"),glob("clean","C:\\*"),glob("clean","\\\\server\\share"),_bash(
        "cat ../source/secret.txt"),{"tool_name":"Write","tool_input":{"file_path":"x","content":"x"}},*({"tool_name":
        name,"tool_input":{}}for name in("Task","Skill","mcp__server__read","FutureTool"))]
    assert await _misjudged(captured["options"],[(p,True)for p in allowed]+[(p,False)for p in denied])==[]
async def test_audit_execute_rejects_unsafe_invocation_before_client(monkeypatch:pytest.MonkeyPatch,
    tmp_path:Path)->None:
    root,other=tmp_path/"audit",tmp_path/"other"
    root.mkdir()
    other.mkdir()
    backend,captured=_capturing_backend(monkeypatch,audit_root=root)
    old=_db.ContinuationToken(backend="claude",data={"session_id":"old"})
    for cwd,request in[(other,_db.AgentRequest("audit",read_only=True)),(root,_db.AgentRequest("audit")),(root,_db.
        AgentRequest("audit",read_only=True,continuation=old))]:
        with pytest.raises(ClaudeAgentError,match="audit isolation"):
            await _run(backend,cwd,request)
    ordinary=ClaudeBackend(model="opus")
    for candidate,read_only,persist,continuation in[(backend,True,False,None),(ordinary,True,False,old),(ordinary,False,
        False,None),(ordinary,True,True,None)]:
        binding=HostToolBinding(deadline=clock.monotonic()+30,accept=dict)
        with pytest.raises(ValueError,match="Claude host tools require"):
            await _run(candidate,root,_db.AgentRequest("audit",output=_db.HostToolOutput({"type":"object"},binding),
                read_only=read_only,persist_session=persist,continuation=continuation))
        assert(binding.calls,binding.schema)==(0,None)
    with pytest.raises(ValueError,match="review instructions are served only with host tools"):
        await _run(ordinary,root,_db.AgentRequest("audit",instructions="Assignment"))
    assert "options" not in captured
    for name in ("codex", "pi", "antigravity"):
        with pytest.raises(_db.AuditIsolationError) as refused:
            _db.create_backend(name, audit_root=root)
        assert (refused.value.backend_name, refused.value.reason) == (name, "unsupported_backend")
    with pytest.raises(ValueError,match=r"Unknown backend: 'invalid'\. Expected one of: .*pi"):
        _db.create_backend("invalid")
    await _run(backend,root,_db.AgentRequest("audit",read_only=True))
    env,git_dir=captured["options"].env,root/".git"
    expected={"PWD":str(root),"OLDPWD":str(root),"GIT_DIR":str(git_dir),"GIT_WORK_TREE":str(root),
        "GIT_INDEX_FILE":str(git_dir/"index"),"GIT_OBJECT_DIRECTORY":str(git_dir/"objects"),"GIT_COMMON_DIR":str(git_dir),
        "GIT_ALTERNATE_OBJECT_DIRECTORIES":"","GIT_CEILING_DIRECTORIES":str(tmp_path),"GIT_PREFIX":""}
    assert {key:env[key] for key in expected}==expected
_SEARCH=shlex.join((sys.executable,"-m","daydream","search"))
_SPACED=shlex.join(("/opt/py env/bin/python","-m","daydream","search"))
_READ_ONLY_COMMANDS=[("git log --grep='fix|bug'",True),("git log",True),("git blame -L 10,10 src.py",True),(
    "git show 648a327 -- src.py",True),("git diff HEAD~1 HEAD -- --output",True),(
    f"{_SEARCH} symbol src --expand deps/pkg --reason 'trace caller'",True),(f"{_SPACED} symbol src",True),(
    "git ls-files -z --cached --others --exclude-standard -- src",True),("cat foo(1).txt",True),("ls -la",True),(
    "git log '$(literal)'",True),("git commit -m x",False),("git reset --hard HEAD",False),("rm -rf build",False),(
    "cat foo\rrm x",False),(f"{_SEARCH}-other symbol src",False),("daydream search symbol src",False),(
    "/opt/py env/bin/python -m daydream search symbol src",False),(f"{_SEARCH} symbol src > evidence.json",False),(
    "git status && rm x",False),("cat f | tee g",False),("git log; rm x",False),("echo $(rm x)",False),(
    'git log "$(rm x)"',False),('git log "`rm x`"',False),("git log foo# > status.txt",False),("cat < README.md",False),
    ("git diff --output=diff.patch",False),("git log --output log.txt",False),("(rm x)",False),("git log\nrm x",False),(
    "git log 'unclosed",False),("git logfoo",False),("",False)]
_WRITABLE_COMMANDS=[("find / -name y",False),("grep -r pattern /",False),("rm --force --recursive /",False),(
    "rm -f -r /",False),("rm -Rf /",False),("rm -i -r /*",False),("rm -rf foo /",False),(
    "cd / && rm -rf --no-preserve-root /",False),("echo ok || find / -name y",False),("ls; grep -r pattern /",False),(
    "set -e\nrm -rf /",False),("sudo -u root -n rm -rf /",False),("env -i FOO=1 grep -r pattern /",False),(
    "LC_ALL=C FOO='a b' find / -name y",False),("nice -n 10 rm -rf --no-preserve-root /",False),(
    "time -p grep -r pattern /",False),("command -p find / -name y",False),("exec -c -a sh rm -rf /",False),(
    "cd / && sudo env FOO=1 nice -10 rm -rf /",False),('grep -r "a; b\nc" /',False),("rm -rf /home/user/tmp",True),(
    "grep / file.txt",True),("find core/osprey-tui -name agent.rs",True),('sudo echo "rm -rf /"',True),(
    "rm -rf build && cd /",True),("grep foo bar && cd /",True),('git commit -m "fix\nfind / is blocked"',True),(
    "git diff | grep /",True),("xargs grep /",True),("command -v find /",True),("sudo -r role rm /",True),(
    "env -C / rm -rf build",True)]
_READ_ONLY_PAYLOADS:list[tuple[object,bool]]=[(_read("x"),True),({"tool_name":"Write","tool_input":{"file_path":"x",
    "content":"y"}},False),({"tool_name":"FutureMutator","tool_input":{}},False),({"tool_name":"Bash"},False),({
    "tool_name":"Bash","tool_input":"malformed"},False),(None,False)]
_SHARED_PAYLOADS:list[tuple[object,bool]]=[(_bash("git status &"),False),({"tool_name":"Bash","tool_input":{
    "run_in_background":True}},False),("garbage",False),(None,False),(_bash("git status",run_in_background=False),True),
    (_bash("git status"),True),(_read("x",run_in_background=True),True)]
@pytest.mark.parametrize("profile",["read-only","writable"])
async def test_execute_registers_one_policy_guard_per_profile(monkeypatch:pytest.MonkeyPatch,profile:str)->None:
    monkeypatch.setattr("daydream.backends.policy.READ_ONLY_BASH_ALLOWLIST",(*grounding.READ_ONLY_BASH_ALLOWLIST,_SPACED
        ))
    read_only=profile=="read-only"
    backend,captured=_capturing_backend(monkeypatch)
    await _run(backend,Path("/tmp"),_db.AgentRequest("Go",read_only=read_only))
    options=captured["options"]
    expected_ms=str(int(TEST_WALL_BUDGET_S*1000))
    assert (options.env["CLAUDE_CODE_DISABLE_BACKGROUND_TASKS"],options.env["BASH_DEFAULT_TIMEOUT_MS"],
        options.env["BASH_MAX_TIMEOUT_MS"])==("1",expected_ms,expected_ms)
    commands=_READ_ONLY_COMMANDS if read_only else _WRITABLE_COMMANDS
    cases=[(_bash(command),allowed)for command,allowed in commands]
    assert await _misjudged(options,cases+_SHARED_PAYLOADS+(_READ_ONLY_PAYLOADS if read_only else[]))==[]
    reason="read-only guard" if read_only else "dangerous command blocked"
    assert[c for c,allowed in commands if c and not allowed and reason not in(await _decide(options,_bash(c)))[
        "hookSpecificOutput"]["permissionDecisionReason"]]==[]
    background = (await _decide(options, _bash("git status", run_in_background=True)))["hookSpecificOutput"]
    assert ("background command blocked" in background["permissionDecisionReason"],
            "foreground" in background["permissionDecisionReason"]) == (True, True)
async def test_sdk_conversation_records_native_tools_usage_and_resumed_request(tmp_path:Path,monkeypatch:pytest.
    MonkeyPatch,)->None:
    target=(tmp_path/"model cwd with spaces").resolve()
    target.mkdir()
    (target/"source.py").write_text("SOURCE_CANARY\n")
    captured:dict[str,Any]={}
    client=_hc.scripted_client([_hc.MockAssistantMessage(content=[_hc.MockThinkingBlock("Inspect the file","sig"),_hc.
        MockTextBlock("Checking"),_hc.MockToolUseBlock("read","Read",{"file":"source.py"}),_hc.MockToolUseBlock("schema"
        ,"StructuredOutput",{"issues":[]})],model="sdk-model",message_id="initial"),_hc.MockUserMessage(content=[_hc.
        MockToolResultBlock("read","file contents"),_hc.MockToolResultBlock("schema",'{"issues":[]}')]),_hc.
        MockAssistantMessage(content=[_hc.MockTextBlock("Partial")],model="sdk-model",message_id="partial",usage={
        "input_tokens":100}),_hc.MockResultMessage(total_cost_usd=None,usage={"input_tokens":100,"output_tokens":50},
        structured_output={"issues":[]},session_id="native-session")],captured=captured)
    class ObservingClient(client):  # type: ignore[misc,valid-type]
        async def query(self,prompt:str)->None:
            await super().query(prompt)
            captured["source"]=(Path(self.options.cwd)/"source.py").read_text()
    _hc.patch_claude_sdk(monkeypatch,ObservingClient)
    execution=_db.BackendExecutionInput.from_environment({"HOME":str(tmp_path/"home"),"PATH":"/run/bin",
        "ANTHROPIC_API_KEY":"run-key","DAYDREAM_FANOUT_CONCURRENCY":"0","DAYDREAM_PI_RETRY_ATTEMPTS":"3"},backend=
        "claude")
    backend=ClaudeBackend(model="opus",reasoning_effort="max",execution_input=execution)
    capabilities = backend.capabilities  # a nonpositive fan-out keeps the default
    assert (capabilities.fanout_concurrency, capabilities.retry, capabilities.host_tools, capabilities.audit_root) == (
        8, RetryPolicy(3, 2.0, 120.0), True, None)
    # The selection identity names the model, effort and pinned SDK, never the environment.
    identity = backend.bind_review_context(tmp_path)
    assert identity == ClaudeBackend(model="opus", reasoning_effort="max").bind_review_context(tmp_path / "other")
    assert identity != ClaudeBackend(model="sonnet").bind_review_context(tmp_path)
    with pytest.raises(ValueError, match="does not support reasoning effort"):
        ClaudeBackend(model="opus", reasoning_effort="minimal")
    prompt = "Inspect the committed source only."
    first = await _run(backend, target, _db.AgentRequest(prompt, output=_db.JsonOutput({"type": "object"})))
    options = captured["options"]
    assert (options.env["ANTHROPIC_API_KEY"], options.env["CLAUDE_CODE_DISABLE_BACKGROUND_TASKS"]) == ("run-key", "1")
    assert (Path(options.cwd), captured["source"], options.effort, options.permission_mode, options.allowed_tools,
            options.output_format) == (target, "SOURCE_CANARY\n", "max", "bypassPermissions",
                                       ["Read", "Write", "Edit", "Bash", "Glob", "Grep"],
                                       {"type": "json_schema", "schema": {"type": "object"}})
    assert hashlib.sha256(captured["prompt"].encode()).digest() == hashlib.sha256(prompt.encode()).digest()
    request = _one(first, _db.RequestEvent)
    assert (request.controls.native_schema, request.controls.resumed, request.controls.host_tools) == (
        False, False, False)
    first_result = _one(first, _db.ResultEvent)
    token = first_result.continuation
    assert token is not None
    assert (first_result.structured_output, token.data["session_id"], token.backend) == (
        {"issues": []}, "native-session", "claude")
    assert [event.text for event in first if isinstance(event, _db.TextEvent)] == ["Checking", "Partial"]
    assert [(event.id, event.name, event.input) for event in first if isinstance(event, _db.ToolStartEvent)] == [
        ("read", "Read", {"file": "source.py"})]
    assert [(event.id, event.output, event.is_error) for event in first if isinstance(event, _db.ToolResultEvent)] == [
        ("read", "file contents", False)]
    assert [event.message_id for event in first if isinstance(event, _db.TurnEndEvent)] == ["initial", "partial"]
    # Partial per-message usage emits no turn usage; the terminal total keeps unknown values unknown.
    (total,) = [event for event in first if isinstance(event, _db.UsageEvent)]
    assert (total.scope, total.usage.input_tokens, total.usage.output_tokens, total.cost_usd, total.cost_source) == (
        "total", 100, 50, None, None)
    await _resumed_and_foreign(monkeypatch, backend, target, token)
async def _resumed_and_foreign(monkeypatch:pytest.MonkeyPatch,backend:ClaudeBackend,target:Path,token:_db.
    ContinuationToken)->None:
    usage={"input_tokens":10,"output_tokens":5,"cache_read_input_tokens":20,"cache_creation_input_tokens":30}
    captured:dict[str,Any]={}
    _hc.patch_claude_sdk(monkeypatch,_hc.scripted_client([_hc.MockAssistantMessage(content=[_hc.MockTextBlock("Fixed")],
        model="sdk-model",message_id="billed",usage=usage),_hc.MockResultMessage(total_cost_usd=0.02,session_id=
        "native-session",duration_ms=120,duration_api_ms=100,stop_reason="end_turn",usage=usage)],captured=captured))
    second=await _run(backend,target,_db.AgentRequest("Apply the fix",continuation=token))
    request = _one(second, _db.RequestEvent)
    assert (request.controls.resumed, request.session_id, captured["options"].resume) == (
        True, "native-session", "native-session")
    turn = next(event for event in second if isinstance(event, _db.UsageEvent) and event.scope == "turn")
    assert (turn.message_id, turn.model_name, turn.usage.input_tokens, turn.usage.output_tokens,
            turn.usage.cache_creation_tokens) == ("billed", "sdk-model", 60, 5, 30)
    terminal = _one(second, _db.ResultEvent)
    assert (terminal.session_id, terminal.finish_reason, terminal.duration_ms, terminal.duration_api_ms) == (
        "native-session", "end_turn", 120, 100)
    _hc.patch_claude_sdk(monkeypatch,_hc.scripted_client([_hc.MockResultMessage(session_id="sess-9")],captured=captured)
        )
    foreign=_db.ContinuationToken(backend="codex",data={"thread_id":"th-1","session_id":"foreign-session"})
    third=await _run(backend,target,_db.AgentRequest("Review",continuation=foreign,persist_session=False,output=_db.
        TextOutput()))
    request=_one(third,_db.RequestEvent)
    assert(captured["options"].resume,captured["options"].output_format,_one(third,_db.ResultEvent).continuation,request
        .controls.native_schema,request.controls.persist_session)==(None,None,None,None,False)
_VERDICT:dict[str,JsonValue]={"type":"object","properties":{"verdict":{"enum":["clean","concern"]}},"required":[
    "verdict"],"additionalProperties":False}
_LOOKUP:dict[str,JsonValue]={"type":"object","properties":{"path":{"type":"string"}},"required":["path"],
    "additionalProperties":False}
def _hosted(binding:HostToolBinding,prompt:str="Inspect",instructions:str|None=None)->_db.AgentRequest:
    return _db.AgentRequest(prompt,output=_db.HostToolOutput(_VERDICT,binding),read_only=True,persist_session=False,
        instructions=instructions)
class _Endpoint(HostToolEndpoint):
    mcp_url,token="http://127.0.0.1:9/mcp","token"
async def test_policy_hook_charges_only_its_own_attempt_and_fails_closed(tmp_path:Path,
    monkeypatch:pytest.MonkeyPatch)->None:
    binding=HostToolBinding(deadline=clock.monotonic()+30,accept=lambda value:{"final":value["verdict"]})
    backend=ClaudeBackend(model="opus")
    request=_hosted(binding)
    binding.configure_schema(_VERDICT)
    def invocation(request:_db.AgentRequest)->_Invocation:
        built:_Invocation=_Invocation.__value__(backend,request,*backend._options(tmp_path,request))  # noqa: SLF001
        return built
    read=_read("a.py")
    first,second=invocation(request),invocation(request)
    assert (set(first.options.allowed_tools), first.options.strict_mcp_config) == (
        {"Bash", "Glob", "Grep", "Read", "mcp__daydream__structured_output"}, True)
    async with binding.attempt(_Endpoint)as one:
        first.serve(one)  # type: ignore[arg-type]  # the hook reads only HostToolEndpoint state
        assert await _decide(first.options,read)=={}
        denied:list[Payload]=[{"tool_name":name,"tool_input":{}}for name in("mcp__daydream__other",
            "mcp__external__review_source","Write","Task")]
        assert await _misjudged(first.options,[(payload,False)for payload in(*denied,_bash("rm -rf /"),_bash(
            "git status",run_in_background=True))])==[]
        charged=binding.budget.charged
    async with binding.attempt(_Endpoint)as two:
        second.serve(two)  # type: ignore[arg-type]
        assert(_is_denied(await _decide(first.options,read)),binding.budget.charged,binding.authority_open)==(True,
            charged,True)
        # Host-served names are admitted by their own MCP call, never twice by the hook.
        assert await _decide(second.options,{"tool_name":"mcp__daydream__structured_output","tool_input":{"verdict":
            "clean"}})=={}
        assert binding.budget.charged == charged
        binding.admit("final","structured_output",{"verdict":"clean"},terminal=True)
        binding.submit("final",{"verdict":"clean"})
        binding.close_authority()
        assert (_is_denied(await _decide(second.options, read)), binding.budget.charged) == (True, charged + 1)
    broken=HostToolBinding(deadline=clock.monotonic()+30,accept=dict)
    broken.configure_schema(_VERDICT)
    third=invocation(_hosted(broken,prompt="x"))
    def unexpected(*_args:object,**_kwargs:object)->None:
        raise RuntimeError("host defect")
    monkeypatch.setattr(broken,"admit",unexpected)
    async with broken.attempt(_Endpoint)as endpoint:
        third.serve(endpoint)  # type: ignore[arg-type]
        assert _is_denied(await _decide(third.options,read))
        assert broken.fatal_error is not None
        assert broken.fatal_error.code == "callback_failed"
def _source_binding(repo:Path,owner:str)->HostToolBinding:
    return HostToolBinding(budget=BudgetLedger(owner,deadline=clock.monotonic()+60,limit=8),accept=lambda value:{"final"
        :value["verdict"]},host_tools={"review_source":HostTool(_LOOKUP,lambda arguments:{"content":(repo/str(arguments[
        "path"])).read_text()})})
@dataclass
class _Script:
    route:str
    steps:dict[str,int]=field(default_factory=dict)
    sibling_closed:threading.Event=field(default_factory=threading.Event)
    def respond(self,body:Payload)->_hc.Turn:
        role="SIBLING" if "SIBLING" in json.dumps(body.get("system"))else "MAIN"
        step=self.steps[role]=self.steps.get(role,0)+1
        if role=="SIBLING":
            return _hc.tool("other","mcp__daydream__review_source",{"path":"source.py"})if step==1 else _hc.Turn(text=
                "stopped")
        assert step!=2 or self.sibling_closed.wait(60)
        return[_hc.tool("look","mcp__daydream__review_source",{"path":"source.py"}),_hc.tool("final",
            "mcp__daydream__structured_output",{"verdict":"concern"}),_hc.Turn(error_status=400)if self.route=="failed"
            else _hc.Turn(text="done")][min(step,3)-1]
@pytest.mark.parametrize("route",["settled","failed"])
async def test_host_tools_through_the_real_cli(tmp_path:Path,monkeypatch:pytest.MonkeyPatch,route:str)->None:
    (tmp_path/"source.py").write_text("SOURCE_CANARY\n")
    FakeClock(monotonic_value=100.0).install(monkeypatch)
    script=_Script(route)
    provider=_hc.LoopbackProvider(script.respond)
    backend=ClaudeBackend(model=_hc.MODEL,execution_input=_db.BackendExecutionInput.from_environment(_hc.claude_cli_env(
        monkeypatch,provider,tmp_path/"home"),backend="claude"))
    main,sibling=_source_binding(tmp_path,"main"),_source_binding(tmp_path,"sibling")
    async def abandon()->None:
        stream=backend.execute(tmp_path,_hosted(sibling,instructions="SIBLING assignment"))
        try:
            async for event in stream:
                if isinstance(event,_db.ToolStartEvent):
                    break
            await stream.aclose()
        finally:
            script.sibling_closed.set()
    with provider.serving():
        events,_=await asyncio.gather(_run(backend,tmp_path,_hosted(main,instructions="MAIN assignment")),abandon(),
            return_exceptions=True)
        if route == "failed":
            assert (isinstance(events, ClaudeAgentError), "400" in str(events)) == (True, True)
            serve = _Invocation.__value__.serve

            def misregistered(self: _Invocation, endpoint: McpHostEndpoint) -> None:
                serve(self, endpoint)
                self.options.mcp_servers = {"daydream": {"type": "http", "url": endpoint.mcp_url,
                                                         "headers": {"Authorization": "Bearer wrong"}}}

            monkeypatch.setattr(_Invocation.__value__, "serve", misregistered)
            before, broken = len(provider.requests), _source_binding(tmp_path, "broken")
            with pytest.raises(HostToolFatal) as refused:
                await _run(backend, tmp_path, _hosted(broken))
            assert (refused.value.code, len(provider.requests), broken.calls) == ("native_readiness", before, 0)
        else:
            results = [e.structured_output for e in cast("list[_db.AgentEvent]", events)
                       if isinstance(e, _db.ResultEvent)]
            assert results == [{"final": "concern"}]
    main_requests = [body for body in provider.requests if "MAIN" in json.dumps(body.get("system"))]
    offered = {item["name"]: item.get("input_schema") for item in main_requests[0]["tools"]}
    assert (offered["mcp__daydream__review_source"], offered["mcp__daydream__structured_output"]) == (_LOOKUP, _VERDICT)
    assert "SOURCE_CANARY" in json.dumps(main_requests[1]["messages"][-1])
    assert (main.accepted_result, main.native_settled, main.cleanup_complete) == (
        {"final": "concern"}, route == "settled", True)
    assert (sibling.authority_open, sibling.accepted, sibling.cleanup_complete) == (False, False, True)
