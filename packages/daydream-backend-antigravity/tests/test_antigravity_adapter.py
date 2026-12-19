import asyncio
import json
import os
from typing import TYPE_CHECKING, Any

import httpx2
import pytest
from agy_replay import AgyReplay, fixture_lines, install_agy, stall_when_blocked
from daydream_backend_antigravity import AntigravityBackend, AntigravityError
from mcp import ClientSession
from mcp.client.streamable_http import streamable_http_client

import daydream.backends as _db
from daydream import clock
from daydream.backends.driver import LifecycleCollector
from daydream.host_tools import HostToolBinding, HostToolFatal, UnsubmittedTurn

if TYPE_CHECKING:
    from pathlib import Path

    from pydantic import JsonValue
_FORMAT=("--input-format","stream-json","--output-format","stream-json")
_SCHEMA:dict[str,JsonValue]={"type":"object","properties":{"bug_found":{"type":"boolean"},"line":{"type":"integer"},
    "summary":{"type":"string"}},"required":["bug_found","line","summary"],"additionalProperties":False,}
_CONVERSATION="00000000-0000-4000-8000-000000000001"
_TRANSCRIPT=fixture_lines("read_only_host_tool.jsonl")
_INIT=_TRANSCRIPT[0]
_AGY_ERROR=('AGY_ERROR: {"short_error":"failed to construct executor: failed to resolve components: unknown '
    'component: tool \\"call_mcp_tool\\" not found in registry","status":"UNKNOWN","error_code":2,'
    '"code_kind":"grpc","retryable":false,"error_id":"e-1"}')
def _backend(model:str|None=None,effort:str|None=None,**environment:str)->AntigravityBackend:
    execution=_db.BackendExecutionInput.from_environment({"PATH":os.environ["PATH"],**environment},backend="antigravity"
        )
    return AntigravityBackend(model,reasoning_effort=effort,execution_input=execution)
def _result(**fields:object)->str:
    usage={"input_tokens":0,"output_tokens":0,"thinking_tokens":0,"cache_read_tokens":0,"total_tokens":0}
    return json.dumps({"event":"result","result":{"conversation_id":_CONVERSATION,"response":"","duration_seconds":6.1,
        "num_turns":1,"usage":usage,**fields}})
def _step(index:object,step_type:str,state:str,**fields:object)->str:
    return json.dumps({"event":"step_update","step_update":{"conversation_id":_CONVERSATION,"step_index":index,"state":
        state,"step_type":step_type,**fields}})
async def _events(backend:AntigravityBackend,cwd:Path,prompt:str,**options:Any)->list[_db.AgentEvent]:  # noqa: ANN401
    return[event async for event in backend.execute(cwd,_db.AgentRequest(prompt,**options))]
async def test_mutating_turns_pass_native_controls_and_return_schema_output(monkeypatch:pytest.MonkeyPatch,tmp_path:Path
    ,)->None:
    structured=fixture_lines("structured_output.jsonl")
    replay=install_agy(monkeypatch,structured,structured)
    home=tmp_path/"agy-home"
    monkeypatch.setenv("DAYDREAM_ANTIGRAVITY_HOME","/ambient-home-must-not-be-read")
    backend=_backend("gemini-3.8-pro","low",HOME="/operator-home",DAYDREAM_ANTIGRAVITY_HOME=str(home))
    token=_db.ContinuationToken("antigravity",{"conversation_id":"previous"})
    events=await _events(backend,tmp_path,"Fix calc.py",output=_db.JsonOutput(_SCHEMA),continuation=token)
    await _events(backend,tmp_path,"Again",continuation=token,persist_session=False)
    assert "  - finish\n" in replay.run_files[0][".agents/agents/daydream-edit.md"]
    result=next(e for e in reversed(events)if isinstance(e,_db.ResultEvent))
    assert result.structured_output=={"bug_found":True,"line":2,"summary":"add subtracts"}
@pytest.mark.parametrize(("version","refusal"),[("1.5.14","older than the verified floor"),("agy 1.5.15 (stable)",
    "did not report a bare X.Y.Z"),(None,"could not be started"),("1.6.0",None),])
async def test_version_floor_is_checked_before_the_first_invocation(monkeypatch:pytest.MonkeyPatch,tmp_path:Path,version
    :str|None,refusal:str|None,)->None:
    replay=install_agy(monkeypatch,_TRANSCRIPT,version=version or "")
    if version is None:
        async def missing(*_args:object,**_kwargs:object)->None:
            raise FileNotFoundError("agy")
        monkeypatch.setattr("daydream.backends.driver.asyncio.create_subprocess_exec",missing)
    backend=_backend()
    if refusal is None:
        events=await _events(backend,tmp_path,"Review",read_only=True)
        (diagnostic,)=(event for event in events if isinstance(event,_db.DiagnosticEvent))
        assert diagnostic.metadata=={"observed":"1.6.0","verified":"1.5.15","newer_than_verified":True}
        return
    with pytest.raises(AntigravityError,match=refusal)as raised:
        await _events(backend,tmp_path,"Review",read_only=True)
    assert "requires agy 1.5.15 or newer" in str(raised.value)
    assert(raised.value.category,raised.value.retryable)==("AUTH_CONFIG",False)
    assert replay.invocations==[]
@pytest.mark.parametrize(("script","expected"),[pytest.param(([_result(status="ERROR",error="interrupted")],1,[
    "error: interrupted"]),("CANCELLED",False,"interrupted"),id="interrupt"),pytest.param(([_result(status="ERROR",error
    ="authentication failed or timed out")],1,["Sign in at https://accounts.example/o/oauth2/auth"]),("AUTH_CONFIG",
    False,"DAYDREAM_ANTIGRAVITY_HOME"),id="no-credentials"),pytest.param(([],3,[_AGY_ERROR]),("PROCESS_EXIT",False,
    "unknown component"),id="startup-not-retryable"),pytest.param(([],3,[_AGY_ERROR.replace('"retryable":false',
    '"retryable":true')]),("PROCESS_EXIT",True,"return code 3"),id="startup-retryable"),pytest.param(([],3,["x"*70_000])
    ,("PROCESS_EXIT",False,"exceeded stream limit"),id="oversized-stderr"),pytest.param((_TRANSCRIPT[:5],0,None),(
    "TRANSPORT",None,"without a terminal result"),id="truncated"),pytest.param(([_INIT,_result(status="ERROR",error=
    "quota exhausted")],0,None),("TRANSPORT",False,"quota exhausted"),id="error-status"),pytest.param(([_TRANSCRIPT[-1]]
    ,0,None),("TRANSPORT",False,"did not succeed"),id="success-without-init"),pytest.param(([_INIT.replace(
    "daydream-review","default"),*_TRANSCRIPT[1:]],0,None),("TRANSPORT",False,"custom agent"),id="default-agent"),pytest
    .param((_TRANSCRIPT[1:],0,None),("TRANSPORT",False,"before naming its agent"),id="step-before-init"),])
async def test_unsuccessful_turns_are_classified_and_cleaned_up(monkeypatch:pytest.MonkeyPatch,tmp_path:Path,script:
    tuple[list[str],int,list[str]|None],expected:tuple[str,bool|None,str],)->None:
    (lines,exit_code,stderr),(category,retryable,message)=script,expected
    install_agy(monkeypatch,lines,exit_code=exit_code,stderr_lines=stderr)
    with pytest.raises(AntigravityError,match=message)as raised:
        await _events(_backend(),tmp_path,"Review",read_only=True)
    assert(raised.value.category,getattr(raised.value,"retryable",None))==(category,retryable)
async def test_a_result_without_stream_close_is_not_retried(monkeypatch:pytest.MonkeyPatch,tmp_path:Path)->None:
    install_agy(monkeypatch,[_INIT.replace("daydream-review","daydream-edit"),_result(status="SUCCESS")],hang=True)
    stall_when_blocked(monkeypatch)
    with pytest.raises(AntigravityError,match="did not close its output")as raised:
        await _events(_backend(),tmp_path,"Fix calc.py")
    assert(raised.value.category,raised.value.retryable)==("TIMEOUT",False)
async def test_shapes_outside_the_recorded_contract_are_reported_not_interpreted(monkeypatch:pytest.MonkeyPatch,tmp_path
    :Path,)->None:
    tool={"name":"list_dir","parameters":{"DirectoryPath":"."}}
    install_agy(monkeypatch,[_INIT,"","not json",'["event"]','{"event":"notice","notice":{"text":"update available"}}',
        _step(1,"planning","DONE"),_step(2,"tool","PAUSED",tool_name="list_dir",tool_info=tool),_step(3,"tool","DONE",
        tool_info={"parameters":{}}),_step("4","tool","DONE",tool_name="list_dir",tool_info=tool),_step(5,
        "agent_response","DONE",usage={"input_tokens":"many","output_tokens":1}),_step(6,"tool","DONE",tool_name=
        "list_dir",tool_info=tool,duration_seconds=True),_result(status="SUCCESS",denied_actions=[{"action":"shell",
        "display_name":"Shell"}]),_step(7,"finish","DONE"),])
    events=await _events(_backend(),tmp_path,"Review",read_only=True)
    assert[(type(event).__name__,event.id)for event in events if isinstance(event,_db.ToolStartEvent|_db.ToolResultEvent
        )]==[("ToolStartEvent","step-6"),("ToolResultEvent","step-6")]
async def test_unsupported_requests_start_no_process(monkeypatch:pytest.MonkeyPatch,tmp_path:Path)->None:
    replay=install_agy(monkeypatch,_TRANSCRIPT)
    backend=_backend()
    binding=HostToolBinding(deadline=clock.monotonic()+30,accept=lambda value:value)
    token=_db.ContinuationToken("antigravity",{"conversation_id":"previous"})
    host=_db.HostToolOutput(_SCHEMA,binding)
    unsupported:tuple[dict[str,Any],...]=({"output":host},{"output":host,"read_only":True,"continuation":token},{
        "instructions":"policy"})
    for arguments in unsupported:
        with pytest.raises(ValueError,match=r"fresh read-only invocation|only with host tools"):
            await _events(backend,tmp_path,"Review",**arguments)
    assert replay.spawner.argvs==[]
async def _host_turn(monkeypatch:pytest.MonkeyPatch,tmp_path:Path,binding:HostToolBinding,lines:list[str],*,list_tools:
    bool,submission:dict[str,Any]|None,)->tuple[AgyReplay,list[_db.AgentEvent],asyncio.Task[None]]:
    replay=install_agy(monkeypatch,[],hang=True)
    events:list[_db.AgentEvent]=[]
    request=_db.AgentRequest("Review calc.py",output=_db.HostToolOutput(_SCHEMA,binding),read_only=True,instructions=
        "HOST POLICY")
    async def consume()->None:
        async for event in _backend().execute(tmp_path,request):
            events.append(event)  # noqa: PERF401 - events before a failure are asserted
    turn=asyncio.create_task(consume())
    await replay.spawner.wait_for_read(1)
    server=json.loads(replay.run_files[0][".agents/mcp_config.json"])["mcpServers"]["daydream"]
    if list_tools:
        async with(httpx2.AsyncClient(headers=server["headers"],timeout=30.0)as http_client,streamable_http_client(
            server["url"],http_client=http_client)as(read,write),ClientSession(read,write)as session,):
            await session.initialize()
            assert[tool.name for tool in(await session.list_tools()).tools]==["structured_output"]
            if submission is not None:
                wrong=await session.call_tool("daydream:structured_output",submission)
                assert wrong.is_error
                assert "call one of these by its exact name: structured_output" in str(wrong.content)
                assert not(await session.call_tool("structured_output",submission)).is_error
    replay.spawner.procs[1].finish(lines)
    return replay,events,turn
async def test_host_tool_turn_settles_on_the_accepted_submission(monkeypatch:pytest.MonkeyPatch,tmp_path:Path,)->None:
    accepted:list[Any]=[]
    def accept(value:object)->dict[str,Any]:
        accepted.append(value)
        return{"accepted":True}
    binding=HostToolBinding(deadline=clock.monotonic()+30,accept=accept)
    lifecycle=LifecycleCollector(attempt=1,started_at=clock.monotonic())
    bound=lifecycle.bind()
    try:
        submission={"bug_found":True,"line":2,"summary":"add subtracts"}
        replay,_,turn=await _host_turn(monkeypatch,tmp_path,binding,_TRANSCRIPT,list_tools=True,submission=submission)
        await turn
    finally:
        LifecycleCollector.reset(bound)
    lifecycle.finalize()
    (argv,)=replay.invocations
    files,environment=replay.run_files[0],replay.spawner.kwargs[1]["env"]
    bearer=json.loads(files[".agents/mcp_config.json"])["mcpServers"]["daydream"]["headers"]["Authorization"]
    token=bearer.removeprefix("Bearer ")
    exposed=(*argv,*environment.values(),replay.spawner.procs[1].stdin.data.decode(),*(text for name,text in files.items
        ()if name!=".agents/mcp_config.json"))
    assert not any(token in text for text in exposed)
@pytest.mark.parametrize(("list_tools","fixture","error","message"),[pytest.param(False,"read_only_host_tool.jsonl",
    HostToolFatal,"did not list the host tools",id="not-ready"),pytest.param(True,"denied_mcp_call.jsonl",
    AntigravityError,"denied a host tool call",id="denied-action"),pytest.param(True,"read_only_host_tool.jsonl",
    UnsubmittedTurn,"without an accepted",id="unsubmitted"),])
async def test_host_tool_turn_without_acceptance_fails(monkeypatch:pytest.MonkeyPatch,tmp_path:Path,*,list_tools:bool,
    fixture:str,error:type[Exception],message:str,)->None:
    binding=HostToolBinding(deadline=clock.monotonic()+30,accept=lambda value:value)
    replay,_,turn=await _host_turn(monkeypatch,tmp_path,binding,fixture_lines(fixture),list_tools=list_tools,
        submission=None)
    with pytest.raises(error,match=message):
        await turn
    assert not replay.run_dirs[0].exists()
async def test_cancelling_a_turn_reaps_its_process_and_removes_its_run_directory(monkeypatch:pytest.MonkeyPatch,tmp_path
    :Path,)->None:
    replay=install_agy(monkeypatch,[_INIT],hang=True)
    turn=asyncio.create_task(_events(_backend(),tmp_path,"Review",read_only=True))
    await replay.spawner.wait_for_read(1)
    turn.cancel()
    with pytest.raises(asyncio.CancelledError):
        await turn
