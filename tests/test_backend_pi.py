import asyncio
import json
import os
import sys
from dataclasses import replace
from pathlib import Path
from typing import TYPE_CHECKING, Any, cast
from unittest.mock import AsyncMock, patch

import pytest

import daydream.backends as _db
import tests.harness.fake_cli_process as _hf
from daydream import agent, clock
from daydream.backends.driver import StreamStalledError
from daydream.backends.pi import PiBackend, PiError
from daydream.backends.pi_hosted import UnsupportedHostedPolicy, check_hosted_request
from daydream.committed_review_prompts import DispatchPromptOptions, build_dispatch_instructions
from daydream.evidence.models import DaydreamPhase
from daydream.host_tool_state import PI_VERSION, HostTool
from daydream.host_tools import HostToolBinding, UnsubmittedTurn
from daydream.review_budget import BudgetExhausted, BudgetLedger
from tests.harness.events import first as _first
from tests.harness.host_tools import authorized_client as _client, post as _post, submit as _submit
from tests.harness.trajectory import make_recorder

if TYPE_CHECKING:
    from collections.abc import Awaitable, Callable

    from pydantic import JsonValue
_SPAWN="daydream.backends.driver.asyncio.create_subprocess_exec"
_SCHEMA:dict[str,JsonValue]={"type":"object","properties":{"answer":{"type":"string"}},"required":["answer"]}
def _row(kind:str,**fields:object)->str:
    return json.dumps({"type":kind,**fields})
def _turn(stop:str="stop",**message:object)->list[str]:
    return[_row("turn_start"),_row("turn_end",message={"role":"assistant","stopReason":stop,**message})]
def _end(**message:object)->str:
    return _row("message_end",message={"role":"assistant",**message})
def _tool(call_id:str,name:str,**end:object)->list[str]:
    return[_row("tool_execution_start",toolCallId=call_id,toolName=name,args={}),_row("tool_execution_end",toolCallId=
        call_id,toolName=name,**end)]
def _submission(answer:str,*,call_id:str="submit",error:bool=False)->list[str]:
    call={"type":"toolCall","id":call_id,"name":"structured_output","arguments":{"answer":answer}}
    return[_end(content=[call],stopReason="toolUse"),*_tool(call_id,"structured_output",isError=error,result={"content":
        [{"type":"text","text":"ok"}],"details":call["arguments"]})]
async def _run(backend:PiBackend,lines:list[str],request:_db.AgentRequest|str="p",*,returncode:int=0,cwd:Path=Path(
    "/tmp"))->tuple[list[_db.AgentEvent],AsyncMock]:
    process=_hf.make_mock_process(lines)
    process.returncode=process.wait.return_value=returncode
    return await _hf.replay_process(backend,process,cwd,request)
@pytest.fixture
def pi_workspace(tmp_path:Path,monkeypatch:pytest.MonkeyPatch)->Path:
    (tmp_path/".pi").mkdir()
    (tmp_path/".pi/settings.json").write_text('{"defaultProvider": "openai", "defaultModel": "gpt-5.6-luna"}')
    monkeypatch.setenv("PI_CODING_AGENT_DIR",str(tmp_path/"pi-agent"))
    for name in("PI_PROVIDER","PI_THINKING","PI_API_KEY"):
        monkeypatch.delenv(name,raising=False)
    return tmp_path
async def test_request_argv_controls_prompt_files_and_prose_schemas(pi_workspace:Path)->None:
    request=_db.AgentRequest("Review it",_db.JsonOutput(_SCHEMA),read_only=True,persist_session=False,instructions=
        "Assigned files only",tool_call_budget=7)
    settled=["{}",*_submission("done"),*_turn(),_row("agent_settled")]
    _,spawn=await _run(PiBackend(model="fixture-model",reasoning_effort="high"),settled,request)
    argv=list(spawn.call_args.args)
    assert argv[:3]==["pi","--mode","json"]
    assert{flag:argv[argv.index(flag)+1]for flag in("--model","--provider","--thinking","--tools")}=={"--model":
        "fixture-model","--provider":"nous","--thinking":"high","--tools":"read,find,ls,grep,structured_output"}
    await _run(PiBackend(model="fixture-model",reasoning_effort="high"),settled,_db.AgentRequest("Review it",_db.
        JsonOutput(_SCHEMA),read_only=True,persist_session=False,tool_call_budget=7))
    sibling=_db.AgentRequest("Review sibling",_db.JsonOutput(_SCHEMA),read_only=True,persist_session=False,instructions=
        "Assigned files only",deadline=clock.monotonic()+600.0,tool_call_budget=11)
    await _run(PiBackend(model="fixture-model",reasoning_effort="high"),settled,sibling)
    async def capture_spawn(*_args:str,**_kwargs:object)->object:
        return _hf.make_mock_process(settled)
    opts=DispatchPromptOptions(supplied=True,incremental_admission=False,focused_cross=False,advisory_hints=False)
    with patch(_SPAWN,side_effect=capture_spawn):
        for token,calls,wall_s in(("a"*32,8,120.0),("b"*32,12,345.5)):
            instructions=build_dispatch_instructions("discovery","Check correctness.",token,opts)
            await agent.run_agent(PiBackend(model="fixture-model",reasoning_effort="high"),pi_workspace,
                f"{token} Begin discovery.",phase=DaydreamPhase.REVIEW,output_schema=_SCHEMA,read_only=True,
                persist_session=False,budget=BudgetLedger("review",deadline=clock.monotonic()+wall_s,limit=calls,
                start_floor=1),review_system_instructions=instructions)
    prose=_db.AgentRequest("Answer",_db.JsonOutput(_SCHEMA,validate=False))
    await _run(PiBackend(model="m"),["{}",*_submission("ignored"),*_turn()],prose)
@pytest.mark.usefixtures("pi_workspace")
async def test_pi_api_key_maps_to_provider_credentials_and_never_enters_argv(caplog:pytest.LogCaptureFixture)->None:
    for provider,expected in(("zai","ZAI_API_KEY"),("custom-provider",None)):
        execution=_db.BackendExecutionInput.from_environment({**os.environ,"PI_PROVIDER":provider,"PI_API_KEY":
            "captured-run-key"},backend="pi")
        with caplog.at_level("WARNING"):
            _,spawn=await _run(PiBackend(model="m",execution_input=execution),["{}",*_turn()])
        argv,env=list(spawn.call_args.args),spawn.call_args.kwargs["env"]
        assert(argv[argv.index("--provider")+1],"captured-run-key" in argv,"PI_API_KEY" in env,
            env.get(expected or "unset"))==(provider,False,False,"captured-run-key"if expected else None)
    assert(any("PI_API_KEY"in r.getMessage()for r in caplog.records),"captured-run-key"not in caplog.text)==(True,True)
async def test_bound_pi_context_preserves_native_configuration_and_auth_refresh(pi_workspace:Path)->None:
    backend=PiBackend(cwd=pi_workspace)
    for candidate in(backend,PiBackend()):
        _,spawn=await _run(candidate,["{}",*_turn()],cwd=pi_workspace)
    agent_dir,snapshot=pi_workspace/"pi-agent",pi_workspace/"snapshot"
    agent_dir.mkdir()
    snapshot.mkdir()
    backend.bind_review_context(pi_workspace)
    (agent_dir/"auth.json").write_text('{"refreshed": true}')
    _,spawn=await _run(backend,["{}",*_turn()],cwd=snapshot)
    argv=list(spawn.call_args.args)
    assert({"--model","--provider"}.isdisjoint(argv),"--no-context-files" in argv)==(True,True)
    (pi_workspace/".pi/settings.json").write_text(json.dumps({"defaultProvider":"another-run"}))
    with pytest.raises(PiError,match="start a new run"):
        await _run(backend,["{}",*_turn()],cwd=snapshot)
@pytest.mark.parametrize("fault",["none","failed-last","unsettled","late-exit","oversized","nested"])
async def test_native_output_requires_settled_successful_submission(fault:str)->None:
    lines=["{}",*_submission("first",call_id="a"),*_submission("x"*(129*1024)if fault=="oversized" else "last",call_id=
        "b",error=fault=="failed-last"),*_turn("toolUse"),*([]if fault=="unsettled" else[_row("agent_settled")])]
    if fault=="nested":
        lines.insert(1,_row("tool_execution_start",toolCallId="n",toolName="structured_output",parentToolCallId="p",args
            ={}))
    request=_db.AgentRequest("Answer",_db.JsonOutput(_SCHEMA))
    if fault in{"none","failed-last"}:
        await _run(PiBackend(model="m"),lines,request)
        return
    with pytest.raises(PiError)as raised:
        await _run(PiBackend(model="m"),lines,request,returncode=7 if fault=="late-exit" else 0)
    assert raised.value.category==("PROCESS_EXIT" if fault=="late-exit" else "STREAM_TRUNCATION")
async def test_observations_scrub_native_credentials_and_resume_the_session(tmp_path:Path,monkeypatch:pytest.MonkeyPatch
    ,)->None:
    (tmp_path/"auth.json").write_text(json.dumps({"nous":{"type":"api_key","key":"sk-native-secret"}}))
    monkeypatch.setenv("PI_CODING_AGENT_DIR",str(tmp_path))
    lines=["{}",_row("daydream_system_prompt",system_prompt="assembled prompt",tools=[{"name":"read","parameters":{},
        "description":"read"},{"name":"broken"}]),_end(content=[{"type":"text","text":"the key is sk-native-secret"}]),*
        _tool("r","read",isError=True,result={"content":[{"type":"text","text":"a"},{"type":"text","text":"b"}],
        "details":{"truncation":{"truncated":True,"content":"copied"}}}),*_turn()]
    token = _db.ContinuationToken("pi", {"session_id": "pi_ses_old"})
    events, spawn = await _run(PiBackend(model="m"), lines,
                               _db.AgentRequest("p", continuation=token, persist_session=True), cwd=tmp_path)
    result = _first(events, _db.ToolResultEvent)
    assert (result.id, result.output, result.is_error, result.details) == (
        "r", "a\nb", True, {"truncation": {"truncated": True}})
    assert [(e.system_prompt, e.tools) for e in events if isinstance(e, _db.RequestEvent)][1:] == [
        ("assembled prompt", None)]  # One malformed declaration withholds the whole list.
    assert "sk-native-secret" not in repr(events)
    argv = list(spawn.call_args.args)
    assert argv[argv.index("--session-id") + 1] == "pi_ses_old"
    assert _first(events, _db.ResultEvent).continuation == token
@pytest.mark.parametrize(("active_tool","deadline_s","expected"),[(False,None,600.0),(True,None,2700.0),(False,5.0,5.0)]
    )
async def test_idle_window_follows_active_tools_and_the_deadline_is_a_budget_stop(monkeypatch:pytest.MonkeyPatch,
    active_tool:bool,deadline_s:float|None,expected:float,)->None:  # noqa: FBT001
    lines=["{}",*_tool("t","read")[:int(active_tool)]]
    _hf.install_fake_cli_process(monkeypatch,"pi",lines=lines,hang=True)
    seen=_hf.patch_stall_when_blocked(monkeypatch)
    deadline=None if deadline_s is None else clock.monotonic()+deadline_s
    with pytest.raises(BudgetExhausted if deadline_s else StreamStalledError):
        async for _ in PiBackend(model="m").execute(Path("/tmp"),_db.AgentRequest("p",deadline=deadline)):
            pass
    assert seen[-1]==pytest.approx(expected,abs=0.5)
async def test_cancel_terminates_then_kills(monkeypatch:pytest.MonkeyPatch)->None:
    monkeypatch.setattr("daydream.process_teardown.TERMINATE_GRACE_S",0.0)
    spawner=_hf.install_fake_cli_process(monkeypatch,"pi",lines=["{}"],hang=True,ignore_sigterm=True)
    backend,fake_exec=PiBackend(model="m"),asyncio.create_subprocess_exec
    spawning,release=asyncio.Event(),asyncio.Event()
    stream=backend.execute(Path("/tmp"),_db.AgentRequest("p"))
    assert isinstance(await anext(stream),_db.RequestEvent)
    consumer=asyncio.create_task(_hf.collect(stream,[]))
    await spawner.wait_for_read()
    async def gated_exec(*args:object,**kwargs:object)->object:
        spawning.set()
        await release.wait()
        return await fake_exec(*args,**kwargs)  # type: ignore[arg-type]
    monkeypatch.setattr(_SPAWN,gated_exec)
    late=asyncio.create_task(_hf.collect(backend.execute(Path("/tmp"),_db.AgentRequest("p")),[]))
    await spawning.wait()
    await backend.cancel()
    proc=spawner.procs[0]
    assert(proc.terminate_calls,proc.kill_calls,proc.reaped)==(1,1,True)
    with pytest.raises(PiError):
        await consumer
    release.set()
    await spawner.wait_for_read(1)
    late.cancel()
    with pytest.raises(asyncio.CancelledError):
        await late
    assert (spawner.procs[1].terminate_calls, spawner.procs[1].reaped) == (1, True)
async def test_process_exit_records_a_redacted_bounded_tail(tmp_path:Path,monkeypatch:pytest.MonkeyPatch)->None:
    binary=tmp_path/"bin"
    binary.mkdir()
    child=binary/"pi"
    child.write_text(f"#!{sys.executable}\n"+"""
import sys
print(*(f'early diagnostic {i}' for i in range(25)), 'TOKEN=private-stderr-canary; ' + 'safe ' * 1000,
      '-----BEGIN PRIVATE KEY-----', *(f'private-pem-body-canary-{i}' for i in range(3)),
      '-----END PRIVATE KEY-----', sep='\\n', file=sys.stderr, flush=True)
raise SystemExit(7)
"""
        )
    child.chmod(0o700)
    monkeypatch.setenv("PATH",str(binary)+os.pathsep+os.environ["PATH"])
    events:list[_db.AgentEvent]=[]
    with pytest.raises(PiError,match="return code 7")as raised:
        await _hf.collect(PiBackend(model="m").execute(tmp_path,_db.AgentRequest("p")),events)
    assert (raised.value.category,raised.value.retryable)==("PROCESS_EXIT",False)
    failure=_first(events,_db.DiagnosticEvent,"pi_process_failure")
    tail=cast("list[str]",failure.metadata["diagnostic_tail"])
    assert (failure.metadata["process_returncode"],len(tail),max(map(len,tail))<=1024,
        "canary" in json.dumps(tail))==(7,20,True,False)
def _host_peer(monkeypatch:pytest.MonkeyPatch,case:str)->list[_hf.FakeCliProcess]:
    monkeypatch.setenv("PATH","")
    procs:list[_hf.FakeCliProcess]=[]
    async def converse(env:dict[str,str],proc:_hf.FakeCliProcess)->None:
        packet=json.loads(Path(env["DAYDREAM_PI_PACKET"]).read_text())
        host=packet["host"]
        async with _client(host["url"],host["authorization"])as client:
            await _post(client,"/ready",{"schemas":packet["schemas"],"native_limits":{}})
            lines={"refused":["{}",_row("daydream_host_tools_failed")],"fatal":["{}",_row("daydream_host_tools_ready"),
                _row("daydream_host_tool_fatal",id="s",outcome="fatal",error="TOKEN=fatal-canary")]}.get(case,["{}",_row
                ("daydream_host_tools_ready")])
            if case=="accepted":
                tools:list[dict[str,object]]=[{"name":name,"description":"Read","parameters":{"type":"object"},
                    "sourceInfo":{"path":env["DAYDREAM_PI_PACKET"]}}for name in("read","grep","ls","find")]
                tools.append({"name":"structured_output","description":host["authorization"],"parameters":{**packet[
                    "schemas"]["structured_output"],"examples":[packet["source_root"],env["DAYDREAM_PI_PACKET"]]}})
                lines.append(_row("daydream_system_prompt",system_prompt="assembled",tools=tools))
                await client.post("/admit",json={"id":"r","name":"read"})
                reply=await _submit(client,"s",{"answer":"ok"})
                assert reply["is_error"]is False
        proc.finish([*lines,*_turn("toolUse"),_row("agent_settled")])
    async def fake_exec(*argv:str,env:dict[str,str],**_kwargs:object)->_hf.FakeCliProcess:
        version="1.6.0" if case=="old-version" else "1.10.0"
        proc=_hf.FakeCliProcess([version]if "--version" in argv else[],hang="--version" not in argv)
        procs.append(proc)
        if "--version" not in argv:
            asyncio.get_running_loop().create_task(converse(env,proc))
        return proc
    monkeypatch.setattr(_SPAWN,fake_exec)
    return procs
@pytest.mark.parametrize("case",["accepted","unsubmitted","old-version","refused","fatal"])
async def test_host_tools_admit_and_accept_through_the_shared_endpoint(monkeypatch:pytest.MonkeyPatch,case:str,tmp_path:
    Path,)->None:
    binding=HostToolBinding(deadline=clock.monotonic()+60,accept=lambda value:value)
    _host_peer(monkeypatch,case)
    request=_db.AgentRequest("Review",_db.HostToolOutput(_SCHEMA,binding),read_only=True,persist_session=False)
    expected={"accepted":None,"unsubmitted":UnsubmittedTurn,"old-version":PiError,"refused":PiError,"fatal":PiError}[
        case]
    if expected is not None:
        events:list[_db.AgentEvent]=[]
        with pytest.raises(expected):
            await _hf.collect(PiBackend(model="m").execute(Path("/tmp"),request),events)
        assert (binding.accepted,binding.accepted_result,"fatal-canary" in repr(events))==(False,None,False)
        return
    recorder=make_recorder(tmp_path)
    backend=PiBackend(model="m")
    backend.bind_review_context(tmp_path)
    async with recorder,recorder.invocation(phase=DaydreamPhase.REVIEW)as invocation:
        events=[event async for event in backend.execute(tmp_path,request)]
        for event in events:
            invocation.observe(event)
    assert binding.accepted_result=={"answer":"ok"}
async def test_hosted_policy_requires_a_fresh_read_only_bound_submission()->None:
    binding=HostToolBinding(deadline=clock.monotonic()+60,accept=lambda value:value)
    with pytest.raises(UnsupportedHostedPolicy,match="fresh, nonpersistent"):
        check_hosted_request(_db.AgentRequest("p",_db.HostToolOutput(_SCHEMA,binding),read_only=True),bound=True)
    binding.host_tools["unknown"]=binding.host_tools.get("unknown")  # type: ignore[assignment]
    request=_db.AgentRequest("p",_db.HostToolOutput(_SCHEMA,binding),read_only=True,persist_session=False)
    with pytest.raises(UnsupportedHostedPolicy,match="exact operator"):
        check_hosted_request(request,bound=True)
@pytest.mark.parametrize(("fault","message"),[("overlap","disjoint"),("loader","loader overrides"),("link",
    "auth.json cannot be a link"),("extensions","without packages"),("leftover","remove skills"),("drift",
    "changed after review binding")])
def test_hosted_binding_requires_an_isolated_resource_free_operator_directory(tmp_path:Path,fault:str,
    message:str)->None:
    operator,source=tmp_path/"operator",tmp_path/"source"
    operator.mkdir()
    source.mkdir()
    if fault=="link":
        (operator/"auth.json").symlink_to(source)
    if fault=="leftover":
        (operator/"skills").mkdir()
    (operator/"settings.json").write_text('{"extensions": ["x"]}' if fault=="extensions" else "{}")
    environment={"NODE_OPTIONS":"--require=x"}if fault=="loader" else{}
    settings=_db.PiSettings(provider="nous",agent_dir=source if fault=="overlap" else operator,hosted_read_only=True)
    backend=PiBackend(model="m",execution_input=replace(_db.BackendExecutionInput.from_environment(environment,backend=
        "pi"),settings=settings))
    if fault=="drift":
        backend.bind_review_context(source)
        (operator/"settings.json").write_text('{"defaultModel": "other"}')
    with pytest.raises(UnsupportedHostedPolicy,match=message):
        backend.bind_review_context(source)
_META="daydream_provider_stream_meta"
_SECRET_HEADERS={"Authorization":"Bearer auth-canary","Cookie":"session=cookie-canary","Set-Cookie":
    "sid=setcookie-canary","X-Api-Key":"apikey-canary"}
_SAFE_HEADERS={"x-request-id":"req-wire-1","x-openrouter-provider":"HeaderFallbackProvider","openai-processing-ms":"142"
    ,"x-ratelimit-remaining-requests":"99"}
_MODEL={"model":"deepseek/deepseek-v4.1-flash-1214","provider":"openrouter"}
_SAMPLING={"temperature":0.25,"top_p":0.9,"max_tokens":2048,"seed":7,"logprobs":True,"top_logprobs":2}
def _text(text:str)->dict[str,list[dict[str,str]]]:
    return{"content":[{"type":"text","text":text}]}
async def test_pi_wire_telemetry_rollout_metrics_tool_timing_and_compaction()->None:
    read={"name":"read","description":"Read","parameters":{"type":"object","properties":{"offset":{"anyOf":[{"type":
        "integer"},{"type":"null"}]}},"required":["offset"],"additionalProperties":False}}
    listing={"name":"ls","description":"List","parameters":{"type":"object","required":[]}}
    frames=[_row("session",id="wire-telemetry"),_row("daydream_provider_request",system_prompt="assembled",tools=[read,
        listing],sampling={**_SAMPLING,"messages":["ignored"],"api_key":"sk-never"}),_row("daydream_provider_response",
        status=200,headers={**{name.title():value for name,value in _SAFE_HEADERS.items()},**_SECRET_HEADERS}),_row(
        "turn_start"),_row("message_start",message={"role":"assistant"}),_row("message_update",assistantMessageEvent={
        "type":"text_delta","contentIndex":0,"delta":"hi"}),_row(_META,upstream_provider="Fireworks",prompt_token_ids=[
        101,202,303],token_ids=[404,505],logprobs=[{"token":"h","logprob":-0.1,"bytes":[104],"top_logprobs":[{"token":
        "h","logprob":-0.1}]},{"token":"i","logprob":-0.2,"bytes":[105]}]),_end(**_MODEL,responseId="resp-wire-1",
        stopReason="toolUse",content=_text("hi")["content"],usage={"input":100,"output":20,"cacheRead":5,"cacheWrite":15
        ,"reasoning":"bad","reasoningTokens":0,"cost":{"total":0.002}}),*_tool("call-timed","read",isError=False,
        durationMs=12.5,result=_text("x = 1")),*_tool("call-mono","ls",isError=False,result=_text("a.py")),_row(
        "turn_end",message={"role":"assistant",**_MODEL,"stopReason":"toolUse"}),_row("compaction_start",reason=
        "threshold"),_row("compaction_end",reason="threshold",aborted=False,willRetry=False,result={"summary":
        "TOKEN=secret-compaction-summary","tokensBefore":80000,"estimatedTokensAfter":20000,"usage":{"input":50,"output"
        :10,"reasoning":4,"cacheWrite":0,"cost":{"total":0.001}}}),_row("daydream_provider_request",system_prompt=
        "assembled",tools=[],sampling={"temperature":0.9}),_row("daydream_provider_response",status=429,headers={
        "X-OpenRouter-Provider":"StaleProvider"}),_row(_META,upstream_provider="StaleStream",token_ids=[999]),_row(
        "daydream_provider_request",sampling={"temperature":10**400}),_row("daydream_provider_response",status=200,
        headers={"X-Upstream-Provider":"Together","X-Envoy-Upstream-Service-Time":"88"}),_row("turn_start"),_row(
        "message_start",message={"role":"assistant"}),_row(_META,token_ids=[901,902],logprobs=[{"token":"done","logprob"
        :-0.3},{"token":"huge","logprob":10**400}]),_end(**_MODEL,stopReason="stop",content=_text("done")["content"],
        usage={"input":40,"output":30,"completion_tokens_details":{"reasoning_tokens":12},"cost":{"total":0.003}}),*
        _tool("call-overflow","ls",isError=False,durationMs=10**400,result=_text("ok")),_row("turn_end",message={"role":
        "assistant",**_MODEL,"stopReason":"stop"})]
    events, _ = await _run(PiBackend(model="fixture-model"),frames)
    gens = [cast("dict[str, Any]", ev.generation) for ev in events if isinstance(ev, _db.TurnEndEvent)]
    assert (not [c for c in ("canary", "secret-compaction-summary", "sk-never") if c in repr(events)],
            gens[0]["upstream_provider"], gens[0]["response_status"], gens[1]["upstream_provider"],
            gens[1]["truncated"], any(isinstance(ev, _db.DiagnosticEvent) and ev.code == "pi_compaction"
                                      for ev in events)) == (True, "Fireworks", 200, "Together", True, True)
def _bound_hosted_pi(tmp_path:Path,bindir:Path)->PiBackend:
    operator,source=tmp_path/"operator",tmp_path/"source"
    operator.mkdir(exist_ok=True)
    source.mkdir(exist_ok=True)
    (operator/"settings.json").write_text("{}")
    settings=_db.PiSettings(provider="nous",agent_dir=operator,hosted_read_only=True)
    execution=replace(_db.BackendExecutionInput.from_environment({"PATH":str(bindir)},backend="pi"),settings=settings)
    backend=PiBackend(model="m",execution_input=execution)
    backend.bind_review_context(source)
    return backend
def _make_fake_bin(bindir:Path,*,pi_target:Path|None=None)->None:
    bindir.mkdir()
    for name in("node","pi"):
        if name=="pi" and pi_target is not None:
            pi_target.write_text("#!/bin/sh\n")
            pi_target.chmod(0o700)
            (bindir/name).symlink_to(pi_target)
        else:
            script=bindir/name
            script.write_text("#!/bin/sh\n")
            script.chmod(0o700)
def _probe_exec(probed:list[str],replies:list[tuple[int,str]|Exception])->Callable[...,Awaitable[_hf.FakeCliProcess]]:
    async def fake_exec(*argv:str,**_kwargs:object)->_hf.FakeCliProcess:
        probed.append(argv[0])
        if argv[0]=="node":
            return _hf.FakeCliProcess(["v24.18.1"])
        reply=replies.pop(0)
        if isinstance(reply,Exception):
            raise reply
        proc=_hf.FakeCliProcess([reply[1]])
        proc.returncode=reply[0]
        return proc
    return fake_exec
async def _shim_probe(tmp_path:Path,mp:pytest.MonkeyPatch,probed:list[str],replies:list[tuple[int,str]|Exception],
    backend:PiBackend)->None:
    shim_bin,shim=tmp_path/"shim-bin",tmp_path/"volta-shim"
    shim_bin.mkdir()
    shim.write_text("#!/bin/sh\n")
    shim.chmod(0o700)
    (shim_bin/"node").symlink_to(shim)
    (shim_bin/"pi").symlink_to(shim)
    probed.clear()
    replies[:]=[(0,PI_VERSION)]
    shim_backend=_bound_hosted_pi(tmp_path,shim_bin)
    for _ in range(2):
        await shim_backend.validate_hosted_policy()
    assert probed == ["node", "pi"]
    mp.chdir(shim_bin)
    probed.clear()
    replies[:]=[(0,PI_VERSION),(0,PI_VERSION)]
    rel_backend=_bound_hosted_pi(tmp_path,Path())
    for _ in range(2):
        await rel_backend.validate_hosted_policy()
    assert probed == ["node", "pi", "node", "pi"]
    probed.clear()
    with mp.context()as scoped:
        scoped.setattr("daydream.backends.pi.PI_VERSION","9.9.9")
        with pytest.raises(UnsupportedHostedPolicy,match=rf"reported {PI_VERSION!r}; expected 9\.9\.9"):
            await backend.validate_hosted_policy()
    assert probed == []
    _make_fake_bin(bindir2:=tmp_path/"bin2")
    probed.clear()
    replies[:]=[(0,"1.6.0"),(1,PI_VERSION),OSError("missing"),(0,PI_VERSION)]
    backend2=_bound_hosted_pi(tmp_path,bindir2)
    for _ in range(3):
        with pytest.raises(UnsupportedHostedPolicy):
            await backend2.validate_hosted_policy()
    for _ in range(2):
        await backend2.validate_hosted_policy()
async def test_version_probe_cache_keys_on_binary_stat_and_never_caches_failures(tmp_path:Path,
    monkeypatch:pytest.MonkeyPatch)->None:
    monkeypatch.setattr("daydream.backends.pi._VERSION_CACHE",{})
    bindir,real_pi=tmp_path/"bin",tmp_path/"real-pi"
    _make_fake_bin(bindir,pi_target=real_pi)
    probed:list[str]=[]
    replies:list[tuple[int,str]|Exception]=[(0,PI_VERSION),(0,PI_VERSION)]
    monkeypatch.setattr(_SPAWN,_probe_exec(probed,replies))
    backend=_bound_hosted_pi(tmp_path,bindir)
    for _ in range(2):
        await backend.validate_hosted_policy()
    assert probed == ["node", "pi"]
    stat=real_pi.stat()
    real_pi.write_text("#!/bin/sh\n# updated binary\n")
    os.utime(real_pi,ns=(stat.st_atime_ns,stat.st_mtime_ns+1_000_000))
    await backend.validate_hosted_policy()
    assert probed == ["node", "pi", "pi"]
    await _shim_probe(tmp_path,monkeypatch,probed,replies,backend)
    assert probed == ["node", "pi", "pi", "pi", "pi"]
async def test_host_tool_packet_marks_only_read_only_tools_parallel(monkeypatch:pytest.MonkeyPatch,tmp_path:Path)->None:
    monkeypatch.setenv("PATH","")
    packets:list[dict[str,Any]]=[]
    async def fake_exec(*argv:str,env:dict[str,str],**_kwargs:object)->_hf.FakeCliProcess:
        if "--version" in argv:
            return _hf.FakeCliProcess([PI_VERSION])
        packet=json.loads(Path(env["DAYDREAM_PI_PACKET"]).read_text())
        packets.append(packet)
        if "host" not in packet:
            return _hf.FakeCliProcess(["{}",*_submission("done"),*_turn(),_row("agent_settled")])
        proc=_hf.FakeCliProcess([],hang=True)
        async def finish()->None:
            host=packet["host"]
            async with _client(host["url"],host["authorization"])as client:
                await _post(client,"/ready",{"schemas":packet["schemas"],"native_limits":{}})
                await _submit(client,"s",{"answer":"ok"})
            proc.finish(["{}",_row("daydream_host_tools_ready"),*_turn("toolUse"),_row("agent_settled")])
        asyncio.get_running_loop().create_task(finish())
        return proc
    monkeypatch.setattr(_SPAWN,fake_exec)
    tool_schema:dict[str,JsonValue]={"type":"object","properties":{},"additionalProperties":False}
    read_tool=HostTool(schema=tool_schema,callback=lambda _args:{"ok":True},mutating=False)
    write_tool=HostTool(schema=tool_schema,callback=lambda _args:{"ok":True},mutating=True)
    for host_tools in({"review_source":read_tool,"review_admit":write_tool},{"review_admit":write_tool}):
        binding=HostToolBinding(deadline=clock.monotonic()+60,accept=lambda value:value,host_tools=host_tools)
        request=_db.AgentRequest("Review",_db.HostToolOutput(_SCHEMA,binding),read_only=True,persist_session=False)
        await _hf.collect(PiBackend(model="m").execute(tmp_path,request),[])
    await _hf.collect(PiBackend(model="m").execute(tmp_path,_db.AgentRequest("Answer",_db.JsonOutput(_SCHEMA))),[])
    assert ([packet.get("parallel_tools") for packet in packets], "parallel_tools" in packets[2],
            set(packets[0]["schemas"])) == (
        [["review_source"], [], None], False, {"review_source", "review_admit", "structured_output"})
