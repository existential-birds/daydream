import asyncio
import errno
import os
import socket
import threading
from contextlib import aclosing
from dataclasses import replace
from typing import TYPE_CHECKING, Any
from unittest.mock import AsyncMock, patch
from urllib.parse import urlsplit

import pytest

import daydream.backends as _db
import tests.harness.fake_cli_process as _hf
from daydream import clock
from daydream.backends.codex import CodexBackend, CodexError
from daydream.backends.driver import LifecycleCollector
from daydream.host_tools import HostToolBinding, HostToolFatal, UnsubmittedTurn
from daydream.process_teardown import ProcessCleanupTimeout
from daydream.review_budget import BudgetLedger
from tests.harness.codex_lifecycle_cli import LifecycleMode, install_codex_lifecycle_cli
from tests.harness.events import jsonl as _jsonl, of as _of
from tests.harness.fake_clock import FakeClock

if TYPE_CHECKING:
    from collections.abc import Callable
    from pathlib import Path
_TERMINAL={"type":"turn.completed","usage":{"input_tokens":10,"output_tokens":5}}
_BASE_TURN=({"type":"thread.started","thread_id":"synthetic-1"},{"type":"item.completed","item":{"type":"agent_message",
    "id":"initial","text":"Synthetic initial commentary","phase":"commentary"}},{"type":"item.completed","item":{"type":
    "agent_message","id":"final","text":"Synthetic lifecycle response","phase":"final_answer"}},_TERMINAL,)
def _codex(**allowances:float)->CodexBackend:
    execution=_db.BackendExecutionInput.from_environment(dict(os.environ),backend="codex")
    return CodexBackend("fixture-model",execution_input=replace(execution,settings=_db.CodexSettings(**allowances)))
@pytest.mark.parametrize(("mode","category"),[("completed_next_turn",None),("unfinished_next_turn","TRANSPORT"),(
    "completed_chatter","TIMEOUT"),])
async def test_delayed_consumer_drains_finished_child_without_skipping_latest_turn(tmp_path:Path,monkeypatch:pytest.
    MonkeyPatch,mode:str,category:str|None,)->None:
    fake=FakeClock(monotonic_value=10.0).install(monkeypatch)
    tail:list[dict[str,Any]]=[{"type":"fixture.chatter"}]*1100 if mode=="completed_chatter" else[{"type":"turn.started"}
        ]
    if mode=="completed_next_turn":
        tail+=[{"type":"item.completed","item":{"type":"agent_message","id":"next-final","text":"Latest public turn",
            "phase":"final_answer"}},_TERMINAL]
    _hf.install_fake_cli_process(monkeypatch,"codex",lines=_jsonl(*_BASE_TURN,*tail))
    backend=_codex(terminal_drain_timeout_s=0.2)
    seen:list[_db.AgentEvent]=[]
    error:CodexError|None=None
    collector=LifecycleCollector(attempt=1,started_at=clock.monotonic())
    token=collector.bind()
    try:
        try:
            async for event in backend.execute(tmp_path,_hf.make_request("synthetic lifecycle request")):
                seen.append(event)
                if isinstance(event,_db.UsageEvent)and sum(isinstance(row,_db.UsageEvent)for row in seen)==1:
                    fake.advance(0.5)
        except CodexError as exc:
            error=exc
    finally:
        snapshot=collector.finalize()
        collector.reset(token)
    chatter=mode=="completed_chatter"
    assert(error.category if error else None,error.retryable if error else None,"terminal_drain" in str(error),
        "child exit 0 observed" in str(error))==(category,False if category else None,chatter,chatter)
    assert snapshot is not None
    assert(snapshot.returncode,snapshot.terminal_s is not None,snapshot.expired,snapshot.stdout_eof)==(0,True,
        "terminal_drain" if chatter else None,not chatter)
@pytest.mark.parametrize(("mode","stage"),[("terminal_eof_live_child","process_reap"),("repeated_terminal",
    "terminal_drain"),])
async def test_completed_codex_turn_has_bounded_failure_and_retains_evidence(tmp_path:Path,monkeypatch:pytest.
    MonkeyPatch,mode:str,stage:str,)->None:
    fake=FakeClock(monotonic_value=10.0).install(monkeypatch)
    extra:list[dict[str,Any]]=[_TERMINAL,{"type":"thread.started","thread_id":"chatter"},
        _TERMINAL]if mode=="repeated_terminal" else[]
    spawner=_hf.install_fake_cli_process(monkeypatch,"codex",lines=_jsonl(*_BASE_TURN,*extra),hang=True)
    mock_reap=AsyncMock(side_effect=TimeoutError)
    mock_term=AsyncMock(side_effect=ProcessCleanupTimeout("expired"))
    if mode=="repeated_terminal":
        _hf.patch_stall_when_blocked(monkeypatch)
        monkeypatch.setattr("daydream.backends.driver.terminate_process",mock_term)
    else:
        monkeypatch.setattr("daydream.backends.driver.CliProcess.reap",mock_reap)
    backend=_codex(terminal_drain_timeout_s=0.15,process_reap_timeout_s=0.15,cleanup_timeout_s=0.5)
    seen:list[_db.AgentEvent]=[]
    async def consume()->None:
        async for event in backend.execute(tmp_path,_hf.make_request("synthetic lifecycle request")):
            seen.append(event)
            if isinstance(event,_db.UsageEvent)and mode=="terminal_eof_live_child":
                spawner.procs[0].stdout.feed_eof()
            elif isinstance(event,_db.UsageEvent):
                fake.advance(0.05)
    unobserved="stdout EOF" if stage=="terminal_drain" else "actual child exit"
    with pytest.raises(CodexError,match=f"{stage}.*timeout after 0.15s.*{unobserved} was not observed")as failure:
        await consume()
    assert(failure.value.category,failure.value.retryable)==("TIMEOUT",False)
    assert _of(seen,_db.TextEvent)[-1].text=="Synthetic lifecycle response"
def _binding(limit:int,validate:Callable[[],None]|None=None)->HostToolBinding:
    ledger=BudgetLedger("host",deadline=200.0,limit=limit,start_floor=1)
    return HostToolBinding(budget=ledger,accept=lambda value:{"final":value},validate=validate)
async def _host_attempt(tmp_path:Path,name:str,bound:HostToolBinding,prompt:str,checking:threading.Event)->tuple[list[
    _db.AgentEvent],str|None]:
    events:list[_db.AgentEvent]=[]
    request=_hf.make_request(prompt,output_schema={"type":"object"},read_only=True,review_instructions=_INSTRUCTIONS,
        host_tools=bound)
    try:
        async with aclosing(_codex().execute(tmp_path,request))as stream:
            async for event in stream:
                events.append(event)
                if name=="revoked" and isinstance(event,_db.RequestEvent):
                    bound.close_attempt()
                if name=="ended during a check" and isinstance(event,_db.ToolStartEvent):
                    assert await asyncio.to_thread(checking.wait,30)
                    break
    except(CodexError,HostToolFatal,UnsubmittedTurn)as exc:
        return events,getattr(exc,"code",None)or getattr(exc,"category",None)
    return events,None
_INSTRUCTIONS='policy "quoted" back\\slash\ttab\r\nline \x01\x7f \u00e9 \U0001f600 \'\'\' # ${HOME}'
async def test_host_tool_outcomes_require_acceptance_and_zero_exit(tmp_path:Path,monkeypatch:pytest.MonkeyPatch,)->None:
    FakeClock(monotonic_value=100.0).install(monkeypatch)
    checking,checked=threading.Event(),threading.Event()
    def check()->None:
        checking.set()
        checked.wait(30)
    environment,outcomes=dict(os.environ),{}
    rows:tuple[tuple[str,LifecycleMode,str,int],...]=(("settled","healthy",'{"ok": true}',4),("failed exit",
        "nonzero_exit",'{"ok": true}',4),("revoked","healthy",'{"ok": true}',4),("overrun","healthy",
        '{"ok": true, "shells": 2}',2),("ended during a check","healthy",'{"ok": true}',4))
    try:
        for name,mode,prompt,limit in rows:
            served=install_codex_lifecycle_cli(tmp_path/mode/name,mode=mode)
            monkeypatch.setenv("PATH",f"{served.bin_dir}{os.pathsep}{environment['PATH']}")
            bound=_binding(limit,check if name=="ended during a check" else None)
            async with asyncio.timeout(30):
                events,stop=await _host_attempt(tmp_path,name,bound,prompt,checking)
            (observation,)=served.observations()
            await _hf.wait_for_process_group_gone(observation["pid"])
            monkeypatch.setenv("PATH",environment["PATH"])
            with pytest.raises(ConnectionRefusedError):
                socket.create_connection(("127.0.0.1",urlsplit(observation["host"]["overrides"][
                    "mcp_servers.daydream.url"]).port))
            outcomes[name]=(bound.accepted_result,bound.native_settled,bound.cleanup_complete,bound.closed,stop,[event.
                structured_output for event in events if isinstance(event,_db.ResultEvent)],bound.budget.charged)
    finally:
        checked.set()
    accepted={"final":{"ok":True}}
    assert outcomes=={
        "settled":(accepted,True,True,True,None,[accepted],1),
        "failed exit":(accepted,False,True,True,"PROCESS_EXIT",[],1),
        "revoked":(None,False,True,False,"STREAM_TRUNCATION",[None],0),
        "overrun":({"final":{"ok":True,"shells":2}},False,True,True,"capacity_exhausted",[],2),
        "ended during a check":(None,False,True,False,None,[],0)}
_NATIVE_FAILURE={"type":"item.completed","item":{"id":"item_1","type":"mcp_tool_call","server":"daydream","tool":
    "structured_output","arguments":{},"result":None,"error":{"message":"tool call requires approval"},"status":"failed"
    }}
_SHELL={"type":"item.started","item":{"type":"command_execution","id":"shell","command":"ls"}}
_PATCHED={"type":"item.completed","item":{"type":"file_change","id":"patch","file_path":"a.py"}}
@pytest.mark.parametrize(("lines","code","reason"),[([_NATIVE_FAILURE],None,
    "Codex failed a host tool call itself before acceptance.*requires approval"),([{"type":"turn.started"}],
    "native_readiness","did not list"),([_SHELL,_PATCHED],"capacity_exhausted","allocation exhausted"),(OSError(errno.
    E2BIG,"Argument list too long"),None,"exceed this platform's single-argument size"),])
async def test_bound_invocation_stops_report_what_happened(tmp_path:Path,monkeypatch:pytest.MonkeyPatch,lines:list[dict[
    str,Any]]|OSError,code:str|None,reason:str,)->None:
    FakeClock(monotonic_value=100.0).install(monkeypatch)
    bound=_binding(1)
    spawn={"side_effect":lines}if isinstance(lines,OSError)else{"return_value":_hf.make_mock_process(_jsonl({"type":
        "thread.started","thread_id":"t"},*lines))}
    request=_hf.make_request("stopped",output_schema={"type":"object"},read_only=True,review_instructions="policy",
        host_tools=bound)
    with patch("daydream.backends.driver.asyncio.create_subprocess_exec",**spawn),pytest.raises((CodexError,
        HostToolFatal),match=reason)as stopped:
        assert not [e async for e in _codex().execute(tmp_path,request) if isinstance(e,_db.ResultEvent)]
    assert(getattr(stopped.value,"code",None),bound.fatal_error)==(code,stopped.value if code else None)
    assert (bound.closed,bound.cleanup_complete,bound.possibly_accepted)==(code is not None,True,False)
