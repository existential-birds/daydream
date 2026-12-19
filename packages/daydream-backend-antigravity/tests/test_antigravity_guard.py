import io
import json
import shlex
import subprocess
import sys
from typing import TYPE_CHECKING

import daydream_backend_antigravity.run_directory as _dr
from daydream_backend_antigravity.guard import main

if TYPE_CHECKING:
    from pathlib import Path

    import pytest
_BEARER="callback-secret-123"
def _files(created:_dr.RunDirectory)->dict[str,str]:
    return{p.relative_to(created.path).as_posix():p.read_text()for p in created.path.rglob("*")if p.is_file()}
def _payload(name:object,args:object)->str:
    return json.dumps({"hookEventName":"PreToolUse","cwd":"/","toolCall":{"id":"c","name":name,"args":args}})
def test_hook_command_denies_unless_the_policy_allows(monkeypatch:pytest.MonkeyPatch,tmp_path:Path,capsys:pytest.
    CaptureFixture[str],)->None:
    monkeypatch.setattr("tempfile.tempdir",str(tmp_path))
    (tmp_path/"ws").mkdir()
    created=_dr.create_run_directory(tmp_path/"ws",read_only=False,instructions=None,mcp=_dr.McpServer(
        "http://127.0.0.1:1/mcp",_BEARER))
    (tmp_path/"ws"/"link").symlink_to(created.path)
    (hook,)=json.loads(_files(created)[".agents/hooks.json"])["daydream"]["PreToolUse"]
    argv=shlex.split(hook["hooks"][0]["command"])
    def run(stdin:str)->tuple[int,str]:
        done=subprocess.run(argv,input=stdin,capture_output=True,text=True,timeout=30,check=False)
        return done.returncode,done.stdout
    read=_payload("read_file",{"Path":"calc.py"})
    assert run(read)==(0,"")
    code,out=run(_payload("read_file",{"Path":"link/.agents/mcp_config.json"}))
    denial=json.loads(out)
    assert(code,denial["decision"],"private run directory" in denial["reason"])==(0,"deny",True)
    code,out=run("not json")
    assert(code!=0,json.loads(out)["decision"])==(True,"deny")
    policy=created.path/"guard-policy.json"
    _check_tool_payloads(policy,monkeypatch,capsys)
    policy.write_text("{")
    code,out=run(read)
    assert(code!=0,json.loads(out)["decision"])==(True,"deny")
    created.remove()
def _check_tool_payloads(policy:Path,monkeypatch:pytest.MonkeyPatch,capsys:pytest.CaptureFixture[str])->None:
    def decide(stdin:str)->tuple[int,str]:
        monkeypatch.setattr(sys,"stdin",io.StringIO(stdin))
        code=main(["guard",str(policy)])
        return code,capsys.readouterr().out
    assert decide(_payload("call_mcp_tool",{"ServerName":"daydream","ToolName":"structured_output"}))==(0,"")
    assert decide(_payload("run_command",{"CommandLine":"make test 2>&1 && git commit -m 'fix & tidy'"}))==(0,"")
    for denied,reason in((_payload("ask_permission",{}),"not allowed"),(_payload("call_mcp_tool",{"ServerName":
        "operator"}),"own MCP server"),(_payload("run_command",{"CommandLine":"find / -name x"}),"dangerous command"),(
        _payload("run_command",{"CommandLine":"sleep 600 &"}),"background command"),(json.dumps({"toolCall":"read_file"}
        ),"payload is malformed")):
        code,out=decide(denied)
        denial=json.loads(out)
        assert(code,denial["decision"],reason in denial["reason"])==(0,"deny",True)
