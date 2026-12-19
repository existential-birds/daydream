import io
import json
import shlex
import stat
import subprocess
import sys
from typing import TYPE_CHECKING

import daydream_backend_antigravity.run_directory as _dr
from daydream_backend_antigravity.guard import load_policy, main

from daydream.backends.policy import ToolPolicy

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
    assert hook["matcher"]==".*"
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
def test_run_directory_files_match_the_invocation_profile(monkeypatch:pytest.MonkeyPatch,tmp_path:Path)->None:
    monkeypatch.setattr("tempfile.tempdir",str(tmp_path))
    style="Review policy: cite lines.\n# Output\nUse #7 style."
    review=_dr.create_run_directory(tmp_path,read_only=True,instructions=style)
    hosted=_dr.create_run_directory(tmp_path,read_only=True,instructions=None,
        mcp=_dr.McpServer("http://127.0.0.1:9/mcp",_BEARER))
    edit=_dr.create_run_directory(tmp_path,read_only=False,instructions=None)
    for created in(review,hosted,edit):
        assert stat.S_IMODE(created.path.stat().st_mode)==0o700
        assert all(stat.S_IMODE(p.stat().st_mode)==0o600 for p in created.path.rglob("*")if p.is_file())
        agent=_files(created)[f".agents/agents/{created.agent}.md"]
        head=agent.split("---")[1].splitlines()
        assert [line.removeprefix("  - ")for line in head if line.startswith("  - ")]==list(created.tools)
        assert (f"name: {created.agent}\n" in agent, "mainAgent: true\ninheritMcp: true\n" in agent)==(True,True)
    assert (review.tools,hosted.tools,edit.tools)==(_dr.READ_ONLY_TOOLS,_dr.READ_ONLY_TOOLS,_dr.MUTATING_TOOLS)
    assert (review.agent,hosted.agent,edit.agent)==("daydream-review","daydream-review","daydream-edit")
    prompt=_files(hosted)[".agents/agents/daydream-review.md"].split("# System Prompt")[1]
    assert prompt.strip().startswith("Complete the user's request using only the tools this agent provides.")
    assert 'Call one as call_mcp_tool with ServerName "daydream"' in prompt
    assert _files(review)[".agents/agents/daydream-review.md"].endswith(
        "\n# System Prompt\n\nReview policy: cite lines.\n\\# Output\nUse #7 style.\n")
    assert sorted(_files(review))==[".agents/agents/daydream-review.md",".agents/hooks.json","guard-policy.json"]
    policies=[load_policy(_files(created)["guard-policy.json"])for created in(review,hosted,edit)]
    assert policies[0]==ToolPolicy(allowed=frozenset({*_dr.READ_ONLY_TOOLS,"read_file"}),shell_tools=None,
        guard_commands=False,protected_root=str(review.path),working_directory=str(tmp_path.resolve()))
    assert (policies[1].mcp_server,"call_mcp_tool" in(policies[1].allowed or()))==(("call_mcp_tool","daydream"),True)
    assert (policies[2].shell_tools,policies[2].guard_commands)==({"run_command":"CommandLine"},True)
    assert {"write_file","edit_file"}<=(policies[2].allowed or frozenset())
    assert json.loads(_files(hosted)[".agents/mcp_config.json"])=={"mcpServers":{"daydream":{
        "url":"http://127.0.0.1:9/mcp","headers":{"Authorization":f"Bearer {_BEARER}"}}}}
    assert [name for name,text in _files(hosted).items()if _BEARER in text]==[".agents/mcp_config.json"]
    for created in(review,hosted,edit):
        for _ in range(2):
            created.remove()
        assert not created.path.exists()
