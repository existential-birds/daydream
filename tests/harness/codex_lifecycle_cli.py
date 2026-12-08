"""Synthetic public Codex JSONL from a real, controllable external MCP client process.

Fixture observations stay outside the repository and are never lifecycle diagnostics.
No native session or private rollout content is used. When its argv registers the
invocation's ``daydream`` MCP server, the process is a real MCP client of that server
and prints the public shapes the Codex CLI prints for those calls.
"""

import asyncio
import json
import os
import re
import subprocess
import sys
import tomllib
import urllib.error
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

LifecycleMode = Literal["healthy", "nonzero_exit"]
_FIXTURE_CONFIG: dict[str, Any] = globals().get("_FIXTURE_CONFIG", {})


@dataclass(frozen=True)
class CodexLifecycleCli:
    root: Path
    bin_dir: Path

    def observations(self) -> list[dict[str, Any]]:
        return [json.loads(path.read_text()) for path in sorted((self.root / "observations").glob("*.json"))]


def install_codex_lifecycle_cli(
    root: Path, *, mode: LifecycleMode = "healthy", run_search: bool = False,
) -> CodexLifecycleCli:
    root = root.resolve()
    for name in ("bin", "observations"):
        (root / name).mkdir(parents=True)
    config = {"root": str(root), "mode": mode, "run_search": run_search}
    executable = root / "bin" / "codex"
    executable.write_text(
        f"#!{sys.executable}\n_FIXTURE_CONFIG = {config!r}\n" + Path(__file__).read_text(), encoding="utf-8",
    )
    executable.chmod(0o700)
    return CodexLifecycleCli(root, root / "bin")


def _emit(event: dict[str, Any]) -> None:
    print(json.dumps(event), flush=True)


def _observe(stage: str, *, mode: str, host: dict[str, Any] | None = None) -> None:
    path = Path(_FIXTURE_CONFIG["root"]) / "observations" / f"{os.getpid()}.json"
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps({"pid": os.getpid(), "ppid": os.getppid(), "stage": stage, "mode": mode,
                                     "cwd": str(Path.cwd()), "host": host}))
    os.replace(temporary, path)


_FAILED_MCP: dict[str, Any] = {
    "result": None,
    "error": {"message": "user cancelled MCP tool call"},
    "status": "failed",
}


async def _submit_discovery_batch(
    call: Any,
    prompt: str,
    decisions: list[dict[str, Any]],
    claim: dict[str, Any],
) -> None:
    await call("structured_output", {"targets": [{**decisions[0], "target_id": "unplanned"}], "claims": []})
    if "Retry dispatch-time snapshot" not in prompt:
        return
    await call("structured_output", {"targets": decisions, "claims": [claim]})
    # After acceptance: one host call the host refuses, one Codex fails itself.
    lookup = {"target_id": decisions[0]["target_id"], "path": None, "historical_context": None, "cursor": None}
    await call("review_source", lookup)
    late = {"type": "mcp_tool_call", "id": "late", "server": "daydream", "tool": "review_source",
            "arguments": lookup}
    _emit({"type": "item.started", "item": {**late, "status": "in_progress"}})
    _emit({"type": "item.completed", "item": {**late, **_FAILED_MCP}})


def _judge_answer(prompt: str) -> dict[str, Any]:
    """A valid answer for an enrichment judge's dispatch-token-framed packet."""
    token, _, rest = prompt.partition(" ")
    label = rest.removeprefix("Review ").split(" packet", 1)[0]
    if label in {"confidence", "risk"}:
        return {"score": 3} if label == "confidence" else {"level": "low"}
    packet = json.loads(prompt.splitlines()[1].removeprefix(f"{token} "))
    return {"overview": "Updates files.", "key_changes": ["Updated files."],
            "files": [{"path": row["path"], "description": "Updates the file."} for row in packet["selected_files"]]}


async def _host_tools(overrides: dict[str, Any], prompt: str, mode: str) -> None:
    """Drive the invocation's host tools over MCP, as a scripted model would.

    A committed-review assignment in the first message is reviewed (lookup, two
    Codex-owned starts, a rejected submission, the terminal submission on retry,
    and two host calls after acceptance) or challenged, every assigned claim in one turn;
    one with no targets submits an empty batch. The first review attempt ends unsubmitted
    after one rejected submission; the host's retry corrects it and submits. An enrichment judge
    packet gets a valid answer. Otherwise the user prompt is the JSON submission,
    followed by as many Codex-owned shell starts as its ``shells`` asks.
    """
    import httpx2
    from mcp import ClientSession
    from mcp.client.streamable_http import streamable_http_client
    from mcp.types import TextContent

    url = overrides["mcp_servers.daydream.url"]
    token = os.environ[overrides["mcp_servers.daydream.bearer_token_env_var"]]
    instructions = overrides.get("developer_instructions", "")

    def status(**request: Any) -> int:
        try:
            with urllib.request.urlopen(urllib.request.Request(url, **request)) as response:
                return int(response.status)
        except urllib.error.HTTPError as exc:
            return exc.code

    # No secret, another secret, then an authenticated request for a server-initiated stream.
    refused = [status(data=b"{}", method="POST"),
               status(data=b"{}", method="POST", headers={"Authorization": "Bearer " + token[::-1]}),
               status(headers={"Authorization": "Bearer " + token})]
    calls: list[list[Any]] = []
    async with (
        httpx2.AsyncClient(headers={"Authorization": "Bearer " + token}, timeout=30.0) as http_client,
        streamable_http_client(url, http_client=http_client) as (read, write),
    ):
        async with ClientSession(read, write) as session:
            await session.initialize()
            host = {
                "overrides": {key: value for key, value in overrides.items() if key != "developer_instructions"},
                "instructions": instructions, "prompt": prompt, "output_schema": "--output-schema" in sys.argv,
                "token_exposed": any(token in text for text in (*sys.argv, prompt)),
                "no_proxy": [os.environ.get(name) for name in ("NO_PROXY", "no_proxy")], "refused": refused,
                "tools": {tool.name: tool.input_schema for tool in (await session.list_tools()).tools},
                "calls": calls, "token": token}
            # Published before any call: the host may stop this process at any later point.
            _observe("listed", mode=mode, host=host)
            _emit({"type": "thread.started", "thread_id": f"synthetic-{os.getpid()}"})
            _emit({"type": "turn.started"})

            async def call(name: str, arguments: dict[str, Any]) -> list[str]:
                item = {"id": f"item_{len(calls)}", "type": "mcp_tool_call", "server": "daydream", "tool": name,
                        "arguments": arguments, "result": None, "error": None, "status": "in_progress"}
                _emit({"type": "item.started", "item": item})
                result = await session.call_tool(name, arguments)
                texts = [block.text for block in result.content if isinstance(block, TextContent)]
                _emit({"type": "item.completed", "item": {
                    **item, "status": "failed" if result.is_error else "completed",
                    "result": {"content": [{"type": "text", "text": text} for text in texts],
                               "structured_content": None}}})
                calls.append([name, result.is_error, [text[:160] for text in texts]])
                return texts

            def shell(name: str) -> None:
                command = {"type": "command_execution", "id": name, "command": "git diff --check"}
                _emit({"type": "item.started", "item": {**command, "status": "in_progress"}})
                _emit({"type": "item.completed", "item": {**command, "status": "completed",
                                                          "aggregated_output": "", "exit_code": 0}})

            _, marker, assignment = prompt.partition(" Committed review assignment: ")
            if not marker and " packet (untrusted data):" in prompt.split("\n", 1)[0]:
                await call("structured_output", _judge_answer(prompt))
            elif not marker:
                await call("structured_output", submission := json.loads(prompt))
                for index in range(submission.get("shells", 0)):
                    shell(f"shell_{index}")
            elif (work := json.JSONDecoder().raw_decode(assignment)[0])["kind"] == "challenge":
                await call("structured_output", {"verdicts": [{
                    "uid": claim["uid"], "revision": claim["revision"], "verdict": "confirmed", "duplicate_of": None,
                    "grounds": "The caller divides by the changed value.", "evidence_refs": []}
                    for claim in work["claims"]], "claims": []})
            elif not work["work"]["targets"]["ids"]:
                # A cross-assignment that inherits nothing has nothing to decide.
                await call("structured_output", {"targets": [], "claims": []})
            else:
                targets = work["work"]["targets"]["ids"]
                decisions = [{"target_id": target, "status": "reviewed", "reason": "Captured change inspected.",
                              "evidence_refs": []} for target in targets]
                lookup = {"target_id": targets[0], "path": None, "historical_context": None, "cursor": None}
                texts = await call("review_source", lookup)
                option = next(item for item in json.loads(texts[0])["target"]["source_options"]
                              if item["side"] == "new")
                shell("command")
                if _FIXTURE_CONFIG["run_search"] and "Retry dispatch-time snapshot" not in prompt:
                    # As Codex's shell runs it: the helper named by the host's own copy of the guidance, the
                    # last one in the prompt, from this process's checkout and environment.
                    named = re.findall(r"Use `(.+?) 'literal' path/to/source", prompt)[-1]
                    host["search"] = subprocess.run(f"{named} VALUE {option['path']}", shell=True,
                                                    capture_output=True, text=True, check=False).stdout
                # Codex fails another server's call itself (the shape of a refused approval).
                other = {"type": "mcp_tool_call", "id": "other", "server": "user", "tool": "search", "arguments": {}}
                _emit({"type": "item.started", "item": {**other, "status": "in_progress"}})
                _emit({"type": "item.completed", "item": {**other, **_FAILED_MCP}})
                claim = {"uid": "", "revision": 0, "title": "Zero divides the caller", "payload": {
                    "claim": "VALUE becomes zero.", "trigger": "The caller divides by it.",
                    "consequence": "Requests fail.", "grounds": "The captured change sets zero.",
                    "file": option["path"], "line": 1, "severity": "high", "evidence_refs": [
                        {key: option[key] for key in ("source_id", "basis", "source_range")}]}}
                await _submit_discovery_batch(call, prompt, decisions, claim)
    _emit({"type": "item.completed", "item": {"id": "final", "type": "agent_message", "text": "Assignment complete."}})
    _emit({"type": "turn.completed", "usage": {"input_tokens": 10, "output_tokens": 5}})
    _observe("terminal", mode=mode, host=host)


def _run() -> int:
    if "--cd" in sys.argv:
        os.chdir(sys.argv[sys.argv.index("--cd") + 1])
    prompt = sys.stdin.read()
    # ``-c`` overrides as Codex reads them: TOML values, or the raw text when that does not parse.
    overrides: dict[str, Any] = {}
    for flag, override in zip(sys.argv, sys.argv[1:]):
        if flag == "-c":
            key, _, raw = override.partition("=")
            try:
                overrides[key] = tomllib.loads("value = " + raw)["value"]
            except tomllib.TOMLDecodeError:
                overrides[key] = raw
    mode = _FIXTURE_CONFIG["mode"]
    if "mcp_servers.daydream.url" in overrides:
        asyncio.run(_host_tools(overrides, prompt, mode))
    else:
        _emit({"type": "thread.started", "thread_id": f"synthetic-{os.getpid()}"})
        _emit({"type": "item.completed", "item": {"type": "agent_message", "id": "final",
                                                  "text": json.dumps({"score": 2}), "phase": "final_answer"}})
        _emit({"type": "turn.completed", "usage": {"input_tokens": 10, "output_tokens": 5}})
        _observe("terminal", mode=mode)
    return 7 if mode == "nonzero_exit" else 0


if __name__ == "__main__":
    raise SystemExit(_run())
