"""Synthetic public Codex JSONL from a real, controllable external MCP client process.

Fixture observations stay outside the repository and are never lifecycle diagnostics.
No native session or private rollout content is used. When its argv registers the
invocation's ``daydream`` MCP server, the process is a real MCP client of that server
and prints the public shapes the Codex CLI prints for those calls.
"""

import asyncio
import itertools
import json
import os
import re
import subprocess
import sys
import tomllib
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

import httpx2
from mcp import ClientSession
from mcp.client.streamable_http import streamable_http_client
from mcp.types import TextContent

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
    temporary.replace(path)



_FAILED_MCP: dict[str, Any] = {"result": None, "error": {"message": "user cancelled MCP tool call"}, "status": "failed"}


def _emit_pair(item: dict[str, Any], completed: dict[str, Any]) -> None:
    _emit({"type": "item.started", "item": {**item, "status": "in_progress"}})
    _emit({"type": "item.completed", "item": {**item, **completed}})


def _judge_answer(prompt: str) -> dict[str, Any]:
    """A valid answer for an enrichment judge's dispatch-token-framed packet."""
    token, _, rest = prompt.partition(" ")
    label = rest.removeprefix("Review ").split(" packet", 1)[0]
    if label in {"confidence", "risk"}:
        return {"score": 3} if label == "confidence" else {"level": "low"}
    packet = json.loads(prompt.splitlines()[1].removeprefix(f"{token} "))
    return {"overview": "Updates files.", "key_changes": ["Updated files."],
            "files": [{"path": row["path"], "description": "Updates the file."} for row in packet["selected_files"]]}


def _refused(url: str, token: str) -> list[int]:
    """No secret, another secret, then an authenticated request for a server-initiated stream."""
    def status(request: urllib.request.Request) -> int:
        try:
            with urllib.request.urlopen(request) as response:
                return int(response.status)
        except urllib.error.HTTPError as exc:
            return exc.code

    return [status(urllib.request.Request(url, data=b"{}", method="POST")),
            status(urllib.request.Request(url, data=b"{}", method="POST",
                                          headers={"Authorization": "Bearer " + token[::-1]})),
            status(urllib.request.Request(url, headers={"Authorization": "Bearer " + token}))]


@dataclass
class _Peer:
    """A scripted model's MCP client, printing the public shapes Codex prints for its calls."""

    session: ClientSession
    prompt: str
    host: dict[str, Any]
    calls: list[list[Any]] = field(default_factory=list)

    async def call(self, name: str, arguments: dict[str, Any]) -> list[str]:
        item = {"id": f"item_{len(self.calls)}", "type": "mcp_tool_call", "server": "daydream", "tool": name,
                "arguments": arguments, "result": None, "error": None, "status": "in_progress"}
        _emit({"type": "item.started", "item": item})
        result = await self.session.call_tool(name, arguments)
        texts = [block.text for block in result.content if isinstance(block, TextContent)]
        _emit({"type": "item.completed", "item": {
            **item, "status": "failed" if result.is_error else "completed",
            "result": {"content": [{"type": "text", "text": text} for text in texts], "structured_content": None}}})
        self.calls.append([name, result.is_error, [text[:160] for text in texts]])
        return texts

    @staticmethod
    def shell(name: str) -> None:
        _emit_pair({"type": "command_execution", "id": name, "command": "git diff --check"},
                   {"status": "completed", "aggregated_output": "", "exit_code": 0})

    async def respond(self) -> None:
        """Answer a judge packet, a JSON submission, a challenge, an empty assignment or a review."""
        _, marker, assignment = self.prompt.partition(" Committed review assignment: ")
        if not marker and " packet (untrusted data):" in self.prompt.split("\n", 1)[0]:
            await self.call("structured_output", _judge_answer(self.prompt))
        elif not marker:
            await self.call("structured_output", submission := json.loads(self.prompt))
            for index in range(submission.get("shells", 0)):
                self.shell(f"shell_{index}")
        elif (work := json.JSONDecoder().raw_decode(assignment)[0])["kind"] == "challenge":
            await self.call("structured_output", {"verdicts": [{
                "uid": claim["uid"], "revision": claim["revision"], "verdict": "confirmed", "duplicate_of": None,
                "grounds": "The caller divides by the changed value.", "evidence_refs": []}
                for claim in work["claims"]], "claims": []})
        elif not work["work"]["targets"]["ids"]:
            # A cross-assignment that inherits nothing has nothing to decide.
            await self.call("structured_output", {"targets": [], "claims": []})
        else:
            await self.review(work["work"]["targets"]["ids"])

    async def review(self, targets: list[str]) -> None:
        """Look up, start Codex-owned work, then submit: rejected first, accepted on the host's retry."""
        decisions = [{"target_id": target, "status": "reviewed", "reason": "Captured change inspected.",
                      "evidence_refs": []} for target in targets]
        lookup = {"target_id": targets[0], "path": None, "historical_context": None, "cursor": None}
        texts = await self.call("review_source", lookup)
        option = next(item for item in json.loads(texts[0])["target"]["source_options"] if item["side"] == "new")
        self.shell("command")
        retry = "Retry dispatch-time snapshot" in self.prompt
        if _FIXTURE_CONFIG["run_search"] and not retry:
            # As Codex's shell runs it: the helper named by the host's own copy of the guidance, the
            # last one in the prompt, from this process's checkout and environment.
            named = re.findall(r"Use `(.+?) 'literal' path/to/source", self.prompt)[-1]
            self.host["search"] = subprocess.run(f"{named} VALUE {option['path']}", shell=True,
                                                 capture_output=True, text=True, check=False).stdout
        # Codex fails another server's call itself (the shape of a refused approval).
        _emit_pair({"type": "mcp_tool_call", "id": "other", "server": "user", "tool": "search", "arguments": {}},
                   _FAILED_MCP)
        await self.call("structured_output", {"targets": [{**decisions[0], "target_id": "unplanned"}], "claims": []})
        if not retry:
            return
        claim = {"uid": "", "revision": 0, "title": "Zero divides the caller", "payload": {
            "claim": "VALUE becomes zero.", "trigger": "The caller divides by it.", "consequence": "Requests fail.",
            "grounds": "The captured change sets zero.", "file": option["path"], "line": 1, "severity": "high",
            "evidence_refs": [{key: option[key] for key in ("source_id", "basis", "source_range")}]}}
        await self.call("structured_output", {"targets": decisions, "claims": [claim]})
        # After acceptance: one host call the host refuses, one Codex fails itself.
        await self.call("review_source", lookup)
        _emit_pair({"type": "mcp_tool_call", "id": "late", "server": "daydream", "tool": "review_source",
                    "arguments": lookup}, _FAILED_MCP)


async def _host_tools(overrides: dict[str, Any], prompt: str, mode: str) -> None:
    """Drive the invocation's host tools over MCP, as a scripted model would.

    A committed-review assignment is reviewed (lookup, Codex-owned starts, a rejected submission,
    the terminal submission on the host's retry, and two host calls after acceptance) or
    challenged; one with no targets submits an empty batch. An enrichment judge packet gets a
    valid answer. Otherwise the prompt is the JSON submission, followed by ``shells`` Codex-owned
    shell starts.
    """
    url = overrides["mcp_servers.daydream.url"]
    token = os.environ[overrides["mcp_servers.daydream.bearer_token_env_var"]]
    refused = _refused(url, token)
    async with (
        httpx2.AsyncClient(headers={"Authorization": "Bearer " + token}, timeout=30.0) as http_client,
        streamable_http_client(url, http_client=http_client) as (read, write),
        ClientSession(read, write) as session,
    ):
        await session.initialize()
        host = {
            "overrides": {key: value for key, value in overrides.items() if key != "developer_instructions"},
            "instructions": overrides.get("developer_instructions", ""), "prompt": prompt,
            "output_schema": "--output-schema" in sys.argv,
            "token_exposed": any(token in text for text in (*sys.argv, prompt)),
            "no_proxy": [os.environ.get(name) for name in ("NO_PROXY", "no_proxy")], "refused": refused,
            "tools": {tool.name: tool.input_schema for tool in (await session.list_tools()).tools}, "token": token}
        peer = _Peer(session, prompt, host)
        host["calls"] = peer.calls
        # Published before any call: the host may stop this process at any later point.
        _observe("listed", mode=mode, host=host)
        _emit({"type": "thread.started", "thread_id": f"synthetic-{os.getpid()}"})
        _emit({"type": "turn.started"})
        await peer.respond()
    _emit({"type": "item.completed", "item": {"id": "final", "type": "agent_message", "text": "Assignment complete."}})
    _emit({"type": "turn.completed", "usage": {"input_tokens": 10, "output_tokens": 5}})
    _observe("terminal", mode=mode, host=host)


def _run() -> int:
    if "--cd" in sys.argv:
        os.chdir(sys.argv[sys.argv.index("--cd") + 1])
    prompt = sys.stdin.read()
    # ``-c`` overrides as Codex reads them: TOML values, or the raw text when that does not parse.
    overrides: dict[str, Any] = {}
    for flag, override in itertools.pairwise(sys.argv):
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
