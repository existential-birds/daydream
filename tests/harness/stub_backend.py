import json
import re
from pathlib import Path
from typing import TYPE_CHECKING, Any, TypedDict, Unpack, cast

import anyio

from daydream import backends as b
from daydream.host_tools import HostToolBinding, HostToolEndpoint
from tests.harness.backend import harness_capabilities

if TYPE_CHECKING:
    from collections.abc import AsyncIterator, Callable

    import pytest
    from pydantic import JsonValue
_RECOMMENDATION_VERDICTS: JsonValue = {"verdicts": [
    {"issue_id": 1, "verdict": "consistent", "evidence": "stub", "unverified_assumptions": []}]}
class TurnArguments(TypedDict, total=False):
    output_schema: dict[str, Any] | None
    continuation: b.ContinuationToken | None
    read_only: bool
    persist_session: bool
    review_instructions: str | None
    host_tools: HostToolBinding | None
async def _events(*events: b.AgentEvent) -> AsyncIterator[b.AgentEvent]:
    for event in events:
        yield event
def _post_fix_verdicts(prompt: str, *, read_only: bool) -> tuple[str, JsonValue]:
    if not read_only:
        raise AssertionError("fix-verify turn must arrive read_only=True")
    return "", {"verdicts": [{"issue_id": int(i), "verdict": "resolved", "reason": "stub", "path": None,
        "check_command":None,"check_kind":None,"check_only":False} for i in re.findall(r"(?m)^(\d+)\. \[", prompt)]}
def judge_packet(prompt: str) -> tuple[str, dict[str, Any]] | None:
    token, _, rest = prompt.partition(" ")
    if not rest.startswith("Review ") or " packet (untrusted data):" not in rest.split("\n", 1)[0]:
        return None
    return(rest.removeprefix("Review ").split(" packet",1)[0],
           json.loads(prompt.splitlines()[1].removeprefix(f"{token} ")))
def judge_answer(label: str, packet: dict[str, Any]) -> dict[str, Any]:
    if label.startswith("diagram"):
        return {"participants": [], "messages": [], "blocks": []}
    if label in ("confidence", "risk"):
        return cast("dict[str, Any]", {"confidence": {"score": 3}, "risk": {"level": "low"}}[label])
    return {"overview": "Updates repository files.", "key_changes": ["Updated changed files."], "files": [
        {"path": r["path"], "description": f"Updated {r['path']} | check < 1."} for r in packet["selected_files"]]}
class StubBackend:
    model = "mock-model"
    supports_host_tools = True
    input_transport = b.InputTransport.EXACT_PATHS
    def __init__(self, target: Path, *, model: str = "mock-model") -> None:
        self.model, self._target = model, target
        self.review_claims: list[dict[str, Any]] | None = None
        self.review_failure: BaseException | None = None
        self.review_after_acceptance: Callable[[str], None] | None = None
        self.hosted_usage: b.TokenUsage | None = None
        self.fanout_concurrency: int = 4
        self.calls: list[dict[str, Any]] = []
        self.fail_batched_fix_file: str | None = None
        self.heal_fix_generated: str | None = None
        self.heal_fix_new_generated: str | None = None
        self.heal_fix_partial: str | None = None
        self.runaway_fix_tick: Callable[[], None] | None = None
        self.fix_edit_line: str | None = None
    def bind_review_context(self, _original_source: Path) -> dict[str, object]:
        self.review_bound = True
        return {"configuration_identity": "0" * 64}
    def _scripted_review(self, prompt: str, binding: HostToolBinding) -> dict[str, Any]:
        token = prompt.split(" ", 1)[0]
        assignment = json.loads(prompt.split("\n")[1].removeprefix(f"{token} Committed review assignment: "))
        callback = binding.host_tools["review_source"].callback
        def lookup(arguments: dict[str, Any]) -> dict[str, Any]: return cast("dict[str, Any]", callback(arguments))
        fetched: dict[str, str] = {}
        self.calls[-1]["historical_context"] = fetched
        for field in assignment["profile"].get("historical_context", {}).get("fields", ()):
            pages: list[str] = []
            cursor: str | None = None
            while not pages or cursor is not None:
                page = lookup({"target_id": None, "path": None, "historical_context": field, "cursor": cursor})
                pages.append(page["content"])
                cursor = page["next_cursor"]
            fetched[field] = "".join(pages)
        if assignment["kind"] == "challenge":
            verdicts = {c["title"]: c["verdict"] for c in self.review_claims or () if "verdict" in c}
            return {"claims": [], "verdicts": [{"uid": c["uid"], "revision": c["revision"], "duplicate_of": None,
                "verdict": verdicts.get(c["title"], "confirmed"), "evidence_refs": [],
                "grounds": "Captured source was searched for counterevidence."} for c in assignment["claims"]]}
        targets = [lookup({"target_id": t, "path": None, "historical_context": None, "cursor": None})["target"]
                   for t in assignment["work"]["targets"]["ids"]]
        wanted = self.review_claims if self.review_claims is not None else (
            [{"title": "Sample issue", "file": targets[0]["file"], "line": None}] if targets else [])
        claims = []
        for claim in wanted:
            option = next(o for t in targets if t["file"] == claim["file"]
                          for o in t["source_options"] if o["side"] == claim.get("side", "new"))
            line = (option["source_range"]["start"] if claim["line"] is None and option["source_range"] is not None
                    else claim["line"])
            claims.append({"uid": "", "revision": 0, "title": claim["title"], "payload": {
                "claim": claim.get("claim", f"The changed behavior is incorrect ({claim['title']})."),
                "trigger": "The changed path is exercised.", "consequence": "Callers observe the defect.",
                "grounds": f"{claim['file']} changes this behavior.", "file": claim["file"], "line": line,
                "severity": claim.get("severity", "medium"), "evidence_refs": [
                {k: option[k] for k in ("source_id", "basis", "source_range")}, *claim.get("supporting", ())]}})
        return {"claims": claims, "targets": [{"target_id": t["target_id"], "status": "reviewed",
                "reason": "Captured change inspected.", "evidence_refs": []} for t in targets]}
    capabilities = property(harness_capabilities)
    def execute(self, cwd: Path, request: b.AgentRequest) -> AsyncIterator[b.AgentEvent]:
        return self._turn(cwd, request.prompt, output_schema=request.schema, continuation=request.continuation,
            read_only=request.read_only, persist_session=request.persist_session,
            review_instructions=request.instructions, host_tools=request.host_tools)
    async def _turn(self, cwd: Path, prompt: str, **arguments: Unpack[TurnArguments]) -> AsyncIterator[b.AgentEvent]:
        self.calls.append({"cwd": cwd, "prompt": prompt, "model": self.model, "output_schema": None,
            "continuation": None, "read_only": False, "persist_session": True, "review_instructions": None,
            **arguments, "review_bound": getattr(self, "review_bound", False)})
        self.calls[-1].pop("host_tools", None)
        host_tools = arguments.get("host_tools")
        if host_tools is not None:
            turn = self._hosted(prompt, host_tools, arguments)
        elif self.heal_fix_partial is not None and prompt.lower().startswith("the tests failed"):
            turn = self._runaway(self.heal_fix_partial)
        else:
            text, result = self._answer(cwd, prompt, read_only=arguments.get("read_only", False))
            turn = _events(b.TextEvent(text=text), b.ResultEvent(structured_output=result, continuation=None))
        async for event in turn:
            yield event
    async def _hosted(self, prompt: str, host_tools: HostToolBinding, arguments: TurnArguments,
                      ) -> AsyncIterator[b.AgentEvent]:
        assert arguments.get("review_instructions") is not None
        host_tools.configure_schema(cast("dict[str, Any]", arguments.get("output_schema")))
        judged = judge_packet(prompt)
        if judged is None and self.review_failure is not None:
            yield b.ToolStartEvent(id="failed-tool", name="Read", input={"file_path": "api.py"})
            raise self.review_failure
        async with host_tools.attempt(HostToolEndpoint):
            value = judge_answer(*judged) if judged is not None else self._scripted_review(prompt, host_tools)
            host_tools.admit("terminal", "structured_output", value, terminal=True)
            accepted = host_tools.submit("terminal", value)
            if self.hosted_usage is not None:
                yield b.UsageEvent(scope="total", usage=self.hosted_usage, model_name=self.model)
            if judged is None and self.review_after_acceptance is not None:
                self.review_after_acceptance("challenge" if "verdicts" in value else "discovery")
            host_tools.native_settled = True
        yield b.ResultEvent(structured_output=accepted, continuation=None)
    async def _runaway(self, diagnosis: str) -> AsyncIterator[b.AgentEvent]:
        yield b.TextEvent(text=diagnosis)
        for n in range(500):
            self.runaway_fix_tick is not None and self.runaway_fix_tick()
            yield b.ToolStartEvent(id=f"htc-{n}", name="Bash", input={"command": "find /"})
            await anyio.lowlevel.checkpoint()
    def _answer(self, cwd: Path, prompt: str, *, read_only: bool) -> tuple[str, JsonValue]:
        pl = prompt.lower()
        handlers: tuple[tuple[bool, Callable[[], tuple[str, JsonValue]]], ...] = (
            (pl.startswith(("fix this issue", "fix these")), lambda: self._fix(cwd, prompt)),
            ("you are the recommendation-verifier agent" in pl, lambda: ("", _RECOMMENDATION_VERDICTS)),
            ("you are the post-fix verifier" in pl, lambda: _post_fix_verdicts(prompt, read_only=read_only)),
            (pl.startswith("the tests failed"), lambda: self._heal(cwd)))
        return next((handler() for matched, handler in handlers if matched), ("", None))
    def _fix(self, cwd: Path, prompt: str) -> tuple[str, JsonValue]:
        files = re.findall(r"^\s*File: (.+)$", prompt, re.M)
        fixed_name = Path(fixed_file := files[0].strip() if files else "unknown").name
        if self.fail_batched_fix_file is not None and len(files) > 1 and fixed_name == self.fail_batched_fix_file:
            raise RuntimeError(f"stub: batched fix failure for {fixed_name}")
        (cwd / ".daydream-fix-applied").write_text("applied\n")
        (cwd / f".fixed-{fixed_name.replace('.', '_')}").write_text("applied\n")
        edit_target = Path(fixed_file) if Path(fixed_file).is_absolute() else (cwd / fixed_file)
        if self.fix_edit_line is not None and edit_target.exists():
            edit_target.write_text(edit_target.read_text() + self.fix_edit_line)
        return "Applied the fix.", None
    def _heal(self, cwd: Path) -> tuple[str, JsonValue]:
        (cwd / ".daydream-heal-fix-applied").write_text("healed\n")
        if self.heal_fix_generated is not None and (generated := cwd / self.heal_fix_generated).exists():
            generated.write_text(generated.read_text() + "\n-- FORBIDDEN HEAL EDIT\n")
        if self.heal_fix_new_generated is not None:
            (new_generated := cwd / self.heal_fix_new_generated).parent.mkdir(parents=True, exist_ok=True)
            new_generated.write_text("-- new healing migration\n")
        return "Attempted to fix the test failures.", None
    async def cancel(self) -> None: pass
def silence(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("daydream.run_context._prompt_user", lambda *_a, **_k: "n")
def force_interactive(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("sys.stdin.isatty", lambda: True)
    monkeypatch.delenv("CI", raising=False)
def install_stub_backend(monkeypatch: pytest.MonkeyPatch, target: Path) -> StubBackend:
    stub = StubBackend(target)
    monkeypatch.setattr("daydream.run_session.create_backend", lambda *_args, **_kwargs: stub)
    return stub
