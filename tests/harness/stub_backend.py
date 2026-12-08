"""Prompt-dispatching backend and UI helpers for deep-pipeline integration tests."""
from __future__ import annotations

import json
import re
from pathlib import Path
from typing import TYPE_CHECKING, Any, TypedDict, Unpack, cast

import anyio

from daydream.backends import (
    AgentEvent,
    AgentRequest,
    InputTransport,
    ResultEvent,
    TextEvent,
    ToolStartEvent,
)
from daydream.host_tools import HostToolBinding, HostToolEndpoint
from tests.harness.backend import harness_capabilities

if TYPE_CHECKING:
    from collections.abc import AsyncIterator, Callable

    import pytest
    from pydantic import JsonValue

    from daydream.backends import ContinuationToken

_SPECIALISTS: dict[str, JsonValue] = {
    "pattern-scanner": {"conventions": [{"name": "OpenAPI First", "description": "openapi.yaml is the HTTP contract",
                                         "source": "AGENTS.md"}], "guidelines": []},
    "dependency-tracer": {"affected_files": [],
                          "dependencies": [{"source": "App.tsx", "target": "api.py", "relationship": "calls"}]},
    "test-mapper": {"affected_files": []},
}
_RECOMMENDATION_VERDICTS: JsonValue = {"verdicts": [
    {"issue_id": 1, "verdict": "consistent", "evidence": "stub", "unverified_assumptions": []}]}


class TurnArguments(TypedDict, total=False):
    """One execute request as the keyword arguments subclasses' ``_turn`` overrides forward."""

    output_schema: dict[str, Any] | None
    continuation: ContinuationToken | None
    read_only: bool
    persist_session: bool
    review_instructions: str | None
    host_tools: HostToolBinding | None


async def _events(*events: AgentEvent) -> AsyncIterator[AgentEvent]:
    for event in events:
        yield event


def _post_fix_verdicts(prompt: str, *, read_only: bool) -> tuple[str, JsonValue]:
    """Post-fix verification must be read-only and covers every dispatched ID."""
    if not read_only:
        raise AssertionError("fix-verify turn must arrive read_only=True")
    return "", {"verdicts": [{"issue_id": int(i), "verdict": "resolved", "reason": "stub", "path": None,
                              "check_command": None, "check_kind": None, "check_only": False}
                             for i in re.findall(r"(?m)^(\d+)\. \[", prompt)]}


def judge_packet(prompt: str) -> tuple[str, dict[str, Any]] | None:
    """The label and dispatch-token-framed JSON packet of one enrichment judge prompt, if it is one."""
    token, _, rest = prompt.partition(" ")
    if not rest.startswith("Review ") or " packet (untrusted data):" not in rest.split("\n", 1)[0]:
        return None
    label = rest.removeprefix("Review ").split(" packet", 1)[0]
    packet: dict[str, Any] = json.loads(prompt.splitlines()[1].removeprefix(f"{token} "))
    return label, packet


def judge_answer(label: str, packet: dict[str, Any]) -> dict[str, Any]:
    """A valid answer for each enrichment judge."""
    if label == "confidence":
        return {"score": 3}
    if label == "risk":
        return {"level": "low"}
    return {"overview": "Updates repository files.", "key_changes": ["Updated changed files."],
            "files": [{"path": row["path"], "description": f"Updated {row['path']} | check < 1."}
                      for row in packet["selected_files"]]}


class StubBackend:
    """Emit realistic review/fix results and record calls for pipeline assertions."""

    model = "mock-model"
    supports_host_tools = True
    input_transport = InputTransport.EXACT_PATHS

    def __init__(self, target: Path, *, model: str = "mock-model") -> None:
        self.model = model
        self._target = target
        # Claims the scripted review discovers, each ``{"title", "file", "line"}`` cited on the new
        # side unless ``"side": "old"``, plus optional ``"supporting"`` source selectors appended after
        # the assigned one; None proposes one "Sample issue" on the first changed target.
        self.review_claims: list[dict[str, Any]] | None = None
        # Raised by every review assignment after one observed tool start, before any submission.
        self.review_failure: BaseException | None = None
        # Called with the assignment kind after the host accepted its submission and before native
        # settlement; raising there is a native failure after acceptance.
        self.review_after_acceptance: Callable[[str], None] | None = None
        # Backend fan-out hint; tests override it for deterministic group ordering.
        self.fanout_concurrency: int = 4
        self.calls: list[dict[str, Any]] = []
        # Forbidden legacy TEST dispatch count: real suites use host commands.
        self.test_suite_calls: int = 0
        # Fail this file's batched turn; its per-finding fallback turns succeed.
        self.fail_batched_fix_file: str | None = None
        # Repo-relative historical generated path modified by a test-healing
        # fix turn, plus an optional new generated path created by that turn.
        self.heal_fix_generated: str | None = None
        self.heal_fix_new_generated: str | None = None
        # Text a healing turn emits as its partial diagnosis and then never
        # finishes: the real run_agent wall budget ends the turn, so the host
        # records an interrupted repair rather than a completed one.
        self.heal_fix_partial: str | None = None
        # Partial-repair runaway hook; invoked on each emitted ToolStartEvent so tests can
        # advance a FakeClock past the wall limit deterministically without sleeping.
        self.runaway_fix_tick: Callable[[], None] | None = None
        # Append a real tracked edit so recommended-change patches can capture it.
        self.fix_edit_line: str | None = None

    def bind_review_context(self, original_source: Path) -> dict[str, object]:
        """As a native adapter does, keep the binding for every later invocation of this instance."""
        del original_source
        self.review_bound = True
        return {"configuration_identity": "0" * 64}

    def _scripted_review(self, prompt: str, binding: HostToolBinding) -> dict[str, Any]:
        """Answer one committed-review assignment through its real host binding.

        The assignment is the first message's second host line. Discovery decides its targets from the
        host lookup and proposes the configured claims; challenge returns each claim's configured
        ``"verdict"`` key (defaulting to ``"confirmed"``) for every assigned claim revision.
        """
        token = prompt.split(" ", 1)[0]
        assignment = json.loads(prompt.split("\n")[1].removeprefix(f"{token} Committed review assignment: "))
        callback = binding.host_tools["review_source"].callback

        def lookup(arguments: dict[str, Any]) -> dict[str, Any]:
            return cast("dict[str, Any]", callback(arguments))

        # Captured author text arrives by reference: fetch each field the assignment names, page by page.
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
            verdicts = {claim["title"]: claim["verdict"] for claim in self.review_claims or () if "verdict" in claim}
            return {"claims": [], "verdicts": [
                {"uid": claim["uid"], "revision": claim["revision"],
                 "verdict": verdicts.get(claim["title"], "confirmed"), "duplicate_of": None,
                 "grounds": "Captured source was searched for counterevidence.", "evidence_refs": []}
                for claim in assignment["claims"]]}
        targets = [lookup({"target_id": target, "path": None, "historical_context": None, "cursor": None})["target"]
                   for target in assignment["work"]["targets"]["ids"]]
        wanted = self.review_claims
        if wanted is None:
            wanted = [{"title": "Sample issue", "file": targets[0]["file"], "line": None}] if targets else []
        claims = []
        for claim in wanted:
            option = next(option for target in targets if target["file"] == claim["file"]
                          for option in target["source_options"] if option["side"] == claim.get("side", "new"))
            line = claim["line"]
            if line is None and option["source_range"] is not None:
                line = option["source_range"]["start"]
            claims.append({"uid": "", "revision": 0, "title": claim["title"], "payload": {
                "claim": claim.get("claim", f"The changed behavior is incorrect ({claim['title']})."),
                "trigger": "The changed path is exercised.", "consequence": "Callers observe the defect.",
                "grounds": f"{claim['file']} changes this behavior.", "file": claim["file"], "line": line,
                "severity": claim.get("severity", "medium"),
                "evidence_refs": [{key: option[key] for key in ("source_id", "basis", "source_range")},
                                  *claim.get("supporting", ())]}})
        return {"claims": claims, "targets": [
            {"target_id": target["target_id"], "status": "reviewed", "reason": "Captured change inspected.",
             "evidence_refs": []} for target in targets]}

    capabilities = property(harness_capabilities)

    def execute(self, cwd: Path, request: AgentRequest) -> AsyncIterator[AgentEvent]:
        return self._turn(cwd, request.prompt, output_schema=request.schema, continuation=request.continuation,
                          read_only=request.read_only, persist_session=request.persist_session,
                          review_instructions=request.instructions, host_tools=request.host_tools)

    async def _turn(self, cwd: Path, prompt: str, **arguments: Unpack[TurnArguments]) -> AsyncIterator[AgentEvent]:
        self.calls.append({"cwd": cwd, "prompt": prompt, "model": self.model, "output_schema": None,
                           "continuation": None, "read_only": False, "persist_session": True,
                           "review_instructions": None, **arguments,
                           "review_bound": getattr(self, "review_bound", False)})
        self.calls[-1].pop("host_tools", None)
        host_tools = arguments.get("host_tools")
        if host_tools is not None:
            turn = self._hosted(prompt, host_tools, arguments)
        elif self.heal_fix_partial is not None and prompt.lower().startswith("the tests failed"):
            turn = self._runaway(self.heal_fix_partial)
        else:
            text, result = self._answer(cwd, prompt, read_only=arguments.get("read_only", False))
            turn = _events(TextEvent(text=text), ResultEvent(structured_output=result, continuation=None))
        async for event in turn:
            yield event

    async def _hosted(self, prompt: str, host_tools: HostToolBinding,
                      arguments: TurnArguments) -> AsyncIterator[AgentEvent]:
        """Submit through the real binding: a judge's answer, or the scripted committed review."""
        assert arguments.get("review_instructions") is not None
        host_tools.configure_schema(cast("dict[str, Any]", arguments.get("output_schema")))
        judged = judge_packet(prompt)
        if judged is None and self.review_failure is not None:
            yield ToolStartEvent(id="failed-tool", name="Read", input={"file_path": "api.py"})
            raise self.review_failure
        async with host_tools.attempt(HostToolEndpoint):
            value = judge_answer(*judged) if judged is not None else self._scripted_review(prompt, host_tools)
            host_tools.admit("terminal", "structured_output", value, terminal=True)
            accepted = host_tools.submit("terminal", value)
            if judged is None and self.review_after_acceptance is not None:
                self.review_after_acceptance("challenge" if "verdicts" in value else "discovery")
            host_tools.native_settled = True
        yield ResultEvent(structured_output=accepted, continuation=None)

    async def _runaway(self, diagnosis: str) -> AsyncIterator[AgentEvent]:
        """Diagnosis, then no result: only the host budget ends this interrupted repair."""
        yield TextEvent(text=diagnosis)
        for n in range(500):
            if self.runaway_fix_tick is not None:
                self.runaway_fix_tick()
            yield ToolStartEvent(id=f"htc-{n}", name="Bash", input={"command": "find /"})
            await anyio.lowlevel.checkpoint()

    def _answer(self, cwd: Path, prompt: str, *, read_only: bool) -> tuple[str, JsonValue]:
        """Text and structured result by prompt role; specialists also emit raw JSON the display must suppress."""
        pl = prompt.lower()
        for role, payload in _SPECIALISTS.items():
            if f"you are the **{role}** specialist" in pl:
                return json.dumps(payload), payload
        handlers: list[tuple[bool, Callable[[], tuple[str, JsonValue]]]] = [
            (pl.startswith(("fix this issue", "fix these")), lambda: self._fix(cwd, prompt)),
            ("you are the recommendation-verifier agent" in pl, lambda: ("", _RECOMMENDATION_VERDICTS)),
            ("you are the post-fix verifier" in pl, lambda: _post_fix_verdicts(prompt, read_only=read_only)),
            (pl.startswith("the tests failed"), lambda: self._heal(cwd)),
            ("run the project's test suite" in pl, self._forbidden_suite),
        ]
        return next((handler() for matched, handler in handlers if matched), ("", None))

    def _fix(self, cwd: Path, prompt: str) -> tuple[str, JsonValue]:
        """Sentinels make gate authorization observable; several "File: <path>" lines are one batched turn."""
        files = re.findall(r"^\s*File: (.+)$", prompt, re.M)
        fixed_file = files[0].strip() if files else "unknown"
        # phase_fix emits an absolute path when the file exists on disk; the stub keys fixes by basename.
        fixed_name = Path(fixed_file).name
        if self.fail_batched_fix_file is not None and len(files) > 1 and fixed_name == self.fail_batched_fix_file:
            raise RuntimeError(f"stub: batched fix failure for {fixed_name}")
        (cwd / ".daydream-fix-applied").write_text("applied\n")  # legacy sentinel
        (cwd / f".fixed-{fixed_name.replace('.', '_')}").write_text("applied\n")
        edit_target = Path(fixed_file) if Path(fixed_file).is_absolute() else (cwd / fixed_file)
        if self.fix_edit_line is not None and edit_target.exists():
            edit_target.write_text(edit_target.read_text() + self.fix_edit_line)
        return "Applied the fix.", None

    def _heal(self, cwd: Path) -> tuple[str, JsonValue]:
        """The healing sentinel proves re-entry; environmental failures must leave it absent."""
        (cwd / ".daydream-heal-fix-applied").write_text("healed\n")
        if self.heal_fix_generated is not None and (generated := cwd / self.heal_fix_generated).exists():
            generated.write_text(generated.read_text() + "\n-- FORBIDDEN HEAL EDIT\n")
        if self.heal_fix_new_generated is not None:
            new_generated = cwd / self.heal_fix_new_generated
            new_generated.parent.mkdir(parents=True, exist_ok=True)
            new_generated.write_text("-- new healing migration\n")
        return "Attempted to fix the test failures.", None

    def _forbidden_suite(self) -> tuple[str, JsonValue]:
        """The old prompt stays recognizable as a negative dispatch observable."""
        self.test_suite_calls += 1
        raise AssertionError("TEST agents cannot execute the canonical suite")

    async def cancel(self) -> None:
        pass


def _no(*_args: object, **_kwargs: object) -> str:
    return "n"


def silence(monkeypatch: pytest.MonkeyPatch, *, prompts: bool = True) -> None:
    """Silence noise-only UI helpers at their deep-flow owners.

    ``prompts=False`` leaves the real interaction gateway input in place, for
    tests that drive a genuine gate.
    """
    if prompts:
        monkeypatch.setattr("daydream.run_context._prompt_user", _no)


def force_interactive(monkeypatch: pytest.MonkeyPatch) -> None:
    """Set TTY stdin and clear CI so prompt tests exercise real interactive gates."""
    monkeypatch.setattr("sys.stdin.isatty", lambda: True)
    monkeypatch.delenv("CI", raising=False)


def install_stub_backend(monkeypatch: pytest.MonkeyPatch, target: Path) -> StubBackend:
    """Install one backend instance for every phase the runner creates."""
    stub = StubBackend(target)
    monkeypatch.setattr("daydream.run_session.create_backend", lambda *_args, **_kwargs: stub)
    return stub
