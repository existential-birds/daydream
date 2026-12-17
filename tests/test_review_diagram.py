"""Sequence-diagram grounding, omission floor, eligibility and Mermaid rendering on an in-memory head tree."""

from __future__ import annotations

import copy
import json
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any, NoReturn, cast

import httpx
import pytest

from daydream import agent as real_agent, review_diagram, review_diagram_skeleton, review_enrichments
from daydream.backends.openai_compat import OneShotConfig, OneShotHttpBackend
from daydream.committed_review import run_committed_review
from daydream.git.models import GitError
from daydream.review_diagram import CapturedHead, Grounder, SequenceSpec, eligible, render_sequence
from daydream.review_diagram_skeleton import extract_coordinate_skeleton
from tests.harness.git_helpers import seed_feature_branch
from tests.harness.review_agent import Reviewer, install
from tests.test_committed_review import GROUNDED, LAYERED, _message, request_for, sealed_of

if TYPE_CHECKING:
    from pathlib import Path

    from daydream.git.snapshot import IsolatedRepo

TREE = {**LAYERED, "vendor/client.lua": "local function fetch(items)\n  return http.get(items)\nend\n",
        "store/flags.py": "loop = 0\nmatch = pattern.match(text)\n"}


class _Tree:
    def read(self, path: str) -> bytes | None:
        return TREE[path].encode() if path in TREE else None


def _ground(spec: dict[str, Any], hunks: dict[str, list[tuple[int, int]]] | None = None) -> review_diagram.Grounding:
    full = {path: [(1, 100)] for path in TREE}
    return Grounder(_Tree(), full if hunks is None else hunks).ground(SequenceSpec.model_validate(spec))


def _edit(path: str, value: object) -> dict[str, Any]:
    """GROUNDED with one dotted path replaced."""
    spec = copy.deepcopy(GROUNDED)
    *parents, leaf = path.split(".")
    node: Any = spec
    for key in parents:
        node = node[int(key)] if key.isdigit() else node[key]
    node[int(leaf) if leaf.isdigit() else leaf] = value
    return spec


def _vendor(symbol: str) -> dict[str, Any]:
    vendor = {"name": "Vendor", "kind": "internal", "files": ["vendor/client.lua"]}
    return {**GROUNDED, "participants": [*GROUNDED["participants"], vendor],
            "messages": [*GROUNDED["messages"], _message("Store>Vendor", "fetch", "store/db.py:1", symbol)]}


@pytest.mark.parametrize(("spec", "rejected", "omitted"), [
    (_edit("participants.0.files", ["api/handlers.py"]), [("participant", "Client", "EXTERNAL_MISUSED"),
                                                         ("message", "0", "EVIDENCE_NOT_IN_SOURCE_PARTICIPANT")], []),
    (_edit("participants.1.files", []), [("participant", "API", "PARTICIPANT_NO_FILES"),
                                        ("message", "0", "CALLEE_NOT_DEFINED_IN_TARGET"),
                                        ("message", "1", "EVIDENCE_NOT_IN_SOURCE_PARTICIPANT")],
     ["TOO_FEW_MESSAGES"]),
    (_edit("participants.3", {"name": "Orders", "kind": "internal", "files": ["store/db.py"]}),
     [("participant", "Orders", "DUPLICATE_PARTICIPANT"), ("message", "2", "CALLEE_NOT_DEFINED_IN_TARGET"),
      ("message", "3", "EVIDENCE_NOT_IN_SOURCE_PARTICIPANT")], ["TOO_FEW_MESSAGES"]),
    (_edit("messages.1.evidence.file", "gone.py"), [("message", "1", "FILE_MISSING")], []),
    (_edit("messages.1.evidence.line", 99), [("message", "1", "LINE_OUT_OF_RANGE")], []),
    (_edit("messages.1.evidence.file", "service/orders.py"),
     [("message", "1", "EVIDENCE_NOT_IN_SOURCE_PARTICIPANT")], []),
    (_edit("messages.1.evidence.symbol", "len"), [("message", "1", "SYMBOL_NOT_ON_LINE")], []),
    (_edit("messages.2.evidence.symbol", "len"), [("message", "2", "CALLEE_NOT_DEFINED_IN_TARGET"),
                                                  ("message", "3", "REPLY_NOT_PRECEDED_BY_CALL")],
     ["TOO_FEW_MESSAGES"]),
    (_edit("messages.3.evidence.line", 1), [("message", "3", "NOT_A_REPLY_STATEMENT")], []),
    (_edit("messages.3.evidence.symbol", "place_order"), [("message", "3", "REPLY_NOT_IN_ENCLOSING_FUNCTION")], []),
    (_edit("blocks.0.branches.0.evidence.line", 6), [("branch", "b0.0", "NOT_A_BRANCH_STATEMENT")], []),
    (_edit("blocks.0.branches.0.evidence", {"file": "store/flags.py", "line": 2}),
     [("branch", "b0.0", "NOT_A_BRANCH_STATEMENT")], []),
    # Only a file the host cannot index may prove its callee with a token.
    (_vendor("items"), [], []),
    (_vendor("total"), [("message", "4", "CALLEE_NOT_DEFINED_IN_TARGET")], []),
], ids=["external-files", "internal-no-files", "duplicate", "missing", "out-of-range", "wrong-owner", "no-symbol",
        "undefined-callee", "not-return", "not-enclosing", "not-branch", "keyword-variable", "unindexable-token",
        "unindexable-absent"])
def test_grounding_drops_each_unproven_element_then_floors_what_survives(
    spec: dict[str, Any], rejected: list[tuple[str, str, str]], omitted: list[str],
) -> None:
    grounding = _ground(spec)
    assert ([(r.element, r.ref, r.reason) for r in grounding.rejected], grounding.omitted) == (rejected, omitted)
    kept = {r.ref for r in grounding.rejected if r.element == "message"}
    assert len(grounding.spec.messages) == len(spec["messages"]) - len(kept)


def test_a_grounded_diagram_outside_the_changed_hunks_is_omitted() -> None:
    assert _ground(GROUNDED, {"store/db.py": [(9, 9)]}).omitted == ["NO_CHANGED_INTERACTION"]


def test_lines_count_lf_only_as_git_hunks_do() -> None:
    """A form feed or lone CR inside a line must not shift the citations after it."""
    TREE["paged.py"] = "def a():\f  # page\r\n    return 1\n"
    try:
        grounder = Grounder(_Tree(), {})
        assert (grounder.text("paged.py", 2), grounder.lines("paged.py")) == (
            "    return 1", ["def a():\f  # page\r", "    return 1"])
    finally:
        del TREE["paged.py"]


def test_caps_keep_only_participants_and_blocks_the_kept_messages_use(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(review_diagram, "MAX_MESSAGES", 2)
    monkeypatch.setattr(review_diagram, "MAX_BLOCKS", 1)
    emptied = {"kind": "loop", "branches": [{**GROUNDED["blocks"][0]["branches"][0], "messages": [3]}]}
    spec = _ground({**GROUNDED, "blocks": [emptied, *GROUNDED["blocks"]]}).spec
    assert ([p.name for p in spec.participants], [(b.kind, b.branches[0].messages) for b in spec.blocks]) == (
        ["Client", "API", "Orders"], [("opt", [1])])
    # Earlier messages claim the participant cap, whatever order the participants were declared in.
    monkeypatch.setattr(review_diagram, "MAX_MESSAGES", 40)
    monkeypatch.setattr(review_diagram, "MAX_PARTICIPANTS", 3)
    spec = _ground({**GROUNDED, "participants": GROUNDED["participants"][::-1]}).spec
    assert ([p.name for p in spec.participants], [m.label for m in spec.messages]) == (
        ["Orders", "API", "Client"], ["POST /orders", "place_order"])


def test_a_capture_storage_failure_fails_the_read_instead_of_hiding_the_file() -> None:
    class _Broken:
        def read(self, *_: str) -> NoReturn:
            raise GitError("frozen source blob unavailable")

    with pytest.raises(GitError, match="unavailable"):
        CapturedHead(cast("IsolatedRepo", _Broken())).read("api/handlers.py")


def test_alt_branches_render_else_and_labels_cannot_inject_mermaid_or_leak_secrets() -> None:
    branches = [{"condition": "valid", "evidence": {"file": "api/handlers.py", "line": 5}, "messages": [1]},
                {"condition": "%%{init}%% else", "evidence": {"file": "api/handlers.py", "line": 5}, "messages": [2]},
                {"condition": "dropped", "evidence": {"file": "api/handlers.py", "line": 5}, "messages": [9]}]
    spec = _edit("blocks.0", {"kind": "alt", "branches": branches})
    spec["messages"][0]["label"] = '"quoted"\n```end``` %% sk-secret1234567890abcdef'
    grounding = _ground(spec)
    assert render_sequence(grounding.spec).splitlines()[5:] == [
        "    P1->>P2: #quot;quoted#quot; end REDACTED_API_KEY", "    alt valid", "        P2->>P3: place_order",
        "    else init else", "        P3->>P4: save #lt;rows#gt; then commit", "    end", "    P4-->>P3: record"]
    # A lone surviving alt branch is no alternative: its messages render unwrapped.
    single = _ground(_edit("blocks.0", {"kind": "alt", "branches": branches[:1]})).spec
    assert (single.blocks, "alt" in render_sequence(single)) == ([], False)
    # Interleaved branches cannot render as one block without repeating a branch: they render flat too.
    interleaved = [{**branches[0], "messages": [1, 3]}, {**branches[1], "messages": [2]}]
    assert _ground(_edit("blocks.0", {"kind": "alt", "branches": interleaved})).spec.blocks == []
    # A later block cannot reopen a message an earlier block already wraps.
    later = {"kind": "alt", "branches": [{**branches[0], "messages": [2]}, {**branches[1], "messages": [3]}]}
    overlapping = _ground({**GROUNDED, "blocks": [*GROUNDED["blocks"], later]}).spec
    assert [block.kind for block in overlapping.blocks] == ["opt"]


@pytest.mark.parametrize(("files", "graph", "expected"), [
    (["api/a.py", "service/b.py", "store/c.py"], {"api/a.py": {"service/b.py"}}, True),
    (["api/a.py", "service/b.py"], {"api/a.py": {"service/b.py"}}, False),
    (["api/a.py", "api/b.py", "service/c.py"], {"api/a.py": {"api/b.py"}}, False),
])
def test_eligibility_needs_code_files_across_modules_joined_by_an_import(
    files: list[str], graph: dict[str, set[str]], *, expected: bool,
) -> None:
    assert eligible(files, graph) is expected


def test_code_files_exclude_tests_unindexable_and_unchanged_paths() -> None:
    hunks = {"api/a.py": [(1, 2)], "tests/test_a.py": [(1, 1)], "README.md": [(1, 1)], "api/renamed.py": []}
    assert review_diagram.code_files(hunks) == ["api/a.py"]


def test_coordinate_skeleton_extracts_verified_coords_trims_budget_and_falls_back(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    files = ["api/handlers.py", "service/orders.py", "store/db.py"]
    graph = {"api/handlers.py": {"service/orders.py"}, "service/orders.py": {"store/db.py"}}
    hunks = {"api/handlers.py": [(4, 7)], "service/orders.py": [(4, 7)], "store/db.py": [(1, 2)]}
    skeleton = extract_coordinate_skeleton(Grounder(_Tree(), hunks), files, graph, hunks)
    assert skeleton is not None
    raw_files = skeleton["files"]
    assert isinstance(raw_files, list)
    by_path = cast(
        "dict[str, dict[str, Any]]",
        {entry["path"]: entry for entry in raw_files if isinstance(entry, dict)},
    )
    assert set(by_path) == set(files)
    assert any(c["symbol"] == "place_order" and c["line"] == 6 for c in by_path["api/handlers.py"]["calls"])
    assert any(b["line"] == 5 for b in by_path["api/handlers.py"]["branches"])
    assert any(c["symbol"] == "save" and c["line"] == 6 for c in by_path["service/orders.py"]["calls"])
    assert any(r["line"] == 2 and r["symbol"] == "save" for r in by_path["store/db.py"]["returns"])

    # Tight budget triggers trimming ladder; ultra-tight ceiling returns None cleanly.
    monkeypatch.setattr(review_diagram_skeleton, "DIAGRAM_SKELETON_MAX_BYTES", 900)
    trimmed = extract_coordinate_skeleton(Grounder(_Tree(), hunks), files, graph, hunks)
    assert trimmed is not None
    assert len(json.dumps(trimmed, separators=(",", ":")).encode("utf-8")) <= 900
    monkeypatch.setattr(review_diagram_skeleton, "DIAGRAM_SKELETON_MAX_BYTES", 80)
    assert extract_coordinate_skeleton(Grounder(_Tree(), hunks), files, graph, hunks) is None
    monkeypatch.setattr(review_diagram_skeleton, "DIAGRAM_SKELETON_MAX_BYTES", 16 * 1024)

    # Definition headers sharing a name across files must NOT be misclassified as cross-file calls,
    # and a bare local call to a locally defined symbol must target the local file even if another file defines it!
    class _SharedDefTree:
        def __init__(self) -> None:
            self._files = {
                "a/mod.py": "def run():\n    helper()\n    return 1\n\ndef helper():\n    return 2\n",
                "b/mod.py": "def run():\n    return 3\n\ndef helper():\n    return 4\n",
            }

        def read(self, path: str) -> bytes | None:
            return self._files[path].encode() if path in self._files else None

    assert extract_coordinate_skeleton(
        Grounder(_SharedDefTree(), {"a/mod.py": [(1, 6)], "b/mod.py": [(1, 6)]}),
        ["a/mod.py", "b/mod.py"], {}, {"a/mod.py": [(1, 6)], "b/mod.py": [(1, 6)]},
    ) is None

    # Mixed [local, external] qualified calls count as cross-file, and recursive calls stay recorded as local.
    class _MixedRecursiveTree:
        def __init__(self) -> None:
            self._files = {
                "a/mod.py": "def calc(n):\n    if n > 0:\n        return calc(n - 1)\n    return svc.calc(n)\n",
                "b/svc.py": "def calc(n):\n    return n + 1\n",
            }

        def read(self, path: str) -> bytes | None:
            return self._files[path].encode() if path in self._files else None

    mixed = extract_coordinate_skeleton(
        Grounder(_MixedRecursiveTree(), {"a/mod.py": [(1, 4)]}),
        ["a/mod.py"], {"a/mod.py": {"b/svc.py"}}, {"a/mod.py": [(1, 4)]},
    )
    assert mixed is not None
    mixed_files = {entry["path"]: entry for entry in cast("list[dict[str, Any]]", mixed["files"])}
    a_calls = {c["line"]: c["targets"] for c in mixed_files["a/mod.py"]["calls"]}
    assert a_calls[3] == ["a/mod.py"]
    assert set(a_calls[4]) == {"a/mod.py", "b/svc.py"}
    assert extract_coordinate_skeleton(Grounder(_Tree(), {}), ["store/db.py"], {}, {}) is None
    assert extract_coordinate_skeleton(Grounder(_Tree(), {}), files, graph, {}) is None


def _install_diagram_routing(monkeypatch: pytest.MonkeyPatch, rev: Reviewer) -> None:
    install(monkeypatch, rev)
    fake_enrichment_agent: Any = cast("Any", review_enrichments).agent

    async def _route_enrichment(backend: object, *args: object, **kwargs: object) -> object:
        if isinstance(backend, OneShotHttpBackend):
            return await real_agent.run_agent(backend, *args, **kwargs)  # type: ignore[arg-type]
        return await fake_enrichment_agent.run_agent(backend, *args, **kwargs)

    monkeypatch.setattr(
        review_enrichments, "agent",
        SimpleNamespace(run_agent=_route_enrichment, stop_of=real_agent.stop_of),
    )


async def test_diagram_uses_one_shot_http_with_coordinate_skeleton_and_falls_back_cleanly(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    repo = tmp_path / "oneshot_diagram"
    seed_feature_branch(repo, base=dict.fromkeys(LAYERED, "# placeholder\n"), feature=LAYERED)
    http_calls: list[dict[str, Any]] = []
    fail_http = False

    def handler(req: httpx.Request) -> httpx.Response:
        body = json.loads(req.content)
        http_calls.append(body)
        if fail_http:
            return httpx.Response(500, text="upstream error")
        return httpx.Response(200, json={
            "id": f"diag-{len(http_calls)}",
            "choices": [{"finish_reason": "stop", "message": {"content": json.dumps(GROUNDED)}}],
            "usage": {"prompt_tokens": 80, "completion_tokens": 40},
        })

    cfg = OneShotConfig(
        endpoint_url="https://api.example.com/v1", model="deepseek/deepseek-v4.1-flash-1214",
        discovery=False, challenge=False, transport=httpx.MockTransport(handler),
    )

    reviewer = Reviewer()
    _install_diagram_routing(monkeypatch, reviewer)
    value = sealed_of(await run_committed_review(request_for(repo, diagram=True, one_shot=cfg)))
    assert value["diagram"]["kind"] == "sequence"
    assert "P1->>P2: POST /orders" in value["diagram"]["mermaid"]
    assert len(http_calls) == 1
    assert "coordinate_skeleton" in http_calls[0]["messages"][1]["content"]
    assert "need_more_context" not in http_calls[0]["messages"][0]["content"]
    assert set(http_calls[0]["response_format"]["json_schema"]["schema"]["properties"]) == {
        "participants", "messages", "blocks"
    }
    assert not any(call["kind"] == "diagram" for call in reviewer.calls)

    # HTTP failure on 1-shot diagram (with concurrent risk fork) falls back to multi-turn without fork collision.
    fail_http = True
    http_fail_reviewer = Reviewer(hooks={"diagram": lambda *_: GROUNDED})
    _install_diagram_routing(monkeypatch, http_fail_reviewer)
    fail_val = sealed_of(await run_committed_review(request_for(repo, risk=True, diagram=True, one_shot=cfg)))
    assert fail_val["diagram"]["kind"] == "sequence"
    diag_after_fail = [call for call in http_fail_reviewer.calls if call["kind"] == "diagram"]
    assert len(diag_after_fail) == 1
    assert diag_after_fail[0]["budget"].limit == 24

    # Insufficient skeleton returns None -> falls back cleanly to multi-turn framing without coordinate_skeleton.
    fail_http = False
    monkeypatch.setattr(review_diagram_skeleton, "extract_coordinate_skeleton", lambda *_a, **_kw: None)
    fallback_reviewer = Reviewer(hooks={"diagram": lambda *_: GROUNDED})
    _install_diagram_routing(monkeypatch, fallback_reviewer)
    fallback_val = sealed_of(await run_committed_review(request_for(repo, diagram=True, one_shot=cfg)))
    assert fallback_val["diagram"]["kind"] == "sequence"
    diag_calls = [call for call in fallback_reviewer.calls if call["kind"] == "diagram"]
    assert len(diag_calls) == 1
    assert diag_calls[0]["budget"].limit == 24
    assert "coordinate_skeleton" not in diag_calls[0]["prompt"]


def test_coordinate_skeleton_strips_text_before_structural_trims_that_break_sufficiency(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    files = {
        "api/handler.py": (
            "from svc.worker import execute_job\n\n"
            "def handle_request(payload: str) -> str:\n"
            "    return execute_job(payload + '" + "x" * 90 + "')\n"
        ),
        "svc/worker.py": (
            "def execute_job(item: str) -> str:\n"
            "    return item + '" + "y" * 90 + "'\n"
        ),
    }

    class _MiniTree:
        def read(self, path: str) -> bytes | None:
            return files[path].encode() if path in files else None

    grounder = Grounder(_MiniTree(), {"api/handler.py": [(3, 4)]})
    full = review_diagram_skeleton.extract_coordinate_skeleton(
        grounder, ["api/handler.py"], {"api/handler.py": {"svc/worker.py"}}, {"api/handler.py": [(3, 4)]},
    )
    assert full is not None
    full_bytes = len(json.dumps(full, separators=(",", ":")).encode("utf-8"))
    # Cap tightly below full bytes so structural trims of svc/worker's unchanged returns/definitions
    # would break sufficiency, and only stripping `text` previews fits while preserving sufficiency.
    monkeypatch.setattr(review_diagram_skeleton, "DIAGRAM_SKELETON_MAX_BYTES", full_bytes - 40)
    fitted = review_diagram_skeleton.extract_coordinate_skeleton(
        grounder, ["api/handler.py"], {"api/handler.py": {"svc/worker.py"}}, {"api/handler.py": [(3, 4)]},
    )
    assert fitted is not None
    fitted_files = fitted["files"]
    assert isinstance(fitted_files, list)
    assert len(fitted_files) == 2
    for entry in fitted_files:
        assert isinstance(entry, dict)
        for key in ("calls", "returns"):
            items = entry.get(key)
            assert isinstance(items, list)
            assert all(isinstance(item, dict) and "text" not in item for item in items)


def test_coordinate_skeleton_ignores_comment_and_string_calls_returns_and_branches() -> None:
    files = {
        "api/handler.py": (
            "from svc.worker import execute_job\n\n"
            "def handle_request(payload: str) -> str:\n"
            '    """Example:\n'
            "    if fake:\n"
            "        return execute_job(payload)\n"
            '    """\n'
            "    # execute_job(payload) in comment\n"
            '    note = "execute_job(payload)"; real = execute_job(payload)\n'
            "    return real\n"
        ),
        "svc/worker.py": (
            "def execute_job(item: str) -> str:\n"
            '    return f"ok:{item}"\n'
        ),
    }

    class _CommentTree:
        def read(self, path: str) -> bytes | None:
            return files[path].encode() if path in files else None

    grounder = Grounder(_CommentTree(), {"api/handler.py": [(3, 10)]})
    skeleton = review_diagram_skeleton.extract_coordinate_skeleton(
        grounder, ["api/handler.py"], {"api/handler.py": {"svc/worker.py"}}, {"api/handler.py": [(3, 10)]},
    )
    assert skeleton is not None
    by_path = {entry["path"]: entry for entry in cast("list[dict[str, Any]]", skeleton["files"])}
    handler = by_path["api/handler.py"]
    assert [c["line"] for c in handler["calls"]] == [9]
    assert [r["line"] for r in handler["returns"]] == [10]
    assert handler["branches"] == []


def test_coordinate_skeleton_keeps_module_level_and_changed_calls_and_discovers_unchanged_callers() -> None:
    many_cross = "\n".join(f"    execute_job('u{i}')" for i in range(15))
    files = {
        "api/handler.py": (
            "from svc.worker import execute_job\n\n"
            "def local_helper(v: str) -> str:\n"
            "    return v\n\n"
            "def handle_request(payload: str) -> str:\n"
            f"{many_cross}\n"
            "    return local_helper(payload)\n\n"
            'if __name__ == "__main__":\n'
            '    handle_request("cli")\n'
        ),
        "svc/worker.py": "def execute_job(item: str) -> str:\n    return item\n",
        "cli/entry.py": (
            "from api.handler import handle_request\n\n"
            "def run_cli() -> str:\n"
            '    return handle_request("boot")\n'
        ),
        "cli/__init__.py": "from api.handler import handle_request\n",
        "other/shadow.py": (
            "def handle_request() -> str:\n    return ''\n"
            "def go() -> str:\n    return handle_request()\n"
        ),
    }

    class _CallerTree:
        def read(self, path: str) -> bytes | None:
            return files[path].encode() if path in files else None

    # Changed lines are the local_helper call (line 22) and module-level handle_request call (line 25).
    hunks = {"api/handler.py": [(22, 25)], "svc/worker.py": [(1, 2)]}
    graph = {"api/handler.py": {"svc/worker.py"}}
    skeleton = review_diagram_skeleton.extract_coordinate_skeleton(
        Grounder(_CallerTree(), hunks), ["api/handler.py", "svc/worker.py"], graph, hunks,
        find_files=lambda _w: ["cli/entry.py", "cli/__init__.py", "other/shadow.py"],
    )
    assert skeleton is not None
    by_path = {entry["path"]: entry for entry in cast("list[dict[str, Any]]", skeleton["files"])}
    # Unchanged real caller cli/entry.py is discovered; import-only barrel & unrelated shadow file are excluded.
    assert "cli/entry.py" in by_path
    assert "cli/__init__.py" not in by_path
    assert "other/shadow.py" not in by_path
    # Both the changed local call and the module-level in-hunk call survive the 12-call cap despite 15 unchanged calls.
    calls_by_line = {c["line"]: c for c in by_path["api/handler.py"]["calls"]}
    assert 22 in calls_by_line
    assert calls_by_line[22]["targets"] == ["api/handler.py"]
    assert 25 in calls_by_line
    assert calls_by_line[25]["enclosing"] is None
    assert calls_by_line[25]["targets"] == ["api/handler.py"]


async def test_coordinate_skeleton_excludes_hard_denied_and_non_http_diagram_keeps_multiturn_allowance(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    files = {
        "api/handler.py": (
            "from svc.worker import execute_job\nfrom auth.tokens import sign_token\n\n"
            "def handle_request(payload: str) -> str:\n"
            "    return execute_job(sign_token(payload))\n"
        ),
        "svc/worker.py": "def execute_job(item: str) -> str:\n    return item\n",
        "auth/tokens.py": "def sign_token(val: str) -> str:\n    return val\n",
        "secrets/caller.py": (
            "from api.handler import handle_request\n\n"
            "def boot() -> str:\n    return handle_request('x')\n"
        ),
    }
    read_paths: list[str] = []

    class _RecordingTree:
        def read(self, path: str) -> bytes | None:
            read_paths.append(path)
            return files[path].encode() if path in files else None

    hunks = {"api/handler.py": [(4, 5)], "svc/worker.py": [(1, 2)]}
    graph = {"api/handler.py": {"svc/worker.py", "auth/tokens.py"}}
    skeleton = review_diagram_skeleton.extract_coordinate_skeleton(
        Grounder(_RecordingTree(), hunks), ["api/handler.py", "svc/worker.py"], graph, hunks,
        find_files=lambda _w: ["secrets/caller.py"],
    )
    assert skeleton is not None
    paths = {entry["path"] for entry in cast("list[dict[str, Any]]", skeleton["files"])}
    assert paths == {"api/handler.py", "svc/worker.py"}
    assert "auth/tokens.py" not in read_paths
    assert "secrets/caller.py" not in read_paths

    # Without one_shot_backend, a skeleton-backed diagram keeps the full 24-call multi-turn allowance.
    repo = tmp_path / "non_http_diagram"
    seed_feature_branch(repo, base=dict.fromkeys(LAYERED, "# placeholder\n"), feature=LAYERED)
    reviewer = Reviewer(hooks={"diagram": lambda *_: GROUNDED})
    install(monkeypatch, reviewer)
    value = sealed_of(await run_committed_review(request_for(repo, diagram=True)))
    assert value["diagram"]["kind"] == "sequence"
    diag_calls = [call for call in reviewer.calls if call["kind"] == "diagram"]
    assert len(diag_calls) == 1
    assert diag_calls[0]["budget"].limit == 24
    assert "coordinate_skeleton" in diag_calls[0]["prompt"]


def test_ast_call_handles_dollar_ts_identifiers_and_whitespace_around_dot() -> None:
    from daydream.tree_sitter_index import first_call_line, index_for_path  # noqa: PLC0415

    ts_src = b"function run() {\n  $foo();\n  foo$bar();\n}\n"
    ts_idx = index_for_path("web/app.ts", ts_src)
    assert ts_idx is not None
    ts_lines = ts_src.decode().splitlines()
    assert first_call_line(ts_idx.tree.root_node, ts_lines, "foo") is None
    assert first_call_line(ts_idx.tree.root_node, ts_lines, "bar") is None
    assert first_call_line(ts_idx.tree.root_node, ts_lines, "$foo") == 2
    assert first_call_line(ts_idx.tree.root_node, ts_lines, "foo$bar") == 3

    files = {
        "a/mod.py": (
            "from b import svc\n\n"
            "def run(self) -> int:\n"
            "    self . run()\n"
            "    return svc . run()\n"
        ),
        "b/svc.py": "def run() -> int:\n    return 1\n",
    }

    class _SpacedDotTree:
        def read(self, path: str) -> bytes | None:
            return files[path].encode() if path in files else None

    skeleton = review_diagram_skeleton.extract_coordinate_skeleton(
        Grounder(_SpacedDotTree(), {"a/mod.py": [(3, 5)]}),
        ["a/mod.py"], {"a/mod.py": {"b/svc.py"}}, {"a/mod.py": [(3, 5)]},
    )
    assert skeleton is not None
    by_path = {entry["path"]: entry for entry in cast("list[dict[str, Any]]", skeleton["files"])}
    calls_by_line = {c["line"]: c["targets"] for c in by_path["a/mod.py"]["calls"]}
    assert calls_by_line[4] == ["a/mod.py"]
    assert set(calls_by_line[5]) == {"a/mod.py", "b/svc.py"}


def test_ast_calls_handle_ts_go_rust_generics_and_optional_calls() -> None:
    """AST call extraction detects TS/Go/Rust generic and optional calls without matching literal indexing."""
    from daydream.tree_sitter_index import first_call_line, index_for_path  # noqa: PLC0415

    ts_src = (
        b"function run(obj: any, cb?: () => void) {\n"
        b"  useQuery<Data>(req);\n"
        b"  obj.parse<User>(x);\n"
        b"  new Map<string, number>();\n"
        b"  cb?.();\n"
        b"  obj.optFn?.<Data>(req);\n"
        b"}\n"
    )
    ts_idx = index_for_path("web/caller.ts", ts_src)
    assert ts_idx is not None
    ts_lines = ts_src.decode().splitlines()
    assert first_call_line(ts_idx.tree.root_node, ts_lines, "useQuery") == 2
    assert first_call_line(ts_idx.tree.root_node, ts_lines, "parse") == 3
    assert first_call_line(ts_idx.tree.root_node, ts_lines, "Map") == 4
    assert first_call_line(ts_idx.tree.root_node, ts_lines, "cb") == 5
    assert first_call_line(ts_idx.tree.root_node, ts_lines, "optFn") == 6

    go_src = (
        b"package p\ntype User struct{}\nconst KEY = 1\nfunc f[T any](handlers []func(), i int) {\n"
        b"  foo[T](x)\n"
        b"  bar[T]()\n"
        b"  baz[User]()\n"
        b"  qux[*User]()\n"
        b"  quux[int]()\n"
        b"  pkg.Baz[int, string](x, y)\n"
        b"  _ = handlers[0]()\n"
        b"  _ = handlers[i]()\n"
        b"  _ = handlers[KEY]()\n"
        b"}\n"
    )
    go_idx = index_for_path("svc/caller.go", go_src)
    assert go_idx is not None
    go_lines = go_src.decode().splitlines()
    assert first_call_line(go_idx.tree.root_node, go_lines, "foo") == 5
    assert first_call_line(go_idx.tree.root_node, go_lines, "bar") == 6
    assert first_call_line(go_idx.tree.root_node, go_lines, "baz") == 7
    assert first_call_line(go_idx.tree.root_node, go_lines, "qux") == 8
    assert first_call_line(go_idx.tree.root_node, go_lines, "quux") == 9
    assert first_call_line(go_idx.tree.root_node, go_lines, "Baz") == 10
    assert first_call_line(go_idx.tree.root_node, go_lines, "handlers") is None

    rs_src = (
        b"fn f(handlers: &[fn()], i: usize) {\n"
        b"  load::<Item>();\n"
        b"  items.collect::<Vec<_>>();\n"
        b"  crate::store::fetch::<Row>();\n"
        b"  handlers[i]();\n"
        b"}\n"
    )
    rs_idx = index_for_path("src/caller.rs", rs_src)
    assert rs_idx is not None
    rs_lines = rs_src.decode().splitlines()
    assert first_call_line(rs_idx.tree.root_node, rs_lines, "load") == 2
    assert first_call_line(rs_idx.tree.root_node, rs_lines, "collect") == 3
    assert first_call_line(rs_idx.tree.root_node, rs_lines, "fetch") == 4
    assert first_call_line(rs_idx.tree.root_node, rs_lines, "handlers") is None

    # Skeleton extraction picks up cross-file generic and optional calls across TypeScript files.
    files = {
        "api/app.ts": (
            "import { decode, notify } from '../lib/codec';\n"
            "export function handle(raw: string, cb?: () => void) {\n"
            "  const item = decode<User>(raw);\n"
            "  notify?.(item);\n"
            "  return item;\n"
            "}\n"
        ),
        "lib/codec.ts": (
            "export function decode<T>(raw: string): T { return JSON.parse(raw); }\n"
            "export function notify(v: unknown): void {}\n"
        ),
    }

    class _TsTree:
        def read(self, path: str) -> bytes | None:
            return files[path].encode() if path in files else None

    skeleton = review_diagram_skeleton.extract_coordinate_skeleton(
        Grounder(_TsTree(), {"api/app.ts": [(2, 6)], "lib/codec.ts": [(1, 2)]}),
        ["api/app.ts", "lib/codec.ts"], {"api/app.ts": {"lib/codec.ts"}},
        {"api/app.ts": [(2, 6)], "lib/codec.ts": [(1, 2)]},
    )
    assert skeleton is not None
    by_path = {entry["path"]: entry for entry in cast("list[dict[str, Any]]", skeleton["files"])}
    app_calls = {c["symbol"]: (c["line"], c["targets"]) for c in by_path["api/app.ts"]["calls"]}
    assert app_calls["decode"] == (3, ["lib/codec.ts"])
    assert app_calls["notify"] == (4, ["lib/codec.ts"])


def test_coordinate_skeleton_preserves_outbound_external_receiver_calls_and_grounds() -> None:
    """Outbound external-receiver calls stay in coordinate_skeleton (external=True) and ground cleanly."""
    from daydream.review_diagram import Citation, Message, Participant, SequenceSpec  # noqa: PLC0415

    files = {
        "api/handler.py": (
            "from svc.orders import submit_order\n\n"
            "def handle_order(items: list[str]) -> str:\n"
            "    if len(items) == 0:\n"
            "        return 'empty'\n"
            "    return submit_order(items)\n"
        ),
        "svc/orders.py": (
            "def submit_order(items: list[str]) -> str:\n"
            "    count = len(items)\n"
            "    row = db_client.execute('INSERT', count)\n"
            "    http_client.post('/notify', row)\n"
            "    return str(row)\n"
        ),
    }

    class _ExtTree:
        def read(self, path: str) -> bytes | None:
            return files[path].encode() if path in files else None

    hunks = {"api/handler.py": [(3, 6)], "svc/orders.py": [(1, 5)]}
    grounder = Grounder(_ExtTree(), hunks)
    skeleton = review_diagram_skeleton.extract_coordinate_skeleton(
        grounder, ["api/handler.py", "svc/orders.py"], {"api/handler.py": {"svc/orders.py"}}, hunks,
    )
    assert skeleton is not None
    by_path = {entry["path"]: entry for entry in cast("list[dict[str, Any]]", skeleton["files"])}
    svc_calls = {c["symbol"]: c for c in by_path["svc/orders.py"]["calls"]}
    assert svc_calls["execute"]["line"] == 3
    assert svc_calls["execute"]["external"] is True
    assert svc_calls["execute"]["targets"] == []
    assert svc_calls["post"]["line"] == 4
    assert svc_calls["post"]["external"] is True
    assert "len" not in svc_calls
    assert "str" not in svc_calls

    spec = SequenceSpec(
        participants=[
            Participant(name="Client", kind="external", files=[]),
            Participant(name="API", kind="internal", files=["api/handler.py"]),
            Participant(name="Orders", kind="internal", files=["svc/orders.py"]),
            Participant(name="Database", kind="external", files=[]),
        ],
        messages=[
            Message(sender="Client", receiver="API", kind="call", label="handle_order",
                    evidence=Citation(file="api/handler.py", line=3, symbol="handle_order")),
            Message(sender="API", receiver="Orders", kind="call", label="submit_order",
                    evidence=Citation(file="api/handler.py", line=6, symbol="submit_order")),
            Message(sender="Orders", receiver="Database", kind="call", label="execute",
                    evidence=Citation(file="svc/orders.py", line=3, symbol="execute")),
        ],
        blocks=[],
    )
    grounding = grounder.ground(spec)
    assert grounding.rejected == []
    assert grounding.omitted == []
    assert len(grounding.spec.messages) == 3
