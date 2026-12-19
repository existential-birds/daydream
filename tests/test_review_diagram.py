"""Sequence-diagram grounding, omission floor, eligibility and Mermaid rendering on an in-memory head tree."""

from __future__ import annotations

import copy
import json
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any, NoReturn, cast

import httpx
import pytest

from daydream import agent as real_agent, clock, review_diagram, review_diagram_skeleton, review_enrichments
from daydream.backends.openai_compat import OneShotConfig, OneShotHttpBackend
from daydream.committed_review import run_committed_review
from daydream.evidence.models import DaydreamPhase, DaydreamRunFlow
from daydream.git.models import GitError
from daydream.review_budget import BudgetLedger
from daydream.review_diagram import CapturedHead, Grounder, SequenceSpec, UnavailableDiagram, eligible, render_sequence
from daydream.review_diagram_skeleton import extract_coordinate_skeleton, is_local_only_call
from daydream.review_enrichments import Enrichments
from daydream.tree_sitter_index import call_sites, index_for_path as real_index_for_path
from tests.harness.git_helpers import seed_feature_branch
from tests.harness.review_agent import Reviewer, install
from tests.harness.trajectory import make_recorder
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


class _MapTree:
    def __init__(self, files: dict[str, str], reads: list[str] | None = None) -> None:
        self._files, self._reads = files, reads

    def read(self, path: str) -> bytes | None:
        if self._reads is not None:
            self._reads.append(path)
        return self._files[path].encode() if path in self._files else None


def _by_path(skeleton: dict[str, Any] | None) -> dict[str, dict[str, Any]]:
    assert skeleton is not None
    return {entry["path"]: entry for entry in cast("list[dict[str, Any]]", skeleton["files"])}


def test_coordinate_skeleton_extracts_trims_budget_and_handles_local_vs_qualified_calls(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    files = ["api/handlers.py", "service/orders.py", "store/db.py"]
    graph = {"api/handlers.py": {"service/orders.py"}, "service/orders.py": {"store/db.py"}}
    hunks = {"api/handlers.py": [(4, 7)], "service/orders.py": [(4, 7)], "store/db.py": [(1, 2)]}
    by_path = _by_path(extract_coordinate_skeleton(Grounder(_Tree(), hunks), files, graph, hunks))
    assert set(by_path) == set(files)
    assert any((c["symbol"], c["line"]) == ("place_order", 6) for c in by_path["api/handlers.py"]["calls"])
    assert any(b["line"] == 5 for b in by_path["api/handlers.py"]["branches"])
    assert any((c["symbol"], c["line"]) == ("save", 6) for c in by_path["service/orders.py"]["calls"])
    assert any((r["line"], r["symbol"]) == (2, "save") for r in by_path["store/db.py"]["returns"])

    # Tight budget strips branches/text; ultra-tight returns None; text stripping rescues tight budgets.
    monkeypatch.setattr(review_diagram_skeleton, "DIAGRAM_SKELETON_MAX_BYTES", 900)
    trimmed = extract_coordinate_skeleton(Grounder(_Tree(), hunks), files, graph, hunks)
    assert trimmed is not None
    assert len(json.dumps(trimmed, separators=(",", ":")).encode("utf-8")) <= 900
    monkeypatch.setattr(review_diagram_skeleton, "DIAGRAM_SKELETON_MAX_BYTES", 80)
    assert extract_coordinate_skeleton(Grounder(_Tree(), hunks), files, graph, hunks) is None
    monkeypatch.setattr(review_diagram_skeleton, "DIAGRAM_SKELETON_MAX_BYTES", 16 * 1024)

    long_files = {"api/h.py": f"from svc.w import work\ndef go(p):\n    return work(p + '{'x' * 90}')\n",
                  "svc/w.py": f"def work(v):\n    return v + '{'y' * 90}'\n"}
    lg = Grounder(_MapTree(long_files), {"api/h.py": [(2, 3)]})
    full = extract_coordinate_skeleton(lg, ["api/h.py"], {"api/h.py": {"svc/w.py"}}, {"api/h.py": [(2, 3)]})
    assert full is not None
    monkeypatch.setattr(review_diagram_skeleton, "DIAGRAM_SKELETON_MAX_BYTES",
                        len(json.dumps(full, separators=(",", ":")).encode("utf-8")) - 40)
    fitted = _by_path(extract_coordinate_skeleton(lg, ["api/h.py"], {"api/h.py": {"svc/w.py"}}, {"api/h.py": [(2, 3)]}))
    assert all("text" not in item for entry in fitted.values() for k in ("calls", "returns") for item in entry[k])
    monkeypatch.setattr(review_diagram_skeleton, "DIAGRAM_SKELETON_MAX_BYTES", 16 * 1024)

    # Bare/self calls to locally defined symbols stay local; qualified calls cross files; same-line both survive.
    shared = {"a/m.py": "def run():\n    helper()\n    return 1\ndef helper():\n    return 2\n",
              "b/m.py": "def run():\n    return 3\ndef helper():\n    return 4\n"}
    sh_hunks = {"a/m.py": [(1, 5)], "b/m.py": [(1, 5)]}
    assert extract_coordinate_skeleton(Grounder(_MapTree(shared), sh_hunks), list(shared), {}, sh_hunks) is None
    mixed_src = {
        "a/m.py": (
            "def entry(self, n):\n    return self.calc(n)\n"
            "def calc(self, n):\n    if n > 0:\n        return self . calc(svc . calc(n - 1))\n    return n\n"
        ),
        "b/s.py": "def calc(n):\n    return n + 1\n",
    }
    mixed = _by_path(extract_coordinate_skeleton(
        Grounder(_MapTree(mixed_src), {"a/m.py": [(3, 6)]}), ["a/m.py"], {"a/m.py": {"b/s.py"}}, {"a/m.py": [(3, 6)]}))
    # Unchanged local caller (line 2) targeting changed local def `calc` survives; same-line local+qualified both stay.
    line2 = [c["targets"] for c in mixed["a/m.py"]["calls"] if c["line"] == 2]
    line5 = [c["targets"] for c in mixed["a/m.py"]["calls"] if c["line"] == 5]
    assert line2 == [["a/m.py"]]
    assert ["a/m.py"] in line5
    assert ["a/m.py", "b/s.py"] in line5
    assert extract_coordinate_skeleton(Grounder(_Tree(), {}), ["store/db.py"], {}, {}) is None
    assert extract_coordinate_skeleton(Grounder(_Tree(), {}), files, graph, {}) is None

    # Return count is capped by cross_calls + entrypoints (1 call + 0 entrypoints + 3 returns -> 2 < MIN_MESSAGES).
    ret_heavy = {
        "a/caller.py": "from b.svc import work\ndef entry():\n    return work()\n",
        "b/svc.py": "def work():\n    if flag:\n        return 1\n    return 2\n",
    }
    ret_hunks = {"b/svc.py": [(1, 4)]}
    assert extract_coordinate_skeleton(
        Grounder(_MapTree(ret_heavy), ret_hunks), ["b/svc.py"], {"a/caller.py": {"b/svc.py"}}, ret_hunks,
    ) is None


def test_coordinate_skeleton_filters_non_code_hard_denied_and_oversize_blobs(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    huge = "def huge_fn():\n    return 1\n" + ("# " + "x" * 100 + "\n") * 2600
    assert len(huge.encode()) > 256 * 1024
    files = {
        "api/handler.py": (
            "from svc.worker import execute_job\n\n"
            "def handle_request(payload: str) -> str:\n"
            '    """Docstring:\n    if fake:\n        return execute_job(payload)\n    """\n'
            "    # execute_job(payload)\n"
            '    note = "— execute_job(payload)"; real = execute_job(payload)\n'
            "    return real\n"
        ),
        "svc/worker.py": "def execute_job(item: str) -> str:\n    return item\n",
        "auth/secret.py": "def sign_token(val: str) -> str:\n    return val\n",
        "auth/tokens.py": "def verify_token(val: str) -> str:\n    return val\n",
        "secrets/caller.py": "from api.handler import handle_request\ndef boot():\n    return handle_request('x')\n",
        "big/generated.py": huge,
        "big/caller.py": f"from api.handler import handle_request\ndef go():\n    return handle_request('b')\n{huge}",
    }
    reads, indexed = list[str](), list[str]()

    def _spy_index(path: str, source: bytes) -> object:
        indexed.append(path)
        return real_index_for_path(path, source)

    monkeypatch.setattr(review_diagram_skeleton, "index_for_path", _spy_index)
    monkeypatch.setattr(review_diagram, "index_for_path", _spy_index)
    hunks = {"api/handler.py": [(3, 10)], "svc/worker.py": [(1, 2)], "auth/secret.py": [(1, 2)],
             "big/generated.py": [(1, 2)]}
    by_path = _by_path(extract_coordinate_skeleton(
        Grounder(_MapTree(files, reads), hunks),
        ["api/handler.py", "svc/worker.py", "auth/secret.py", "big/generated.py"],
        {"api/handler.py": {"svc/worker.py", "auth/tokens.py", "big/generated.py"}},
        hunks, find_files=lambda _w: ["secrets/caller.py", "big/caller.py"],
    ))
    assert set(by_path) == {"api/handler.py", "svc/worker.py"}
    assert not ({"auth/secret.py", "auth/tokens.py", "secrets/caller.py"} & set(reads))
    assert not ({"big/generated.py", "big/caller.py"} & set(indexed))
    handler = by_path["api/handler.py"]
    assert ([c["line"] for c in handler["calls"]], [r["line"] for r in handler["returns"]], handler["branches"]) == (
        [9], [10], [])


def test_coordinate_skeleton_unchanged_callers_caps_and_external_calls_ground() -> None:
    many = "\n".join(f"    execute_job('u{i}')" for i in range(15))
    files = {
        "api/handler.py": (
            "from svc.worker import execute_job\n\n"
            "def local_helper(v: str) -> str:\n    return v\n\n"
            f"def handle_request(payload: str) -> str:\n{many}\n    return local_helper(payload)\n\n"
            'if __name__ == "__main__":\n    handle_request("cli")\n'
        ),
        "svc/worker.py": (
            "def execute_job(item: str) -> str:\n    n = len(item)\n"
            "    row = db_client.execute('INSERT', n)\n    return str(row)\n"
        ),
        "cli/entry.py": "from api.handler import handle_request\ndef run_cli():\n    return handle_request('boot')\n",
        "cli/__init__.py": "from api.handler import handle_request\n",
        "other/shadow.py": "def handle_request():\n    return ''\ndef go():\n    return handle_request()\n",
        "other/unrelated.py": "from third.mod import handle_request\ndef run(obj):\n    return obj.handle_request()\n",
    }
    hunks = {"api/handler.py": [(22, 25)], "svc/worker.py": [(1, 4)]}
    grounder = Grounder(_MapTree(files), hunks)
    by_path = _by_path(extract_coordinate_skeleton(
        grounder, ["api/handler.py", "svc/worker.py"], {"api/handler.py": {"svc/worker.py"}}, hunks,
        find_files=lambda _w: ["cli/entry.py", "cli/__init__.py", "other/shadow.py", "other/unrelated.py"],
    ))
    assert "cli/entry.py" in by_path
    assert not ({"cli/__init__.py", "other/shadow.py", "other/unrelated.py"} & set(by_path))
    calls = {c["line"]: c for c in by_path["api/handler.py"]["calls"]}
    assert (calls[22]["targets"], calls[25]["enclosing"], calls[25]["targets"]) == (
        ["api/handler.py"], None, ["api/handler.py"])
    svc_calls = {c["symbol"]: c for c in by_path["svc/worker.py"]["calls"]}
    assert (svc_calls["execute"]["line"], svc_calls["execute"]["external"], svc_calls["execute"]["targets"]) == (
        3, True, [])
    assert not ({"len", "str"} & set(svc_calls))

    spec = SequenceSpec.model_validate({
        "participants": [
            {"name": "Client", "kind": "external", "files": []},
            {"name": "API", "kind": "internal", "files": ["api/handler.py"]},
            {"name": "Worker", "kind": "internal", "files": ["svc/worker.py"]},
            {"name": "DB", "kind": "external", "files": []},
        ],
        "messages": [
            _message("Client>API", "handle_request", "api/handler.py:6", "handle_request"),
            _message("API>Worker", "execute_job", "api/handler.py:7", "execute_job"),
            _message("Worker>DB", "execute", "svc/worker.py:3", "execute"),
        ],
        "blocks": [],
    })
    grounding = grounder.ground(spec)
    assert (grounding.rejected, grounding.omitted, len(grounding.spec.messages)) == ([], [], 3)

    def _boom(_words: object) -> NoReturn:
        raise GitError("grep failed")

    assert extract_coordinate_skeleton(
        grounder, ["api/handler.py", "svc/worker.py"], {"api/handler.py": {"svc/worker.py"}}, hunks, find_files=_boom,
    ) is not None

    # Tight caller_deadline stops unchanged-caller search before invoking find_files.
    grep_calls: list[object] = []

    def _record_grep(words: object) -> list[str]:
        grep_calls.append(words)
        return ["cli/entry.py"]

    assert extract_coordinate_skeleton(
        grounder, ["api/handler.py", "svc/worker.py"], {"api/handler.py": {"svc/worker.py"}}, hunks,
        find_files=_record_grep, caller_deadline=clock.monotonic() - 1.0,
    ) is not None
    assert grep_calls == []


def test_is_local_only_call_classifies_self_super_and_collaborator_receivers() -> None:
    def _classify(path: str, src: bytes) -> list[tuple[str, bool]]:
        idx = real_index_for_path(path, src)
        assert idx is not None
        root = idx.tree.root_node
        return [(c.symbol, is_local_only_call(root, c)) for c in call_sites(root)]

    py = (b"foo(1)\nself.local(2)\ncls.make(3)\nobj.remote(4)\n"
          b"super().base(5)\nsuper(C, self).base2(6)\nself.client.collab(7)\n")
    assert _classify("a.py", py) == [
        ("foo", True), ("local", True), ("make", True), ("remote", False),
        ("super", True), ("base", True), ("super", True), ("base2", True), ("collab", False),
    ]
    ts = (b"class B { f() { foo<number>(1); this.local(2); obj?.bar?.<string>(3); "
          b"new Widget<number>(4); super.base(5); this.client.fetch(6); } }\n")
    assert _classify("a.ts", ts) == [
        ("foo", True), ("local", True), ("bar", False), ("Widget", True), ("base", True), ("fetch", False),
    ]
    assert _classify("a.rs", b"fn f() { foo::<u32>(1); Self::bar(2); self.own(3); Mod::baz::<T>(4); }\n") == [
        ("foo", True), ("bar", True), ("own", True), ("baz", False),
    ]
    assert _classify("a.go", b"package p\nfunc f() { foo(1); pkg.Bar(2) }\n") == [("foo", True), ("Bar", False)]


def _install_diagram_routing(monkeypatch: pytest.MonkeyPatch, rev: Reviewer) -> None:
    install(monkeypatch, rev)
    fake_enrichment_agent: Any = cast("Any", review_enrichments).agent

    async def _route(backend: object, *args: object, **kwargs: object) -> object:
        if isinstance(backend, OneShotHttpBackend):
            return await real_agent.run_agent(backend, *args, **kwargs)  # type: ignore[arg-type]
        return await fake_enrichment_agent.run_agent(backend, *args, **kwargs)

    monkeypatch.setattr(review_enrichments, "agent", SimpleNamespace(run_agent=_route, stop_of=real_agent.stop_of))


async def test_diagram_uses_one_shot_http_with_coordinate_skeleton_and_falls_back_cleanly(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    repo = tmp_path / "oneshot_diagram"
    seed_feature_branch(repo, base=dict.fromkeys(LAYERED, "# placeholder\n"), feature=LAYERED)
    http_calls: list[dict[str, Any]] = []
    fail_http = False

    def handler(req: httpx.Request) -> httpx.Response:
        http_calls.append(json.loads(req.content))
        if fail_http:
            return httpx.Response(500, text="upstream error")
        return httpx.Response(200, json={
            "id": f"diag-{len(http_calls)}",
            "choices": [{"finish_reason": "stop", "message": {"content": json.dumps(GROUNDED)}}],
            "usage": {"prompt_tokens": 80, "completion_tokens": 40},
        })

    cfg = OneShotConfig(endpoint_url="https://api.example.com/v1", model="deepseek/deepseek-v4.1-flash-1214",
                        discovery=False, challenge=False, transport=httpx.MockTransport(handler))
    reviewer = Reviewer()
    _install_diagram_routing(monkeypatch, reviewer)
    value = sealed_of(await run_committed_review(request_for(repo, diagram=True, one_shot=cfg)))
    assert (value["diagram"]["kind"], "P1->>P2: POST /orders" in value["diagram"]["mermaid"], len(http_calls)) == (
        "sequence", True, 1)
    assert "coordinate_skeleton" in http_calls[0]["messages"][1]["content"]
    assert "need_more_context" not in http_calls[0]["messages"][0]["content"]
    assert set(http_calls[0]["response_format"]["json_schema"]["schema"]["properties"]) == {
        "participants", "messages", "blocks"}
    assert not any(call["kind"] == "diagram" for call in reviewer.calls)

    async def _run_fallback(*, expect_skeleton: bool, risk: bool = False,
                            one_shot: OneShotConfig | None = None) -> None:
        rev = Reviewer(hooks={"diagram": lambda *_: GROUNDED})
        _install_diagram_routing(monkeypatch, rev)
        res = sealed_of(await run_committed_review(request_for(repo, diagram=True, risk=risk, one_shot=one_shot)))
        diag = [c for c in rev.calls if c["kind"] == "diagram"]
        assert (res["diagram"]["kind"], len(diag), diag[0]["budget"].limit,
                "coordinate_skeleton" in diag[0]["prompt"]) == ("sequence", 1, 24, expect_skeleton)

    # HTTP failure (with concurrent risk fork), plain non-HTTP review, and insufficient skeleton all fall back cleanly.
    fail_http = True
    await _run_fallback(expect_skeleton=True, risk=True, one_shot=cfg)
    await _run_fallback(expect_skeleton=True)
    fail_http = False
    monkeypatch.setattr(review_diagram_skeleton, "extract_coordinate_skeleton", lambda *_a, **_kw: None)
    await _run_fallback(expect_skeleton=False, one_shot=cfg)


async def test_exhausted_diagram_budget_emits_warning_without_skeleton_or_agent(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    skeleton_called = agent_called = False

    def _fail_extract(*_a: object, **_kw: object) -> None:
        nonlocal skeleton_called
        skeleton_called = True

    async def _fail_agent(*_args: object, **_kwargs: object) -> object:
        nonlocal agent_called
        agent_called = True
        return object()

    monkeypatch.setattr(review_diagram_skeleton, "extract_coordinate_skeleton", _fail_extract)
    monkeypatch.setattr(real_agent, "run_agent", _fail_agent)
    diff = "\n".join(f"--- a/{p}\n+++ b/{p}\n@@ -1,1 +1,1 @@\n+x = 1" for p in LAYERED)
    fake_review: Any = SimpleNamespace(
        inputs=SimpleNamespace(text=diff, captured=object()), unfinished=lambda: True, diagram=None)
    exhausted = Enrichments(
        fake_review, {}, {}, BudgetLedger("test", deadline=clock.monotonic(), limit=0),
        {}, frozenset({"diagram"}), {}, {"api/handlers.py": {"service/orders.py"}},
    )
    recorder = make_recorder(tmp_path, run_flow=DaydreamRunFlow.COMMITTED_REVIEW)
    async with recorder:
        await exhausted.run()
    events = [cast("dict[str, Any]", event) for event in recorder.phase_event_summaries()]
    assert [(event["phase"], event["event"], event["metadata"]) for event in events] == [
        (DaydreamPhase.REVIEW.value, "diagnostic_warning", {"component": "diagram", "code": "budget_exhausted"})]
    assert (fake_review.diagram, skeleton_called, agent_called) == (
        UnavailableDiagram(reason="generation_failed"), False, False)
