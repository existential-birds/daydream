"""Sequence-diagram grounding, omission floor, eligibility and Mermaid rendering on an in-memory head tree."""

from __future__ import annotations

import copy
from typing import TYPE_CHECKING, Any, NoReturn, cast

import pytest

from daydream import review_diagram
from daydream.git.models import GitError
from daydream.review_diagram import CapturedHead, Grounder, SequenceSpec, eligible, render_sequence
from tests.test_committed_review import GROUNDED, LAYERED, _message

if TYPE_CHECKING:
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
