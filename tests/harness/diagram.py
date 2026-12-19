"""Shared sequence-diagram fixtures and grounding helpers for review tests."""
from __future__ import annotations

import copy
from typing import TYPE_CHECKING, Any, cast

from daydream.review_diagram import Grounder, SequenceSpec
from tests.harness.git_helpers import seed_feature_branch

if TYPE_CHECKING:
    from pathlib import Path

    from daydream import review_diagram
LAYERED = {"api/handlers.py": "from service.orders import place_order\n\n\ndef handle(request):\n"
                             "    if request.valid:\n        return place_order(request.items)\n    return None\n",
           "service/orders.py": "from store.db import save\n\n\ndef place_order(items):\n    total = len(items)\n"
                                "    record = save(items, total)\n    return record\n",
           "store/db.py": "def save(items, total):\n    return {'items': items, 'total': total}\n"}
TREE = {**LAYERED, "vendor/client.lua": "local function fetch(items)\n  return http.get(items)\nend\n",
        "store/flags.py": "loop = 0\nmatch = pattern.match(text)\n"}
class MapTree:
    def __init__(self, files: dict[str, str], reads: list[str] | None = None) -> None:
        self._files, self._reads = files, reads
    def read(self, path: str) -> bytes | None:
        if self._reads is not None:
            self._reads.append(path)
        return self._files[path].encode() if path in self._files else None
def tree() -> MapTree: return MapTree(TREE)
def ground(spec: dict[str, Any], hunks: dict[str, list[tuple[int, int]]] | None = None) -> review_diagram.Grounding:
    full = {path: [(1, 100)] for path in TREE}
    return Grounder(tree(), full if hunks is None else hunks).ground(SequenceSpec.model_validate(spec))
def edit(path: str, value: object) -> dict[str, Any]:
    spec: dict[str, Any] = copy.deepcopy(GROUNDED)
    node: Any = spec
    *parents, leaf = path.split(".")
    for key in parents:
        node = node[int(key)] if key.isdigit() else node[key]
    node[int(leaf) if leaf.isdigit() else leaf] = value
    return spec
def message(route: str, label: str, citation: str, symbol: str) -> dict[str, Any]:
    (sender, receiver), file, line = route.split(">"), *citation.split(":")
    return {"sender": sender, "receiver": receiver.lstrip("-"), "label": label,
            "kind": "reply" if receiver.startswith("-") else "call",
            "evidence": {"file": file, "line": int(line), "symbol": symbol}}
GROUNDED: dict[str, Any] = {"participants": [{"name": "Client", "kind": "external", "files": []},
    {"name": "API", "kind": "internal", "files": ["api/handlers.py"]},
    {"name": "Orders", "kind": "internal", "files": ["./service/orders.py"]},
    {"name": "Store", "kind": "internal", "files": ["store/db.py"]}],
    "messages": [message("Client>API", "POST /orders", "api/handlers.py:4", "handle"),
        message("API>Orders", "place_order", "api/handlers.py:6", "place_order"),
        message("Orders>Store", "save <rows>; then | commit", "service/orders.py:5", "save"),
        message("Store>-Orders", "record", "store/db.py:2", "save")],
    "blocks": [{"kind": "opt", "branches": [{"condition": "valid request",
        "evidence": {"file": "api/handlers.py", "line": 5}, "messages": [1, 2, 3]}]}]}
INVENTED = {**GROUNDED, "participants": [*GROUNDED["participants"],
    {"name": "Cache", "kind": "internal", "files": ["cache/../../lru.py"]}],
    "messages": [*GROUNDED["messages"], message("API>Cache", "lookup", "api/handlers.py:6", "get")]}
UNGROUNDED = {**GROUNDED, "messages": [{**m, "evidence": {**m["evidence"], "symbol": "invented"}}
                                        for m in GROUNDED["messages"]]}
def vendor(symbol: str) -> dict[str, Any]:
    vendor = {"name": "Vendor", "kind": "internal", "files": ["vendor/client.lua"]}
    return {**GROUNDED, "participants": [*GROUNDED["participants"], vendor], "messages": [
        *GROUNDED["messages"], message("Store>Vendor", "fetch", "store/db.py:1", symbol)]}
def by_path(skeleton: dict[str, Any] | None) -> dict[str, dict[str, Any]]:
    assert skeleton is not None
    return {entry["path"]: entry for entry in cast("list[dict[str, Any]]", skeleton["files"])}
def seed_diagram_repo(repo: Path) -> Path:
    seed_feature_branch(repo, base=dict.fromkeys(LAYERED, "# placeholder\n"), feature=LAYERED)
    return repo
