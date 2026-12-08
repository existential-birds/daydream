"""The changed-file import graph that review batching reads."""

from __future__ import annotations

from typing import TYPE_CHECKING

from daydream.tree_sitter_index import build_import_graph_with_status, index_for_path

if TYPE_CHECKING:
    from pathlib import Path


def test_build_import_graph_resolves_each_language(tmp_path: Path) -> None:
    """One native graph resolves each language and retains no-edge/unknown siblings."""
    bodies = {"a.py": "import b\n", "b.py": "x = 1\n", "pkg/mod.py": "from .util import helper\n",
              "pkg/util.py": "def helper(): pass\n", "notes.txt": "no grammar\n", "a.ts": 'import { b } from "./b"\n',
              "b.ts": "export const b = 1;\n", "a.go": 'package a\nimport "b"\n', "b.go": "package b\n",
              "a.rs": "use b::c;\n", "b.rs": "pub fn c() {}\n"}
    for name, source in bodies.items():
        path = tmp_path / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(source)
    edges = {"a.py": {"b.py"}, "pkg/mod.py": {"pkg/util.py"}, "a.ts": {"b.ts"}, "a.go": {"b.go"}, "a.rs": {"b.rs"}}
    assert build_import_graph_with_status(list(bodies), tmp_path) == (
        {name: edges.get(name, set()) for name in bodies}, False)
    assert build_import_graph_with_status([name for name in bodies if name != "notes.txt"], tmp_path)[1] is True
    assert build_import_graph_with_status(["a.py", "missing.py"], tmp_path)[1] is False
    assert index_for_path("notes.md", b"# not code\n") is None
