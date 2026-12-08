"""The changed-file import graph that review batching reads."""

from __future__ import annotations

from typing import TYPE_CHECKING

from daydream.import_graph import build_import_graph_with_status

if TYPE_CHECKING:
    from pathlib import Path


def test_build_import_graph_resolves_python_edges(tmp_path: Path) -> None:
    """One native graph resolves each language and retains no-edge/unknown siblings."""
    bodies = {
        "a.py": "import b\n",
        "b.py": "x = 1\n",
        "pkg/mod.py": "from .util import helper\n",
        "pkg/util.py": "def helper(): pass\n",
        "notes.txt": "no grammar\n",
        "a.ts": 'import { b } from "./b"\n',
        "b.ts": "export const b = 1;\n",
        "a.go": 'package a\nimport "b"\n',
        "b.go": "package b\n",
        "a.rs": "use b::c;\n",
        "b.rs": "pub fn c() {}\n",
    }
    for name, source in bodies.items():
        path = tmp_path / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(source)
    graph, complete_with_unknown = build_import_graph_with_status(list(bodies), tmp_path)
    assert complete_with_unknown is False
    assert graph == {
        "a.py": {"b.py"},
        "b.py": set(),
        "pkg/mod.py": {"pkg/util.py"},
        "pkg/util.py": set(),
        "notes.txt": set(),
        "a.ts": {"b.ts"},
        "b.ts": set(),
        "a.go": {"b.go"},
        "b.go": set(),
        "a.rs": {"b.rs"},
        "b.rs": set(),
    }
    supported_files = [name for name in bodies if name != "notes.txt"]
    assert build_import_graph_with_status(supported_files, tmp_path)[1] is True
    assert build_import_graph_with_status([], tmp_path) == ({}, True)
    assert build_import_graph_with_status(["a.py", "missing.py"], tmp_path)[1] is False
