"""Tests for enriched first-message target context, deletion anchors, and AST call sites."""
from __future__ import annotations

import textwrap
from typing import TYPE_CHECKING

from daydream import target_context, tree_sitter_index as tsi
from daydream.committed_review_model import FileTarget
from daydream.diff_parser import diff_hunk_lines, diff_old_paths
from daydream.git.models import GitError
from daydream.repository_paths import conventional_test_paths, safe_frozen_path
from daydream.review_precompiled import fit_whole_lines, read_confined_utf8

if TYPE_CHECKING:
    from pathlib import Path

    import pytest


def _target(path: str) -> FileTarget:
    return FileTarget(target_id=path, file=path, kind="file", source_options=[])


def _by_ctx(blocks: list[target_context.Block], ctx: str) -> list[target_context.Block]:
    return [block for block in blocks if block[0].get("context") == ctx]


def test_supplied_target_context_enriches_old_container_imports_callers_and_tests(tmp_path: Path) -> None:
    old_src = textwrap.dedent("""\
        import os

        class Service:
            \"\"\"Handles billing.\"\"\"
            scale = 1

            def compute(self, x: int) -> int:
                return x + 1
    """)
    new_src = textwrap.dedent("""\
        import os

        class Service:
            \"\"\"Handles billing.\"\"\"
            scale = 1

            def compute(self, x: int) -> int:
                return x * 2
    """)
    caller_src = textwrap.dedent("""\
        from pkg.service import Service

        def run_job(svc: Service) -> int:
            # compute(0) in comment must be ignored
            return svc.compute(42)
    """)
    test_src = textwrap.dedent("""\
        from pkg.service import Service

        def helper() -> int:
            return 1

        def test_compute_doubles() -> None:
            assert Service().compute(3) == 6
    """)
    for rel, body in (
        ("pkg/service.py", new_src),
        ("pkg/runner.py", caller_src),
        ("tests/test_service.py", test_src),
    ):
        full = tmp_path / rel
        full.parent.mkdir(parents=True, exist_ok=True)
        full.write_text(body, encoding="utf-8")

    diff = textwrap.dedent("""\
        diff --git a/pkg/service.py b/pkg/service.py
        --- a/pkg/service.py
        +++ b/pkg/service.py
        @@ -7,2 +7,2 @@ class Service:
             def compute(self, x: int) -> int:
        -        return x + 1
        +        return x * 2
    """)
    blobs = {
        ("old", "pkg/service.py"): old_src,
        ("new", "pkg/service.py"): new_src,
        ("new", "pkg/runner.py"): caller_src,
        ("new", "tests/test_service.py"): test_src,
    }
    blocks = target_context.supplied_target_context(
        tmp_path,
        [(_target("pkg/service.py"), diff)],
        {"pkg/service.py"},
        read_side=lambda side, path: blobs.get((side, path)),
        find_files=lambda _words, _timeout: ["pkg/service.py", "tests/test_service.py", "pkg/runner.py"],
    )

    assert "return x * 2" in _by_ctx(blocks, "enclosing_definition")[0][1]
    assert "return x + 1" in _by_ctx(blocks, "old_definition")[0][1]
    assert _by_ctx(blocks, "old_definition")[0][0]["side"] == "old"
    assert "class Service:" in _by_ctx(blocks, "enclosing_container")[0][1]
    assert "import os" in _by_ctx(blocks, "imports")[0][1]
    callers = _by_ctx(blocks, "direct_caller")
    assert len(callers) == 1
    assert callers[0][0]["path"] == "pkg/runner.py"
    assert "svc.compute(42)" in callers[0][1]
    assert _by_ctx(blocks, "matching_test_path")[0][1] == "tests/test_service.py"
    assert "def test_compute_doubles" in _by_ctx(blocks, "matching_test_snippet")[0][1]


def test_deletion_anchor_selects_def_after_deleted_decorator_at_line_gt_1(tmp_path: Path) -> None:
    old_src = "x = 1\n@dec1\n# note\n@dec2\ndef secret_view() -> int:\n    return 1\n"
    new_src = "x = 1\n# note\n@dec2\ndef secret_view() -> int:\n    return 1\n"
    caller_src = "def entry() -> int:\n    return secret_view()\n"
    test_src = (
        "def test_unrelated() -> None:\n    pass\n"
        "def test_secret_view() -> None:\n    assert secret_view() == 1\n"
    )
    (tmp_path / "views.py").write_text(new_src, encoding="utf-8")
    (tmp_path / "entry.py").write_text(caller_src, encoding="utf-8")
    (tmp_path / "tests").mkdir()
    (tmp_path / "tests/test_views.py").write_text(test_src, encoding="utf-8")
    blobs = {
        ("old", "views.py"): old_src,
        ("new", "views.py"): new_src,
        ("new", "entry.py"): caller_src,
        ("new", "tests/test_views.py"): test_src,
    }
    for diff in (
        textwrap.dedent("""\
            diff --git a/views.py b/views.py
            --- a/views.py
            +++ b/views.py
            @@ -1,6 +1,5 @@
             x = 1
            -@dec1
             # note
             @dec2
             def secret_view() -> int:
                 return 1
        """),
        "diff --git a/views.py b/views.py\n--- a/views.py\n+++ b/views.py\n@@ -2,1 +1,0 @@\n-@dec1\n",
    ):
        blocks = target_context.supplied_target_context(
            tmp_path,
            [(_target("views.py"), diff)],
            {"views.py"},
            read_side=lambda side, path: blobs.get((side, path)),
            find_files=lambda _words, _timeout: ["entry.py"],
        )
        assert any("@dec2\ndef secret_view" in body for _, body in _by_ctx(blocks, "enclosing_definition"))
        assert any("@dec1" in body and "def secret_view" in body for _, body in _by_ctx(blocks, "old_definition"))
        assert any(meta["path"] == "entry.py" for meta, _ in _by_ctx(blocks, "direct_caller"))
        assert "test_secret_view" in _by_ctx(blocks, "matching_test_snippet")[0][1]


def test_deletion_anchor_method_decorator_and_sibling_isolation(tmp_path: Path) -> None:
    # 1. Deleting an early stacked method decorator selects only the method (not whole class) + container header.
    old_cls = "class Service:\n    @auth\n    @cached\n    def run(self) -> int:\n        return 1\n"
    new_cls = "class Service:\n    @cached\n    def run(self) -> int:\n        return 1\n"
    cls_diff = (
        "--- a/svc.py\n+++ b/svc.py\n@@ -1,5 +1,4 @@\n class Service:\n-    @auth\n"
        "     @cached\n     def run(self) -> int:\n         return 1\n"
    )
    (tmp_path / "svc.py").write_text(new_cls, encoding="utf-8")
    cls_blocks = target_context.supplied_target_context(
        tmp_path,
        [(_target("svc.py"), cls_diff)],
        {"svc.py"},
        read_side=lambda side, path: old_cls if side == "old" and path == "svc.py" else new_cls,
    )
    cls_new = [body for _, body in _by_ctx(cls_blocks, "enclosing_definition")]
    assert len(cls_new) == 1
    assert "def run" in cls_new[0]
    assert "class Service:" not in cls_new[0]
    assert any("class Service:" in body for _, body in _by_ctx(cls_blocks, "enclosing_container"))

    # 2. Pure deletion of a whole function omits untouched neighbors both with and without old-side index.
    old_mid = "def before():\n    return 1\ndef removed():\n    return 2\ndef after():\n    return 3\n"
    new_mid = "def before():\n    return 1\ndef after():\n    return 3\n"
    mid_diff = (
        "--- a/mod.py\n+++ b/mod.py\n@@ -1,6 +1,4 @@\n def before():\n     return 1\n"
        "-def removed():\n-    return 2\n def after():\n     return 3\n"
    )
    (tmp_path / "mod.py").write_text(new_mid, encoding="utf-8")
    for reader in (lambda side, path: old_mid if side == "old" and path == "mod.py" else new_mid, None):
        mid_blocks = target_context.supplied_target_context(
            tmp_path, [(_target("mod.py"), mid_diff)], {"mod.py"}, read_side=reader,
        )
        assert _by_ctx(mid_blocks, "enclosing_definition") == []
        if reader is not None:
            assert any("def removed" in body for _, body in _by_ctx(mid_blocks, "old_definition"))

    # 3. Deleting the last line of bar before untouched baz selects bar, not baz.
    old_end = "def bar():\n    a = 1\n    b = 2\ndef baz():\n    return 3\n"
    new_end = "def bar():\n    a = 1\ndef baz():\n    return 3\n"
    end_diff = (
        "--- a/end.py\n+++ b/end.py\n@@ -1,5 +1,4 @@\n def bar():\n     a = 1\n"
        "-    b = 2\n def baz():\n     return 3\n"
    )
    (tmp_path / "end.py").write_text(new_end, encoding="utf-8")
    end_blocks = target_context.supplied_target_context(
        tmp_path,
        [(_target("end.py"), end_diff)],
        {"end.py"},
        read_side=lambda side, path: old_end if side == "old" and path == "end.py" else new_end,
    )
    new_bodies = [body for _, body in _by_ctx(end_blocks, "enclosing_definition")]
    assert any("def bar" in body for body in new_bodies)
    assert all("def baz" not in body for body in new_bodies)


def test_pure_method_deletion_and_hard_denied_old_context(tmp_path: Path) -> None:
    # Pure deletion of a method inside a hard-denied class omits the enclosing class from enclosing_definition
    # while still supplying old_definition for the deleted method and enclosing_container for the class.
    old_cls_del = (
        "class Vault:\n    def removed(self) -> int:\n        return 1\n"
        "    def keep(self) -> int:\n        return 2\n"
    )
    new_cls_del = "class Vault:\n    def keep(self) -> int:\n        return 2\n"
    cls_del_diff = (
        "--- a/auth/vault.py\n+++ b/auth/vault.py\n@@ -1,5 +1,3 @@\n class Vault:\n"
        "-    def removed(self) -> int:\n-        return 1\n     def keep(self) -> int:\n         return 2\n"
    )
    (tmp_path / "auth").mkdir(exist_ok=True)
    (tmp_path / "auth/vault.py").write_text(new_cls_del, encoding="utf-8")
    vault_blobs = {("old", "auth/vault.py"): old_cls_del, ("new", "auth/vault.py"): new_cls_del}
    vault_blocks = target_context.supplied_target_context(
        tmp_path, [(_target("auth/vault.py"), cls_del_diff)], {"auth/vault.py"},
        read_side=lambda side, path: vault_blobs.get((side, path)),
    )
    assert _by_ctx(vault_blocks, "enclosing_definition") == []
    assert [body for _, body in _by_ctx(vault_blocks, "old_definition")] == [
        "    def removed(self) -> int:\n        return 1",
    ]
    assert any("class Vault:" in body for _, body in _by_ctx(vault_blocks, "enclosing_container"))

    # 5. Rust attributes and TypeScript decorators extend decorated_definitions spans.
    rs_idx = tsi.index_for_path("a.rs", b"#[inline]\n// note\n#[cold]\npub fn go() -> i32 { 1 }\n")
    assert rs_idx is not None
    assert rs_idx.decorated_definitions[0].line == 1
    ts_idx = tsi.index_for_path("a.ts", b"@c1\n@c2\nexport class S {\n  @m1\n  @m2\n  run() { return 1; }\n}\n")
    assert ts_idx is not None
    assert [(d.name, d.line) for d in ts_idx.decorated_definitions] == [("S", 1), ("run", 4)]


def test_rename_old_path_and_test_fallback_selection(tmp_path: Path) -> None:
    old_src = "def renamed_fn() -> int:\n    return 1\n"
    new_src = "def renamed_fn() -> int:\n    return 2\n"
    test_src = textwrap.dedent("""\
        class Suite:
            def helper(self) -> None:
                pass

            def test_renamed_fn_case(self) -> None:
                assert True
    """)
    (tmp_path / "new_mod.py").write_text(new_src, encoding="utf-8")
    (tmp_path / "tests").mkdir()
    (tmp_path / "tests/test_new_mod.py").write_text(test_src, encoding="utf-8")

    diff = (
        "diff --git a/old_mod.py b/new_mod.py\nrename from old_mod.py\nrename to new_mod.py\n"
        "--- a/old_mod.py\n+++ b/new_mod.py\n@@ -1,2 +1,2 @@\n def renamed_fn() -> int:\n-    return 1\n+    return 2\n"
    )
    assert diff_old_paths(diff) == {"old_mod.py"}
    blobs = {("old", "old_mod.py"): old_src, ("new", "new_mod.py"): new_src, ("new", "tests/test_new_mod.py"): test_src}
    blocks = target_context.supplied_target_context(
        tmp_path,
        [(_target("new_mod.py"), diff)],
        {"new_mod.py"},
        read_side=lambda side, path: blobs.get((side, path)),
    )
    assert _by_ctx(blocks, "old_definition")[0][0]["path"] == "old_mod.py"
    assert "test_renamed_fn_case" in _by_ctx(blocks, "matching_test_snippet")[0][1]

    # When no symbol matches, fallback prefers a leaf test definition over enclosing container.
    no_match_src = "def alpha() -> int:\n    return 9\n"
    (tmp_path / "other.py").write_text(no_match_src, encoding="utf-8")
    (tmp_path / "tests/test_other.py").write_text(test_src, encoding="utf-8")
    other_diff = "--- a/other.py\n+++ b/other.py\n@@ -1,2 +1,2 @@\n def alpha() -> int:\n-    return 1\n+    return 9\n"
    other_blocks = target_context.supplied_target_context(tmp_path, [(_target("other.py"), other_diff)], {"other.py"})
    assert _by_ctx(other_blocks, "matching_test_snippet")[0][1].startswith("    def test_renamed_fn_case")


def test_bounds_oversize_and_confinement(tmp_path: Path) -> None:
    multi = tmp_path / "multi.py"
    multi.write_bytes(("é" * 20).encode("utf-8"))  # 40 bytes
    assert read_confined_utf8(tmp_path, "multi.py", max_bytes=39, reject_oversize=True) is None
    assert read_confined_utf8(tmp_path, "multi.py", max_bytes=40, reject_oversize=True) == "é" * 20
    assert fit_whole_lines(["abc", "def"], 1, 2, 3) == (1, "abc")
    assert fit_whole_lines(["abcdef"], 1, 1, 3) is None

    outside = tmp_path / "outside.py"
    outside.write_text("x = 1\n", encoding="utf-8")
    repo = tmp_path / "repo"
    repo.mkdir()
    (repo / "link.py").symlink_to(outside)
    assert safe_frozen_path(repo, "link.py") is None
    assert safe_frozen_path(repo, "auth/tokens.py") is None
    assert conventional_test_paths("pkg/sub/foo.py")[0] == "tests/test_foo.py"
    for ext in (".ts", ".tsx", ".mts", ".cts", ".js", ".jsx", ".mjs", ".cjs"):
        assert conventional_test_paths(f"pkg/foo{ext}")[0] == f"pkg/foo.test{ext}"
    assert conventional_test_paths("pkg/foo.go") == ("pkg/foo_test.go",)
    assert conventional_test_paths("src/foo.rs") == ("tests/foo_test.rs", "tests/foo.rs")
    assert conventional_test_paths("README.md") == ()

    big = "def huge():\n" + ("    x = 1\n" * 30_000)
    (repo / "big.py").write_text(big, encoding="utf-8")
    big_diff = "--- a/big.py\n+++ b/big.py\n@@ -1,2 +1,2 @@\n def huge():\n-    x = 0\n+    x = 1\n"
    assert target_context.supplied_target_context(repo, [(_target("big.py"), big_diff)], {"big.py"}) == []


def test_single_target_budget_and_caller_failures(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    small = "def ping() -> int:\n    return 1\n"
    (tmp_path / "small.py").write_text(small, encoding="utf-8")
    small_diff = "--- a/small.py\n+++ b/small.py\n@@ -1,2 +1,2 @@\n def ping() -> int:\n-    return 0\n+    return 1\n"

    def boom(_words: object, _timeout: float) -> list[str]:
        raise GitError("grep failed")

    blocks = target_context.supplied_target_context(
        tmp_path, [(_target("small.py"), small_diff)], {"small.py"}, find_files=boom,
    )
    assert len(_by_ctx(blocks, "enclosing_definition")) == 1

    val = "x" * 70
    body_lines = "\n".join(f"    v_{i} = '{val}'" for i in range(130))
    (tmp_path / "medium.py").write_text(f"def roomy() -> None:\n{body_lines}\n", encoding="utf-8")
    med_diff = (
        f"--- a/medium.py\n+++ b/medium.py\n@@ -1,2 +1,2 @@\n def roomy() -> None:\n-    pass\n+    v_0 = '{val}'\n"
    )
    med_blocks = target_context.supplied_target_context(tmp_path, [(_target("medium.py"), med_diff)], {"medium.py"})
    enc_bytes = len(_by_ctx(med_blocks, "enclosing_definition")[0][1].encode())
    assert enc_bytes > 8 * 1024
    assert enc_bytes <= target_context.SUPPLIED_TARGET_SINGLE_MAX_BYTES

    monkeypatch.setattr(target_context, "CALLER_SCAN_WALL_BUDGET_S", -1.0)
    called = False

    def spy(_words: object, _timeout: float) -> list[str]:
        nonlocal called
        called = True
        return []

    target_context.supplied_target_context(tmp_path, [(_target("small.py"), small_diff)], {"small.py"}, find_files=spy)
    assert not called


def test_call_sites_and_first_call_line_across_languages() -> None:
    py = b"# foo()\ns = 'foo()'\nfoo(1)\nself.local(2)\nobj.remote(3)\n"
    py_idx = tsi.index_for_path("a.py", py)
    assert py_idx is not None
    assert [(c.line, c.symbol) for c in tsi.call_sites(py_idx.tree.root_node)] == [
        (3, "foo"), (4, "local"), (5, "remote"),
    ]
    assert tsi.first_call_line(py_idx.tree.root_node, py.decode().splitlines(), "remote") == 5
    assert tsi.first_call_line(py_idx.tree.root_node, py.decode().splitlines(), "missing") is None

    ts = b"foo<number>(1);\nobj?.bar?.<string>(2);\nnew Widget<number>(3);\n"
    ts_idx = tsi.index_for_path("a.ts", ts)
    assert ts_idx is not None
    assert [c.symbol for c in tsi.call_sites(ts_idx.tree.root_node)] == ["foo", "bar", "Widget"]

    rs = b"fn f() { foo::<u32>(1); Self::bar(2); Mod::baz::<T>(3); }\n"
    rs_idx = tsi.index_for_path("a.rs", rs)
    assert rs_idx is not None
    assert [c.symbol for c in tsi.call_sites(rs_idx.tree.root_node)] == ["foo", "bar", "baz"]

    go = b"package p\nfunc f(h []func(int)) { foo(1); pkg.Bar(2); h[0](3) }\n"
    go_idx = tsi.index_for_path("a.go", go)
    assert go_idx is not None
    assert [c.symbol for c in tsi.call_sites(go_idx.tree.root_node)] == ["foo", "Bar"]

    # Same-line distinct definitions match independently without colliding on span.
    same_line = [tsi.Definition("a", 1, 1), tsi.Definition("b", 1, 1)]
    assert [m.name for m, _ in tsi.match_counterpart_definitions(same_line, same_line, same_line, set())] == ["a", "b"]


def test_diff_hunk_lines_covers_multi_hunk_context_omitted_counts_and_no_newline() -> None:
    diff = textwrap.dedent("""\
        @@ -2,1 +1,0 @@
        -deleted_only
        @@ -5 +5 @@
        -old_single
        +new_single
        @@ -10,3 +10,3 @@
         ctx_a
        -old_mid
        +new_mid
         ctx_b
        \\ No newline at end of file
    """)
    assert diff_hunk_lines(diff) == ([(2, 1), (5, 4), (11, 10)], [(5, 5), (11, 11)])


def test_truncated_large_def_windows_around_hunk_and_dedups_across_hunk_parts(tmp_path: Path) -> None:
    from daydream.committed_review_model import HunkTarget  # noqa: PLC0415

    # 1. Deep edit in a large function windows around the changed line on both new and old sides.
    pad = "\n".join(f"    line_{i} = '{'z' * 80}'" for i in range(1, 220))
    old_big = f"import os\n\ndef massive() -> int:\n{pad}\n    return 1\n"
    new_big = f"import os\n\ndef massive() -> int:\n{pad}\n    return 2\n"
    (tmp_path / "big.py").write_text(new_big, encoding="utf-8")
    test_big = "def test_massive() -> None:\n    assert True\n"
    (tmp_path / "tests").mkdir()
    (tmp_path / "tests/test_big.py").write_text(test_big, encoding="utf-8")
    deep_line = 223
    deep_diff = f"--- a/big.py\n+++ b/big.py\n@@ -{deep_line},1 +{deep_line},1 @@\n-    return 1\n+    return 2\n"
    blobs = {("old", "big.py"): old_big, ("new", "big.py"): new_big, ("new", "tests/test_big.py"): test_big}
    blocks = target_context.supplied_target_context(
        tmp_path, [(_target("big.py"), deep_diff)], {"big.py"},
        read_side=lambda side, path: blobs.get((side, path)),
    )
    new_def = _by_ctx(blocks, "enclosing_definition")[0]
    old_def = _by_ctx(blocks, "old_definition")[0]
    assert "return 2" in new_def[1]
    assert "return 1" in old_def[1]
    new_sr = new_def[0]["source_range"]
    old_sr = old_def[0]["source_range"]
    assert isinstance(new_sr, dict)
    assert isinstance(old_sr, dict)
    assert int(str(new_sr["start"])) <= deep_line <= int(str(new_sr["end"]))
    assert int(str(old_sr["start"])) <= deep_line <= int(str(old_sr["end"]))

    # 2. Split HunkTargets for the same file deduplicate repeated file-level imports and test path blocks.
    p1 = HunkTarget(target_id="part:000001", file="big.py", kind="hunk", hunk_index=0,
                    old_start=4, old_count=1, new_start=4, new_count=1, source_options=[])
    p2 = HunkTarget(target_id="part:000002", file="big.py", kind="hunk", hunk_index=1,
                    old_start=deep_line, old_count=1, new_start=deep_line, new_count=1, source_options=[])
    d1 = "--- a/big.py\n+++ b/big.py\n@@ -4,1 +4,1 @@\n-    line_1 = 'old'\n+    line_1 = 'new'\n"
    part_blocks = target_context.supplied_target_context(
        tmp_path, [(p1, d1), (p2, deep_diff)], {"big.py"},
        read_side=lambda side, path: blobs.get((side, path)),
    )
    assert len(_by_ctx(part_blocks, "imports")) == 1
    assert len(_by_ctx(part_blocks, "matching_test_path")) == 1

    # 3. A definition whose first line exceeds body_cap still windows around its short changed line.
    long_sig = f"def long_sig(arg: str = '{'a' * 14000}') -> int:\n    x = 1\n    return 2\n"
    (tmp_path / "longsig.py").write_text(long_sig, encoding="utf-8")
    sig_diff = "--- a/longsig.py\n+++ b/longsig.py\n@@ -2,2 +2,2 @@\n     x = 1\n-    return 1\n+    return 2\n"
    sig_blocks = target_context.supplied_target_context(tmp_path, [(_target("longsig.py"), sig_diff)], {"longsig.py"})
    assert any("return 2" in body for _, body in _by_ctx(sig_blocks, "enclosing_definition"))


def test_multi_hunk_large_def_emits_windows_for_all_hunks_and_special_char_caller_path(tmp_path: Path) -> None:
    # 1. Two distant hunks inside one >12 KiB function get surrounding windows on both new and old sides.
    pad = "\n".join(f"    line_{i} = '{'z' * 80}'" for i in range(1, 220))
    old_src = f"def massive_multi() -> int:\n    early = 1\n{pad}\n    return 10\n"
    new_src = f"def massive_multi() -> int:\n    early = 2\n{pad}\n    return 20\n"
    (tmp_path / "multi.py").write_text(new_src, encoding="utf-8")
    multi_diff = (
        "--- a/multi.py\n+++ b/multi.py\n"
        "@@ -2,1 +2,1 @@\n-    early = 1\n+    early = 2\n"
        "@@ -222,1 +222,1 @@\n-    return 10\n+    return 20\n"
    )
    blobs = {("old", "multi.py"): old_src, ("new", "multi.py"): new_src}
    blocks = target_context.supplied_target_context(
        tmp_path, [(_target("multi.py"), multi_diff)], {"multi.py"},
        read_side=lambda side, path: blobs.get((side, path)),
    )
    new_bodies = "\n".join(body for _, body in _by_ctx(blocks, "enclosing_definition"))
    old_bodies = "\n".join(body for _, body in _by_ctx(blocks, "old_definition"))
    assert "early = 2" in new_bodies
    assert "return 20" in new_bodies
    assert "early = 1" in old_bodies
    assert "return 10" in old_bodies

    # 2. Git-observed caller paths with bracket/dollar characters (e.g., pages/[id].tsx) are accepted.
    caller_dir = tmp_path / "pages"
    caller_dir.mkdir()
    caller_rel = "pages/[id].tsx"
    (tmp_path / caller_rel).write_text("export function Page() { return computeTotal(42); }\n", encoding="utf-8")
    (tmp_path / "calc.ts").write_text("export function computeTotal(n: number) { return n + 2; }\n", encoding="utf-8")
    ts_diff = (
        "--- a/calc.ts\n+++ b/calc.ts\n@@ -1,1 +1,1 @@\n"
        "-export function computeTotal(n: number) { return n + 1; }\n"
        "+export function computeTotal(n: number) { return n + 2; }\n"
    )
    caller_blocks = target_context.supplied_target_context(
        tmp_path, [(_target("calc.ts"), ts_diff)], {"calc.ts"},
        find_files=lambda syms, _timeout: [caller_rel] if "computeTotal" in syms else [],
    )
    callers = _by_ctx(caller_blocks, "direct_caller")
    assert len(callers) == 1
    assert callers[0][0]["path"] == caller_rel
    assert "computeTotal(42)" in callers[0][1]


def test_receiver_owner_disambiguation_old_budget_sharing_and_last_line_deletion(tmp_path: Path) -> None:
    # 1. Go methods with identical names on distinct receivers never pair across receivers.
    old_go = "package p\n\nfunc (a *Alpha) Run() int {\n\treturn 1\n}\n\nfunc (b *Beta) Run() int {\n\treturn 99\n}\n"
    new_go = "package p\n\nfunc (a *Alpha) Run() int {\n\treturn 2\n}\n\nfunc (b *Beta) Run() int {\n\treturn 99\n}\n"
    (tmp_path / "svc.go").write_text(new_go, encoding="utf-8")
    go_diff = "--- a/svc.go\n+++ b/svc.go\n@@ -4,1 +4,1 @@\n-\treturn 1\n+\treturn 2\n"
    go_blocks = target_context.supplied_target_context(
        tmp_path, [(_target("svc.go"), go_diff)], {"svc.go"},
        read_side=lambda side, path: (old_go if side == "old" else new_go) if path == "svc.go" else None,
    )
    assert all("Beta" not in body for _, body in go_blocks)
    assert any("Alpha" in body and "return 1" in body for _, body in _by_ctx(go_blocks, "old_definition"))

    # 2. Deleting the final line of a large function still windows new enclosing_definition around the end.
    pad = "\n".join(f"    step_{i} = '{'y' * 80}'" for i in range(1, 220))
    old_tail = f"def huge_tail() -> int:\n{pad}\n    keep_end = 1\n    drop_final = 2\n"
    new_tail = f"def huge_tail() -> int:\n{pad}\n    keep_end = 1\n"
    (tmp_path / "tail.py").write_text(new_tail, encoding="utf-8")
    tail_diff = "--- a/tail.py\n+++ b/tail.py\n@@ -222,1 +221,0 @@\n-    drop_final = 2\n"
    tail_blocks = target_context.supplied_target_context(
        tmp_path, [(_target("tail.py"), tail_diff)], {"tail.py"},
        read_side=lambda side, path: (old_tail if side == "old" else new_tail) if path == "tail.py" else None,
    )
    assert any("keep_end = 1" in body for _, body in _by_ctx(tail_blocks, "enclosing_definition"))

    # 3. Old-side del_defs and named_defs share one old_cap so imports are not starved in multi-target batches.
    big_a = "\n".join(f"    a_{i} = '{'a' * 70}'" for i in range(1, 45))
    big_b = "\n".join(f"    b_{i} = '{'b' * 70}'" for i in range(1, 45))
    old_shared = f"import json\n\ndef fn_a() -> None:\n{big_a}\n    old_line = 1\n\ndef fn_b() -> None:\n{big_b}\n"
    new_shared = f"import json\n\ndef fn_a() -> None:\n{big_a}\n\ndef fn_b() -> None:\n{big_b}\n    added = 2\n"
    (tmp_path / "shared.py").write_text(new_shared, encoding="utf-8")
    shared_diff = (
        "--- a/shared.py\n+++ b/shared.py\n"
        "@@ -48,1 +47,0 @@\n-    old_line = 1\n"
        "@@ -93,0 +93,1 @@\n+    added = 2\n"
    )
    extra = [(_target(f"noop{i}.py"), "") for i in range(5)]
    sh_blocks = target_context.supplied_target_context(
        tmp_path, [(_target("shared.py"), shared_diff), *extra], {"shared.py"},
        read_side=lambda side, path: (old_shared if side == "old" else new_shared) if path == "shared.py" else None,
    )
    assert _by_ctx(sh_blocks, "imports")


def test_decorated_test_match_renamed_pure_deletion_and_multifile_diff_scoping(tmp_path: Path) -> None:
    # 1. Decorated test snippet matches symbols in decorator and includes decorator lines.
    (tmp_path / "svc.py").write_text("def compute_fee(x: int) -> int:\n    return x * 2\n", encoding="utf-8")
    (tmp_path / "tests").mkdir()
    test_src = (
        "def test_other() -> None:\n    assert True\n\n"
        "@patch('svc.compute_fee')\ndef test_patched(mock_fn) -> None:\n    assert mock_fn is not None\n"
    )
    (tmp_path / "tests/test_svc.py").write_text(test_src, encoding="utf-8")
    svc_diff = "--- a/svc.py\n+++ b/svc.py\n@@ -2,1 +2,1 @@\n-    return x\n+    return x * 2\n"
    dec_blocks = target_context.supplied_target_context(tmp_path, [(_target("svc.py"), svc_diff)], {"svc.py"})
    snippet = _by_ctx(dec_blocks, "matching_test_snippet")
    assert len(snippet) == 1
    assert "@patch('svc.compute_fee')" in snippet[0][1]
    assert "def test_patched" in snippet[0][1]

    # 2. Pure-deletion hunk inside a renamed function still emits the renamed head definition when old AST exists.
    old_ren = "def old_name() -> int:\n    drop_me = 1\n    return 2\n"
    new_ren = "def new_name() -> int:\n    return 2\n"
    (tmp_path / "ren.py").write_text(new_ren, encoding="utf-8")
    ren_diff = "--- a/ren.py\n+++ b/ren.py\n@@ -2,1 +1,0 @@\n-    drop_me = 1\n"
    ren_blocks = target_context.supplied_target_context(
        tmp_path, [(_target("ren.py"), ren_diff)], {"ren.py"},
        read_side=lambda side, path: (old_ren if side == "old" else new_ren) if path == "ren.py" else None,
    )
    assert any("def new_name" in body for _, body in _by_ctx(ren_blocks, "enclosing_definition"))

    # 3. Multi-file diff only applies hunks and old path belonging to target.file.
    other_src = "def unrelated() -> int:\n    return 1\n"
    (tmp_path / "a_other.py").write_text(other_src, encoding="utf-8")
    target_src = "def first() -> int:\n    return 1\n\ndef second() -> int:\n    return 2\n"
    (tmp_path / "z_target.py").write_text(target_src, encoding="utf-8")
    multi_diff = (
        "diff --git a/a_other.py b/a_other.py\n--- a/a_other.py\n+++ b/a_other.py\n"
        "@@ -1,2 +1,2 @@\n def unrelated() -> int:\n-    return 0\n+    return 1\n"
        "diff --git a/z_target.py b/z_target.py\n--- a/z_target.py\n+++ b/z_target.py\n"
        "@@ -4,2 +4,2 @@\n def second() -> int:\n-    return 0\n+    return 2\n"
    )
    blobs = {("old", "a_other.py"): "def unrelated() -> int:\n    return 0\n", ("new", "a_other.py"): other_src,
             ("old", "z_target.py"): "def first() -> int:\n    return 1\n\ndef second() -> int:\n    return 0\n",
             ("new", "z_target.py"): target_src}
    scoped = target_context.supplied_target_context(
        tmp_path, [(_target("z_target.py"), multi_diff)], {"a_other.py", "z_target.py"},
        read_side=lambda side, path: blobs.get((side, path)),
    )
    assert all("def first" not in body for _, body in _by_ctx(scoped, "enclosing_definition"))
    assert any("def second" in body for _, body in _by_ctx(scoped, "enclosing_definition"))
    assert all(m.get("path") == "z_target.py" for m, _ in _by_ctx(scoped, "old_definition"))


def test_per_target_caller_timeout_and_same_owner_overload_matching(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    from daydream.diff_parser import file_diff_for_path  # noqa: PLC0415

    # 1. Multi-target caller search passes deterministic per-target timeout shares (1.5/3, 1.5/2, 1.5/1).
    monkeypatch.setattr("daydream.target_context.time.monotonic", lambda: 100.0)
    for name in ("t1.py", "t2.py", "t3.py"):
        (tmp_path / name).write_text("def shared_op() -> int:\n    return 2\n", encoding="utf-8")
    diffs = [(
        _target(name),
        f"--- a/{name}\n+++ b/{name}\n@@ -2,1 +2,1 @@\n-    return 1\n+    return 2\n",
    ) for name in ("t1.py", "t2.py", "t3.py")]
    seen_timeouts: list[float] = []

    def record_timeout(_syms: object, timeout: float) -> list[str]:
        seen_timeouts.append(timeout)
        return []

    target_context.supplied_target_context(
        tmp_path, diffs, {"t1.py", "t2.py", "t3.py"}, find_files=record_timeout,
    )
    assert seen_timeouts == [0.5, 0.75, 1.5]

    # 2. Same-owner overloads: first target matches seen overload 1 (no dup), second matches unseen overload 2.
    cands = [tsi.Definition("parse", 1, 3), tsi.Definition("parse", 20, 25)]
    src = [tsi.Definition("parse", 1, 3), tsi.Definition("parse", 5, 8)]
    seen = {("parse", 1, 3)}
    pairs = tsi.match_counterpart_definitions(cands, src, src, seen)
    assert pairs == [(tsi.Definition("parse", 20, 25), tsi.Definition("parse", 5, 8))]

    # 3. Plain diff hunk lines starting with '--- ' / '+++ ' (e.g. SQL comments) are not split as file headers.
    sql_diff = "--- a/q.sql\n+++ b/q.sql\n@@ -1,2 +1,2 @@\n--- old comment\n+++ new comment\n SELECT 1;\n"
    assert file_diff_for_path(sql_diff, "q.sql") == sql_diff

    # 4. Large def with both deletion hunk and distant pure-addition hunk gets old-side context for both regions.
    pad = "\n".join(f"    mid_{i} = '{'q' * 75}'" for i in range(1, 140))
    old_mix = f"def mix_fn() -> int:\n    drop_top = 1\n{pad}\n    tail_anchor = 9\n"
    new_mix = f"def mix_fn() -> int:\n{pad}\n    tail_anchor = 9\n    added_tail = 10\n"
    (tmp_path / "mix.py").write_text(new_mix, encoding="utf-8")
    mix_diff = (
        "--- a/mix.py\n+++ b/mix.py\n"
        "@@ -2,1 +1,0 @@\n-    drop_top = 1\n"
        "@@ -142,0 +142,1 @@\n+    added_tail = 10\n"
    )
    mix_blocks = target_context.supplied_target_context(
        tmp_path, [(_target("mix.py"), mix_diff)], {"mix.py"},
        read_side=lambda side, path: (old_mix if side == "old" else new_mix) if path == "mix.py" else None,
    )
    old_bodies = "\n".join(body for _, body in _by_ctx(mix_blocks, "old_definition"))
    assert "drop_top = 1" in old_bodies
    assert "tail_anchor = 9" in old_bodies


def test_hard_denied_tests_go_rust_containers_and_js_call_tests(tmp_path: Path) -> None:
    # 1. Hard-denied conventional tests (tests/test_auth.py) and callers (auth/gate.py) are NOT suppressed.
    (tmp_path / "tests").mkdir()
    (tmp_path / "auth").mkdir()
    auth_src = "def verify_session(tok: str) -> bool:\n    return bool(tok)\n"
    auth_test = "def test_verify_session() -> None:\n    assert verify_session('ok')\n"
    auth_caller = "def check_req(tok: str) -> bool:\n    return verify_session(tok)\n"
    (tmp_path / "auth.py").write_text(auth_src, encoding="utf-8")
    (tmp_path / "tests/test_auth.py").write_text(auth_test, encoding="utf-8")
    (tmp_path / "auth/gate.py").write_text(auth_caller, encoding="utf-8")
    auth_diff = "--- a/auth.py\n+++ b/auth.py\n@@ -2,1 +2,1 @@\n-    return False\n+    return bool(tok)\n"
    auth_blocks = target_context.supplied_target_context(
        tmp_path, [(_target("auth.py"), auth_diff)], {"auth.py"},
        find_files=lambda syms, _timeout: ["auth/gate.py"] if "verify_session" in syms else [],
    )
    assert any(body == "tests/test_auth.py" for _, body in _by_ctx(auth_blocks, "matching_test_path"))
    assert any("test_verify_session" in body for _, body in _by_ctx(auth_blocks, "matching_test_snippet"))
    assert any(meta["path"] == "auth/gate.py" for meta, _ in _by_ctx(auth_blocks, "direct_caller"))

    # 2. Go methods resolve receiver type struct headers; Rust impl methods resolve impl headers (not outer mod).
    go_src = "package p\ntype Service[T any] struct {\n\tx T\n}\nfunc (s *Service[T]) Run() int {\n\treturn 2\n}\n"
    (tmp_path / "svc.go").write_text(go_src, encoding="utf-8")
    go_diff = "--- a/svc.go\n+++ b/svc.go\n@@ -6,1 +6,1 @@\n-\treturn 1\n+\treturn 2\n"
    go_blocks = target_context.supplied_target_context(tmp_path, [(_target("svc.go"), go_diff)], {"svc.go"})
    go_containers = [body for _, body in _by_ctx(go_blocks, "enclosing_container")]
    assert len(go_containers) == 1
    assert "type Service[T any] struct" in go_containers[0]

    rs_src = (
        "mod inner {\n    pub struct S { x: i32 }\n    #[allow(dead_code)]\n"
        "    impl S {\n        pub fn run(&self) -> i32 {\n            self.x + 1\n        }\n    }\n}\n"
    )
    (tmp_path / "lib.rs").write_text(rs_src, encoding="utf-8")
    rs_diff = "--- a/lib.rs\n+++ b/lib.rs\n@@ -6,1 +6,1 @@\n-            self.x\n+            self.x + 1\n"
    rs_blocks = target_context.supplied_target_context(tmp_path, [(_target("lib.rs"), rs_diff)], {"lib.rs"})
    rs_containers = [body for _, body in _by_ctx(rs_blocks, "enclosing_container")]
    assert len(rs_containers) == 1
    assert "impl S {" in rs_containers[0]
    assert "mod inner" not in rs_containers[0]

    # 3. JS/TS Vitest/Jest call-style tests match the specific it()/test() block rather than head lines.
    ts_src = "export function computeTotal(n: number): number {\n  return n + 1;\n}\n"
    ts_pad = "\n".join(f"// header line {i}" for i in range(1, 50))
    ts_test = (
        f"import {{ computeTotal }} from './billing';\n{ts_pad}\n"
        "describe('billing', () => {\n  it('other', () => { expect(1).toBe(1); });\n"
        "  it.only('computeTotal handles tax', () => {\n    expect(computeTotal(10)).toBe(11);\n  });\n});\n"
    )
    (tmp_path / "billing.ts").write_text(ts_src, encoding="utf-8")
    (tmp_path / "billing.test.ts").write_text(ts_test, encoding="utf-8")
    ts_diff = "--- a/billing.ts\n+++ b/billing.ts\n@@ -2,1 +2,1 @@\n-  return n;\n+  return n + 1;\n"
    ts_blocks = target_context.supplied_target_context(tmp_path, [(_target("billing.ts"), ts_diff)], {"billing.ts"})
    ts_snips = [body for _, body in _by_ctx(ts_blocks, "matching_test_snippet")]
    assert len(ts_snips) == 1
    assert "computeTotal handles tax" in ts_snips[0]
    assert "// header line 1" not in ts_snips[0]
