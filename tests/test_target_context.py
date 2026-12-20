from __future__ import annotations

from typing import TYPE_CHECKING

from daydream import target_context, tree_sitter_index as tsi
from daydream.committed_review_model import FileTarget, HunkTarget
from daydream.diff_parser import diff_hunk_lines, diff_old_paths
from daydream.git.models import GitError
from daydream.repository_paths import conventional_test_paths, safe_frozen_path
from daydream.review_precompiled import fit_whole_lines, read_confined_utf8

if TYPE_CHECKING:
    from collections.abc import Callable
    from pathlib import Path

    import pytest
def _target(path: str) -> FileTarget: return FileTarget(target_id=path, file=path, kind="file", source_options=[])
def _by_ctx(blocks: list[target_context.Block], ctx: str) -> list[target_context.Block]:
    return [block for block in blocks if block[0].get("context") == ctx]
def _read(blobs: dict[tuple[str, str], str]) -> Callable[[str, str], str | None]:
    return lambda side, path: blobs.get((side, path))
def _write(tmp_path: Path, rel: str, body: str) -> None:
    full = tmp_path / rel
    full.parent.mkdir(parents=True, exist_ok=True)
    full.write_text(body, encoding="utf-8")
def test_supplied_target_context_enriches_old_container_imports_callers_and_tests(tmp_path: Path) -> None:
    old_src = 'import os\n\nclass Service:\n    """."""\n    x=1\n\n    def compute(self,x):\n        return x + 1\n'
    new_src = old_src.replace("return x + 1", "return x * 2")
    caller_src = "from pkg.service import Service\n\ndef run_job(svc):\n    # compute(0)\n    return svc.compute(42)\n"
    test_src = "from pkg.service import Service\n\ndef test_compute_doubles():\n    assert Service().compute(3) == 6\n"
    for rel, body in (("pkg/service.py", new_src), ("pkg/runner.py", caller_src), ("tests/test_service.py", test_src)):
        _write(tmp_path, rel, body)
    diff = ("diff --git a/pkg/service.py b/pkg/service.py\n--- a/pkg/service.py\n+++ b/pkg/service.py\n"
            "@@ -7,2 +7,2 @@ class Service:\n     def compute(self,x):\n"
            "-        return x + 1\n+        return x * 2\n")
    blobs = {("old", "pkg/service.py"): old_src, ("new", "pkg/service.py"): new_src,
             ("new", "pkg/runner.py"): caller_src, ("new", "tests/test_service.py"): test_src}
    blocks = target_context.supplied_target_context(
        tmp_path, [(_target("pkg/service.py"), diff)], {"pkg/service.py"}, read_side=_read(blobs),
        find_files=lambda _words, _timeout: ["pkg/service.py", "tests/test_service.py", "pkg/runner.py"])
    callers = _by_ctx(blocks, "direct_caller")
    old_def = _by_ctx(blocks, "old_definition")
    assert ("return x * 2" in _by_ctx(blocks, "enclosing_definition")[0][1], "return x + 1" in old_def[0][1],
            old_def[0][0]["side"], "class Service:" in _by_ctx(blocks, "enclosing_container")[0][1],
            "import os" in _by_ctx(blocks, "imports")[0][1], (len(callers), callers[0][0]["path"]),
            "svc.compute(42)" in callers[0][1], _by_ctx(blocks, "matching_test_path")[0][1],
            "def test_compute_doubles" in _by_ctx(blocks, "matching_test_snippet")[0][1]) == (
        True, True, "old", True, True, (1, "pkg/runner.py"), True, "tests/test_service.py", True)
def _anchor_blocks(tmp_path: Path, rel: str, diff: str, blobs: dict[tuple[str, str], str],
                   find_files: Callable[..., list[str]] | None = None) -> list[target_context.Block]:
    return target_context.supplied_target_context(tmp_path, [(_target(rel), diff)], {rel}, read_side=_read(blobs),
                                                  find_files=find_files)
def test_pure_method_deletion_and_hard_denied_old_context(tmp_path: Path) -> None:
    old_cls_del = ("class Vault:\n    def removed(self) -> int:\n        return 1\n"
                   "    def keep(self) -> int:\n        return 2\n")
    new_cls_del = "class Vault:\n    def keep(self) -> int:\n        return 2\n"
    _write(tmp_path, "auth/vault.py", new_cls_del)
    cls_del_diff = ("--- a/auth/vault.py\n+++ b/auth/vault.py\n@@ -1,5 +1,3 @@\n class Vault:\n"
                    "-    def removed(self) -> int:\n-        return 1\n     def keep(self) -> int:\n"
                    "         return 2\n")
    vault_blobs = {("old", "auth/vault.py"): old_cls_del, ("new", "auth/vault.py"): new_cls_del}
    vault_blocks = _anchor_blocks(tmp_path, "auth/vault.py", cls_del_diff, vault_blobs)
    rs_idx = tsi.index_for_path("a.rs", b"#[inline]\n// note\n#[cold]\npub fn go() -> i32 { 1 }\n")
    ts_idx = tsi.index_for_path("a.ts", b"@c1\n@c2\nexport class S {\n  @m1\n  @m2\n  run() { return 1; }\n}\n")
    assert (_by_ctx(vault_blocks, "enclosing_definition"),
            [body for _, body in _by_ctx(vault_blocks, "old_definition")],
            any("class Vault:" in body for _, body in _by_ctx(vault_blocks, "enclosing_container")),
            rs_idx is not None and rs_idx.decorated_definitions[0].line == 1,
            ts_idx is not None and [(d.name, d.line) for d in ts_idx.decorated_definitions]) == (
        [], ["    def removed(self) -> int:\n        return 1"], True, True, [("S", 1), ("run", 4)])
def test_bounds_oversize_and_confinement(tmp_path: Path) -> None:
    _write(tmp_path, "multi.py", "é" * 20)
    outside = tmp_path / "outside.py"
    outside.write_text("x = 1\n", encoding="utf-8")
    repo = tmp_path / "repo"
    repo.mkdir()
    (repo / "link.py").symlink_to(outside)
    assert (read_confined_utf8(tmp_path, "multi.py", max_bytes=39, reject_oversize=True),
            read_confined_utf8(tmp_path, "multi.py", max_bytes=40, reject_oversize=True),
            fit_whole_lines(["abc", "def"], 1, 2, 3), fit_whole_lines(["abcdef"], 1, 1, 3),
            safe_frozen_path(repo, "link.py"), safe_frozen_path(repo, "auth/tokens.py"),
            conventional_test_paths("pkg/sub/foo.py")[0], conventional_test_paths("pkg/foo.ts")[0],
            conventional_test_paths("pkg/foo.go"), conventional_test_paths("src/foo.rs"),
            conventional_test_paths("README.md")) == (
        None, "é" * 20, (1, "abc"), None, None, None, "tests/test_foo.py", "pkg/foo.test.ts",
        ("pkg/foo_test.go",), ("tests/foo_test.rs", "tests/foo.rs"), ())
    big = "def huge():\n" + ("    x = 1\n" * 30_000)
    _write(repo, "big.py", big)
    big_diff = "--- a/big.py\n+++ b/big.py\n@@ -1,2 +1,2 @@\n def huge():\n-    x = 0\n+    x = 1\n"
    assert target_context.supplied_target_context(repo, [(_target("big.py"), big_diff)], {"big.py"}) == []
def test_single_target_budget_and_caller_failures(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _write(tmp_path, "small.py", "def ping() -> int:\n    return 1\n")
    small_diff = "--- a/small.py\n+++ b/small.py\n@@ -1,2 +1,2 @@\n def ping() -> int:\n-    return 0\n+    return 1\n"
    def boom(_words: object, _timeout: float) -> list[str]: raise GitError("grep failed")
    blocks = target_context.supplied_target_context(tmp_path, [(_target("small.py"), small_diff)], {"small.py"},
                                                    find_files=boom)
    assert len(_by_ctx(blocks, "enclosing_definition")) == 1
    val = "x" * 70
    body_lines = "\n".join(f"    v_{i} = '{val}'" for i in range(130))
    _write(tmp_path, "medium.py", f"def roomy() -> None:\n{body_lines}\n")
    med_diff = (f"--- a/medium.py\n+++ b/medium.py\n@@ -1,2 +1,2 @@\n def roomy() -> None:\n"
                f"-    pass\n+    v_0 = '{val}'\n")
    med_blocks = target_context.supplied_target_context(tmp_path, [(_target("medium.py"), med_diff)], {"medium.py"})
    enc_bytes = len(_by_ctx(med_blocks, "enclosing_definition")[0][1].encode())
    assert 8 * 1024 < enc_bytes <= target_context.SUPPLIED_TARGET_SINGLE_MAX_BYTES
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
    assert ([(c.line, c.symbol) for c in tsi.call_sites(py_idx.tree.root_node)],
            tsi.first_call_line(py_idx.tree.root_node, py.decode().splitlines(), "remote"),
            tsi.first_call_line(py_idx.tree.root_node, py.decode().splitlines(), "missing")) == (
        [(3, "foo"), (4, "local"), (5, "remote")], 5, None)
    diff = ("@@ -2,1 +1,0 @@\n-deleted_only\n@@ -5 +5 @@\n-old_single\n+new_single\n@@ -10,3 +10,3 @@\n"
            " ctx_a\n-old_mid\n+new_mid\n ctx_b\n\\ No newline at end of file\n")
    assert diff_hunk_lines(diff) == ([(2, 1), (5, 4), (11, 10)], [(5, 5), (11, 11)])
    for name, src, expected in (
        ("a.ts", b"foo<number>(1);\nobj?.bar?.<string>(2);\nnew Widget<number>(3);\n", ["foo", "bar", "Widget"]),
        ("a.rs", b"fn f() { foo::<u32>(1); Self::bar(2); Mod::baz::<T>(3); }\n", ["foo", "bar", "baz"]),
        ("a.go", b"package p\nfunc f(h []func(int)) { foo(1); pkg.Bar(2); h[0](3) }\n", ["foo", "Bar"]),
    ):
        idx = tsi.index_for_path(name, src)
        assert idx is not None
        assert [c.symbol for c in tsi.call_sites(idx.tree.root_node)] == expected
    same_line = [tsi.Definition("a", 1, 1), tsi.Definition("b", 1, 1)]
    matched = tsi.match_counterpart_definitions(same_line, same_line, same_line, set())
    assert [m.name for m, _ in matched] == ["a", "b"]
def test_receiver_owner_disambiguation_old_budget_sharing_and_last_line_deletion(tmp_path: Path) -> None:
    old_go = "package p\n\nfunc (a *Alpha) Run() int {\n\treturn 1\n}\n\nfunc (b *Beta) Run() int {\n\treturn 99\n}\n"
    new_go = old_go.replace("return 1", "return 2")
    _write(tmp_path, "svc.go", new_go)
    go_diff = "--- a/svc.go\n+++ b/svc.go\n@@ -4,1 +4,1 @@\n-\treturn 1\n+\treturn 2\n"
    go_blocks = _anchor_blocks(tmp_path, "svc.go", go_diff, {("old", "svc.go"): old_go, ("new", "svc.go"): new_go})
    pad = "\n".join(f"    step_{i} = '{'y' * 80}'" for i in range(1, 220))
    old_tail = f"def huge_tail() -> int:\n{pad}\n    keep_end = 1\n    drop_final = 2\n"
    new_tail = f"def huge_tail() -> int:\n{pad}\n    keep_end = 1\n"
    _write(tmp_path, "tail.py", new_tail)
    tail_diff = "--- a/tail.py\n+++ b/tail.py\n@@ -222,1 +221,0 @@\n-    drop_final = 2\n"
    tail_blocks = _anchor_blocks(tmp_path, "tail.py", tail_diff,
                                 {("old", "tail.py"): old_tail, ("new", "tail.py"): new_tail})
    big_a = "\n".join(f"    a_{i} = '{'a' * 70}'" for i in range(1, 45))
    big_b = "\n".join(f"    b_{i} = '{'b' * 70}'" for i in range(1, 45))
    old_shared = f"import json\n\ndef fn_a() -> None:\n{big_a}\n    old_line = 1\n\ndef fn_b() -> None:\n{big_b}\n"
    new_shared = f"import json\n\ndef fn_a() -> None:\n{big_a}\n\ndef fn_b() -> None:\n{big_b}\n    added = 2\n"
    _write(tmp_path, "shared.py", new_shared)
    shared_diff = ("--- a/shared.py\n+++ b/shared.py\n@@ -48,1 +47,0 @@\n-    old_line = 1\n"
                   "@@ -93,0 +93,1 @@\n+    added = 2\n")
    extra = [(_target(f"noop{i}.py"), "") for i in range(5)]
    shared_blocks = target_context.supplied_target_context(
        tmp_path, [(_target("shared.py"), shared_diff), *extra], {"shared.py"},
        read_side=lambda side, path: (old_shared if side == "old" else new_shared) if path == "shared.py" else None)
    assert (all("Beta" not in body for _, body in go_blocks),
            any("Alpha" in body and "return 1" in body for _, body in _by_ctx(go_blocks, "old_definition")),
            any("keep_end = 1" in body for _, body in _by_ctx(tail_blocks, "enclosing_definition")),
            any("import json" in body for _, body in _by_ctx(shared_blocks, "imports"))) == (True, True, True, True)
def test_decorated_test_match_renamed_pure_deletion_and_multifile_diff_scoping(tmp_path: Path) -> None:
    _write(tmp_path, "svc.py", "def compute_fee(x: int) -> int:\n    return x * 2\n")
    test_src = ("def test_other() -> None:\n    assert True\n\n"
                "@patch('svc.compute_fee')\ndef test_patched(mock_fn) -> None:\n    assert mock_fn is not None\n")
    _write(tmp_path, "tests/test_svc.py", test_src)
    svc_diff = "--- a/svc.py\n+++ b/svc.py\n@@ -2,1 +2,1 @@\n-    return x\n+    return x * 2\n"
    dec_blocks = target_context.supplied_target_context(tmp_path, [(_target("svc.py"), svc_diff)], {"svc.py"})
    snippet = _by_ctx(dec_blocks, "matching_test_snippet")
    assert (len(snippet), "@patch('svc.compute_fee')" in snippet[0][1],
            "def test_patched" in snippet[0][1]) == (1, True, True)
    old_ren = "def old_name() -> int:\n    drop_me = 1\n    return 2\n"
    new_ren = "def new_name() -> int:\n    return 2\n"
    _write(tmp_path, "ren.py", new_ren)
    ren_diff = "--- a/ren.py\n+++ b/ren.py\n@@ -2,1 +1,0 @@\n-    drop_me = 1\n"
    _ren = _anchor_blocks(tmp_path, "ren.py", ren_diff, {("old", "ren.py"): old_ren, ("new", "ren.py"): new_ren})
    _write(tmp_path, "tests/test_other.py", "class S:\n    def h():\n        pass\n    def k():\n        pass\n")
    _write(tmp_path, "other.py", "def alpha():\n    return 2\n")
    other_diff = "--- a/other.py\n+++ b/other.py\n@@ -1,2 +1,2 @@\n def alpha():\n-    return 1\n+    return 2\n"
    _fallback = target_context.supplied_target_context(tmp_path, [(_target("other.py"), other_diff)], {"other.py"})
    assert (any("def new_name" in body for _, body in _by_ctx(_ren, "enclosing_definition")),
            bool(_fallback)) == (True, True)
    other_src = "def unrelated() -> int:\n    return 1\n"
    target_src = "def first() -> int:\n    return 1\n\ndef second() -> int:\n    return 2\n"
    _write(tmp_path, "a_other.py", other_src)
    _write(tmp_path, "z_target.py", target_src)
    multi_diff = ("diff --git a/a_other.py b/a_other.py\n--- a/a_other.py\n+++ b/a_other.py\n"
                  "@@ -1,2 +1,2 @@\n def unrelated() -> int:\n-    return 0\n+    return 1\n"
                  "diff --git a/z_target.py b/z_target.py\n--- a/z_target.py\n+++ b/z_target.py\n"
                  "@@ -4,2 +4,2 @@\n def second() -> int:\n-    return 0\n+    return 2\n")
    blobs = {("old", "a_other.py"): "def unrelated() -> int:\n    return 0\n", ("new", "a_other.py"): other_src,
             ("old", "z_target.py"): "def first() -> int:\n    return 1\n\ndef second() -> int:\n    return 0\n",
             ("new", "z_target.py"): target_src}
    scoped = target_context.supplied_target_context(
        tmp_path, [(_target("z_target.py"), multi_diff)], {"a_other.py", "z_target.py"}, read_side=_read(blobs))
    assert (all("def first" not in body for _, body in _by_ctx(scoped, "enclosing_definition")),
            any("def second" in body for _, body in _by_ctx(scoped, "enclosing_definition")),
            all(m.get("path") == "z_target.py" for m, _ in _by_ctx(scoped, "old_definition"))) == (True, True, True)
def test_hard_denied_tests_go_rust_containers_and_js_call_tests(tmp_path: Path) -> None:
    auth_src = "def verify_session(tok: str) -> bool:\n    return bool(tok)\n"
    auth_test = "def test_verify_session() -> None:\n    assert verify_session('ok')\n"
    auth_caller = "def check_req(tok: str) -> bool:\n    return verify_session(tok)\n"
    _write(tmp_path, "auth.py", auth_src)
    _write(tmp_path, "tests/test_auth.py", auth_test)
    _write(tmp_path, "auth/gate.py", auth_caller)
    auth_diff = "--- a/auth.py\n+++ b/auth.py\n@@ -2,1 +2,1 @@\n-    return False\n+    return bool(tok)\n"
    auth_blocks = target_context.supplied_target_context(tmp_path, [(_target("auth.py"), auth_diff)], {"auth.py"},
        find_files=lambda syms, _timeout: ["auth/gate.py"] if "verify_session" in syms else [])
    assert (any(body == "tests/test_auth.py" for _, body in _by_ctx(auth_blocks, "matching_test_path")),
            any("test_verify_session" in body for _, body in _by_ctx(auth_blocks, "matching_test_snippet")),
            any(meta["path"] == "auth/gate.py" for meta, _ in _by_ctx(auth_blocks, "direct_caller"))) == (
        True, True, True)
    go_src = "package p\ntype Service[T any] struct {\n\tx T\n}\nfunc (s *Service[T]) Run() int {\n\treturn 2\n}\n"
    _write(tmp_path, "svc.go", go_src)
    go_diff = "--- a/svc.go\n+++ b/svc.go\n@@ -6,1 +6,1 @@\n-\treturn 1\n+\treturn 2\n"
    gc = [body for _, body in _by_ctx(target_context.supplied_target_context(
        tmp_path, [(_target("svc.go"), go_diff)], {"svc.go"}), "enclosing_container")]
    assert (len(gc), "type Service[T any] struct" in gc[0]) == (1, True)
    rs_src = ("mod inner {\n    pub struct S { x: i32 }\n    #[allow(dead_code)]\n"
              "    impl S {\n        pub fn run(&self) -> i32 {\n            self.x + 1\n        }\n    }\n}\n")
    _write(tmp_path, "lib.rs", rs_src)
    rs_diff = "--- a/lib.rs\n+++ b/lib.rs\n@@ -6,1 +6,1 @@\n-            self.x\n+            self.x + 1\n"
    rc = [body for _, body in _by_ctx(target_context.supplied_target_context(
        tmp_path, [(_target("lib.rs"), rs_diff)], {"lib.rs"}), "enclosing_container")]
    assert (len(rc), "impl S {" in rc[0], "mod inner" in rc[0]) == (1, True, False)
    ts_src = "export function computeTotal(n: number): number {\n  return n + 1;\n}\n"
    ts_pad = "\n".join(f"// header line {i}" for i in range(1, 50))
    ts_test = (f"import {{ computeTotal }} from './billing';\n{ts_pad}\n"
               "describe('billing', () => {\n  it('other', () => { expect(1).toBe(1); });\n"
               "  it.only('computeTotal handles tax', () => {\n    expect(computeTotal(10)).toBe(11);\n  });\n});\n")
    _write(tmp_path, "billing.ts", ts_src)
    _write(tmp_path, "billing.test.ts", ts_test)
    ts_diff = "--- a/billing.ts\n+++ b/billing.ts\n@@ -2,1 +2,1 @@\n-  return n;\n+  return n + 1;\n"
    tb = target_context.supplied_target_context(tmp_path, [(_target("billing.ts"), ts_diff)], {"billing.ts"})
    ts = [body for _, body in _by_ctx(tb, "matching_test_snippet")]
    assert (len(ts), "computeTotal handles tax" in ts[0], "// header line 1" in ts[0]) == (1, True, False)
def test_rename_old_path_and_test_fallback_selection(tmp_path: Path) -> None:
    old_src = "def renamed_fn() -> int:\n    return 1\n"
    new_src = "def renamed_fn() -> int:\n    return 2\n"
    test_src = ("class Suite:\n    def helper(self) -> None:\n        pass\n\n"
                "    def test_renamed_fn_case(self) -> None:\n        assert True\n")
    _write(tmp_path, "new_mod.py", new_src)
    _write(tmp_path, "tests/test_new_mod.py", test_src)
    diff = ("diff --git a/old_mod.py b/new_mod.py\nrename from old_mod.py\nrename to new_mod.py\n"
            "--- a/old_mod.py\n+++ b/new_mod.py\n@@ -1,2 +1,2 @@\n def renamed_fn() -> int:\n"
            "-    return 1\n+    return 2\n")
    assert diff_old_paths(diff) == {"old_mod.py"}
    blobs = {("old", "old_mod.py"): old_src, ("new", "new_mod.py"): new_src,
             ("new", "tests/test_new_mod.py"): test_src}
    blocks = target_context.supplied_target_context(
        tmp_path, [(_target("new_mod.py"), diff)], {"new_mod.py"}, read_side=_read(blobs))
    assert _by_ctx(blocks, "old_definition")[0][0]["path"] == "old_mod.py"
    assert "test_renamed_fn_case" in _by_ctx(blocks, "matching_test_snippet")[0][1]
    _write(tmp_path, "other.py", "def alpha() -> int:\n    return 9\n")
    _write(tmp_path, "tests/test_other.py", test_src)
    other_diff = ("--- a/other.py\n+++ b/other.py\n@@ -1,2 +1,2 @@\n def alpha() -> int:\n"
                  "-    return 1\n+    return 9\n")
    other_blocks = target_context.supplied_target_context(tmp_path, [(_target("other.py"), other_diff)], {"other.py"})
    assert _by_ctx(other_blocks, "matching_test_snippet")[0][1].startswith("    def test_renamed_fn_case")
def test_deletion_anchor_selects_def_after_deleted_decorator_at_line_gt_1(tmp_path: Path) -> None:
    old_src = "x = 1\n@dec1\n# note\n@dec2\ndef secret_view() -> int:\n    return 1\n"
    new_src = "x = 1\n# note\n@dec2\ndef secret_view() -> int:\n    return 1\n"
    caller_src = "def entry() -> int:\n    return secret_view()\n"
    test_src = ("def test_unrelated() -> None:\n    pass\n"
                "def test_secret_view() -> None:\n    assert secret_view() == 1\n")
    _write(tmp_path, "views.py", new_src)
    _write(tmp_path, "entry.py", caller_src)
    _write(tmp_path, "tests/test_views.py", test_src)
    blobs = {("old", "views.py"): old_src, ("new", "views.py"): new_src, ("new", "entry.py"): caller_src,
             ("new", "tests/test_views.py"): test_src}
    for diff in (
        "diff --git a/views.py b/views.py\n--- a/views.py\n+++ b/views.py\n@@ -1,6 +1,5 @@\n x = 1\n"
        "-@dec1\n # note\n @dec2\n def secret_view() -> int:\n     return 1\n",
        "diff --git a/views.py b/views.py\n--- a/views.py\n+++ b/views.py\n@@ -2,1 +1,0 @@\n-@dec1\n",
    ):
        blocks = _anchor_blocks(tmp_path, "views.py", diff, blobs, find_files=lambda _words, _timeout: ["entry.py"])
        assert any("@dec2\ndef secret_view" in body for _, body in _by_ctx(blocks, "enclosing_definition"))
        assert any("@dec1" in body and "def secret_view" in body for _, body in _by_ctx(blocks, "old_definition"))
        assert any(meta["path"] == "entry.py" for meta, _ in _by_ctx(blocks, "direct_caller"))
        assert "test_secret_view" in _by_ctx(blocks, "matching_test_snippet")[0][1]
def test_truncated_large_def_windows_around_hunk_and_dedups_across_hunk_parts(tmp_path: Path) -> None:
    pad = "\n".join(f"    line_{i} = '{'z' * 80}'" for i in range(1, 220))
    old_big = f"import os\n\ndef massive() -> int:\n{pad}\n    return 1\n"
    new_big = f"import os\n\ndef massive() -> int:\n{pad}\n    return 2\n"
    _write(tmp_path, "big.py", new_big)
    test_big = "def test_massive() -> None:\n    assert True\n"
    _write(tmp_path, "tests/test_big.py", test_big)
    deep_line = 223
    deep_diff = f"--- a/big.py\n+++ b/big.py\n@@ -{deep_line},1 +{deep_line},1 @@\n-    return 1\n+    return 2\n"
    blobs = {("old", "big.py"): old_big, ("new", "big.py"): new_big, ("new", "tests/test_big.py"): test_big}
    blocks = _anchor_blocks(tmp_path, "big.py", deep_diff, blobs)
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
    p1 = HunkTarget(target_id="part:000001", file="big.py", kind="hunk", hunk_index=0,
                    old_start=4, old_count=1, new_start=4, new_count=1, source_options=[])
    p2 = HunkTarget(target_id="part:000002", file="big.py", kind="hunk", hunk_index=1,
                    old_start=deep_line, old_count=1, new_start=deep_line, new_count=1, source_options=[])
    d1 = "--- a/big.py\n+++ b/big.py\n@@ -4,1 +4,1 @@\n-    line_1 = 'old'\n+    line_1 = 'new'\n"
    part_blocks = target_context.supplied_target_context(
        tmp_path, [(p1, d1), (p2, deep_diff)], {"big.py"}, read_side=_read(blobs))
    assert len(_by_ctx(part_blocks, "imports")) == 1
    assert len(_by_ctx(part_blocks, "matching_test_path")) == 1
    long_sig = f"def long_sig(arg: str = '{'a' * 14000}') -> int:\n    x = 1\n    return 2\n"
    _write(tmp_path, "longsig.py", long_sig)
    sig_diff = "--- a/longsig.py\n+++ b/longsig.py\n@@ -2,2 +2,2 @@\n     x = 1\n-    return 1\n+    return 2\n"
    sig_blocks = target_context.supplied_target_context(tmp_path, [(_target("longsig.py"), sig_diff)], {"longsig.py"})
    assert any("return 2" in body for _, body in _by_ctx(sig_blocks, "enclosing_definition"))
def test_multi_hunk_large_def_emits_windows_for_all_hunks_and_special_char_caller_path(tmp_path: Path) -> None:
    pad = "\n".join(f"    line_{i} = '{'z' * 80}'" for i in range(1, 220))
    old_src = f"def massive_multi() -> int:\n    early = 1\n{pad}\n    return 10\n"
    new_src = f"def massive_multi() -> int:\n    early = 2\n{pad}\n    return 20\n"
    _write(tmp_path, "multi.py", new_src)
    multi_diff = ("--- a/multi.py\n+++ b/multi.py\n"
                  "@@ -2,1 +2,1 @@\n-    early = 1\n+    early = 2\n"
                  "@@ -222,1 +222,1 @@\n-    return 10\n+    return 20\n")
    blobs = {("old", "multi.py"): old_src, ("new", "multi.py"): new_src}
    blocks = _anchor_blocks(tmp_path, "multi.py", multi_diff, blobs)
    new_bodies = "\n".join(body for _, body in _by_ctx(blocks, "enclosing_definition"))
    old_bodies = "\n".join(body for _, body in _by_ctx(blocks, "old_definition"))
    assert "early = 2" in new_bodies
    assert "return 20" in new_bodies
    assert "early = 1" in old_bodies
    assert "return 10" in old_bodies
    caller_rel = "pages/[id].tsx"
    _write(tmp_path, caller_rel, "export function Page() { return computeTotal(42); }\n")
    _write(tmp_path, "calc.ts", "export function computeTotal(n: number) { return n + 2; }\n")
    ts_diff = ("--- a/calc.ts\n+++ b/calc.ts\n@@ -1,1 +1,1 @@\n"
               "-export function computeTotal(n: number) { return n + 1; }\n"
               "+export function computeTotal(n: number) { return n + 2; }\n")
    caller_blocks = target_context.supplied_target_context(
        tmp_path, [(_target("calc.ts"), ts_diff)], {"calc.ts"},
        find_files=lambda syms, _timeout: [caller_rel] if "computeTotal" in syms else [])
    callers = _by_ctx(caller_blocks, "direct_caller")
    assert len(callers) == 1
    assert callers[0][0]["path"] == caller_rel
    assert "computeTotal(42)" in callers[0][1]
