import hashlib
from typing import TYPE_CHECKING, cast

import pytest
from pydantic import ValidationError

from daydream import review_precompiled as rp
from daydream.committed_review_model import LineRange, Side
from daydream.committed_review_prompts import DispatchPromptOptions, build_dispatch_instructions, instruction_json
from daydream.git.snapshot import capture_source
from daydream.json_utils import canonical_json
from daydream.redaction_filters import HOST_TOKEN_FRAMING_PREFIX
from daydream.review_result import analyzed_subject
from tests.harness.git_helpers import commit, git, init_repo, write_and_stage

if TYPE_CHECKING:
    from pathlib import Path
MAXB, MAXD, MAXT = (rp.PRECOMPILED_CONTEXT_MAX_BLOCK_BYTES, rp.PRECOMPILED_CONTEXT_MAX_DIAGNOSTIC_BYTES,
                    rp.PRECOMPILED_CONTEXT_MAX_TOTAL_BYTES)
MAXN = rp.PRECOMPILED_CONTEXT_MAX_BLOCKS
def _block(*, kind: rp.PrecompiledContextKind = "caller", path: str = "src/app.py",
    span: tuple[Side, int, int] = ("new", 1, 1), target_id: str | None = None, label: str = "caller context",
    body: str = "x = 1",) -> rp.PrecompiledContextBlock:
    side, start, end = span
    return rp.PrecompiledContextBlock(kind=kind, path=path, side=side, source_range=LineRange(start=start, end=end),
                                      target_id=target_id, label=label, body=body)
def test_validate_precompiled_blocks_accepts_and_normalizes_valid_inputs() -> None:
    assert (rp.validate_precompiled_blocks(None), rp.validate_precompiled_blocks([]),
            rp.validate_precompiled_blocks(())) == ((), (), ())
    blocks = [_block(kind="caller", path="./src/app.py", target_id="./src/app.py", label="caller\tinfo", body="x = 1"),
        _block(kind="callee", path="src/lib.py", target_id="part:000001", label="part callee", body="y = 2"),
        _block(kind="interface", path="src/api.py", target_id=None, label="api", body="class Api: ..."),
        _block(kind="context", path="src/ctx.py", span=("old", 2, 4), label="old ctx", body="a\nb\nc"),
        _block(kind="diagnostic", path="./src/app.py", target_id="part:123456", label="mypy error",
               body="error:\tmismatch\nline 2")]
    normalized = rp.validate_precompiled_blocks(blocks)
    assert (len(normalized), [(x.path, x.target_id) for x in (normalized[0], normalized[1], normalized[4])]) == (
        5, [("src/app.py", "src/app.py"), ("src/lib.py", "part:000001"), ("src/app.py", "part:123456")])
    exact_max = rp.validate_precompiled_blocks([_block(label=f"b{i}") for i in range(MAXN)])
    assert len(exact_max) == MAXN
    assert rp.PRECOMPILED_CONTEXT_LABEL.endswith(":")
    single = rp.validate_precompiled_block(_block(path="./src/one.py", target_id="part:000007"), index=3)
    assert (single.path, single.target_id) == ("src/one.py", "part:000007")
    assert (rp.file_lines(""), rp.file_lines("a\r\nb\n"), rp.file_lines("a\nb")) == ([], ["a", "b"], ["a", "b"])
@pytest.mark.parametrize("bad_input", ["", "not-a-list", b"", b"bytes", bytearray(b"x"), 42, {"a": 1}, ["not-a-block"]])
def test_validate_precompiled_blocks_rejects_bad_containers_and_elements(bad_input: object) -> None:
    with pytest.raises(ValueError, match="precompiled_context"):
        rp.validate_precompiled_blocks(cast("list[rp.PrecompiledContextBlock]", bad_input))
def test_validate_precompiled_blocks_rejects_bounds_paths_and_control_chars() -> None:
    def rejected(match: str, **changes: object) -> str:
        with pytest.raises(ValueError, match=match) as exc_info:
            rp.validate_precompiled_blocks([_block(**changes)])  # type: ignore[arg-type]
        return str(exc_info.value)
    with pytest.raises(ValidationError, match=r"source_range\.end must be >= source_range\.start"):
        _block(span=("new", 5, 3))
    with pytest.raises(ValidationError):
        _block(body="a" * (MAXB + 1))
    with pytest.raises(ValueError, match=f"exceeds {rp.PRECOMPILED_CONTEXT_MAX_BLOCKS} blocks"):
        rp.validate_precompiled_blocks([_block() for _ in range(MAXN + 1)])
    rejected(f"exceeds {MAXB} UTF-8 bytes", body="\u00e9" * (MAXB // 2 + 1))
    rejected(f"exceeds {MAXD} UTF-8 bytes", kind="diagnostic", body="d" * (MAXD + 1))
    rejected("NUL", body="ok\x00bad")
    with pytest.raises(ValidationError):
        _block(body="bad\ud800surrogate")
    for bad_path in ("../escape.py", "src/../escape.py", "/etc/passwd", "src/a\x1bb.py", "src/$bad.py"):
        assert "\x1b" not in rejected("path", path=bad_path)
    for bad_target in ("../escape.py", "/abs.py", "part:123", "part:1234567", "part:abcdef"):
        rejected("target_id", target_id=bad_target)
    for bad_label in ("   ", "line1\nline2", "line1\rline2", "esc\x1bseq", "bidi\u202etext", "tag\U000e0001text"):
        assert bad_label not in rejected("label", label=bad_label)
    for bad_diag in ("  \t\n ", "esc\x1bdiag", "bidi\u202ediag", "bom\ufeffdiag", "tag\U000e0001diag", "cr\rdiag"):
        assert bad_diag not in rejected("diagnostic", kind="diagnostic", body=bad_diag)
def test_prepare_precompiled_context_fail_closed_against_captured_git_repo(tmp_path: Path) -> None:
    source = tmp_path / "source"
    init_repo(source)
    write_and_stage(source, {"app.py": "def compute(x: int) -> int:\n    return x + 1\n",
                             "caller.py": "from app import compute\n\nresult = compute(1)\n"})
    write_and_stage(source, "blob.bin", b"\x00\x01\x02binary")
    base_sha = commit(source, "base")
    write_and_stage(source, "app.py", "def compute(x: int) -> int:\n    return x * 2\n    # trailing\n")
    (source / "link.py").symlink_to("app.py")
    git(source, "add", "link.py")
    head_sha = commit(source, "feature")
    captured = capture_source(source, tmp_path / "captured", base_sha=base_sha, head_sha=head_sha, local=False)
    (source / "app.py").write_text("tampered\n")
    subject = analyzed_subject("committed", head_sha, base_sha, hashlib.sha256(captured.diff.encode()).hexdigest())
    sl, sb = "SENTINEL_SECRET_LABEL_XYZ", "def compute(x: int) -> int:\n    return x * 2"
    b = _block
    submitted = [b(kind="context", path="./app.py", span=("new", 1, 2), target_id="./app.py", label=sl, body=sb),
        b(kind="context", path="app.py", span=("new", 1, 2), target_id="app.py", label=sl, body=sb),
        b(kind="callee", path="app.py", span=("old", 2, 2), target_id="part:000001", label="old impl",
          body="    return x + 1"),
        b(kind="caller", path="caller.py", span=("new", 1, 3), target_id=None, label="caller",
          body="from app import compute\n\nresult = compute(1)"),
        b(kind="diagnostic", path="app.py", span=("new", 2, 2), target_id="app.py", label="mypy",
          body="Incompatible return behavior"),
        b(kind="context", path="app.py", span=("new", 1, 1), target_id="app.py", label="forged", body="tampered"),
        b(kind="context", path="app.py", span=("new", 2, 2), target_id="app.py", label="old", body="    return x + 1"),
        b(kind="context", path="app.py", span=("new", 1, 99), target_id="app.py", label="oob",
          body="def compute(x: int) -> int:"),
        b(kind="diagnostic", path="app.py", span=("old", 3, 3), target_id="app.py", label="oob diag",
          body="line 3 does not exist on old side"),
        b(kind="caller", path="does_not_exist.py", span=("new", 1, 1), label="missing", body="x"),
        b(kind="caller", path="link.py", span=("new", 1, 1), label="symlink", body="app.py"),
        b(kind="context", path="blob.bin", span=("new", 1, 1), label="bin", body="binary"),
        b(kind="caller", path="caller.py", span=("new", 1, 1), target_id="other.py", label="wrong target",
          body="from app import compute"),
        b(kind="caller", path="../escape.py", span=("new", 1, 1), label="escape", body="x")]
    verified = rp.prepare_precompiled_context(submitted, root=captured.root, subject=subject, captured=captured,
                                              valid_targets={"app.py", "part:000001"})
    assert ([block.label for block in verified.blocks], verified.submitted, verified.dropped) == (
        [sl, "old impl", "caller", "mypy"], len(submitted), 9)
    expected_sha = hashlib.sha256(
        canonical_json([x.model_dump(mode="json") for x in verified.blocks]).encode("utf-8")).hexdigest()
    assert (verified.sha256, verified.total_bytes) == (expected_sha,
                                                     sum(len(x.body.encode("utf-8")) for x in verified.blocks))
    descriptor = verified.descriptor
    assert descriptor == {"submitted": len(submitted), "admitted": 4, "dropped": 9, "bytes": verified.total_bytes,
                          "sha256": expected_sha}
    empty = rp.prepare_precompiled_context((), root=captured.root, subject=subject, captured=captured,
                                           valid_targets={"app.py"})
    assert (empty.blocks, empty.submitted, empty.dropped, empty.total_bytes,
            empty.sha256 == hashlib.sha256(b"[]").hexdigest()) == ((), 0, 0, 0, True)
    repo = tmp_path / "blank_repo"
    init_repo(repo)
    write_and_stage(repo, {"src/blank.py": "def f():\n    return 1\n\nx = 2\n"})
    base = commit(repo, "base")
    write_and_stage(repo, {"src/blank.py": "def f():\n    return 2\n\nx = 2\n"})
    head = commit(repo, "head")
    captured = capture_source(repo, tmp_path / "blank_cap", base_sha=base, head_sha=head, local=False, exclude=[])
    subject = analyzed_subject("committed", head, base, hashlib.sha256(captured.diff.encode()).hexdigest())
    blank_blocks = [
        _block(kind="callee", path="src/blank.py", span=("new", 1, 3), label="joined", body="def f():\n    return 2\n"),
        _block(kind="callee", path="src/blank.py", span=("new", 1, 3), label="lf", body="def f():\n    return 2\n\n")]
    blank_res = rp.prepare_precompiled_context(blank_blocks, root=captured.root, subject=subject, captured=captured,
                                               valid_targets={"src/blank.py"})
    over_blocks = [_block(kind="callee", path="src/blank.py", span=("new", 1, 1), label=f"b{i}", body="def f():")
                   for i in range(rp.PRECOMPILED_CONTEXT_MAX_BLOCKS + 3)]
    over_res = rp.prepare_precompiled_context(over_blocks, root=captured.root, subject=subject, captured=captured,
                                              valid_targets={"src/blank.py"})
    assert (len(blank_res.blocks), blank_res.dropped, len(over_res.blocks), over_res.dropped) == (
        2, 0, rp.PRECOMPILED_CONTEXT_MAX_BLOCKS, 3)
def test_render_precompiled_blocks_scoping_dedup_and_strict_byte_budget() -> None:
    assert rp.render_precompiled_blocks(None, ["a.py"]) == []
    unscoped = _block(kind="interface", path="api.py", span=("new", 1, 2), target_id=None, label="shared iface",
                      body="class Api:\n    pass")
    matching_src = _block(kind="caller", path="a.py", span=("new", 10, 12), target_id="a.py",
                          label="already supplied span", body="a\nb\nc")
    matching_diag = _block(kind="diagnostic", path="a.py", span=("new", 10, 12), target_id="a.py", label="lint hint",
                           body="unused variable")
    other_target = _block(kind="callee", path="b.py", span=("new", 1, 1), target_id="b.py", label="other",
                          body="other()")
    blocks = (unscoped, matching_src, matching_diag, other_target)
    verified = rp.VerifiedPrecompiledContext(blocks=blocks, submitted=len(blocks), dropped=0,
                                             total_bytes=sum(len(x.body.encode("utf-8")) for x in blocks),
                                             sha256="0" * 64)
    supplied = {("a.py", "new", 10, 12)}
    rendered = rp.render_precompiled_blocks(verified, ["a.py"], already_supplied=supplied, max_bytes=MAXT)
    assert rendered == [({"kind": "interface", "label": "shared iface", "path": "api.py", "side": "new",
          "source_range": {"start": 1, "end": 2}}, unscoped.body),
        ({"kind": "diagnostic", "label": "lint hint", "path": "a.py", "side": "new",
          "source_range": {"start": 10, "end": 12}, "target_id": "a.py"}, matching_diag.body)]
    first_size = len(instruction_json(rendered[0][0]).encode("utf-8")) + len(rendered[0][1].encode("utf-8"))
    second_size = len(instruction_json(rendered[1][0]).encode("utf-8")) + len(rendered[1][1].encode("utf-8"))
    tiny = _block(kind="context", path="c.py", span=("new", 1, 1), target_id=None, label="t", body="z")
    with_trailing = rp.VerifiedPrecompiledContext(blocks=(*blocks, tiny), submitted=len(blocks) + 1, dropped=0,
                                                  total_bytes=verified.total_bytes + 1, sha256="0" * 64)
    r = rp.render_precompiled_blocks
    assert (r(verified, ["a.py"], already_supplied=supplied, max_bytes=first_size - 1),
            r(verified, ["a.py"], already_supplied=supplied, max_bytes=first_size),
            r(with_trailing, ["a.py"], already_supplied=supplied, max_bytes=first_size + second_size - 1),
            r(verified, ["a.py"], already_supplied=supplied, max_bytes=first_size + second_size),
            r(verified, ["a.py"], max_bytes=0)) == ([], [rendered[0]], [rendered[0]], rendered, [])
    dup_a = _block(kind="callee", path="shared.py", span=("new", 1, 2), target_id="a.py", label="from a", body="x\ny")
    dup_b = _block(kind="callee", path="shared.py", span=("new", 1, 2), target_id="b.py", label="from b", body="x\ny")
    dup_verified = rp.VerifiedPrecompiledContext(blocks=(dup_a, dup_b), submitted=2, dropped=0, total_bytes=6,
                                                 sha256="0" * 64)
    assert len(rp.render_precompiled_blocks(dup_verified, ["a.py", "b.py"])) == 1


def test_build_dispatch_instructions_static_prefix_for_precompiled_and_one_shot() -> None:
    """Precompiled and one-shot flags emit static standing paragraphs before Review strategy and host token."""
    base_opts = DispatchPromptOptions(
        supplied=True, incremental_admission=False, focused_cross=False, advisory_hints=False,
    )
    base_text = build_dispatch_instructions("discovery", "Check correctness.", "a" * 32, base_opts)
    assert "Precompiled repository context:" not in base_text
    assert "One-shot dispatch:" not in base_text

    enabled_opts = DispatchPromptOptions(
        supplied=True,
        incremental_admission=False,
        focused_cross=False,
        advisory_hints=False,
        precompiled_context=True,
        one_shot=True,
    )
    for kind in ("discovery", "challenge"):
        first = build_dispatch_instructions(kind, "Check correctness.", "1" * 32, enabled_opts)
        second = build_dispatch_instructions(kind, "Check correctness.", "2" * 32, enabled_opts)
        prefix_first, sep, tail_first = first.partition(HOST_TOKEN_FRAMING_PREFIX)
        prefix_second, _, _ = second.partition(HOST_TOKEN_FRAMING_PREFIX)
        assert sep == HOST_TOKEN_FRAMING_PREFIX
        assert prefix_first == prefix_second
        assert tail_first.strip() == "1" * 32

        precompiled_pos = prefix_first.index("Precompiled repository context:")
        oneshot_pos = prefix_first.index("One-shot dispatch:")
        strategy_pos = prefix_first.index("\nReview strategy:\n")
        assert precompiled_pos < oneshot_pos < strategy_pos
        assert "supporting selector" in prefix_first
        assert "need_more_context" in prefix_first

    batch_guidance = (
        "When two or more read-only lookups are already known and independent, "
        "request them in the same generation if your backend supports multiple "
        "calls. For example, read a known interface and its known caller together. "
        "Wait for a result before choosing a dependent path, range, search or "
        "continuation cursor. Inspect every returned result before relying on it. "
        "Submit structured_output alone."
    )
    cross_first = build_dispatch_instructions("cross_assignment", "Check correctness.", "1" * 32, base_opts)
    cross_second = build_dispatch_instructions("cross_assignment", "Check correctness.", "2" * 32, base_opts)
    assert cross_first.count(batch_guidance) == 1
    assert cross_first.partition(HOST_TOKEN_FRAMING_PREFIX)[0] == cross_second.partition(HOST_TOKEN_FRAMING_PREFIX)[0]
    for other_kind in ("discovery", "follow_up", "challenge"):
        assert batch_guidance not in build_dispatch_instructions(other_kind, "Check correctness.", "1" * 32, base_opts)
