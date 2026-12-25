"""Tests for Seam 1: bounded precompiled context validation, frozen verification, rendering and prompt stability."""

from __future__ import annotations

import hashlib
import json
from typing import TYPE_CHECKING, cast

import pytest
from pydantic import ValidationError

from daydream.committed_review_model import LineRange, Side
from daydream.committed_review_prompts import DispatchPromptOptions, build_dispatch_instructions, instruction_json
from daydream.git.snapshot import capture_source
from daydream.json_utils import canonical_json
from daydream.redaction_filters import HOST_TOKEN_FRAMING_PREFIX
from daydream.review_precompiled import (
    PRECOMPILED_CONTEXT_LABEL,
    PRECOMPILED_CONTEXT_MAX_BLOCK_BYTES,
    PRECOMPILED_CONTEXT_MAX_BLOCKS,
    PRECOMPILED_CONTEXT_MAX_DIAGNOSTIC_BYTES,
    PRECOMPILED_CONTEXT_MAX_TOTAL_BYTES,
    PrecompiledContextBlock,
    PrecompiledContextKind,
    VerifiedPrecompiledContext,
    file_lines,
    prepare_precompiled_context,
    render_precompiled_blocks,
    validate_precompiled_block,
    validate_precompiled_blocks,
)
from daydream.review_result import analyzed_subject
from tests.harness.git_helpers import commit, git, init_repo, write_and_stage

if TYPE_CHECKING:
    from pathlib import Path


def _block(
    *,
    kind: PrecompiledContextKind = "caller",
    path: str = "src/app.py",
    span: tuple[Side, int, int] = ("new", 1, 1),
    target_id: str | None = None,
    label: str = "caller context",
    body: str = "x = 1",
) -> PrecompiledContextBlock:
    side, start, end = span
    return PrecompiledContextBlock(
        kind=kind,
        path=path,
        side=side,
        source_range=LineRange(start=start, end=end),
        target_id=target_id,
        label=label,
        body=body,
    )


def test_validate_precompiled_blocks_accepts_and_normalizes_valid_inputs() -> None:
    """None/empty return (); valid blocks normalize ./ paths, preserve part ids and allow diagnostic tabs/newlines."""
    assert validate_precompiled_blocks(None) == ()
    assert validate_precompiled_blocks([]) == ()
    assert validate_precompiled_blocks(()) == ()

    blocks = [
        _block(kind="caller", path="./src/app.py", target_id="./src/app.py", label="caller\tinfo", body="x = 1"),
        _block(kind="callee", path="src/lib.py", target_id="part:000001", label="part callee", body="y = 2"),
        _block(kind="interface", path="src/api.py", target_id=None, label="api", body="class Api: ..."),
        _block(kind="context", path="src/ctx.py", span=("old", 2, 4), label="old ctx", body="a\nb\nc"),
        _block(
            kind="diagnostic",
            path="./src/app.py",
            target_id="part:123456",
            label="mypy error",
            body="error:\tmismatch\nline 2",
        ),
    ]
    normalized = validate_precompiled_blocks(blocks)
    assert len(normalized) == 5
    assert (normalized[0].path, normalized[0].target_id) == ("src/app.py", "src/app.py")
    assert (normalized[1].path, normalized[1].target_id) == ("src/lib.py", "part:000001")
    assert (normalized[4].path, normalized[4].target_id) == ("src/app.py", "part:123456")

    exact_max = validate_precompiled_blocks([_block(label=f"b{i}") for i in range(PRECOMPILED_CONTEXT_MAX_BLOCKS)])
    assert len(exact_max) == PRECOMPILED_CONTEXT_MAX_BLOCKS
    assert PRECOMPILED_CONTEXT_LABEL.endswith(":")

    single = validate_precompiled_block(_block(path="./src/one.py", target_id="part:000007"), index=3)
    assert (single.path, single.target_id) == ("src/one.py", "part:000007")
    assert file_lines("") == []
    assert file_lines("a\r\nb\n") == ["a", "b"]
    assert file_lines("a\nb") == ["a", "b"]


@pytest.mark.parametrize(
    "bad_input",
    ["", "not-a-list", b"", b"bytes", bytearray(b"x"), 42, {"a": 1}, ["not-a-block"]],
)
def test_validate_precompiled_blocks_rejects_bad_containers_and_elements(bad_input: object) -> None:
    """Non-sequences, string/byte sequences, and non-block items fail fast with ValueError."""
    with pytest.raises(ValueError, match="precompiled_context"):
        validate_precompiled_blocks(cast("list[PrecompiledContextBlock]", bad_input))


def test_validate_precompiled_blocks_rejects_bounds_paths_and_control_chars() -> None:
    """Overlong counts/bodies, invalid paths/ranges, NUL bytes and refused controls fail without echoing secrets."""
    with pytest.raises(ValidationError, match=r"source_range\.end must be >= source_range\.start"):
        _block(span=("new", 5, 3))

    with pytest.raises(ValidationError):
        _block(body="a" * (PRECOMPILED_CONTEXT_MAX_BLOCK_BYTES + 1))

    with pytest.raises(ValueError, match=f"exceeds {PRECOMPILED_CONTEXT_MAX_BLOCKS} blocks"):
        validate_precompiled_blocks([_block() for _ in range(PRECOMPILED_CONTEXT_MAX_BLOCKS + 1)])

    # Multibyte UTF-8 passes char-length Field check but exceeds the 8 KiB byte limit.
    with pytest.raises(ValueError, match=f"exceeds {PRECOMPILED_CONTEXT_MAX_BLOCK_BYTES} UTF-8 bytes"):
        validate_precompiled_blocks([_block(body="\u00e9" * (PRECOMPILED_CONTEXT_MAX_BLOCK_BYTES // 2 + 1))])

    with pytest.raises(ValueError, match=f"exceeds {PRECOMPILED_CONTEXT_MAX_DIAGNOSTIC_BYTES} UTF-8 bytes"):
        validate_precompiled_blocks(
            [_block(kind="diagnostic", body="d" * (PRECOMPILED_CONTEXT_MAX_DIAGNOSTIC_BYTES + 1))]
        )

    with pytest.raises(ValueError, match="NUL"):
        validate_precompiled_blocks([_block(body="ok\x00bad")])

    with pytest.raises(ValidationError):
        _block(body="bad\ud800surrogate")

    for bad_path in ("../escape.py", "src/../escape.py", "/etc/passwd", "src/a\x1bb.py", "src/$bad.py"):
        with pytest.raises(ValueError, match="path") as exc_info:
            validate_precompiled_blocks([_block(path=bad_path)])
        assert "\x1b" not in str(exc_info.value)

    for bad_target in ("../escape.py", "/abs.py", "part:123", "part:1234567", "part:abcdef"):
        with pytest.raises(ValueError, match="target_id"):
            validate_precompiled_blocks([_block(target_id=bad_target)])

    for bad_label in ("   ", "line1\nline2", "line1\rline2", "esc\x1bseq", "bidi\u202etext", "tag\U000e0001text"):
        with pytest.raises(ValueError, match="label") as exc_info:
            validate_precompiled_blocks([_block(label=bad_label)])
        assert bad_label not in str(exc_info.value)

    for bad_diag in ("  \t\n ", "esc\x1bdiag", "bidi\u202ediag", "bom\ufeffdiag", "tag\U000e0001diag", "cr\rdiag"):
        with pytest.raises(ValueError, match="diagnostic") as exc_info:
            validate_precompiled_blocks([_block(kind="diagnostic", body=bad_diag)])
        assert bad_diag not in str(exc_info.value)


def test_prepare_precompiled_context_fail_closed_against_captured_git_repo(tmp_path: Path) -> None:
    """Real captured repo admits exact old/new slices and valid diagnostics, drops forged/unpinned/symlink blocks."""
    source = tmp_path / "source"
    init_repo(source)
    write_and_stage(
        source,
        {
            "app.py": "def compute(x: int) -> int:\n    return x + 1\n",
            "caller.py": "from app import compute\n\nresult = compute(1)\n",
        },
    )
    write_and_stage(source, "blob.bin", b"\x00\x01\x02binary")
    base_sha = commit(source, "base")

    write_and_stage(source, "app.py", "def compute(x: int) -> int:\n    return x * 2\n    # trailing\n")
    (source / "link.py").symlink_to("app.py")
    git(source, "add", "link.py")
    head_sha = commit(source, "feature")

    captured = capture_source(source, tmp_path / "captured", base_sha=base_sha, head_sha=head_sha, local=False)
    # Mutate live source checkout after capture to prove verification reads frozen blobs only.
    (source / "app.py").write_text("tampered live line\n")

    diff_key = hashlib.sha256(captured.diff.encode("utf-8")).hexdigest()
    subject = analyzed_subject("committed", head_sha, base_sha, diff_key)

    sentinel_label = "SENTINEL_SECRET_LABEL_XYZ"
    sentinel_body = "def compute(x: int) -> int:\n    return x * 2"
    submitted = [
        # Admitted: exact new-side slice with ./ normalization.
        _block(kind="context", path="./app.py", span=("new", 1, 2), target_id="./app.py",
               label=sentinel_label, body=sentinel_body),
        # Duplicate after normalization: collapses without incrementing dropped.
        _block(kind="context", path="app.py", span=("new", 1, 2), target_id="app.py",
               label=sentinel_label, body=sentinel_body),
        # Admitted: exact old-side slice.
        _block(kind="callee", path="app.py", span=("old", 2, 2), target_id="part:000001",
               label="old impl", body="    return x + 1"),
        # Admitted: unscoped caller from unchanged file.
        _block(kind="caller", path="caller.py", span=("new", 1, 3), target_id=None,
               label="caller", body="from app import compute\n\nresult = compute(1)"),
        # Admitted: diagnostic pinned to valid frozen range.
        _block(kind="diagnostic", path="app.py", span=("new", 2, 2), target_id="app.py",
               label="mypy", body="Incompatible return behavior"),
        # Dropped: forged / mismatched lines (matches live tampered file, not frozen blob).
        _block(kind="context", path="app.py", span=("new", 1, 1), target_id="app.py",
               label="forged", body="tampered live line"),
        # Dropped: old-side text claimed on new side.
        _block(kind="context", path="app.py", span=("new", 2, 2), target_id="app.py",
               label="stale", body="    return x + 1"),
        # Dropped: out-of-range lines on source block.
        _block(kind="context", path="app.py", span=("new", 1, 99), target_id="app.py",
               label="oob", body="def compute(x: int) -> int:"),
        # Dropped: out-of-range lines on diagnostic block.
        _block(kind="diagnostic", path="app.py", span=("old", 3, 3), target_id="app.py",
               label="oob diag", body="line 3 does not exist on old side"),
        # Dropped: missing path.
        _block(kind="caller", path="does_not_exist.py", span=("new", 1, 1), label="missing", body="x"),
        # Dropped: symlink path (mode 120000 is not a regular blob).
        _block(kind="caller", path="link.py", span=("new", 1, 1), label="symlink", body="app.py"),
        # Dropped: binary file.
        _block(kind="context", path="blob.bin", span=("new", 1, 1), label="bin", body="binary"),
        # Dropped: unknown target_id outside valid_targets.
        _block(kind="caller", path="caller.py", span=("new", 1, 1), target_id="other.py",
               label="wrong target", body="from app import compute"),
        # Dropped: invalid traversal path passed directly without pre-validation fails closed.
        _block(kind="caller", path="../escape.py", span=("new", 1, 1), label="escape", body="x"),
    ]

    verified = prepare_precompiled_context(
        submitted,
        root=captured.root,
        subject=subject,
        captured=captured,
        valid_targets={"app.py", "part:000001"},
    )
    assert isinstance(verified, VerifiedPrecompiledContext)
    assert [block.label for block in verified.blocks] == [sentinel_label, "old impl", "caller", "mypy"]
    assert verified.submitted == len(submitted)
    assert verified.dropped == 9
    assert verified.total_bytes == sum(len(b.body.encode("utf-8")) for b in verified.blocks)
    expected_sha = hashlib.sha256(
        canonical_json([b.model_dump(mode="json") for b in verified.blocks]).encode("utf-8")
    ).hexdigest()
    assert verified.sha256 == expected_sha

    descriptor = verified.descriptor
    assert descriptor == {
        "submitted": len(submitted),
        "admitted": 4,
        "dropped": 9,
        "bytes": verified.total_bytes,
        "sha256": expected_sha,
    }
    serialized_descriptor = json.dumps(descriptor)
    assert sentinel_label not in serialized_descriptor
    assert sentinel_body not in serialized_descriptor
    assert "Incompatible return behavior" not in serialized_descriptor

    empty = prepare_precompiled_context(
        (),
        root=captured.root,
        subject=subject,
        captured=captured,
        valid_targets={"app.py"},
    )
    assert (empty.blocks, empty.submitted, empty.dropped, empty.total_bytes) == ((), 0, 0, 0)
    assert empty.sha256 == hashlib.sha256(b"[]").hexdigest()
    _assert_blank_trailing_and_max_blocks(tmp_path)


def _assert_blank_trailing_and_max_blocks(tmp_path: Path) -> None:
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
        _block(kind="callee", path="src/blank.py", span=("new", 1, 3), label="lf", body="def f():\n    return 2\n\n"),
    ]
    blank_res = prepare_precompiled_context(
        blank_blocks, root=captured.root, subject=subject, captured=captured, valid_targets={"src/blank.py"})
    assert (len(blank_res.blocks), blank_res.dropped) == (2, 0)
    over_blocks = [_block(kind="callee", path="src/blank.py", span=("new", 1, 1), label=f"b{i}", body="def f():")
                   for i in range(PRECOMPILED_CONTEXT_MAX_BLOCKS + 3)]
    over_res = prepare_precompiled_context(
        over_blocks, root=captured.root, subject=subject, captured=captured, valid_targets={"src/blank.py"})
    assert (len(over_res.blocks), over_res.dropped) == (PRECOMPILED_CONTEXT_MAX_BLOCKS, 3)


def test_render_precompiled_blocks_scoping_dedup_and_strict_byte_budget() -> None:
    """Rendering filters by target_id, deduplicates source spans (never diagnostics), and caps meta + body bytes."""
    assert render_precompiled_blocks(None, ["a.py"]) == []

    unscoped = _block(kind="interface", path="api.py", span=("new", 1, 2), target_id=None,
                      label="shared iface", body="class Api:\n    pass")
    matching_src = _block(kind="caller", path="a.py", span=("new", 10, 12), target_id="a.py",
                          label="already supplied span", body="a\nb\nc")
    matching_diag = _block(kind="diagnostic", path="a.py", span=("new", 10, 12), target_id="a.py",
                           label="lint hint", body="unused variable")
    other_target = _block(kind="callee", path="b.py", span=("new", 1, 1), target_id="b.py",
                          label="other", body="other()")
    blocks = (unscoped, matching_src, matching_diag, other_target)
    verified = VerifiedPrecompiledContext(
        blocks=blocks,
        submitted=len(blocks),
        dropped=0,
        total_bytes=sum(len(b.body.encode("utf-8")) for b in blocks),
        sha256="0" * 64,
    )

    rendered = render_precompiled_blocks(
        verified,
        ["a.py"],
        already_supplied={("a.py", "new", 10, 12)},
        max_bytes=PRECOMPILED_CONTEXT_MAX_TOTAL_BYTES,
    )
    assert len(rendered) == 2
    assert rendered[0] == (
        {"kind": "interface", "label": "shared iface", "path": "api.py", "side": "new",
         "source_range": {"start": 1, "end": 2}},
        unscoped.body,
    )
    assert rendered[1] == (
        {"kind": "diagnostic", "label": "lint hint", "path": "a.py", "side": "new",
         "source_range": {"start": 10, "end": 12}, "target_id": "a.py"},
        matching_diag.body,
    )

    first_size = len(instruction_json(rendered[0][0]).encode("utf-8")) + len(rendered[0][1].encode("utf-8"))
    second_size = len(instruction_json(rendered[1][0]).encode("utf-8")) + len(rendered[1][1].encode("utf-8"))

    # Strict budget across meta + body: 1 byte short of first block returns []; exact first block stops before second.
    assert render_precompiled_blocks(verified, ["a.py"], already_supplied={("a.py", "new", 10, 12)},
                                     max_bytes=first_size - 1) == []
    only_first = render_precompiled_blocks(verified, ["a.py"], already_supplied={("a.py", "new", 10, 12)},
                                           max_bytes=first_size)
    assert only_first == [rendered[0]]

    # 1 byte short of second block keeps only the first (stops prefix even if a tiny trailing block exists).
    tiny = _block(kind="context", path="c.py", span=("new", 1, 1), target_id=None, label="t", body="z")
    with_trailing = VerifiedPrecompiledContext(
        blocks=(*blocks, tiny),
        submitted=len(blocks) + 1,
        dropped=0,
        total_bytes=verified.total_bytes + 1,
        sha256="0" * 64,
    )
    assert render_precompiled_blocks(with_trailing, ["a.py"], already_supplied={("a.py", "new", 10, 12)},
                                     max_bytes=first_size + second_size - 1) == [rendered[0]]
    both = render_precompiled_blocks(verified, ["a.py"], already_supplied={("a.py", "new", 10, 12)},
                                     max_bytes=first_size + second_size)
    assert both == rendered
    assert render_precompiled_blocks(verified, ["a.py"], max_bytes=0) == []

    # Intra-batch deduplication: two target-scoped non-diagnostic blocks sharing one span render only once.
    dup_a = _block(kind="callee", path="shared.py", span=("new", 1, 2), target_id="a.py", label="from a", body="x\ny")
    dup_b = _block(kind="callee", path="shared.py", span=("new", 1, 2), target_id="b.py", label="from b", body="x\ny")
    dup_verified = VerifiedPrecompiledContext(
        blocks=(dup_a, dup_b), submitted=2, dropped=0, total_bytes=6, sha256="0" * 64,
    )
    assert len(render_precompiled_blocks(dup_verified, ["a.py", "b.py"])) == 1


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
        other_text = build_dispatch_instructions(other_kind, "Check correctness.", "1" * 32, base_opts)
        assert batch_guidance not in other_text
        assert other_text.count("work.retained_conclusions is present") == 1
        assert "Early claim admission" not in other_text
    assert cross_first.count("work.retained_conclusions is present") == 1
    assert "Early claim admission" not in cross_first

    inc_opts = DispatchPromptOptions(
        supplied=True, incremental_admission=True, focused_cross=False, advisory_hints=False,
    )
    for inv_kind in ("discovery", "follow_up", "cross_assignment"):
        inc_inv = build_dispatch_instructions(inv_kind, "Check correctness.", "1" * 32, inc_opts)
        assert "Pass targets=[] when admitting" in inc_inv
        assert "Early claim admission (required when you find a defect):" in inc_inv
        assert "Any review_admit that includes claims" in inc_inv
    inc_chal = build_dispatch_instructions("challenge", "Check correctness.", "1" * 32, inc_opts)
    assert "Admit\nverdicts as you reach them" in inc_chal
    assert "Early claim admission" not in inc_chal
