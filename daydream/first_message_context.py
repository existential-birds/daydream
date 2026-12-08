"""Bounded captured context the host hands committed-review work in its first message.

Challenge dispatches and System 1's pre-challenge triage receive each claim's cited diff and enclosing
captured source, so both see the same bytes. Discovery and follow-up work receive, beside each supplied
target, the enclosing definition of each changed hunk, the file's import block and the path of its
conventionally named test file. Every excerpt is untrusted repository content read from the captured
head tree alone (no model or network call), confined to the captured root and bounded per item and
per message; a message keeps the longest prefix of its items that fits.
"""

from __future__ import annotations

import codecs
from collections.abc import Collection, Iterable, Mapping, Sequence
from pathlib import Path, PurePosixPath
from typing import Any, cast

from daydream.committed_review_prompts import instruction_json
from daydream.hunk_index import parse_hunks
from daydream.prompt_budget import truncate_utf8_to_budget
from daydream.repository_paths import git_observed_path_is_confined
from daydream.tree_sitter_index import definitions_in_source, import_line_ranges, language_for_path

CLAIM_ENCLOSING_RADIUS_LINES = 30
CLAIM_ENCLOSING_MAX_BYTES = 4096
CLAIM_DIFF_EXCERPT_MAX_BYTES = 6144
# Pre-inlined bytes one challenge's first message may carry; later claims beyond it use review_source.
PREINLINED_CHALLENGE_MAX_BYTES = 32 * 1024
# Head-tree context bytes beside one supplied target, and beside all of one message's targets.
SUPPLIED_TARGET_CONTEXT_MAX_BYTES = 8 * 1024
SUPPLIED_CONTEXT_MESSAGE_MAX_BYTES = 32 * 1024
# Bounded JSON-escaped UTF-8 preview of captured author context in the first message.
HISTORICAL_PREVIEW_MAX_BYTES = 4096
HISTORICAL_PREVIEW_TITLE_MAX_BYTES = 512
HISTORICAL_PREVIEW_FIELD_MAX_BYTES = 2048
HISTORICAL_PREVIEW_FIELDS: tuple[str, ...] = ("title", "context", "body")

type Block = tuple[dict[str, Any], str]


def _truncate_instruction_json_text(text: str, max_bytes: int) -> tuple[str, bool, int]:
    """Longest code-point prefix of *text* whose ``instruction_json`` encoding fits *max_bytes*."""
    if len(text) <= max_bytes - 2:
        full_used = len(instruction_json(text).encode("utf-8"))
        if full_used <= max_bytes:
            return text, False, full_used
    low, high, used = 0, min(len(text), max(0, max_bytes - 2)), 2
    while low < high:
        mid = (low + high + 1) // 2
        candidate = len(instruction_json(text[:mid]).encode("utf-8"))
        if candidate <= max_bytes:
            low, used = mid, candidate
        else:
            high = mid - 1
    return text[:low], True, used


def historical_context_preview(
    historical_fields: Mapping[str, bytes],
) -> dict[str, dict[str, Any]] | None:
    """Build a bounded untrusted JSON preview of captured PR ``title``/``context``/``body``.

    Bounds are measured on ``instruction_json``-escaped UTF-8 bytes so adversarial control-character
    or quote-dense payloads never inflate a first message. Full bytes remain on ``review_source``.
    """
    preview: dict[str, dict[str, Any]] = {}
    remaining = HISTORICAL_PREVIEW_MAX_BYTES
    for name in HISTORICAL_PREVIEW_FIELDS:
        raw = historical_fields.get(name)
        if not raw or remaining <= 2:
            continue
        cap = HISTORICAL_PREVIEW_TITLE_MAX_BYTES if name == "title" else HISTORICAL_PREVIEW_FIELD_MAX_BYTES
        text = raw.decode("utf-8", errors="replace")
        excerpt, truncated, used = _truncate_instruction_json_text(text, min(cap, remaining))
        remaining -= used
        preview[name] = {
            "text": excerpt,
            "preview_bytes": len(excerpt.encode("utf-8")),
            "total_bytes": len(raw),
            "truncated": truncated,
        }
    return preview or None


def _confined_file(repo: Path, rel_path: str) -> Path | None:
    """The regular file at a confined captured path, never through a symlink."""
    if not git_observed_path_is_confined(repo, rel_path):
        return None
    full = repo / rel_path
    try:
        return None if full.is_symlink() or not full.is_file() else full
    except OSError:
        return None


def read_confined_utf8(repo: Path, rel_path: str, *, max_bytes: int | None = None) -> str | None:
    """Read a confined regular UTF-8 file (optionally prefix-bounded); reject symlinks, escapes, and binaries."""
    full = _confined_file(repo, rel_path)
    if full is None:
        return None
    try:
        with full.open("rb") as handle:
            raw = handle.read() if max_bytes is None else handle.read(max_bytes + 1)
    except OSError:
        return None
    if b"\x00" in raw:
        return None
    truncated = max_bytes is not None and len(raw) > max_bytes
    chunk = raw[:max_bytes] if truncated else raw
    try:
        return codecs.getincrementaldecoder("utf-8")("strict").decode(chunk, final=not truncated)
    except UnicodeDecodeError:
        return None


def extract_claim_enclosing_source(
    repo: Path,
    file_path: str,
    line: int | None,
    *,
    radius: int = CLAIM_ENCLOSING_RADIUS_LINES,
    max_bytes: int = CLAIM_ENCLOSING_MAX_BYTES,
) -> str:
    """Read bounded line-numbered enclosing source around *line* from a confined captured file."""
    text = read_confined_utf8(repo, file_path)
    if not text:
        return ""
    lines = text.splitlines()
    if not lines:
        return ""
    if line is None or line < 1:
        start, end = 1, min(len(lines), 2 * radius + 1)
    else:
        center = min(line, len(lines))
        start = max(1, center - radius)
        end = min(len(lines), center + radius)
    excerpt = "\n".join(f"L{lineno}: {lines[lineno - 1]}" for lineno in range(start, end + 1))
    return truncate_utf8_to_budget(excerpt, max_bytes)


def claim_context(repo: Path, payload: Mapping[str, Any], diff_by_file: Mapping[str, str]) -> tuple[str, str]:
    """The bounded cited diff of a claim's file and the enclosing source at its line."""
    file_path = str(payload["file"])
    line = payload.get("line")
    cited_diff = truncate_utf8_to_budget(diff_by_file.get(file_path, ""), CLAIM_DIFF_EXCERPT_MAX_BYTES)
    return cited_diff, extract_claim_enclosing_source(repo, file_path, line if isinstance(line, int) else None)


def budget_prefix(blocks: Iterable[Block], max_bytes: int) -> list[Block]:
    """The longest prefix of ``(meta, body)`` blocks whose bodies fit *max_bytes* of UTF-8; stops consuming there."""
    kept: list[Block] = []
    remaining = max_bytes
    for meta, body in blocks:
        remaining -= len(body.encode("utf-8"))
        if remaining < 0:
            break
        kept.append((meta, body))
    return kept


def preinlined_claim_blocks(
    repo: Path,
    claims: Sequence[Mapping[str, Any]],
    diff_by_file: Mapping[str, str],
) -> list[Block]:
    """``(claim identity, body)`` blocks in claim order, stopping at the first that would exceed the message budget."""
    def blocks() -> Iterable[Block]:
        for claim in claims:
            cited_diff, enclosing = claim_context(repo, claim["payload"], diff_by_file)
            if cited_diff or enclosing:
                yield {"uid": claim["uid"], "revision": claim["revision"]}, f"{cited_diff}\n{enclosing}"

    return budget_prefix(blocks(), PREINLINED_CHALLENGE_MAX_BYTES)


def conventional_test_paths(file_path: str) -> tuple[str, ...]:
    """Generate conventional test-file counterpart paths for a changed source file."""
    posix = PurePosixPath(file_path)
    suffix = posix.suffix.lower()
    stem = posix.stem
    parent = "" if str(posix.parent) == "." else str(posix.parent)
    candidates: list[str] = []

    def _join(base: str, name: str) -> str:
        return f"{base}/{name}" if base else name

    if suffix == ".py" and not stem.startswith("test_") and not stem.endswith("_test"):
        candidates.extend((
            f"tests/test_{stem}.py",
            _join(parent, f"test_{stem}.py"),
            _join(parent, f"tests/test_{stem}.py"),
        ))
        if parent and "/" in parent:
            sub = parent.split("/", 1)[1]
            candidates.append(f"tests/{sub}/test_{stem}.py")
    elif suffix in (".ts", ".tsx", ".js", ".jsx") and not stem.endswith((".test", ".spec")):
        candidates.extend((
            _join(parent, f"{stem}.test{suffix}"),
            _join(parent, f"{stem}.spec{suffix}"),
            _join(parent, f"__tests__/{stem}.test{suffix}"),
        ))
    elif suffix == ".go" and not stem.endswith("_test"):
        candidates.append(_join(parent, f"{stem}_test.go"))
    elif suffix == ".rs" and not stem.endswith("_test"):
        candidates.extend((f"tests/{stem}_test.rs", f"tests/{stem}.rs"))
    return tuple(dict.fromkeys(candidates))


def _changed_spans(path: str, diff: str) -> list[tuple[int, int]]:
    """Per hunk of *diff*, the head-side lines it adds, or its whole head-side range when it only removes."""
    parsed = parse_hunks(diff).get(path)
    if parsed is None:
        return []
    added: dict[int, list[int]] = {}
    for line, (hunk, _) in parsed["added_text"].items():
        added.setdefault(hunk, []).append(line)
    spans = []
    for index, hunk in enumerate(parsed["hunks"]):
        lines = added.get(index)
        spans.append((min(lines), max(lines)) if lines else (hunk["new_start"], hunk["new_end"]))
    return spans


def _target_blocks(repo: Path, target: Mapping[str, Any], diff: str, changed_files: Collection[str]) -> list[Block]:
    """Every context block of one target in order: enclosing definitions, import blocks, matching test path."""
    target_id, path = target["target_id"], target["file"]
    if language_for_path(path) is None:
        return []
    text = read_confined_utf8(repo, path)
    if text is None:
        return []
    source, lines = text.encode("utf-8"), text.split("\n")

    def excerpt(kind: str, start: int, end: int) -> Block:
        # A supporting selector of this path, side and range cites exactly these captured lines.
        return ({"target_id": target_id, "context": kind, "path": path, "side": "new",
                 "source_range": {"start": start, "end": end}}, "\n".join(lines[start - 1:end]))

    blocks: list[Block] = []
    definitions = [(cast(int, d["line"]), cast(int, d["end_line"])) for d in definitions_in_source(path, source)]
    # A continuation repeats its hunk's header over a later chunk, so its lines do not count from that header.
    spans = [] if target["kind"] == "continuation" else _changed_spans(path, diff)
    innermost: dict[tuple[int, int], None] = {}  # One block per definition, however many hunks it holds.
    for low, high in spans:
        enclosing = [(start, end) for start, end in definitions if start <= low and high <= end]
        if enclosing:
            # The innermost definition: a method, not its class.
            innermost[min(enclosing, key=lambda span: span[1] - span[0])] = None
    blocks.extend(excerpt("enclosing_definition", start, end) for start, end in innermost)
    # Adjacent import statements, or ones only blank lines separate, form one block.
    merged: list[list[int]] = []
    for start, end in import_line_ranges(path, source):
        if merged and all(not line.strip() for line in lines[merged[-1][1]:start - 1]):
            merged[-1][1] = end
        else:
            merged.append([start, end])
    blocks.extend(excerpt("imports", start, end) for start, end in merged)
    test = next((candidate for candidate in conventional_test_paths(path)
                 if candidate not in changed_files and _confined_file(repo, candidate) is not None), None)
    if test is not None:
        blocks.append(({"target_id": target_id, "context": "matching_test_path"}, test))
    return blocks


def supplied_target_context(
    repo: Path,
    targets: Sequence[tuple[Mapping[str, Any], str]],
    changed_files: Collection[str],
) -> list[Block]:
    """Bounded head-tree context for ``(assignment, diff)`` targets, in target order.

    A file in *changed_files*, the review's changed files, is never listed as a matching test. Bounds and
    deduplication follow docs/runtime.md's supplied-target contract; target bytes are never budgeted.
    """
    def blocks() -> Iterable[Block]:
        held: set[tuple[str, str, str]] = set()  # (file, context kind, source range) of kept blocks
        for target, diff in targets:
            path = target["file"]
            fresh = [(meta, body) for meta, body in _target_blocks(repo, target, diff, changed_files)
                     if (path, meta["context"], repr(meta.get("source_range"))) not in held]
            kept = budget_prefix(fresh, SUPPLIED_TARGET_CONTEXT_MAX_BYTES)
            held.update((path, meta["context"], repr(meta.get("source_range"))) for meta, _ in kept)
            yield from kept

    return budget_prefix(blocks(), SUPPLIED_CONTEXT_MESSAGE_MAX_BYTES)
