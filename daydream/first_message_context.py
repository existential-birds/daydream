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
from typing import TYPE_CHECKING, cast

from daydream.committed_review_prompts import instruction_json
from daydream.diff_parser import parse_diff
from daydream.prompt_budget import truncate_utf8_to_budget
from daydream.repository_paths import git_observed_path_is_confined
from daydream.tree_sitter_index import definitions_in_source, import_line_ranges, language_for_path

if TYPE_CHECKING:
    from daydream.committed_review_model import ReviewTarget
    from daydream.review_result import JsonObject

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
HISTORICAL_PREVIEW_FIELDS = {"title": 512, "context": 2048, "body": 2048}

type Block = tuple[JsonObject, str]
type Span = tuple[int, int]


def _escaped_prefix(text: str, max_bytes: int) -> tuple[str, int]:
    """Longest code-point prefix of *text* whose ``instruction_json`` encoding fits, and that encoding's size."""
    low, high, used = 0, min(len(text), max(0, max_bytes - 2)), 2
    while low < high:
        mid = (low + high + 1) // 2
        candidate = len(instruction_json(text[:mid]).encode())
        if candidate <= max_bytes:
            low, used = mid, candidate
        else:
            high = mid - 1
    return text[:low], used


def historical_context_preview(historical_fields: Mapping[str, bytes]) -> JsonObject | None:
    """A bounded untrusted JSON preview of captured PR ``title``/``context``/``body``.

    Bounds are measured on ``instruction_json``-escaped UTF-8 bytes so adversarial control-character
    or quote-dense payloads never inflate a first message. Full bytes remain on ``review_source``.
    """
    preview: JsonObject = {}
    remaining = HISTORICAL_PREVIEW_MAX_BYTES
    for name, cap in HISTORICAL_PREVIEW_FIELDS.items():
        raw = historical_fields.get(name)
        if not raw or remaining <= 2:
            continue
        text = raw.decode("utf-8", errors="replace")
        excerpt, used = _escaped_prefix(text, min(cap, remaining))
        remaining -= used
        preview[name] = {"text": excerpt, "preview_bytes": len(excerpt.encode()), "total_bytes": len(raw),
                         "truncated": excerpt != text}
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
    try:
        if full is None:
            return None
        with full.open("rb") as handle:
            raw = handle.read() if max_bytes is None else handle.read(max_bytes + 1)
        truncated = max_bytes is not None and len(raw) > max_bytes
        chunk = raw[:max_bytes] if truncated else raw
        return None if b"\x00" in raw else codecs.getincrementaldecoder("utf-8")().decode(chunk, final=not truncated)
    except (OSError, UnicodeDecodeError):
        return None


def extract_claim_enclosing_source(repo: Path, file_path: str, line: int | None, *,
                                   radius: int = CLAIM_ENCLOSING_RADIUS_LINES,
                                   max_bytes: int = CLAIM_ENCLOSING_MAX_BYTES) -> str:
    """Read bounded line-numbered enclosing source around *line* from a confined captured file."""
    lines = (read_confined_utf8(repo, file_path) or "").splitlines()
    if not lines:
        return ""
    center = radius + 1 if line is None or line < 1 else min(line, len(lines))
    start, end = max(1, center - radius), min(len(lines), center + radius)
    return truncate_utf8_to_budget("\n".join(f"L{n}: {lines[n - 1]}" for n in range(start, end + 1)), max_bytes)


def claim_context(repo: Path, payload: Mapping[str, object], diff_by_file: Mapping[str, str]) -> tuple[str, str]:
    """The bounded cited diff of a claim's file and the enclosing source at its line."""
    file_path, line = str(payload["file"]), payload.get("line")
    cited_diff = truncate_utf8_to_budget(diff_by_file.get(file_path, ""), CLAIM_DIFF_EXCERPT_MAX_BYTES)
    return cited_diff, extract_claim_enclosing_source(repo, file_path, line if isinstance(line, int) else None)


def budget_prefix(blocks: Iterable[Block], max_bytes: int) -> list[Block]:
    """The longest prefix of ``(meta, body)`` blocks whose bodies fit *max_bytes* of UTF-8; stops consuming there."""
    kept: list[Block] = []
    for meta, body in blocks:
        max_bytes -= len(body.encode())
        if max_bytes < 0:
            break
        kept.append((meta, body))
    return kept


def preinlined_claim_blocks(repo: Path, claims: Sequence[Mapping[str, object]],
                            diff_by_file: Mapping[str, str]) -> list[Block]:
    """``(claim identity, body)`` blocks in claim order, stopping at the first that would exceed the message budget."""
    def blocks() -> Iterable[Block]:
        for claim in claims:
            payload, uid, revision = claim["payload"], claim["uid"], claim["revision"]
            assert isinstance(payload, Mapping)
            assert isinstance(uid, str)
            assert isinstance(revision, int)
            cited_diff, enclosing = claim_context(repo, payload, diff_by_file)
            if cited_diff or enclosing:
                yield {"uid": uid, "revision": revision}, f"{cited_diff}\n{enclosing}"

    return budget_prefix(blocks(), PREINLINED_CHALLENGE_MAX_BYTES)


def conventional_test_paths(file_path: str) -> tuple[str, ...]:
    """Generate conventional test-file counterpart paths for a changed source file."""
    posix = PurePosixPath(file_path)
    suffix, stem = posix.suffix.lower(), posix.stem
    parent = "" if str(posix.parent) == "." else f"{posix.parent}/"
    if suffix == ".py" and not stem.startswith("test_") and not stem.endswith("_test"):
        nested = [f"tests/{parent.split('/', 1)[1]}test_{stem}.py"] if parent.count("/") > 1 else []
        candidates = [f"tests/test_{stem}.py", f"{parent}test_{stem}.py", f"{parent}tests/test_{stem}.py", *nested]
    elif suffix in {".ts", ".tsx", ".js", ".jsx"} and not stem.endswith((".test", ".spec")):
        candidates = [f"{parent}{stem}.test{suffix}", f"{parent}{stem}.spec{suffix}",
                      f"{parent}__tests__/{stem}.test{suffix}"]
    elif suffix in {".go", ".rs"} and not stem.endswith("_test"):
        candidates = [f"{parent}{stem}_test.go"] if suffix == ".go" else [f"tests/{stem}_test.rs", f"tests/{stem}.rs"]
    else:
        return ()
    return tuple(dict.fromkeys(candidates))


def _changed_spans(path: str, diff: str) -> list[Span]:
    """Per hunk of *diff*, the head-side lines it adds, or its whole head-side range when it only removes."""
    parsed = parse_diff(diff).get(path)
    if parsed is None:
        return []
    added: dict[int, list[int]] = {}
    for line, (ordinal, _) in parsed.added_text.items():
        added.setdefault(ordinal, []).append(line)
    return [(min(added[index]), max(added[index])) if index in added else (hunk.new_start, hunk.new_end)
            for index, hunk in enumerate(parsed.hunks)]


def _innermost(definitions: list[Span], spans: list[Span]) -> list[Span]:
    """One innermost enclosing definition (a method, not its class) per hunk, each listed once."""
    innermost: dict[Span, None] = {}
    for low, high in spans:
        enclosing = [(start, end) for start, end in definitions if start <= low and high <= end]
        if enclosing:
            innermost[min(enclosing, key=lambda span: span[1] - span[0])] = None
    return list(innermost)


def _import_blocks(ranges: list[Span], lines: list[str]) -> list[Span]:
    """Adjacent import statements, or ones only blank lines separate, as one block."""
    merged: list[Span] = []
    for start, end in ranges:
        if merged and all(not line.strip() for line in lines[merged[-1][1]:start - 1]):
            merged[-1] = (merged[-1][0], end)
        else:
            merged.append((start, end))
    return merged


def _target_blocks(repo: Path, target: ReviewTarget, diff: str, changed_files: Collection[str]) -> list[Block]:
    """Every context block of one target in order: enclosing definitions, import blocks, matching test path."""
    path = target.file
    text = read_confined_utf8(repo, path) if language_for_path(path) is not None else None
    if text is None:
        return []
    source, lines = text.encode(), text.split("\n")
    definitions = [(cast("int", d["line"]), cast("int", d["end_line"])) for d in definitions_in_source(path, source)]
    # A supporting selector of this path, side and range cites exactly these captured lines.
    blocks: list[Block] = [
        ({"target_id": target.target_id, "context": kind, "path": path, "side": "new",
          "source_range": {"start": start, "end": end}}, "\n".join(lines[start - 1:end]))
        for kind, spans in (("enclosing_definition", _innermost(definitions, _changed_spans(path, diff))),
                            ("imports", _import_blocks(import_line_ranges(path, source), lines)))
        for start, end in spans]
    test = next((candidate for candidate in conventional_test_paths(path)
                 if candidate not in changed_files and _confined_file(repo, candidate) is not None), None)
    if test is not None:
        blocks.append(({"target_id": target.target_id, "context": "matching_test_path"}, test))
    return blocks


def supplied_target_context(repo: Path, targets: Sequence[tuple[ReviewTarget, str]],
                            changed_files: Collection[str]) -> list[Block]:
    """Bounded head-tree context for ``(target, diff)`` pairs, in target order.

    A file in *changed_files*, the review's changed files, is never listed as a matching test. Bounds and
    deduplication follow docs/runtime.md's supplied-target contract; target bytes are never budgeted.
    """
    def blocks() -> Iterable[Block]:
        held: set[tuple[str, str]] = set()  # (file, canonical meta) of kept blocks
        for target, diff in targets:
            fresh = [(meta, body) for meta, body in _target_blocks(repo, target, diff, changed_files)
                     if (target.file, _held_key(meta)) not in held]
            kept = budget_prefix(fresh, SUPPLIED_TARGET_CONTEXT_MAX_BYTES)
            held.update((target.file, _held_key(meta)) for meta, _ in kept)
            yield from kept

    return budget_prefix(blocks(), SUPPLIED_CONTEXT_MESSAGE_MAX_BYTES)


def _held_key(meta: JsonObject) -> str:
    return instruction_json([meta["context"], meta.get("source_range")])
