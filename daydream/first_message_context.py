"""Bounded captured context committed-review work sees: first-message excerpts and paged ``review_source``.

Challenge dispatches and System 1's pre-challenge triage receive each claim's cited diff hunk(s) and
side-aware enclosing captured source, so both see the same bytes. Discovery and follow-up work receive,
beside each supplied target, the enclosing definition of each changed hunk, the file's import block and
the path of its conventionally named test file. Every excerpt is untrusted repository content read from
the frozen side or confined head tree (no model or network call) and bounded per item and per message;
pre-inlined claim blocks coalesce identical excerpts and mark budget omissions. ``Navigator`` serves
exact frozen target diffs and captured author text in read-only pages and never mutates review state.
"""

from __future__ import annotations

import codecs
import hashlib
import json
import re
from pathlib import Path, PurePosixPath
from typing import TYPE_CHECKING, Literal

from daydream.committed_review_model import LOOKUP_TOOL, LookupRequest
from daydream.committed_review_prompts import instruction_json
from daydream.diff_parser import RawDiffHunk, parse_diff, split_file_diff_hunks
from daydream.host_tools import HostToolRejected
from daydream.json_utils import canonical_json
from daydream.prompt_budget import truncate_utf8_to_budget
from daydream.repository_paths import git_observed_path_is_confined
from daydream.tree_sitter_index import LANGUAGE_BY_SUFFIX, index_for_path

if TYPE_CHECKING:
    from collections.abc import Callable, Collection, Iterable, Mapping, Sequence

    from pydantic import JsonValue

    from daydream.committed_review_model import ReviewTarget
    from daydream.review_admission import ReviewTables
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
CATALOG_PAGE_MAX_BYTES = 16 * 1024
LOOKUP_PAGE_MAX_BYTES = 32 * 1024
_CURSOR = re.compile(r"c1\.([0-9a-f]{12})\.([0-9]{1,12})")
_CATALOG: JsonObject = {"target_id": None, "path": None, "historical_context": None}
_OMITTED_NOTE = "Pre-inlined claim context omitted due to message byte budget; fetch via review_source."

type Block = tuple[JsonObject, str]
type Span = tuple[int, int]
type _Side = Literal["old", "new"]
type SideReader = Callable[[_Side, str], str | None]
type _CitedRef = tuple[_Side, str, int, int, bool]
type _CitedRange = tuple[_Side, int, int]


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
        # Binary-search the longest code-point prefix whose escaped encoding fits.
        low, high, used, limit = 0, min(len(text), max(0, min(cap, remaining) - 2)), 2, min(cap, remaining)
        while low < high:
            mid = (low + high + 1) // 2
            if (candidate := len(instruction_json(text[:mid]).encode())) <= limit:
                low, used = mid, candidate
            else:
                high = mid - 1
        remaining -= used
        preview[name] = {"text": text[:low], "preview_bytes": len(text[:low].encode()), "total_bytes": len(raw),
                         "truncated": low < len(text)}
    return preview or None


def _confined_file(repo: Path, rel_path: str) -> Path | None:
    full = repo / rel_path
    try:
        confined = git_observed_path_is_confined(repo, rel_path) and not full.is_symlink() and full.is_file()
    except OSError:
        return None
    return full if confined else None


def read_confined_utf8(repo: Path, rel_path: str, *, max_bytes: int | None = None) -> str | None:
    """Read a confined regular UTF-8 file (optionally prefix-bounded); reject symlinks, escapes, and binaries."""
    full = _confined_file(repo, rel_path)
    try:
        if full is None:
            return None
        with full.open("rb") as handle:
            raw = handle.read() if max_bytes is None else handle.read(max_bytes + 1)
        truncated = max_bytes is not None and len(raw) > max_bytes
        return None if b"\x00" in raw else codecs.getincrementaldecoder("utf-8")().decode(
            raw[:max_bytes] if truncated else raw, final=not truncated)
    except (OSError, UnicodeDecodeError):
        return None


def _pos_int(value: object) -> int | None:
    return value if isinstance(value, int) and not isinstance(value, bool) and value >= 1 else None


def _parse_one_ref(entry: object) -> _CitedRef | None:
    if not isinstance(entry, dict):
        return None
    side, path, sr = entry.get("side"), entry.get("path"), entry.get("source_range")
    if side not in {"old", "new"} or not isinstance(path, str) or not path or not isinstance(sr, dict):
        return None
    start, end = _pos_int(sr.get("start")), _pos_int(sr.get("end"))
    return ("old" if side == "old" else "new", path, start, end, entry.get("role") == "assigned") if (
        start is not None and end is not None and end >= start) else None


def _covers_line(ref: _CitedRef, line: int | None) -> bool:
    return line is not None and ref[2] <= line <= ref[3]


def _resolve_claim_coordinates(file_path: str, line: int | None,
                               refs: Sequence[_CitedRef]) -> tuple[_Side, str, int | None]:
    matching = [ref for ref in refs if ref[1] == file_path]
    new_refs = [ref for ref in matching if ref[0] == "new"]
    old_refs = ([ref for ref in matching if ref[0] == "old"] if matching
                else [ref for ref in refs if ref[0] == "old" and ref[4]])
    covered_new = any(_covers_line(ref, line) for ref in new_refs) or (line is None and bool(new_refs))
    if old_refs and not covered_new:
        chosen = next((ref for ref in old_refs if _covers_line(ref, line)), old_refs[0])
        return "old", chosen[1], line if _covers_line(chosen, line) else chosen[2]
    return "new", file_path, line if line is not None else (new_refs[0][2] if new_refs else None)


def _hunk_distance(hunk: RawDiffHunk, cited: Sequence[_CitedRange]) -> tuple[int, int]:
    scores: list[tuple[int, int]] = []
    for side, start, end in cited:
        span, anchor = (hunk.old_span, hunk.old_start) if side == "old" else (hunk.new_span, hunk.new_start)
        scores.append((0, max(0, span[0] - end, start - span[1])) if span is not None
                      else (1, max(0, anchor - end, start - anchor)))
    return min(scores)


def _render_hunks(hunks: Sequence[RawDiffHunk]) -> str:
    parts, last_header = list[str](), None
    for hunk in hunks:
        if hunk.header and hunk.header != last_header:
            parts.append(hunk.header)
            last_header = hunk.header
        parts.append(hunk.text)
    return "".join(parts)


def _cited_diff_excerpt(file_diff: str, cited_ranges: Sequence[_CitedRange], *,
                        max_bytes: int = CLAIM_DIFF_EXCERPT_MAX_BYTES) -> str:
    if not file_diff:
        return ""
    lead, hunks = split_file_diff_hunks(file_diff)
    if not hunks:
        return truncate_utf8_to_budget(lead, max_bytes)
    if not cited_ranges:
        return truncate_utf8_to_budget(_render_hunks(hunks), max_bytes)
    scored = [(hunk, _hunk_distance(hunk, cited_ranges)) for hunk in hunks]
    best = min(dist for _, dist in scored)
    return truncate_utf8_to_budget(_render_hunks([hunk for hunk, dist in scored if dist == best]), max_bytes)


def extract_claim_enclosing_source(  # noqa: PLR0913 -- preserves backward-compatible keyword options
    repo: Path, file_path: str, line: int | None, *, radius: int = CLAIM_ENCLOSING_RADIUS_LINES,
    max_bytes: int = CLAIM_ENCLOSING_MAX_BYTES, side: _Side = "new", read_side: SideReader | None = None,
) -> str:
    """Read bounded line-numbered enclosing source around *line* from a confined captured file."""
    if not file_path:
        return ""
    text = (read_side(side, file_path) if read_side is not None
            else read_confined_utf8(repo, file_path) if side == "new" else None)
    lines = (text or "").splitlines()
    if not lines:
        return ""
    center = radius + 1 if line is None or line < 1 else min(line, len(lines))
    start, end = max(1, center - radius), min(len(lines), center + radius)
    return truncate_utf8_to_budget("\n".join(f"L{n}: {lines[n - 1]}" for n in range(start, end + 1)), max_bytes)


def claim_context(repo: Path, payload: Mapping[str, object], diff_by_file: Mapping[str, str], *,
                  read_side: SideReader | None = None) -> tuple[str, str]:
    """The bounded cited diff hunk(s) of a claim's file and the enclosing source at its cited side and line."""
    file_path, line, raw = str(payload.get("file") or ""), _pos_int(payload.get("line")), payload.get("evidence_refs")
    refs = [r for e in raw if (r := _parse_one_ref(e)) is not None] if isinstance(raw, list) else []
    source_side, source_path, anchor_line = _resolve_claim_coordinates(file_path, line, refs)
    cited_ranges: list[_CitedRange] = [
        (r[0], r[2], r[3]) for r in refs if r[1] in {file_path, source_path} or (r[0] == "old" and r[4])]
    if line is not None and not any(s == source_side and a <= line <= b for s, a, b in cited_ranges):
        cited_ranges.append((source_side, line, line))
    file_diff = diff_by_file.get(file_path) or diff_by_file.get(source_path, "")
    return (_cited_diff_excerpt(file_diff, cited_ranges),
            extract_claim_enclosing_source(repo, source_path, anchor_line, side=source_side, read_side=read_side))


def _budget_prefix(blocks: Iterable[Block], max_bytes: int) -> list[Block]:
    """The longest prefix of ``(meta, body)`` blocks whose bodies fit *max_bytes* of UTF-8; stops consuming there."""
    kept: list[Block] = []
    for meta, body in blocks:
        max_bytes -= len(body.encode())
        if max_bytes < 0:
            break
        kept.append((meta, body))
    return kept


def _claim_block_meta(members: Sequence[tuple[str, int]]) -> JsonObject:
    shared: list[JsonValue] = [{"uid": uid, "revision": rev} for uid, rev in members[1:]]
    return {"uid": members[0][0], "revision": members[0][1], **({"shared_with": shared} if shared else {})}


def _group_claim_bodies(repo: Path, claims: Sequence[Mapping[str, object]], diff_by_file: Mapping[str, str],
                        read_side: SideReader | None) -> dict[str, list[tuple[str, int]]]:
    grouped: dict[str, list[tuple[str, int]]] = {}
    for claim in claims:
        payload, uid, revision = claim["payload"], claim["uid"], claim["revision"]
        assert isinstance(payload, dict)
        assert isinstance(uid, str)
        assert isinstance(revision, int)
        cited_diff, enclosing = claim_context(repo, payload, diff_by_file, read_side=read_side)
        if cited_diff or enclosing:
            grouped.setdefault(f"{cited_diff}\n{enclosing}", []).append((uid, revision))
    return grouped


def preinlined_claim_blocks(repo: Path, claims: Sequence[Mapping[str, object]], diff_by_file: Mapping[str, str], *,
                            read_side: SideReader | None = None) -> list[Block]:
    """Coalesced ``(claim identity, body)`` blocks in claim order, with one omission marker if budget is exceeded."""
    kept: list[Block] = []
    omitted: list[JsonValue] = []
    remaining = PREINLINED_CHALLENGE_MAX_BYTES
    for body, members in _group_claim_bodies(repo, claims, diff_by_file, read_side).items():
        if omitted or (remaining := remaining - len(body.encode())) < 0:
            omitted.extend({"uid": uid, "revision": rev} for uid, rev in members)
        else:
            kept.append((_claim_block_meta(members), body))
    if omitted:
        kept.append(({"omitted_claims": omitted, "reason": "message_byte_budget"}, _OMITTED_NOTE))
    return kept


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
        if enclosing := [(start, end) for start, end in definitions if start <= low and high <= end]:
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
    text = read_confined_utf8(repo, path) if Path(path).suffix in LANGUAGE_BY_SUFFIX else None
    index = None if text is None else index_for_path(path, text.encode())
    if text is None or index is None:
        return []
    lines = text.split("\n")
    definitions = [(definition.line, definition.end_line) for definition in index.definitions]
    # A supporting selector of this path, side and range cites exactly these captured lines.
    blocks: list[Block] = [
        ({"target_id": target.target_id, "context": kind, "path": path, "side": "new",
          "source_range": {"start": start, "end": end}}, "\n".join(lines[start - 1:end]))
        for kind, spans in (("enclosing_definition", _innermost(definitions, _changed_spans(path, diff))),
                            ("imports", _import_blocks(index.import_ranges, lines)))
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
    def key(file: str, meta: JsonObject) -> tuple[str, str]:
        return file, instruction_json([meta["context"], meta.get("source_range")])

    def blocks() -> Iterable[Block]:
        held: set[tuple[str, str]] = set()
        for target, diff in targets:
            fresh = [(meta, body) for meta, body in _target_blocks(repo, target, diff, changed_files)
                     if key(target.file, meta) not in held]
            kept = _budget_prefix(fresh, SUPPLIED_TARGET_CONTEXT_MAX_BYTES)
            held.update(key(target.file, meta) for meta, _ in kept)
            yield from kept

    return _budget_prefix(blocks(), SUPPLIED_CONTEXT_MESSAGE_MAX_BYTES)


def _digest(query: JsonObject) -> str:
    return hashlib.sha256(canonical_json(query).encode()).hexdigest()[:12]


def _page(query: JsonObject, offset: int, end: int, total: int) -> JsonObject:
    return {"status": "complete" if offset == 0 and end == total else "partial", "query": query,
            "next_cursor": f"c1.{_digest(query)}.{end}" if end < total else None}


def _unavailable(query: JsonObject, reason: str) -> JsonObject:
    return {"status": "unavailable", "query": query, "reason": reason}


class Navigator:
    """Serves exact frozen bytes or catalog pages; never mutates review state."""

    def __init__(self, review: ReviewTables, historical: Mapping[str, str]) -> None:
        self.review = review
        self.historical = {key: text.encode() for key, text in historical.items() if text}
        fields: JsonObject = {key: {"bytes": len(body), "sha256": hashlib.sha256(body).hexdigest()}
                              for key, body in self.historical.items()}
        self.descriptor: JsonObject | None = {"delivery": LOOKUP_TOOL, "fields": fields} if fields else None

    def entry(self, target_id: str) -> JsonObject:
        target, decision = self.review.targets[target_id], self.review.decisions.get(target_id)
        return {"target_id": target_id, "file": target.file, "kind": target.kind,
                "decided": None if decision is None else decision.status, "owner": self.review.owners.get(target_id)}

    def _entries(self, query: JsonObject, ids: list[str], offset: int) -> JsonObject:
        if offset > len(ids):
            raise HostToolRejected("review_source.cursor: offset is outside this query's results")
        entries: list[JsonValue] = []
        size = 2
        for target_id in ids[offset:]:
            entry = self.entry(target_id)
            size += len(canonical_json(entry).encode()) + 1
            if entries and size > CATALOG_PAGE_MAX_BYTES:
                break
            entries.append(entry)
        end = offset + len(entries)
        return {**_page(query, offset, end, len(ids)), "total_targets": len(ids),
                "decided_targets": sum(t in self.review.decisions for t in ids), "entries": entries,
                "omitted_before": offset, "omitted_after": len(ids) - end}

    def catalog(self) -> JsonObject:
        """The first bounded page of the complete target population."""
        return {**self._entries(_CATALOG, list(self.review.targets), 0), "total_files": len(self.review.files)}

    def lookup(self, arguments: JsonObject) -> JsonObject:
        request = LookupRequest.model_validate(arguments, strict=False)
        if sum(bool(value) for value in (request.target_id, request.path, request.historical_context)) > 1:
            raise HostToolRejected("review_source: select at most one of target_id, path and historical_context")
        query: JsonObject = request.model_dump(exclude={"cursor"})
        match = None if request.cursor is None else _CURSOR.fullmatch(request.cursor)
        if request.cursor is not None and (match is None or match[1] != _digest(query)):
            raise HostToolRejected("review_source.cursor: pass a next_cursor returned for this same query, "
                                   "or null for its first page")
        offset = 0 if match is None else int(match[2])
        if request.historical_context is not None:
            body = self.historical.get(request.historical_context)
            if body is None:
                return _unavailable(query, "no captured historical context of this name; profile.historical_context "
                                           "lists the fields this review has")
            return self.content(query, body, offset)
        if request.target_id is None:
            return self._listing(query, request.path, offset)
        target = self.review.targets.get(request.target_id)
        if target is None:
            return _unavailable(query, "unknown target_id; select one from the catalog (target_id=null, path=null)")
        page = self.content(query, self.review.inputs.diffs[target.target_id].encode(), offset)
        return {**page, "target": {**target.model_dump(mode="json"), **self.entry(target.target_id)}}

    def _listing(self, query: JsonObject, path: str | None, offset: int) -> JsonObject:
        ids = [t for t, target in self.review.targets.items() if path in {None, target.file}]
        return self._entries(query, ids, offset) if ids else _unavailable(
            query, "not a changed path in this captured review; list changed targets with all selectors null, "
                   "and use read/grep for supporting files")

    @staticmethod
    def content(query: JsonObject, body: bytes, offset: int) -> JsonObject:
        """One page of exact bytes ending on a UTF-8 boundary, within twice its bound once JSON-escaped."""
        if offset > len(body) or (offset < len(body) and body[offset] & 0xC0 == 0x80):
            raise HostToolRejected("review_source.cursor: offset is outside the selected content")
        end = min(len(body), offset + LOOKUP_PAGE_MAX_BYTES)
        while True:
            while end < len(body) and body[end] & 0xC0 == 0x80:
                end -= 1
            escaped = len(json.dumps(body[offset:end].decode(), ensure_ascii=False).encode())
            if escaped <= 2 * LOOKUP_PAGE_MAX_BYTES:
                break
            end = offset + (end - offset) * 2 * LOOKUP_PAGE_MAX_BYTES // escaped
        chunk = body[offset:end]
        return {**_page(query, offset, end, len(body)),
                "page": {"offset": offset, "bytes": len(chunk), "total_bytes": len(body),
                         "sha256": hashlib.sha256(chunk).hexdigest(),
                         "content_sha256": hashlib.sha256(body).hexdigest()},
                "content": chunk.decode("utf-8")}
