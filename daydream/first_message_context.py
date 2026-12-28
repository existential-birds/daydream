"""Bounded captured context committed-review work sees: first-message excerpts and paged ``review_source``.

Challenge dispatches and System 1 pre-challenge triage receive each claim's cited diff hunk(s) and
side-aware enclosing captured source; discovery/follow-up work receive enclosing definitions, imports
and matching test paths. Excerpts are untrusted frozen/confined content bounded per item and message
with coalesced claim blocks and budget omission markers. ``Navigator`` serves read-only pages.
"""

from __future__ import annotations

import hashlib
import json
import re
from typing import TYPE_CHECKING, Literal

from daydream.committed_review_model import LOOKUP_TOOL, LookupRequest
from daydream.committed_review_prompts import instruction_json
from daydream.diff_parser import diff_old_paths, select_cited_hunks
from daydream.host_tools import HostToolRejected
from daydream.json_utils import canonical_json
from daydream.prompt_budget import truncate_utf8_to_budget
from daydream.repository_paths import conventional_test_paths
from daydream.review_precompiled import read_confined_utf8
from daydream.target_context import (
    SUPPLIED_CONTEXT_MESSAGE_MAX_BYTES,
    SUPPLIED_TARGET_SINGLE_MAX_BYTES,
    Block,
    SideReader,
    supplied_target_context,
)

if TYPE_CHECKING:
    from collections.abc import Collection, Mapping, Sequence
    from pathlib import Path

    from pydantic import JsonValue

    from daydream.review_admission import ReviewTables
    from daydream.review_result import JsonObject

__all__ = [
    "CATALOG_PAGE_MAX_BYTES",
    "CLAIM_DIFF_EXCERPT_MAX_BYTES",
    "CLAIM_ENCLOSING_MAX_BYTES",
    "CLAIM_ENCLOSING_RADIUS_LINES",
    "HISTORICAL_PREVIEW_FIELDS",
    "HISTORICAL_PREVIEW_MAX_BYTES",
    "LOOKUP_PAGE_MAX_BYTES",
    "PREINLINED_CHALLENGE_MAX_BYTES",
    "SUPPLIED_CONTEXT_MESSAGE_MAX_BYTES",
    "SUPPLIED_TARGET_SINGLE_MAX_BYTES",
    "Block",
    "Navigator",
    "SideReader",
    "answered_findings_preview",
    "claim_context",
    "conventional_test_paths",
    "extract_claim_enclosing_source",
    "historical_context_preview",
    "preinlined_claim_blocks",
    "read_confined_utf8",
    "supplied_target_context",
]

CLAIM_ENCLOSING_RADIUS_LINES = 30
CLAIM_ENCLOSING_MAX_BYTES = 4096
CLAIM_DIFF_EXCERPT_MAX_BYTES = 6144
# Pre-inlined bytes one challenge's first message may carry; later claims beyond it use review_source.
PREINLINED_CHALLENGE_MAX_BYTES = 32 * 1024
# Bounded JSON-escaped UTF-8 preview of captured author context in the first message.
HISTORICAL_PREVIEW_MAX_BYTES = 4096
HISTORICAL_PREVIEW_FIELDS = {"title": 512, "context": 2048, "body": 2048}
CATALOG_PAGE_MAX_BYTES = 16 * 1024
LOOKUP_PAGE_MAX_BYTES = 32 * 1024
_CURSOR = re.compile(r"c1\.([0-9a-f]{12})\.([0-9]{1,12})")
_CATALOG: JsonObject = {"target_id": None, "path": None, "historical_context": None}
_OMITTED_NOTE = "Pre-inlined claim context omitted due to message byte budget; fetch via review_source."

type _Side = Literal["old", "new"]
type _CitedRef = tuple[_Side, str, int, int, bool, str | None]
type _CitedRange = tuple[_Side, int, int]


def historical_context_preview(historical_fields: Mapping[str, bytes]) -> JsonObject | None:
    """Bounded untrusted JSON preview of captured PR ``title``/``context``/``body`` (measured escaped)."""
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


def answered_findings_preview(records: bytes) -> JsonObject:
    """The leading whole records that fit one ``review_source`` page, and how many it leaves out."""
    findings: list[JsonValue] = [json.loads(record) for record in records.decode().split("\n")]
    shown, used = 0, 0
    for finding in findings:
        used += len(instruction_json(finding).encode())
        if used > LOOKUP_PAGE_MAX_BYTES:
            break
        shown += 1
    return {"findings": findings[:shown], "omitted": len(findings) - shown}


def _pos_int(value: object) -> int | None:
    return value if isinstance(value, int) and not isinstance(value, bool) and value >= 1 else None


def _parse_one_ref(entry: object) -> _CitedRef | None:
    if not isinstance(entry, dict):
        return None
    side, path, sr = entry.get("side"), entry.get("path"), entry.get("source_range")
    if side not in {"old", "new"} or not isinstance(path, str) or not path or not isinstance(sr, dict):
        return None
    start, end = _pos_int(sr.get("start")), _pos_int(sr.get("end"))
    tid = raw_tid if isinstance(raw_tid := entry.get("target_id"), str) and raw_tid else None
    return ("old" if side == "old" else "new", path, start, end, entry.get("role") == "assigned", tid) if (
        start is not None and end is not None and end >= start) else None


def _covers_line(ref: _CitedRef, line: int | None) -> bool:
    return line is not None and ref[2] <= line <= ref[3]


def _is_own_old_ref(ref: _CitedRef, file_path: str, old_paths: Collection[str]) -> bool:
    return ref[0] == "old" and ref[4] and (ref[5] == file_path or ref[1] in old_paths)


def _resolve_claim_coordinates(file_path: str, line: int | None, refs: Sequence[_CitedRef],
                               old_paths: Collection[str]) -> tuple[_Side, str, int | None]:
    matching = [ref for ref in refs if ref[1] == file_path]
    new_refs = [ref for ref in matching if ref[0] == "new"]
    old_refs = ([ref for ref in matching if ref[0] == "old"] if matching
                else [ref for ref in refs if _is_own_old_ref(ref, file_path, old_paths)])
    covered_new = any(_covers_line(ref, line) for ref in new_refs) or (line is None and bool(new_refs))
    if old_refs and not covered_new:
        chosen = next((ref for ref in old_refs if _covers_line(ref, line)), old_refs[0])
        return "old", chosen[1], line if _covers_line(chosen, line) else chosen[2]
    return "new", file_path, line if line is not None else (new_refs[0][2] if new_refs else None)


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
    file_diff = diff_by_file.get(file_path, "")
    old_paths = diff_old_paths(file_diff)
    source_side, source_path, anchor_line = _resolve_claim_coordinates(file_path, line, refs, old_paths)
    cited_ranges: list[_CitedRange] = [
        (r[0], r[2], r[3]) for r in refs
        if r[1] in {file_path, source_path} or _is_own_old_ref(r, file_path, old_paths)]
    if line is not None and not any(s == source_side and a <= line <= b for s, a, b in cited_ranges):
        cited_ranges.append((source_side, line, line))
    return (truncate_utf8_to_budget(select_cited_hunks(file_diff or diff_by_file.get(source_path, ""), cited_ranges),
                                    CLAIM_DIFF_EXCERPT_MAX_BYTES),
            extract_claim_enclosing_source(repo, source_path, anchor_line, side=source_side, read_side=read_side))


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


def _block_bytes(meta: JsonObject, body: str) -> int:
    return len(instruction_json(meta).encode()) + len(body.encode())


def _omission_marker(omitted: Sequence[tuple[str, int]], budget: int) -> Block | None:
    """One omission marker block within *budget* bytes, capping shown entries when needed."""
    entries: list[JsonValue] = [{"uid": uid, "revision": rev} for uid, rev in omitted]
    full: JsonObject = {"omitted_claims": entries, "reason": "message_byte_budget"}
    if _block_bytes(full, _OMITTED_NOTE) <= budget:
        return full, _OMITTED_NOTE
    base: JsonObject = {"omitted_claims": [], "omitted_count": len(entries), "reason": "message_byte_budget"}
    if _block_bytes(base, _OMITTED_NOTE) > budget:
        return None
    shown: list[JsonValue] = []
    for item in entries:
        if _block_bytes({**base, "omitted_claims": [*shown, item]}, _OMITTED_NOTE) > budget:
            break
        shown.append(item)
    return {**base, "omitted_claims": shown}, _OMITTED_NOTE


def preinlined_claim_blocks(repo: Path, claims: Sequence[Mapping[str, object]], diff_by_file: Mapping[str, str], *,
                            read_side: SideReader | None = None) -> list[Block]:
    """Coalesced ``(claim identity, body)`` blocks in claim order, bounded across meta, body and omission marker."""
    budget, used = PREINLINED_CHALLENGE_MAX_BYTES, 0
    kept: list[tuple[list[tuple[str, int]], Block, int]] = []
    omitted: list[tuple[str, int]] = []
    for body, members in _group_claim_bodies(repo, claims, diff_by_file, read_side).items():
        meta = _claim_block_meta(members)
        size = _block_bytes(meta, body)
        if omitted or used + size > budget:
            omitted.extend(members)
        else:
            kept.append((members, (meta, body), size))
            used += size
    marker = _omission_marker(omitted, budget - used) if omitted else None
    while omitted and marker is None and kept:
        members, _, size = kept.pop()
        used -= size
        omitted = [*members, *omitted]
        marker = _omission_marker(omitted, budget - used)
    result = [block for _, block, _ in kept]
    return [*result, marker] if marker is not None else result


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
