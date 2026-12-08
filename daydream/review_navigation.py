"""Read-only, paged ``review_source`` navigation over a review's frozen targets and captured author text."""
from __future__ import annotations

import hashlib
import json
import re
from typing import TYPE_CHECKING, Any

from daydream.committed_review_model import LOOKUP_TOOL, LookupRequest
from daydream.host_tools import HostToolRejected
from daydream.json_utils import canonical_json

if TYPE_CHECKING:
    from collections.abc import Mapping

    from daydream.review_admission import ReviewTables

CATALOG_PAGE_MAX_BYTES = 16 * 1024
LOOKUP_PAGE_MAX_BYTES = 32 * 1024
_CURSOR = re.compile(r"c1\.([0-9a-f]{12})\.([0-9]{1,12})")


def _digest(query: dict[str, Any]) -> str:
    return hashlib.sha256(canonical_json(query).encode()).hexdigest()[:12]


class Navigator:
    """Serves exact frozen bytes or catalog pages; never mutates review state."""

    def __init__(self, review: ReviewTables, historical: Mapping[str, str]) -> None:
        self.review = review
        self.historical = {key: text.encode() for key, text in historical.items() if text}
        self.descriptor: dict[str, Any] | None = {"delivery": LOOKUP_TOOL, "fields": {
            key: {"bytes": len(body), "sha256": hashlib.sha256(body).hexdigest()}
            for key, body in self.historical.items()}} if self.historical else None

    def entry(self, target_id: str) -> dict[str, Any]:
        target = self.review.targets[target_id]
        decision = self.review.decisions.get(target_id)
        return {"target_id": target_id, "file": target.file, "kind": target.kind,
                "decided": None if decision is None else decision.status, "owner": self.review.owners.get(target_id)}

    def _entries(self, query: dict[str, Any], ids: list[str], offset: int) -> dict[str, Any]:
        entries: list[dict[str, Any]] = []
        size, end = 2, offset
        for target_id in ids[offset:]:
            entry = self.entry(target_id)
            size += len(canonical_json(entry).encode()) + 1
            if entries and size > CATALOG_PAGE_MAX_BYTES:
                break
            entries.append(entry)
            end += 1
        return {"status": "complete" if offset == 0 and end == len(ids) else "partial", "query": query,
                "total_targets": len(ids), "decided_targets": sum(t in self.review.decisions for t in ids),
                "entries": entries, "omitted_before": offset, "omitted_after": len(ids) - end,
                "next_cursor": f"c1.{_digest(query)}.{end}" if end < len(ids) else None}

    def catalog(self) -> dict[str, Any]:
        """The first bounded page of the complete target population."""
        query = {"target_id": None, "path": None, "historical_context": None}
        return {**self._entries(query, list(self.review.targets), 0), "total_files": len(self.review.files)}

    def lookup(self, arguments: dict[str, Any]) -> dict[str, Any]:
        request = LookupRequest.model_validate(arguments, strict=False)
        selected = [value for value in (request.target_id, request.path, request.historical_context) if value]
        if len(selected) > 1:
            raise HostToolRejected("review_source: select at most one of target_id, path and historical_context")
        query = request.model_dump(exclude={"cursor"})
        offset = 0
        if request.cursor is not None:
            match = _CURSOR.fullmatch(request.cursor)
            if match is None or match[1] != _digest(query):
                raise HostToolRejected("review_source.cursor: pass a next_cursor returned for this same query, "
                                       "or null for its first page")
            offset = int(match[2])
        if request.historical_context is not None:
            body = self.historical.get(request.historical_context)
            if body is None:
                return {"status": "unavailable", "query": query,
                        "reason": "no captured historical context of this name; profile.historical_context lists "
                                  "the fields this review has"}
            return self.content(query, body, offset)
        if request.target_id is None:
            return self._listing(query, request.path, offset)
        if request.target_id not in self.review.targets:
            return {"status": "unavailable", "query": query,
                    "reason": "unknown target_id; select one from the catalog (target_id=null, path=null)"}
        target = self.review.targets[request.target_id]
        page = self.content(query, self.review.inputs.diffs[target.target_id].encode(), offset)
        return {**page, "target": {**target.model_dump(mode="json"), **self.entry(target.target_id)}}

    def _listing(self, query: dict[str, Any], path: str | None, offset: int) -> dict[str, Any]:
        ids = [t for t, target in self.review.targets.items() if path is None or target.file == path]
        if not ids:
            return {"status": "unavailable", "query": query,
                    "reason": "not a changed path in this captured review; list changed targets with all selectors "
                              "null, and use read/grep for supporting files"}
        if offset > len(ids):
            raise HostToolRejected("review_source.cursor: offset is outside this query's results")
        return self._entries(query, ids, offset)

    @staticmethod
    def content(query: dict[str, Any], body: bytes, offset: int) -> dict[str, Any]:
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
        return {"status": "complete" if offset == 0 and end == len(body) else "partial", "query": query,
                "page": {"offset": offset, "bytes": len(chunk), "total_bytes": len(body),
                         "sha256": hashlib.sha256(chunk).hexdigest(),
                         "content_sha256": hashlib.sha256(body).hexdigest()},
                "next_cursor": f"c1.{_digest(query)}.{end}" if end < len(body) else None,
                "content": chunk.decode("utf-8")}
