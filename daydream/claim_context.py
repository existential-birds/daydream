"""Bounded cited diff and enclosing captured source for committed-review claims.

The host reads these excerpts from captured source for every challenge dispatch's first message
and for System 1's pre-challenge triage, so both see the same bytes. They are untrusted repository
content, confined to the captured root and bounded per claim and per message.
"""

from __future__ import annotations

import codecs
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from daydream.prompt_budget import truncate_utf8_to_budget
from daydream.repository_paths import git_observed_path_is_confined

CLAIM_ENCLOSING_RADIUS_LINES = 30
CLAIM_ENCLOSING_MAX_BYTES = 4096
CLAIM_DIFF_EXCERPT_MAX_BYTES = 6144
# Pre-inlined bytes one challenge's first message may carry; later claims beyond it use review_source.
PREINLINED_CHALLENGE_MAX_BYTES = 32 * 1024


def read_confined_utf8(repo: Path, rel_path: str, *, max_bytes: int | None = None) -> str | None:
    """Read a confined regular UTF-8 file (optionally prefix-bounded); reject symlinks, escapes, and binaries."""
    if not git_observed_path_is_confined(repo, rel_path):
        return None
    full = repo / rel_path
    try:
        if full.is_symlink() or not full.is_file():
            return None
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


def preinlined_claim_blocks(
    repo: Path,
    claims: Sequence[Mapping[str, Any]],
    diff_by_file: Mapping[str, str],
) -> list[tuple[dict[str, Any], str]]:
    """``(claim identity, body)`` blocks in claim order, stopping at the first that would exceed the message budget."""
    blocks: list[tuple[dict[str, Any], str]] = []
    remaining = PREINLINED_CHALLENGE_MAX_BYTES
    for claim in claims:
        cited_diff, enclosing = claim_context(repo, claim["payload"], diff_by_file)
        if not cited_diff and not enclosing:
            continue
        body = f"{cited_diff}\n{enclosing}"
        remaining -= len(body.encode("utf-8"))
        if remaining < 0:
            break
        blocks.append(({"uid": claim["uid"], "revision": claim["revision"]}, body))
    return blocks
