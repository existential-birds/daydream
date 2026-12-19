"""Bounded summary/judgement packet projection and text cutting for review enrichments."""

from __future__ import annotations

from typing import TYPE_CHECKING

from daydream.prompt_budget import truncate_utf8_to_budget

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

    from pydantic import JsonValue

    from daydream import review_enrichment_models as em

FIELD_MAX_BYTES, EXCERPTS_MAX_BYTES, OTHER_FILES_SAMPLE = 512, 24 * 1024, 50


def cut(text: str) -> str:
    return truncate_utf8_to_budget(text, FIELD_MAX_BYTES)


def diff_packet(
    selected: Sequence[em.FileStat], stats: Sequence[em.FileStat], diff_by_file: Mapping[str, str],
) -> dict[str, JsonValue]:
    """Selected files with excerpts water-filled smallest first within one budget, and change totals."""
    raw = {row.path: diff_by_file.get(row.path, "") for row in selected if not row.binary}
    excerpts, left = dict[str, str](), EXCERPTS_MAX_BYTES
    for index, path in enumerate(sorted(raw, key=lambda p: (len(raw[p].encode()), p))):
        excerpts[path] = truncate_utf8_to_budget(raw[path], left // (len(raw) - index))
        left -= len(excerpts[path].encode())
    chosen = {row.path for row in selected}
    rest: list[JsonValue] = [row.path for row in stats if row.path not in chosen]
    files: list[JsonValue] = [{**row.model_dump(), "diff_excerpt": excerpts.get(row.path),
                               "truncated": row.path in raw and excerpts[row.path] != raw[row.path]}
                              for row in selected]
    return {"change": {"total_files": len(stats), "more_files": len(rest),
                       "total_added_lines": sum(row.added_lines for row in stats),
                       "total_removed_lines": sum(row.removed_lines for row in stats)},
            "selected_files": files, "other_files_sample": rest[:OTHER_FILES_SAMPLE],
            "other_files_omitted": max(0, len(rest) - OTHER_FILES_SAMPLE)}
