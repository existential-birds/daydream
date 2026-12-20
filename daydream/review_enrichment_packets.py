"""Bounded summary/judgement packet projection and text cutting for review enrichments."""

from __future__ import annotations

from collections import Counter
from typing import TYPE_CHECKING

from daydream import committed_review_prompts as prompts, review_enrichment_models as em
from daydream.prompt_budget import truncate_utf8_to_budget
from daydream.severity import Severity

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

    from pydantic import JsonValue

    from daydream.committed_review_model import Claim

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


def scored_confidence(score: int, findings: Sequence[Claim], scorer: em.Scorer) -> em.ScoredConfidence:
    if (score == 5) != (not findings):
        raise ValueError("score 5 is valid if and only if findings is empty")
    if score == 5:
        return em.ScoredConfidence(score=5, rationale="Complete review with no findings.", scorer=scorer)
    counts = Counter[str](finding.payload.severity for finding in findings)
    breakdown = ", ".join(f"{counts[level]} {level}" for level in Severity if counts[level])
    label, total = prompts.REVIEW_CONFIDENCE_CRITERIA[score].split(":", 1)[0], len(findings)
    return em.ScoredConfidence(score=score, scorer=scorer, rationale=(
        f"{label}: {total} finding{'' if total == 1 else 's'} to resolve ({breakdown})."))


def rated_risk(level: em.RiskLevel, stats: tuple[int, int, int], scorer: em.Scorer) -> em.RatedRisk:
    files, added, removed = stats
    summary = prompts.REVIEW_RISK_CRITERIA[level].split(" (", 1)[0]
    return em.RatedRisk(level=level, scorer=scorer,
                        rationale=f"{summary} ({files} file{'' if files == 1 else 's'}, +{added}/-{removed} lines).")
