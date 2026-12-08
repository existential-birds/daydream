"""Pure Markdown rendering of canonical merged findings and grounded diagram sections."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from daydream.committed_review_model import ConfidenceResult, RiskResult
    from daydream.review_output import ReviewContext

# Merge, summary and diagram steps share these headings for idempotent replacement.
_CHANGE_SUMMARY_HEADING = "## Change summary"
_DIAGRAMS_HEADING = "## Diagrams"
_REVIEW_HEADING = "# Review"


def _finding_line(item: dict[str, Any]) -> str:
    """Render the canonical id and location as an unbolded numbered finding line."""
    location = item['file'] if item.get('line') is None else f"{item['file']}:{item['line']}"
    return f"{item['id']}. [{location}] {item['description']}"


def _is_heading(line: str) -> bool:
    """Recognize section terminators: rendered diagram blocks cannot emit top-level #/## headings."""
    return line.startswith("# ") or line.startswith("## ")


def _remove_section(lines: list[str], heading: str) -> list[str]:
    """Remove a section through the next heading and restore one separator between neighbors.

    This exactly reverses insertion, preserving idempotence.
    """
    out: list[str] = []
    index = 0
    total = len(lines)
    while index < total:
        if lines[index].strip() != heading:
            out.append(lines[index])
            index += 1
            continue
        index += 1
        while index < total and not _is_heading(lines[index]):
            index += 1
        while out and out[-1] == "":
            out.pop()
        # Only surviving neighbors need a separator; edge blanks would break the inverse.
        if out and index < total:
            out.append("")
    return out


def _replace_section_after_review(report_text: str, heading: str, section_lines: list[str]) -> str:
    """Replace *heading* right after ``# Review`` (or prepend), preserving the trailing-newline convention."""
    lines = _remove_section(report_text.split("\n"), heading)
    if section_lines:
        anchor = next((i for i, line in enumerate(lines) if line.strip() == _REVIEW_HEADING), None)
        if anchor is None:
            lines = [*section_lines, "", *lines]
        else:
            lines = [*lines[: anchor + 1], "", *section_lines, *lines[anchor + 1 :]]
    text = "\n".join(lines).rstrip("\n")
    return f"{text}\n" if report_text.endswith("\n") else text


def insert_diagrams_section(report_text: str, blocks: str) -> str:
    """Replace diagrams after # Review, or prepend when that heading is absent.

    Pure and byte-idempotent. Empty/whitespace blocks remove the section; retain
    other sections and the report's trailing-newline convention.
    """
    body = blocks.strip("\n")
    section = [_DIAGRAMS_HEADING, *body.split("\n")] if body.strip() else []
    return _replace_section_after_review(report_text, _DIAGRAMS_HEADING, section)


def insert_change_summary_section(report_text: str, section_text: str) -> str:
    """Replace the change summary section after # Review; empty text removes any prior section."""
    body = section_text.strip("\n")
    section = body.split("\n") if body.strip() else []
    return _replace_section_after_review(report_text, _CHANGE_SUMMARY_HEADING, section)


def insert_review_context(
    report_text: str, context: ReviewContext, terminal_result: dict[str, Any] | None = None, *,
    findings_count: int = 0, confidence: ConfidenceResult | None = None, risk: RiskResult | None = None,
) -> str:
    """Replace the host summary while retaining warnings, diagrams and finding sections."""
    from daydream.deep.report_context import render_review_context

    section = render_review_context(
        context, terminal_result, findings_count=findings_count, confidence=confidence, risk=risk,
    ).split('\n')
    return _replace_section_after_review(report_text, '## Review outcome', section)


def render_report(
    items: list[dict[str, Any]], *, review_context: ReviewContext | None = None,
    terminal_result: dict[str, Any] | None = None,
) -> str:
    """Render the findings as one Issues group of canonical ids and plain numbered location lines."""
    sections: list[str] = ["# Review"]
    if review_context is not None:
        from daydream.deep.report_context import render_review_context

        sections.append(render_review_context(review_context, terminal_result, findings_count=len(items)))

    if items:
        sections.append("## Issues\n" + "\n".join(_finding_line(i) for i in items))

    text = "\n\n".join(sections) + "\n"
    return text
