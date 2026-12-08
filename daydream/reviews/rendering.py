"""Render findings and authorized review payloads with the run's comment renderers."""
from __future__ import annotations

import logging
from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass

from daydream.review_reporting import render_github_review_context
from daydream.reviews.identity import DAYDREAM_FOOTER, finding_marker
from daydream.reviews.models import ClassifiedIssues, ParsedIssue, PRInfo, ReviewEvent, ReviewPayload
from daydream.severity import Severity

_logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class CommentFinding:
    """Public ParsedIssue fields passed to a finding renderer."""

    path: str
    line: int | None
    title: str
    body: str
    severity: str | None
    confidence: str | None
    fingerprint: str | None


@dataclass(frozen=True)
class FindingRenderContext:
    """Finding placement: inline, file_level, or summary."""

    placement: str


@dataclass(frozen=True)
class SummaryFinding:
    """Summary entry whose host-rendered body_block already contains its finding marker."""

    finding: CommentFinding
    body_block: str


@dataclass(frozen=True)
class SummaryContext:
    """Summary-renderer input with optional host-grounded diagram blocks."""

    findings: tuple[SummaryFinding, ...]
    review_info: str
    diagrams: str | None = None


_SEVERITY_EMOJI: dict[str, str] = {
    "high": "⚠️",
    "medium": "🔵",
    "low": "💡",
}


def _issue_header(issue: CommentFinding, *, always_bold: bool = False) -> str:
    """Compose the emoji/title/tag header line for one issue."""
    emoji = _SEVERITY_EMOJI.get((issue.severity or "").lower(), "")
    title_prefix = f"{emoji} " if emoji else ""
    header = f"{title_prefix}**{issue.title}**" if issue.title or always_bold else ""
    tags = _format_tag_line(issue)
    if header and tags:
        return f"{header} | {tags}"
    return header or tags


def default_render_finding(finding: CommentFinding, ctx: FindingRenderContext) -> str:
    """Render a finding's human block; the host adds identity markers and footer."""
    if ctx.placement == "summary":
        summary_parts = [_issue_header(finding, always_bold=True)]
        if finding.body:
            summary_parts.append(f"\n{finding.body}\n")
        return "\n".join(summary_parts)
    header = _issue_header(finding, always_bold=ctx.placement != "inline")
    parts = [p for p in (header, finding.body) if p]
    return "\n\n".join(parts)


def _comment_finding(issue: ParsedIssue) -> CommentFinding:
    """Map an internal :class:`ParsedIssue` to the public :class:`CommentFinding`."""
    return CommentFinding(
        path=issue.path,
        line=issue.line,
        title=issue.title,
        body=issue.body,
        severity=issue.severity,
        confidence=issue.confidence,
        fingerprint=issue.fingerprint,
    )


def _render_component(render: Callable[[], object], fallback: Callable[[], str], label: str) -> str:
    """Use the fallback when a custom renderer fails or produces empty/non-string output."""
    try:
        result = render()
    except Exception as exc:  # noqa: BLE001 - any fork error degrades to the default
        _logger.warning("%s renderer failed (%s); using default", label, exc)
        return fallback()
    if not isinstance(result, str) or not result:
        _logger.warning("%s renderer failed (returned %r); using default", label, result)
        return fallback()
    return result


def _render_finding(issue: ParsedIssue, placement: str, renderers: ReviewRenderers) -> str:
    """Render a finding through the bound renderer, with its built-in fallback."""
    cf = _comment_finding(issue)
    ctx = FindingRenderContext(placement=placement)
    _fn = renderers.finding
    _label = "builtin" if _fn is default_render_finding else "custom"
    return _render_component(
        lambda: _fn(cf, ctx),
        lambda: default_render_finding(cf, ctx),
        f"{_label} 'finding'",
    )


def format_comment_body(issue: ParsedIssue, kind: str, renderers: ReviewRenderers) -> str:
    """Append host-owned finding identity to rendered inline or file comments."""
    parts = [_render_finding(issue, kind, renderers), DAYDREAM_FOOTER]
    if issue.fingerprint:
        parts.append(finding_marker(issue.fingerprint))
    return "\n\n".join(parts).strip()


def _format_tag_line(issue: CommentFinding) -> str:
    """Render severity/confidence badges for a single issue, if set."""
    bits: list[str] = []
    if issue.severity:
        bits.append(f"severity: `{issue.severity}`")
    if issue.confidence:
        bits.append(f"confidence: `{issue.confidence}`")
    return " · ".join(bits)


def _summary_body_block(issue: ParsedIssue, renderers: ReviewRenderers) -> str:
    """Append host-owned identity to the summary renderer's finding block."""
    block = _render_finding(issue, "summary", renderers)
    if issue.fingerprint:
        block = f"{block}\n{finding_marker(issue.fingerprint)}"
    return block


def _render_body_section(findings: tuple[SummaryFinding, ...]) -> str:
    """Group intact finding blocks under one collapsible section with visible file headings."""
    if not findings:
        return ""
    grouped: dict[str, list[SummaryFinding]] = {}
    for sf in findings:
        grouped.setdefault(sf.finding.path, []).append(sf)
    parts: list[str] = [
        "<details>",
        f"<summary>Additional findings ({len(findings)})</summary>",
    ]
    for filepath, file_findings in grouped.items():
        parts.append(f"\n#### `{filepath}` ({len(file_findings)})\n")
        parts.append("\n\n---\n\n".join(sf.body_block for sf in file_findings))
    parts.append("\n</details>")
    return "\n".join(parts)


def default_render_summary(ctx: SummaryContext) -> str:
    """Render grouped findings, diagrams, and run details.

    The host owns the actionable count, warnings, reviewed commit, event, and footer."""
    return "\n\n".join(part for part in (
        _render_body_section(ctx.findings), ctx.diagrams, ctx.review_info,
    ) if part)


@dataclass(frozen=True)
class ReviewRenderers:
    """Resolved comment renderers."""

    finding: Callable[[CommentFinding, FindingRenderContext], str]
    summary: Callable[[SummaryContext], str]


DEFAULT_RENDERERS = ReviewRenderers(finding=default_render_finding, summary=default_render_summary)



def _count_labels(
    issues: list[ParsedIssue], attr: str, order: tuple[str, ...]
) -> list[str]:
    """Return ordered `N LABEL` strings for non-empty counts."""
    counts = Counter(getattr(issue, attr) for issue in issues)
    return [f"{counts[key]} {key}" for key in order if counts[key]]


_REVIEWED_COMMIT_MARKER = "- **Reviewed commit:**"


def _strip_forged_reviewed_commit_lines(run_info: str) -> str:
    """Remove artifact-supplied commit markers; only validated PRInfo may author them."""
    return "\n".join(
        line
        for line in run_info.splitlines()
        if not line.lstrip().startswith(_REVIEWED_COMMIT_MARKER)
    )


def build_payload_for_event(
    pr: PRInfo,
    classified: ClassifiedIssues,
    *,
    event: ReviewEvent,
    run_info: str,
    renderers: ReviewRenderers,
    diagram_blocks: str | None = None,
    review_warnings: tuple[str, ...] = (),
    review_summary: str | None = None,
) -> ReviewPayload:
    """Render the authorized review event with host-owned identity, warnings, and footer.

    Diagram blocks pass through SummaryContext. The linked reviewed commit comes only
    from validated PRInfo, using the fork repository when available."""
    all_issues_with_inline_meta = classified.all_issues()

    # Fork commits live in head_repo; reviews still post to the base repository.
    commit_slug = pr.head_repo or f"{pr.owner}/{pr.repo}"
    commit_line = (
        f"{_REVIEWED_COMMIT_MARKER} [`{pr.head_sha[:7]}`]"
        f"(https://github.com/{commit_slug}/commit/{pr.head_sha})"
    )
    extra_info_lines: list[str] = []
    for attr, order in (("severity", tuple(Severity)), ("confidence", ("HIGH", "MEDIUM", "LOW"))):
        labels = _count_labels(all_issues_with_inline_meta, attr, order)
        if labels:
            extra_info_lines.append(f"- **{attr.title()}:** " + ", ".join(labels))
    review_info = _strip_forged_reviewed_commit_lines(run_info)
    if extra_info_lines:
        review_info = f"{review_info}\n\n" + "\n".join(extra_info_lines)
    review_info_block = (
        "<details>\n"
        "<summary>Run details</summary>\n\n"
        f"{review_info}\n\n"
        "</details>"
    )

    summary_ctx = SummaryContext(
        findings=tuple(SummaryFinding(finding=_comment_finding(issue), body_block=_summary_body_block(issue, renderers))
                       for issue in classified.body_only),
        review_info=review_info_block,
        diagrams=diagram_blocks or None,
    )
    summary_body = _render_component(
        lambda: renderers.summary(summary_ctx),
        lambda: default_render_summary(summary_ctx),
        "custom 'summary'",
    )

    body_chunks: list[str] = [f"Actionable comments posted: {classified.total()}"]
    if review_summary:
        body_chunks.append(review_summary)
    elif review_warnings:
        body_chunks.append(render_github_review_context(None, review_warnings=review_warnings))
    body_chunks.extend((commit_line, summary_body, DAYDREAM_FOOTER))

    return ReviewPayload(
        event=event,
        commit_id=pr.head_sha,
        body="\n\n".join(body_chunks),
        comments=tuple(classified.inline),
    )
