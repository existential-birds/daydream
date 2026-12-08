"""Review publication values: the one finding model, its placements, PR identity, outcomes and usage.

Findings are immutable: placement never rewrites a finding, and an inline comment that
moved records where it was posted (``InlineComment.posted_line``) beside the cited line.
"""

from __future__ import annotations

import hashlib
import logging
import re
from dataclasses import dataclass
from enum import StrEnum
from typing import TYPE_CHECKING, Annotated, Any, Literal

from pydantic import Field

import daydream
from daydream.clock import parse_iso_timestamp
from daydream.pricing import ModelPrice, compute_cost_from_totals
from daydream.repo_config import StrictModel
from daydream.severity import Severity, normalize_severity
from daydream.trajectory.billing import UsageLedger
from daydream.trajectory.context import get_current_recorder

if TYPE_CHECKING:
    from collections.abc import Callable, Iterable

DAYDREAM_REPO_URL = "https://github.com/existential-birds/daydream"
# Version-stable prefix: matching it (not the pinned footer) recognises any release's comments.
DAYDREAM_FOOTER_PREFIX = "<sub>🧙 Posted by [daydream v"
DAYDREAM_FOOTER = f"{DAYDREAM_FOOTER_PREFIX}{daydream.__version__}]({DAYDREAM_REPO_URL})</sub>"
# Hidden markers in posted bodies let later runs recognise their own findings and diagrams.
FINDING_MARKER_RE = re.compile(r"<!-- daydream-finding: ([0-9a-f]{64}) -->")
DIAGRAM_MARKER_RE = re.compile(r"<!-- daydream-diagram: ([a-z]+) ([0-9a-f]{7,40}) -->")
_PLACEMENT_NOTE = "**Placement:** posted on line "
FALLBACK_RUN_INFO = "*run details unavailable*"
_ANCHOR_TOKEN = re.compile(r"`([^`\n]{3,80})`|\b([A-Za-z_][A-Za-z0-9_]{4,})\b")


def finding_marker(fingerprint: str) -> str:
    return f"<!-- daydream-finding: {fingerprint} -->"


def parse_finding_markers(text: str) -> list[str]:
    return FINDING_MARKER_RE.findall(text)


def diagram_marker(kind: str, head_sha: str) -> str:
    return f"<!-- daydream-diagram: {kind} {head_sha} -->"


def parse_diagram_markers(text: str) -> list[tuple[str, str]]:
    return DIAGRAM_MARKER_RE.findall(text)


def extract_anchors(text: str, *, prefer_quoted: bool = False) -> list[str]:
    """At most eight unique anchor tokens; length ties keep first appearance.

    Longest-first is frozen into cross-run fingerprints; ``prefer_quoted`` puts backtick
    identifiers first for line resolution so long prose words cannot crowd them out.
    """
    seen: dict[str, bool] = {}
    for match in _ANCHOR_TOKEN.finditer(text):
        token = match[1] or match[2]
        seen[token] = seen.get(token, False) or bool(match[1])
    order = sorted(seen, key=lambda token: (not seen[token], -len(token)) if prefer_quoted else -len(token))
    return order[:8]


def compute_fingerprint(path: str, description: str, rationale: str) -> str:
    """Hash path, normalized prose and sorted anchors; lines and badges never enter it."""
    normalized = [" ".join(text.strip().lower().split()) for text in (description, rationale)]
    anchors = "\n".join(sorted(extract_anchors(f"{description}\n{rationale}")))
    return hashlib.sha256("\n".join([path, normalized[0], anchors, normalized[1]]).encode()).hexdigest()


class ReviewEvent(StrEnum):
    """GitHub review event authorized by the caller."""

    COMMENT = "COMMENT"
    APPROVE = "APPROVE"


@dataclass(frozen=True)
class PRInfo:
    """Base repository posting target and immutable PR head.

    ``base_sha`` is the diff merge base; ``pr_base_sha`` is GitHub's base tip at lookup.
    ``head_repo`` (the fork holding the head commit) only affects the reviewed-commit link.
    """

    number: int
    head_sha: str
    base_sha: str
    base_ref: str
    head_ref: str
    owner: str
    repo: str
    url: str
    head_repo: str | None = None
    pr_base_sha: str | None = None

    @property
    def slug(self) -> str:
        return f"{self.owner}/{self.repo}"


class ReviewFinding(StrictModel):
    """One canonical finding: stable identity, cited location, prose and gate metadata."""

    path: str
    line: int | None
    title: str
    body: str
    severity: Severity | None = None
    confidence: str | None = None
    fingerprint: str
    item_uid: str | None = None
    source_uids: tuple[str, ...] = ()

    @classmethod
    def from_item(cls, item: dict[str, Any]) -> ReviewFinding | None:
        """Project a canonical item; one without a nonempty file path is not postable."""
        path, line = item.get("file"), item.get("line")
        if not isinstance(path, str) or not path:
            return None
        description = str(item.get("description", "")).strip()
        rationale = str(item.get("rationale", "")).strip()
        severity = normalize_severity(item.get("severity"))
        confidence = str(item.get("confidence", "")).strip().upper() or None
        body = [f"**Severity:** {severity}" if severity else "", f"**Confidence:** {confidence}" if confidence else "",
                rationale if rationale != description else ""]
        uid, sources = item.get("item_uid"), item.get("source_uids")
        return cls(path=path, line=line if type(line) is int else None, title=description,
                   body="\n\n".join(part for part in body if part), severity=severity, confidence=confidence,
                   fingerprint=compute_fingerprint(path, description, rationale),
                   item_uid=uid if isinstance(uid, str) else None,
                   source_uids=tuple(source for source in sources if isinstance(source, str))
                   if isinstance(sources, list) else ())

    @property
    def blocks_approval(self) -> bool:
        """Fail closed: only an explicit low severity lets an opted-in review approve."""
        return self.severity is not Severity.LOW


class InlineComment(StrictModel):
    """Posted on a changed head line; ``posted_line`` may differ from the cited line."""

    kind: Literal["inline"] = "inline"
    finding: ReviewFinding
    posted_line: int


class FileComment(StrictModel):
    """Posted as a file-level thread on a changed file without a usable line."""

    kind: Literal["file"] = "file"
    finding: ReviewFinding


class SummaryOnly(StrictModel):
    """Folded into the review body: the file is outside the diff or its thread failed."""

    kind: Literal["body"] = "body"
    finding: ReviewFinding


type FindingPlacement = Annotated[InlineComment | FileComment | SummaryOnly, Field(discriminator="kind")]


def placed_body(placement: FindingPlacement) -> str:
    """The finding body, noting once when an inline comment moved from a positive cited line."""
    body, line = placement.finding.body, placement.finding.line
    if (not isinstance(placement, InlineComment) or line is None or line <= 0
            or line == placement.posted_line or _PLACEMENT_NOTE in body):
        return body
    note = f"{_PLACEMENT_NOTE}{placement.posted_line}; reviewer cited line {line}."
    return f"{body}\n\n{note}" if body else note


def placement_entry(placement: FindingPlacement) -> dict[str, Any]:
    """The findings-artifact entry: raw fields, placement and posted line, never rendered comments."""
    finding = placement.finding
    return {"fingerprint": finding.fingerprint, "path": finding.path, "title": finding.title,
            "body": placed_body(placement),
            "severity": None if finding.severity is None else finding.severity.value, "confidence": finding.confidence,
            "placement": placement.kind,
            "line": placement.posted_line if isinstance(placement, InlineComment) else None}


def placement_from_entry(entry: dict[str, Any]) -> FindingPlacement:
    """Rebuild a validated artifact entry; its body already carries any relocation note."""
    finding = ReviewFinding(path=entry["path"], line=entry["line"], title=entry["title"], body=entry["body"],
                            severity=normalize_severity(entry["severity"]), confidence=entry["confidence"],
                            fingerprint=entry["fingerprint"])
    if entry["placement"] == "inline" and entry["line"] is not None:
        return InlineComment(finding=finding, posted_line=entry["line"])
    return FileComment(finding=finding) if entry["placement"] == "file" else SummaryOnly(finding=finding)


class PostedReview(StrictModel):
    kind: Literal["posted"] = "posted"
    review_url: str
    folded: int = 0


class NoPullRequest(StrictModel):
    kind: Literal["no-pr"] = "no-pr"


class NothingToPost(StrictModel):
    kind: Literal["nothing"] = "nothing"


class PublishFailed(StrictModel):
    kind: Literal["failed"] = "failed"
    reason: str


type PublishResult = PostedReview | NoPullRequest | NothingToPost | PublishFailed


class PhaseUsage(StrictModel):
    """One phase's billed usage; an unobserved dimension is None, never zero."""

    phase: str
    prompt: int | None = None
    completion: int | None = None
    cached: int | None = None
    cost: float | None = None


class RunUsageSummary(StrictModel):
    """The run's usage by phase, from the root ledger with completed forks folded once."""

    phases: tuple[PhaseUsage, ...] = ()

    @classmethod
    def from_ledger(cls, ledger: UsageLedger) -> RunUsageSummary:
        return cls(phases=tuple(PhaseUsage(phase=phase, prompt=share.prompt, completion=share.completion,
                                           cached=share.cached, cost=share.cost)
                                for phase, share in ledger.phases.items()))


# --- run info ----------------------------------------------------------------------------


def _hit(prompt: int, cached: int) -> str | None:
    return f"{round(100 * min(cached, prompt) / prompt)}%" if prompt > 0 and cached > 0 else None


def _cost(cost: float | None) -> str:
    return "—" if cost is None else "<$0.01" if 0 < cost < 0.01 else f"${max(cost, 0):.2f}"


def render_run_info(usage: RunUsageSummary) -> str:
    """The run's cost and tokens with a per-phase table; unobserved cost shows a dash, never zero."""
    footer = f"<sub>Generated by daydream v{daydream.__version__}</sub>"
    if not usage.phases:
        return f"{FALLBACK_RUN_INFO}\n\n{footer}"
    phases = usage.phases

    def total(name: str) -> int:
        return sum(max(getattr(phase, name) or 0, 0) for phase in phases)

    prompt, cached, completion = total("prompt"), total("cached"), total("completion")
    cost = None if any(phase.cost is None for phase in phases) else sum(phase.cost or 0 for phase in phases)
    hit = _hit(prompt, cached)
    tokens = f"{prompt:,} in" + (f" ({min(cached, prompt):,} cached, {hit} hit)" if hit else "")
    return "\n".join([
        f"- **Cost:** {_cost(cost)}", f"- **Tokens:** {tokens} → {completion:,} out", "",
        "| Phase | Input (cached) | Output | Cost |", "|---|---|---|---|", *map(_phase_row, phases), "", footer])


def _phase_row(phase: PhaseUsage) -> str:
    prompt = max(phase.prompt or 0, 0)
    hit = _hit(prompt, max(phase.cached or 0, 0))
    return (f"| {phase.phase.replace('_', ' ').title()} | {prompt:,}{f' ({hit})' if hit else ''} | "
            f"{max(phase.completion or 0, 0):,} | {_cost(phase.cost)} |")


def usage_from_documents(documents: Iterable[dict[str, Any]], prices: dict[str, ModelPrice]) -> RunUsageSummary:
    """Fold evidence-document views' agent-step usage by Daydream phase, one document at a time.

    A step without a recorded cost is priced from its (or the document's) model; unpriced stays unknown.
    """
    ledger = UsageLedger()
    for document in documents:
        for step in document["steps"]:
            phase, metrics = (step.get("extra") or {}).get("daydream_phase"), step.get("metrics")
            if step.get("source") == "agent" and isinstance(phase, str) and metrics:
                _charge_step(ledger, phase, step, step.get("model_name") or document["agent"].get("model_name"),
                             prices)
    return RunUsageSummary.from_ledger(ledger)


def _charge_step(ledger: UsageLedger, phase: str, step: dict[str, Any], model: str | None,
                 prices: dict[str, ModelPrice]) -> None:
    metrics = step["metrics"]
    prompt = max(metrics.get("prompt_tokens") or 0, 0)
    completion = max(metrics.get("completion_tokens") or 0, 0)
    cached = min(max(metrics.get("cached_tokens") or 0, 0), prompt)
    cost = metrics.get("cost_usd")
    if cost is None and model:
        when = parse_iso_timestamp(step["timestamp"]).date() if step.get("timestamp") else None
        cost = compute_cost_from_totals(model, total_input_tokens=prompt, cached_input_tokens=cached,
                                        output_tokens=completion, prices=prices, effective_date=when)
    ledger.charge(phase=phase, prompt_tokens=prompt, completion_tokens=completion, cached_tokens=cached,
                  cost_usd=cost)


def live_usage() -> RunUsageSummary:
    """The active run's usage: its root ledger, completed forks folded once."""
    recorder = get_current_recorder()
    while recorder is not None and recorder.parent is not None:
        recorder = recorder.parent
    return RunUsageSummary() if recorder is None else RunUsageSummary.from_ledger(recorder.usage)


_logger = logging.getLogger(__name__)
_SEVERITY_EMOJI = {"high": "⚠️", "medium": "🔵", "low": "💡"}


# --- rendering ---------------------------------------------------------------------------


@dataclass(frozen=True)
class FindingRenderContext:
    """Where the finding renders: ``inline``, ``file_level`` or ``summary``."""

    placement: str


@dataclass(frozen=True)
class SummaryFinding:
    """A body-only finding and its host-rendered block, which already carries its marker."""

    finding: ReviewFinding
    body_block: str


@dataclass(frozen=True)
class SummaryContext:
    """Summary-renderer input with optional host-grounded diagram blocks."""

    findings: tuple[SummaryFinding, ...]
    review_info: str
    diagrams: str | None = None


def default_render_finding(finding: ReviewFinding, ctx: FindingRenderContext) -> str:
    """The finding's human block; the host adds identity markers and the footer."""
    emoji = _SEVERITY_EMOJI.get(finding.severity or "", "")
    bold = ctx.placement != "inline" or bool(finding.title)
    header = f"{emoji + ' ' if emoji else ''}**{finding.title}**" if bold else ""
    tags = " · ".join(bit for bit in (finding.severity and f"severity: `{finding.severity}`",
                                      finding.confidence and f"confidence: `{finding.confidence}`") if bit)
    header = f"{header} | {tags}" if header and tags else header or tags
    if ctx.placement == "summary":
        return header + (f"\n\n{finding.body}\n" if finding.body else "")
    return "\n\n".join(part for part in (header, finding.body) if part)


def default_render_summary(ctx: SummaryContext) -> str:
    """Body-only findings grouped by file, diagrams, then run details."""
    grouped: dict[str, list[str]] = {}
    for entry in ctx.findings:
        grouped.setdefault(entry.finding.path, []).append(entry.body_block)
    section = "\n".join(["<details>", f"<summary>Additional findings ({len(ctx.findings)})</summary>",
                         *(f"\n#### `{path}` ({len(blocks)})\n\n" + "\n\n---\n\n".join(blocks)
                           for path, blocks in grouped.items()), "\n</details>"]) if ctx.findings else ""
    return "\n\n".join(part for part in (section, ctx.diagrams, ctx.review_info) if part)


@dataclass(frozen=True)
class ReviewRenderers:
    """Comment renderers; a failing or empty custom renderer falls back to the built-in one."""

    finding: Callable[[ReviewFinding, FindingRenderContext], str] = default_render_finding
    summary: Callable[[SummaryContext], str] = default_render_summary

    def _safe(self, render: Callable[[], object], fallback: Callable[[], str], label: str) -> str:
        try:
            result = render()
        except Exception as exc:  # noqa: BLE001 - any custom renderer error degrades to the default
            _logger.warning("%s renderer failed (%s); using default", label, exc)
            return fallback()
        if not isinstance(result, str) or not result:
            _logger.warning("%s renderer failed (returned %r); using default", label, result)
            return fallback()
        return result

    def render_finding(self, placement: FindingPlacement, kind: str) -> str:
        finding = placement.finding.model_copy(update={"body": placed_body(placement)})
        ctx = FindingRenderContext(kind)
        label = "builtin 'finding'" if self.finding is default_render_finding else "custom 'finding'"
        return self._safe(lambda: self.finding(finding, ctx), lambda: default_render_finding(finding, ctx), label)

    def comment_body(self, placement: FindingPlacement) -> str:
        """A thread body with the host-owned footer and finding marker."""
        kind = "inline" if isinstance(placement, InlineComment) else "file_level"
        rendered = self.render_finding(placement, kind)
        return f"{rendered}\n\n{DAYDREAM_FOOTER}\n\n{finding_marker(placement.finding.fingerprint)}".strip()

    def summary_body(self, ctx: SummaryContext) -> str:
        return self._safe(lambda: self.summary(ctx), lambda: default_render_summary(ctx), "custom 'summary'")


DEFAULT_RENDERERS = ReviewRenderers()
