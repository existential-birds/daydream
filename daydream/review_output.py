"""Present a sealed committed review: the report, its summary, one-line outcomes and GitHub diagnostics.

The summary reads only the sealed result, the config-resolved phase settings and the recorder's
host-retained evidence; it never calls a model. A value that was not recorded is ``null``, never ``0``.
"""
from __future__ import annotations

import html
import re
from collections import Counter
from typing import TYPE_CHECKING, Annotated, Literal

from pydantic import ConfigDict, Field

import daydream
from daydream import clock
from daydream.backends.pi_hosted import HostedPhase
from daydream.evidence.models import DaydreamPhase, LifecycleStatus
from daydream.json_utils import atomic_write_bytes, atomic_write_json
from daydream.redaction import redact_structured_text
from daydream.repo_config import StrictModel
from daydream.retry import FailureClass
from daydream.review_budget import BUDGET_REASON_CODES, ReasonCode
from daydream.review_diagram import DiagramResult, SequenceDiagram
from daydream.review_enrichment_models import (
    BuiltChangeSummary,
    ChangeSummaryResult,
    ConfidenceResult,
    RatedRisk,
    RiskResult,
    ScoredConfidence,
    UnavailableChangeSummary,
    UnratedRisk,
    UnscoredConfidence,
)
from daydream.review_result import JsonObject, TerminalResult, validate_terminal_result
from daydream.review_telemetry import (
    USAGE_KEYS as _USAGE,
    RuntimeTelemetry,
    build_runtime_telemetry,
    usage_values,
)

if TYPE_CHECKING:
    from collections.abc import Callable, Iterable, Mapping
    from datetime import datetime
    from pathlib import Path

    from daydream.artifacts.session import ArtifactSession
    from daydream.committed_review_model import AttemptRecord, Claim, HostStop, SealedReview
    from daydream.evidence.recorder import EvidenceRecorder
    from daydream.run_spec import ModelPolicy

#: Each configuration phase users set (``[phases.review]``, ``[phases.arbiter]``) and the evidence phase of its work.
SUMMARY_PHASES = {"review": DaydreamPhase.REVIEW, "arbiter": DaydreamPhase.CHALLENGE}
# The [pipeline] profile keys that raise the allowance behind each exhaustion reason; the wall caps the time.
_ALLOWANCE_KEYS = {"host_wall_budget_exhaustion": ("reviewer_investigation_budget_s", "review_wall_budget_s"),
                   "host_tool_budget_exhaustion": ("reviewer_tool_call_budget",)}
_STATUSES = frozenset(LifecycleStatus)
type _Count = Annotated[int, Field(ge=0)] | None
UNREADABLE_FINDINGS_LINE = "The findings could not be read after the review; the sealed result keeps them."


def _code(value: object) -> str:
    return "<code>" + html.escape(str(value)) + "</code>"


def allowance_sentence(reason_codes: Iterable[str], code: Callable[[object], str] = _code) -> str:
    """Name the profile keys that raise a spent allowance; empty when none was spent."""
    reasons = set(reason_codes)
    keys = [code(key) for reason, names in _ALLOWANCE_KEYS.items() if reason in reasons for key in names]
    if not keys:
        return ""
    return ("The review used up its allowance before it finished; raise " + " and ".join(keys)
            + f" under {code('[pipeline]')} in the review profile. The review multiplies "
            + f"{code('reviewer_tool_call_budget')} and {code('reviewer_investigation_budget_s')} by the "
            + f"{code('scale')} its {code('settings.limits')} record"
            + (f"; {code('review_wall_budget_s')} caps the whole review and grows with the diff in the "
               "default profile only." if "host_wall_budget_exhaustion" in reasons else "."))


def confidence_sentence(confidence: ConfidenceResult, *, detail: bool = True) -> str:
    match confidence:
        case UnscoredConfidence(reason=reason):
            return f"Confidence: unscored ({reason})."
        case ScoredConfidence(score=score, rationale=rationale, scorer=scorer):
            suffix = f" {rationale} Scorer: {scorer.id} v{scorer.version}." if detail else ""
            return f"Confidence: {score}/5.{suffix}"


def risk_sentence(risk: RiskResult, *, detail: bool = True) -> str:
    """One sentence; empty when risk was not requested."""
    match risk:
        case UnratedRisk(reason="not_requested"):
            return ""
        case UnratedRisk(reason=reason):
            return f"Risk: unrated ({reason})."
        case RatedRisk(level=level, rationale=rationale, scorer=scorer):
            return f"Risk: {level}." + (f" {rationale} Scorer: {scorer.id} v{scorer.version}." if detail else "")


def render_change_summary_section(summary: ChangeSummaryResult) -> str:
    """A built change summary as a standalone escaped-HTML section; empty when unavailable."""
    match summary:
        case UnavailableChangeSummary():
            return ""
        case BuiltChangeSummary(more_files=more):
            rows = [f"<tr><td>{_code(row.path)}</td><td>"
                    f"{'binary' if row.binary else f'+{row.added_lines} / -{row.removed_lines}'}</td>"
                    f"<td>{html.escape(row.description)}</td></tr>" for row in summary.files]
            return "\n".join([
                "## Change summary", "", f"<p>{html.escape(summary.overview)}</p>", "<ul>",
                *(f"<li>{html.escape(bullet)}</li>" for bullet in summary.key_changes), "</ul>", "<table>",
                "<tr><th>File</th><th>Changes</th><th>Description</th></tr>", *rows, "</table>",
                *([f"<p><em>And {more} more file{'' if more == 1 else 's'} changed.</em></p>"] if more else [])])


def render_diagram_section(diagram: DiagramResult) -> str:
    """A sealed sequence diagram as a Mermaid block; the host rendered it with sanitized labels."""
    if not isinstance(diagram, SequenceDiagram):
        return ""
    return "\n".join(["## Sequence diagram", "", "```mermaid", diagram.mermaid, "```"])


def _claim_lines(claim: Claim) -> list[str]:
    payload = claim.payload
    location = ":".join(_code(value) for value in (payload.file, payload.line) if value is not None)
    lines = [f"### {claim.id}. {claim.title}", "", f"Location: {location}.", "", f"**Severity:** {payload.severity}",
             *([] if payload.rule_id is None else ["", f"**Rule:** {_code(payload.rule_id)}"]),
             "", payload.claim, "", f"**Trigger:** {payload.trigger}", "", f"**Consequence:** {payload.consequence}",
             "", f"**Supporting grounds:** {payload.grounds}"]
    for verdict in claim.verdicts:
        lines.extend(["", f"Challenge {_code(verdict.verdict)} for revision {_code(verdict.revision)}:", "",
                      verdict.grounds])
    return lines


def render_committed_review(sealed: SealedReview) -> str:
    """Present retained claims without treating an empty list as completed work."""
    terminal, subject = sealed.terminal_result, sealed.subject
    reasons = [str(reason) for reason in terminal.reason_codes]
    files = {target.target_id: target.file for target in sealed.targets}
    lines = ["# Review", "", "## Review outcome", "", f"Analysis: {_code(terminal.analysis_state)}.",
             confidence_sentence(sealed.confidence), *filter(None, [risk_sentence(sealed.risk)]),
             f"Run: {_code(sealed.run_id)}; planned work: {_code(sealed.planned_work_id)}.",
             f"Captured head: {_code(subject.head_sha)}; merge base: {_code(subject.merge_base_sha)}.",
             f"Captured diff: {_code(subject.diff_key)}."]
    for status, label in (("host_binary", "Decided by the host as binary changes with no text content: "),
                          ("host_non_behavioral", "Decided by the host as deterministic non-behavioral changes: "),
                          ("host_cached_unchanged", "Reused by the host from verified unchanged prior review: "),
                          ("system1_skipped", "Triaged by host System 1 as non-behavioral changes: ")):
        if decided := dict.fromkeys(files[t] for t, d in sealed.decisions.items() if d.status == status):
            lines.append(label + ", ".join(map(_code, decided)) + ".")
    if reasons:
        lines.append("Unfinished work: " + ", ".join(map(_code, reasons)) + ".")
    lines.extend(filter(None, [allowance_sentence(reasons)]))
    for section in filter(None, [render_change_summary_section(sealed.change_summary),
                                 render_diagram_section(sealed.diagram)]):
        lines.extend(["", section])
    lines.extend(["", "## Findings", "", *([] if sealed.findings else ["No confirmed findings."])])
    for claim in sealed.findings:
        lines.extend(_claim_lines(claim))
    for heading, disposition in (("Unresolved concerns", "unresolved"), ("Rejected concerns", "rejected")):
        concerns = [claim for claim in sealed.claims if claim.disposition == disposition]
        lines.extend(["", f"## {heading}", ""] if concerns else [])
        for claim in concerns:
            lines.extend(_claim_lines(claim))
    return "\n".join(lines) + "\n"


class _PhaseSummary(StrictModel):
    backend: str | None
    provider: str | None = None
    model: str | None
    reasoning_effort: str | None
    prompt_tokens: _Count
    cached_tokens: _Count
    completion_tokens: _Count
    reasoning_tokens: _Count
    cache_write_tokens: _Count
    cost_usd: Annotated[float, Field(ge=0)] | None
    wall_seconds: Annotated[float, Field(ge=0)] | None


class _HostedPhaseSummary(StrictModel):
    provider: Annotated[str, Field(min_length=1)]
    model: Annotated[str, Field(min_length=1)]
    reasoning_effort: Annotated[str, Field(min_length=1)]


type _ContextText = Annotated[str, Field(max_length=512)]


class AuthorReported(StrictModel):
    source: Literal["pull_request_body"]
    head_sha: _ContextText | None
    body: Annotated[str, Field(max_length=4096)]
    truncated: bool


class Verification(StrictModel):
    status: Literal["available", "unproduced", "failed"]
    value: Annotated[JsonObject, Field(max_length=16)] | None
    omitted_artifacts: Annotated[list[_ContextText], Field(max_length=16)] = Field(default_factory=list)


class ReviewContext(StrictModel):
    """Recorded verification artifacts and the author's own PR description, never certified by the review."""

    verification: Verification
    author_reported: AuthorReported | None


class ReviewSummary(StrictModel):
    """One small summary of a sealed review; only this ``schema_version`` validates."""

    schema_version: Literal[2] = 2
    run_id: Annotated[str, Field(min_length=1)]
    result_schema_version: Literal[3] = 3
    daydream_version: Annotated[str, Field(min_length=1)]
    profile: dict[Literal["name", "source_kind", "digest"], str | None]
    terminal: JsonObject
    counts: JsonObject
    budget_stops: dict[ReasonCode, Annotated[int, Field(ge=1)]]
    retries: JsonObject
    phases: dict[Literal["review", "arbiter"], _PhaseSummary]
    hosted_phases: dict[HostedPhase, _HostedPhaseSummary] | None = None
    runtime_telemetry: RuntimeTelemetry


class _PhaseEvent(StrictModel):
    model_config = ConfigDict(extra="ignore", frozen=True, strict=True)
    phase: str
    event: Literal["phase_start", "phase_end"]
    session_id: Annotated[str, Field(min_length=1)]
    scope_id: Annotated[str, Field(min_length=1)]
    timestamp: str
    status: str | None = None


def _phase_intervals(events: Iterable[object], phase: str) -> list[tuple[datetime, datetime]]:
    """Pair each identified scope's single ``phase_start`` with its single well-formed ``phase_end``."""
    pairs: dict[tuple[str, str], tuple[list[datetime], list[datetime]]] = {}
    for raw in events:
        try:
            event = _PhaseEvent.model_validate(raw)
            stamp = clock.parse_iso_timestamp(event.timestamp)
        except ValueError:  # Malformed events, timestamps included, leave their scope unpaired.
            continue
        if event.phase == phase and (event.event == "phase_start" or event.status in _STATUSES):
            pairs.setdefault((event.session_id, event.scope_id), ([], []))[event.event == "phase_end"].append(stamp)
    return [(starts[0], ends[0]) for starts, ends in pairs.values()
            if len(starts) == len(ends) == 1 and starts[0] <= ends[0]]


def phase_wall_seconds(events: Iterable[object], phase: str) -> float | None:
    """Seconds covered by the union of *phase*'s closed intervals; ``None`` without one."""
    total, current = 0.0, None
    for start, end in sorted(_phase_intervals(events, phase)):
        if current is not None and start <= current[1]:
            current = (current[0], max(current[1], end))
            continue
        if current is not None:
            total += (current[1] - current[0]).total_seconds()
        current = (start, end)
    return None if current is None else round(total + (current[1] - current[0]).total_seconds(), 3)


def _hosted_phases(sealed: SealedReview) -> dict[str, object] | None:
    policy = sealed.settings.get("hosted_policy")
    phases = policy.get("phases") if isinstance(policy, dict) else None
    return dict(phases) if isinstance(phases, dict) else None


def _phases(models: ModelPolicy, recorder: EvidenceRecorder | None,
            hosted: Mapping[str, object] | None, walls: Mapping[str, float | None]) -> dict[str, object]:
    resolved, phases = models.phase_settings(SUMMARY_PHASES), dict[str, object]()
    hosted_keys = {"review": "discovery", "arbiter": "challenge"}
    root = recorder
    while root is not None and root.parent is not None:
        root = root.parent
    root_ledger = None if root is None else root.usage
    for name, phase in SUMMARY_PHASES.items():
        ledger = None if root_ledger is None or phase not in root_ledger.phases else root_ledger.phases[phase]
        usage = usage_values(ledger)
        spec = None if hosted is None else hosted.get(hosted_keys[name])
        provider = spec.get("provider") if isinstance(spec, dict) else None
        phases[name] = {**resolved[name], "provider": provider, **{key: usage[key] for key in _USAGE},
                        "wall_seconds": walls[name]}
    return phases


def build_review_summary(sealed: SealedReview, *, models: ModelPolicy, recorder: EvidenceRecorder | None,
                         delivered: int) -> ReviewSummary:
    """Summarize a sealed result; without a recorder, evidence-derived values are ``null``."""
    settings, terminal = sealed.settings, sealed.terminal_result
    statuses = Counter(decision.status for decision in sealed.decisions.values())
    dispositions = Counter(claim.disposition for claim in sealed.claims)
    entries: list[AttemptRecord | HostStop] = [*sealed.attempts, *sealed.host_stops]
    stops = Counter(entry.stop.code for entry in entries
                    if entry.stop is not None and entry.stop.code in BUDGET_REASON_CODES)
    events = [] if recorder is None else recorder.phase_event_summaries()
    walls = {name: phase_wall_seconds(events, phase) for name, phase in SUMMARY_PHASES.items()}
    retried = None if recorder is None else Counter(
        str(FailureClass(str(summary["retry_failure_class"]))) for summary in recorder.invocation_summaries()
        if summary.get("phase") in SUMMARY_PHASES.values() and "retry_failure_class" in summary)
    policy = settings.get("assignment_policy")
    hosted = _hosted_phases(sealed)
    return ReviewSummary.model_validate({
        "run_id": sealed.run_id, "daydream_version": daydream.__version__,
        "phases": _phases(models, recorder, hosted, walls), "hosted_phases": hosted,
        "profile": {"name": settings.get("profile_name"), "source_kind": settings.get("profile_source"),
                    "digest": settings.get("profile_digest")},
        "terminal": terminal.model_dump(mode="json", include={"analysis_state", "pipeline_state", "reason_codes"}),
        "counts": {"assignments": policy.get("planned_assignments") if isinstance(policy, dict) else None,
                   "targets": {"planned": len(sealed.targets), "reviewed": statuses["reviewed"],
                               "not_reviewed": statuses["not_reviewed"],
                               **{status: statuses[status] for status in (
                                   "host_binary", "host_non_behavioral", "host_cached_unchanged", "system1_skipped")}},
                   "claims": {"proposed": len(sealed.claims),
                              **{key: dispositions[key] for key in (
                                  "confirmed", "rejected", "unresolved", "duplicate")}},
                   "findings": {"confirmed": len(sealed.findings), "delivered": delivered}},
        "budget_stops": {str(code): count for code, count in stops.items()},
        "retries": {"total": None if retried is None else retried.total(),
                    "by_reason": None if retried is None else dict(retried)},
        "runtime_telemetry": build_runtime_telemetry(sealed, recorder, events, walls, statuses["system1_skipped"]),
    }, strict=False)


def write_committed_review_output(session: ArtifactSession | None, sealed: SealedReview, *, report_path: Path,
                                  result_path: Path, summary: ReviewSummary, summary_path: Path) -> None:
    """Stage the report, the sealed result, then its summary; an owning session supplies final publication."""
    if session is not None and sealed.run_id != session.session_id:
        raise ValueError("committed review output differs from its artifact run")
    atomic_write_bytes(report_path, render_committed_review(sealed).encode("utf-8"))
    atomic_write_json(result_path, sealed.to_dict(), trailing_newline=True)
    atomic_write_json(summary_path, summary.model_dump(mode="json"), trailing_newline=True)


def findings_line(terminal: Mapping[str, object] | None, count: int) -> str:
    """Count the findings, or say that an unusable items projection left none to count."""
    if terminal is not None and not terminal.get("projection_valid", True):
        return UNREADABLE_FINDINGS_LINE
    return f"Confirmed findings: {count}." if count else "No confirmed findings."


def render_github_review_context(terminal: Mapping[str, object] | None, *,
                                 review_warnings: tuple[str, ...] = ()) -> str:
    """Bounded GitHub diagnostics for an unfinished review; detailed evidence stays in local reports."""
    result = None if terminal is None else validate_terminal_result(terminal)
    warnings = dict.fromkeys(review_warnings)
    if result is not None and result.analysis_state == "complete" and not warnings:
        return ""
    heading = "Review completeness unavailable" if result is None else (
        "Review incomplete" if result.analysis_state == "complete" else f"Review {result.analysis_state}")
    lines = [f"⚠️ **{heading}.**", *_diagnostics(result, warnings)]
    if result is not None and (sentence := allowance_sentence(result.reason_codes)):
        lines.append(sentence)
    return "\n\n".join(lines)


def _diagnostics(result: TerminalResult | None, warnings: dict[str, None]) -> list[str]:
    """Each unfinished phase leads, as its caller's own warning when there is one, so none is clipped."""
    unreadable = result is not None and not result.projection_valid
    unfinished = {} if result is None else {name: o for name, o in result.phases.items() if o.status != "complete"}
    diagnostics: dict[str, None] = {}
    for name, outcome in unfinished.items():
        diagnostic = next((warning for warning in warnings if warning.startswith(f"{name}: ")),
                          f"{name}: " + ", ".join(r.replace("_", " ") for r in outcome.reason_codes))
        diagnostics[diagnostic] = None
        warnings.pop(diagnostic, None)
    notices = [*diagnostics, *warnings]
    lines = [UNREADABLE_FINDINGS_LINE] * unreadable + [f"- {_text(notice)}" for notice in notices[:8]]
    if len(notices) > 8:
        lines.append(f"- {len(notices) - 8} additional notices; see run artifacts.")
    if result is not None and result.analysis_state != "complete" and not unfinished and not unreadable:
        lines.append("Review did not finish; see run artifacts.")
    return lines


def render_review_run_id(terminal: Mapping[str, object]) -> str:
    """Render an already-validated run identity without letting it escape its fence."""
    run_id = redact_structured_text(str(terminal["run_id"]))[:512].replace("\r", " ").replace("\n", " ")
    fence = "`" * max(3, max((len(m.group()) for m in re.finditer(r"`+", run_id)), default=0) + 1)
    return f"Run:\n{fence}text\n{run_id}\n{fence}"


def _text(value: object, limit: int = 512) -> str:
    text = redact_structured_text(str(value))
    return html.escape(text[:limit] + (" [clipped]" if len(text) > limit else "")).replace("\n", "&#10;")

