"""Present a sealed committed review: the report, its summary, one-line outcomes and GitHub diagnostics.

The summary reads only the sealed result, the config-resolved phase settings and the recorder's
host-retained evidence; it never calls a model. A value that was not recorded is ``null``, never ``0``.
"""
from __future__ import annotations

import html
import re
from collections import Counter
from typing import TYPE_CHECKING, Annotated, Any, Literal, assert_never

from pydantic import Field

import daydream
from daydream.clock import parse_iso_timestamp
from daydream.committed_review_model import (
    AttemptRecord,
    BuiltChangeSummary,
    ChangeSummaryResult,
    Claim,
    ConfidenceResult,
    HostStop,
    RatedRisk,
    RiskResult,
    ScoredConfidence,
    SealedReview,
    UnavailableChangeSummary,
    UnratedRisk,
    UnscoredConfidence,
)
from daydream.evidence.models import DaydreamPhase, LifecycleStatus
from daydream.json_utils import atomic_write_bytes, atomic_write_json
from daydream.redaction import redact_structured_text
from daydream.repo_config import StrictModel
from daydream.retry import FailureClass
from daydream.review_budget import BUDGET_REASON_CODES, ReasonCode
from daydream.review_result import validate_terminal_result

if TYPE_CHECKING:
    from collections.abc import Callable, Iterable, Mapping
    from datetime import datetime
    from pathlib import Path

    from daydream.artifacts.session import ArtifactSession
    from daydream.evidence.recorder import EvidenceRecorder
    from daydream.run_spec import ModelPolicy

#: Each configuration phase users set (``[phases.review]``, ``[phases.arbiter]``) and the evidence phase of its work.
SUMMARY_PHASES = {"review": DaydreamPhase.REVIEW, "arbiter": DaydreamPhase.CHALLENGE}
# The [pipeline] profile keys that raise the allowance behind each exhaustion reason; the wall caps the time.
_ALLOWANCE_KEYS = {"host_wall_budget_exhaustion": ("reviewer_investigation_budget_s", "review_wall_budget_s"),
                   "host_tool_budget_exhaustion": ("reviewer_tool_call_budget",)}
_USAGE = ("prompt_tokens", "cached_tokens", "completion_tokens", "cost_usd")
type _Count = Annotated[int, Field(ge=0)] | None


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
        case _:
            assert_never(confidence)


def risk_sentence(risk: RiskResult, *, detail: bool = True) -> str:
    """One sentence; empty when risk was not requested."""
    match risk:
        case UnratedRisk(reason="not_requested"):
            return ""
        case UnratedRisk(reason=reason):
            return f"Risk: unrated ({reason})."
        case RatedRisk(level=level, rationale=rationale, scorer=scorer):
            return f"Risk: {level}." + (f" {rationale} Scorer: {scorer.id} v{scorer.version}." if detail else "")
        case _:
            assert_never(risk)


def render_change_summary_section(summary: ChangeSummaryResult) -> str:
    """A built change summary as a standalone escaped-HTML section; empty when unavailable."""
    match summary:
        case UnavailableChangeSummary():
            return ""
        case BuiltChangeSummary():
            rows = [f"<tr><td>{_code(row.path)}</td><td>"
                    f"{'binary' if row.binary else f'+{row.added_lines} / -{row.removed_lines}'}</td>"
                    f"<td>{html.escape(row.description)}</td></tr>" for row in summary.files]
            more = summary.more_files
            return "\n".join([
                "## Change summary", "", f"<p>{html.escape(summary.overview)}</p>", "<ul>",
                *(f"<li>{html.escape(bullet)}</li>" for bullet in summary.key_changes), "</ul>", "<table>",
                "<tr><th>File</th><th>Changes</th><th>Description</th></tr>", *rows, "</table>",
                *([f"<p><em>And {more} more file{'' if more == 1 else 's'} changed.</em></p>"] if more else [])])
        case _:
            assert_never(summary)


def _claim_lines(claim: Claim) -> list[str]:
    payload = claim.payload
    location = ":".join(_code(value) for value in (payload.file, payload.line) if value is not None)
    lines = [f"### {claim.id}. {claim.title}", "", f"Location: {location}.", "", f"**Severity:** {payload.severity}",
             "", payload.claim]
    for value, label in ((payload.trigger, "Trigger"), (payload.consequence, "Consequence"),
                         (payload.grounds, "Supporting grounds")):
        lines.extend(["", f"**{label}:** {value}"])
    for verdict in claim.verdicts:
        lines.extend(["", f"Challenge {_code(verdict.verdict)} for revision {_code(verdict.revision)}:", "",
                      verdict.grounds])
    return lines


def render_committed_review(sealed: SealedReview) -> str:
    """Present retained claims without treating an empty list as completed work."""
    terminal, subject = sealed.terminal_result, sealed.subject
    reasons = [str(reason) for reason in terminal.reason_codes]
    files = {target.target_id: target.file for target in sealed.targets}
    by_status = {status: list(dict.fromkeys(files[t] for t, d in sealed.decisions.items() if d.status == status))
                 for status in ("host_binary", "system1_skipped")}
    lines = ["# Review", "", "## Review outcome", "", f"Analysis: {_code(terminal.analysis_state)}.",
             confidence_sentence(sealed.confidence), *filter(None, [risk_sentence(sealed.risk)]),
             f"Run: {_code(sealed.run_id)}; planned work: {_code(sealed.planned_work_id)}.",
             f"Captured head: {_code(subject.head_sha)}; merge base: {_code(subject.merge_base_sha)}.",
             f"Captured diff: {_code(subject.diff_key)}."]
    for status, label in (("host_binary", "Decided by the host as binary changes with no text content: "),
                          ("system1_skipped", "Triaged by host System 1 as non-behavioral changes: ")):
        if by_status[status]:
            lines.append(label + ", ".join(map(_code, by_status[status])) + ".")
    if reasons:
        lines.append("Unfinished work: " + ", ".join(map(_code, reasons)) + ".")
    lines.extend(filter(None, [allowance_sentence(reasons)]))
    if section := render_change_summary_section(sealed.change_summary):
        lines.extend(["", section])
    lines.extend(["", "## Findings", ""])
    if not sealed.findings:
        lines.append("No confirmed findings.")
    for claim in sealed.findings:
        lines.extend(_claim_lines(claim))
    for heading, disposition in (("Unresolved concerns", "unresolved"), ("Rejected concerns", "rejected")):
        concerns = [claim for claim in sealed.claims if claim.disposition == disposition]
        if concerns:
            lines.extend(["", f"## {heading}", ""])
        for claim in concerns:
            lines.extend(_claim_lines(claim))
    return "\n".join(lines) + "\n"


class _PhaseSummary(StrictModel):
    backend: str | None
    model: str | None
    reasoning_effort: str | None
    prompt_tokens: _Count
    cached_tokens: _Count
    completion_tokens: _Count
    cost_usd: Annotated[float, Field(ge=0)] | None
    wall_seconds: Annotated[float, Field(ge=0)] | None


type _ContextText = Annotated[str, Field(max_length=512)]


class AuthorReported(StrictModel):
    source: Literal["pull_request_body"]
    head_sha: _ContextText | None
    body: Annotated[str, Field(max_length=4096)]
    truncated: bool


class Verification(StrictModel):
    status: Literal["available", "unproduced", "failed"]
    value: Annotated[dict[str, Any], Field(max_length=16)] | None
    omitted_artifacts: Annotated[list[_ContextText], Field(max_length=16)] = Field(default_factory=list)


class ReviewContext(StrictModel):
    """Recorded verification artifacts and the author's own PR description, never certified by the review."""

    verification: Verification
    author_reported: AuthorReported | None


class ReviewSummary(StrictModel):
    """One small summary of a sealed review; only this ``schema_version`` validates."""

    schema_version: Literal[1] = 1
    run_id: Annotated[str, Field(min_length=1)]
    result_schema_version: Literal[1] = 1
    daydream_version: Annotated[str, Field(min_length=1)]
    profile: dict[Literal["name", "source_kind", "digest"], str | None]
    terminal: dict[str, Any]
    counts: dict[str, Any]
    budget_stops: dict[ReasonCode, Annotated[int, Field(ge=1)]]
    retries: dict[str, Any]
    phases: dict[Literal["review", "arbiter"], _PhaseSummary]


def _phase_intervals(events: Iterable[Any], phase: str) -> list[tuple[datetime, datetime]]:
    """Pair each identified scope's single ``phase_start`` with its single well-formed ``phase_end``."""
    statuses = {status.value for status in LifecycleStatus}
    pairs: dict[tuple[str, str], dict[str, list[datetime]]] = {}
    for event in events:
        if not isinstance(event, dict) or event.get("phase") != phase:
            continue
        kind, session_id, scope_id = event.get("event"), event.get("session_id"), event.get("scope_id")
        if (kind not in {"phase_start", "phase_end"} or not isinstance(session_id, str) or not session_id
                or not isinstance(scope_id, str) or not scope_id
                or (kind == "phase_end" and event.get("status") not in statuses)):
            continue
        bucket = pairs.setdefault((session_id, scope_id), {"phase_start": [], "phase_end": []})
        try:
            bucket[kind].append(parse_iso_timestamp(event["timestamp"]))
        except (AttributeError, KeyError, ValueError):
            continue  # A malformed timestamp leaves the scope unpaired.
    return [(pair["phase_start"][0], pair["phase_end"][0]) for pair in pairs.values()
            if len(pair["phase_start"]) == len(pair["phase_end"]) == 1
            and pair["phase_start"][0] <= pair["phase_end"][0]]


def phase_wall_seconds(events: Iterable[Any], phase: str) -> float | None:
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


def build_review_summary(sealed: SealedReview, *, models: ModelPolicy, recorder: EvidenceRecorder | None,
                         delivered: int) -> ReviewSummary:
    """Summarize a sealed result; without a recorder, evidence-derived values are ``null``."""
    settings, terminal = sealed.settings, sealed.terminal_result
    statuses = Counter(decision.status for decision in sealed.decisions.values())
    dispositions = Counter(claim.disposition for claim in sealed.claims)
    entries: list[AttemptRecord | HostStop] = [*sealed.attempts, *sealed.host_stops]
    stops = Counter(entry.stop.code for entry in entries
                    if entry.stop is not None and entry.stop.code in BUDGET_REASON_CODES)
    retried = [] if recorder is None else [
        summary["retry_failure_class"] for summary in recorder.invocation_summaries()
        if summary.get("phase") in SUMMARY_PHASES.values() and "retry_failure_class" in summary]
    events = [] if recorder is None else recorder.phase_event_summaries()
    resolved = models.phase_settings(SUMMARY_PHASES)
    phases = {}
    for name, phase in SUMMARY_PHASES.items():
        usage = {} if recorder is None or phase not in recorder.usage.phases else recorder.usage.phases[phase].usage()
        phases[name] = _PhaseSummary.model_validate({**resolved[name], **{key: usage.get(key) for key in _USAGE},
                                                     "wall_seconds": phase_wall_seconds(events, phase)}, strict=False)
    return ReviewSummary(
        run_id=sealed.run_id, daydream_version=daydream.__version__, phases=phases,  # type: ignore[arg-type]
        profile={"name": settings.get("profile_name"), "source_kind": settings.get("profile_source"),
                 "digest": settings.get("profile_digest")},
        terminal=terminal.model_dump(mode="json", include={"analysis_state", "pipeline_state", "reason_codes"}),
        counts={"assignments": (settings.get("assignment_policy") or {}).get("planned_assignments"),
                "targets": {"planned": len(sealed.targets), "reviewed": statuses["reviewed"],
                            "not_reviewed": statuses["not_reviewed"]},
                "claims": {"proposed": len(sealed.claims),
                           **{key: dispositions[key] for key in ("confirmed", "rejected", "unresolved")}},
                "findings": {"confirmed": len(sealed.findings), "delivered": delivered}},
        budget_stops={ReasonCode(code): count for code, count in stops.items()},
        retries={"total": None if recorder is None else len(retried),
                 "by_reason": None if recorder is None else {FailureClass(c): n for c, n in Counter(retried).items()}})


def write_committed_review_output(session: ArtifactSession | None, sealed: SealedReview, *, report_path: Path,
                                  result_path: Path, summary: ReviewSummary, summary_path: Path) -> None:
    """Stage the report, the sealed result, then its summary; an owning session supplies final publication."""
    if session is not None and sealed.run_id != session.session_id:
        raise ValueError("committed review output differs from its artifact run")
    atomic_write_bytes(report_path, render_committed_review(sealed).encode("utf-8"))
    atomic_write_json(result_path, sealed.to_dict(), trailing_newline=True)
    atomic_write_json(summary_path, summary.model_dump(mode="json"), trailing_newline=True)


UNREADABLE_FINDINGS_LINE = "The findings could not be read after the review; the sealed result keeps them."


def findings_line(terminal: Mapping[str, Any] | None, count: int) -> str:
    """Count the findings, or say that an unusable items projection left none to count."""
    if terminal is not None and not terminal.get("projection_valid", True):
        return UNREADABLE_FINDINGS_LINE
    return f"Confirmed findings: {count}." if count else "No confirmed findings."


def render_github_review_context(terminal: dict[str, Any] | None, *, review_warnings: tuple[str, ...] = ()) -> str:
    """Bounded GitHub diagnostics for an unfinished review; detailed evidence stays in local reports."""
    if terminal is not None:
        validate_terminal_result(terminal)
    state = None if terminal is None else terminal["analysis_state"]
    warnings = dict.fromkeys(review_warnings)
    if state == "complete" and not warnings:
        return ""
    heading = ("Review completeness unavailable" if state is None else
               f"Review {state}" if state != "complete" else "Review incomplete")
    lines = [f"⚠️ **{heading}.**"]
    unreadable = terminal is not None and not terminal["projection_valid"]
    if unreadable:
        lines.append(UNREADABLE_FINDINGS_LINE)
    unfinished = {name: outcome for name, outcome in (terminal or {}).get("phases", {}).items()
                  if outcome["status"] != "complete"}
    diagnostics = _phase_diagnostics(unfinished, warnings)
    lines.extend(f"- {_text(warning)}" for warning in list(diagnostics)[:8])
    if len(diagnostics) > 8:
        lines.append(f"- {len(diagnostics) - 8} additional notices; see run artifacts.")
    if state not in {None, "complete"} and not unfinished and not unreadable:
        lines.append("Review did not finish; see run artifacts.")
    if terminal is not None and (sentence := allowance_sentence(terminal["reason_codes"])):
        lines.append(sentence)
    return "\n\n".join(lines)


def _phase_diagnostics(unfinished: dict[str, Any], warnings: dict[str, None]) -> dict[str, None]:
    """Each unfinished phase leads, as its caller's own warning when there is one, so none is clipped."""
    diagnostics: dict[str, None] = {}
    for name, outcome in unfinished.items():
        diagnostic = next((warning for warning in warnings if warning.startswith(f"{name}: ")),
                          f"{name}: " + ", ".join(r.replace("_", " ") for r in outcome["reason_codes"]))
        diagnostics[diagnostic] = None
        warnings.pop(diagnostic, None)
    diagnostics.update(warnings)
    return diagnostics


def render_review_run_id(terminal: dict[str, Any] | None) -> str:
    """Render an already-validated run identity without letting it escape its fence."""
    if terminal is None:
        return ""
    run_id = redact_structured_text(terminal["run_id"])[:512].replace("\r", " ").replace("\n", " ")
    fence = "`" * max(3, max((len(m.group()) for m in re.finditer(r"`+", run_id)), default=0) + 1)
    return f"Run:\n{fence}text\n{run_id}\n{fence}"


def _text(value: object, limit: int = 512) -> str:
    text = redact_structured_text(str(value))
    return html.escape(text[:limit] + (" [clipped]" if len(text) > limit else "")).replace("\n", "&#10;")

