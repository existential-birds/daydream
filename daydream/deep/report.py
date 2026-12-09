"""The Markdown review report: canonical findings plus bounded existing evidence, rendered without
running checks or models."""

from __future__ import annotations

import html
import json
import re
from typing import TYPE_CHECKING, Literal

from pydantic import BaseModel, ConfigDict, Field, JsonValue, ValidationError

from daydream.json_utils import atomic_write_json
from daydream.redaction import redact_structured_text, redact_value
from daydream.review_output import (
    AuthorReported,
    ReviewContext,
    Verification,
    allowance_sentence,
    confidence_sentence,
    findings_line,
    risk_sentence,
)
from daydream.review_result import validate_terminal_result

if TYPE_CHECKING:
    from collections.abc import Mapping
    from pathlib import Path

    from daydream.review_enrichment_models import ConfidenceResult, RiskResult

REPORT_INPUT_MAX_BYTES = 64 * 1024
MAX_REVIEW_CONTEXT_CHARS = 20_000
AUTHOR_CONTEXT = "review-author-context.json"
REPORT_CONTEXT = "review-report-context.json"
_VERIFICATION_BUDGET_BYTES = 256 * 1024
_PRIORITY = {"test-verdict.json": 0, "remote-ci-verdict.json": 1}


class _HostKey(BaseModel):
    """The exact identity a host-runner execution recorded; other recorded fields are kept for display."""

    model_config = ConfigDict(extra="allow")
    argv: list[object] = Field(min_length=1)
    session_id: str = Field(min_length=1)
    head_sha: str = Field(min_length=1)


class _HostRun(BaseModel):
    kind: Literal["passed", "failed"]
    key: _HostKey
    outcome: object = None


def retain_author_context(deep: Path, body: str | None, head_sha: str | None) -> None:
    """Keep only the PR body the review already fetched, with its observed head."""
    atomic_write_json(deep / AUTHOR_CONTEXT, {
        "source": "pull_request_body", "head_sha": head_sha,
        "body": redact_structured_text(body)[:4096], "truncated": len(body) > 4096,
    } if body else None)


def _read_json(path: Path, failures: list[str]) -> JsonValue:
    """One bounded, redacted artifact, or ``None`` with its name recorded as a failure."""
    try:
        if path.stat().st_size <= REPORT_INPUT_MAX_BYTES:
            loaded: JsonValue = json.loads(path.read_text(encoding="utf-8"))
            return redact_value(loaded)
    except (OSError, UnicodeError, ValueError, RecursionError):
        pass
    failures.append(path.name)
    return None


def _budgeted(verification: dict[str, JsonValue]) -> tuple[dict[str, JsonValue], list[str]]:
    retained: dict[str, JsonValue] = {}
    omitted: list[str] = []
    size = 0
    for name in sorted(verification, key=lambda name: (_PRIORITY.get(name, 2), name)):
        # Conservatively include pretty JSON and enclosing findings-artifact indentation.
        encoded = json.dumps({name: verification[name]}, indent=2, ensure_ascii=False)
        cost = len(encoded.encode("utf-8")) + 8 * (encoded.count("\n") + 1)
        if size + cost > _VERIFICATION_BUDGET_BYTES:
            omitted.append(name)
        else:
            retained[name], size = verification[name], size + cost
    return retained, omitted


def collect_report_context(deep: Path, *, author_unavailable: bool = False) -> ReviewContext:
    """Read the existing verification within its budget (test and remote-CI identity first) and the author context."""
    from daydream.run_record.capture import collect_verification  # noqa: PLC0415 - capture imports deep

    failures: list[str] = []
    retained, omitted = _budgeted(collect_verification(deep, lambda path: _read_json(path, failures)))
    status: Literal["available", "unproduced", "failed"] = (
        "failed" if failures or omitted else "available" if retained else "unproduced")
    author = None
    if not author_unavailable and (deep / AUTHOR_CONTEXT).is_file():
        try:
            author = AuthorReported.model_validate(_read_json(deep / AUTHOR_CONTEXT, failures), strict=False)
        except (ValidationError, RecursionError):
            author = None
    return ReviewContext(verification=Verification(status=status, value=retained or None, omitted_artifacts=omitted),
                         author_reported=author)


def _text(value: object, limit: int = 1024) -> str:
    text = redact_structured_text(str(value))
    return html.escape(text[:limit] + (" [clipped]" if len(text) > limit else "")).replace("\n", "&#10;")


def _code(value: object) -> str:
    return "<code>" + _text(value).replace("\n", " ") + "</code>"


def _payload(value: object, limit: int = 4096) -> str:
    return "<pre>" + _text(json.dumps(value, sort_keys=True, ensure_ascii=False), limit) + "</pre>"


def _host_lines(artifact: object) -> list[str]:
    """Host-runner executions with their exact identity; blocked runs and agent assertions never executed."""
    attempts = artifact.get("runs") if isinstance(artifact, dict) else None
    attempts = attempts if isinstance(attempts, list) else []
    hosts: list[str] = []
    for attempt in attempts:
        try:
            run = _HostRun.model_validate(attempt, strict=True)
        except ValidationError:
            continue
        key = run.key.model_dump()
        hosts.append(_payload({"command": key["argv"], "outcome": "passed" if run.kind == "passed" else run.outcome,
                               "key": key}))
    lines = ["Checks actually executed by the recorded host runner:", *hosts[:8]] if hosts else []
    if len(hosts) != len(attempts) or not attempts:
        lines.append("Other test assertions or no-execution records do not establish host execution; "
                     "executable verification for those records is unavailable.")
    return lines


def _verification_lines(verification: Verification) -> list[str]:
    lines = ["### Verification evidence", f"Verification artifact availability: {_code(verification.status)}."]
    if verification.omitted_artifacts:
        lines.append("Verification artifacts omitted due to the report evidence budget: "
                     + _payload(verification.omitted_artifacts))
    if not verification.value:
        return [*lines, f"Executable verification unavailable; check artifacts: {_code(verification.status)}."]
    lines.append("Recorded check artifacts are shown below; no checks or remote CI were refreshed for this summary.")
    for name, artifact in sorted(verification.value.items()):
        if name == "test-verdict.json":
            described = _host_lines(artifact)
        elif name == "remote-ci-verdict.json":
            described = ["Recorded remote CI observation; this summary does not refresh GitHub status."]
        else:
            described = ["Recorded evidence; artifact presence alone does not establish executable verification."]
        lines += [f"<details><summary>Recorded artifact: {_text(name, 128)}</summary>", *described,
                  _payload(artifact, 8192), "</details>"]
    return lines


def _terminal_lines(terminal: Mapping[str, object] | None) -> list[str]:
    if terminal is None:
        return ["Terminal completion is not yet available."]
    result = validate_terminal_result(terminal)
    reasons = ", ".join(map(_code, result.reason_codes)) or "none recorded."
    lines = [f"Recorded analysis: {_code(result.analysis_state)}; pipeline: {_code(result.pipeline_state)}.",
             f"Run: {_code(result.run_id)}.", "Analyzed snapshot: " + _payload(terminal["analyzed_revision"]),
             f"Reasons: {reasons}"]
    lines.extend(f"Phase {_code(name)}: {_code(outcome.status)}; " + ", ".join(map(_code, outcome.reason_codes)) + "."
                 for name, outcome in result.phases.items() if outcome.status != "complete")
    return lines + list(filter(None, [allowance_sentence(result.reason_codes)]))


def render_review_context(context: ReviewContext, terminal: Mapping[str, object] | None = None, *,
                          findings_count: int = 0, confidence: ConfidenceResult | None = None,
                          risk: RiskResult | None = None) -> str:
    """Host evidence and attributed assertions within one publication budget; missing facts stay unavailable."""
    outcome = [findings_line(terminal, findings_count), confidence_sentence(confidence) if confidence else "",
               risk_sentence(risk) if risk else ""]
    header = "\n\n".join(["## Review outcome", " ".join(filter(None, outcome)), *_terminal_lines(terminal),
                          "Completion records admitted decisions; it does not independently prove semantic coverage."])
    author = context.author_reported
    tail = ("Author-reported check context unavailable." if author is None else
            "\n\n".join(["<details><summary>Author-reported checks and context</summary>",
                         f"Source: {_code(author.source)}; reported head: {_code(author.head_sha or 'unavailable')}.",
                         "Author-supplied assertions are not independently executed or refreshed check results.",
                         f"<pre>{_text(author.body or 'Author context unavailable.', 4096)}</pre>", "</details>"]))
    verification = "\n\n".join(_verification_lines(context.verification))
    rendered = "\n\n".join([header, verification, tail])
    if len(rendered) <= MAX_REVIEW_CONTEXT_CHARS:
        return rendered
    # Keep the outcome whole; recorded verification and author context are excerpted within the budget.
    note = "\n\nAdditional details omitted to keep report context within its publication budget.\n\n<pre>"
    budget = max(0, MAX_REVIEW_CONTEXT_CHARS - len(header) - len(note) - len("</pre>"))
    escaped = html.escape(html.unescape(re.sub(r"<[^>]*>", "", verification + "\n\n" + tail)))
    if len(escaped) > budget:
        # Never leave a partial HTML entity at the cut.
        escaped = escaped[:max(0, budget - 22)]
        escaped = (escaped[:escaped.rfind("&")] if escaped.rfind("&") > escaped.rfind(";") else escaped)
        escaped += " [details omitted]"
    return header[:MAX_REVIEW_CONTEXT_CHARS] + note + escaped + "</pre>"


def _remove_section(report_text: str, heading: str) -> list[str]:
    lines: list[str] = []
    skipping = False
    for line in report_text.split("\n"):
        if line.strip() == heading:
            skipping = True
            while lines[-1:] == [""]:
                lines.pop()
        elif not skipping or line.startswith(("# ", "## ")):
            # Only surviving neighbors need a separator; edge blanks would break the inverse.
            lines += [""] if skipping and lines else []
            skipping = False
            lines.append(line)
    return lines


def replace_section(report_text: str, heading: str, section_text: str) -> str:
    """Replace the *heading* section right after ``# Review`` (or prepend it); empty text removes it.

    Removal exactly reverses insertion, and the report's trailing-newline convention is kept.
    """
    lines = _remove_section(report_text, heading)
    body = section_text.strip("\n")
    if body.strip():
        anchor = next((i for i, line in enumerate(lines) if line.strip() == "# Review"), None)
        section = body.split("\n")
        lines = [*section, "", *lines] if anchor is None else [*lines[:anchor + 1], "", *section, *lines[anchor + 1:]]
    text = "\n".join(lines).rstrip("\n")
    return f"{text}\n" if report_text.endswith("\n") else text


def _finding_line(item: Mapping[str, JsonValue]) -> str:
    location = item["file"] if item.get("line") is None else f"{item['file']}:{item['line']}"
    return f"{item['id']}. [{location}] {item['description']}"


def render_report(items: list[dict[str, JsonValue]], *, review_context: ReviewContext | None = None,
                  terminal_result: Mapping[str, object] | None = None) -> str:
    """Render the findings as one Issues group of canonical ids and plain numbered location lines."""
    sections = ["# Review"]
    if review_context is not None:
        sections.append(render_review_context(review_context, terminal_result, findings_count=len(items)))
    if items:
        sections.append("## Issues\n" + "\n".join(map(_finding_line, items)))
    return "\n\n".join(sections) + "\n"
