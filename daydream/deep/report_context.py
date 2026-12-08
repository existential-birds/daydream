"""Acquire and render bounded existing report evidence without running checks or models."""
from __future__ import annotations

import html
import json
import re
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal

from pydantic import ValidationError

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

if TYPE_CHECKING:
    from daydream.committed_review_model import ConfidenceResult, RiskResult

REPORT_INPUT_MAX_BYTES = 64 * 1024
MAX_REVIEW_CONTEXT_CHARS = 20_000
AUTHOR_CONTEXT = "review-author-context.json"
REPORT_CONTEXT = "review-report-context.json"
_VERIFICATION_BUDGET_BYTES = 256 * 1024
def _exported_size(value: Any) -> int:
    """Conservatively include pretty JSON and enclosing findings-artifact indentation."""
    encoded = json.dumps(value, indent=2, ensure_ascii=False)
    return len(encoded.encode("utf-8")) + 8 * (encoded.count("\n") + 1)


def retain_author_context(deep: Path, body: str | None, head_sha: str | None) -> None:
    """Keep only the PR body the review already fetched, with its observed head."""
    atomic_write_json(deep / AUTHOR_CONTEXT, {
        "source": "pull_request_body", "head_sha": head_sha,
        "body": redact_structured_text(body)[:4096], "truncated": len(body) > 4096,
    } if body else None)


def collect_report_context(deep: Path, *, author_unavailable: bool = False) -> ReviewContext:
    """Read the existing verification acquisition and the retained author context."""
    from daydream.dataset_capture import collect_verification

    failures: list[str] = []

    def read_json(path: Path, *, redact: bool = True) -> Any:
        try:
            if path.stat().st_size > REPORT_INPUT_MAX_BYTES:
                failures.append(path.name)
                return None
            payload = json.loads(path.read_text(encoding="utf-8"))
            return redact_value(payload) if redact else payload
        except (OSError, UnicodeError, ValueError, RecursionError):
            failures.append(path.name)
            return None

    verification = collect_verification(deep, read_json)
    retained: dict[str, Any] = {}
    omitted: list[str] = []
    size = 0
    priority = {"test-verdict.json": 0, "remote-ci-verdict.json": 1}
    for name in sorted(verification, key=lambda name: (priority.get(name, 2), name)):
        cost = _exported_size({name: verification[name]})
        if size + cost > _VERIFICATION_BUDGET_BYTES:
            omitted.append(name)
            continue
        retained[name], size = verification[name], size + cost
    status: Literal["available", "unproduced", "failed"] = (
        "failed" if failures or omitted else "available" if retained else "unproduced")
    author = None
    if not author_unavailable and (deep / AUTHOR_CONTEXT).is_file():
        try:
            raw = read_json(deep / AUTHOR_CONTEXT)
            author = None if raw is None else AuthorReported.model_validate(raw, strict=False)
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


def _host_attempt(attempt: object) -> dict[str, Any] | None:
    """A recorded host-runner execution whose identity, argv and outcome agree, else ``None``."""
    if not isinstance(attempt, dict) or attempt.get("kind") != "host":
        return None
    identity, command = attempt.get("identity"), attempt.get("command")
    if (not isinstance(identity, dict) or identity.get("kind") != "host" or not isinstance(command, list)
            or not command or command != identity.get("argv")):
        return None
    outcome, passed = identity.get("outcome"), attempt.get("passed")
    ids = all(isinstance(identity.get(key), str) and identity[key] for key in ("session_id", "head_sha"))
    agrees = type(passed) is bool and (outcome == "truncated" or passed == (outcome == "passed"))
    known = isinstance(outcome, str) and outcome in {"passed", "failed", "timed-out", "truncated"}
    if not ids or not agrees or not known:
        return None
    return {key: attempt.get(key) for key in ("command", "passed", "identity")}


def _host_attempts(artifact: object) -> tuple[list[dict[str, Any]], int]:
    """Host-runner executions recorded by a test verdict, and how many attempts it records."""
    attempts = artifact.get("attempts") if isinstance(artifact, dict) else None
    attempts = attempts if isinstance(attempts, list) else []
    return [host for attempt in attempts if (host := _host_attempt(attempt)) is not None], len(attempts)


def _verification_lines(verification: Verification) -> list[str]:
    lines = ["### Verification evidence", f"Verification artifact availability: {_code(verification.status)}."]
    if verification.omitted_artifacts:
        lines.append("Verification artifacts omitted due to the report evidence budget: "
                     + _payload(verification.omitted_artifacts))
    if not verification.value:
        return [*lines, f"Executable verification unavailable; check artifacts: {_code(verification.status)}."]
    lines.append("Recorded check artifacts are shown below; no checks or remote CI were refreshed for this summary.")
    for name, artifact in sorted(verification.value.items()):
        lines.append(f"<details><summary>Recorded artifact: {_text(name, 128)}</summary>")
        if name == "test-verdict.json":
            host, total = _host_attempts(artifact)
            if host:
                lines.append("Checks actually executed by the recorded host runner:")
                lines.extend(_payload(attempt) for attempt in host[:8])
            if len(host) != total or not total:
                lines.append("Other test assertions or no-execution records do not establish host execution; "
                             "executable verification for those records is unavailable.")
        elif name == "remote-ci-verdict.json":
            lines.append("Recorded remote CI observation; this summary does not refresh GitHub status.")
        else:
            lines.append("Recorded evidence; artifact presence alone does not establish executable verification.")
        lines.extend([_payload(artifact, 8192), "</details>"])
    return lines


def _outcome(terminal: dict[str, Any] | None, count: int, confidence: ConfidenceResult | None,
             risk: RiskResult | None) -> str:
    parts = [findings_line(terminal, count), *([confidence_sentence(confidence)] if confidence is not None else [])]
    return " ".join([*parts, *filter(None, [risk_sentence(risk) if risk is not None else ""])])


def render_review_context(context: ReviewContext, terminal: dict[str, Any] | None = None, *, findings_count: int = 0,
                          confidence: ConfidenceResult | None = None, risk: RiskResult | None = None) -> str:
    """Host evidence and attributed assertions within one publication budget; missing facts stay unavailable."""
    lines = ["## Review outcome", _outcome(terminal, findings_count, confidence, risk)]
    if terminal is None:
        lines.append("Terminal completion is not yet available.")
    else:
        lines.extend([f"Recorded analysis: {_code(terminal['analysis_state'])}; "
                      f"pipeline: {_code(terminal['pipeline_state'])}.", f"Run: {_code(terminal['run_id'])}.",
                      "Analyzed snapshot: " + _payload(terminal["analyzed_revision"]),
                      "Reasons: " + (", ".join(map(_code, terminal["reason_codes"])) or "none recorded.")])
        lines.extend(f"Phase {_code(name)}: {_code(outcome['status'])}; "
                     + ", ".join(map(_code, outcome["reason_codes"])) + "."
                     for name, outcome in terminal["phases"].items() if outcome["status"] != "complete")
        lines.extend(filter(None, [allowance_sentence(terminal["reason_codes"])]))
    lines.append("Completion records admitted decisions; it does not independently prove semantic coverage.")
    header = "\n\n".join(lines)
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
    plain = html.unescape(re.sub(r"<[^>]*>", "", verification + "\n\n" + tail))
    return header[:MAX_REVIEW_CONTEXT_CHARS] + note + _excerpt(plain, budget) + "</pre>"


def _excerpt(text: str, budget: int) -> str:
    """Escape and bound plain text without leaving a partial HTML entity."""
    escaped = html.escape(text)
    if len(escaped) <= budget:
        return escaped
    escaped = escaped[:max(0, budget - 22)]
    if escaped.rfind("&") > escaped.rfind(";"):
        escaped = escaped[:escaped.rfind("&")]
    return escaped + " [details omitted]"
