"""The Markdown review report: changed files, section replacement, recorded evidence and its collection."""

from __future__ import annotations

import json
from typing import TYPE_CHECKING

from daydream.deep.report import (
    MAX_REVIEW_CONTEXT_CHARS,
    collect_report_context,
    render_report,
    render_review_context,
    replace_section,
)
from daydream.diff_parser import changed_files
from daydream.findings import MAX_ARTIFACT_BYTES
from daydream.review_enrichment_models import BuiltChangeSummary, Scorer, SummaryFile
from daydream.review_output import ReviewContext, render_change_summary_section
from tests.harness.review_result import terminal_result

if TYPE_CHECKING:
    from pathlib import Path

    from pydantic import JsonValue

SUMMARY = "## Change summary"


def test_report_sections_replace_idempotently_and_remove_exactly() -> None:
    items: list[dict[str, JsonValue]] = [
        {"id": 1, "lens": "per-stack", "file": "a.py", "line": 9, "description": "bug"},
        {"id": 2, "lens": "wonder", "file": "b.py", "line": None, "description": "drift"}]
    # Every finding is one plain issue in order: no lens groups, and none is dropped for its lens.
    assert render_report(items) == "# Review\n\n## Issues\n1. [a.py:9] bug\n2. [b.py] drift\n"
    context = ReviewContext.model_validate({
        "verification": {"status": "unproduced", "value": None},
        "author_reported": {"source": "pull_request_body", "head_sha": "reported-head",
                            "body": "CI and make check pass.", "truncated": False}})
    report = render_report([], review_context=context, terminal_result=terminal_result())
    assert all(text in report for text in (
        "No confirmed findings", "Recorded analysis: <code>complete</code>", "Executable verification unavailable",
        "Author-supplied assertions", "reported-head", "does not independently prove semantic coverage"))
    # Recorded execution identity comes only from host evidence, never from artifact prose.
    recorded = ReviewContext.model_validate({
        "author_reported": None,
        "verification": {"status": "available", "value": {
            "test-verdict.json": {"runs": [
                {"kind": "failed", "outcome": {"unexpected": "failed"},
                 "key": {"argv": ["pytest"], "session_id": "executed-session", "head_sha": "executed-head"}},
                {"kind": "agent", "command": ["claimed-check"], "passed": True}]},
            "remote-ci-verdict.json": {"status": "failed", "head_sha": "remote-head"}}}})
    checked = render_report([], review_context=recorded, terminal_result=terminal_result("incomplete"))
    assert all(text in checked for text in (
        "Phase <code>discovery</code>: <code>incomplete</code>", "executed-head", "executed-session", "remote-head",
        "Checks actually executed by the recorded host runner", "Author-reported check context unavailable",
        "Other test assertions or no-execution records do not establish host execution"))
    assert "claimed-check" not in checked.split("Other test assertions or no-execution records")[0]
    assert "Terminal completion is not yet available" in render_report([], review_context=recorded)
    held = "## Section of another writer\n1. [held.py:8] retained through replacement"
    outcome = render_review_context(context, terminal_result())
    complete = f"Review warning\n\n{report}\n{held}\n\n## Coverage\nExisting\n"
    once = replace_section(complete, "## Review outcome", outcome)
    assert replace_section(once, "## Review outcome", outcome) == once
    assert all(text in once for text in ("Review warning", held, "Existing"))
    rendered = render_change_summary_section(BuiltChangeSummary(
        overview="## Findings", key_changes=["Updated pkg/__init__.py."], total_files=2,
        files=[SummaryFile(path="pkg/__init__.py", added_lines=3, removed_lines=1, binary=False, description="I."),
               SummaryFile(path="we|ird.py", added_lines=1, removed_lines=0, binary=False, description="P | p.")],
        generator=Scorer(id="model", model="m")))
    assert all(text in rendered for text in ("<p>## Findings</p>", "<code>pkg/__init__.py</code>",
                                             "<code>we|ird.py</code>"))
    summarized = replace_section(once, SUMMARY, rendered)
    assert replace_section(summarized, SUMMARY, rendered) == summarized
    assert replace_section(summarized, SUMMARY, "") == once
    assert replace_section(summarized, "## Review outcome", outcome).count("## Review outcome") == 1
    # Without a review heading the section is prepended, keeping the trailing-newline convention.
    for report, expected in (("## Coverage\n", "## Change summary\nD\n\n## Coverage\n"), ("", "## Change summary\nD"),
                             ("# Review", "# Review\n\n## Change summary\nD")):
        assert replace_section(report, SUMMARY, "## Change summary\nD") == expected
        assert replace_section(expected, SUMMARY, "") == report


def test_report_collection_bounds_existing_artifacts_and_prioritizes_test_identity(tmp_path: Path) -> None:
    names = ("test-verdict.json", "remote-ci-verdict.json", "fix-outcomes.json", "fix-footprint.json",
             "push-verdict.json")
    for name in names:
        (tmp_path / name).write_text(json.dumps({"existing_evidence": name, "padding": "x" * 60_000}))
    captured = collect_report_context(tmp_path)
    assert len(captured.model_dump_json().encode()) < MAX_ARTIFACT_BYTES // 2
    verification = captured.verification
    assert verification.status == "failed"
    assert verification.value
    assert verification.omitted_artifacts
    assert set(verification.omitted_artifacts) | set(verification.value) >= set(names)
    assert {"test-verdict.json", "remote-ci-verdict.json"} <= verification.value.keys()
    report = render_review_context(captured)
    assert "omitted due to the report evidence budget" in report
    # The over-budget excerpt escapes recorded text exactly once.
    assert len(report) <= MAX_REVIEW_CONTEXT_CHARS
    assert "&amp;" not in report
    assert "&#10;" not in report
    assert "&quot;existing_evidence&quot;" in report


def test_diff_changed_files_handles_modify_add_delete_binary() -> None:
    """Non-rename diff shapes, including quoted paths, emit exactly one path each."""
    mixed = (
        "diff --git a/keep.py b/keep.py\n--- a/keep.py\n+++ b/keep.py\n@@ -1 +1 @@\n-x = 1\n+x = 2\n"
        "diff --git a/new.py b/new.py\nnew file mode 100644\n--- /dev/null\n+++ b/new.py\n@@ -0,0 +1 @@\n+x = 1\n"
        "diff --git a/old.py b/old.py\ndeleted file mode 100644\n--- a/old.py\n+++ /dev/null\n@@ -1 +0,0 @@\n-x = 1\n"
        "diff --git a/logo.png b/logo.png\nindex 1234..5678 100644\nBinary files a/logo.png and b/logo.png differ\n"
        'diff --git "a/removed\\tfile.py" "b/removed\\tfile.py"\n'
        'deleted file mode 100644\n--- "a/removed\\tfile.py"\n+++ /dev/null\n@@ -1 +0,0 @@\n-x = 1\n'
        'diff --git "a/logo\\"quoted\\".png" "b/logo\\"quoted\\".png"\nindex 1234..5678 100644\nBinary files differ\n'
    )
    assert changed_files(mixed) == ["keep.py", "new.py", "old.py", "logo.png", "removed\tfile.py", 'logo"quoted".png']
