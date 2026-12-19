from __future__ import annotations

import json
from typing import TYPE_CHECKING

from daydream.deep import report as rep
from daydream.diff_parser import changed_files
from daydream.findings import MAX_ARTIFACT_BYTES
from daydream.review_output import ReviewContext
from tests.harness.review_result import terminal_result

if TYPE_CHECKING:
    from pathlib import Path

    from pydantic import JsonValue



def test_report_sections_replace_idempotently_and_remove_exactly(tmp_path: Path) -> None:
    items: list[dict[str, JsonValue]] = [
        {"id": 1, "lens": "per-stack", "file": "a.py", "line": 9, "description": "bug"},
        {"id": 2, "lens": "wonder", "file": "b.py", "line": None, "description": "drift"}]
    assert rep.render_report(items) == "# Review\n\n## Issues\n1. [a.py:9] bug\n2. [b.py] drift\n"
    context = ReviewContext.model_validate({
        "verification": {"status": "unproduced", "value": None},
        "author_reported": {"source": "pull_request_body", "head_sha": "reported-head",
                            "body": "CI and make check pass.", "truncated": False}})
    report = rep.render_report([], review_context=context, terminal_result=terminal_result())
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
    checked = rep.render_report([], review_context=recorded, terminal_result=terminal_result("incomplete"))
    assert all(text in checked for text in (
        "Phase <code>discovery</code>: <code>incomplete</code>", "executed-head", "executed-session", "remote-head",
        "Checks actually executed by the recorded host runner", "Author-reported check context unavailable",
        "Other test assertions or no-execution records do not establish host execution"))
    assert "claimed-check" not in checked.split("Other test assertions or no-execution records")[0]
    assert "Terminal completion is not yet available" in rep.render_report([], review_context=recorded)
    names = ("test-verdict.json", "remote-ci-verdict.json", "fix-outcomes.json", "fix-footprint.json",
             "push-verdict.json")
    for name in names:
        (tmp_path / name).write_text(json.dumps({"existing_evidence": name, "padding": "x" * 60_000}))
    captured = rep.collect_report_context(tmp_path)
    verification = captured.verification
    assert (len(captured.model_dump_json().encode()) < MAX_ARTIFACT_BYTES // 2, verification.status == "failed",
            set(verification.omitted_artifacts) | set(verification.value or {}) >= set(names)) == (True,) * 3
    report = rep.render_review_context(captured)
    assert "omitted due to the report evidence budget" in report
    mixed = (
        "diff --git a/logo.png b/logo.png\nindex 1234..5678 100644\nBinary files a/logo.png and b/logo.png differ\n"
        'diff --git "a/logo\\"quoted\\".png" "b/logo\\"quoted\\".png"\nindex 1234..5678 100644\nBinary files differ\n'
        "diff --git a/new.py b/new.py\nnew file mode 100644\n--- /dev/null\n+++ b/new.py\n@@ -0,0 +1 @@\n+x = 1\n")
    assert changed_files(mixed) == ["logo.png", 'logo"quoted".png', "new.py"]
