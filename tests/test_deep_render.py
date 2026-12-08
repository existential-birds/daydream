from typing import Any

from daydream.committed_review_model import BuiltChangeSummary, Scorer, SummaryFile
from daydream.deep.render import (
    insert_change_summary_section,
    insert_diagrams_section,
    insert_review_context,
    render_report,
)
from daydream.review_output import ReviewContext, render_change_summary_section
from tests.harness.review_result import terminal_result


def _item(id: Any, lens: Any, file: Any, line: Any, sev: Any, desc: Any) -> dict[str, Any]:
    return {"id": id, "lens": lens, "file": file, "line": line, "severity": sev,
            "description": desc, "confidence": "HIGH", "rationale": "r"}

# ---------------------------------------------------------------------------
# ## Diagrams section (issue #1113). The blocks themselves are rendered by
# deep/diagram_render.py and golden-tested in tests/test_diagram_render.py;
# these tests pin the pure text surgery render.py performs on the report.
# ---------------------------------------------------------------------------

_BLOCKS = "<details><summary><h3>Flowchart</h3></summary>\n\n```mermaid\nflowchart TD\n```\n\n</details>"

def _items() -> list[dict[str, Any]]:
    return [_item(1, "per-stack", "a.py", 9, "medium", "bug"), _item(2, "wonder", "b.py", 2, "high", "drift")]

def test_empty_report_retains_unproduced_checks_and_author_context_through_replacement() -> None:
    terminal = terminal_result()
    context = ReviewContext.model_validate({
        'verification': {'status': 'unproduced', 'value': None},
        'author_reported': {'source': 'pull_request_body', 'head_sha': 'reported-head',
                            'body': 'CI and make check pass.', 'truncated': False}})
    # Every finding is one plain issue in order: no lens groups or prefixes, and none is dropped for its lens.
    assert render_report(_items()) == "# Review\n\n## Issues\n1. [a.py:9] bug\n2. [b.py:2] drift\n"
    report = render_report([], review_context=context, terminal_result=terminal)
    assert 'No confirmed findings' in report and 'Recorded analysis: <code>complete</code>' in report
    assert 'Executable verification unavailable' in report and 'unproduced' in report
    assert 'Author-supplied assertions' in report and 'reported-head' in report
    assert 'does not independently prove semantic coverage' in report
    held = '## Section of another writer\n1. [held.py:8] retained through replacement'
    complete = 'Review warning\n\n' + report + '\n' + held + '\n\n## Coverage\nExisting coverage\n'
    once = insert_review_context(complete, context, terminal)
    assert insert_review_context(once, context, terminal) == once
    diagram = insert_diagrams_section(once, _BLOCKS)
    replaced = insert_diagrams_section(diagram, '<details>replacement</details>')
    assert insert_diagrams_section(replaced, '') == once
    rendered = render_change_summary_section(BuiltChangeSummary(
        overview='## Findings',
        key_changes=['Updated pkg/__init__.py.'],
        files=[
            SummaryFile(path='pkg/__init__.py', added_lines=3, removed_lines=1, binary=False, description='Init.'),
            SummaryFile(path='we|ird.py', added_lines=1, removed_lines=0, binary=False, description='Pipe | path.'),
        ],
        total_files=2,
        generator=Scorer(id='model', model='m'),
    ))
    summary_report = insert_change_summary_section('# Review\n', rendered)
    assert insert_change_summary_section(summary_report, rendered) == summary_report
    assert insert_change_summary_section(summary_report, '') == '# Review\n'
    assert '<p>## Findings</p>' in rendered
    assert '<code>pkg/__init__.py</code>' in rendered and '<code>we|ird.py</code>' in rendered
    assert insert_review_context(diagram, context, terminal).count('## Review outcome') == 1
    assert 'Review warning' in once and held in once and 'Existing coverage' in once
    # Without a review heading or trailing newline, the section keeps the report's conventions.
    out = insert_diagrams_section("## Coverage\n- Files in diff: 1\n", "<details>D</details>")
    assert out == "## Diagrams\n<details>D</details>\n\n## Coverage\n- Files in diff: 1\n"
    assert insert_diagrams_section(out, "<details>D</details>") == out
    # A report with no trailing newline keeps that convention.
    assert insert_diagrams_section("# Review", "<details>D</details>") == (
        "# Review\n\n## Diagrams\n<details>D</details>"
    )
    assert insert_diagrams_section("", "<details>D</details>") == "## Diagrams\n<details>D</details>"
    assert insert_diagrams_section("", "") == ""


def test_recorded_checks_keep_failure_identity_explicit() -> None:
    """Artifact prose cannot supply execution identity."""
    outcome = {'unexpected': 'failed'}
    terminal = terminal_result('incomplete')
    context = ReviewContext.model_validate({
        'verification': {'status': 'available', 'value': {'test-verdict.json': {
        'status': 'executed', 'passed': False, 'attempts': [{'kind': 'host', 'command': ['pytest', '-q'],
        'passed': False, 'identity': {'head_sha': 'executed-head', 'session_id': 'executed-session',
                                    'outcome': outcome, 'kind': 'host', 'argv': ['pytest', '-q']}},
        {'kind': 'agent', 'command': ['claimed-check'], 'passed': True}]},
        'remote-ci-verdict.json': {'status': 'failed', 'head_sha': 'remote-head'}}},
        'author_reported': None})
    report = render_report([], review_context=context, terminal_result=terminal)
    assert 'incomplete' in report and 'backend_failure' in report and 'Run:' in report
    assert 'Phase <code>discovery</code>: <code>incomplete</code>' in report
    assert all(value in report for value in ('pytest', 'executed-head', 'executed-session', 'failed', 'remote-head'))
    assert 'Checks actually executed' not in report
    assert 'Other test assertions or no-execution records do not establish host execution' in report
    assert 'does not refresh GitHub status' in report and 'Author-reported check context unavailable' in report
    assert 'Terminal completion is not yet available' in render_report([], review_context=context)
