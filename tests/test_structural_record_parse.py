"""Report context collection: author context and bounded verification evidence."""

import json
from typing import TYPE_CHECKING, Any

from daydream.deep.report_context import (
    AUTHOR_CONTEXT,
    MAX_REVIEW_CONTEXT_CHARS,
    collect_report_context,
    render_review_context,
)
from daydream.findings import MAX_ARTIFACT_BYTES

if TYPE_CHECKING:
    from pathlib import Path


def test_report_collection_admits_only_valid_author_context(tmp_path: Path) -> None:
    """Retained optional prose is shape-checked before it can enter rendering or a canonical handoff."""
    author: Any = {'source': 'pull_request_body', 'head_sha': 'h' * 40,
                   'body': 'Retained author assertion', 'truncated': False, 'invented': True}
    for author_kind, raw in (('extra-field', json.dumps(author)), ('file-size', ' ' * 65536 + 'null')):
        root = tmp_path / author_kind
        root.mkdir()
        author_path = root / AUTHOR_CONTEXT
        author_path.write_text(raw)
        collected = collect_report_context(root)
        assert collected.author_reported is None
        assert 'Author-reported check context unavailable.' in render_review_context(collected)
        assert author_path.read_text() == raw
        assert collected.verification.model_dump() == {'status': 'unproduced', 'value': None,
                                                       'omitted_artifacts': []}


def test_report_collection_bounds_existing_artifacts_and_prioritizes_test_identity(
    tmp_path: Path,
) -> None:
    """Bound aggregate handoff size while explicitly accounting for omitted existing evidence."""
    names = ('test-verdict.json', 'remote-ci-verdict.json', 'fix-outcomes.json', 'fix-footprint.json',
             'push-verdict.json')
    for name in names:
        payload = {'existing_evidence': name, 'padding': 'x' * 60_000}
        (tmp_path / name).write_text(json.dumps(payload, separators=(',', ':')))
    captured = collect_report_context(tmp_path)
    assert len(captured.model_dump_json().encode()) < MAX_ARTIFACT_BYTES // 2
    verification = captured.verification
    assert verification.status == 'failed'
    assert verification.omitted_artifacts
    assert verification.value
    assert set(verification.omitted_artifacts) | set(verification.value) >= set(names)
    assert {'test-verdict.json', 'remote-ci-verdict.json'} <= verification.value.keys()
    report = render_review_context(captured)
    assert 'omitted due to the report evidence budget' in report
    # The over-budget excerpt escapes recorded text exactly once.
    assert len(report) <= MAX_REVIEW_CONTEXT_CHARS
    assert '&amp;' not in report
    assert '&#10;' not in report
    assert '&quot;existing_evidence&quot;' in report
