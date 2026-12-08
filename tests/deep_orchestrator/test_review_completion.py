"""Snapshot-bound terminal contracts through the real runner and Git."""

from __future__ import annotations

import contextlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
from dataclasses import replace
from io import StringIO
from pathlib import Path
from typing import Any

import pytest
from rich.console import Console

from daydream import git_ops, json_utils, review_reporting, runner
from daydream.artifact_visibility import ArtifactSession, ArtifactVisibilityError
from daydream.dataset import LocalRecordStore
from daydream.deep import review_terminal
from daydream.findings import FindingsValidationError, load_findings_artifact
from daydream.host_tools import HostToolRejected
from daydream.pr_review import ReviewEvent, post_findings_from_artifact
from daydream.trajectory import RUN_DOCUMENT_NAME
from tests.deep_orchestrator.empty_synthesis_support import EmptyReviewBackend, empty_review_config
from tests.harness.console import collapse_panel_text
from tests.harness.dataset import read_records
from tests.harness.fake_gh import FakeGh
from tests.harness.git_helpers import bare_remote, git, init_repo
from tests.harness.trajectory import read_trajectory
from tests.test_artifact_visibility import _Entry, _walk_entry
from tests.test_deep_orchestrator import _pin_findings_pr
from tests.test_pr_review import _recording_fake_submit


class ReviewRun:
    def __init__(self, repo: Path, tmp: Path, patch: pytest.MonkeyPatch) -> None:
        self.repo, self.tmp, self.patch = repo, tmp, patch
        self.pr = _pin_findings_pr(patch, repo)
        self.output = tmp / 'findings.json'
        self.backend = EmptyReviewBackend(repo)
        self.config = empty_review_config(repo, tmp / RUN_DOCUMENT_NAME, findings_out=str(self.output), pr_number=7)
        patch.setattr('daydream.runner.create_backend', lambda *_a, **_k: self.backend)

    async def run(self, **overrides: Any) -> int:
        return await runner.run(replace(self.config, **overrides))

    def load(self) -> dict[str, Any]:
        artifact = load_findings_artifact(self.output, expected_repo='o/r', expected_pr_number=7,
                                         expected_head_sha=self.pr.head_sha)
        assert artifact.schema_version == 6 and artifact.head_sha == self.pr.head_sha
        data: dict[str, Any] = json.loads(self.output.read_text())
        revision = data['terminal_result']['analyzed_revision']
        assert (data['head_sha'], revision['head_sha'], revision['merge_base_sha']) == (
            self.pr.head_sha, self.pr.head_sha, self.pr.base_sha)
        return data


@pytest.fixture
def review(multi_stack_target: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, fake_gh: FakeGh) -> ReviewRun:
    """Every run answers ``gh`` through FakeGh, never the host binary or its credentials."""
    return ReviewRun(multi_stack_target, tmp_path, monkeypatch)


def scopes(data: dict[str, Any]) -> dict[str, Any]:
    return {s['scope_id']: s for s in data['terminal_result']['stack_outcomes']}


async def test_comment_pins_pr_head_independently_and_excludes_local_edits(
    review: ReviewRun, capsys: pytest.CaptureFixture[str],
) -> None:
    """Pin PR bytes independently; late capture corruption cannot authorize clean approval.

    Capture-owner tests miss settlement after the final model response and posting.
    """
    from collections.abc import AsyncIterator

    from daydream.backends import AgentEvent
    from daydream.pr_review import ClassifiedReviewPlan, ReviewEvent

    committed = git_ops.show(review.repo, review.pr.head_sha, 'api.py').decode()
    (review.repo / 'api.py').write_text('LOCAL_COMMIT = True\n')
    git(review.repo, 'add', 'api.py')
    git(review.repo, 'commit', '-m', 'local change beyond PR')
    local_head = git_ops.head_sha(review.repo)
    (review.repo / 'api.py').write_text('LOCAL_INDEX = True\n')
    git(review.repo, 'add', 'api.py')
    (review.repo / 'api.py').write_text('LOCAL_WORKING = True\n')
    (review.repo / 'untracked.py').write_text('LOCAL_UNTRACKED = True\n')
    before = (review.repo / '.git/index').read_bytes()
    plans: dict[str, ClassifiedReviewPlan] = {}
    captured_roots: list[Path] = []

    class CommittedReader(EmptyReviewBackend):
        async def execute(self, cwd: Path, prompt: str, *args: Any, **kwargs: Any) -> AsyncIterator[AgentEvent]:
            assert cwd != review.repo and (cwd / 'api.py').read_text() == committed
            assert not (cwd / 'untracked.py').exists()
            captured_roots.append(cwd)
            async for event in super().execute(cwd, prompt, *args, **kwargs):
                yield event

    review.backend = CommittedReader(review.repo)
    finalize = review_terminal.finalize_review

    def corrupt_before_finalization(ctx: Any, *args: Any, **kwargs: Any) -> int:
        (ctx.work.repo / 'api.py').unlink()
        return finalize(ctx, *args, **kwargs)

    review.patch.setattr(review_terminal, 'finalize_review', corrupt_before_finalization)
    review.patch.setattr('daydream.pr_review.post_classified_review', _recording_fake_submit(plans))
    # The summary of the terminal result cannot be rendered: the post falls back to the checked warnings.
    summarize = review_reporting.render_github_review_context

    def unrenderable(result: Any, **kwargs: Any) -> str:
        if result is not None:
            raise ValueError('summary cannot be rendered')
        return summarize(result, **kwargs)

    review.patch.setattr(review_reporting, 'render_github_review_context', unrenderable)
    assert await review.run(output_mode='comment', findings_out=None, approve_on_clean=True,
                            review_backend='codex') == 0
    assert read_trajectory((review.tmp / RUN_DOCUMENT_NAME))['extra']['review_backend'] == 'codex'
    plan = plans['plan']
    assert plan.review_summary == summarize(None, review_warnings=plan.review_warnings) and plan.review_warnings
    assert plan.pr.head_sha == review.pr.head_sha != local_head
    assert plan.pr.base_sha == review.pr.base_sha and plan.pr.pr_base_sha == review.pr.base_sha
    assert plan.event is ReviewEvent.COMMENT
    terminal = json.loads((review.repo / '.daydream/deep/committed-review.json').read_text())['terminal_result']
    assert terminal['analysis_state'] == 'incomplete'
    assert 'evidence_incomplete' in terminal['reason_codes']
    patch = (review.repo / '.daydream/diff.patch').read_text()
    assert 'LOCAL_' not in patch and patch
    assert captured_roots and all(not root.exists() for root in captured_roots)
    panel = collapse_panel_text(capsys)
    assert 'excludes local tracked and untracked edits' in panel
    assert 'Review summary unavailable: ValueError' in panel
    assert git_ops.head_sha(review.repo) == local_head and (review.repo / '.git/index').read_bytes() == before
    assert (review.repo / 'api.py').read_text() == 'LOCAL_WORKING = True\n'
    assert (review.repo / 'untracked.py').read_text() == 'LOCAL_UNTRACKED = True\n'


@pytest.mark.parametrize('case', ['dirty-no-diff', 'live'])
async def test_snapshot_boundaries(
    review: ReviewRun, fake_gh: FakeGh, case: str, capsys: pytest.CaptureFixture[str],
) -> None:
    """Analysis stays bound to the captured snapshot: dirty edits and a mid-run PR head advance never rebind it.

    'live' is a runner row: only a real review whose PR head moves after capture proves the pinned
    head is still analyzed and placed, with one lookup. Its produced artifact then meets the poster.
    Its change also adds route files whose legal names fall outside the model-path grammar.
    """
    if case == 'live':
        routes = ('src/routes/[slug]/+page.ts', 'app/routes/users.$userId.tsx')
        for route in routes:
            (review.repo / route).parent.mkdir(parents=True)
            (review.repo / route).write_text('export const a = 1;\nexport const b = 2;\n')
        git(review.repo, 'add', '.')
        git(review.repo, 'commit', '-m', 'add routes')
        review.pr = _pin_findings_pr(review.patch, review.repo)
        live, calls = review.pr, []

        def lookup(*_a: Any, **_k: Any) -> Any:
            calls.append(live)
            return live

        def advance(_prompt: str) -> None:
            nonlocal live
            live = replace(review.pr, head_sha=review.pr.base_sha)

        review.patch.setattr('daydream.pr_review.find_pr_by_number', lookup)
        review.backend = EmptyReviewBackend(review.repo, responder=advance)
        review.backend.review_claims = [{'title': 'Grounded defect', 'file': 'api.py', 'line': 2, 'severity': 'low'}, *(
            {'title': f'Route defect in {route}', 'file': route, 'line': 2, 'severity': 'low'} for route in routes)]
        scripted = review.backend._scripted_review

        synthesized = False

        def synthesize(prompt: str, binding: Any) -> dict[str, Any]:
            # Discovery submits its claims; challenge round 1 confirms them and synthesizes the api.py
            # claim with source_uids naming its predecessor; challenge round 2 confirms the synthesis alone.
            nonlocal synthesized
            value = scripted(prompt, binding)
            if 'verdicts' not in value or synthesized:
                return value
            synthesized = True
            token = prompt.split(' ', 1)[0]
            assignment = json.loads(prompt.split('\n')[1].removeprefix(f'{token} Committed review assignment: '))
            predecessor = next(c for c in assignment['claims'] if c['title'] == 'Grounded defect')
            lookup = binding.host_tools['review_source'].callback
            option = next(
                opt
                for opt in lookup({'target_id': 'api.py', 'path': None, 'historical_context': None, 'cursor': None})[
                    'target'
                ]['source_options']
                if opt['side'] == 'new'
            )
            return {
                **value,
                'claims': [{
                    'uid': '', 'revision': 0, 'source_uids': [predecessor['uid']],
                    'title': 'Grounded defect, restated',
                    'payload': {
                        **predecessor['payload'],
                        'claim': 'api.py line 2 changes the grounded behavior.',
                        'evidence_refs': [{key: option[key] for key in ('source_id', 'basis', 'source_range')}],
                    },
                }],
            }

        review.patch.setattr(review.backend, '_scripted_review', synthesize)
        assert await review.run(change_summary=True, risk=True) == 0
        post_review_stages = [
            stage for call in review.backend.calls
            for marker, stage in (
                ('review confidence findings packet', 'confidence'),
                ('review risk diff packet', 'risk'),
                ('change summary diff packet', 'summary'),
            )
            if marker in call['prompt'].lower()
        ]
        assert post_review_stages == ['confidence', 'risk', 'summary']
        assert collapse_panel_text(capsys).count(
            'Review complete: 3 confirmed findings. Confidence: 3/5. Risk: low.'
        ) == 1
        published_report = (review.repo / '.review-output.md').read_text()
        assert 'Confidence: 3/5. Implementation issues: ' in published_report
        assert 'Risk: low. Low risk: ' in published_report
        assert '## Change summary' in published_report
        assert '<tr><td><code>api.py</code></td><td>+1 / -1</td><td>Updated api.py | check &lt; 1.</td></tr>' in (
            published_report
        )
        data = review.load()
        result = data['terminal_result']
        assert result['analysis_state'] == 'complete'
        assert live.head_sha == review.pr.base_sha and git_ops.head_sha(review.repo) == review.pr.head_sha
        assert git_ops.show(review.repo, live.head_sha, 'api.py') and len(calls) == 1
        assert sorted((finding['path'], finding['title'], finding['placement'], finding['line'])
                      for finding in data['findings']) == sorted([
            ('api.py', 'Grounded defect, restated', 'inline', 2),
            *((route, f'Route defect in {route}', 'inline', 2) for route in routes)])
        assert result['analyzed_revision']['pr_base_sha'] == review.pr.base_sha
        # The poster takes that produced artifact only for the event it was produced for: a moved head, another
        # repository or another pull request is refused before any GitHub call.
        printed = StringIO()

        def post(artifact: Path = review.output, **facts: Any) -> int:
            return post_findings_from_artifact(review.repo, artifact, console=Console(file=printed, width=200), **{
                'pr_number': 7, 'head_sha': review.pr.head_sha, 'repo': 'o/r', 'approve_on_clean': True, **facts})

        produced = len(fake_gh.process_calls())
        for changed in ({'head_sha': live.head_sha}, {'repo': 'o/other'}, {'pr_number': 8}):
            assert post(**changed) == 1, changed
        assert len(fake_gh.process_calls()) == produced
        assert post() == 0
        (posted,) = fake_gh.calls('POST', 'repos/o/r/pulls/7/reviews')
        # A complete review whose only findings the reviewer rated low earns the opted-in approval.
        assert (posted.payload['event'], posted.payload['commit_id']) == ('APPROVE', review.pr.head_sha)
        assert sorted((comment['path'], comment['line']) for comment in posted.payload['comments']) == sorted([
            ('api.py', 2), *((route, 2) for route in routes)])
        # An incomplete review still exports its admitted finding with truthful coverage, and never approves.
        # Discovery admits its claim and all but one decision, then calls tools until its allowance is spent.
        review.backend.review_undecided = 1
        del review.backend.review_claims[1:]

        def exhaust(prompt: str, binding: Any) -> dict[str, Any]:
            value = scripted(prompt, binding)
            if 'verdicts' in value:
                return value
            token = prompt.split(' ', 1)[0]
            assignment = json.loads(prompt.split('\n')[1].removeprefix(f'{token} Committed review assignment: '))
            undecided_id = next(tid for tid in assignment['work']['targets']['ids']
                                if tid not in {t['target_id'] for t in value['targets']})
            # A rejected final batch keeps its valid decisions and claim on close, leaving the rejected target
            # undecided so the incomplete review still exports its admitted finding with truthful coverage.
            rejected_final = {
                'targets': [*value['targets'], {'target_id': undecided_id, 'status': 'not_reviewed',
                                                'reason': '', 'evidence_refs': []}],
                'claims': value['claims'],
            }
            binding.admit('final-partial', 'structured_output', rejected_final, terminal=True)
            with contextlib.suppress(HostToolRejected):
                binding.submit('final-partial', rejected_final)
            while True:
                with contextlib.suppress(HostToolRejected):
                    binding.admit(f'read-{binding.calls}', 'read', {})

        review.patch.setattr(review.backend, '_scripted_review', exhaust)
        live, partial = review.pr, review.tmp / 'incomplete.json'
        capsys.readouterr()
        assert await review.run(findings_out=str(partial), change_summary=True) == 0
        # The console says the review is unfinished, with what was left and the profile key that raises the
        # spent allowance, though the run exits 0; the report and the pull request notice say it once.
        allowance = ('The review used up its allowance before it finished; raise {0}reviewer_tool_call_budget{1} '
                     'under {0}[pipeline]{1} in the review profile. The review multiplies '
                     '{0}reviewer_tool_call_budget{1} and {0}reviewer_investigation_budget_s{1} by the '
                     '{0}scale{1} its {0}settings.limits{1} record.')
        assert collapse_panel_text(capsys).count(
            'Review incomplete: 1 confirmed finding. Not finished: challenge: host_tool_budget_exhaustion; '
            'committed:00000: host_tool_budget_exhaustion. '
            + allowance.format('', '') + ' Confidence: unscored (incomplete_coverage).') == 1
        incomplete_report = (review.repo / '.review-output.md').read_text()
        assert incomplete_report.count(allowance.format('<code>', '</code>')) == 1
        assert '## Change summary' in incomplete_report and 'Risk:' not in incomplete_report
        exported = json.loads(partial.read_text())
        assert exported['terminal_result']['analysis_state'] == 'incomplete'
        # The cause is the discovery dispatch's own stop, not the unfinished work it left behind.
        cause = exported['terminal_result']['cause']
        assert (cause['code'], cause['owner'], cause['attempts']) == (
            'host_tool_budget_exhaustion', 'committed:discovery', 1)
        # The summary beside the sealed review counts the undecided target and the dispatch's budget stop.
        summary = json.loads((review.repo / '.daydream/deep/review-summary.json').read_text())
        assert summary['counts']['targets'] == {'planned': 5, 'reviewed': 4, 'not_reviewed': 1}
        assert summary['budget_stops'] == {'host_tool_budget_exhaustion': 1}
        assert [finding['title'] for finding in exported['findings']] == ['Grounded defect']
        assert post(partial) == 0
        notice = fake_gh.calls('POST', 'repos/o/r/pulls/7/reviews')[-1].payload
        assert notice['event'] == 'COMMENT' and len(notice['comments']) == 1
        body = notice['body']
        assert '**Review incomplete.**\n\n- committed:00000: host_tool_budget_exhaustion' in body
        assert '- challenge: host_tool_budget_exhaustion' in body
        assert body.count(allowance.format('<code>', '</code>')) == 1
        # A delivery GitHub does not confirm is reported as unconfirmed, never as posted.
        fake_gh.set_response('POST', 'repos/o/r/pulls/7/reviews', {'__error__': 'HTTP 422: unprocessable'})
        assert post() == 1 and 'Could not confirm the PR review was posted' in ' '.join(printed.getvalue().split())
        return
    prior = {'.daydream/deep/history.json': '{"prior": true}\n',
             '.daydream/deep/merged-items.json': '{"items": [{"item_uid": "item:old"}]}\n',
             '.daydream/recommended.patch': 'prior recommended patch\n',
             '.review-output.md': '# Review\n\n## Issues\n1. [obsolete.py:9] PRIOR_FINDING\n\n'
                                  '## Held Findings\n2. [obsolete.py:10] PRIOR_HELD\n\n## Diagrams\nPRIOR_DIAGRAM\n'}
    for name, text in prior.items():
        path = review.repo / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text)
    git(review.repo, 'checkout', 'main')
    review.pr = _pin_findings_pr(review.patch, review.repo)
    (review.repo / 'api.py').write_text('DIRTY = True\n')
    assert await review.run(change_summary=True, risk=True) == 0
    result = review.load()['terminal_result']
    assert result['analysis_state'] == 'complete'
    assert review.backend.calls == []
    assert (review.repo / 'api.py').read_text() == 'DIRTY = True\n'
    assert 'DIRTY = True' not in (review.repo / '.daydream/diff.patch').read_text()
    report = (review.repo / '.review-output.md').read_text()
    assert all(marker not in report for marker in ('PRIOR_FINDING', 'PRIOR_HELD', 'PRIOR_DIAGRAM', '## Change summary'))
    sealed_empty = json.loads((review.repo / '.daydream/deep/committed-review.json').read_text())
    assert sealed_empty['change_summary']['unavailable'] == 'no_changes'
    assert 'Risk: unrated (nothing_reviewed).' in report
    assert 'No confirmed findings.' in report and result['run_id'] in report
    assert (review.repo / '.daydream/deep/review-output.md').read_text() == report


@pytest.mark.parametrize('fault', ['absent-install', 'prior-install', 'staging', 'later-run-moved-checkout',
                                   'later-run-private-store-lost', 'later-run-sealed-result-touched'])
async def test_atomic_public_failure(
    review: ReviewRun, fault: str, artifact_runtime_root: Path, capsys: pytest.CaptureFixture[str],
) -> None:
    """A failed public install or staging leaves the destination absent or byte-identical to the prior export.

    What one review publishes never refuses a later run in that checkout: not after the checkout moved,
    the private store was lost, or the sealed result was rewritten in place.
    """
    if fault.startswith('later-run'):
        assert await review.run() == 0
        (sealed,) = (review.repo / '.daydream').rglob('committed-review.json')
        first = json.loads(sealed.read_text())['run_id']
        repo = review.repo
        if fault.endswith('moved-checkout'):
            repo = review.tmp / 'moved-checkout'
            review.repo.rename(repo)
            review.backend._target = repo
        elif fault.endswith('private-store-lost'):
            shutil.rmtree(artifact_runtime_root.parent)
        else:
            sealed.write_text(sealed.read_text() + '\n')
        calls = len(review.backend.calls)
        assert await review.run(target=str(repo)) == 0
        assert len(review.backend.calls) > calls
        # Each run says how its review ended.
        assert collapse_panel_text(capsys).count('Review complete: no confirmed findings.') == 2
        (resealed,) = (repo / '.daydream').rglob('committed-review.json')
        assert json.loads(resealed.read_text())['run_id'] != first
        # Only a registered public name is published, so an earlier build meets nothing it would refuse either.
        assert {path.name for path in (repo / '.daydream').iterdir()} <= {
            'deep', 'runs', 'diff.patch', 'hunk-index.json'}
        return
    if fault == 'prior-install':
        assert await review.run() == 0
    prior = review.output.read_bytes() if review.output.exists() else None
    output_parent = review.output.parent.stat()
    link, stage, allocate = os.link, json_utils._stage_bytes, tempfile.mkstemp
    injected: list[bool] = []
    staging_findings = False
    def fail_link(source: Any, destination: Any, **kwargs: Any) -> None:
        parent_fd = kwargs.get('dst_dir_fd')
        anchored_output = False
        if parent_fd is not None and Path(destination) == Path(review.output.name):
            parent = os.fstat(parent_fd)
            anchored_output = (parent.st_dev, parent.st_ino) == (output_parent.st_dev, output_parent.st_ino)
        if (Path(destination) == review.output or anchored_output) and not injected:
            injected.append(True)
            raise OSError('public install failed')
        link(source, destination, **kwargs)
    def observe_stage(path: Path, content: bytes, **kwargs: Any) -> Path:
        nonlocal staging_findings
        staging_findings = b'"terminal_result"' in content
        try:
            return stage(path, content, **kwargs)
        finally:
            staging_findings = False
    def fail_allocation(*args: Any, **kwargs: Any) -> tuple[int, str]:
        if staging_findings:
            injected.append(True)
            raise OSError('findings staging failed')
        return allocate(*args, **kwargs)
    review.patch.setattr(os, 'link', fail_link)
    if fault == 'staging':
        review.patch.setattr(json_utils, '_stage_bytes', observe_stage)
        review.patch.setattr(tempfile, 'mkstemp', fail_allocation)
    assert await review.run() == 1 and injected
    assert review.output.read_bytes() == prior if prior else not review.output.exists()


# Source-loss and replacement-checkout rows are runner rows: only the real terminal export after
# admission can lose its checkout, read retained bytes, and install privately.
@pytest.mark.parametrize('fault', ['coverage', 'fix', 'projection', 'unconfined-path', 'retired-lens', 'report',
                                   'pipeline', 'source-loss', 'placement-replacement-worktree', 'publication'])
async def test_finalization_boundary(review: ReviewRun, capsys: pytest.CaptureFixture[str], fault: str) -> None:
    """A failure after admission publishes typed coverage atomically, never live or replaced Git."""
    force_worktree = fault.endswith('-worktree')
    if force_worktree:
        git(review.repo, 'remote', 'add', 'origin', str(bare_remote(review.tmp / 'origin.git')))
        git(review.repo, 'push', 'origin', 'main')
    error = RuntimeError('original provider error')
    stage, read, allocate, show = json_utils._stage_bytes, Path.read_text, tempfile.mkstemp, git_ops.show
    state: dict[str, Any] = {'failed': False, 'writes': [], 'export': None}
    staging_coverage = False
    real_run = subprocess.run
    def fault_at_placement(args: Any, **kwargs: Any) -> subprocess.CompletedProcess[Any]:
        if ('placement' in fault and state['failed'] and 'replacement_git' not in state
                and args == ['git', 'diff', '--name-only', '-z', review.pr.base_sha, review.pr.head_sha]):
            review.repo.rename(review.tmp / 'removed-source')
            init_repo(review.repo)
            (review.repo / 'replacement.bin').write_bytes(b'replacement\x00\xff')
            state['replacement_git'] = []
            _walk_entry(review.repo, review.repo / '.git', state['replacement_git'])
        return real_run(args, **kwargs)
    def observe_stage(path: Path, content: bytes, **kwargs: Any) -> Path:
        nonlocal staging_coverage
        staging_coverage = path.name == 'review-coverage.json'
        if staging_coverage:
            state['writes'].append((state['failed'], content))
        if b'"terminal_result"' in content and path.name != 'committed-review.json':
            state['export'] = (path, content)
        try:
            return stage(path, content, **kwargs)
        finally:
            staging_coverage = False
    def fail_allocation(*args: Any, **kwargs: Any) -> tuple[int, str]:
        if fault == 'coverage' and staging_coverage:
            raise OSError('coverage staging failed')
        return allocate(*args, **kwargs)
    def faulty_read(path: Path, *args: Any, **kwargs: Any) -> str:
        text = read(path, *args, **kwargs)
        if path.name != 'merged-items.json' or fault not in ('projection', 'unconfined-path', 'retired-lens'):
            return text
        if fault == 'projection':
            return '[' * 100_000
        # An extension step rewrote the items onto paths outside the repository, or onto a retired lens.
        payload = json.loads(text)
        for item in payload['items']:
            if fault == 'retired-lens':
                item['lens'] = 'wonder'
            else:
                item['file'] = '../' + item['file']
        return json.dumps(payload)
    def retained_source_only(target: Path, *args: Any, **kwargs: Any) -> bytes:
        if target == review.repo and fault == 'source-loss' and state['failed']:
            pytest.fail('terminal export attempted to read live Git after source loss')
        return show(target, *args, **kwargs)
    def fail_fix(prompt: str) -> Any:
        if fault == 'fix' and prompt.lower().startswith(('fix this issue', 'fix these')):
            state['failed'] = True
            return [error]
        return None
    def after_acceptance(kind: str) -> None:
        # The challenge's verdict is admitted; the native conversation then fails and the checkout is lost.
        if kind == 'challenge' and fault in ('source-loss', 'placement-replacement-worktree'):
            state['failed'] = True
            if fault == 'source-loss':
                review.repo.rename(review.tmp / 'removed-source')
            raise error
    review.patch.setattr(json_utils, '_stage_bytes', observe_stage)
    review.patch.setattr(tempfile, 'mkstemp', fail_allocation)
    review.patch.setattr(Path, 'read_text', faulty_read)
    review.patch.setattr(git_ops, 'show', retained_source_only)
    review.patch.setattr('daydream.git_ops.process.subprocess.run', fault_at_placement)
    review.backend = EmptyReviewBackend(review.repo, responder=fail_fix)
    review.backend.review_claims = [{'title': 'Grounded defect', 'file': 'api.py', 'line': 2}]
    review.backend.review_after_acceptance = after_acceptance
    if fault == 'projection':
        # The challenge calls tools until its allowance is spent, so the review is also unfinished.
        scripted = review.backend._scripted_review

        def exhaust_challenge(prompt: str, binding: Any) -> dict[str, Any]:
            value = scripted(prompt, binding)
            while 'verdicts' in value:
                with contextlib.suppress(HostToolRejected):
                    binding.admit(f'read-{binding.calls}', 'read', {})
            return value

        review.patch.setattr(review.backend, '_scripted_review', exhaust_challenge)
    if fault == 'fix':
        assert await review.run(output_mode='loop', findings_out=None, test_command=f'{sys.executable} -c pass') == 1
        saved_path = review.repo / '.daydream/deep/review-coverage.json'
        assert state['failed'] and state['writes'] and all(not after for after, _ in state['writes'])
        assert saved_path.read_bytes() == state['writes'][-1][1]
        saved = json.loads(saved_path.read_text())
        assert all(s['status'] == 'complete' for s in saved['stack_outcomes'] + saved['phase_outcomes'])
        return
    if fault == 'report':
        # A report that cannot be refreshed is a diagnostic: the sealed review and its export still stand.
        def unavailable(*_a: Any, **_k: Any) -> Any:
            raise OSError('report refresh failed')
        review.patch.setattr(review_terminal, 'refresh_review_report', unavailable)
        assert await review.run() == 0
        assert 'Review report unavailable: OSError' in collapse_panel_text(capsys)
        data = review.load()
        assert [finding['title'] for finding in data['findings']] == ['Grounded defect']
        assert data['terminal_result']['analysis_state'] == 'complete'
        return
    if fault == 'pipeline':
        # A flow step that fails after the review seals it as unfinished, with the failure retained run-wide.
        def broken_step(*_a: Any, **_k: Any) -> Any:
            raise RuntimeError('flow step failed')
        review.patch.setattr('daydream.deep.merge_steps.review_output_path_for', broken_step)
        with pytest.raises(RuntimeError, match='flow step failed'):
            await review.run()
        sealed = json.loads((review.repo / '.daydream/deep/committed-review.json').read_text())
        result = sealed['terminal_result']
        assert (result['analysis_state'], result['reason_codes']) == ('incomplete', ['backend_failure'])
        # The failed step is the cause: its run-wide entry's stop, with its exception type and no message.
        assert (result['cause']['owner'], result['cause']['error']['type']) == ('pipeline', 'RuntimeError')
        assert sealed['execution'][-1]['stop'] == result['cause']
        assert [finding['title'] for finding in sealed['findings']] == ['Grounded defect']
        # No allowance was spent, so neither the console, the report nor the notice names a key to raise.
        panel = collapse_panel_text(capsys)
        assert 'Review incomplete: 1 confirmed finding. Not finished: ' in panel
        notice = review_reporting.render_github_review_context(result)
        report = (review.repo / '.review-output.md').read_text()
        assert '**Review incomplete.**' in notice and '## Review outcome' in report
        assert 'No confirmed findings.' not in notice and 'could not be read' not in notice
        assert all('used up its allowance' not in text for text in (panel, notice, report))
        return
    store = LocalRecordStore(review.tmp / 'records')
    if fault == 'publication':
        # Public installation of a sealed, complete review fails; no record may be stored or uploaded before it.
        def fail_publication(*_a: Any, **_k: Any) -> None:
            state['records_before_publication'] = store.record_index()['runs']
            raise ArtifactVisibilityError('public installation failed')
        review.patch.setattr(ArtifactSession, 'finalize_frozen', fail_publication)
    # A retired lens is rewritten in comment mode, where the failed outcome is also posted.
    plans: dict[str, Any] = {}
    comment = {'output_mode': 'comment', 'findings_out': None} if fault == 'retired-lens' else {}
    if comment:
        review.patch.setattr('daydream.pr_review.post_classified_review', _recording_fake_submit(plans))
    # The reviewer retains its own failures, so every row ends as an exit status, never as an exception.
    assert await review.run(dataset_capture=fault in ('source-loss', 'publication'), dataset_store_path=store.root,
                            force_worktree=force_worktree, **comment) == 1
    panel = collapse_panel_text(capsys)
    if fault == 'publication':
        assert 'public installation failed' in panel and state['records_before_publication'] == []
        raw = read_records(store).runs
        assert len(raw) == 1 and raw[0]['outcome'] == 'failed'
        return
    if fault == 'coverage':
        assert state['writes'] and state['export'] is None and not review.output.exists()
        assert 'Terminal review finalization failed: coverage staging failed' in panel
        with pytest.raises(FindingsValidationError):
            review.load()
        return
    if fault in ('unconfined-path', 'retired-lens'):
        # The confirmed finding is never delivered on an unconfined path or a retired lens, nor posted from a
        # retired lens in comment mode; the sealed result keeps it.
        sealed = json.loads((review.repo / '.daydream/deep/committed-review.json').read_text())
        assert [finding['payload']['file'] for finding in sealed['findings']] == ['api.py']
        if comment:
            plan, result = plans.pop('plan'), sealed['terminal_result']
            assert plan.event is ReviewEvent.COMMENT and plan.inline == plan.file_level == plan.body_only == ()
            assert 'Merged items are unusable; posting the review outcome without findings.' in panel
            summary = plan.review_summary
        else:
            data = review.load()
            result = data['terminal_result']
            assert data['findings'] == []
            summary = review_reporting.render_github_review_context(result)
        assert result['reason_codes'] == ['malformed_artifact']
        assert (result['analysis_state'], result['projection_valid']) == ('failed', False)
        assert 'Review failed: no confirmed findings delivered (the reviewer confirmed 1).' in panel
        # Every scope finished, so the notice says only why it carries no findings, never that the review stopped.
        assert summary == (
            '⚠️ **Review failed.**\n\nThe findings could not be read after the review; the sealed result keeps them.')
        return
    if fault == 'projection':
        data = review.load()
        result = data['terminal_result']
        assert data['findings'] == []
        assert result['reason_codes'] == ['host_tool_budget_exhaustion', 'malformed_artifact']
        # The spent challenge fails the pipeline and alone leaves the analysis incomplete; the unreadable
        # findings make it failed.
        assert (result['pipeline_state'], result['analysis_state'], result['projection_valid']) == (
            'failed', 'failed', False)
        assert all(s['status'] == 'complete' for s in scopes(data).values())
        # The report states the failure; it never calls a review with a sealed finding clean.
        report = (review.repo / '.review-output.md').read_text()
        assert 'No confirmed findings.' not in report
        # The posted summary says why it carries no findings, as the local report does.
        unreadable = 'The findings could not be read after the review; the sealed result keeps them.'
        assert unreadable in report and unreadable in review_reporting.render_github_review_context(result)
        assert report.count('The review used up its allowance before it finished; raise '
                            '<code>reviewer_tool_call_budget</code>') == 1
        return
    assert not review.output.exists() and state['export'] is not None
    private_path, private_bytes = state['export']
    assert private_path.read_bytes() == private_bytes
    retained = json.loads(private_bytes)
    result = retained['terminal_result']
    assert (result['analysis_state'], result['projection_valid']) == ('incomplete', True)
    assert [(finding['title'], finding['placement'], finding['line']) for finding in retained['findings']] == [
        ('Grounded defect', 'inline', 2)]
    assert 'Terminal review finalization failed' not in panel
    if fault == 'source-loss':
        assert not review.repo.exists() and 'artifact source is unavailable' in panel
        raw = read_records(store).runs
        # The run exits 1 because its source is gone, so its record cannot say it succeeded.
        assert len(raw) == 1 and raw[0]['outcome'] == 'failed'
        assert raw[0]['completeness']['terminal_review'] == 'available'
        findings = raw[0]['findings']['value']
        assert [item['description'] for item in findings['items']] == ['Grounded defect']
        coverage = findings['terminal_coverage']
        assert coverage['run_id'] == raw[0]['run_id'] == result['run_id']
        assert [(p['phase'], p['status'], p['reason_codes']) for p in coverage['phase_outcomes']] == [
            ('challenge', 'incomplete', ['backend_failure']), ('cross_assignment', 'complete', [])]
        assert coverage['analyzed_revision'] == result['analyzed_revision']
        assert coverage['analyzed_revision']['head_sha'] == review.pr.head_sha
        assert coverage['stack_outcomes'] == result['stack_outcomes']
        return
    assert 'artifact source directory identity changed' in panel
    after: list[_Entry] = []
    _walk_entry(review.repo, review.repo / '.git', after)
    assert after == state['replacement_git']
    assert (review.repo / 'replacement.bin').read_bytes() == b'replacement\x00\xff'
