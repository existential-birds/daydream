"""Snapshot-bound terminal contracts through the real runner and Git."""
import contextlib
import json
import pkgutil
import subprocess
import sys
from dataclasses import replace
from io import StringIO
from pathlib import Path
from typing import TYPE_CHECKING, Any, NoReturn, cast

import pytest
from rich.console import Console

from daydream import review_output, runner
from daydream.commands.admin import ArtifactEvent, publish_findings_artifact
from daydream.evidence.models import RUN_DOCUMENT_NAME
from daydream.findings import load_findings_artifact
from daydream.git.repo import GitRepo
from daydream.host_tools import HostToolRejected
from daydream.review_publish.models import PRInfo
from daydream.review_result import review_warnings
from daydream.run_spec import EvidenceOptions, FindingsExportMode, FixLoopMode, PinnedPRTarget, PRCommentMode, RunMode
from tests.harness.dataset import read_runs
from tests.harness.git_helpers import TreeEntry, bare_remote, git, init_repo, tree_entries
from tests.harness.review_agent import assignment_of, lookup
from tests.harness.specs import collapse_panel_text, make_spec
from tests.harness.stub_backend import StubBackend, judge_packet
from tests.harness.trajectory import read_trajectory

if TYPE_CHECKING:
    from collections.abc import AsyncIterator, Callable

    from daydream.backends import AgentEvent, AgentRequest
    from daydream.deep.review_state import DeepRun
    from daydream.host_tools import HostToolBinding
    from tests.harness.fake_gh import FakeGitHubClient
    ReviewAnswer = Callable[[str, HostToolBinding], dict[str, Any]]
    ReviewScript = Callable[[ReviewAnswer, str, HostToolBinding], dict[str, Any]]
ALLOWANCE = ('The review used up its allowance before it finished; raise {0}reviewer_tool_call_budget{1} '
             'under {0}[pipeline]{1} in the review profile. The review multiplies '
             '{0}reviewer_tool_call_budget{1} and {0}reviewer_investigation_budget_s{1} by the '
             '{0}scale{1} its {0}settings.limits{1} record.')
UNREADABLE = 'The findings could not be read after the review; the sealed result keeps them.'
REVIEWS, ROUTES = 'repos/o/r/pulls/7/reviews', ('src/routes/[slug]/+page.ts', 'app/routes/users.$userId.tsx')
pytestmark = pytest.mark.usefixtures('fake_gh')
def _pin_findings_pr(monkeypatch: pytest.MonkeyPatch, target: Path) -> PRInfo:
    base = git(target, "rev-parse", "main")
    pr = PRInfo(number=7, head_sha=git(target, "rev-parse", "HEAD"), base_sha=base, base_ref="main",
                head_ref="feature", owner="o", repo="r", url="https://example.invalid/pr/7", pr_base_sha=base)
    monkeypatch.setattr("daydream.review_publish.placement.find_pr_by_number", lambda _target_dir, _n, **_kwargs: pr)
    return pr
class EmptyReviewBackend(StubBackend):
    def __init__(self, target: Path, *, responder: Callable[[str], None] | None = None) -> None:
        super().__init__(target)
        self.review_claims, self.responder = [], responder
        self.review_script: ReviewScript | None = None
    def _scripted_review(self, prompt: str, binding: HostToolBinding) -> dict[str, Any]:
        answer = super()._scripted_review
        return answer(prompt, binding) if self.review_script is None else self.review_script(answer, prompt, binding)
    async def execute(self, cwd: Path, request: AgentRequest) -> AsyncIterator[AgentEvent]:
        if self.responder is not None:
            self.responder(request.prompt)
        async for event in super().execute(cwd, request):
            yield event
class ReviewRun:
    def __init__(self, repo: Path, tmp: Path, patch: pytest.MonkeyPatch) -> None:
        self.repo, self.tmp, self.patch = repo, tmp, patch
        self.pr, self.output = _pin_findings_pr(patch, repo), tmp / 'findings.json'
        self.backend = EmptyReviewBackend(repo)
        self.spec = make_spec(repo, FindingsExportMode(self.output), git=PinnedPRTarget(number=7, base='main'),
                              evidence=EvidenceOptions(trajectory_path=tmp / RUN_DOCUMENT_NAME))
        patch.setattr('daydream.run_session.create_backend', lambda *_a, **_k: self.backend)
    async def run(self, mode: RunMode | None = None, *, worktree: bool = False, change_summary: bool | None = None,
                  risk: bool | None = None, approve_on_clean: bool = False) -> int:
        review = replace(self.spec.review, change_summary=change_summary, risk=risk, approve_on_clean=approve_on_clean)
        return await runner.run(replace(self.spec, mode=mode or self.spec.mode, review=review,
                                        git=replace(PinnedPRTarget(number=7, base='main'), worktree=worktree)))
    def load(self, path: Path | None = None) -> dict[str, Any]:
        target = path or self.output
        artifact = load_findings_artifact(target, expected_repo='o/r', expected_pr_number=7,
                                          expected_head_sha=self.pr.head_sha)
        data: dict[str, Any] = json.loads(target.read_text())
        rev = data['terminal_result']['analyzed_revision']
        assert ((artifact.schema_version, artifact.head_sha), rev['head_sha'], rev['merge_base_sha']) == (
            (8, self.pr.head_sha), self.pr.head_sha, self.pr.base_sha)
        return data
    def sealed(self) -> dict[str, Any]:
        value: dict[str, Any] = json.loads((self.repo / '.daydream/deep/committed-review.json').read_text())
        return value
    def report(self) -> str:
        return (self.repo / '.review-output.md').read_text()
    def grounded(self, responder: Callable[[str], None] | None = None) -> None:
        self.backend = EmptyReviewBackend(self.repo, responder=responder)
        self.backend.review_claims = [{'title': 'Grounded defect', 'file': 'api.py', 'line': 2}]
    def capture(self) -> Path:
        store = self.tmp / 'records'
        self.spec = replace(self.spec, evidence=replace(self.spec.evidence, capture=True, store_path=store))
        return store
    def post(self, artifact: Path | None = None, printed: StringIO | None = None, *, repo: str = 'o/r',
             pr_number: int = 7, head_sha: str | None = None) -> int:
        event=ArtifactEvent(repo=repo,pr_number=pr_number,head_sha=head_sha or self.pr.head_sha,approve_on_clean=True)
        return publish_findings_artifact(artifact or self.output, event, auth=None,
                                         console=Console(file=printed or StringIO(), width=200))
class Staging:
    def __init__(self, patch: pytest.MonkeyPatch, refuse: Callable[[Path, bytes], bool] = lambda *_: False) -> None:
        stage = _original('daydream.json_utils._stage_bytes')
        self.staged: list[tuple[Path, bytes]] = []
        def observe(path: Path, content: bytes, **kwargs: object) -> Path:
            if refuse(path, content):
                raise OSError('staging failed')
            self.staged.append((path, content))
            staged: Path = stage(path, content, **kwargs)
            return staged
        patch.setattr('daydream.json_utils._stage_bytes', observe)
    def exports(self) -> list[tuple[Path, bytes]]:
        return [(p, c) for p, c in self.staged if b'"terminal_result"' in c and p.name != 'committed-review.json']
_original: Callable[..., Any] = pkgutil.resolve_name
def _restate_first_challenge() -> ReviewScript:
    done = False
    def script(answer: ReviewAnswer, prompt: str, binding: HostToolBinding) -> dict[str, Any]:
        nonlocal done
        value = answer(prompt, binding)
        if 'verdicts' not in value or done:
            return value
        done = True
        pred = next(c for c in assignment_of(prompt)['claims'] if c['title'] == 'Grounded defect')
        opt = next(o for o in lookup(binding, 'api.py')['source_options'] if o['side'] == 'new')
        payload = {**pred['payload'], 'claim': 'api.py line 2 changes the grounded behavior.',
                   'evidence_refs': [{k: opt[k] for k in ('source_id', 'basis', 'source_range')}]}
        return {**value, 'claims': [{'uid': pred['uid'], 'revision': pred['revision'],
                                     'title': 'Grounded defect, restated', 'payload': payload}]}
    return script
def _route_review(review: ReviewRun) -> None:
    for route in ROUTES:
        (review.repo / route).parent.mkdir(parents=True)
        (review.repo / route).write_text('export const a = 1;\nexport const b = 2;\n')
    git(review.repo, 'add', '.')
    git(review.repo, 'commit', '-m', 'add routes')
    review.pr = _pin_findings_pr(review.patch, review.repo)
    review.backend.review_claims = [{'title': 'Grounded defect', 'file': 'api.py', 'line': 2, 'severity': 'low'}, *(
        {'title': f'Route defect in {r}', 'file': r, 'line': 2, 'severity': 'low'} for r in ROUTES)]
@pytest.fixture
def review(multi_stack_target: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> ReviewRun:
    return ReviewRun(multi_stack_target, tmp_path, monkeypatch)
async def test_comment_pins_pr_head_independently_and_excludes_local_edits(
    review: ReviewRun, fake_gh: FakeGitHubClient, capsys: pytest.CaptureFixture[str],
) -> None:
    repo = review.repo
    committed = GitRepo(repo).show(review.pr.head_sha, 'api.py').decode()
    (repo / 'api.py').write_text('LOCAL_COMMIT = True\n')
    git(repo, 'commit', '-am', 'local change beyond PR')
    local_head = GitRepo(repo).head_sha()
    (repo / 'api.py').write_text('LOCAL_INDEX = True\n')
    git(repo, 'add', 'api.py')
    (repo / 'api.py').write_text('LOCAL_WORKING = True\n')
    (repo / 'untracked.py').write_text('LOCAL_UNTRACKED = True\n')
    before, roots = (repo / '.git/index').read_bytes(), []
    class CommittedReader(EmptyReviewBackend):
        def execute(self, cwd: Path, request: AgentRequest) -> AsyncIterator[AgentEvent]:
            assert ((cwd / 'api.py').read_text() == committed, (cwd / 'untracked.py').exists()) == (True, False)
            roots.append(cwd)
            return super().execute(cwd, request)
    review.backend = CommittedReader(repo)
    finalize = _original('daydream.deep.review_terminal.finalize_review')
    def corrupt(ctx: DeepRun, *args: object, **kwargs: object) -> int:
        (ctx.session.work.repo / 'api.py').unlink()
        code: int = finalize(ctx, *args, **kwargs)
        return code
    review.patch.setattr('daydream.deep.review_terminal.finalize_review', corrupt)
    (repo / '.daydream.toml').write_text('[phases.review]\nbackend = "codex"\n')
    assert await review.run(PRCommentMode(), approve_on_clean=True) == 0
    term, (posted,) = review.sealed()['terminal_result'], fake_gh.calls('POST', REVIEWS)
    assert ('evidence_incomplete' in term['reason_codes'],
            review_output.render_github_review_context(term, review_warnings=review_warnings(term))
            in posted.payload['body'], 'excludes local tracked and untracked edits' in collapse_panel_text(capsys)) == (
        True, True, True)
    assert (read_trajectory(review.tmp / RUN_DOCUMENT_NAME)['extra']['review_backend'],
            posted.payload['event'], posted.payload['commit_id'], GitRepo(repo).head_sha() == local_head,
            (repo / '.git/index').read_bytes() == before, (repo / 'api.py').read_text(),
            (repo / 'untracked.py').read_text(), 'LOCAL_' not in (repo / '.daydream/diff.patch').read_text(),
            bool(roots), not any(root.exists() or root == repo for root in roots)) == (
        'codex', 'COMMENT', review.pr.head_sha, True, True, 'LOCAL_WORKING = True\n',
        'LOCAL_UNTRACKED = True\n', True, True, True)
async def test_moved_pr_head_stays_pinned_and_posts_only_for_its_event(
    review: ReviewRun, fake_gh: FakeGitHubClient, capsys: pytest.CaptureFixture[str],
) -> None:
    _route_review(review)
    live, calls = review.pr, []
    def lookup(*_a: object, **_k: object) -> PRInfo:
        calls.append(live)
        return live
    def advance(_prompt: str) -> None:
        nonlocal live
        live = replace(review.pr, head_sha=review.pr.base_sha)
    review.patch.setattr('daydream.review_publish.placement.find_pr_by_number', lookup)
    claims, review.backend = review.backend.review_claims, EmptyReviewBackend(review.repo, responder=advance)
    review.backend.review_claims, review.backend.review_script = claims, _restate_first_challenge()
    assert await review.run(change_summary=True, risk=True) == 0
    assert [judged[0] for call in review.backend.calls
            if (judged := judge_packet(call['prompt'])) is not None] == ['summary', 'confidence', 'risk']
    assert collapse_panel_text(capsys).count('Review complete: 3 confirmed findings. Confidence: 3/5. Risk: low.') == 1
    assert all(line in review.report() for line in ('Confidence: 3/5. Implementation issues: ',
                                                    'Risk: low. Low risk: ', '## Change summary'))
    data = review.load()
    assert (data['terminal_result']['analysis_state'], len(calls),
            sorted((f['path'], f['title'], f['placement'], f['line']) for f in data['findings'])) == (
        'complete', 1, sorted([('api.py', 'Grounded defect, restated', 'inline', 2),
            *((route, f'Route defect in {route}', 'inline', 2) for route in ROUTES)]))
    assert [review.post(head_sha=live.head_sha), review.post(repo='o/other'), review.post(pr_number=8)] == [1, 1, 1]
    assert (fake_gh.calls('POST', REVIEWS), review.post()) == ([], 0)
    (posted,) = fake_gh.calls('POST', REVIEWS)
    assert (posted.payload['event'], posted.payload['commit_id'], sorted(
        (comment['path'], comment['line']) for comment in posted.payload['comments'])) == (
        'APPROVE', review.pr.head_sha, sorted([('api.py', 2), *((route, 2) for route in ROUTES)]))
    fake_gh.set_response('POST', REVIEWS, {'__error__': 'HTTP 422: unprocessable'})
    printed = StringIO()
    assert (review.post(printed=printed), 'Could not confirm the PR review was posted' in ' '.join(
        printed.getvalue().split())) == (1, True)
async def test_spent_challenge_exports_truthful_incomplete_coverage(
    review: ReviewRun, fake_gh: FakeGitHubClient, capsys: pytest.CaptureFixture[str],
) -> None:
    _route_review(review)
    review.backend.review_claims = (review.backend.review_claims or [])[:2]
    restate, challenges = _restate_first_challenge(), []
    def exhaust(answer: ReviewAnswer, prompt: str, binding: HostToolBinding) -> dict[str, Any]:
        challenges.extend(['challenge'] if assignment_of(prompt)['kind'] == 'challenge' else [])
        if len(challenges) < 2:
            return restate(answer, prompt, binding)
        while True:
            with contextlib.suppress(HostToolRejected):
                binding.admit(f'read-{binding.calls}', 'read', {})
    review.backend.review_script = exhaust
    partial = review.tmp / 'incomplete.json'
    assert await review.run(FindingsExportMode(partial), change_summary=True) == 0
    assert collapse_panel_text(capsys).count(
        'Review incomplete: 1 confirmed finding. Not finished: challenge: host_tool_budget_exhaustion. '
        + ALLOWANCE.format('', '') + ' Confidence: unscored (incomplete_coverage).') == 1
    report, exported = review.report(), review.load(partial)
    cause, summary = exported['terminal_result']['cause'], json.loads(
        (review.repo / '.daydream/deep/review-summary.json').read_text())
    assert (exported['terminal_result']['analysis_state'], cause['code'], cause['owner'], cause['attempts'],
            summary['counts']['claims'], summary['budget_stops'],
            [f['title'] for f in exported['findings']],
            report.count(ALLOWANCE.format('<code>', '</code>')), '## Change summary' in report,
            'Risk:' not in report) == (
        'incomplete', 'host_tool_budget_exhaustion', 'committed:challenge', 1,
        {'proposed': 2, 'confirmed': 1, 'rejected': 0, 'unresolved': 1, 'duplicate': 0},
        {'host_tool_budget_exhaustion': 2}, [f'Route defect in {ROUTES[0]}'], 1, True, True)
    assert review.post(partial) == 0
    (notice,) = (c.payload for c in fake_gh.calls('POST', REVIEWS))
    assert (notice['event'], len(notice['comments']),
            '**Review incomplete.**\n\n- challenge: host_tool_budget_exhaustion\n\n' in notice['body']) == (
        'COMMENT', 1, True)
    assert notice['body'].count(ALLOWANCE.format('<code>', '</code>')) == 1
@pytest.mark.parametrize('fault', ['absent-install', 'prior-install', 'staging'])
async def test_failed_public_install_or_staging_keeps_the_prior_export(review: ReviewRun, fault: str) -> None:
    if fault == 'prior-install':
        assert await review.run() == 0
    prior = review.output.read_bytes() if review.output.exists() else None
    path_replace = Path.replace
    injected: list[Path] = []
    def fail_install(staged: Path, destination: str | Path) -> Path:
        if Path(destination) == review.output and not injected:
            injected.append(review.output)
            raise OSError('public install failed')
        return path_replace(staged, destination)
    def fail_staging(path: Path, content: bytes) -> bool:
        injected.extend([path] if b'"terminal_result"' in content else [])
        return b'"terminal_result"' in content
    review.patch.setattr(Path, 'replace', fail_install)
    if fault == 'staging':
        Staging(review.patch, fail_staging)
    assert await review.run() == 1
    assert (bool(injected),review.output.read_bytes()==prior if prior else not review.output.exists())==(True,True)
async def test_fix_failure_keeps_the_coverage_saved_before_it(review: ReviewRun) -> None:
    staging, failed_at = Staging(review.patch), []
    def fail_fix(prompt: str) -> None:
        if prompt.lower().startswith(('fix this issue', 'fix these')):
            failed_at.append(len(staging.staged))
            raise RuntimeError('original provider error')
    review.grounded(fail_fix)
    assert await review.run(FixLoopMode(test_command=f'{sys.executable} -c pass')) == 1
    saved = review.repo / '.daydream/deep/review-coverage.json'
    assert (bool(failed_at), all(p.name != 'review-coverage.json' for p, _ in staging.staged[failed_at[0]:]),
            saved.read_bytes() == [c for p, c in staging.staged if p.name == 'review-coverage.json'][-1],
            all(o['status'] == 'complete' for o in json.loads(saved.read_text())['phases'].values())) == (
        True, True, True, True)
async def test_unrefreshable_report_is_a_diagnostic(review: ReviewRun, capsys: pytest.CaptureFixture[str]) -> None:
    def unavailable(*_a: object, **_k: object) -> NoReturn:
        raise OSError('report refresh failed')
    review.patch.setattr('daydream.deep.review_terminal.refresh_review_report', unavailable)
    review.grounded()
    assert await review.run() == 0
    data = review.load()
    assert ('Review report unavailable: OSError' in collapse_panel_text(capsys),
            [f['title'] for f in data['findings']], data['terminal_result']['analysis_state']) == (
        True, ['Grounded defect'], 'complete')
async def test_flow_failure_after_review_seals_it_unfinished(review:ReviewRun,capsys:pytest.CaptureFixture[str],)->None:
    review_step = _original('daydream.deep.review_terminal.step_committed_review')
    async def broken_step(run: DeepRun) -> None:
        await review_step(run)
        raise RuntimeError('flow step failed')
    review.patch.setattr('daydream.deep.orchestrator.step_committed_review', broken_step)
    review.grounded()
    with pytest.raises(RuntimeError, match='flow step failed'):
        await review.run()
    sealed = review.sealed()
    result = sealed['terminal_result']
    panel, rpt = collapse_panel_text(capsys), review.report()
    notice = review_output.render_github_review_context(result)
    assert ((result['analysis_state'], result['reason_codes']), result['cause']['owner'],
            result['cause']['error']['type'], sealed['host_stops'][-1]['stop'] == result['cause'],
            [f['title'] for f in sealed['findings']], '**Review incomplete.**' in notice, '## Review outcome' in rpt,
            'No confirmed findings.' in notice, 'used up its allowance' in panel + notice + rpt) == (
        ('incomplete', ['backend_failure']), 'pipeline', 'RuntimeError', True, ['Grounded defect'], True, True, False,
        False)
    assert ('Review incomplete: 1 confirmed finding. Not finished: ' in panel,
            'could not be read' not in notice) == (True, True)
@pytest.mark.parametrize(('key', 'value'), [('file', '../api.py'), ('lens', 'wonder')])
async def test_unusable_items_are_never_delivered(
    review: ReviewRun, fake_gh: FakeGitHubClient, capsys: pytest.CaptureFixture[str], key: str, value: str,
) -> None:
    read = Path.read_text
    def faulty_read(path: Path, *args: str | None, **kwargs: str | None) -> str:
        text = read(path, *args, **kwargs)
        if path.name != 'merged-items.json':
            return text
        payload = json.loads(text)
        for item in payload['items']:
            item[key] = value
        return json.dumps(payload)
    review.patch.setattr(Path, 'read_text', faulty_read)
    comment = key == 'lens'
    review.grounded()
    assert await review.run(PRCommentMode() if comment else None) == 1
    sealed, panel = review.sealed(), collapse_panel_text(capsys)
    assert ([f['payload']['file'] for f in sealed['findings']],
            'Review failed: no confirmed findings delivered (the reviewer confirmed 1).' in panel) == (['api.py'], True)
    if comment:
        (posted,), result = fake_gh.calls('POST', REVIEWS), sealed['terminal_result']
        assert (posted.payload['event'], posted.payload['comments'], UNREADABLE in posted.payload['body']) == (
            'COMMENT', [], True)
        assert 'Merged items are unusable; posting the review outcome without findings.' in panel
    else:
        data = review.load()
        result = data['terminal_result']
        assert (data['findings'], review_output.render_github_review_context(result) ==
                f'⚠️ **Review failed.**\n\n{UNREADABLE}', UNREADABLE in review.report(),
                'No confirmed findings.' in review.report()) == ([], True, True, False)
    assert (result['analysis_state'], result['projection_valid'], result['reason_codes']) == (
        'failed', False, ['malformed_artifact'])
def _fail_after_challenge(review: ReviewRun, lose: Callable[[], None]) -> tuple[Staging, Path]:
    staging, store = Staging(review.patch), review.capture()
    def after_acceptance(kind: str) -> None:
        if kind == 'challenge':
            lose()
            raise RuntimeError('original provider error')
    review.grounded()
    review.backend.review_after_acceptance = after_acceptance
    return staging, store
def _private_export(staging: Staging, panel: str) -> dict[str, Any]:
    (private_path, private_bytes), = staging.exports()
    result: dict[str, Any] = json.loads(private_bytes)
    assert (private_path.read_bytes() == private_bytes,
            (result['terminal_result']['analysis_state'], result['terminal_result']['projection_valid']),
            [(i['title'], i['placement'], i['line']) for i in result['findings']],
            'Terminal review finalization failed' in panel) == (True, ('complete', True),
                                                                 [('Grounded defect', 'inline', 2)], False)
    return result
async def test_export_after_source_loss_reads_only_retained_bytes(
    review: ReviewRun, capsys: pytest.CaptureFixture[str],
) -> None:
    lost, show = list[Path](), GitRepo.show

    def retained_source_only(target: GitRepo, ref: str, path: str) -> bytes:
        assert not (lost and target.root == review.repo), 'terminal export read live Git after source loss'
        return show(target, ref, path)

    review.patch.setattr(GitRepo, 'show', retained_source_only)
    staging, store = _fail_after_challenge(review, lambda: lost.append(review.repo.rename(review.tmp / 'removed')))
    assert await review.run() == 1
    panel = collapse_panel_text(capsys)
    result = _private_export(staging, panel)['terminal_result']
    assert not review.output.exists()
    assert 'is unavailable' in panel
    (record,) = read_runs(store)
    assert (record['outcome'], record['completeness']['terminal_review']) == ('failed', 'available')
    findings = record['findings']['value']
    assert [item['description'] for item in findings['items']] == ['Grounded defect']
    assert findings['terminal_coverage'] == result
    assert result['run_id'] == record['run_id']
async def test_export_never_places_from_a_replacement_checkout(
    review: ReviewRun, capsys: pytest.CaptureFixture[str],
) -> None:
    git(review.repo, 'remote', 'add', 'origin', str(bare_remote(review.tmp / 'origin.git')))
    git(review.repo, 'push', 'origin', 'main')
    failed: list[bool] = []
    replacement: list[tuple[TreeEntry, ...]] = []
    real_run = cast("Callable[..., subprocess.CompletedProcess[bytes]]", subprocess.run)
    def replace_at_placement(args: list[str], **kwargs: object) -> subprocess.CompletedProcess[bytes]:
        if failed and not replacement and args[:2] == ['git', 'show'] and args[2].startswith(f'{review.pr.head_sha}:'):
            review.repo.rename(review.tmp / 'removed-source')
            init_repo(review.repo)
            (review.repo / 'replacement.bin').write_bytes(b'replacement\x00\xff')
            replacement.append(tree_entries(review.repo, review.repo / '.git'))
        return real_run(args, **kwargs)
    review.patch.setattr('daydream.git.repo.subprocess.run', replace_at_placement)
    staging, store = _fail_after_challenge(review, lambda: failed.append(True))
    assert await review.run(worktree=True) == 1
    panel = collapse_panel_text(capsys)
    result = _private_export(staging, panel)['terminal_result']
    (record,) = read_runs(store)
    findings = record['findings']['value']
    assert (review.output.exists(), 'was replaced' in panel, [tree_entries(review.repo, review.repo / '.git')],
            (review.repo / 'replacement.bin').read_bytes(), (record['outcome'],
            record['completeness']['terminal_review']), [i['description'] for i in findings['items']],
            findings['terminal_coverage'] == result, result['run_id'] == record['run_id']) == (
        False, True, replacement, b'replacement\x00\xff', ('failed', 'available'), ['Grounded defect'], True, True)
