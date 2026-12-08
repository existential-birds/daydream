"""Snapshot-bound terminal contracts through the real runner and Git."""

from __future__ import annotations

import contextlib
import json
import pkgutil
import shutil
import subprocess
import sys
from dataclasses import replace
from io import StringIO
from pathlib import Path
from typing import TYPE_CHECKING, Any, NoReturn

import pytest
from rich.console import Console

from daydream import review_output, runner
from daydream.artifacts.session import ArtifactSession
from daydream.artifacts.storage import ArtifactVisibilityError
from daydream.commands.admin import ArtifactEvent, publish_findings_artifact
from daydream.evidence.models import RUN_DOCUMENT_NAME
from daydream.findings import FindingsValidationError, load_findings_artifact
from daydream.git.repo import GitRepo
from daydream.host_tools import HostToolRejected
from daydream.review_result import review_warnings
from daydream.run_spec import EvidenceOptions, FindingsExportMode, FixLoopMode, PinnedPRTarget, PRCommentMode, RunMode
from tests.harness.console import collapse_panel_text
from tests.harness.dataset import read_runs
from tests.harness.git_helpers import bare_remote, git, init_repo
from tests.harness.review_agent import assignment_of, lookup
from tests.harness.specs import make_spec
from tests.harness.stub_backend import StubBackend, judge_packet
from tests.harness.trajectory import read_trajectory
from tests.harness.tree_manifest import tree_entries
from tests.test_deep_orchestrator import _pin_findings_pr

if TYPE_CHECKING:
    from collections.abc import AsyncIterator, Callable, Iterable

    from daydream.backends import AgentEvent, AgentRequest
    from daydream.deep.review_state import DeepRun
    from daydream.host_tools import HostToolBinding
    from daydream.review_publish.models import PRInfo
    from tests.harness.fake_gh import FakeGh

    ReviewAnswer = Callable[[str, HostToolBinding], dict[str, Any]]
    ReviewScript = Callable[[ReviewAnswer, str, HostToolBinding], dict[str, Any]]

ALLOWANCE = ('The review used up its allowance before it finished; raise {0}reviewer_tool_call_budget{1} '
             'under {0}[pipeline]{1} in the review profile. The review multiplies '
             '{0}reviewer_tool_call_budget{1} and {0}reviewer_investigation_budget_s{1} by the '
             '{0}scale{1} its {0}settings.limits{1} record.')
UNREADABLE = 'The findings could not be read after the review; the sealed result keeps them.'
REVIEWS = 'repos/o/r/pulls/7/reviews'
ROUTES = ('src/routes/[slug]/+page.ts', 'app/routes/users.$userId.tsx')
# Every run answers ``gh`` through FakeGh, never the host binary or its credentials.
pytestmark = pytest.mark.usefixtures('fake_gh')


class EmptyReviewBackend(StubBackend):
    """Propose no claim unless a test scripts one; ``responder`` may act on or fail any prompt, and
    ``review_script`` may replace the scripted committed-review answer or act on its binding."""

    def __init__(self, target: Path, *,
                 responder: Callable[[str], Iterable[AgentEvent | BaseException] | None] | None = None) -> None:
        super().__init__(target)
        self.review_claims, self.responder = [], responder
        self.review_script: ReviewScript | None = None

    def retarget(self, target: Path) -> None:
        self._target = target

    def _scripted_review(self, prompt: str, binding: HostToolBinding) -> dict[str, Any]:
        answer = super()._scripted_review
        return answer(prompt, binding) if self.review_script is None else self.review_script(answer, prompt, binding)

    def execute(self, cwd: Path, request: AgentRequest) -> AsyncIterator[AgentEvent]:
        events = None if self.responder is None else self.responder(request.prompt)
        return super().execute(cwd, request) if events is None else self._respond(request.prompt, events)

    async def _respond(self, prompt: str, events: Iterable[AgentEvent | BaseException]) -> AsyncIterator[AgentEvent]:
        self.calls.append({"prompt": prompt, "model": self.model})
        for event in events:
            if isinstance(event, BaseException):
                raise event
            yield event


class ReviewRun:
    def __init__(self, repo: Path, tmp: Path, patch: pytest.MonkeyPatch) -> None:
        self.repo, self.tmp, self.patch = repo, tmp, patch
        self.pr = _pin_findings_pr(patch, repo)
        self.output = tmp / 'findings.json'
        self.backend = EmptyReviewBackend(repo)
        self.target = PinnedPRTarget(number=7, base='main')
        self.spec = make_spec(repo, FindingsExportMode(self.output), git=self.target,
                              evidence=EvidenceOptions(trajectory_path=tmp / RUN_DOCUMENT_NAME))
        patch.setattr('daydream.run_session.create_backend', lambda *_a, **_k: self.backend)

    async def run(self, mode: RunMode | None = None, *, worktree: bool = False, change_summary: bool | None = None,
                  risk: bool | None = None, approve_on_clean: bool = False) -> int:
        """Run the findings export, or ``mode``, with the named review options."""
        review = replace(self.spec.review, change_summary=change_summary, risk=risk, approve_on_clean=approve_on_clean)
        git = replace(self.target, worktree=worktree)
        return await runner.run(replace(self.spec, mode=mode or self.spec.mode, review=review, git=git))

    def load(self, path: Path | None = None) -> dict[str, Any]:
        artifact = load_findings_artifact(path or self.output, expected_repo='o/r', expected_pr_number=7,
                                          expected_head_sha=self.pr.head_sha)
        assert (artifact.schema_version, artifact.head_sha) == (8, self.pr.head_sha)
        data: dict[str, Any] = json.loads((path or self.output).read_text())
        revision = data['terminal_result']['analyzed_revision']
        assert (revision['head_sha'], revision['merge_base_sha']) == (self.pr.head_sha, self.pr.base_sha)
        return data

    def sealed(self) -> dict[str, Any]:
        value: dict[str, Any] = json.loads((self.repo / '.daydream/deep/committed-review.json').read_text())
        return value

    def report(self) -> str:
        return (self.repo / '.review-output.md').read_text()

    def grounded(self, responder: Callable[[str], list[BaseException] | None] | None = None) -> None:
        """Review with one claim the challenge confirms."""
        self.backend = EmptyReviewBackend(self.repo, responder=responder)
        self.backend.review_claims = [{'title': 'Grounded defect', 'file': 'api.py', 'line': 2}]

    def capture(self) -> Path:
        store = self.tmp / 'records'
        self.spec = replace(self.spec, evidence=replace(self.spec.evidence, capture=True, store_path=store))
        return store

    def post(self, artifact: Path | None = None, printed: StringIO | None = None, *, repo: str = 'o/r',
             pr_number: int = 7, head_sha: str | None = None) -> int:
        """Post a produced artifact for this pull request's event, or one with a changed fact."""
        event = ArtifactEvent(repo=repo, pr_number=pr_number, head_sha=head_sha or self.pr.head_sha,
                              approve_on_clean=True)
        return publish_findings_artifact(artifact or self.output, event, auth=None,
                                         console=Console(file=printed or StringIO(), width=200))


class Staging:
    """Record every atomic staging, refusing those ``refuse`` selects."""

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

    def named(self, name: str) -> list[bytes]:
        return [content for path, content in self.staged if path.name == name]

    def exports(self) -> list[tuple[Path, bytes]]:
        return [(path, content) for path, content in self.staged
                if b'"terminal_result"' in content and path.name != 'committed-review.json']


def _original(target: str) -> Callable[..., Any]:
    """Resolve a function by the same dotted name a monkeypatch string target uses."""
    function: Callable[..., Any] = pkgutil.resolve_name(target)
    return function


def _spend_allowance(binding: HostToolBinding) -> NoReturn:
    while True:
        with contextlib.suppress(HostToolRejected):
            binding.admit(f'read-{binding.calls}', 'read', {})


def _restate_first_challenge() -> ReviewScript:
    """The first challenge confirms its claims and revises the api.py claim onto a grounded source."""
    done = False

    def script(answer: ReviewAnswer, prompt: str, binding: HostToolBinding) -> dict[str, Any]:
        nonlocal done
        value = answer(prompt, binding)
        if 'verdicts' not in value or done:
            return value
        done = True
        predecessor = next(c for c in assignment_of(prompt)['claims'] if c['title'] == 'Grounded defect')
        option = next(opt for opt in lookup(binding, 'api.py')['source_options'] if opt['side'] == 'new')
        payload = {**predecessor['payload'], 'claim': 'api.py line 2 changes the grounded behavior.',
                   'evidence_refs': [{key: option[key] for key in ('source_id', 'basis', 'source_range')}]}
        return {**value, 'claims': [{'uid': predecessor['uid'], 'revision': predecessor['revision'],
                                     'title': 'Grounded defect, restated', 'payload': payload}]}

    return script


def _route_review(review: ReviewRun) -> None:
    """Add route files whose legal names fall outside the model-path grammar, each with a claim."""
    for route in ROUTES:
        (review.repo / route).parent.mkdir(parents=True)
        (review.repo / route).write_text('export const a = 1;\nexport const b = 2;\n')
    git(review.repo, 'add', '.')
    git(review.repo, 'commit', '-m', 'add routes')
    review.pr = _pin_findings_pr(review.patch, review.repo)
    review.backend.review_claims = [{'title': 'Grounded defect', 'file': 'api.py', 'line': 2, 'severity': 'low'}, *(
        {'title': f'Route defect in {route}', 'file': route, 'line': 2, 'severity': 'low'} for route in ROUTES)]


@pytest.fixture
def review(multi_stack_target: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> ReviewRun:
    return ReviewRun(multi_stack_target, tmp_path, monkeypatch)


async def test_comment_pins_pr_head_independently_and_excludes_local_edits(
    review: ReviewRun, fake_gh: FakeGh, capsys: pytest.CaptureFixture[str],
) -> None:
    """Pin PR bytes independently; late capture corruption cannot authorize clean approval."""
    committed = GitRepo(review.repo).show(review.pr.head_sha, 'api.py').decode()
    (review.repo / 'api.py').write_text('LOCAL_COMMIT = True\n')
    git(review.repo, 'commit', '-am', 'local change beyond PR')
    local_head = GitRepo(review.repo).head_sha()
    (review.repo / 'api.py').write_text('LOCAL_INDEX = True\n')
    git(review.repo, 'add', 'api.py')
    (review.repo / 'api.py').write_text('LOCAL_WORKING = True\n')
    (review.repo / 'untracked.py').write_text('LOCAL_UNTRACKED = True\n')
    before = (review.repo / '.git/index').read_bytes()
    captured_roots: list[Path] = []

    class CommittedReader(EmptyReviewBackend):
        def execute(self, cwd: Path, request: AgentRequest) -> AsyncIterator[AgentEvent]:
            assert (cwd / 'api.py').read_text() == committed
            assert not (cwd / 'untracked.py').exists()
            captured_roots.append(cwd)
            return super().execute(cwd, request)

    review.backend = CommittedReader(review.repo)
    finalize = _original('daydream.deep.review_terminal.finalize_review')

    def corrupt_before_finalization(ctx: DeepRun, *args: object, **kwargs: object) -> int:
        (ctx.session.work.repo / 'api.py').unlink()
        code: int = finalize(ctx, *args, **kwargs)
        return code

    review.patch.setattr('daydream.deep.review_terminal.finalize_review', corrupt_before_finalization)
    (review.repo / '.daydream.toml').write_text('[phases.review]\nbackend = "codex"\n')
    assert await review.run(PRCommentMode(), approve_on_clean=True) == 0
    assert read_trajectory(review.tmp / RUN_DOCUMENT_NAME)['extra']['review_backend'] == 'codex'
    terminal = review.sealed()['terminal_result']
    assert 'evidence_incomplete' in terminal['reason_codes']
    (posted,) = fake_gh.calls('POST', REVIEWS)
    assert review_output.render_github_review_context(
        terminal, review_warnings=review_warnings(terminal)) in posted.payload['body']
    assert (posted.payload['event'], posted.payload['commit_id']) == ('COMMENT', review.pr.head_sha)
    assert 'LOCAL_' not in (review.repo / '.daydream/diff.patch').read_text()
    assert captured_roots
    assert not any(root.exists() or root == review.repo for root in captured_roots)
    assert 'excludes local tracked and untracked edits' in collapse_panel_text(capsys)
    assert GitRepo(review.repo).head_sha() == local_head
    assert (review.repo / '.git/index').read_bytes() == before
    assert (review.repo / 'api.py').read_text() == 'LOCAL_WORKING = True\n'
    assert (review.repo / 'untracked.py').read_text() == 'LOCAL_UNTRACKED = True\n'


async def test_dirty_checkout_without_a_diff_replaces_prior_outputs(review: ReviewRun) -> None:
    """Dirty edits never enter the captured snapshot, and a review of nothing replaces every prior output."""
    prior = {'.daydream/deep/history.json': '{"prior": true}\n',
             '.daydream/deep/merged-items.json': '{"items": [{"item_uid": "item:old"}]}\n',
             '.daydream/recommended.patch': 'prior recommended patch\n',
             '.review-output.md': '# Review\n\n## Issues\n1. [obsolete.py:9] PRIOR_FINDING\n\n'
                                  '## Held Findings\n2. [obsolete.py:10] PRIOR_HELD\n'}
    for name, text in prior.items():
        (review.repo / name).parent.mkdir(parents=True, exist_ok=True)
        (review.repo / name).write_text(text)
    git(review.repo, 'checkout', 'main')
    review.pr = _pin_findings_pr(review.patch, review.repo)
    (review.repo / 'api.py').write_text('DIRTY = True\n')
    assert await review.run(change_summary=True, risk=True) == 0
    result = review.load()['terminal_result']
    assert result['analysis_state'] == 'complete'
    assert review.backend.calls == []
    assert 'DIRTY = True' not in (review.repo / '.daydream/diff.patch').read_text()
    report = review.report()
    assert all(marker not in report for marker in ('PRIOR_FINDING', 'PRIOR_HELD', '## Change summary'))
    assert review.sealed()['change_summary'] == {'kind': 'unavailable', 'reason': 'no_changes'}
    assert all(line in report for line in ('Risk: unrated (nothing_reviewed).', 'No confirmed findings.',
                                           result['run_id']))
    assert (review.repo / '.daydream/deep/review-output.md').read_text() == report


async def test_moved_pr_head_stays_pinned_and_posts_only_for_its_event(
    review: ReviewRun, fake_gh: FakeGh, capsys: pytest.CaptureFixture[str],
) -> None:
    """A PR head that moves after capture is never rebound: the pinned head is analyzed, placed and posted."""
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
            if (judged := judge_packet(call['prompt'])) is not None] == ['confidence', 'risk', 'summary']
    assert collapse_panel_text(capsys).count('Review complete: 3 confirmed findings. Confidence: 3/5. Risk: low.') == 1
    assert all(line in review.report() for line in ('Confidence: 3/5. Implementation issues: ',
                                                    'Risk: low. Low risk: ', '## Change summary'))
    data = review.load()
    assert data['terminal_result']['analysis_state'] == 'complete'
    assert len(calls) == 1
    assert sorted((finding['path'], finding['title'], finding['placement'], finding['line'])
                  for finding in data['findings']) == sorted([
        ('api.py', 'Grounded defect, restated', 'inline', 2),
        *((route, f'Route defect in {route}', 'inline', 2) for route in ROUTES)])
    # A moved head, another repository or another pull request is refused before any GitHub call.
    assert [review.post(head_sha=live.head_sha), review.post(repo='o/other'), review.post(pr_number=8)] == [1, 1, 1]
    assert fake_gh.calls('POST', REVIEWS) == []
    assert review.post() == 0
    (posted,) = fake_gh.calls('POST', REVIEWS)
    # A complete review whose only findings the reviewer rated low earns the opted-in approval.
    assert (posted.payload['event'], posted.payload['commit_id']) == ('APPROVE', review.pr.head_sha)
    assert sorted((comment['path'], comment['line']) for comment in posted.payload['comments']) == sorted([
        ('api.py', 2), *((route, 2) for route in ROUTES)])
    # A delivery GitHub does not confirm is reported as unconfirmed, never as posted.
    fake_gh.set_response('POST', REVIEWS, {'__error__': 'HTTP 422: unprocessable'})
    printed = StringIO()
    assert review.post(printed=printed) == 1
    assert 'Could not confirm the PR review was posted' in ' '.join(printed.getvalue().split())


async def test_spent_challenge_exports_truthful_incomplete_coverage(
    review: ReviewRun, fake_gh: FakeGh, capsys: pytest.CaptureFixture[str],
) -> None:
    """An unfinished review exports its confirmed finding with the allowance to raise, and never approves."""
    _route_review(review)
    review.backend.review_claims = (review.backend.review_claims or [])[:2]
    restate, challenges = _restate_first_challenge(), []

    def exhaust(answer: ReviewAnswer, prompt: str, binding: HostToolBinding) -> dict[str, Any]:
        # The first challenge revises the api.py claim; the challenge of that revision spends the allowance.
        challenges.extend(['challenge'] if assignment_of(prompt)['kind'] == 'challenge' else [])
        if len(challenges) < 2:
            return restate(answer, prompt, binding)
        _spend_allowance(binding)

    review.backend.review_script = exhaust
    partial = review.tmp / 'incomplete.json'
    assert await review.run(FindingsExportMode(partial), change_summary=True) == 0
    assert collapse_panel_text(capsys).count(
        'Review incomplete: 1 confirmed finding. Not finished: challenge: host_tool_budget_exhaustion. '
        + ALLOWANCE.format('', '') + ' Confidence: unscored (incomplete_coverage).') == 1
    report = review.report()
    assert report.count(ALLOWANCE.format('<code>', '</code>')) == 1
    assert '## Change summary' in report
    assert 'Risk:' not in report
    exported = review.load(partial)
    assert exported['terminal_result']['analysis_state'] == 'incomplete'
    # The cause is the exhausted challenge dispatch's own stop, not the claim it left unresolved.
    cause = exported['terminal_result']['cause']
    assert (cause['code'], cause['owner'], cause['attempts']) == (
        'host_tool_budget_exhaustion', 'committed:challenge', 1)
    summary = json.loads((review.repo / '.daydream/deep/review-summary.json').read_text())
    assert summary['counts']['claims'] == {'proposed': 2, 'confirmed': 1, 'rejected': 0, 'unresolved': 1}
    assert summary['budget_stops'] == {'host_tool_budget_exhaustion': 2}
    assert [finding['title'] for finding in exported['findings']] == [f'Route defect in {ROUTES[0]}']
    assert review.post(partial) == 0
    (notice,) = (call.payload for call in fake_gh.calls('POST', REVIEWS))
    assert (notice['event'], len(notice['comments'])) == ('COMMENT', 1)
    assert '**Review incomplete.**\n\n- challenge: host_tool_budget_exhaustion\n\n' in notice['body']
    assert notice['body'].count(ALLOWANCE.format('<code>', '</code>')) == 1


@pytest.mark.parametrize('change', ['moved-checkout', 'private-store-lost', 'sealed-result-touched'])
async def test_published_review_never_refuses_a_later_run(
    review: ReviewRun, change: str, workspaces_root: Path, capsys: pytest.CaptureFixture[str],
) -> None:
    """Not after the checkout moved, the private store was lost, or the sealed result was rewritten in place."""
    assert await review.run() == 0
    (sealed,) = (review.repo / '.daydream').rglob('committed-review.json')
    first, repo = json.loads(sealed.read_text())['run_id'], review.repo
    if change == 'moved-checkout':
        repo = review.repo.rename(review.tmp / 'moved-checkout')
        review.backend.retarget(repo)
    elif change == 'private-store-lost':
        shutil.rmtree(workspaces_root.parent)
    else:
        sealed.write_text(sealed.read_text() + '\n')
    calls = len(review.backend.calls)
    review.spec = replace(review.spec, target=repo)
    assert await review.run() == 0
    assert len(review.backend.calls) > calls
    assert collapse_panel_text(capsys).count('Review complete: no confirmed findings.') == 2
    (resealed,) = (repo / '.daydream').rglob('committed-review.json')
    assert json.loads(resealed.read_text())['run_id'] != first
    # Only a registered public name is published, so an earlier build meets nothing it would refuse either.
    assert {path.name for path in (repo / '.daydream').iterdir()} <= {'deep', 'runs', 'diff.patch'}


@pytest.mark.parametrize('fault', ['absent-install', 'prior-install', 'staging'])
async def test_failed_public_install_or_staging_keeps_the_prior_export(review: ReviewRun, fault: str) -> None:
    """A failed public install or staging leaves the destination absent or byte-identical to the prior export."""
    if fault == 'prior-install':
        assert await review.run() == 0
    prior = review.output.read_bytes() if review.output.exists() else None
    path_replace, injected = Path.replace, list[Path]()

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
    assert injected
    assert review.output.read_bytes() == prior if prior else not review.output.exists()


async def test_fix_failure_keeps_the_coverage_saved_before_it(review: ReviewRun) -> None:
    staging, failed_at = Staging(review.patch), []

    def fail_fix(prompt: str) -> list[BaseException] | None:
        if not prompt.lower().startswith(('fix this issue', 'fix these')):
            return None
        failed_at.append(len(staging.staged))
        return [RuntimeError('original provider error')]

    review.grounded(fail_fix)
    assert await review.run(FixLoopMode(test_command=f'{sys.executable} -c pass')) == 1
    assert failed_at
    assert all(path.name != 'review-coverage.json' for path, _ in staging.staged[failed_at[0]:])
    saved = review.repo / '.daydream/deep/review-coverage.json'
    assert saved.read_bytes() == staging.named('review-coverage.json')[-1]
    assert all(outcome['status'] == 'complete' for outcome in json.loads(saved.read_text())['phases'].values())


async def test_unrefreshable_report_is_a_diagnostic(review: ReviewRun, capsys: pytest.CaptureFixture[str]) -> None:
    """The sealed review and its export still stand."""
    def unavailable(*_a: object, **_k: object) -> NoReturn:
        raise OSError('report refresh failed')

    review.patch.setattr('daydream.deep.review_terminal.refresh_review_report', unavailable)
    review.grounded()
    assert await review.run() == 0
    assert 'Review report unavailable: OSError' in collapse_panel_text(capsys)
    data = review.load()
    assert [finding['title'] for finding in data['findings']] == ['Grounded defect']
    assert data['terminal_result']['analysis_state'] == 'complete'


async def test_flow_failure_after_review_seals_it_unfinished(
    review: ReviewRun, capsys: pytest.CaptureFixture[str],
) -> None:
    """The failure is retained run-wide; no allowance was spent, so no output names a key to raise."""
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
    assert (result['analysis_state'], result['reason_codes']) == ('incomplete', ['backend_failure'])
    # The failed step is the cause: its run-wide entry's stop, with its exception type and no message.
    assert (result['cause']['owner'], result['cause']['error']['type']) == ('pipeline', 'RuntimeError')
    assert sealed['host_stops'][-1]['stop'] == result['cause']
    assert [finding['title'] for finding in sealed['findings']] == ['Grounded defect']
    panel, report = collapse_panel_text(capsys), review.report()
    notice = review_output.render_github_review_context(result)
    assert 'Review incomplete: 1 confirmed finding. Not finished: ' in panel
    assert '**Review incomplete.**' in notice
    assert '## Review outcome' in report
    assert all(text not in notice for text in ('No confirmed findings.', 'could not be read'))
    assert all('used up its allowance' not in text for text in (panel, notice, report))


async def test_failed_publication_stores_no_record_before_it(
    review: ReviewRun, capsys: pytest.CaptureFixture[str],
) -> None:
    store, stored = review.capture(), list[str]()

    def fail_publication(*_a: object, **_k: object) -> NoReturn:
        stored.extend(path.name for path in (store / 'runs').glob('*.jsonl'))
        raise ArtifactVisibilityError('public installation failed')

    review.patch.setattr(ArtifactSession, 'finalize', fail_publication)
    review.grounded()
    assert await review.run() == 1
    assert 'public installation failed' in collapse_panel_text(capsys)
    assert stored == []
    assert [run['outcome'] for run in read_runs(store)] == ['failed']


async def test_failed_coverage_staging_publishes_nothing(review: ReviewRun, capsys: pytest.CaptureFixture[str]) -> None:
    staging = Staging(review.patch, lambda path, _content: path.name == 'review-coverage.json')
    review.grounded()
    assert await review.run() == 1
    assert staging.exports() == []
    assert not review.output.exists()
    assert 'Terminal review finalization failed: staging failed' in collapse_panel_text(capsys)
    with pytest.raises(FindingsValidationError):
        review.load()


def _rewrite_items(review: ReviewRun, rewrite: Callable[[str], str]) -> None:
    """An extension step rewrote the merged items the terminal projection reads."""
    read = Path.read_text

    def faulty_read(path: Path, *args: str | None, **kwargs: str | None) -> str:
        text = read(path, *args, **kwargs)
        return rewrite(text) if path.name == 'merged-items.json' else text

    review.patch.setattr(Path, 'read_text', faulty_read)


# A retired lens is rewritten in comment mode, where the failed outcome is also posted.
@pytest.mark.parametrize(('key', 'value'), [('file', '../api.py'), ('lens', 'wonder')])
async def test_unusable_items_are_never_delivered(
    review: ReviewRun, fake_gh: FakeGh, capsys: pytest.CaptureFixture[str], key: str, value: str,
) -> None:
    """Items on an unconfined path or a retired lens are neither exported nor posted; the sealed result keeps them."""
    def rewrite(text: str) -> str:
        payload = json.loads(text)
        for item in payload['items']:
            item[key] = value
        return json.dumps(payload)

    _rewrite_items(review, rewrite)
    comment = key == 'lens'
    review.grounded()
    assert await review.run(PRCommentMode() if comment else None) == 1
    sealed, panel = review.sealed(), collapse_panel_text(capsys)
    assert [finding['payload']['file'] for finding in sealed['findings']] == ['api.py']
    if comment:
        (posted,), result = fake_gh.calls('POST', REVIEWS), sealed['terminal_result']
        assert (posted.payload['event'], posted.payload['comments']) == ('COMMENT', [])
        assert 'Merged items are unusable; posting the review outcome without findings.' in panel
        assert UNREADABLE in posted.payload['body']
    else:
        data = review.load()
        result = data['terminal_result']
        assert data['findings'] == []
        # Every scope finished, so the notice says only why it carries no findings.
        assert review_output.render_github_review_context(result) == f'⚠️ **Review failed.**\n\n{UNREADABLE}'
    assert (result['analysis_state'], result['projection_valid'], result['reason_codes']) == (
        'failed', False, ['malformed_artifact'])
    assert 'Review failed: no confirmed findings delivered (the reviewer confirmed 1).' in panel


async def test_unreadable_items_after_a_spent_challenge_fail_the_review(review: ReviewRun) -> None:
    def exhaust(answer: ReviewAnswer, prompt: str, binding: HostToolBinding) -> dict[str, Any]:
        value = answer(prompt, binding)
        if 'verdicts' in value:
            _spend_allowance(binding)
        return value

    _rewrite_items(review, lambda _text: '[' * 100_000)
    review.grounded()
    review.backend.review_script = exhaust
    assert await review.run() == 1
    data = review.load()
    result = data['terminal_result']
    assert data['findings'] == []
    assert result['reason_codes'] == ['host_tool_budget_exhaustion', 'malformed_artifact']
    assert (result['pipeline_state'], result['analysis_state'], result['projection_valid']) == (
        'failed', 'failed', False)
    # The report states the failure; it never calls a review with a sealed finding clean.
    report = review.report()
    assert 'No confirmed findings.' not in report
    assert UNREADABLE in report
    assert UNREADABLE in review_output.render_github_review_context(result)
    assert report.count(ALLOWANCE.format('<code>', '</code>')) == 1


def _fail_after_challenge(review: ReviewRun, lose: Callable[[], None]) -> tuple[Staging, Path]:
    """The challenge's verdict is admitted, so it stands; the native conversation then fails and ``lose`` runs."""
    staging, store = Staging(review.patch), review.capture()

    def after_acceptance(kind: str) -> None:
        if kind == 'challenge':
            lose()
            raise RuntimeError('original provider error')

    review.grounded()
    review.backend.review_after_acceptance = after_acceptance
    return staging, store


def _private_export(staging: Staging, panel: str) -> dict[str, Any]:
    """The admitted finding is exported privately and completely, never installed publicly."""
    (private_path, private_bytes), = staging.exports()
    assert private_path.read_bytes() == private_bytes
    result: dict[str, Any] = json.loads(private_bytes)
    assert (result['terminal_result']['analysis_state'], result['terminal_result']['projection_valid']) == (
        'complete', True)
    assert [(item['title'], item['placement'], item['line']) for item in result['findings']] == [
        ('Grounded defect', 'inline', 2)]
    assert 'Terminal review finalization failed' not in panel
    return result


# Runner rows: only the real terminal export after admission can lose its checkout, read retained
# bytes, and install privately.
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
    # The run exits 1 because its source is gone, so its record cannot say it succeeded.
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
    failed, replacement = list[bool](), list[object]()
    real_run: Callable[..., subprocess.CompletedProcess[str]] = subprocess.run

    def replace_at_placement(args: list[str], **kwargs: bool | str | Path) -> subprocess.CompletedProcess[str]:
        if failed and not replacement and args[:2] == ['git', 'show'] and args[2].startswith(f'{review.pr.head_sha}:'):
            review.repo.rename(review.tmp / 'removed-source')
            init_repo(review.repo)
            (review.repo / 'replacement.bin').write_bytes(b'replacement\x00\xff')
            replacement.append(tree_entries(review.repo, review.repo / '.git'))
        return real_run(args, **kwargs)

    review.patch.setattr('daydream.git.repo.subprocess.run', replace_at_placement)
    staging, _store = _fail_after_challenge(review, lambda: failed.append(True))
    assert await review.run(worktree=True) == 1
    panel = collapse_panel_text(capsys)
    _private_export(staging, panel)
    assert not review.output.exists()
    assert 'was replaced' in panel
    assert [tree_entries(review.repo, review.repo / '.git')] == replacement
    assert (review.repo / 'replacement.bin').read_bytes() == b'replacement\x00\xff'
