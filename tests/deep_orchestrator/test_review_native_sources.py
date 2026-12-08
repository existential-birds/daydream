"""Ordinary file inputs keep useful before-side context for file-only backends."""
from __future__ import annotations

import hashlib
from typing import TYPE_CHECKING, cast

import pytest

from daydream import runner
from daydream.committed_review_model import AssignedRef, AssignedSelector, SupportingRef, SupportingSelector
from daydream.deep import orchestrator
from daydream.git.models import CapturedFile, GitError
from daydream.git.repo import GitRepo
from daydream.git.snapshot import capture_source, read_blob
from daydream.host_tools import HostToolFatal, HostToolRejected
from daydream.prompt_budget import SanctionedInputUnavailable
from daydream.review_result import analyzed_subject
from daydream.review_source_refs import SourceResolver
from daydream.review_stage_inputs import StageInputs
from daydream.run_spec import LocalReviewMode
from tests.deep_orchestrator.test_review_completion import ReviewRun
from tests.harness.console import collapse_panel_text
from tests.harness.git_helpers import commit, git, init_repo, seed_feature_branch, tracked_source_state

if TYPE_CHECKING:
    from collections.abc import Awaitable, Callable
    from pathlib import Path

    from daydream.run_session import RunSession


@pytest.mark.usefixtures('fake_gh')
async def test_local_capture_failures_refuse_dispatch_without_changing_the_source(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str],
) -> None:
    """A captured source tampered before setup refuses model dispatch with an actionable cause."""
    repo = tmp_path / 'unstable_local'
    seed_feature_branch(repo, base={'api.py': 'VALUE = 0\n'}, feature={'api.py': 'VALUE = 1\n'})
    review = ReviewRun(repo, tmp_path, monkeypatch)
    before = tracked_source_state(repo)
    index = (repo / '.git/index').read_bytes()
    observed: list[Path] = []

    def tamper[**P](setup: Callable[P, Awaitable[int]]) -> Callable[P, Awaitable[int]]:
        async def before_setup(*args: P.args, **kwargs: P.kwargs) -> int:
            work = cast('RunSession', args[0]).work
            assert work.captured_source is not None
            assert work.repo != repo
            observed.append(work.repo)
            (work.repo / 'api.py').write_bytes(b'TAMPER = True\n')
            return await setup(*args, **kwargs)
        return before_setup

    monkeypatch.setattr(runner, 'run_review', tamper(orchestrator.run_review))
    assert await review.run(LocalReviewMode()) == 1
    assert "captured native source population changed at 'api.py'" in collapse_panel_text(capsys)
    assert review.backend.calls == []
    assert len(observed) == 1
    assert not observed[0].exists()
    assert (repo / '.git/index').read_bytes() == index
    assert tracked_source_state(repo) == before
    assert not review.output.exists()
    assert not (repo / '.review-output.md').exists()
    assert not (repo / '.daydream/deep/review-coverage.json').exists()


def _inputs(repo: Path, root: Path, base: str, head: str) -> tuple[StageInputs, Path]:
    patch = GitRepo(repo).branch_diff(base, head)
    root.mkdir()
    diff_path = root / 'diff.patch'
    diff_path.write_text(patch)
    files = [line.split(' b/', 1)[1] for line in patch.splitlines() if line.startswith('diff --git ')]
    return StageInputs.capture(diff_path, files, None), diff_path


def _supporting(path: str = 'support.py', end: int = 2, side: str = 'new') -> SupportingSelector:
    return SupportingSelector.model_validate(
        {'path': path, 'side': side, 'source_range': {'start': 1, 'end': end}, 'basis': 'source_inspection'})


def _commit_unusable_blobs(repo: Path) -> None:
    # NUL makes Git keep a binary blob; the symlink is not a regular blob.
    (repo / 'binary.dat').write_bytes(b'\xff\0\n')
    (repo / 'oversized.py').write_text('#' * (64 * 1024 + 1))
    (repo / 'symlink.py').symlink_to('support.py')
    git(repo, 'add', 'binary.dat', 'oversized.py', 'symlink.py')
    git(repo, 'commit', '-m', 'add bounded source boundary cases')
    # Without the worktree link, only the pinned tree can refuse the symlink blob.
    (repo / 'symlink.py').unlink()


def test_supporting_selectors_resolve_against_the_pinned_git_blob(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Supporting ranges are bounded by the pinned blob, never the worktree; unusable blobs are correctable."""
    repo = tmp_path / 'pinned_selectors'
    supported = 'FIRST = "界"\u2028STILL_FIRST = True\nSECOND = True\n'
    before = 'UNCHANGED = True\nVALUE = 0\nTRAILING = True\n'
    seed_feature_branch(repo, base={'api.py': before, 'support.py': supported},
                        feature={'api.py': before.replace('VALUE = 0', 'VALUE = 1'), 'support.py': supported})
    _commit_unusable_blobs(repo)
    base, head = git(repo, 'rev-parse', 'main'), git(repo, 'rev-parse', 'HEAD')
    inputs, diff_path = _inputs(repo, tmp_path / 'inputs', base, head)
    subject = analyzed_subject('committed', head, base, hashlib.sha256(inputs.text.encode()).hexdigest())
    # The worktree disagrees after capture: its bytes never bound a supporting range.
    (repo / 'support.py').write_text('MUTABLE_WORKTREE_CONTENT\n')
    resolver = SourceResolver(subject, repo, inputs.options(), captured=None)
    (assigned,) = [ref for ref in inputs.options().values() if ref.path == 'api.py' and ref.side == 'new']

    contained = AssignedSelector.model_validate(
        {'source_id': assigned.source_id, 'basis': 'supplied_diff', 'source_range': {'start': 2, 'end': 2}})
    assert resolver.resolve([contained, _supporting(), _supporting('oversized.py', 1)]) == [
        AssignedRef.model_validate({**assigned.model_dump(), 'source_range': {'start': 2, 'end': 2}}),
        *(SupportingRef.model_validate(ref.model_dump()) for ref in (_supporting(), _supporting('oversized.py', 1)))]
    for selector, expected in ((_supporting(end=3), 'allowed 1..2'), (_supporting('missing.py'), 'no UTF-8'),
                               (_supporting('../support.py', 1), 'inside the repository'),
                               (_supporting('binary.dat', 1), 'no UTF-8'),
                               (_supporting('symlink.py', 1), 'no UTF-8')):
        with pytest.raises(HostToolRejected, match=expected) as rejected:
            resolver.resolve([contained, selector])
        assert all(text in str(rejected.value) for text in ('evidence_refs', 'choose a confined UTF-8 regular file'))
    with pytest.raises(HostToolRejected, match='include at least one assigned source_id'):
        resolver.resolve([_supporting()])
    with pytest.raises(HostToolRejected, match='bytes exceeds 8192'):
        resolver.resolve([contained, *(_supporting('x' * 3000 + str(index)) for index in range(3))])
    # Lost storage on a real Git reread is not a model error: it ends the invocation, naming only the selector.
    real_read = read_blob
    unavailable = repo / '.git-unavailable'

    def lose_storage(source_repo: GitRepo, ref: str, path: str) -> CapturedFile:
        (repo / '.git').rename(unavailable)
        return real_read(source_repo, ref, path)

    monkeypatch.setattr('daydream.review_source_refs.read_blob', lose_storage)
    try:
        with pytest.raises(HostToolFatal) as fatal:
            SourceResolver(subject, repo, inputs.options(), captured=None).resolve([contained, _supporting()])
    finally:
        unavailable.rename(repo / '.git')
    assert fatal.value.code == 'input_unavailable'
    assert isinstance(fatal.value.__cause__, GitError)
    assert "'support.py' (new)" in str(fatal.value)
    assert str(repo) not in str(fatal.value)
    # The reviewer revalidates the canonical change before every admission; changed bytes stop it.
    inputs.revalidate()
    diff_path.write_text(inputs.text + '# changed after capture\n')
    with pytest.raises(SanctionedInputUnavailable, match='changed after capture'):
        inputs.revalidate()


def test_captured_and_working_subjects_read_only_their_own_source(tmp_path: Path) -> None:
    """A capture answers from its own storage; working edits are read only as a fixing run froze them.

    A local subject whose capture storage is gone ends the invocation instead of reading the repository.
    """
    repo = tmp_path / 'subjects'
    base_files: dict[str, str | bytes] = {'api.py': 'VALUE = 1\nOTHER = 1\n', 'logo.bin': b'\x00\xff\x02'}
    seed_feature_branch(repo, base=base_files,
                        feature={**base_files, 'api.py': 'VALUE = 0\nOTHER = 1\n', 'logo.bin': b'\x00\xfe\x02'})
    base, head = git(repo, 'rev-parse', 'main'), git(repo, 'rev-parse', 'HEAD')
    inputs, _ = _inputs(repo, tmp_path / 'inputs', base, head)
    subject = analyzed_subject('committed', head, base, hashlib.sha256(inputs.text.encode()).hexdigest())

    captured = capture_source(repo, tmp_path / 'captured', base_sha=base, head_sha=head, local=False, exclude=[])
    from_capture = SourceResolver(subject, captured.root, inputs.options(), captured=captured)
    (ref,) = from_capture.resolve([_supporting('api.py', side='old')], require_assigned=False)
    assert ref.path == 'api.py'
    with pytest.raises(HostToolRejected, match='no UTF-8'):
        from_capture.resolve([_supporting('logo.bin', side='old')], require_assigned=False)
    fields = subject.model_dump(exclude={'kind'})
    working = analyzed_subject('worktree', **fields)
    with pytest.raises(HostToolRejected, match='not frozen; choose side old'):
        SourceResolver(working, repo, {}, captured=None).resolve([_supporting('api.py')], require_assigned=False)
    (repo / 'api.py').write_text('A\nB\nC\nD\n')
    frozen = SourceResolver(working, repo, {}, captured=None, worktree_snapshot=GitRepo(repo).stash_create())
    (repo / 'api.py').write_text('')
    assert frozen.line_count('new', 'api.py', 'label') == 4
    local = SourceResolver(analyzed_subject('local', **fields, source_id='0' * 64), repo, {}, captured=None)
    with pytest.raises(HostToolFatal, match='storage is unavailable') as unavailable:
        local.resolve([_supporting('api.py', side='old')], require_assigned=False)
    assert unavailable.value.code == 'input_unavailable'


@pytest.mark.parametrize(('lines', 'to_symlink'), [(3, True), (3000, True), (3000, False)],
                         ids=['whole-file', 'split', 'split-to-regular'])
def test_type_changed_path_keeps_old_side_refs_under_each_block_header(
    tmp_path: Path, *, lines: int, to_symlink: bool,
) -> None:
    """A type change is a deletion block then an addition block for one path.

    Removed lines stay citable on the old side, and a hunk target carries only its own block's header,
    whether the oversized block comes first (regular file to symlink) or last (symlink to regular file).
    """
    repo = tmp_path / 'repo'
    init_repo(repo)
    (repo / 'target').write_text('t\n')
    regular = ''.join(f'line {index} ' + 'y' * 40 + '\n' for index in range(lines))
    head = ''
    for side, symlink in (('base', not to_symlink), ('type change', to_symlink)):
        (repo / 'x').unlink(missing_ok=True)
        if symlink:
            (repo / 'x').symlink_to('target')
        else:
            (repo / 'x').write_text(regular)
        git(repo, 'add', '.')
        head = commit(repo, side)
    inputs, _ = _inputs(repo, tmp_path / 'inputs', git(repo, 'rev-parse', 'HEAD~1'), head)
    targets = inputs.targets
    if lines == 3:
        # Each joined block's hunk stops at the next block's header: no range past EOF, no empty new side.
        assert [(ref.side, ref.path, ref.source_range.model_dump() if ref.source_range else None)
                for target in targets for ref in target.source_options] == [
            ('old', 'x', {'start': 1, 'end': 3}), ('new', 'x', {'start': 1, 'end': 1})]
        return
    # An oversized file is reviewed hunk by hunk: each block's hunk is its own target under its own header.
    refs = [{(ref.side, ref.path) for ref in target.source_options} for target in targets]
    headers = [[line for line in inputs.diffs[target.target_id].splitlines()
                if line.startswith(('diff --git', 'new file', 'deleted file'))] for target in targets]
    assert headers == [['diff --git a/x b/x', 'deleted file mode ' + ('100644' if to_symlink else '120000')],
                       ['diff --git a/x b/x', 'new file mode ' + ('120000' if to_symlink else '100644')]]
    assert refs == [{('old', 'x')}, {('new', 'x')}]
