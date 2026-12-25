"""Deterministic tests for fail-closed prior-decision verification (#2114)."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal

import pytest

from daydream import review_stage_inputs, tree_sitter_index
from daydream.committed_review_model import MAX_REFS, HostCachedUnchangedDecision
from daydream.git.models import CapturedFile, GitError, TooLargeSource
from daydream.git.snapshot import IsolatedRepo, capture_source
from daydream.review_prior import (
    PriorReviewDecisions,
    PriorTargetDecision,
    TargetCacheKey,
    build_import_graph,
    compute_target_cache_keys,
    validate_prior_decisions,
    verify_prior_decisions,
)
from daydream.review_result import AnalyzedSubject, analyzed_subject
from daydream.review_stage_inputs import SourceResolver, StageInputs
from tests.harness.fake_clock import FakeClock
from tests.harness.git_helpers import commit, git, init_repo, seed_feature_branch, write_and_stage

if TYPE_CHECKING:
    from collections.abc import Mapping
    from pathlib import Path

_PROFILE_A = "a" * 64
_PROFILE_B = "b" * 64
_OP_A = "1" * 64
_OP_B = "2" * 64


@dataclass(frozen=True)
class _CapturedSnapshot:
    captured: IsolatedRepo
    inputs: StageInputs
    subject: AnalyzedSubject


def _capture(repo: Path, dest: Path, *, base_sha: str, head_sha: str) -> _CapturedSnapshot:
    captured = capture_source(repo, dest, base_sha=base_sha, head_sha=head_sha, local=False, exclude=[])
    diff_path = dest.parent / f"{dest.name}.patch"
    diff_path.write_text(captured.diff, encoding="utf-8")
    inputs = StageInputs.capture(diff_path, list(captured.files), captured)
    diff_key = hashlib.sha256(captured.diff.encode()).hexdigest()
    subject = analyzed_subject("committed", head_sha, base_sha, diff_key)
    return _CapturedSnapshot(captured, inputs, subject)


def _prior_from_keys(
    keys: Mapping[str, TargetCacheKey],
    *,
    profile_digest: str = _PROFILE_A,
    operator_sha256: str | None = None,
    open_claim_files: frozenset[str] = frozenset(),
    open_claim_targets: frozenset[str] = frozenset(),
    status: Literal[
        "reviewed", "host_binary", "host_non_behavioral", "system1_skipped", "host_cached_unchanged",
    ] = "reviewed",
) -> PriorReviewDecisions:
    return PriorReviewDecisions(
        prior_run_id="run-prior-1",
        profile_digest=profile_digest,
        operator_instructions_sha256=operator_sha256,
        targets=tuple(
            PriorTargetDecision(
                target_id=key.target_id,
                file=key.file,
                target_diff_sha256=key.target_diff_sha256,
                neighborhood_sha256=key.neighborhood_sha256,
                status=status,
            )
            for key in keys.values()
        ),
        open_claim_files=open_claim_files,
        open_claim_targets=open_claim_targets,
    )


def _multi_hunk_source(tag: str) -> str:
    pad = "".join(f"PAD_{i} = {i}\n" for i in range(10))
    return (
        f"import os\nimport helper\nA = '{tag}'\n{pad}"
        f"B = '{tag}'\n{pad}"
        f"C = '{tag}'\n{pad}"
        f"D = helper.VALUE\n"
    )


def test_exact_match_admits_unchanged_targets_caps_refs_and_memoizes_reads(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Exact diff and neighborhood match admits unchanged targets, caps evidence_refs, and caches blob reads."""
    repo = tmp_path / "repo"
    head_1 = seed_feature_branch(
        repo,
        base={
            "helper.py": "VALUE = 1\n",
            "service.py": _multi_hunk_source("old"),
            "caller.py": "import service\nOUT = service.D\n",
        },
        feature={
            "service.py": _multi_hunk_source("new"),
            "caller.py": "import service\nOUT = service.D + 1\n",
            "added.py": "import helper\nADDED = helper.VALUE\n",
        },
    )
    base_sha = git(repo, "rev-parse", "main")
    snap_1 = _capture(repo, tmp_path / "cap1", base_sha=base_sha, head_sha=head_1)
    keys_1 = compute_target_cache_keys(
        snap_1.inputs, root=snap_1.captured.root, subject=snap_1.subject,
    )
    assert set(keys_1) == {"added.py", "caller.py", "service.py"}
    # Stored-key contract: the version-2 payload of added.py and its unchanged import helper.py.
    assert keys_1["added.py"].neighborhood_sha256 == "11dec96456afa044e0185693c48437e6ca1c4a77eb95abc4749a5b199616d0d9"

    # Push a new unrelated file in rev 2; all 3 prior targets remain unchanged.
    write_and_stage(repo, "unrelated.py", "EXTRA = 42\n")
    head_2 = commit(repo, "add unrelated")
    snap_2 = _capture(repo, tmp_path / "cap2", base_sha=base_sha, head_sha=head_2)

    read_calls: list[tuple[str, str]] = []
    orig_read = SourceResolver.read_captured

    def _spy_read(self: SourceResolver, side: str, path: str) -> CapturedFile:
        read_calls.append((side, path))
        return orig_read(self, side, path)

    monkeypatch.setattr(SourceResolver, "read_captured", _spy_read)

    prior = _prior_from_keys(keys_1, operator_sha256=_OP_A, status="host_cached_unchanged")
    result = verify_prior_decisions(
        prior,
        snap_2.inputs,
        profile_digest=_PROFILE_A,
        operator_sha256=_OP_A,
        root=snap_2.captured.root,
        subject=snap_2.subject,
    )
    assert result.reason is None
    assert (result.submitted, result.rejected, set(result.admitted)) == (3, 0, {"added.py", "caller.py", "service.py"})
    assert result.descriptor == {"prior_run_id": "run-prior-1", "submitted": 3, "admitted": 3, "rejected": 0}
    # Both service.py and added.py import helper.py; memoization reads each (side, path) at most once.
    assert len(read_calls) == len(set(read_calls))
    assert read_calls.count(("new", "helper.py")) == 1

    service_target = next(t for t in snap_2.inputs.targets if t.target_id == "service.py")
    assert len(service_target.source_options) > MAX_REFS
    service_dec = result.admitted["service.py"]
    assert isinstance(service_dec, HostCachedUnchangedDecision)
    assert (
        service_dec.status,
        service_dec.prior_run_id,
        service_dec.target_diff_sha256,
        service_dec.neighborhood_sha256,
        service_dec.profile_digest,
        len(service_dec.evidence_refs),
    ) == (
        "host_cached_unchanged",
        "run-prior-1",
        keys_1["service.py"].target_diff_sha256,
        keys_1["service.py"].neighborhood_sha256,
        _PROFILE_A,
        MAX_REFS,
    )


def test_changed_target_diff_fails_closed(tmp_path: Path) -> None:
    """Modifying a target's diff invalidates only that target while sibling unchanged targets remain admissible."""
    repo = tmp_path / "repo"
    head_1 = seed_feature_branch(
        repo,
        base={"a.py": "X = 1\n", "b.py": "Y = 1\n"},
        feature={"a.py": "X = 2\n", "b.py": "Y = 2\n"},
    )
    base_sha = git(repo, "rev-parse", "main")
    snap_1 = _capture(repo, tmp_path / "cap1", base_sha=base_sha, head_sha=head_1)
    keys_1 = compute_target_cache_keys(
        snap_1.inputs,
        root=snap_1.captured.root, subject=snap_1.subject,
    )

    write_and_stage(repo, "a.py", "X = 3\n")
    head_2 = commit(repo, "edit a")
    snap_2 = _capture(repo, tmp_path / "cap2", base_sha=base_sha, head_sha=head_2)
    result = verify_prior_decisions(
        _prior_from_keys(keys_1),
        snap_2.inputs,
        profile_digest=_PROFILE_A,
        operator_sha256=None,
        root=snap_2.captured.root,
        subject=snap_2.subject,
    )
    assert (result.reason, result.submitted, result.rejected, set(result.admitted)) == (None, 2, 1, {"b.py"})


def _assert_mid_invalidated(
    snap: _CapturedSnapshot, prior: PriorReviewDecisions, orig_mid: TargetCacheKey,
) -> set[str]:
    keys = compute_target_cache_keys(
        snap.inputs, root=snap.captured.root, subject=snap.subject,
    )
    assert keys["mid.py"].target_diff_sha256 == orig_mid.target_diff_sha256
    assert keys["mid.py"].neighborhood_sha256 != orig_mid.neighborhood_sha256
    res = verify_prior_decisions(
        prior, snap.inputs,
        profile_digest=_PROFILE_A, operator_sha256=None, root=snap.captured.root, subject=snap.subject,
    )
    assert "mid.py" not in res.admitted
    assert "isolated.py" in res.admitted
    return set(res.admitted)


def test_changed_one_hop_imports_and_importers_invalidate_neighborhood(tmp_path: Path) -> None:
    """A changed 1-hop import or importer fails closed; a changed file with unreadable imports neighbors all targets."""
    repo = tmp_path / "repo"
    head_1 = seed_feature_branch(
        repo,
        base={
            "dep_unchanged.py": "U = 1\n",
            "dep_changed.py": "C = 1\n",
            "mid.py": "import dep_unchanged\nimport dep_changed\nM = dep_unchanged.U + dep_changed.C\n",
            "caller.py": "import mid\nR = mid.M\n",
            "isolated.py": "I = 1\n",
            "NOTES.md": "one\n",
        },
        feature={
            "NOTES.md": "two\n",
            "dep_changed.py": "C = 2\n",
            "mid.py": "import dep_unchanged\nimport dep_changed\nM = dep_unchanged.U + dep_changed.C + 1\n",
            "caller.py": "import mid\nR = mid.M + 1\n",
            "isolated.py": "I = 2\n",
        },
    )
    base_1 = git(repo, "rev-parse", "main")
    snap_1 = _capture(repo, tmp_path / "cap1", base_sha=base_1, head_sha=head_1)
    keys_1 = compute_target_cache_keys(
        snap_1.inputs,
        root=snap_1.captured.root, subject=snap_1.subject,
    )
    prior_1 = _prior_from_keys(keys_1)
    assert "NOTES.md" not in keys_1

    # 1. Change 1-hop imported file that is CHANGED in the PR -> invalidates mid.py (and dep_changed.py).
    git(repo, "checkout", "-b", "branch-dep-changed", head_1)
    write_and_stage(repo, "dep_changed.py", "C = 3\n")
    snap_dep_changed = _capture(repo, tmp_path / "cap_dep_c", base_sha=base_1, head_sha=commit(repo, "edit dep"))
    _assert_mid_invalidated(snap_dep_changed, prior_1, keys_1["mid.py"])

    # 2. Change 1-hop importer (caller.py) -> invalidates mid.py even though mid.py's diff and imports are unchanged.
    git(repo, "checkout", "-b", "branch-importer", head_1)
    write_and_stage(repo, "caller.py", "import mid\nR = mid.M + 99\n")
    snap_imp = _capture(repo, tmp_path / "cap_imp", base_sha=base_1, head_sha=commit(repo, "edit caller"))
    admitted_imp = _assert_mid_invalidated(snap_imp, prior_1, keys_1["mid.py"])
    assert {"dep_changed.py", "isolated.py"} <= admitted_imp
    notes_open = verify_prior_decisions(
        _prior_from_keys(keys_1, open_claim_files=frozenset({"NOTES.md"})), snap_imp.inputs,
        profile_digest=_PROFILE_A, operator_sha256=None, root=snap_imp.captured.root, subject=snap_imp.subject,
    )
    assert notes_open.admitted == {}

    # 3. Change 1-hop imported file that stays UNCHANGED in PR (changed on main and rebased) -> invalidates mid.py.
    git(repo, "checkout", "main")
    write_and_stage(repo, "dep_unchanged.py", "U = 999\n")
    base_2 = commit(repo, "main updates dep_unchanged")
    git(repo, "checkout", "-b", "branch-rebased", head_1)
    git(repo, "rebase", "main")
    snap_rebased = _capture(repo, tmp_path / "cap_rebased", base_sha=base_2, head_sha=git(repo, "rev-parse", "HEAD"))
    assert "dep_unchanged.py" not in snap_rebased.inputs.diffs
    _assert_mid_invalidated(snap_rebased, prior_1, keys_1["mid.py"])

    # 4. The file whose imports cannot be read changes, leaves the change or enters it -> invalidates every target.
    git(repo, "checkout", "-b", "branch-notes", head_1)
    write_and_stage(repo, "NOTES.md", "three\n")
    snap_notes = _capture(repo, tmp_path / "cap_notes", base_sha=base_1, head_sha=commit(repo, "edit notes"))
    git(repo, "checkout", "-b", "branch-no-notes", head_1)
    write_and_stage(repo, "NOTES.md", "one\n")
    snap_bare = _capture(repo, tmp_path / "cap_bare", base_sha=base_1, head_sha=commit(repo, "revert notes"))
    keys_bare = compute_target_cache_keys(snap_bare.inputs, root=snap_bare.captured.root, subject=snap_bare.subject)
    assert set(keys_bare) == set(keys_1)
    for prior, snap in ((prior_1, snap_notes), (prior_1, snap_bare), (_prior_from_keys(keys_bare), snap_1)):
        notes_moved = verify_prior_decisions(
            prior, snap.inputs, profile_digest=_PROFILE_A, operator_sha256=None,
            root=snap.captured.root, subject=snap.subject,
        )
        assert (notes_moved.admitted, notes_moved.rejected) == ({}, len(prior.targets))


def test_base_branch_rebase_outside_diff_and_mode_change_fail_closed(tmp_path: Path) -> None:
    """Rebasing a file whose content changed outside the PR hunk, or changing file mode, invalidates cache."""
    pad = "".join(f"LINE_{i} = {i}\n" for i in range(15))
    repo = tmp_path / "repo"
    head_1 = seed_feature_branch(
        repo,
        base={"app.py": f"HEADER = 1\n{pad}TAIL = 1\n", "script.py": "RUN = 1\n"},
        feature={"app.py": f"HEADER = 1\n{pad}TAIL = 2\n", "script.py": "RUN = 2\n"},
    )
    base_1 = git(repo, "rev-parse", "main")
    snap_1 = _capture(repo, tmp_path / "cap1", base_sha=base_1, head_sha=head_1)
    keys_1 = compute_target_cache_keys(
        snap_1.inputs,
        root=snap_1.captured.root, subject=snap_1.subject,
    )

    # Advance main on line 1 of app.py (outside feature's hunk on line 17), then rebase cleanly.
    git(repo, "checkout", "main")
    write_and_stage(repo, "app.py", f"HEADER = 999\n{pad}TAIL = 1\n")
    base_2 = commit(repo, "main updates header")
    git(repo, "checkout", "feature")
    git(repo, "rebase", "main")
    # Also flip executable mode on script.py without changing its text content.
    git(repo, "update-index", "--chmod=+x", "script.py")
    (repo / "script.py").chmod(0o755)
    head_2 = commit(repo, "chmod script")

    snap_2 = _capture(repo, tmp_path / "cap2", base_sha=base_2, head_sha=head_2)
    keys_2 = compute_target_cache_keys(
        snap_2.inputs,
        root=snap_2.captured.root, subject=snap_2.subject,
    )
    assert keys_2["app.py"].neighborhood_sha256 != keys_1["app.py"].neighborhood_sha256
    assert keys_2["script.py"].neighborhood_sha256 != keys_1["script.py"].neighborhood_sha256

    result = verify_prior_decisions(
        _prior_from_keys(keys_1),
        snap_2.inputs,
        profile_digest=_PROFILE_A,
        operator_sha256=None,
        root=snap_2.captured.root,
        subject=snap_2.subject,
    )
    assert (result.admitted, result.submitted, result.rejected) == ({}, 2, 2)


def test_global_fail_closed_gates(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Profile, operator-instruction and repository-rules mismatches reject a prior; a graph error reads incomplete."""
    repo = tmp_path / "repo"
    head = seed_feature_branch(repo, base={"a.py": "X = 1\n"}, feature={"a.py": "X = 2\n"})
    base_sha = git(repo, "rev-parse", "main")
    snap = _capture(repo, tmp_path / "cap", base_sha=base_sha, head_sha=head)
    assert build_import_graph([], snap.captured.root) == ({}, True)
    monkeypatch.setattr(
        tree_sitter_index,
        "build_import_graph_with_status",
        lambda _files, _root: (_ for _ in ()).throw(RuntimeError("boom")),
    )
    assert build_import_graph(["a.py"], snap.captured.root) == ({}, False)
    monkeypatch.undo()
    keys = compute_target_cache_keys(snap.inputs, root=snap.captured.root, subject=snap.subject)

    prior_none = _prior_from_keys(keys, profile_digest=_PROFILE_A, operator_sha256=None)
    prior_op_a = _prior_from_keys(keys, profile_digest=_PROFILE_A, operator_sha256=_OP_A)
    rules_a, rules_b = "5" * 64, "6" * 64
    prior_rules_a = prior_none.model_copy(update={"repository_rules_sha256": rules_a})

    cases = [
        (prior_none, _PROFILE_B, None, None, "profile_digest_mismatch"),
        (prior_none, _PROFILE_A, _OP_A, None, "operator_instructions_mismatch"),
        (prior_op_a, _PROFILE_A, None, None, "operator_instructions_mismatch"),
        (prior_op_a, _PROFILE_A, _OP_B, None, "operator_instructions_mismatch"),
        (prior_none, _PROFILE_A, None, rules_a, "repository_rules_mismatch"),
        (prior_rules_a, _PROFILE_A, None, None, "repository_rules_mismatch"),
        (prior_rules_a, _PROFILE_A, None, rules_b, "repository_rules_mismatch"),
    ]
    for prior, digest, op_sha, rules_sha, expected_reason in cases:
        res = verify_prior_decisions(
            prior, snap.inputs, profile_digest=digest,
            operator_sha256=op_sha, repository_rules_sha256=rules_sha, root=snap.captured.root, subject=snap.subject,
        )
        assert (res.admitted, res.submitted, res.rejected, res.reason) == ({}, 1, 1, expected_reason)
        assert res.descriptor == {
            "prior_run_id": prior.prior_run_id, "submitted": 1, "admitted": 0, "rejected": 1, "reason": expected_reason,
        }

    matched_rules = verify_prior_decisions(
        prior_rules_a, snap.inputs, profile_digest=_PROFILE_A,
        operator_sha256=None, repository_rules_sha256=rules_a, root=snap.captured.root, subject=snap.subject,
    )
    assert (set(matched_rules.admitted), matched_rules.rejected, matched_rules.reason) == ({"a.py"}, 0, None)

    empty_prior = PriorReviewDecisions(prior_run_id="run-empty", profile_digest=_PROFILE_A)
    empty_res = verify_prior_decisions(
        empty_prior, snap.inputs, profile_digest=_PROFILE_A,
        operator_sha256=None, root=snap.captured.root, subject=snap.subject,
    )
    assert (empty_res.admitted, empty_res.submitted, empty_res.rejected, empty_res.reason) == ({}, 0, 0, None)


def test_open_claims_block_target_file_and_one_hop_neighbors(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Open prior claims block matching target_ids, files, and any 1-hop imported or importer neighbor."""
    monkeypatch.setattr(review_stage_inputs, "TARGET_MAX_BYTES", 200)
    middle = "".join(f"MID_{i} = {i}\n" for i in range(20))
    repo = tmp_path / "repo"
    head = seed_feature_branch(
        repo,
        base={
            "dep.py": "D = 1\n",
            "mid.py": "import dep\nM = dep.D\n",
            "caller.py": "import mid\nC = mid.M\n",
            "other.py": "O = 1\n",
            "split.py": f"TOP = 1\n{middle}BOT = 1\n",
            "split_caller.py": "import split\nS = split.TOP\n",
        },
        feature={
            "mid.py": "import dep\nM = dep.D + 1\n",
            "caller.py": "import mid\nC = mid.M + 1\n",
            "other.py": "O = 2\n",
            "split.py": f"TOP = 2\n{middle}BOT = 2\n",
            "split_caller.py": "import split\nS = split.TOP + 1\n",
        },
    )
    base_sha = git(repo, "rev-parse", "main")
    snap = _capture(repo, tmp_path / "cap", base_sha=base_sha, head_sha=head)
    keys = compute_target_cache_keys(
        snap.inputs, root=snap.captured.root, subject=snap.subject,
    )
    split_ids = sorted(tid for tid, key in keys.items() if key.file == "split.py")
    assert len(split_ids) == 2
    assert all(tid.startswith("part:") for tid in split_ids)
    assert {"mid.py", "caller.py", "other.py", "split_caller.py"} <= set(keys)

    def _verify(
        *,
        target_snap: _CapturedSnapshot = snap,
        open_files: frozenset[str] = frozenset(),
        open_targets: frozenset[str] = frozenset(),
    ) -> set[str]:
        return set(verify_prior_decisions(
            _prior_from_keys(keys, open_claim_files=open_files, open_claim_targets=open_targets),
            target_snap.inputs,
            profile_digest=_PROFILE_A, operator_sha256=None, root=target_snap.captured.root,
            subject=target_snap.subject,
        ).admitted)

    # 1. Open claim on one HunkTarget ID (open_claim_targets only) blocks that hunk AND its 1-hop importer.
    admitted_hunk = _verify(open_targets=frozenset({split_ids[0]}))
    assert not ({split_ids[0], "split_caller.py"} & admitted_hunk)
    assert {split_ids[1], "mid.py", "caller.py", "other.py"} <= admitted_hunk

    # 2. Open claim on mid.py (via files OR targets only) blocks mid.py AND its 1-hop importer caller.py.
    for admitted_mid in (_verify(open_files=frozenset({"mid.py"})), _verify(open_targets=frozenset({"mid.py"}))):
        assert not ({"mid.py", "caller.py"} & admitted_mid)
        assert {"other.py", "split_caller.py"} <= admitted_mid

    # 3. Open claim on unchanged imported dep.py (via files OR targets only) blocks mid.py (1-hop), not caller.py.
    for admitted_dep in (_verify(open_files=frozenset({"dep.py"})), _verify(open_targets=frozenset({"dep.py"}))):
        assert "mid.py" not in admitted_dep
        assert {"caller.py", "other.py", "split_caller.py"} <= admitted_dep

    # 4. Open claim on importer caller.py blocks caller.py AND mid.py (its imported 1-hop neighbor).
    admitted_imp = _verify(open_files=frozenset({"caller.py"}))
    assert not ({"caller.py", "mid.py"} & admitted_imp)
    assert "other.py" in admitted_imp

    # 5. Adding an earlier split file shifts split.py's part:NNNNNN IDs; prior open_claim_targets still blocks
    #    split_caller.py via prior.targets while unrelated whole-file targets stay reusable.
    write_and_stage(repo, "aaa_split.py", f"TOP = 2\n{middle}BOT = 2\n")
    snap_shifted = _capture(repo, tmp_path / "cap_shifted", base_sha=base_sha, head_sha=commit(repo, "add aaa_split"))
    shifted_split_ids = sorted(t.target_id for t in snap_shifted.inputs.targets if t.file == "split.py")
    assert shifted_split_ids != split_ids
    admitted_shifted = _verify(target_snap=snap_shifted, open_targets=frozenset({split_ids[0]}))
    assert not ({*shifted_split_ids, "split_caller.py"} & admitted_shifted)
    assert {"mid.py", "caller.py", "other.py"} <= admitted_shifted

    # 6. An unresolvable hunk-split part:NNNNNN ID in open_claim_targets (absent from prior.targets) fails closed.
    without_split_part = {tid: key for tid, key in keys.items() if tid != split_ids[0]}
    unresolved = verify_prior_decisions(
        _prior_from_keys(without_split_part, open_claim_targets=frozenset({split_ids[0]})),
        snap_shifted.inputs,
        profile_digest=_PROFILE_A, operator_sha256=None, root=snap_shifted.captured.root,
        subject=snap_shifted.subject,
    )
    assert (unresolved.admitted, unresolved.reason) == ({}, "unresolved_open_claim_target")


def test_hard_denied_paths_fail_closed_even_with_exact_hashes(tmp_path: Path) -> None:
    """Security-critical paths like auth/login.py and auth.py never admit from prior cache."""
    repo = tmp_path / "repo"
    head = seed_feature_branch(
        repo,
        base={"auth/login.py": "TOKEN = 1\n", "auth.py": "KEY = 1\n", "plain.py": "VAL = 1\n"},
        feature={"auth/login.py": "TOKEN = 2\n", "auth.py": "KEY = 2\n", "plain.py": "VAL = 2\n"},
    )
    base_sha = git(repo, "rev-parse", "main")
    snap = _capture(repo, tmp_path / "cap", base_sha=base_sha, head_sha=head)
    keys = compute_target_cache_keys(
        snap.inputs, root=snap.captured.root, subject=snap.subject,
    )
    assert set(keys) == {"auth.py", "auth/login.py", "plain.py"}
    result = verify_prior_decisions(
        _prior_from_keys(keys),
        snap.inputs,
        profile_digest=_PROFILE_A,
        operator_sha256=None,
        root=snap.captured.root,
        subject=snap.subject,
    )
    assert (result.reason, result.submitted, result.rejected, set(result.admitted)) == (None, 3, 2, {"plain.py"})


def test_binary_already_decided_duplicate_and_mismatched_file_fail_closed(tmp_path: Path) -> None:
    """Binary targets, already-decided targets, duplicate target_ids, and mismatched files fail closed."""
    repo = tmp_path / "repo"
    base: dict[str, str | bytes] = {
        "logo.bin": b"\x00\x01\x02\xff",
        "fmt.py": "A = 1\n",
        "dup.py": "B = 1\n",
        "mismatch.py": "C = 1\n",
        "ok.py": "D = 1\n",
    }
    feature: dict[str, str | bytes] = {
        "logo.bin": b"\x00\x01\x03\xff",
        "fmt.py": "A =   1\n",
        "dup.py": "B = 2\n",
        "mismatch.py": "C = 2\n",
        "ok.py": "D = 2\n",
    }
    head = seed_feature_branch(repo, base=base, feature=feature)
    base_sha = git(repo, "rev-parse", "main")
    snap = _capture(repo, tmp_path / "cap", base_sha=base_sha, head_sha=head)
    keys = compute_target_cache_keys(
        snap.inputs, root=snap.captured.root, subject=snap.subject,
    )
    assert set(keys) == {"dup.py", "fmt.py", "mismatch.py", "ok.py"}
    assert all("logo.bin" in key.neighbors for key in keys.values())

    dup_entry = PriorTargetDecision(
        target_id="dup.py",
        file="dup.py",
        target_diff_sha256=keys["dup.py"].target_diff_sha256,
        neighborhood_sha256=keys["dup.py"].neighborhood_sha256,
        status="reviewed",
    )
    prior = PriorReviewDecisions(
        prior_run_id="run-mixed",
        profile_digest=_PROFILE_A,
        targets=(
            PriorTargetDecision(
                target_id="logo.bin",
                file="logo.bin",
                target_diff_sha256="0" * 64,
                neighborhood_sha256="1" * 64,
                status="reviewed",
            ),
            PriorTargetDecision(
                target_id="fmt.py",
                file="fmt.py",
                target_diff_sha256=keys["fmt.py"].target_diff_sha256,
                neighborhood_sha256=keys["fmt.py"].neighborhood_sha256,
                status="host_non_behavioral",
            ),
            dup_entry,
            dup_entry,
            dup_entry,
            PriorTargetDecision(
                target_id="mismatch.py",
                file="other.py",
                target_diff_sha256=keys["mismatch.py"].target_diff_sha256,
                neighborhood_sha256=keys["mismatch.py"].neighborhood_sha256,
                status="reviewed",
            ),
            PriorTargetDecision(
                target_id="ok.py",
                file="ok.py",
                target_diff_sha256=keys["ok.py"].target_diff_sha256,
                neighborhood_sha256=keys["ok.py"].neighborhood_sha256,
                status="reviewed",
            ),
        ),
    )
    result = verify_prior_decisions(
        prior,
        snap.inputs,
        profile_digest=_PROFILE_A,
        operator_sha256=None,
        root=snap.captured.root,
        subject=snap.subject,
        already_decided={"fmt.py"},
    )
    # Non-reviewed prior statuses (system1_skipped, host_non_behavioral, host_binary) fail closed.
    for bad_status in ("system1_skipped", "host_non_behavioral", "host_binary"):
        bad_prior = _prior_from_keys({"ok.py": keys["ok.py"]}, status=bad_status)
        bad_res = verify_prior_decisions(
            bad_prior, snap.inputs, profile_digest=_PROFILE_A,
            operator_sha256=None, root=snap.captured.root, subject=snap.subject,
        )
        assert (bad_res.admitted, bad_res.rejected) == ({}, 1), bad_status
    assert (result.reason, result.submitted, result.rejected, set(result.admitted)) == (None, 7, 6, {"ok.py"})


def test_storage_errors_oversized_blobs_symlinks_and_unfrozen_worktrees_fail_closed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Storage errors, oversized blobs, a spent import budget and unfrozen subjects fail closed; symlinks hash."""
    repo = tmp_path / "repo"
    init_repo(repo)
    write_and_stage(repo, {
        "dep.py": "D = 1\n",
        "good.py": "G = 1\n",
        "uses_dep.py": "import dep\nU = dep.D\n",
        "caller.py": "import good\nC = good.G\n",
    })
    (repo / "link.py").symlink_to("good.py")
    git(repo, "add", "link.py")
    base_sha = commit(repo, "base")
    git(repo, "checkout", "-b", "feature")
    (repo / "link.py").unlink()
    write_and_stage(repo, {
        "good.py": "G = 2\n",
        "uses_dep.py": "import dep\nU = dep.D + 1\n",
        "caller.py": "import good\nC = good.G + 1\n",
        "link.py": "L = 1\n",
    })
    head = commit(repo, "feature")
    snap = _capture(repo, tmp_path / "cap", base_sha=base_sha, head_sha=head)
    keys = compute_target_cache_keys(
        snap.inputs, root=snap.captured.root, subject=snap.subject,
    )
    # link.py replaced a symlink (MissingSource(absent=False)) with a regular file and still hashes cleanly.
    assert set(keys) == {"caller.py", "good.py", "link.py", "uses_dep.py"}

    # Uncaptured LocalSubject and unfrozen WorktreeSubject fail closed; frozen WorktreeSubject succeeds.
    diff_path = tmp_path / "uncaptured.patch"
    diff_path.write_text(snap.captured.diff, encoding="utf-8")
    uncaptured = StageInputs.capture(diff_path, ["good.py"], None)
    diff_key = snap.subject.diff_key
    local_subj = analyzed_subject("local", head, base_sha, diff_key, source_id="f" * 64)
    wt_subj = analyzed_subject("worktree", head, base_sha, diff_key)
    assert compute_target_cache_keys(uncaptured, root=repo, subject=local_subj) == {}
    assert compute_target_cache_keys(uncaptured, root=repo, subject=wt_subj) == {}
    assert set(compute_target_cache_keys(
        uncaptured, root=repo, subject=wt_subj, worktree_snapshot=head,
    )) == {"good.py"}

    # Each storage fault fails closed alone: an oversized imported candidate rejects only its importer, while an
    # oversized or unreadable changed file is a neighbor of every target.
    orig_read = SourceResolver.read_captured
    faults: dict[str, tuple[TooLargeSource | GitError, set[str]]] = {
        "dep.py": (TooLargeSource(oid="0" * 40, size=99_999_999), {"caller.py", "good.py", "link.py"}),
        "link.py": (TooLargeSource(oid="1" * 40, size=99_999_999), set()),
        "caller.py": (GitError("simulated read error"), set()),
    }
    for faulty, (fault, admitted) in faults.items():
        def _faulty_read(self: SourceResolver, side: str, path: str, faulty: str = faulty,
                         fault: TooLargeSource | GitError = fault) -> CapturedFile:
            if side != "new" or path != faulty:
                return orig_read(self, side, path)
            if isinstance(fault, GitError):
                raise fault
            return fault

        monkeypatch.setattr(SourceResolver, "read_captured", _faulty_read)
        faulty_res = verify_prior_decisions(
            _prior_from_keys(keys), snap.inputs,
            profile_digest=_PROFILE_A, operator_sha256=None, root=snap.captured.root, subject=snap.subject,
        )
        assert (set(faulty_res.admitted), faulty_res.rejected) == (admitted, 4 - len(admitted)), faulty
    monkeypatch.setattr(SourceResolver, "read_captured", orig_read)
    _assert_slow_parse_cuts_off_later_files(snap, monkeypatch)
    _assert_edge_files_fail_closed(tmp_path)


def _assert_slow_parse_cuts_off_later_files(snap: _CapturedSnapshot, monkeypatch: pytest.MonkeyPatch) -> None:
    """A parse that spends the import budget leaves later files keyless and neighbors of every parsed target."""
    fake_clock = FakeClock().install(monkeypatch)
    orig_read = SourceResolver.read_captured

    def _slow_read(self: SourceResolver, side: str, path: str) -> CapturedFile:
        if (side, path) == ("new", "good.py"):
            fake_clock.advance(tree_sitter_index.IMPORT_PARSE_WALL_BUDGET_S + 1)
        return orig_read(self, side, path)

    monkeypatch.setattr(SourceResolver, "read_captured", _slow_read)
    cut_off = compute_target_cache_keys(snap.inputs, root=snap.captured.root, subject=snap.subject)
    assert {file: key.neighbors for file, key in cut_off.items()} == {
        "caller.py": {"good.py", "link.py", "uses_dep.py"}, "good.py": {"caller.py", "link.py", "uses_dep.py"},
    }
    monkeypatch.undo()


def _assert_edge_files_fail_closed(tmp_path: Path) -> None:
    """Non-UTF-8 text, syntax errors, symlinked 1-hop imports, and renames from hard-denied paths fail closed."""
    edge_repo = tmp_path / "edge_repo"
    init_repo(edge_repo)
    base_files: dict[str, str | bytes] = {
        "auth/login.py": "TOKEN = 1\n",
        "real_dep.py": "V = 1\n",
        "removed.py": "GONE = 1\n",
        "latin.py": b"# old\nimport real_dep\nX = 1\n",
        "broken.py": "import real_dep\nY = 1\n",
        "uses_link.py": "import sym_dep\nZ = 1\n",
        "uses_new_link.py": "import new_link\nW = 1\n",
    }
    write_and_stage(edge_repo, base_files)
    (edge_repo / "sym_dep.py").symlink_to("real_dep.py")
    git(edge_repo, "add", "sym_dep.py")
    edge_base = commit(edge_repo, "base")
    git(edge_repo, "checkout", "-b", "feat")
    git(edge_repo, "mv", "auth/login.py", "plain.py")
    git(edge_repo, "rm", "removed.py")
    feat_files: dict[str, str | bytes] = {
        "latin.py": b"# caf\xe9\nimport real_dep\nX = 2\n",
        "broken.py": "x = (\nimport real_dep\n)\n",
        "uses_link.py": "import sym_dep\nZ = 2\n",
        "uses_new_link.py": "import new_link\nW = 2\n",
    }
    write_and_stage(edge_repo, feat_files)
    (edge_repo / "new_link.py").symlink_to("real_dep.py")
    git(edge_repo, "add", "new_link.py")
    edge_head = commit(edge_repo, "feat")
    edge_snap = _capture(edge_repo, tmp_path / "edge_cap", base_sha=edge_base, head_sha=edge_head)
    edge_keys = compute_target_cache_keys(
        edge_snap.inputs, root=edge_snap.captured.root, subject=edge_snap.subject,
    )
    # plain.py and deleted removed.py have keys; latin.py (non-UTF-8), broken.py (syntax error), and
    # symlink importers (uses_link.py, uses_new_link.py) fail closed.
    assert set(edge_keys) == {"plain.py", "removed.py"}
    # The files whose imports cannot be read are neighbors of unrelated targets (including deletions).
    assert edge_keys["plain.py"].neighbors == {"broken.py", "latin.py", "new_link.py"}
    assert edge_keys["removed.py"].neighbors == {"broken.py", "latin.py", "new_link.py"}
    # Pin removed.py's v2 neighborhood digest: absent new side hashes as missing:absent, distinct from non_regular.
    old_removed_oid = git(edge_repo, "rev-parse", f"{edge_base}:removed.py")
    broken_oid = git(edge_repo, "rev-parse", f"{edge_head}:broken.py")
    latin_oid = git(edge_repo, "rev-parse", f"{edge_head}:latin.py")
    diff_by_file = {t.file: edge_snap.inputs.diffs[t.target_id] for t in edge_snap.inputs.targets}
    expected_payload = {
        "version": 2,
        "file": "removed.py",
        "old": [["removed.py", f"text:{old_removed_oid}:100644"]],
        "new": "missing:absent",
        "neighbors": [
            ["broken.py", f"text:{broken_oid}:100644", hashlib.sha256(diff_by_file["broken.py"].encode()).hexdigest()],
            ["latin.py", f"binary:{latin_oid}", hashlib.sha256(diff_by_file["latin.py"].encode()).hexdigest()],
            ["new_link.py", "missing:non_regular", hashlib.sha256(diff_by_file["new_link.py"].encode()).hexdigest()],
        ],
    }
    expected_digest = hashlib.sha256(
        json.dumps(expected_payload, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()
    assert edge_keys["removed.py"].neighborhood_sha256 == expected_digest
    edge_prior = _prior_from_keys(edge_keys)
    edge_res = verify_prior_decisions(
        edge_prior, edge_snap.inputs,
        profile_digest=_PROFILE_A, operator_sha256=None, root=edge_snap.captured.root, subject=edge_snap.subject,
    )
    assert (set(edge_res.admitted), edge_res.rejected) == ({"removed.py"}, 1)
    assert edge_res.admitted["removed.py"].status == "host_cached_unchanged"
    # Modifying a neighbor of the deleted file rejects its cached decision.
    write_and_stage(edge_repo, "broken.py", "x = (\nimport real_dep\n# changed\n)\n")
    edge_head_2 = commit(edge_repo, "change neighbor")
    edge_snap_2 = _capture(edge_repo, tmp_path / "edge_cap_2", base_sha=edge_base, head_sha=edge_head_2)
    edge_res_2 = verify_prior_decisions(
        edge_prior, edge_snap_2.inputs,
        profile_digest=_PROFILE_A, operator_sha256=None, root=edge_snap_2.captured.root, subject=edge_snap_2.subject,
    )
    assert (edge_res_2.admitted, edge_res_2.rejected) == ({}, 2)


def test_validate_prior_decisions() -> None:
    """validate_prior_decisions admits None/valid models and rejects wrong types or blank/control-char run IDs."""
    assert validate_prior_decisions(None) is None
    valid = PriorReviewDecisions(prior_run_id="run 1~", profile_digest=_PROFILE_A)
    assert validate_prior_decisions(valid) is valid
    valid_nbsp = PriorReviewDecisions(prior_run_id="\xa0run", profile_digest=_PROFILE_A)
    assert validate_prior_decisions(valid_nbsp) is valid_nbsp

    for bad_obj in ({"prior_run_id": "run-1", "profile_digest": _PROFILE_A}, "run-1", 42):
        with pytest.raises(ValueError, match="prior_decisions must be a validated PriorReviewDecisions"):
            validate_prior_decisions(bad_obj)

    for bad_run_id in (
        "   ", "\t", "run\n1", "run\r1", "run\x001", "run\x1f1", "run\x7f1", "run\x801", "run\x9f1",
        "run\u20281", "run\u202e1",
    ):
        invalid = PriorReviewDecisions(prior_run_id=bad_run_id, profile_digest=_PROFILE_A)
        with pytest.raises(ValueError, match="prior_run_id"):
            validate_prior_decisions(invalid)
