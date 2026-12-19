import hashlib
from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal, cast

import pytest

from daydream import review_stage_inputs, tree_sitter_index
from daydream.committed_review_model import MAX_REFS, HostCachedUnchangedDecision
from daydream.git.models import CapturedFile, GitError, TooLargeSource
from daydream.git.snapshot import IsolatedRepo, capture_source
from daydream.review_prior import (
    PriorReviewDecisions,
    PriorTargetDecision,
    PriorVerificationResult,
    TargetCacheKey,
    build_import_graph,
    compute_target_cache_keys,
    validate_prior_decisions,
    verify_prior_decisions,
)
from daydream.review_result import AnalyzedSubject, analyzed_subject
from daydream.review_stage_inputs import SourceResolver, StageInputs
from tests.harness.git_helpers import commit, git, init_repo, seed_feature_branch, write_and_stage

if TYPE_CHECKING:
    from collections.abc import Mapping
    from pathlib import Path
_PROFILE_A, _PROFILE_B, _OP_A, _OP_B = "a" * 64, "b" * 64, "1" * 64, "2" * 64
_Status = Literal["reviewed", "host_binary", "host_non_behavioral", "system1_skipped", "host_cached_unchanged"]
@dataclass(frozen=True)
class _CapturedSnapshot:
    captured: IsolatedRepo
    inputs: StageInputs
    graph: dict[str, set[str]]
    graph_complete: bool
    subject: AnalyzedSubject
def _capture(repo: Path, dest: Path, *, base_sha: str, head_sha: str) -> _CapturedSnapshot:
    captured = capture_source(repo, dest, base_sha=base_sha, head_sha=head_sha, local=False, exclude=[])
    diff_path = dest.parent / f"{dest.name}.patch"
    diff_path.write_text(captured.diff, encoding="utf-8")
    graph, complete = build_import_graph(list(captured.files), captured.root)
    subject = analyzed_subject("committed", head_sha, base_sha, hashlib.sha256(captured.diff.encode()).hexdigest())
    return _CapturedSnapshot(captured, StageInputs.capture(diff_path, list(captured.files), captured), graph, complete,
                             subject)
def _prior_from_keys(
    keys: Mapping[str, TargetCacheKey], *, profile_digest: str = _PROFILE_A, operator_sha256: str | None = None,
    open_claim_files: frozenset[str] = frozenset(), open_claim_targets: frozenset[str] = frozenset(),
    status: _Status = "reviewed",) -> PriorReviewDecisions:
    return PriorReviewDecisions(
        prior_run_id="run-prior-1", profile_digest=profile_digest, operator_instructions_sha256=operator_sha256,
        targets=tuple(PriorTargetDecision(target_id=k.target_id, file=k.file, target_diff_sha256=k.target_diff_sha256,
            neighborhood_sha256=k.neighborhood_sha256, status=status,) for k in keys.values()),
        open_claim_files=open_claim_files, open_claim_targets=open_claim_targets,)
def _keys(snap: _CapturedSnapshot, *, graph_complete: bool | None = None, **kw: object) -> dict[str, TargetCacheKey]:
    return compute_target_cache_keys(
        snap.inputs, snap.graph, graph_complete=snap.graph_complete if graph_complete is None else graph_complete,
        root=snap.captured.root, subject=snap.subject, **kw,  # type: ignore[arg-type]
    )
def _verify(prior: PriorReviewDecisions, snap: _CapturedSnapshot, *, graph_complete: bool | None = None,
    profile_digest: str = _PROFILE_A, operator_sha256: str | None = None, **kw: object,) -> PriorVerificationResult:
    return verify_prior_decisions(prior, snap.inputs, snap.graph,
        graph_complete=snap.graph_complete if graph_complete is None else graph_complete,
        profile_digest=profile_digest, operator_sha256=operator_sha256, root=snap.captured.root, subject=snap.subject,
        **kw,  # type: ignore[arg-type]
    )
def _multi_hunk_source(tag: str) -> str:
    pad = "".join(f"PAD_{i} = {i}\n" for i in range(10))
    return (f"import os\nimport helper\nA = '{tag}'\n{pad}"
            f"B = '{tag}'\n{pad}"
            f"C = '{tag}'\n{pad}"
            f"D = helper.VALUE\n")
def test_exact_match_admits_unchanged_targets_caps_refs_and_memoizes_reads(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    repo = tmp_path / "repo"
    head_1 = seed_feature_branch(
        repo,
        base={"helper.py": "VALUE = 1\n", "service.py": _multi_hunk_source("old"),
              "caller.py": "import service\nOUT = service.D\n"},
        feature={"service.py": _multi_hunk_source("new"), "caller.py": "import service\nOUT = service.D + 1\n",
                 "added.py": "import helper\nADDED = helper.VALUE\n"},
    )
    base_sha = git(repo, "rev-parse", "main")
    snap_1 = _capture(repo, tmp_path / "cap1", base_sha=base_sha, head_sha=head_1)
    assert snap_1.graph_complete is True
    keys_1 = _keys(snap_1, graph_complete=True)
    assert set(keys_1) == {"added.py", "caller.py", "service.py"}
    write_and_stage(repo, "unrelated.py", "EXTRA = 42\n")
    head_2 = commit(repo, "add unrelated")
    snap_2 = _capture(repo, tmp_path / "cap2", base_sha=base_sha, head_sha=head_2)
    assert snap_2.graph_complete is True
    read_calls: list[tuple[str, str]] = []
    orig_read = SourceResolver.read_captured
    def _spy_read(self: SourceResolver, side: str, path: str) -> CapturedFile:
        read_calls.append((side, path))
        return orig_read(self, side, path)
    monkeypatch.setattr(SourceResolver, "read_captured", _spy_read)
    prior = _prior_from_keys(keys_1, operator_sha256=_OP_A, status="host_cached_unchanged")
    result = _verify(prior, snap_2, profile_digest=_PROFILE_A, operator_sha256=_OP_A)
    assert result.reason is None
    assert (result.submitted, result.rejected, set(result.admitted)) == (3, 0, {"added.py", "caller.py", "service.py"})
    assert result.descriptor == {"prior_run_id": "run-prior-1", "submitted": 3, "admitted": 3, "rejected": 0}
    assert len(read_calls) == len(set(read_calls))
    assert read_calls.count(("new", "helper.py")) == 1
    service_target = next(t for t in snap_2.inputs.targets if t.target_id == "service.py")
    assert len(service_target.source_options) > MAX_REFS
    service_dec = result.admitted["service.py"]
    assert isinstance(service_dec, HostCachedUnchangedDecision)
    assert (service_dec.status, service_dec.prior_run_id, service_dec.target_diff_sha256,
            service_dec.neighborhood_sha256, service_dec.profile_digest, len(service_dec.evidence_refs)) == (
        "host_cached_unchanged", "run-prior-1", keys_1["service.py"].target_diff_sha256,
        keys_1["service.py"].neighborhood_sha256, _PROFILE_A, MAX_REFS)
def _assert_mid_invalidated(
    snap: _CapturedSnapshot, prior: PriorReviewDecisions, orig_mid: TargetCacheKey,
) -> set[str]:
    keys = _keys(snap)
    assert keys["mid.py"].target_diff_sha256 == orig_mid.target_diff_sha256
    assert keys["mid.py"].neighborhood_sha256 != orig_mid.neighborhood_sha256
    res = _verify(prior, snap)
    assert "mid.py" not in res.admitted
    assert "isolated.py" in res.admitted
    return set(res.admitted)
def test_changed_one_hop_imports_and_importers_invalidate_neighborhood(tmp_path: Path) -> None:
    repo = tmp_path / "repo"
    head_1 = seed_feature_branch(
        repo,
        base={"dep_unchanged.py": "U = 1\n", "dep_changed.py": "C = 1\n",
              "mid.py": "import dep_unchanged\nimport dep_changed\nM = dep_unchanged.U + dep_changed.C\n",
              "caller.py": "import mid\nR = mid.M\n", "isolated.py": "I = 1\n"},
        feature={"dep_changed.py": "C = 2\n",
                 "mid.py": "import dep_unchanged\nimport dep_changed\nM = dep_unchanged.U + dep_changed.C + 1\n",
                 "caller.py": "import mid\nR = mid.M + 1\n", "isolated.py": "I = 2\n"},
    )
    base_1 = git(repo, "rev-parse", "main")
    snap_1 = _capture(repo, tmp_path / "cap1", base_sha=base_1, head_sha=head_1)
    keys_1 = _keys(snap_1)
    prior_1 = _prior_from_keys(keys_1)
    git(repo, "checkout", "-b", "branch-dep-changed", head_1)
    write_and_stage(repo, "dep_changed.py", "C = 3\n")
    snap_dep_changed = _capture(repo, tmp_path / "cap_dep_c", base_sha=base_1, head_sha=commit(repo, "edit dep"))
    _assert_mid_invalidated(snap_dep_changed, prior_1, keys_1["mid.py"])
    git(repo, "checkout", "-b", "branch-importer", head_1)
    write_and_stage(repo, "caller.py", "import mid\nR = mid.M + 99\n")
    snap_imp = _capture(repo, tmp_path / "cap_imp", base_sha=base_1, head_sha=commit(repo, "edit caller"))
    admitted_imp = _assert_mid_invalidated(snap_imp, prior_1, keys_1["mid.py"])
    assert {"dep_changed.py", "isolated.py"} <= admitted_imp
    git(repo, "checkout", "main")
    write_and_stage(repo, "dep_unchanged.py", "U = 999\n")
    base_2 = commit(repo, "main updates dep_unchanged")
    git(repo, "checkout", "-b", "branch-rebased", head_1)
    git(repo, "rebase", "main")
    snap_rebased = _capture(repo, tmp_path / "cap_rebased", base_sha=base_2, head_sha=git(repo, "rev-parse", "HEAD"))
    assert "dep_unchanged.py" not in snap_rebased.inputs.diffs
    _assert_mid_invalidated(snap_rebased, prior_1, keys_1["mid.py"])
def test_base_branch_rebase_outside_diff_and_mode_change_fail_closed(tmp_path: Path) -> None:
    pad = "".join(f"LINE_{i} = {i}\n" for i in range(15))
    repo = tmp_path / "repo"
    head_1 = seed_feature_branch(
        repo,
        base={"app.py": f"HEADER = 1\n{pad}TAIL = 1\n", "script.py": "RUN = 1\n"},
        feature={"app.py": f"HEADER = 1\n{pad}TAIL = 2\n", "script.py": "RUN = 2\n"},
    )
    base_1 = git(repo, "rev-parse", "main")
    snap_1 = _capture(repo, tmp_path / "cap1", base_sha=base_1, head_sha=head_1)
    keys_1 = _keys(snap_1)
    git(repo, "checkout", "main")
    write_and_stage(repo, "app.py", f"HEADER = 999\n{pad}TAIL = 1\n")
    base_2 = commit(repo, "main updates header")
    git(repo, "checkout", "feature")
    git(repo, "rebase", "main")
    git(repo, "update-index", "--chmod=+x", "script.py")
    (repo / "script.py").chmod(0o755)
    head_2 = commit(repo, "chmod script")
    snap_2 = _capture(repo, tmp_path / "cap2", base_sha=base_2, head_sha=head_2)
    keys_2 = _keys(snap_2)
    assert keys_2["app.py"].neighborhood_sha256 != keys_1["app.py"].neighborhood_sha256
    assert keys_2["script.py"].neighborhood_sha256 != keys_1["script.py"].neighborhood_sha256
    result = _verify(_prior_from_keys(keys_1), snap_2)
    assert (result.admitted, result.submitted, result.rejected) == ({}, 2, 2)
def test_global_fail_closed_gates(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    repo = tmp_path / "repo"
    head = seed_feature_branch(repo, base={"a.py": "X = 1\n"}, feature={"a.py": "X = 2\n"})
    snap = _capture(repo, tmp_path / "cap", base_sha=git(repo, "rev-parse", "main"), head_sha=head)
    assert build_import_graph([], snap.captured.root) == ({}, True)
    monkeypatch.setattr(tree_sitter_index, "build_import_graph_with_status",
                        lambda _files, _root: (_ for _ in ()).throw(RuntimeError("boom")))
    assert build_import_graph(["a.py"], snap.captured.root) == ({}, False)
    monkeypatch.undo()
    keys = _keys(snap, graph_complete=True)
    assert _keys(snap, graph_complete=False) == {}
    prior_none = _prior_from_keys(keys, operator_sha256=None)
    prior_op_a = _prior_from_keys(keys, operator_sha256=_OP_A)
    rules_a, rules_b = "5" * 64, "6" * 64
    prior_rules_a = prior_none.model_copy(update={"repository_rules_sha256": rules_a})
    cases = [(prior_none, False, _PROFILE_A, None, None, "graph_incomplete"),
        (prior_none, True, _PROFILE_B, None, None, "profile_digest_mismatch"),
        (prior_none, True, _PROFILE_A, _OP_A, None, "operator_instructions_mismatch"),
        (prior_op_a, True, _PROFILE_A, None, None, "operator_instructions_mismatch"),
        (prior_op_a, True, _PROFILE_A, _OP_B, None, "operator_instructions_mismatch"),
        (prior_none, True, _PROFILE_A, None, rules_a, "repository_rules_mismatch"),
        (prior_rules_a, True, _PROFILE_A, None, None, "repository_rules_mismatch"),
        (prior_rules_a, True, _PROFILE_A, None, rules_b, "repository_rules_mismatch"),]
    for prior, complete, digest, op_sha, rules_sha, reason in cases:
        res = _verify(prior, snap, graph_complete=complete, profile_digest=digest, operator_sha256=op_sha,
                      repository_rules_sha256=rules_sha)
        assert (res.admitted, res.submitted, res.rejected, res.reason) == ({}, 1, 1, reason)
        assert res.descriptor == {"prior_run_id": prior.prior_run_id, "submitted": 1, "admitted": 0, "rejected": 1,
                                  "reason": reason}
    matched_rules = _verify(prior_rules_a, snap, graph_complete=True, repository_rules_sha256=rules_a)
    assert (set(matched_rules.admitted), matched_rules.rejected, matched_rules.reason) == ({"a.py"}, 0, None)
    empty = _verify(PriorReviewDecisions(prior_run_id="run-empty", profile_digest=_PROFILE_A), snap)
    assert (empty.admitted, empty.submitted, empty.rejected, empty.reason) == ({}, 0, 0, None)
def test_open_claims_block_target_file_and_one_hop_neighbors(tmp_path: Path, monkeypatch: pytest.MonkeyPatch,) -> None:
    monkeypatch.setattr(review_stage_inputs, "TARGET_MAX_BYTES", 200)
    middle = "".join(f"MID_{i} = {i}\n" for i in range(20))
    repo = tmp_path / "repo"
    head = seed_feature_branch(
        repo, base={"dep.py": "D = 1\n", "mid.py": "import dep\nM = dep.D\n", "caller.py": "import mid\nC = mid.M\n",
                    "other.py": "O = 1\n", "split.py": f"TOP = 1\n{middle}BOT = 1\n",
                    "split_caller.py": "import split\nS = split.TOP\n"},
        feature={"mid.py": "import dep\nM = dep.D + 1\n", "caller.py": "import mid\nC = mid.M + 1\n",
                 "other.py": "O = 2\n", "split.py": f"TOP = 2\n{middle}BOT = 2\n",
                 "split_caller.py": "import split\nS = split.TOP + 1\n"})
    base_sha = git(repo, "rev-parse", "main")
    snap = _capture(repo, tmp_path / "cap", base_sha=base_sha, head_sha=head)
    keys = _keys(snap)
    split_ids = sorted(tid for tid, key in keys.items() if key.file == "split.py")
    assert (len(split_ids) == 2, all(tid.startswith("part:") for tid in split_ids),
            {"mid.py", "caller.py", "other.py", "split_caller.py"} <= set(keys)) == (True, True, True)
    def _admitted(target_snap: _CapturedSnapshot = snap, *, open_files: frozenset[str] = frozenset(),
                  open_targets: frozenset[str] = frozenset()) -> set[str]:
        prior = _prior_from_keys(keys, open_claim_files=open_files, open_claim_targets=open_targets)
        return set(_verify(prior, target_snap).admitted)
    admitted_hunk = _admitted(open_targets=frozenset({split_ids[0]}))
    assert (not ({split_ids[0], "split_caller.py"} & admitted_hunk),
            {split_ids[1], "mid.py", "caller.py", "other.py"} <= admitted_hunk) == (True, True)
    for admitted_mid in (_admitted(open_files=frozenset({"mid.py"})), _admitted(open_targets=frozenset({"mid.py"}))):
        assert (not ({"mid.py", "caller.py"} & admitted_mid),
                {"other.py", "split_caller.py"} <= admitted_mid) == (True, True)
    for admitted_dep in (_admitted(open_files=frozenset({"dep.py"})), _admitted(open_targets=frozenset({"dep.py"}))):
        assert ("mid.py" in admitted_dep, {"caller.py", "other.py", "split_caller.py"} <= admitted_dep) == (False, True)
    admitted_imp = _admitted(open_files=frozenset({"caller.py"}))
    assert (bool(not ({"caller.py", "mid.py"} & admitted_imp)), bool("other.py" in admitted_imp)) == (True, True)
    write_and_stage(repo, "aaa_split.py", f"TOP = 2\n{middle}BOT = 2\n")
    snap_shifted = _capture(repo, tmp_path / "cap_shifted", base_sha=base_sha, head_sha=commit(repo, "add aaa_split"))
    shifted_split_ids = sorted(t.target_id for t in snap_shifted.inputs.targets if t.file == "split.py")
    assert shifted_split_ids != split_ids
    admitted_shifted = _admitted(target_snap=snap_shifted, open_targets=frozenset({split_ids[0]}))
    assert (not ({*shifted_split_ids, "split_caller.py"} & admitted_shifted),
            {"mid.py", "caller.py", "other.py"} <= admitted_shifted) == (True, True)
    without_split_part = {tid: key for tid, key in keys.items() if tid != split_ids[0]}
    unresolved = _verify(_prior_from_keys(without_split_part, open_claim_targets=frozenset({split_ids[0]})),
                         snap_shifted)
    assert (unresolved.admitted, unresolved.reason) == ({}, "unresolved_open_claim_target")
def _decision(target_id: str, file: str, key: TargetCacheKey | None = None, status: _Status = "reviewed",
              **overrides: str) -> PriorTargetDecision:
    return PriorTargetDecision(
        target_id=target_id, file=file, target_diff_sha256=key.target_diff_sha256 if key else "0" * 64,
        neighborhood_sha256=key.neighborhood_sha256 if key else "1" * 64, status=status, **overrides)
def test_hard_denied_paths_fail_closed_even_with_exact_hashes(tmp_path: Path) -> None:
    repo = tmp_path / "repo"
    head = seed_feature_branch(
        repo,
        base={"auth/login.py": "TOKEN = 1\n", "auth.py": "KEY = 1\n", "plain.py": "VAL = 1\n"},
        feature={"auth/login.py": "TOKEN = 2\n", "auth.py": "KEY = 2\n", "plain.py": "VAL = 2\n"},
    )
    base_sha = git(repo, "rev-parse", "main")
    snap = _capture(repo, tmp_path / "cap", base_sha=base_sha, head_sha=head)
    keys = _keys(snap)
    assert set(keys) == {"auth.py", "auth/login.py", "plain.py"}
    result = _verify(_prior_from_keys(keys), snap)
    assert (result.reason, result.submitted, result.rejected, set(result.admitted)) == (None, 3, 2, {"plain.py"})
def test_binary_already_decided_duplicate_and_mismatched_file_fail_closed(tmp_path: Path) -> None:
    repo = tmp_path / "repo"
    base: dict[str, str | bytes] = {"logo.bin": b"\x00\x01\x02\xff", "fmt.py": "A = 1\n", "dup.py": "B = 1\n",
                                   "mismatch.py": "C = 1\n", "ok.py": "D = 1\n"}
    feature: dict[str, str | bytes] = {"logo.bin": b"\x00\x01\x03\xff", "fmt.py": "A =   1\n", "dup.py": "B = 2\n",
                                       "mismatch.py": "C = 2\n", "ok.py": "D = 2\n"}
    head_sha = seed_feature_branch(repo, base=base, feature=feature)
    snap = _capture(repo, tmp_path / "cap", base_sha=git(repo, "rev-parse", "main"), head_sha=head_sha)
    keys = _keys(snap, graph_complete=True)
    assert set(keys) == {"dup.py", "fmt.py", "mismatch.py", "ok.py"}
    dup_entry = _decision("dup.py", "dup.py", keys["dup.py"])
    prior = PriorReviewDecisions(prior_run_id="run-mixed", profile_digest=_PROFILE_A,
        targets=(_decision("logo.bin", "logo.bin"), _decision("fmt.py", "fmt.py", keys["fmt.py"],
                                                              status="host_non_behavioral"), dup_entry, dup_entry,
                 dup_entry, _decision("mismatch.py", "other.py", keys["mismatch.py"]),
                 _decision("ok.py", "ok.py", keys["ok.py"])))
    result = _verify(prior, snap, graph_complete=True, already_decided={"fmt.py"})
    for bad_status in ("system1_skipped", "host_non_behavioral", "host_binary"):
        bad_res = _verify(_prior_from_keys({"ok.py": keys["ok.py"]}, status=bad_status), snap, graph_complete=True)
        assert (bad_res.admitted, bad_res.rejected) == ({}, 1), bad_status
    assert (result.reason, result.submitted, result.rejected, set(result.admitted)) == (None, 7, 6, {"ok.py"})
def test_storage_errors_oversized_blobs_symlinks_and_unfrozen_worktrees_fail_closed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,) -> None:
    repo = tmp_path / "repo"
    init_repo(repo)
    write_and_stage(repo, {"dep.py": "D = 1\n", "good.py": "G = 1\n", "uses_dep.py": "import dep\nU = dep.D\n",
                           "caller.py": "import good\nC = good.G\n"})
    (repo / "link.py").symlink_to("good.py")
    git(repo, "add", "link.py")
    base_sha = commit(repo, "base")
    git(repo, "checkout", "-b", "feature")
    (repo / "link.py").unlink()
    write_and_stage(repo, {"good.py": "G = 2\n", "uses_dep.py": "import dep\nU = dep.D + 1\n",
                           "caller.py": "import good\nC = good.G + 1\n", "link.py": "L = 1\n"})
    head = commit(repo, "feature")
    snap = _capture(repo, tmp_path / "cap", base_sha=base_sha, head_sha=head)
    keys = _keys(snap, graph_complete=True)
    assert set(keys) == {"caller.py", "good.py", "link.py", "uses_dep.py"}
    diff_path = tmp_path / "uncaptured.patch"
    diff_path.write_text(snap.captured.diff, encoding="utf-8")
    uncaptured = StageInputs.capture(diff_path, ["good.py"], None)
    diff_key = snap.subject.diff_key
    local_subj = analyzed_subject("local", head, base_sha, diff_key, source_id="f" * 64)
    wt_subj = analyzed_subject("worktree", head, base_sha, diff_key)
    assert (compute_target_cache_keys(uncaptured, {}, graph_complete=True, root=repo, subject=local_subj),
            compute_target_cache_keys(uncaptured, {}, graph_complete=True, root=repo, subject=wt_subj),
            set(compute_target_cache_keys(uncaptured, {}, graph_complete=True, root=repo, subject=wt_subj,
                                          worktree_snapshot=head))) == ({}, {}, {"good.py"})
    orig_read = SourceResolver.read_captured
    def _faulty_read(self: SourceResolver, side: str, path: str) -> CapturedFile:
        if side == "new" and path == "dep.py":
            return TooLargeSource(oid="0" * 40, size=99_999_999)
        if side == "new" and path == "link.py":
            return TooLargeSource(oid="1" * 40, size=99_999_999)
        if side == "new" and path == "caller.py":
            raise GitError("simulated read error")
        return orig_read(self, side, path)
    monkeypatch.setattr(SourceResolver, "read_captured", _faulty_read)
    faulty_res = _verify(_prior_from_keys(keys), snap, graph_complete=True)
    assert (bool(faulty_res.admitted == {}), bool(faulty_res.rejected == 4)) == (True, True)
    _assert_edge_files_fail_closed(tmp_path)
def _assert_edge_files_fail_closed(tmp_path: Path) -> None:
    edge_repo = tmp_path / "edge_repo"
    init_repo(edge_repo)
    write_and_stage(edge_repo, cast("dict[str, str | bytes]", {
        "auth/login.py": "TOKEN = 1\n", "real_dep.py": "V = 1\n", "latin.py": b"# old\nimport real_dep\nX = 1\n",
        "broken.py": "import real_dep\nY = 1\n", "uses_link.py": "import sym_dep\nZ = 1\n"}))
    (edge_repo / "sym_dep.py").symlink_to("real_dep.py")
    git(edge_repo, "add", "sym_dep.py")
    edge_base = commit(edge_repo, "base")
    git(edge_repo, "checkout", "-b", "feat")
    git(edge_repo, "mv", "auth/login.py", "plain.py")
    write_and_stage(edge_repo, cast("dict[str, str | bytes]", {
        "latin.py": b"# caf\xe9\nimport real_dep\nX = 2\n", "broken.py": "x = (\nimport real_dep\n)\n",
        "uses_link.py": "import sym_dep\nZ = 2\n"}))
    edge_head = commit(edge_repo, "feat")
    edge_snap = _capture(edge_repo, tmp_path / "edge_cap", base_sha=edge_base, head_sha=edge_head)
    edge_keys = _keys(edge_snap, graph_complete=True)
    assert set(edge_keys) == {"plain.py"}
    edge_res = _verify(_prior_from_keys(edge_keys), edge_snap, graph_complete=True)
    assert (edge_res.admitted, edge_res.rejected) == ({}, 1)
def test_validate_prior_decisions() -> None:
    valid = PriorReviewDecisions(prior_run_id="run 1~", profile_digest=_PROFILE_A)
    valid_nbsp = PriorReviewDecisions(prior_run_id="\xa0run", profile_digest=_PROFILE_A)
    assert (validate_prior_decisions(None), validate_prior_decisions(valid), validate_prior_decisions(valid_nbsp)) == (
        None, valid, valid_nbsp)
    for bad_obj in ({"prior_run_id": "run-1", "profile_digest": _PROFILE_A}, "run-1", 42):
        with pytest.raises(ValueError, match="prior_decisions must be a validated PriorReviewDecisions"):
            validate_prior_decisions(bad_obj)
    for bad_run_id in ("   ", "\t", "run\n1", "run\r1", "run\x001", "run\x1f1", "run\x7f1", "run\x801", "run\x9f1",
                       "run\u20281", "run\u202e1"):
        with pytest.raises(ValueError, match="prior_run_id"):
            validate_prior_decisions(PriorReviewDecisions(prior_run_id=bad_run_id, profile_digest=_PROFILE_A))
