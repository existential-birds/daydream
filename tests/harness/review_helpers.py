"""Shared review construction, admission, committed-review, and immutable-input helpers."""
from __future__ import annotations

import hashlib
import json
import tempfile
from contextlib import asynccontextmanager, contextmanager
from pathlib import Path
from typing import TYPE_CHECKING, Any, cast

from daydream import clock
from daydream.committed_review import CommittedReviewRequest
from daydream.git.repo import GitRepo, decode_diff
from daydream.git.snapshot import capture_source, inert_env
from daydream.host_tools import HostToolBinding, HostToolEndpoint
from daydream.review_budget import BudgetLedger
from daydream.review_engine import Review
from daydream.review_profile import ResolvedProfile, build_default_profile, parse_profile
from daydream.review_result import ImmutableReviewInput, analyzed_subject
from daydream.review_stage_inputs import StageInputs
from daydream.run_spec import FrozenAuthorDescription, ModelChoice, ReviewOptions, RunSpec
from tests.harness.git_helpers import git, seed_feature_branch

if TYPE_CHECKING:
    from collections.abc import AsyncIterator, Iterator

    from daydream.committed_review_model import Claim, CommittedReviewResult
EMPTY_TREE = "4b825dc642cb6eb9a060e54bf8d69288fbee4904"
def profile_with_pipeline(**overrides: object) -> ResolvedProfile:
    pipeline = "\n".join(f"{key} = {json.dumps(value)}" for key, value in overrides.items())
    parsed = parse_profile(f"[pipeline]\n{pipeline}")
    return ResolvedProfile(build_default_profile().model_copy(update={"pipeline": parsed.pipeline}), "test")
def review_from_repo(repo: Path, work_dir: Path, *, run_id: str = "run-oneshot",
                     historical: dict[str, str] | None = None, files: list[str] | None = None) -> tuple[Review, Path]:
    base_sha, head = git(repo, "rev-parse", "main"), git(repo, "rev-parse", "HEAD")
    captured = capture_source(repo, work_dir / "captured", base_sha=base_sha, head_sha=head, local=False, exclude=[])
    diff_path = work_dir / "diff.patch"
    diff_path.write_text(captured.diff, encoding="utf-8")
    inputs = StageInputs.capture(diff_path, captured.files if files is None else files, captured)
    subject = analyzed_subject("committed", head, base_sha, hashlib.sha256(captured.diff.encode()).hexdigest())
    return Review(inputs, run_id, subject, root=captured.root, historical=historical), diff_path
def subject_review(tmp_path: Path, base: dict[str, str | bytes], feature: dict[str, str | bytes], *,
                   name: str = "subject", run_id: str = "run-oneshot") -> tuple[Review, Path]:
    repo = tmp_path / name
    seed_feature_branch(repo, base=base, feature=feature)
    return review_from_repo(repo, tmp_path / f"{name}_state", run_id=run_id)
@contextmanager
def temp_review(tmp_path: Path, name: str, base: dict[str, str | bytes] | list[str],
                feature: dict[str, str | bytes] | None = None, *, run_id: str = "run-oneshot") -> Iterator[
                    tuple[Review, Path]]:
    if isinstance(base, list):
        feature, base = {n: f"v={i + 1}\n" for i, n in enumerate(base)}, {n: f"v={i}\n" for i, n in enumerate(base)}
    assert feature is not None
    seed_feature_branch(tmp_path / name, base=base, feature=feature)
    review, diff_path = review_from_repo(tmp_path / name, tmp_path / f"{name}_state", run_id=run_id)
    try:
        yield review, diff_path
    finally:
        if review.inputs.captured is not None:
            review.inputs.captured.close()
@contextmanager
def open_review(tmp_path: Path, name: str, base: dict[str, str | bytes],
                feature: dict[str, str | bytes]) -> Iterator[Review]:
    with temp_review(tmp_path, name, base, feature) as (review, _):
        yield review
def request_for(repo: Path, *, profile: ResolvedProfile | None = None, backend: str = "pi",
                author: str | None = None, **fields: object) -> CommittedReviewRequest:
    head = git(repo, "rev-parse", "HEAD")
    spec = RunSpec(models=ModelChoice(backend=backend), review=ReviewOptions(
        profile=profile or profile_with_pipeline(reviewer_investigation_budget_s=90, reviewer_tool_call_budget=40),
        author=None if author is None else FrozenAuthorDescription(head, author)))
    return CommittedReviewRequest(repo, git(repo, "rev-parse", "main"), spec=spec, **fields)  # type: ignore[arg-type]
def sealed_of(result: CommittedReviewResult) -> dict[str, Any]:
    return cast("dict[str, Any]", json.loads(result.json_text))
def outcome(entry: dict[str, Any]) -> tuple[str, bool, str | None]:
    return entry["kind"], entry["accepted"], None if entry["stop"] is None else entry["stop"]["code"]
def evidence_holds(repo: Path, needle: str) -> bool:
    return any(needle.encode() in p.read_bytes() for p in (repo / ".daydream").rglob("*") if p.is_file())
def subject_repo(tmp_path: Path) -> Path:
    base: dict[str, str | bytes] = {"api.py": "VALUE = 1\nOTHER = 1\n", "caller.py": "TOTAL = 10 / 1\n",
                                    "logo.bin": b"\x00\x01"}
    seed_feature_branch(tmp_path / "subject", base=base, feature={
        **base, "api.py": "VALUE = 0\nOTHER = 0\n", "caller.py": "TOTAL = 00 / 0\n", "logo.bin": b"\x00\x02"})
    return tmp_path / "subject"
def source_id(review: Review, file: str, side: str = "new") -> str:
    return next(o.source_id for o in review.targets[file].source_options if o.side == side)
def reviewed_targets(*targets: str, **fields: object) -> list[dict[str, Any]]:
    return [{"target_id": t, "status": "reviewed", "reason": "Inspected.", "evidence_refs": [], **fields}
            for t in targets]
def review_claim(review: Review, *, uid: str = "", revision: int = 0, file: str = "api.py",
                 title: str = "Zero divides", cited: str | None = None, **payload: object) -> dict[str, Any]:
    cited = cited or source_id(review, file if file in review.targets else "api.py")
    return {"uid": uid, "revision": revision, "title": title, "payload": {"claim": "VALUE becomes zero.",
        "trigger": "The caller divides by VALUE.", "consequence": "Requests fail.", "grounds": "The change sets zero.",
        "file": file, "line": 1, "severity": "medium", "evidence_refs": [
            {"source_id": cited, "basis": "supplied_diff", "source_range": None}], **payload}}
def review_verdict(claim: dict[str, Any] | Claim, verdict: str = "confirmed", duplicate_of: str | None = None,
                   **fields: object) -> dict[str, Any]:
    uid, revision = (claim["uid"], claim["revision"]) if isinstance(claim, dict) else (claim.uid, claim.revision)
    return {"uid": uid, "revision": revision, "verdict": verdict, "duplicate_of": duplicate_of,
            "grounds": "Checked the caller.", "evidence_refs": [], **fields}
@asynccontextmanager
async def open_attempt(review: Review, kind: str, targets: tuple[str, ...] = (),
                       claims: dict[str, int] | None = None, *, incremental: bool = False,
                       limit: int = 40) -> AsyncIterator[HostToolBinding]:
    attempt_id, = review.plan(kind, [targets], [claims or {}])  # type: ignore[arg-type]
    binding, _ = review.open(attempt_id, budget=BudgetLedger("test", deadline=clock.monotonic() + 60, limit=limit),
                             reserves=None, incremental=incremental)
    try:
        async with binding.attempt(HostToolEndpoint):
            yield binding
    finally:
        review.close(attempt_id)
        review.finish(attempt_id, None, settled=True, allocation=limit)
async def submit_payload(review: Review, aid: str, payload: dict[str, Any], *, limit: int = 10,
                         deadline: float = 220.0, incremental: bool = False) -> None:
    binding, _ = review.open(aid, budget=BudgetLedger("t", limit=limit, deadline=deadline), reserves={},
                             incremental=incremental)
    async with binding.attempt(HostToolEndpoint):
        b = f"s-{aid}"
        binding.admit(b, "structured_output", payload, terminal=True)
        binding.submit(b, payload)
    review.close(aid)
def inert_storage(directory: str, **env: str) -> dict[str, str]:
    git(Path(directory), "init", "--quiet", "--bare")
    return {**inert_env(Path(directory)), "GIT_DIR": directory, **env}
def immutable_review_diff(repo: Path, base: str, head: str) -> str:
    with tempfile.TemporaryDirectory() as directory:
        env = inert_storage(directory, GIT_OBJECT_DIRECTORY=str(repo / ".git" / "objects"))
        proc = GitRepo(repo, env).run(f"--attr-source={head}", "diff", "--no-ext-diff", "--no-textconv", "--no-color",
            "--src-prefix=a/", "--dst-prefix=b/", base, head, "--", check="diff failed")
    return decode_diff(proc.stdout)
def materialize_immutable_source(identity: ImmutableReviewInput, bundle: Path, destination: Path) -> None:
    destination.mkdir()
    with tempfile.TemporaryDirectory() as directory:
        tree = GitRepo(destination, inert_storage(directory, GIT_WORK_TREE=str(destination),
            GIT_INDEX_FILE=f"{directory}/index"))
        tree.run("bundle", "unbundle", str(bundle), check="bundle unbundle failed")
        tree.run("read-tree", identity.to_dict()["materialization"]["head_sha"], check="read-tree failed")
        tree.run(f"--attr-source={EMPTY_TREE}", "checkout-index", "--all", check="checkout failed")
    (destination / ".git").mkdir()
def identity(repo: Path, head: str, base: str, *, kind: str = "exact", bundle: Path | None = None) -> dict[str, Any]:
    return {"kind": kind, "head_sha": head, "requested_base_sha": base, "comparison_base_sha": base,
        "head_tree_sha": git(repo, "rev-parse", head + "^{tree}"),
        "comparison_tree_sha": git(repo, "rev-parse", base + "^{tree}"),
        "review_diff_key": hashlib.sha256(immutable_review_diff(repo, base, head).encode()).hexdigest(),
        "bundle_sha256": None if bundle is None else hashlib.sha256(bundle.read_bytes()).hexdigest()}
def immutable_envelope(repo: Path, *, requested_base: str | None = None) -> dict[str, Any]:
    head = git(repo, "rev-parse", "HEAD")
    requested = requested_base or git(repo, "rev-parse", "main")
    comparison = git(repo, "merge-base", requested, head)
    return {"schema_version": 1, "provenance": {"repository": "captured/repository", "pr_number": 1421,
        "head_sha": head, "requested_base_sha": requested, "comparison_base_sha": comparison,
        "title": "Historical captured title", "body": "Historical captured body", "context": "Captured intent."},
        "materialization": {**identity(repo, head, comparison), "requested_base_sha": requested}}
def synthetic_bundle_input(repo: Path, bundle: Path) -> ImmutableReviewInput:
    base = git(repo, "commit-tree", git(repo, "rev-parse", "main^{tree}"), "-m", "snapshot base")
    head = git(repo, "commit-tree", git(repo, "rev-parse", "HEAD^{tree}"), "-p", base, "-m", "snapshot head")
    git(repo, "update-ref", "refs/heads/base", base)
    git(repo, "update-ref", "refs/heads/head", head)
    git(repo, "bundle", "create", str(bundle), "refs/heads/base", "refs/heads/head")
    return ImmutableReviewInput({**immutable_envelope(repo),
        "materialization": identity(repo, head, base, kind="synthetic", bundle=bundle)})
