"""Harvest immutable bronze signals into bitemporal outcome-label annotations.

One ``_HarvestPass`` holds a run's pinned records, store identity index, GitHub
client and response cache; build_annotation reduces a validated row and frozen
evidence without I/O. Qualifying decisive reply time pins PR outcomes, falling
back to merge time; local outcomes have no valid-time pin.

Each pass reads selected frozen run records. The record store deduplicates
unchanged evidence and policy; changed evidence appends immutable observations.
Dry-run suppresses all writes. A disposable response cache can skip completed
rows; exhausted rate limits abort without losing already persisted evidence.
PR/base enrichment is append-only and leaves captured records sealed.
Exact reply text is retained separately from semantic evidence and its digest.
"""

from __future__ import annotations

import contextlib
import hashlib
import json
import os
import time
from dataclasses import asdict, dataclass, field, replace
from datetime import UTC, datetime
from functools import cached_property
from typing import TYPE_CHECKING, Any

import anyio

from daydream.git.models import GitError, GitHubHTTPError, RateLimitError, RepoProvenance
from daydream.git.repo import GitRepo, clone
from daydream.json_utils import canonical_json
from daydream.redaction import redact_text as _redact_text
from daydream.ui import create_console, print_warning
from daydream_research.observation import reply_evidence_digest, semantic_evidence_digest
from daydream_research.store import LocalRecordStore, SnapshotRecords, record_name
from daydream_research.training import models
from daydream_research.training.backfill_cache import BackfillCache
from daydream_research.training.harvest_types import HarvestRow, PrLink
from daydream_research.training.labeler_signals import (
    CommentResolutionSignal,
    FixAppliedSignal,
    LocalCommitAppliedSignal,
    PerFindingResolution,
    PRMergeSignal,
    comment_resolution_signal,
    fix_applied_signal,
    index_pr_review_comments,
    local_commit_applied_signal,
    per_finding_resolution_signal,
    pr_link_signal,
    pr_merge_signal,
    reviewer_logins_signal,
)
from daydream_research.training.models import record_evidence_digest
from daydream_research.training.record_evidence import section_value, validate_output_path
from daydream_research.training.rubric import LocalBranchRubric, PrReviewRubric, Rubric, derive_outcome_label

if TYPE_CHECKING:
    from collections.abc import Mapping
    from pathlib import Path

    from rich.console import Console

    from daydream.git.github import GitHubClient


# Bounded rate-limit backoff for GitHub reads (honors parsed Retry-After, capped
# at _MAX_BACKOFF_SEC, falling back to _DEFAULT_BACKOFF_SEC when absent).
_DEFAULT_BACKOFF_SEC = 30.0
_MAX_BACKOFF_SEC = 120.0
_MAX_RATE_LIMIT_RETRIES = 5


def _github_with_retry(client: GitHubClient, endpoint: str, *, paginate: bool = False) -> object:
    """Read one GitHub endpoint with bounded rate-limit backoff.

    Honor Retry-After, including zero; use the default only when absent and cap
    delays at _MAX_BACKOFF_SEC. Exhaustion propagates for resumable abort."""
    for attempt in range(_MAX_RATE_LIMIT_RETRIES):
        try:
            return client.paginate(endpoint) if paginate else client.get(endpoint)
        except RateLimitError as exc:
            if attempt == _MAX_RATE_LIMIT_RETRIES - 1:
                raise
            retry_after = exc.retry_after if exc.retry_after is not None else _DEFAULT_BACKOFF_SEC
            backoff = min(retry_after, _MAX_BACKOFF_SEC)
            print_warning(
                create_console(),
                f"harvest: GitHub rate limit hit; retrying in {backoff:.0f}s "
                f"(attempt {attempt + 1}/{_MAX_RATE_LIMIT_RETRIES - 1})",
            )
            time.sleep(backoff)
    # Unreachable: the loop either returns or raises on the final attempt.
    raise RuntimeError("rate-limit retry loop exited without returning")  # pragma: no cover


def _now_iso() -> str:
    """Observation wall clock; the ``+00:00`` microsecond format is part of persisted bytes."""
    return datetime.now(UTC).isoformat()


# Git reads for the applied-change signals; an unanswerable query is empty.


def _diff_names(repo: Path, base: str, head: str) -> list[str]:
    try:
        return GitRepo(repo).changed_paths(f"{base}..{head}")
    except GitError:
        return []


def _file_at(repo: Path, path: str, sha: str) -> str:
    try:
        return GitRepo(repo).show(sha, path).decode("utf-8", errors="replace")
    except GitError:
        return ""


# HTTP statuses meaning the PR/commit is genuinely absent (fork/deleted PR 404,
# unpushed-SHA 422) so a row may degrade to its local posterior; every other gh
# failure, including rate limits, is transient and must propagate so resume
# retries, not mislabel (#166).
_BENIGN_PR_ABSENCE_STATUSES = (404, 422)


def _is_benign_pr_absence(exc: GitError) -> bool:
    """Recognize HTTP 404/422 as absent; unknown statuses propagate as transient failures."""
    return isinstance(exc, GitHubHTTPError) and exc.status in _BENIGN_PR_ABSENCE_STATUSES


@dataclass(frozen=True)
class HarvestConfig:
    """Settings for one frozen-record harvest pass.

    Dry-run acquires fresh evidence without mutating records or clones,
    caches, or completion markers. cache_dir enables response caching/resume;
    repo_clone_root defaults to its repos/ child, or None without a cache.
    session_filter is a session-id prefix; gh_request_spacing_sec separates rows."""

    store_dir: Path
    snapshot_id: str
    dry_run: bool = False
    cache_dir: Path | None = None
    repo_clone_root: Path | None = None
    session_filter: str | None = None
    gh_request_spacing_sec: float = 0.8

    def __post_init__(self) -> None:
        for output in (self.cache_dir, self.repo_clone_root):
            if output is not None:
                validate_output_path(self.store_dir, output)


@dataclass
class _HarvestPass:
    """One pass's pinned records, GitHub reads and incremental store identity index.

    ``published`` lists observation shard names once at pass start and grows with
    each append, so idempotent retries never re-read the store."""

    config: HarvestConfig
    client: GitHubClient
    store: LocalRecordStore
    records: SnapshotRecords
    published: set[str]
    cache: BackfillCache | None = None
    fetched_repos: set[Path] = field(default_factory=set)

    @cached_property
    def runs(self) -> dict[str, dict[str, Any]]:
        return {run["run_id"]: run for run in self.records.runs}

    @classmethod
    def open(cls, config: HarvestConfig, client: GitHubClient) -> _HarvestPass:
        store = LocalRecordStore(config.store_dir)
        records = store.read_snapshot(config.snapshot_id)
        harvest = cls(config, client, store, records, set(store.record_index()["observations"]))
        if config.cache_dir is not None and not config.dry_run:
            harvest.cache = BackfillCache(cache_dir=config.cache_dir, inner=harvest._uncached_github)
        return harvest

    def _uncached_github(self, repo: str, endpoint: str, **kwargs: bool) -> object:  # noqa: ARG002 - cache key only
        return _github_with_retry(self.client, endpoint, **kwargs)

    def github(self, repo: str, endpoint: str, **kwargs: bool) -> object:
        """Read through this pass's response cache, if any; kwargs (``paginate``) join the cache key."""
        return (self.cache or self._uncached_github)(repo, endpoint, **kwargs)

    def append(
        self,
        run_id: str,
        payload: dict[str, Any],
        semantic_evidence: object,
        *,
        valid_at: str | None = None,
        judgment: tuple[str, str, list[dict[str, Any]]] | None = None,
    ) -> bool:
        """Append one content-addressed harvest observation unless its identity already exists.

        ``judgment`` is a finding's (item_uid, reply-evidence digest, reply captures);
        other observations digest their canonical semantic evidence."""
        captures: dict[str, Any] = {}
        if judgment is None:
            item_uid, digest, scheme = None, semantic_evidence_digest(semantic_evidence), "canonical-json-v1"
        else:
            item_uid, digest, reply_captures = judgment
            scheme, captures = "reply-evidence-v1", {"reply_captures": reply_captures}
        policy = models.LABELER_POLICY_VERSION
        identity = hashlib.sha256(
            canonical_json(
                {
                    "run_id": run_id,
                    "item_uid": item_uid,
                    "payload": payload,
                    "evidence_digest": digest,
                    "policy": policy,
                    **captures,
                }
            ).encode()
        ).hexdigest()
        # Preserve the original observation timestamps on idempotent retries.
        if record_name(identity) in self.published:
            return False
        now = _now_iso()
        committed = self.store.append_observation(
            {
                "schema_version": "daydream.observation.v4",
                "observation_id": identity,
                "run_id": run_id,
                "item_uid": item_uid,
                "valid_at": valid_at or now,
                "observed_at": now,
                "source": "harvest",
                "author": policy,
                "role": "automatic",
                "policy_version": policy,
                "rubric_version": models.RUBRIC_SCHEMA_VERSION,
                "classifier_version": models.REPLY_CLASSIFIER_VERSION,
                "evidence_digest": digest,
                "evidence_digest_scheme": scheme,
                "semantic_evidence": semantic_evidence,
                "payload": payload,
                **captures,
            }
        ).committed
        self.published.add(record_name(identity))
        return committed

    def append_enrichment(self, run_id: str, kind: str, value: dict[str, Any]) -> None:
        self.append(
            run_id,
            {"type": "enrichment", "kind": kind, "evidence": {"status": "available", "value": value, "reason": None}},
            value,
        )


def _latest_enrichment(records: SnapshotRecords) -> dict[str, dict[str, dict[str, Any]]]:
    """Fold eligible available PR/base enrichment per run; the latest observation wins."""
    latest: dict[str, dict[str, dict[str, Any]]] = {}
    for observation in sorted(
        records.eligible_observations,
        key=lambda o: (datetime.fromisoformat(o["observed_at"]), o["observation_id"]),
    ):
        payload = observation["payload"]
        if payload["type"] != "enrichment":
            continue
        if payload["evidence"]["status"] == "available" and payload["evidence"]["value"]:
            latest.setdefault(observation["run_id"], {})[payload["kind"]] = payload["evidence"]["value"]
    return latest


def _raw_row(run: dict[str, Any], enrichment: dict[str, dict[str, Any]]) -> dict[str, Any]:
    """Project one captured run plus its later PR/base enrichment into harvest row fields."""
    task = section_value(run, "original_task") or {}
    repo = task.get("repository") or {}
    revision = task.get("analyzed_revision") or {}
    pr = enrichment.get("pr") or task.get("pr") or {}
    base = (
        enrichment["base"]["base_sha"]
        if "base" in enrichment
        else (revision.get("pr_base_sha") or revision.get("merge_base_sha"))
    )
    context = run.get("provenance", {}).get("repository_context", {})
    return {
        "session_id": run["run_id"],
        "repo_slug": repo.get("repo_slug"),
        "remote_url": repo.get("remote_url"),
        "pr_repo": pr.get("repo"),
        "pr_number": pr.get("number"),
        "branch": context.get("branch"),
        "base_branch": context.get("base_branch"),
        "source_path": context.get("source_path"),
        "head_sha": revision.get("head_sha"),
        "base_sha": base,
        "changed_files": task.get("changed_files", []),
        "findings_fingerprints": [
            item["fingerprint"] for item in (section_value(run, "findings") or {}).get("items", [])
        ],
        "recommended_patch": (section_value(run, "recommended_patch") or {}).get("patch", ""),
    }


# Rubric assembly — PR vs local branch.


_FIX_APPLIED_STUB = FixAppliedSignal(
    verdict="unknown",
    hunks_applied=0,
    hunks_total=0,
    window_commits=[],
)
"""Returned when the fix-applied cascade cannot run (missing captured recommendation,
empty changed_files, or any subprocess error). The rubric still
carries the field for schema stability; outcome derivation does not depend on
it for the PR-review path."""


def _safe_fix_applied(row: HarvestRow, *, repo_clone: Path) -> FixAppliedSignal:
    """Check recommended hunks; missing data or an empty changed-file set returns _FIX_APPLIED_STUB."""
    if not row.changed_files:
        return _FIX_APPLIED_STUB
    try:
        return fix_applied_signal(
            row.as_signal_row(),
            changed_files=list(row.changed_files),
            repo_clone=repo_clone,
            diff_fetcher=_diff_names,
            commits_in_window_fetcher=lambda repo, head, base: list(reversed(GitRepo(repo).log_shas(head, base) or [])),
            file_at_fetcher=_file_at,
        )
    except FileNotFoundError, OSError, GitError:
        return _FIX_APPLIED_STUB


def _build_rubric_pr(
    row: HarvestRow,
    *,
    harvest: _HarvestPass,
    repo_clone: Path,
    pr_merge: PRMergeSignal,
) -> Rubric:
    """Combine a fetched PR state with scoped comment, fix, and finding signals.

    Fetch review comments once: both resolution signals and reviewer discovery
    reuse the index. PR/review author sets govern decisive reply eligibility."""
    signal_row = row.as_signal_row()
    fingerprints = list(row.findings_fingerprints)
    threads = index_pr_review_comments(signal_row, gh_api=harvest.github, session_fingerprints=fingerprints)
    reviewer_logins: list[str] = []
    try:
        reviewer_logins = reviewer_logins_signal(
            signal_row, gh_api=harvest.github, comments=threads.comments if threads else []
        )
    except RateLimitError:
        raise
    except GitError:
        pass
    per_finding = per_finding_resolution_signal(
        signal_row,
        recorded_fingerprints=fingerprints,
        gh_api=harvest.github,
        threads=threads,
        pr_author_logins=frozenset({pr_merge.author_login}) if pr_merge.author_login else frozenset(),
        review_author_logins=frozenset(reviewer_logins),
    )
    return PrReviewRubric(
        pr_merge=pr_merge,
        fix_applied=_safe_fix_applied(row, repo_clone=repo_clone),
        comment_resolution=comment_resolution_signal(signal_row, gh_api=harvest.github, threads=threads),
        per_finding_resolutions=per_finding if fingerprints else None,
    )


def _build_rubric_local(row: HarvestRow, *, repo_clone: Path | None) -> Rubric:
    """Build local-branch signals, forcing unknown when no clone was resolved.

    An unresolved repository cannot establish that a fix was rejected.
    """
    # Invariant: the local-commit posterior is valid ONLY for PR-less runs. A
    # degraded PR row's merge evidence was merely unavailable, so emit "unknown"
    # rather than risk a "rejected" false negative.
    local = LocalCommitAppliedSignal(verdict="unknown")
    if row.pr is None and repo_clone is not None:
        with contextlib.suppress(OSError):
            local = local_commit_applied_signal(
                row.as_signal_row(),
                repo_clone=repo_clone,
                commits_since_fetcher=lambda repo, branch, since: GitRepo(repo).log_shas(since, branch),
                file_at_fetcher=_file_at,
            )
    return LocalBranchRubric(
        pr_merge=PRMergeSignal(merged=False, merged_at=None),
        fix_applied=_FIX_APPLIED_STUB,
        comment_resolution=CommentResolutionSignal(total=0, replied=0, unresolved=0),
        local_commit_applied=local,
        per_finding_resolutions=[
            PerFindingResolution(
                fingerprint=fingerprint,
                comment_id=None,
                disposition="missing",
                evidence_digest=reply_evidence_digest([]),
            )
            for fingerprint in row.findings_fingerprints
        ],
    )


def _pr_state_for_rubric(rubric: Rubric) -> str | None:
    """Return None for local runs; preserve the live open/closed state for unmerged PRs."""
    if rubric.posterior_source != "pr_review":
        return None
    if rubric.pr_merge.merged:
        return "merged"
    return rubric.pr_merge.state if rubric.pr_merge.state in ("open", "closed") else "closed"


# Per-run annotation builder


@dataclass(frozen=True)
class AnnotationPayload:
    """One run's complete annotation, retained in a typed observation.

    Unknown labels become []; evidence_sha is the captured head. valid_at is
    decisive PR reply time, then merge time, or None for local outcomes (the
    writer maps None to observed_at). rubric_json preserves acquisition-time
    provenance. Reply classifier version and combined evidence digest pin the dedup axis;
    no reply evidence yields a None digest."""

    labels: list[str]
    pr_state: str | None
    valid_at: str | None
    evidence_sha: str | None
    rubric_json: str | None
    reply_classifier_version: str | None = None
    reply_evidence_digest: str | None = None


def acquire_harvest_evidence(
    row: HarvestRow,
    *,
    harvest: _HarvestPass,
    repo_resolution: Path | None,
) -> Rubric:
    """Acquire one row's complete external evidence in established order."""
    pr_merge = None
    if row.pr is not None:
        try:
            pr_merge = pr_merge_signal(row.as_signal_row(), gh_api=harvest.github)
        except GitError as exc:
            if not _is_benign_pr_absence(exc):
                raise
    if pr_merge is None:
        return _build_rubric_local(row, repo_clone=repo_resolution)
    return _build_rubric_pr(
        row,
        harvest=harvest,
        repo_clone=repo_resolution or harvest.config.store_dir,
        pr_merge=pr_merge,
    )


def build_annotation(row: HarvestRow, rubric: Rubric) -> AnnotationPayload:
    """Purely reduce a validated row and its acquired rubric into an annotation."""
    outcome_label = derive_outcome_label(rubric)
    labels = [outcome_label] if outcome_label != "unknown" else []

    return AnnotationPayload(
        labels=labels,
        pr_state=_pr_state_for_rubric(rubric),
        valid_at=_rubric_valid_at(rubric),
        evidence_sha=row.head_sha,
        rubric_json=rubric.to_json(),
        reply_classifier_version=models.REPLY_CLASSIFIER_VERSION,
        reply_evidence_digest=record_evidence_digest(
            [resolution.evidence for resolution in rubric.per_finding_resolutions or []]
        ),
    )


def _rubric_valid_at(rubric: Rubric) -> str | None:
    """PR evidence time, falling back to merge time; local labels have no pin."""
    if rubric.posterior_source != "pr_review":
        return None
    decisive = _decisive_evidence_valid_at(rubric)
    if decisive is not None:
        return decisive
    return rubric.pr_merge.merged_at if rubric.pr_merge.merged else None


def _decisive_evidence_valid_at(rubric: Rubric) -> str | None:
    """Return the earliest qualifying reply timestamp supporting a decisive disposition.

    Exclude excluded:* authors and classifier labels that differ from the finding's
    accepted/rejected outcome. Skip missing/blank timestamps; absent decisive time
    lets the caller fall back to merge time or None.
    """
    stamps = [
        entry["created_at"]
        for resolution in rubric.per_finding_resolutions or []
        if resolution.disposition in ("accepted", "rejected")
        for entry in resolution.evidence
        if _decides(entry, resolution.disposition)
    ]
    return min(stamps) if stamps else None


def _decides(entry: Mapping[str, Any], disposition: str) -> bool:
    """A qualifying, timestamped reply whose own classification matches the finding's disposition."""
    reason, created_at = entry.get("reason"), entry.get("created_at")
    return (
        isinstance(reason, str)
        and not reason.startswith("excluded:")
        and entry.get("classifier_label") == disposition
        and isinstance(created_at, str)
        and bool(created_at)
    )


# Repo resolution — source_path first, then identity-based clone (issue #981):
# the archived remote_url is only ever normalized to a credential-free HTTPS
# identity; hosts outside the allowlist fail closed.


def _resolve_repo(row: HarvestRow, harvest: _HarvestPass, console: Console) -> Path | None:
    """Prefer an existing source_path Git tree, then fetch/clone owner/repo in the cache.

    Return None without a source/cache. Dry-run only reuses existing trees.
    """
    config = harvest.config
    if row.source_path and (row.source_path / ".git").exists():
        return row.source_path
    clone_cache = config.repo_clone_root or (config.cache_dir / "repos" if config.cache_dir else None)
    # HarvestRow already validated repo_slug as a safe owner/repo pair.
    cached_repo = clone_cache / row.repo_slug if clone_cache is not None and row.repo_slug else None
    if cached_repo is None or (not config.dry_run and not row.remote_url):
        return None
    if not config.dry_run:
        _refresh_clone(row, cached_repo, harvest, console)
    return cached_repo if (cached_repo / ".git").exists() else None


def _refresh_clone(row: HarvestRow, cached_repo: Path, harvest: _HarvestPass, console: Console) -> None:
    """Fetch a cached clone once per pass or clone it; log failures without blocking harvest."""
    try:
        if (cached_repo / ".git").exists():
            if cached_repo not in harvest.fetched_repos:
                GitRepo(cached_repo).fetch()
                harvest.fetched_repos.add(cached_repo)
            return
        cached_repo.parent.mkdir(parents=True, exist_ok=True)
        # Issue #981: never clone the archived raw URL. Normalize it to a
        # credential-free HTTPS identity and fail closed on untrusted
        # hosts or unparseable input. Token, if any, travels out-of-band.
        provenance = RepoProvenance.from_remote_url(row.remote_url or "")
        if provenance is not None and provenance.repository is not None:
            clone(provenance.url, cached_repo, token=os.environ.get("DAYDREAM_GIT_TOKEN"), blobless=True)
    except (GitError, OSError) as exc:
        print_warning(
            console,
            f"harvest: repo resolution failed for {row.repo_slug}: {type(exc).__name__}: {_redact_text(str(exc))}",
        )


def _materialize_base_sha(row: HarvestRow, harvest: _HarvestPass, repo_clone: Path | None, console: Console) -> None:
    """Append a merge-base enrichment when the capture lacks one; dry-run never writes."""
    if harvest.config.dry_run or row.base_sha or repo_clone is None or not row.base_branch or not row.head_sha:
        return
    try:
        resolved = GitRepo(repo_clone).merge_base(row.base_branch, row.head_sha)
    except GitError as exc:
        print_warning(console, f"harvest: base revision enrichment failed: {type(exc).__name__}")
        return
    if resolved is not None:
        harvest.append_enrichment(row.session_id, "base", {"base_sha": resolved})


def _relink_orphan(row: HarvestRow, harvest: _HarvestPass, console: Console) -> HarvestRow:
    """Link a PR-less run by head SHA; the durable link persists even if the row later fails."""
    try:
        link = pr_link_signal(row.as_signal_row(), gh_api=harvest.github)
    except GitError as exc:
        if not _is_benign_pr_absence(exc):
            raise
        print_warning(
            console,
            f"harvest: PR link lookup failed for session {row.session_id}; "
            f"degrading to local-branch posterior: {type(exc).__name__}: {exc}",
        )
        return row
    if link is None:
        return row
    number, slug = link
    if not harvest.config.dry_run:
        harvest.append_enrichment(row.session_id, "pr", {"number": number, "repo": slug})
    return replace(row, pr=PrLink(slug, number))


def collect_annotation(
    row: HarvestRow,
    *,
    harvest: _HarvestPass,
    console: Console,
) -> tuple[HarvestRow, AnnotationPayload]:
    """Acquire and reduce evidence for a validated captured record.

    Dry-run keeps discovered PR links in memory only.
    """
    repo_resolution = _resolve_repo(row, harvest, console)
    _materialize_base_sha(row, harvest, repo_resolution, console)
    if row.pr is None:
        row = _relink_orphan(row, harvest, console)
    rubric = acquire_harvest_evidence(row, harvest=harvest, repo_resolution=repo_resolution)
    return row, build_annotation(row, rubric)


def _append_annotation(row: HarvestRow, harvest: _HarvestPass, payload: AnnotationPayload) -> bool:
    """Append the run annotation and one judgment per captured finding; True when anything was new."""
    annotation = asdict(payload)
    rubric = json.loads(payload.rubric_json or "{}")
    captures_by_fingerprint = {
        resolution["fingerprint"]: resolution.pop("reply_captures", [])
        for resolution in rubric.get("per_finding_resolutions") or []
    }
    # Retained text is durable observation content, separate from annotation
    # semantic evidence and the digest that pins human judgments.
    annotation["rubric_json"] = json.dumps(rubric) if payload.rubric_json is not None else None
    inserted = harvest.append(
        row.session_id,
        {
            "type": "harvest-annotation",
            "annotation": annotation,
            "labeler_policy_version": models.LABELER_POLICY_VERSION,
        },
        annotation,
        valid_at=payload.valid_at,
    )
    by_fingerprint = {r["fingerprint"]: r for r in rubric.get("per_finding_resolutions") or []}
    for item in (section_value(harvest.runs[row.session_id], "findings") or {}).get("items", []):
        resolution = by_fingerprint.get(item["fingerprint"], {})
        evidence = resolution.get("evidence") or []
        finding_inserted = harvest.append(
            row.session_id,
            {
                "type": "finding-judgment",
                "disposition": resolution.get("disposition", "unanswered"),
                "rationale": "Automated harvest of recorded finding evidence",
            },
            evidence,
            valid_at=payload.valid_at,
            judgment=(
                item["item_uid"],
                resolution.get("evidence_digest") or reply_evidence_digest(evidence),
                captures_by_fingerprint.get(item["fingerprint"], []),
            ),
        )
        inserted = finding_inserted or inserted
    return inserted


def _validated_queue(harvest: _HarvestPass, console: Console) -> tuple[list[HarvestRow], int]:
    """Validate every selected run before any acquisition; invalid rows are counted, not fatal."""
    enrichment = _latest_enrichment(harvest.records)
    prefix = harvest.config.session_filter
    selected = [
        run
        for run in sorted(harvest.records.runs, key=lambda r: r["run_id"])
        if not prefix or run["run_id"].startswith(prefix)
    ]
    queue: list[HarvestRow] = []
    invalid_rows = 0
    for row_number, run in enumerate(selected, start=1):
        try:
            raw = _raw_row(run, enrichment.get(run["run_id"], {}))
            queue.append(HarvestRow.from_mapping(raw, row_number=row_number))
        except ValueError as exc:
            invalid_rows += 1
            print_warning(console, f"harvest: {exc}")
    return queue, invalid_rows


def _harvest_row(queued: HarvestRow, harvest: _HarvestPass, console: Console) -> str:
    """Acquire and append one row, returning its summary counter; resume advances only after a write or dedup."""
    row, payload = collect_annotation(queued, harvest=harvest, console=console)
    if harvest.config.dry_run:
        return "would_annotate"
    outcome = "annotated" if _append_annotation(row, harvest, payload) else "skipped"
    if harvest.cache is not None:
        harvest.cache.mark_session_done(row.session_id)
    return outcome


async def run_harvest(config: HarvestConfig, *, github: GitHubClient) -> dict[str, int]:
    """Validate the frozen run population and append acquired evidence."""
    harvest = _HarvestPass.open(config, github)
    console = create_console()
    queue, invalid_rows = _validated_queue(harvest, console)
    summary = {
        "considered": invalid_rows,
        "annotated": 0,
        "would_annotate": 0,
        "skipped": 0,
        "errors": invalid_rows,
        "aborted": 0,
    }
    if not queue:
        return summary

    # Progress reads remain lazy until every raw row has crossed the validation
    # boundary. Invalid rows still count even when a valid sibling is removed by
    # the resume filter.
    done = harvest.cache.completed_sessions() if harvest.cache is not None else set()
    queue = [row for row in queue if row.session_id not in done]
    summary["considered"] += len(queue)

    for queued in queue:
        try:
            summary[_harvest_row(queued, harvest, console)] += 1
        except RateLimitError:
            summary["aborted"] = 1
            resume = (
                f" Resume from {config.cache_dir / 'progress.jsonl'} by re-running with the same --cache-dir."
                if config.cache_dir is not None
                else ""
            )
            print_warning(console, f"harvest: GitHub rate limit exhausted; aborting cleanly.{resume}")
            break
        except Exception as exc:  # noqa: BLE001 - per-row isolation by design
            summary["errors"] += 1
            print_warning(console, f"harvest: session {queued.session_id} failed: {type(exc).__name__}: {exc}")
            continue
        if not config.dry_run:
            await anyio.sleep(config.gh_request_spacing_sec)
    return summary
