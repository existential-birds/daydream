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

import hashlib
import json
import os
import time
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from functools import cached_property
from typing import TYPE_CHECKING, Any

import anyio

from daydream.git.models import GitError, RateLimitError, RepoProvenance
from daydream.git.repo import GitRepo, clone
from daydream.json_utils import canonical_json
from daydream.redaction import redact_text as _redact_text
from daydream.run_record.store import record_name
from daydream.ui import create_console, print_warning
from daydream_research.observation import reply_evidence_digest, semantic_evidence_digest
from daydream_research.store import LocalRecordStore, SnapshotRecords
from daydream_research.training import models
from daydream_research.training.backfill_cache import BackfillCache
from daydream_research.training.harvest_evidence import (
    AnnotationPayload,
    acquire_harvest_evidence,
    build_annotation,
    is_benign_pr_absence,
)
from daydream_research.training.harvest_types import HarvestRow, PrLink, latest_enrichment, raw_row
from daydream_research.training.labeler_signals import pr_link_signal
from daydream_research.training.record_evidence import section_value, validate_output_path

if TYPE_CHECKING:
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


# Repo resolution — source_path first, then identity-based clone (issue #981):
# the archived remote_url is only ever normalized to a credential-free HTTPS
# identity; hosts outside the allowlist fail closed.


def _resolve_repo(row: HarvestRow, harvest: _HarvestPass, console: Console) -> Path | None:
    """Prefer an existing source_path Git tree, then fetch/clone owner/repo in the cache.

    Return None without a source/cache. Dry-run only reuses existing trees.
    """
    config = harvest.config
    if row.source_dir and (row.source_dir / ".git").exists():
        return row.source_dir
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
        if not is_benign_pr_absence(exc):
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
    return row.linked(PrLink(slug, number))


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
    rubric = acquire_harvest_evidence(
        row, gh_api=harvest.github, repo_resolution=repo_resolution, fallback_clone=harvest.config.store_dir
    )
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
    enrichment = latest_enrichment(harvest.records)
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
            raw = raw_row(run, enrichment.get(run["run_id"], {}))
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
