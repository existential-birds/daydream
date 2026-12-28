"""What earlier rounds settled: answered findings, and fail-closed prior-decision reuse (#2114).

An unchanged target from an earlier sealed review is reused as ``host_cached_unchanged``
only when profile and operator-instruction digests match, the target is outside hard-denied
paths and open-claim neighborhoods, and its exact diff and 1-hop frozen-blob neighborhood
digests match. A changed file whose imports cannot be read is never reused and is a neighbor
of every target. Any error or ambiguity fails closed.
"""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass
from typing import TYPE_CHECKING, Annotated, Literal, Self

from pydantic import Field, model_validator

from daydream import clock
from daydream.committed_review_model import MAX_REFS, HostCachedUnchangedDecision
from daydream.committed_review_prompts import instruction_json
from daydream.diff_parser import diff_old_paths
from daydream.git.models import BinarySource, GitError, MissingSource, TextSource, TooLargeSource
from daydream.json_utils import canonical_json
from daydream.repo_config import StrictModel
from daydream.repository_paths import REPOSITORY_FILE_PATH_MAX_LENGTH, RepoPath, path_is_hard_denied
from daydream.repository_rules import REFUSED_TEXT_CHARS
from daydream.review_result import Sha256
from daydream.review_stage_inputs import SourceResolver, _UnfrozenWorktree
from daydream.tree_sitter_index import IMPORT_PARSE_WALL_BUDGET_S, direct_import_paths_for_source

if TYPE_CHECKING:
    from collections.abc import Collection, Mapping, Sequence
    from pathlib import Path

    from daydream.committed_review_model import ReviewTarget, Side, SourceRef
    from daydream.git.models import CapturedFile
    from daydream.review_result import AnalyzedSubject, JsonObject
    from daydream.review_stage_inputs import StageInputs


# Target identifier: either a whole-file RepoPath or a hunk-split `part:NNNNNN` identifier.
type TargetId = Annotated[str, Field(min_length=1, max_length=REPOSITORY_FILE_PATH_MAX_LENGTH)]
_PART_TARGET_ID = re.compile(r"part:[0-9]{6}")
ANSWERED_FINDINGS_MAX_BYTES = 32 * 1024


class PriorTargetDecision(StrictModel):
    """One covered target's verified cache digests from an earlier sealed review."""

    target_id: TargetId
    file: RepoPath
    target_diff_sha256: Sha256
    neighborhood_sha256: Sha256
    status: Literal["reviewed", "host_binary", "host_non_behavioral", "system1_skipped", "host_cached_unchanged"]


class PriorReviewDecisions(StrictModel):
    """Prior sealed review metadata and covered targets supplied for incremental delta reuse."""

    prior_run_id: Annotated[str, Field(min_length=1, max_length=512)]
    profile_digest: Sha256
    operator_instructions_sha256: Sha256 | None = None
    repository_rules_sha256: Sha256 | None = None
    targets: Annotated[tuple[PriorTargetDecision, ...], Field(max_length=4096)] = ()
    open_claim_files: Annotated[frozenset[RepoPath], Field(max_length=4096)] = frozenset()
    open_claim_targets: Annotated[frozenset[TargetId], Field(max_length=4096)] = frozenset()


class AnsweredFinding(StrictModel):
    """One point an earlier round raised and the reply that settled it."""

    file: RepoPath
    title: Annotated[str, Field(min_length=1, max_length=512)]
    answer: Annotated[str, Field(min_length=1, max_length=2000)]


class AnsweredFindings(StrictModel):
    """Points a follow-up review should not repeat while the captured source supports their answers."""

    findings: Annotated[tuple[AnsweredFinding, ...], Field(max_length=100)]

    @model_validator(mode="after")
    def _fits_first_message(self) -> Self:
        if (size := len(self.json_text.encode())) > ANSWERED_FINDINGS_MAX_BYTES:
            raise ValueError(f"answered findings exceed {ANSWERED_FINDINGS_MAX_BYTES} bytes of canonical JSON: {size}")
        return self

    @property
    def json_text(self) -> str:
        """The canonical JSON every dispatch carries on one host line."""
        return instruction_json([finding.model_dump(mode="json") for finding in self.findings])

    @property
    def descriptor(self) -> JsonObject:
        """Sealed summary holding only the count and SHA-256, never the text."""
        return {"count": len(self.findings), "sha256": _sha256(self.json_text)}


@dataclass(frozen=True)
class TargetCacheKey:
    """Exact diff and 1-hop frozen-blob neighborhood digests for one review target."""

    target_id: str
    file: str
    target_diff_sha256: str
    neighborhood_sha256: str
    neighbors: frozenset[str] = frozenset()


@dataclass(frozen=True)
class PriorVerificationResult:
    """Outcome of verifying embedder-supplied prior decisions against the current frozen change."""

    admitted: dict[str, HostCachedUnchangedDecision]
    submitted: int
    rejected: int
    prior_run_id: str
    reason: str | None = None

    @property
    def descriptor(self) -> JsonObject:
        """Compact summary recorded in sealed settings without leaking target internals."""
        data: JsonObject = {
            "prior_run_id": self.prior_run_id,
            "submitted": self.submitted,
            "admitted": len(self.admitted),
            "rejected": self.rejected,
        }
        if self.reason is not None:
            data["reason"] = self.reason
        return data


def validate_prior_decisions(prior: object) -> PriorReviewDecisions | None:
    """Pre-capture fail-fast validation of embedder-supplied prior review decisions."""
    if prior is None:
        return None
    if not isinstance(prior, PriorReviewDecisions):
        raise ValueError("prior_decisions must be a validated PriorReviewDecisions")  # noqa: TRY004 -- public contract
    if not prior.prior_run_id.strip():
        raise ValueError("prior_decisions.prior_run_id must be non-blank")
    if any(ch in "\r\n\t" for ch in prior.prior_run_id) or REFUSED_TEXT_CHARS.search(prior.prior_run_id):
        raise ValueError("prior_decisions.prior_run_id must not contain control or refused characters")
    return prior


def validate_answered_findings(answered: object) -> AnsweredFindings | None:
    """Pre-capture type check of embedder-supplied answered findings; an empty list is absent."""
    if answered is not None and not isinstance(answered, AnsweredFindings):
        raise ValueError("answered_findings must be a validated AnsweredFindings")
    return answered if answered is not None and answered.findings else None


class _CachedBlobReader:
    """Per-call memoized wrapper over ``SourceResolver.read_captured``; errors fail closed as None."""

    def __init__(self, resolver: SourceResolver) -> None:
        self._resolver = resolver
        self._cache: dict[tuple[Side, str], CapturedFile | None] = {}

    def read(self, side: Side, path: str) -> CapturedFile | None:
        key = (side, path)
        if key not in self._cache:
            try:
                self._cache[key] = self._resolver.read_captured(side, path)
            except (_UnfrozenWorktree, GitError, OSError):
                self._cache[key] = None
        return self._cache[key]


def _sha256(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()


_EMPTY_SHA256 = _sha256("")


def _blob_state(blob: CapturedFile | None) -> str | None:
    match blob:
        case TextSource():
            return f"{blob.kind}:{blob.oid}:{blob.mode or ''}"
        case BinarySource():
            return f"{blob.kind}:{blob.oid}"
        case MissingSource():
            return "missing:absent" if blob.absent else "missing:non_regular"
        case TooLargeSource() | None:
            return None


def _reverse_importers(graph: Mapping[str, set[str]]) -> dict[str, set[str]]:
    importers: dict[str, set[str]] = {}
    for src, dsts in graph.items():
        for dst in dsts:
            importers.setdefault(dst, set()).add(src)
    return importers


def _diff_by_file(inputs: StageInputs) -> dict[str, str]:
    parts: dict[str, list[str]] = {}
    for target in inputs.targets:
        parts.setdefault(target.file, []).append(inputs.diffs[target.target_id])
    return {file: "".join(chunks) for file, chunks in parts.items()}


def _direct_candidates(file: str, reader: _CachedBlobReader) -> list[str] | None:
    match reader.read("new", file):
        case TextSource(content=content):
            return direct_import_paths_for_source(file, content)
        case MissingSource(absent=True):
            return []
        case BinarySource() | MissingSource() | TooLargeSource() | None:
            return None


def _file_neighbors(
    file: str,
    candidates: Sequence[str],
    changed: set[str],
    reader: _CachedBlobReader,
) -> frozenset[str] | None:
    """Join *file*'s changed 1-hop neighbors with its import candidates; fail closed on an unreadable candidate."""
    neighbors = set(changed)
    for candidate in dict.fromkeys(candidates):
        if candidate == file:
            continue
        match reader.read("new", candidate):
            case TextSource() | BinarySource():
                neighbors.add(candidate)
            case MissingSource(absent=True):
                pass
            case MissingSource() | TooLargeSource() | None:
                return None
    neighbors.discard(file)
    return frozenset(neighbors)


def _file_neighborhood_sha256(
    file: str,
    neighbors: frozenset[str],
    diff_by_file: Mapping[str, str],
    diff_sha256: Mapping[str, str],
    reader: _CachedBlobReader,
) -> str | None:
    """Compute the canonical SHA-256 of *file*'s old/new blobs and sorted 1-hop neighbors."""
    old_rows: list[list[str]] = []
    for old_path in sorted(diff_old_paths(diff_by_file.get(file, "")) | {file}):
        old_state = _blob_state(reader.read("old", old_path))
        if old_state is None:
            return None
        old_rows.append([old_path, old_state])
    new_state = _blob_state(reader.read("new", file))
    if new_state is None:
        return None
    neighbor_rows: list[list[str]] = []
    for neighbor in sorted(neighbors):
        neighbor_state = _blob_state(reader.read("new", neighbor))
        if neighbor_state is None:
            return None
        neighbor_rows.append([neighbor, neighbor_state, diff_sha256.get(neighbor, _EMPTY_SHA256)])
    payload = {"version": 2, "file": file, "old": old_rows, "new": new_state, "neighbors": neighbor_rows}
    return _sha256(canonical_json(payload))


def build_import_graph(files: Sequence[str], repo: Path) -> tuple[dict[str, set[str]], bool]:
    """Build a changed-file import graph with completeness status; fail closed as ``({}, False)`` on error."""
    if not files:
        return {}, True
    try:
        from daydream.tree_sitter_index import build_import_graph_with_status  # noqa: PLC0415

        return build_import_graph_with_status(list(files), repo)
    except Exception:  # noqa: BLE001 -- an unknown graph reads as incomplete
        return {}, False


def compute_target_cache_keys(
    inputs: StageInputs,
    *,
    root: Path,
    subject: AnalyzedSubject,
    worktree_snapshot: str | None = None,
) -> dict[str, TargetCacheKey]:
    """Compute exact diff and 1-hop neighborhood cache keys for every target whose frozen imports parse."""
    diff_by_file = _diff_by_file(inputs)
    reader = _CachedBlobReader(
        SourceResolver(subject, root, {}, captured=inputs.captured, worktree_snapshot=worktree_snapshot),
    )
    diff_sha256 = {file: _sha256(diff) for file, diff in diff_by_file.items()}
    deadline = clock.monotonic() + IMPORT_PARSE_WALL_BUDGET_S
    imports = {
        file: None if clock.monotonic() > deadline else _direct_candidates(file, reader) for file in diff_by_file
    }
    readable = {file: found for file, found in imports.items() if found is not None}
    graph = {file: set(found) & diff_by_file.keys() for file, found in readable.items()}
    importers = _reverse_importers(graph)
    unreadable = diff_by_file.keys() - graph.keys()
    neighbors_by_file: dict[str, frozenset[str]] = {}
    neighborhood_by_file: dict[str, str] = {}
    for file, found in readable.items():
        neighbors = _file_neighbors(file, found, graph[file] | importers.get(file, set()) | unreadable, reader)
        if neighbors is None:
            continue
        neighbors_by_file[file] = neighbors
        digest = _file_neighborhood_sha256(file, neighbors, diff_by_file, diff_sha256, reader)
        if digest is not None:
            neighborhood_by_file[file] = digest
    return {
        target.target_id: TargetCacheKey(
            target_id=target.target_id,
            file=target.file,
            target_diff_sha256=_sha256(inputs.diffs[target.target_id]),
            neighborhood_sha256=neighborhood,
            neighbors=neighbors_by_file[target.file],
        )
        for target in inputs.targets
        if (neighborhood := neighborhood_by_file.get(target.file)) is not None
    }


def _unique_prior_targets(targets: tuple[PriorTargetDecision, ...]) -> dict[str, PriorTargetDecision]:
    by_id: dict[str, PriorTargetDecision] = {}
    ambiguous: set[str] = set()
    for entry in targets:
        if entry.target_id in by_id or entry.target_id in ambiguous:
            by_id.pop(entry.target_id, None)
            ambiguous.add(entry.target_id)
        else:
            by_id[entry.target_id] = entry
    return by_id


def _open_neighbor_files(prior: PriorReviewDecisions, inputs: StageInputs) -> frozenset[str]:
    return (
        prior.open_claim_files
        | prior.open_claim_targets
        | {target.file for target in inputs.targets if target.target_id in prior.open_claim_targets}
        | {entry.file for entry in prior.targets if entry.target_id in prior.open_claim_targets}
    )


def _is_blocked_target(
    target: ReviewTarget,
    prior: PriorReviewDecisions,
    already_decided: Collection[str],
    neighbors: frozenset[str] | None,
    open_neighbor_files: frozenset[str],
    old_paths: Collection[str] = (),
) -> bool:
    return (
        target.binary
        or target.target_id in already_decided
        or path_is_hard_denied(target.file)
        or any(path_is_hard_denied(old_path) for old_path in old_paths)
        or target.file in prior.open_claim_files
        or target.target_id in prior.open_claim_targets
        or neighbors is None
        or bool(neighbors & open_neighbor_files)
    )


_REUSABLE_PRIOR_STATUSES = frozenset({"reviewed", "host_cached_unchanged"})


def _match_prior_decision(
    target: ReviewTarget,
    prior_entry: PriorTargetDecision | None,
    key: TargetCacheKey | None,
    *,
    prior_run_id: str,
    profile_digest: str,
) -> HostCachedUnchangedDecision | None:
    if (
        prior_entry is None
        or key is None
        or prior_entry.status not in _REUSABLE_PRIOR_STATUSES
        or prior_entry.file != target.file
        or prior_entry.target_diff_sha256 != key.target_diff_sha256
        or prior_entry.neighborhood_sha256 != key.neighborhood_sha256
    ):
        return None
    refs: list[SourceRef] = list(target.source_options[:MAX_REFS])
    return HostCachedUnchangedDecision(
        prior_run_id=prior_run_id,
        target_diff_sha256=key.target_diff_sha256,
        neighborhood_sha256=key.neighborhood_sha256,
        profile_digest=profile_digest,
        evidence_refs=refs,
    )


def _has_unresolved_part_open_claim(prior: PriorReviewDecisions) -> bool:
    known_prior_ids = {entry.target_id for entry in prior.targets}
    return any(
        _PART_TARGET_ID.fullmatch(target_id) and target_id not in known_prior_ids
        for target_id in prior.open_claim_targets
    )


def _global_rejection_reason(
    prior: PriorReviewDecisions,
    *,
    profile_digest: str,
    operator_sha256: str | None,
    repository_rules_sha256: str | None = None,
) -> str | None:
    checks = (
        (prior.profile_digest != profile_digest, "profile_digest_mismatch"),
        (prior.operator_instructions_sha256 != operator_sha256, "operator_instructions_mismatch"),
        (prior.repository_rules_sha256 != repository_rules_sha256, "repository_rules_mismatch"),
        (_has_unresolved_part_open_claim(prior), "unresolved_open_claim_target"),
    )
    return next((reason for rejected, reason in checks if rejected), None)


def verify_prior_decisions(  # noqa: PLR0913 -- explicit keyword-only verification context
    prior: PriorReviewDecisions,
    inputs: StageInputs,
    *,
    profile_digest: str,
    operator_sha256: str | None,
    repository_rules_sha256: str | None = None,
    root: Path,
    subject: AnalyzedSubject,
    worktree_snapshot: str | None = None,
    already_decided: Collection[str] = frozenset(),
) -> PriorVerificationResult:
    """Verify prior target decisions against the frozen current review; fail closed on any mismatch or risk."""
    submitted = len(prior.targets)
    if (
        reason := _global_rejection_reason(
            prior, profile_digest=profile_digest, operator_sha256=operator_sha256,
            repository_rules_sha256=repository_rules_sha256,
        )
    ) is not None:
        return PriorVerificationResult({}, submitted, submitted, prior.prior_run_id, reason=reason)
    by_id = _unique_prior_targets(prior.targets)
    if not by_id:
        return PriorVerificationResult({}, submitted, submitted, prior.prior_run_id)
    keys = compute_target_cache_keys(inputs, root=root, subject=subject, worktree_snapshot=worktree_snapshot)
    diff_by_file = _diff_by_file(inputs)
    open_neighbor_files = _open_neighbor_files(prior, inputs)
    admitted: dict[str, HostCachedUnchangedDecision] = {}
    for target in inputs.targets:
        key = keys.get(target.target_id)
        old_paths = diff_old_paths(diff_by_file.get(target.file, ""))
        if _is_blocked_target(
            target, prior, already_decided, None if key is None else key.neighbors, open_neighbor_files, old_paths,
        ):
            continue
        decision = _match_prior_decision(
            target,
            by_id.get(target.target_id),
            key,
            prior_run_id=prior.prior_run_id,
            profile_digest=profile_digest,
        )
        if decision is not None:
            admitted[target.target_id] = decision
    return PriorVerificationResult(
        admitted=admitted,
        submitted=submitted,
        rejected=max(0, submitted - len(admitted)),
        prior_run_id=prior.prior_run_id,
    )
