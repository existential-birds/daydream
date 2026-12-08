"""The projected corpus record: the one schema that gates every emitted line and derives ``schema.json``."""

from typing import Annotated, Literal

from pydantic import StringConstraints

from daydream.repo_config import StrictModel
from daydream.run_record.model import Identity, JsonObject, Omittable, Sha256
from daydream_research.observation import Correction, ReplyCapture

Split = Literal["train", "validation", "holdout"]
DecisiveDisposition = Literal["accepted", "rejected"]
GitSha = Annotated[str, StringConstraints(pattern=r"^[0-9a-f]{40,}$")]
"""Full-length hex sha; 64-hex content-address stamps are tolerated."""
HubCommit = Annotated[str, StringConstraints(pattern=r"^[0-9a-f]{40}$")]


class Profile(StrictModel):
    """Native review-profile provenance; ``None`` where the capture carried none."""

    profile_schema_version: int | str | None
    profile_name: str | None
    profile_source_kind: str | None
    profile_digest: str | None


class DiffRef(StrictModel):
    """Where the analyzed diff lives in the pinned run record."""

    run_id: Identity
    record_digest: Sha256
    section: Literal["original_task.diff"]


class TaskIdentity(StrictModel):
    repo_slug: Identity
    base_sha: Omittable[GitSha] = None
    head_sha: Omittable[GitSha] = None
    diff_digest: Omittable[Sha256] = None
    diff_ref: Omittable[DiffRef] = None


class RecordLineage(StrictModel):
    """Pinned source membership, labeler versions, temporal axes and split of one record."""

    hub_commit: HubCommit | None
    snapshot_id: Sha256
    source_identity_version: Literal["record-snapshot-v2"]
    content_digests: list[Sha256]
    labeler_policy_version: str | None
    reply_classifier_version: str | None
    rubric_schema_version: str | None
    as_of: str | None
    valid_at: str | None
    split: Split
    exclusion_reason: None
    repo_slug: Identity
    diff_digest: Omittable[Sha256] = None
    diff_ref: Omittable[DiffRef] = None


class CorpusRecord(StrictModel):
    """One emitted ``corpus.jsonl`` line: a decisive host finding with its pinned evidence and lineage."""

    schema_version: Literal["4"]
    record_id: Sha256
    record_type: Literal["outcome-finding"]
    tier: Literal["gold", "silver"]
    session_id: Identity
    trajectory_id: Identity
    task_segment: Identity
    item_uid: Identity
    finding_fingerprint: Identity
    disposition: DecisiveDisposition
    outcome_label: DecisiveDisposition | None
    evidence: list[JsonObject]
    reply_captures: list[ReplyCapture]
    correction: Correction | None
    profile: Profile
    task_identity: TaskIdentity
    lineage: RecordLineage
    finding_text: Omittable[str] = None
    finding_text_sha256: Omittable[Sha256] = None
    diff: Omittable[str] = None
    annotation: Omittable[JsonObject] = None
