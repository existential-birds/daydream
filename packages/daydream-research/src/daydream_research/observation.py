"""Typed ``daydream.observation.v4`` and ``daydream.snapshot.v2`` records and their digests."""

from __future__ import annotations

import hashlib
import json
import re
from typing import TYPE_CHECKING, Annotated, Literal, Self

from pydantic import Field, JsonValue, StringConstraints, model_validator

from daydream.json_utils import canonical_json
from daydream.repo_config import StrictModel
from daydream.run_record.model import (
    JSON,
    EvidenceSection,
    Identity,
    InvalidRecord,
    JsonObject,
    Omittable,
    Sha256,
    StoreError,
    invalid,
    timestamp,
)

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

    from daydream_research.run_shards import Record

OBSERVATION_SCHEMA_VERSION = "daydream.observation.v4"
SNAPSHOT_SCHEMA_VERSION = "daydream.snapshot.v2"
MODEL_AUTHOR_RE = re.compile(
    r"(?i)(?:^|[-_/])(?:claude|gpt|llm|model|classifier|anthropic|openai|codex|gemini|deepseek|qwen|llama|mistral|grok|glm)"
    r"(?:$|[-_/.0-9])"
)
Availability = Literal["available", "unavailable", "unproduced", "withheld", "failed"]


def reply_key(reply: Mapping[str, object]) -> str:
    """A reply's stable identity: stringified ``reply_id``, else ``id``."""
    return str(reply.get("reply_id", reply.get("id", "")))


def reply_evidence_digest(replies: Sequence[Mapping[str, object]]) -> str:
    """SHA-256 of canonical reply evidence sorted by :func:`reply_key`, body defaulting to ""."""
    normalized = [{**reply, "body": reply.get("body", "")} for reply in sorted(replies, key=reply_key)]
    return hashlib.sha256(json.dumps(normalized, sort_keys=True, default=str).encode("utf-8")).hexdigest()


def semantic_evidence_digest(value: object) -> str:
    JSON.validate_python(value)
    return hashlib.sha256(canonical_json(value).encode()).hexdigest()


class _Content(StrictModel):
    """Retained reply text: available content carries its verified digest, absent content carries none."""

    status: Availability
    source_reply_id: Identity
    text: str | None = None
    captured_sha256: Sha256 | None = None
    redaction_provenance: Omittable[JsonObject] = None
    reason: str | None = None

    @model_validator(mode="after")
    def _captured(self) -> Self:
        if self.status == "available":
            if self.text is None or hashlib.sha256(self.text.encode()).hexdigest() != self.captured_sha256:
                raise ValueError("invalid captured correction")
        elif self.text is not None or self.captured_sha256 is not None:
            raise ValueError("absent correction contains captured content")
        return self


class Correction(_Content):
    body_sha256: Sha256 | None = None


class ReplyCapture(_Content):
    body_sha256: Sha256
    created_at: Omittable[str] = None
    updated_at: Omittable[str] = None
    html_url: Omittable[str] = None
    in_reply_to_id: Omittable[Identity] = None


class RunLabelPayload(StrictModel):
    type: Literal["run-label"]
    label: Literal["accepted", "rejected", "contested", "unknown"]


class FindingJudgmentPayload(StrictModel):
    type: Literal["finding-judgment"]
    disposition: Literal["accepted", "rejected", "ambiguous", "unanswered", "missing", "unknown"]
    rationale: Identity
    record_id: Sha256 | None = None


class EnrichmentPayload(StrictModel):
    type: Literal["enrichment"]
    kind: Literal["pr", "base"]
    evidence: EvidenceSection[JsonValue]


class HarvestAnnotation(StrictModel):
    labels: list[str]
    pr_state: str | None
    valid_at: str | None
    evidence_sha: str | None
    rubric_json: str | None
    reply_classifier_version: str | None
    reply_evidence_digest: Sha256 | None


class HarvestAnnotationPayload(StrictModel):
    type: Literal["harvest-annotation"]
    annotation: HarvestAnnotation
    labeler_policy_version: Identity


type ObservationPayload = Annotated[
    RunLabelPayload | FindingJudgmentPayload | EnrichmentPayload | HarvestAnnotationPayload, Field(discriminator="type")
]


def _match_sources(replies: Sequence[Mapping[str, object]], contents: Sequence[_Content]) -> None:
    """Each retained content must match exactly one source reply and its body digest."""
    for content in contents:
        matching = [reply for reply in replies if reply_key(reply) == content.source_reply_id]
        if len(matching) != 1 or matching[0].get("body_sha256") != getattr(content, "body_sha256", None):
            raise ValueError("correction conflicts with source evidence")


class Observation(StrictModel):
    """One immutable ``daydream.observation.v4`` judgment, annotation or enrichment of a captured run."""

    schema_version: Literal["daydream.observation.v4"]
    observation_id: Identity
    run_id: Identity
    item_uid: str | None = None
    valid_at: str
    observed_at: str
    source: Identity
    author: Identity
    role: Literal["rater", "adjudicator", "model-suggested", "automatic"]
    policy_version: Identity
    rubric_version: Identity
    classifier_version: str | None = None
    evidence_digest: Sha256
    semantic_evidence: JsonValue
    correction: Correction | None = None
    reply_captures: Omittable[list[ReplyCapture]] = None
    evidence_digest_scheme: Omittable[Literal["canonical-json-v1", "reply-evidence-v1"]] = None
    review_required: Omittable[bool] = None
    payload: ObservationPayload

    @model_validator(mode="after")
    def _bound(self) -> Self:
        timestamp(self.valid_at)
        timestamp(self.observed_at)
        if self._expected_digest() != self.evidence_digest:
            raise ValueError("semantic evidence digest mismatch")
        judgment = self.payload.type == "finding-judgment"
        if judgment and (self.semantic_evidence is None or not self.item_uid):
            raise ValueError("finding judgment requires evidence and an item target")
        if not judgment and self.item_uid is not None:
            raise ValueError("run-level observation cannot target a finding")
        if self.role in ("rater", "adjudicator") and MODEL_AUTHOR_RE.search(self.author):
            raise ValueError("model author cannot hold a human role")
        return self

    def _expected_digest(self) -> str:
        """Digest the evidence under its scheme; reply-bound content must match exactly one source reply."""
        captures = self.reply_captures or []
        if len({capture.source_reply_id for capture in captures}) != len(captures):
            raise ValueError("duplicate source reply capture")
        reply_bound = self.evidence_digest_scheme == "reply-evidence-v1"
        if captures and (self.payload.type != "finding-judgment" or not reply_bound):
            raise ValueError("reply captures require source-bound finding evidence")
        evidence = self.semantic_evidence
        if not reply_bound:
            return semantic_evidence_digest(evidence)
        if not isinstance(evidence, list) or not all(isinstance(reply, dict) for reply in evidence):
            raise ValueError("reply semantic evidence must be a list of objects")
        replies = [reply for reply in evidence if isinstance(reply, dict)]
        _match_sources(replies, [*([self.correction] if self.correction else []), *captures])
        return reply_evidence_digest(replies)


class SnapshotMember(StrictModel):
    identity: Identity
    record_digest: Sha256
    shard: Annotated[str, StringConstraints(pattern=r"^[a-f0-9]{64}\.jsonl$")]
    shard_digest: Sha256


class SnapshotSource(StrictModel):
    repository: Identity
    revision: Annotated[str, StringConstraints(pattern=r"^[a-f0-9]{40}$")]
    manifest_sha256: Sha256 | None


class Snapshot(StrictModel):
    """Observe-time membership pinned by content digests; valid-time only controls eligibility."""

    schema_version: Literal["daydream.snapshot.v2"]
    snapshot_id: Sha256
    observed_before: str
    valid_before: str | None
    runs: list[SnapshotMember]
    observations: list[SnapshotMember]
    source: SnapshotSource | None

    @model_validator(mode="after")
    def _unique(self) -> Self:
        timestamp(self.observed_before)
        if self.valid_before is not None:
            timestamp(self.valid_before)
        for members in (self.runs, self.observations):
            if len({member.identity for member in members}) != len(members):
                raise ValueError("duplicate snapshot members")
        return self


def _parse_typed(
    raw: Mapping[str, object] | str | bytes,
    model: type[Observation | Snapshot],
    version: str,
    name: str,
) -> Record:
    """Decode, version-gate and validate ``raw``, returning its canonical value."""
    with invalid(name):
        value = json.loads(raw) if isinstance(raw, (str, bytes)) else dict(raw)
    if not isinstance(value, dict) or value.get("schema_version") != version:
        raise InvalidRecord(f"invalid {name}: {'schema_version' if isinstance(value, dict) else 'record'}")
    with invalid(name):
        JSON.validate_python(value)
        model.model_validate(value)
        if value.get("role") == "model-suggested":
            value["review_required"] = True
        return dict(json.loads(canonical_json(value)))


def parse_observation(raw: Mapping[str, object] | str | bytes) -> Record:
    return _parse_typed(raw, Observation, OBSERVATION_SCHEMA_VERSION, "ObservationRecord")


def parse_snapshot(raw: Mapping[str, object] | str | bytes) -> Record:
    return _parse_typed(raw, Snapshot, SNAPSHOT_SCHEMA_VERSION, "Snapshot")


def validate_record_targets(runs: Sequence[Record], observations: Sequence[Record]) -> None:
    """Validate observation references against a complete collection of typed runs."""
    targets = {
        run["run_id"]: {item["item_uid"] for item in (run["findings"]["value"] or {}).get("items", [])} for run in runs
    }
    for record in observations:
        items = targets.get(record["run_id"])
        if items is None:
            raise StoreError("unknown_run_reference")
        if record.get("item_uid") is not None and record["item_uid"] not in items:
            raise StoreError("orphan_finding_reference")


