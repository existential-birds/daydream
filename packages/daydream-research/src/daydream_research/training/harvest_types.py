"""Validated harvest rows projected from frozen run records and their PR/base enrichment."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import TYPE_CHECKING, Annotated, Any

from pydantic import AfterValidator, BaseModel, ConfigDict, PositiveInt, StringConstraints, ValidationError

from daydream_research.training.record_evidence import section_value

if TYPE_CHECKING:
    from collections.abc import Mapping

    from daydream_research.store import SnapshotRecords


@dataclass(frozen=True)
class PrLink:
    """A complete pull-request identity: safe ``owner/repo`` slug and positive number."""

    repo: str
    number: int

    @classmethod
    def complete(cls, repo: str | None, number: int | None) -> PrLink | None:
        """Only a nonempty repo with a number links a PR; a partial record link stays PR-less."""
        return cls(repo, number) if repo and number is not None else None


def _slug(value: str) -> str:
    parts = value.split("/")
    if value and (len(parts) != 2 or any(part in ("", ".", "..") for part in parts) or "\\" in value):
        raise ValueError("must contain safe owner/repository components")
    return value


type _Text = Annotated[str, StringConstraints(pattern=r"^[^\x00]*$")]
type _Slug = Annotated[_Text, AfterValidator(_slug)]


class HarvestRow(BaseModel):
    """Captured run fields, validated before acquisition side effects.

    ``pr`` is set only for a complete link; a partial link validates but
    harvests as PR-less, exactly as the record's incomplete identity implies."""

    model_config = ConfigDict(frozen=True, strict=True, extra="forbid")

    session_id: Annotated[str, StringConstraints(pattern=r"\S")]
    recommended_patch: _Text = ""
    source_path: _Text | None = None
    remote_url: _Text | None = None
    repo_slug: _Slug | None = None
    branch: _Text | None = None
    base_branch: _Text | None = None
    head_sha: _Text | None = None
    base_sha: _Text | None = None
    pr_repo: _Slug | None = None
    pr_number: PositiveInt | None = None
    changed_files: list[str] = []
    findings_fingerprints: list[str] = []

    @classmethod
    def from_mapping(cls, raw: Mapping[str, object], *, row_number: int) -> HarvestRow:
        """Validate current record shapes; the error names fields, never their values."""
        try:
            return cls.model_validate({**raw, "recommended_patch": raw.get("recommended_patch") or ""})
        except ValidationError as exc:
            session = raw.get("session_id")
            label = repr(session) if isinstance(session, str) else "<unknown>"
            fields = ", ".join(sorted({str(error["loc"][0]) for error in exc.errors() if error["loc"]}))
            raise ValueError(f"harvest row {row_number} session {label}: invalid {fields or 'row'}") from None

    @property
    def pr(self) -> PrLink | None:
        return PrLink.complete(self.pr_repo, self.pr_number)

    @property
    def source_dir(self) -> Path | None:
        return Path(self.source_path) if self.source_path else None

    def linked(self, link: PrLink) -> HarvestRow:
        return self.model_copy(update={"pr_repo": link.repo, "pr_number": link.number})

    def as_signal_row(self) -> dict[str, Any]:
        """Project captured fields for the pure signal helpers."""
        pr = self.pr
        return {
            "recommended_patch": self.recommended_patch,
            "repo_slug": self.repo_slug,
            "branch": self.branch,
            "base_branch": self.base_branch,
            "head_sha": self.head_sha,
            "pr_repo": pr.repo if pr else None,
            "pr_number": pr.number if pr else None,
        }


def latest_enrichment(records: SnapshotRecords) -> dict[str, dict[str, dict[str, Any]]]:
    """Fold eligible available PR/base enrichment per run; the latest observation wins."""
    latest: dict[str, dict[str, dict[str, Any]]] = {}
    for observation in sorted(
        records.eligible_observations,
        key=lambda o: (datetime.fromisoformat(o["observed_at"]), o["observation_id"]),
    ):
        payload = observation["payload"]
        evidence = payload.get("evidence") or {}
        if payload["type"] == "enrichment" and evidence["status"] == "available" and evidence["value"]:
            latest.setdefault(observation["run_id"], {})[payload["kind"]] = payload["evidence"]["value"]
    return latest


def raw_row(run: Mapping[str, Any], enrichment: Mapping[str, dict[str, Any]]) -> dict[str, Any]:
    """Project one captured run plus its later PR/base enrichment into harvest row fields."""
    task = section_value(run, "original_task") or {}
    revision = task.get("analyzed_revision") or {}
    pr = enrichment.get("pr") or task.get("pr") or {}
    base = enrichment["base"]["base_sha"] if "base" in enrichment else (
        revision.get("pr_base_sha") or revision.get("merge_base_sha"))
    context = run.get("provenance", {}).get("repository_context", {})
    return {
        "session_id": run["run_id"],
        "repo_slug": (task.get("repository") or {}).get("repo_slug"),
        "remote_url": (task.get("repository") or {}).get("remote_url"),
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
