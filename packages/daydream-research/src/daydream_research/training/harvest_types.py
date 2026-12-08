"""Validated record inputs for harvest."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class PrLink:
    """A complete pull-request identity: safe ``owner/repo`` slug and positive number."""

    repo: str
    number: int

    @classmethod
    def complete(cls, repo: str | None, number: int | None) -> PrLink | None:
        """Only a nonempty repo with a number links a PR; a partial record link stays PR-less."""
        return cls(repo, number) if repo and number is not None else None


@dataclass(frozen=True)
class HarvestRow:
    """Captured run fields, validated before acquisition side effects.

    ``pr`` is set only for a complete link; a partial link validates but
    harvests as PR-less, exactly as the record's incomplete identity implies."""

    session_id: str
    recommended_patch: str = ""
    source_path: Path | None = None
    remote_url: str | None = None
    repo_slug: str | None = None
    branch: str | None = None
    base_branch: str | None = None
    head_sha: str | None = None
    base_sha: str | None = None
    pr: PrLink | None = None
    changed_files: tuple[str, ...] = ()
    findings_fingerprints: tuple[str, ...] = ()

    @classmethod
    def from_mapping(cls, raw: object, *, row_number: int) -> HarvestRow:
        """Validate current record shapes before probing files or GitHub."""
        session = raw.get("session_id") if isinstance(raw, Mapping) else None
        label = repr(session) if isinstance(session, str) else "<unknown>"

        def invalid(field: str, reason: str) -> ValueError:
            return ValueError(f"harvest row {row_number} session {label}: {field} {reason}")

        if not isinstance(raw, Mapping):
            raise invalid("row", "must be a mapping")
        if not isinstance(session, str) or not session.strip():
            raise invalid("session_id", "must be a nonempty string")

        def text(field: str) -> str | None:
            value = raw.get(field)
            if value is None:
                return None
            if not isinstance(value, str):
                raise invalid(field, "must be a string or null")
            if "\0" in value:
                raise invalid(field, "must not contain NUL")
            return value

        def path(field: str) -> Path | None:
            value = text(field)
            return Path(value) if value else None

        def slug(field: str) -> str | None:
            value = text(field)
            if value is None or value == "":
                return value
            parts = value.split("/")
            if len(parts) != 2 or any(part in ("", ".", "..") for part in parts) or "\\" in value:
                raise invalid(field, "must contain safe owner/repository components")
            return value

        number = raw.get("pr_number")
        if number is not None and (type(number) is not int or number <= 0):
            raise invalid("pr_number", "must be a positive integer or null")

        def strings(field: str) -> tuple[str, ...]:
            value = raw.get(field, [])
            if not isinstance(value, list) or any(not isinstance(item, str) for item in value):
                raise invalid(field, "must be a list of strings")
            return tuple(value)

        return cls(
            session_id=session,
            recommended_patch=text("recommended_patch") or "",
            source_path=path("source_path"),
            remote_url=text("remote_url"),
            repo_slug=slug("repo_slug"),
            branch=text("branch"),
            base_branch=text("base_branch"),
            head_sha=text("head_sha"),
            base_sha=text("base_sha"),
            pr=PrLink.complete(slug("pr_repo"), number),
            changed_files=strings("changed_files"),
            findings_fingerprints=strings("findings_fingerprints"),
        )

    def as_signal_row(self) -> dict[str, Any]:
        """Project captured fields for the pure signal helpers."""
        return {
            "recommended_patch": self.recommended_patch,
            "repo_slug": self.repo_slug,
            "branch": self.branch,
            "base_branch": self.base_branch,
            "head_sha": self.head_sha,
            "pr_repo": self.pr.repo if self.pr else None,
            "pr_number": self.pr.number if self.pr else None,
        }
