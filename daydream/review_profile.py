"""Strict, versioned review policy resolved once per run and identified by content digest.

Profiles are TOML parsed into frozen Pydantic models. Invalid profiles fail with their
source named; they never fall back to lower-precedence policy. Packaged strategies
retain provenance for their original text.
"""

from __future__ import annotations

import hashlib
import json
import os
import tomllib
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Annotated

from pydantic import Field, ValidationError

from daydream.config import REVIEWER_TOOL_CALL_BUDGET
from daydream.improve.prompts import AUDIT_PLAYBOOK_SECTIONS
from daydream.repo_config import Count, StrictModel

if TYPE_CHECKING:
    from collections.abc import Mapping


class ProfileError(Exception):
    """Invalid profile field (kind) and source, both included in the error message."""

    def __init__(self, kind: str, source: str):
        self.kind = kind
        self.source = source
        super().__init__(f"invalid review profile: {kind} (source: {source})")


# Profiles tune strategy and bounded pipeline fields, never the host evaluator,
# executable behavior, schemas, credentials, or trust/privacy policy. No profile model
# declares these, so ``extra="forbid"`` refuses them and ``_describe`` names them host-owned.
HOST_OWNED_KEYS: frozenset[str] = frozenset({
    "backend", "provider", "model", "effort", "trust_mode", "egress", "harbor_judge_model",
    "skill_name", "findings_schema", "output_schema", "severity_vocabulary",
    "confidence_vocabulary", "evidence", "location_rules", "callbacks", "commands",
    "skill_invocation", "filesystem_paths", "privacy", "credentials", "matching", "gold",
    "scoring", "verifier", "judge", "system1", "decision_model", "jev",
})


class Strategy(StrictModel):
    """Stage strategy text and its copied/authored provenance."""

    content: str = ""
    source: str = ""


class Pipeline(StrictModel):
    """Bounded pipeline policy with production defaults."""

    review_wall_budget_s: Count = 4500
    reviewer_investigation_budget_s: Count = 2400
    reviewer_tool_call_budget: Count = REVIEWER_TOOL_CALL_BUDGET


class ReviewProfile(StrictModel):
    """Versioned per-run strategies and pipeline policy."""

    schema_version: Annotated[int, Field(ge=1, le=1)] = 1  # only version 1 exists
    name: str = ""
    strategies: dict[str, Strategy] = Field(default_factory=dict)
    pipeline: Pipeline = Field(default_factory=Pipeline)

    @property
    def digest(self) -> str:
        """SHA-256 of sorted-key canonical JSON; provenance and formatting do not affect it."""
        canonical = {
            "schema_version": self.schema_version,
            "name": self.name,
            "strategies": {key: strategy.content for key, strategy in self.strategies.items()},
            "pipeline": self.pipeline.model_dump(),
        }
        encoded = json.dumps(canonical, sort_keys=True, separators=(",", ":")).encode("utf-8")
        return hashlib.sha256(encoded).hexdigest()


# Packaged strategies as (content, provenance) by stage key.
_DEFAULT_STRATEGIES: dict[str, tuple[str, str]] = {
    "discovery.generic_fallback": (
        "Review these files for correctness, clarity, and consistency with the "
        "author's intent. Start from the supplied hunks and context; inspect "
        "an enclosing symbol or other sections when useful to resolve a concrete candidate. Apply "
        "language-agnostic review practices.",
        "copied: daydream.deep.prompts.build_generic_fallback_prompt",
    ),
    "challenge": (
        "Challenge each claim in the assignment the first message carries under the host "
        "token, independently of the reasoning that proposed it: seek counterevidence in "
        "the captured source with your read/search tools and review_source. Give each "
        "claim one verdict: confirmed if it survives, rejected on substantive "
        "counterevidence, or unresolved. The verdict covers the claim's severity too: "
        "to correct it, revise the claim with the corrected level. You may revise an "
        "assigned claim or propose a new one; each is challenged again.",
        "authored: #1845 committed review challenge",
    ),
    "verification": (
        "You are the recommendation-verifier agent. Your job is to audit each "
        "numbered issue in the finding list below against the actual codebase "
        "and decide whether its recommendation is consistent with trait/interface "
        "specs and sibling implementations.",
        "copied: daydream.deep.verification_prompts.build_verification_prompt",
    ),
    # Improve audit playbooks: pure dict values, copied verbatim (R7).
    **{
        f"improve.audit.{category}": (
            text, f"copied: daydream.improve.prompts.AUDIT_PLAYBOOK_SECTIONS[{category}]",
        )
        for category, text in AUDIT_PLAYBOOK_SECTIONS.items()
    },
    "improve.vetting": (
        "Treat every audit candidate as an untrusted hypothesis, not as evidence.\n"
        "\n"
        "For each candidate:\n"
        "1. Re-read every cited location and its full enclosing symbol in this turn.\n"
        "2. Search the definitions, callers, configuration, tests, repository "
        "decisions, and related implementations needed to prove or disprove the claim.\n"
        "3. Identify a concrete triggering input, state, or maintenance operation and "
        "its observable impact. A pattern that is merely unusual is not enough.\n"
        "4. Check whether the behavior is intentional, already guarded, unreachable, "
        "generated, externally constrained, or correctly handled at another layer.\n"
        "5. Verify that the proposed remediation fits existing contracts and layer "
        "boundaries. When reuse is proposed, read the claimed reuse target and confirm "
        "behavioral compatibility.\n"
        "6. Collapse duplicates that describe the same underlying problem, correcting "
        "citations and metadata only when the repository supports the correction.\n"
        "\n"
        "Keep a candidate only when current repository evidence establishes the claim "
        "and its impact. Reject candidates that are speculative, stylistic, by design, "
        "unsupported by the cited location, duplicates, or dependent on an unverified "
        "assumption. Never preserve a candidate merely because the audit stated it "
        "confidently.",
        "authored: #886 NATIVE_IMPROVE_VET_STRATEGY",
    ),
}


def build_default_profile() -> ReviewProfile:
    """Build packaged strategies with nonempty production text and copied/authored provenance."""
    return ReviewProfile(name="default", strategies={
        key: Strategy(content=content, source=source)
        for key, (content, source) in _DEFAULT_STRATEGIES.items()
    })


def _describe(exc: ValidationError) -> str:
    """Name each failing field by its dotted path, refusing host-owned keys by name."""
    problems = []
    for error in exc.errors(include_url=False):
        where = ".".join(str(part) for part in error["loc"])
        if error["type"] != "extra_forbidden":
            problems.append(f"{where}: {error['msg']}")
        elif error["loc"][-1] in HOST_OWNED_KEYS:
            problems.append(f"host-owned key `{where}` cannot be set by a profile")
        else:
            problems.append(f"unknown key `{where}`")
    return "; ".join(problems)


def parse_profile(toml_text: str, *, source: str = "<string>") -> ReviewProfile:
    """Parse TOML strictly; omitted fields receive defaults before digesting.

    Invalid keys, types, values or host-owned keys raise ProfileError with the
    source. Failure never falls through to a lower-precedence profile.
    """
    try:
        return ReviewProfile.model_validate(tomllib.loads(toml_text))
    except tomllib.TOMLDecodeError as exc:
        raise ProfileError(f"TOML parse failure: {exc}", source) from exc
    except ValidationError as exc:
        raise ProfileError(_describe(exc), source) from exc


@dataclass(frozen=True)
class ResolvedProfile:
    """Profile with source kind (explicit/env/repo/default) and optional source path."""

    profile: ReviewProfile
    source_kind: str
    source_path: Path | None = None

    @property
    def digest(self) -> str:
        return self.profile.digest

    @property
    def name(self) -> str:
        """Human-readable name of the resolved profile (delegates to the value)."""
        return self.profile.name


def _resolved_file(path: Path, source_kind: str) -> ResolvedProfile:
    try:
        text = path.read_text(encoding="utf-8")
    except OSError as exc:
        raise ProfileError(f"cannot read profile file (reason: {exc})", str(path)) from exc
    return ResolvedProfile(parse_profile(text, source=str(path)), source_kind, path)


def _guard_repo_path(path: Path, repo_root: Path | None) -> Path:
    """Confine repository-configured paths beneath repo_root (default cwd).

    Resolve user expansion, absolute paths and symlinks before containment checks:
    untrusted repository config must not select an evaluator outside its checkout.
    """
    root = Path.cwd() if repo_root is None else Path(repo_root)
    candidate = (root / path.expanduser()).resolve()
    if not candidate.is_relative_to(root.resolve()):
        raise ProfileError(
            f"repo-committed profile path escapes the repository root ({candidate})", str(path)
        )
    return candidate


def resolve_profile(
    *,
    explicit_path: str | None = None,
    repo_path: str | None = None,
    env: Mapping[str, str] | None = None,
    repo_root: Path | None = None,
) -> ResolvedProfile:
    """Resolve CLI path, normal environment, ``review_profile`` repository policy, then packaged default.

    An invalid higher-precedence source raises; only repository paths are confined to ``repo_root``.
    """
    if explicit_path is not None:
        return _resolved_file(Path(explicit_path), "explicit")
    env_value = (os.environ if env is None else env).get("DAYDREAM_REVIEW_PROFILE")
    if env_value:
        return _resolved_file(Path(env_value), "env")
    if repo_path is not None:
        return _resolved_file(_guard_repo_path(Path(repo_path), repo_root), "repo")
    return ResolvedProfile(build_default_profile(), "default")
