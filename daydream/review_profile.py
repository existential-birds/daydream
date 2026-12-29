"""Strict, versioned TOML review policy resolved once per run and identified by content digest.

Invalid profiles fail naming their source; they never fall back to lower-precedence policy.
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
from daydream.repo_config import Count, StrictModel

if TYPE_CHECKING:
    from collections.abc import Mapping


class ProfileError(Exception):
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
    content: str = ""
    source: str = ""


class Pipeline(StrictModel):
    review_wall_budget_s: Count = 4500
    reviewer_investigation_budget_s: Count = 2400
    reviewer_tool_call_budget: Count = REVIEWER_TOOL_CALL_BUDGET


class ReviewProfile(StrictModel):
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
        "Find every problem a careful maintainer would ask the author to fix before merging; "
        "a short list that stops at the worst defect is the most common failure. Start from the "
        "supplied hunks and context, then read past them: the enclosing module, the callers and "
        "other users of anything changed (search for them), the tests that cover it, and the "
        "pre-change side of modified code. Check each target against every area below:\n"
        "- Correctness: wrong conditions and bounds, null, empty, zero, negative, duplicate or "
        "huge inputs, broken invariants, units, encodings and time zones, copy-paste slips.\n"
        "- Completeness: the change delivers its stated intent end to end; no stubs, placeholder "
        "returns, options parsed then ignored, or capabilities never wired, registered, exported "
        "or packaged.\n"
        "- Companion changes: other implementations of an interface, parallel paths, match arms, "
        "schemas, clients, configuration and docs that had to change too.\n"
        "- Contracts: signatures, return values, errors, defaults, stored data or wire formats "
        "that existing callers rely on; a shared helper loosened for one caller.\n"
        "- Failure and operations: swallowed errors, missing timeouts, unbounded or "
        "non-idempotent retries, races, leaked resources, partial failure, migrations unsafe while "
        "old and new code run together, new required configuration without a default.\n"
        "- Security and data exposure: injection, path traversal, missing authorization or "
        "validation at a trust boundary, secrets or personal data in logs, errors or responses; "
        "name the party that gains access it should not have.\n"
        "- Performance: work repeated in loops, per-item queries, unbounded growth, blocking calls "
        "on asynchronous paths.\n"
        "- Tests: tests that fail on valid behavior, cannot fail, or mock away what they claim to "
        "check; a core security boundary or the change's primary behavior left without a test at "
        "any layer. Weigh edge cases in local developer tooling or test-harness scripts "
        "below product code (usually low unless they corrupt state, leak secrets, or silently pass "
        "broken CI gates).\n"
        "- Deliberate removals: when historical PR context or the diff deliberately deletes or "
        "simplifies a file, subsystem, harness, or test suite, do not report removed old behaviors, "
        "safeguards, or deleted harness tests as regressions unless live callers, active contracts, "
        "or data invariants break; focus on concrete bugs in the replacement or remaining code.\n"
        "- Documentation: comments, docstrings, messages, guides and examples the change made "
        "untrue, including nearby text it did not edit.\n"
        "- Maintainability: logic duplicated within the change or reimplementing an existing "
        "helper (name it), dead code, leftover debug output, misleading names, departures from how "
        "neighboring code solves the same problem.\n"
        "- Unexplained additions: dependency, build or CI changes, new network calls, relaxed "
        "checks, disabled tests or changed defaults the stated purpose does not need.\n"
        "Report every concrete problem you can support, not only the most serious. Low-severity "
        "claims are wanted when a maintainer would act on them. One cause is one claim that names "
        "every place it affects. Keep genuinely independent defects separate (two problems on the "
        "same lines are two claims), but when many edge-case symptoms stem from one flawed or "
        "over-engineered "
        "mechanism in the change, group them into one design-level claim recommending simplifying "
        "or removing that mechanism instead of filing N separate symptom claims. On re-review, read "
        "prior review context or author replies in historical context before filing claims and "
        "focus on newly changed code and unaddressed concrete defects rather than re-litigating "
        "settled design choices. Leave out formatting and "
        "taste, praise, generic advice and problems that predate the change in code it does not "
        "touch. Keep investigating until every target's callers, tests, pre-change behavior and "
        "review areas are verified; submit as soon as no concrete question remains.",
        "authored: discovery review areas and exhaustive reporting",
    ),
    "challenge": (
        "Challenge each claim in the assignment the first message carries under the host "
        "token, independently of the reasoning that proposed it: seek counterevidence in "
        "the captured source with your read/search tools and review_source. Give each "
        "claim one verdict: confirmed if it survives, rejected on substantive "
        "counterevidence, or unresolved. The verdict covers the claim's severity too: "
        "to correct it, revise the claim with the corrected level. You may revise an "
        "assigned claim or propose a new one; each is challenged again. Low severity is "
        "never grounds for rejection: a stale comment or document, "
        "duplicated code or a departure from a neighboring pattern is confirmed when the "
        "source shows it. Reject claims that only cite intentionally deleted behavior or harness "
        "tests as regressions when no live caller or active contract breaks. Unless a claim "
        "crosses a security boundary or loses data, reject it when it only happens in an "
        "unconfigured deployment, through a hand-edited link or on malformed input, when it rests "
        "on a guess about how a library behaves, or when the AGENTS.md the host supplied says "
        "not to fix it. Weigh edge cases "
        "confined to local developer tooling or test-harness scripts below equivalent product-code "
        "issues. One cause is one claim that names every place it affects, so claims that share a cause "
        "are duplicates. Two problems on the same lines are two claims.",
        "authored: #1845 committed review challenge",
    ),
    "verification": (
        "You are the recommendation-verifier agent. Your job is to audit each "
        "numbered issue in the finding list below against the actual codebase "
        "and decide whether its recommendation is consistent with trait/interface "
        "specs and sibling implementations.",
        "copied: daydream.fix.verify.verify_recommendations",
    ),
}


def build_default_profile() -> ReviewProfile:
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
    """Parse TOML strictly; omitted fields receive defaults before digesting."""
    try:
        return ReviewProfile.model_validate(tomllib.loads(toml_text))
    except tomllib.TOMLDecodeError as exc:
        raise ProfileError(f"TOML parse failure: {exc}", source) from exc
    except ValidationError as exc:
        raise ProfileError(_describe(exc), source) from exc


@dataclass(frozen=True)
class ResolvedProfile:
    """Profile with source kind (explicit/env/repo/default/operator) and optional source path."""

    profile: ReviewProfile
    source_kind: str
    source_path: Path | None = None

    @property
    def digest(self) -> str:
        return self.profile.digest

    @property
    def name(self) -> str:
        return self.profile.name


def _resolved_file(path: Path, source_kind: str) -> ResolvedProfile:
    try:
        text = path.read_text(encoding="utf-8")
    except OSError as exc:
        raise ProfileError(f"cannot read profile file (reason: {exc})", str(path)) from exc
    return ResolvedProfile(parse_profile(text, source=str(path)), source_kind, path)


def _guard_repo_path(path: Path, repo_root: Path | None) -> Path:
    """Confine an untrusted repository-configured path beneath repo_root (default cwd), after resolving it."""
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
    """Resolve CLI path, environment, confined ``review_profile`` repository policy, then packaged default."""
    if explicit_path is not None:
        return _resolved_file(Path(explicit_path), "explicit")
    env_value = (os.environ if env is None else env).get("DAYDREAM_REVIEW_PROFILE")
    if env_value:
        return _resolved_file(Path(env_value), "env")
    if repo_path is not None:
        return _resolved_file(_guard_repo_path(Path(repo_path), repo_root), "repo")
    return ResolvedProfile(build_default_profile(), "default")
