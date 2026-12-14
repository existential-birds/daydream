"""Host-supplied repository rules: validation, named limits, digest and per-dispatch glob scoping."""

from __future__ import annotations

import hashlib
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import PurePosixPath
from typing import TYPE_CHECKING, Annotated, Self, TypeIs

from pydantic import Field, field_validator, model_validator

from daydream.json_utils import canonical_json
from daydream.repo_config import StrictModel

if TYPE_CHECKING:
    from collections.abc import Collection

REPOSITORY_RULE_ID_MAX_CHARS = 64
REPOSITORY_RULE_ID_PATTERN = r"^[A-Za-z0-9_-]{1,64}$"
REPOSITORY_RULE_STATEMENT_MAX_CHARS = 1_000
REPOSITORY_RULES_MAX_COUNT = 64
REPOSITORY_RULES_MAX_TOTAL_BYTES = 16 * 1024
REPOSITORY_RULE_MAX_SCOPE_GLOBS = 32
REPOSITORY_RULE_SCOPE_GLOB_MAX_CHARS = 256
REPOSITORY_RULES_LINE = "Repository rules (JSON array): "

# Tab and line feed are the allowed C0 controls; the rest are C0/C1 controls, line separators, Bidi_Control,
# lone surrogates, the byte-order mark and tag characters.
REFUSED_TEXT_CHARS = re.compile(
    r"(?![\t\n])[\x00-\x1f\x7f-\x9f\u2028\u2029\u061c\u200e\u200f\u202a-\u202e"
    r"\u2066-\u2069\ud800-\udfff\ufeff\U000e0000-\U000e007f]"
)
_RULE_ID_RE = re.compile(REPOSITORY_RULE_ID_PATTERN)
_RULE_KEYS = frozenset({"id", "statement", "scope"})

type RuleId = Annotated[
    str,
    Field(min_length=1, max_length=REPOSITORY_RULE_ID_MAX_CHARS, pattern=REPOSITORY_RULE_ID_PATTERN),
]


def valid_rule_id(value: object) -> bool:
    """Whether *value* is a legal ASCII repository rule identifier (1..64 chars of ``[A-Za-z0-9_-]``)."""
    return type(value) is str and bool(_RULE_ID_RE.fullmatch(value))


def _is_sequence(value: object) -> TypeIs[Sequence[object]]:
    return isinstance(value, Sequence) and not isinstance(value, (str, bytes, bytearray))


def _validate_rule_id(value: object, *, label: str) -> str:
    if not valid_rule_id(value):
        raise ValueError(f"{label} must be 1 to {REPOSITORY_RULE_ID_MAX_CHARS} characters of [A-Za-z0-9_-]")
    assert isinstance(value, str)
    return value


def _check_text(value: object, *, max_chars: int, label: str) -> str:
    if type(value) is not str:
        raise ValueError(f"{label} must be a string")
    if len(value) > max_chars:
        raise ValueError(f"{label} exceeds {max_chars} characters: {len(value)}")
    if match := REFUSED_TEXT_CHARS.search(value):
        raise ValueError(f"{label} contains refused character U+{ord(match[0]):04X} at index {match.start()}")
    return value


def _validate_statement(value: object, *, label: str) -> str:
    text = _check_text(value, max_chars=REPOSITORY_RULE_STATEMENT_MAX_CHARS, label=label)
    if not text.strip():
        raise ValueError(f"{label} must be non-blank")
    return text


def _validate_scope_glob(value: object, *, label: str) -> str:
    glob = _check_text(value, max_chars=REPOSITORY_RULE_SCOPE_GLOB_MAX_CHARS, label=label)
    if any(ch in "\r\n\t" for ch in glob):
        raise ValueError(f"{label} must not contain control or line-break characters")
    if not glob.strip() or glob.startswith("/") or "\\" in glob:
        raise ValueError(f"{label} must be a non-blank relative POSIX path glob")
    if any(part in {"", ".."} for part in glob.split("/")):
        raise ValueError(f"{label} must not contain empty or parent-traversal segments")
    return glob


def _validate_scope(value: object, *, label: str) -> tuple[str, ...]:
    if not _is_sequence(value):
        raise ValueError(f"{label} must be a list of path globs")
    if len(value) > REPOSITORY_RULE_MAX_SCOPE_GLOBS:
        raise ValueError(f"{label} exceeds {REPOSITORY_RULE_MAX_SCOPE_GLOBS} path globs: {len(value)}")
    return tuple(_validate_scope_glob(glob, label=f"{label}[{i}]") for i, glob in enumerate(value))


class RepositoryRule(StrictModel):
    """One host-supplied accepted repository convention, scoped by optional path globs."""

    id: RuleId
    statement: Annotated[str, Field(min_length=1, max_length=REPOSITORY_RULE_STATEMENT_MAX_CHARS)]
    scope: tuple[str, ...] = ()

    @field_validator("scope", mode="before")
    @classmethod
    def _coerce_scope(cls, value: object) -> tuple[str, ...]:
        return _validate_scope(value, label="repository_rule.scope")

    @model_validator(mode="after")
    def _check_fields(self) -> Self:
        _validate_rule_id(self.id, label="repository_rule.id")
        _validate_statement(self.statement, label="repository_rule.statement")
        _validate_scope(self.scope, label="repository_rule.scope")
        return self

    def matches_file(self, path: str) -> bool:
        """Whether this rule applies to *path* (an empty scope matches every repository file)."""
        return not self.scope or any(PurePosixPath(path).full_match(glob, case_sensitive=True) for glob in self.scope)

    def matches_any(self, files: Collection[str]) -> bool:
        """Whether this rule applies to at least one file in *files*."""
        return bool(files) and (not self.scope or any(self.matches_file(path) for path in files))

    def to_wire(self) -> dict[str, str | list[str]]:
        """Canonical model-facing representation ``{id, statement, scope}``."""
        return {"id": self.id, "statement": self.statement, "scope": list(self.scope)}


type RepositoryRuleInput = RepositoryRule | Mapping[str, object]


@dataclass(frozen=True)
class RepositoryRules:
    """Validated repository rules; raw statements stay out of repr, sealed settings and evidence."""

    rules: tuple[RepositoryRule, ...] = field(repr=False)
    total_bytes: int
    sha256: str
    ids: frozenset[str]

    @classmethod
    def from_rules(cls, rules: tuple[RepositoryRule, ...]) -> RepositoryRules:
        encoded = canonical_json([rule.to_wire() for rule in rules]).encode("utf-8")
        return cls(
            rules=rules,
            total_bytes=len(encoded),
            sha256=hashlib.sha256(encoded).hexdigest(),
            ids=frozenset(rule.id for rule in rules),
        )

    @property
    def descriptor(self) -> dict[str, int | str]:
        """Content-free sealed descriptor holding count, byte size and SHA-256, never statements."""
        return {"count": len(self.rules), "bytes": self.total_bytes, "sha256": self.sha256}

    def wire_payload(self) -> list[dict[str, str | list[str]]]:
        """Model-facing JSON array of ``{id, statement, scope}`` entries in caller order."""
        return [rule.to_wire() for rule in self.rules]

    def for_files(self, files: Collection[str]) -> RepositoryRules | None:
        """Subset of rules whose scope matches at least one path in *files*, or ``None`` if empty."""
        matched = tuple(rule for rule in self.rules if rule.matches_any(files))
        return None if not matched else RepositoryRules.from_rules(matched)

    def recorded(self, system_prompt: str) -> str:
        """Replace the single repository-rules line with a withheld marker; fail closed to the marker alone."""
        marker = f"{REPOSITORY_RULES_LINE}[withheld: {len(self.rules)} rules, sha256 {self.sha256}]"
        lines = system_prompt.split("\n")
        matches = [index for index, line in enumerate(lines) if line.startswith(REPOSITORY_RULES_LINE)]
        if len(matches) != 1:
            return marker
        lines[matches[0]] = marker
        return "\n".join(lines)


def _coerce_rule(item: object, *, index: int) -> RepositoryRule:
    prefix = f"repository_rules[{index}]"
    if isinstance(item, RepositoryRule):
        _validate_rule_id(item.id, label=f"{prefix}.id")
        _validate_statement(item.statement, label=f"{prefix}.statement")
        _validate_scope(item.scope, label=f"{prefix}.scope")
        return item
    if not isinstance(item, Mapping):
        raise ValueError(  # noqa: TRY004 -- public contract
            f"{prefix} must be a RepositoryRule or {{id, statement, scope}} mapping"
        )
    if set(item.keys()) != _RULE_KEYS:
        raise ValueError(f"{prefix} must contain exactly id, statement, and scope")
    return RepositoryRule(
        id=_validate_rule_id(item["id"], label=f"{prefix}.id"),
        statement=_validate_statement(item["statement"], label=f"{prefix}.statement"),
        scope=_validate_scope(item["scope"], label=f"{prefix}.scope"),
    )


def validate_repository_rules(value: object) -> RepositoryRules | None:
    """Validate host-supplied repository rules before source preparation or any model call.

    ``None`` and empty sequences count as absent. Non-sequences, malformed entries, duplicate ids,
    refused characters and count/length/byte limit violations raise ``ValueError`` without quoting
    untrusted text.
    """
    if value is None:
        return None
    if not _is_sequence(value):
        raise ValueError("repository_rules must be a sequence of repository rules")
    if not value:
        return None
    if len(value) > REPOSITORY_RULES_MAX_COUNT:
        raise ValueError(f"repository_rules exceeds {REPOSITORY_RULES_MAX_COUNT} rules: {len(value)}")
    rules: list[RepositoryRule] = []
    seen_ids: set[str] = set()
    for index, item in enumerate(value):
        rule = _coerce_rule(item, index=index)
        if rule.id in seen_ids:
            raise ValueError(f"repository_rules contains duplicate id {rule.id!r}")
        seen_ids.add(rule.id)
        rules.append(rule)
    validated = RepositoryRules.from_rules(tuple(rules))
    if validated.total_bytes > REPOSITORY_RULES_MAX_TOTAL_BYTES:
        raise ValueError(
            f"repository_rules exceeds {REPOSITORY_RULES_MAX_TOTAL_BYTES} UTF-8 bytes: {validated.total_bytes}"
        )
    return validated
