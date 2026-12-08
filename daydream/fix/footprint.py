"""Normalized edit authorization and its ordered audit events for one accepted fix cycle.

The run union applies only after parallel work joins; each mutating fix group gets the
exact union of its own items through :meth:`AuthorizedFixFootprint.group_paths`.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field, replace
from typing import TYPE_CHECKING, Any, Literal

from daydream.repository_paths import (
    InvalidRepositoryFilePath,
    canonicalize_repository_file_path,
    git_observed_path_is_confined,
    strip_dot_slash,
)

if TYPE_CHECKING:
    from pathlib import Path

type FixFootprintAction = Literal[
    "authorize", "approve_generated", "approve_scope", "rejected_retarget", "restore", "remove", "stage", "reject",
]
type FixFootprintOrigin = Literal[
    "reviewed", "primary", "related", "generated", "guard", "retarget", "staging", "scope_request",
]


def _byte_order(path: str) -> bytes:
    return path.encode("utf-8", errors="surrogateescape")


@dataclass(frozen=True, kw_only=True)
class FixFootprintEvent:
    """One ordered authorization or enforcement decision; ``model`` paths came from model text."""

    action: FixFootprintAction
    path: str
    origin: FixFootprintOrigin
    phase: str
    reason: str
    round_number: int | None = None
    item_uid: str | None = None
    path_kind: Literal["model", "git"] = "git"
    sequence: int = 0


def _item_paths(repo: Path, item: dict[str, Any]) -> tuple[str, str, tuple[str, ...]]:
    """Validate one canonical item's uid, Git-observed primary path and model-grammar related paths."""
    uid, primary, related = item.get("item_uid"), item.get("file"), item.get("related_files") or []
    if not isinstance(uid, str) or not uid:
        raise ValueError("fix footprint requires unique non-empty item_uid values")
    if not isinstance(primary, str) or not git_observed_path_is_confined(repo, primary):
        raise InvalidRepositoryFilePath("invalid repository file path")
    if not isinstance(related, list):
        raise InvalidRepositoryFilePath("invalid repository file path")
    return uid, primary, tuple(canonicalize_repository_file_path(repo, value) for value in related)


@dataclass
class AuthorizedFixFootprint:
    """Run-wide and per-item edit authorization; ``policy_revision`` counts real widenings."""

    run_allowed_paths: frozenset[str]
    policy_revision: int = 1
    _item_paths: dict[str, frozenset[str]] = field(default_factory=dict, repr=False)
    _item_primary: dict[str, str] = field(default_factory=dict, repr=False)
    _events: list[FixFootprintEvent] = field(default_factory=list, repr=False)

    @classmethod
    def build(cls, repo: Path, reviewed_paths: set[str], items: list[dict[str, Any]]) -> AuthorizedFixFootprint:
        """Fail closed: reviewed paths and item targets keep their native Git spelling but must be confined."""
        footprint = cls(run_allowed_paths=frozenset())
        for path in sorted({strip_dot_slash(path) for path in reviewed_paths}, key=_byte_order):
            if not git_observed_path_is_confined(repo, path):
                raise InvalidRepositoryFilePath("invalid reviewed repository path")
            footprint._append(FixFootprintEvent(action="authorize", path=path, origin="reviewed",
                                                phase="initialization", reason="path is part of the reviewed change"))
        for item in items:
            uid, primary, related = _item_paths(repo, item)
            if uid in footprint._item_paths:
                raise ValueError("fix footprint requires unique non-empty item_uid values")
            footprint._item_paths[uid] = frozenset({primary, *related})
            footprint._item_primary[uid] = primary
            footprint._append(FixFootprintEvent(action="authorize", path=primary, origin="primary", item_uid=uid,
                                                phase="initialization", reason="finding primary path"))
            for path in related:
                footprint._append(FixFootprintEvent(action="authorize", path=path, origin="related", item_uid=uid,
                                                    path_kind="model", phase="initialization",
                                                    reason="finding related path"))
        footprint.run_allowed_paths = frozenset(
            {event.path for event in footprint._events if event.action == "authorize"})
        return footprint

    @property
    def events(self) -> tuple[FixFootprintEvent, ...]:
        return tuple(self._events)

    def item_paths(self, item_uid: str) -> frozenset[str]:
        """The exact edit paths authorized to one durable item identity."""
        try:
            return self._item_paths[item_uid]
        except KeyError as exc:
            raise ValueError("unknown fix-footprint item_uid") from exc

    def group_paths(self, items: list[dict[str, Any]]) -> frozenset[str]:
        """The exact union for one dispatched item group."""
        return frozenset(path for item in items for path in self.item_paths(item["item_uid"]))

    def accept_retarget(self, repo: Path, item_uid: str, candidate: object, *, round_number: int) -> str | None:
        """Accept a verifier's retarget only when it names a path already authorized to this item."""
        try:
            path = canonicalize_repository_file_path(repo, candidate)
        except InvalidRepositoryFilePath:
            path, reason = self._item_primary[item_uid], "retarget path is invalid; original target retained"
        else:
            if path in self.item_paths(item_uid):
                self._append(FixFootprintEvent(
                    action="authorize", path=path, origin="retarget", item_uid=item_uid, path_kind="model",
                    phase="fix", round_number=round_number,
                    reason="retarget selected an existing item-authorized path; policy unchanged"))
                return path
            reason = "retarget is outside the item's authorized paths; original target retained"
        self._append(FixFootprintEvent(action="rejected_retarget", path=path, origin="retarget", item_uid=item_uid,
                                       path_kind="model", phase="fix", round_number=round_number, reason=reason))
        return None

    def widen(self, repo: Path, event: FixFootprintEvent) -> None:
        """Canonicalize ``event.path`` and add it to the run union once, bumping the policy revision."""
        path = canonicalize_repository_file_path(repo, event.path)
        if path in self.run_allowed_paths:
            return
        self.run_allowed_paths = self.run_allowed_paths | {path}
        self.policy_revision += 1
        self._append(replace(event, path=path, path_kind="model"))

    def record(self, event: FixFootprintEvent) -> None:
        """Record a decision about an exact Git-observed path."""
        self._append(event)

    def audit_payload(self, session_id: str, evidence_key: dict[str, object]) -> dict[str, object]:
        """The complete session-bound JSON audit."""
        return {
            "session_id": session_id,
            "policy_revision": self.policy_revision,
            "run_allowed_paths": sorted(self.run_allowed_paths, key=_byte_order),
            "item_paths": {uid: sorted(paths, key=_byte_order) for uid, paths in sorted(self._item_paths.items())},
            "events": [asdict(event) for event in self._events],
            "evidence_key": evidence_key,
        }

    def _append(self, event: FixFootprintEvent) -> None:
        self._events.append(replace(event, sequence=len(self._events) + 1))
