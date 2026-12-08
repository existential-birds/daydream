"""Audit partitions, their stack-homogeneous groups, and the coverage ledger.

Every file has one primary owner group, so agent budgets count only the files it audits.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, Any

from daydream_improve.detection import GENERIC_STACK

if TYPE_CHECKING:
    from collections.abc import Iterator, Sequence

    from daydream_improve.services import Service


@dataclass(frozen=True)
class Partition:
    """A bounded, disjoint file slice named for its service or directory; root ``.`` is residue."""

    name: str
    root: str
    service: str | None
    files: tuple[str, ...]


@dataclass(frozen=True)
class PartitionGroup:
    """A stack-homogeneous bundle of owned partition slices for one audit agent."""

    name: str
    stack: str
    partitions: tuple[Partition, ...]

    @property
    def primary_files(self) -> tuple[str, ...]:
        return tuple(sorted(path for partition in self.partitions for path in partition.files))

    @property
    def roots(self) -> tuple[str, ...]:
        return tuple(sorted(partition.root for partition in self.partitions))


def _split(root: str, files: Sequence[str], limit: int) -> list[tuple[str, tuple[str, ...]]]:
    """Split one subtree by child directory until each chunk fits; a flat oversized directory stays whole."""
    children: dict[str, list[str]] = defaultdict(list)
    direct: list[str] = []
    for path in sorted(files):
        head, separator, _ = path[len(root) + 1:].partition("/") if root else path.partition("/")
        (children[head] if separator else direct).append(path)
    if len(files) <= limit or not children:
        return [(root, tuple(sorted(files)))]
    chunks = [(root, tuple(direct))] if direct else []
    for child in sorted(children):
        chunks.extend(_split(f"{root}/{child}" if root else child, children[child], limit))
    return chunks


def _owner(path: str, ordered: Sequence[Service]) -> tuple[str, str | None] | None:
    """The deepest service root owning ``path``, else its top directory; ``None`` for root-level residue."""
    for service in ordered:
        root = service.root.as_posix()
        if root == "." or path.startswith(f"{root}/"):
            return root, service.name
    top, separator, _ = path.partition("/")
    return (top, None) if separator else None


def _chunks(base: str, service: str | None, paths: list[str], limit: int) -> Iterator[Partition]:
    """One owner's bounded chunks, named by service and relative subtree, else by directory."""
    for chunk, files in _split(base, paths, limit):
        relative = chunk[len(base):].lstrip("/")
        name = (f"{service}/{relative}" if relative else service) if service else chunk
        yield Partition(name, chunk or ".", service, files)


def build_partitions(files: Sequence[str], services: Sequence[Service], *, limit: int) -> list[Partition]:
    """Cover every file once: the deepest service root owns it, else its top directory, else residue."""
    ordered = sorted(services, key=lambda service: -len(service.root.parts))
    owned: dict[tuple[str, str | None], list[str]] = defaultdict(list)
    residue: list[str] = []
    for path in sorted(set(files)):
        owner = _owner(path, ordered)
        (residue if owner is None else owned[owner]).append(path)
    partitions = [partition for (root, service), paths in sorted(owned.items(), key=lambda item: item[0][0])
                  for partition in _chunks("" if root == "." else root, service, paths, limit)]
    return [*partitions, *([Partition("residue", ".", None, tuple(residue))] if residue else [])]


def group_partitions(partitions: Sequence[Partition], stack_of: dict[str, str], *, limit: int,
                     max_groups: int | None) -> tuple[list[PartitionGroup], list[tuple[Partition, str]]]:
    """Pack stack slices first-fit in sibling order; past ``max_groups`` the smallest bins are omitted."""
    slices: dict[str, list[Partition]] = defaultdict(list)
    for partition in partitions:
        by_stack: dict[str, list[str]] = defaultdict(list)
        for path in partition.files:
            by_stack[stack_of.get(path, GENERIC_STACK)].append(path)
        for stack, paths in by_stack.items():
            slices[stack].append(replace(partition, files=tuple(paths)))
    bins: list[tuple[str, list[Partition]]] = []
    for stack in sorted(slices):
        stack_bins: list[list[Partition]] = []
        for part in sorted(slices[stack], key=lambda item: (item.root.rpartition("/")[0], -len(item.files))):
            target = next((members for members in stack_bins
                           if sum(len(member.files) for member in members) + len(part.files) <= limit), None)
            if target is None:
                stack_bins.append(target := [])
            target.append(part)
        bins.extend((stack, members) for members in stack_bins)
    by_size = sorted(range(len(bins)), key=lambda i: -sum(len(part.files) for part in bins[i][1]))
    keep = set(by_size[:max_groups] if max_groups else by_size)
    groups = [PartitionGroup(f"group-{number:02d}", stack, tuple(sorted(members, key=lambda part: part.name)))
              for number, (stack, members) in enumerate((bins[i] for i in sorted(keep)), start=1)]
    return groups, [(part, bins[i][0]) for i in range(len(bins)) if i not in keep for part in bins[i][1]]


@dataclass(frozen=True)
class Coverage:
    """Owned files per partition, the audit groups, and the slices the group ceiling omitted."""

    partitions: tuple[Partition, ...]
    groups: tuple[PartitionGroup, ...]
    omitted: tuple[tuple[Partition, str], ...] = ()

    def ledger(self, categories: Sequence[str] = (), failures: dict[str, str] | None = None,
               submodules: dict[str, str] | None = None) -> dict[str, Any]:
        """Planned before dispatch; afterwards a group is audited only if every category succeeded."""
        failures = failures or {}
        groups = [self._group_entry(group, categories, failures) for group in self.groups]
        incomplete = [entry for partition in self.partitions
                      if (entry := self._incomplete_entry(partition, groups)) is not None]
        return {"artifact_type": "daydream.improve-coverage", "stage": "audited" if categories else "planned",
                "categories_run": list(categories), "groups": groups, "incomplete": incomplete,
                "failed_assignments": dict(sorted(failures.items())),
                "unavailable_submodule_contents": [{"path": path, "commit": commit} for path, commit
                                                   in sorted((submodules or {}).items())]}

    @staticmethod
    def _group_entry(group: PartitionGroup, categories: Sequence[str], failures: dict[str, str]) -> dict[str, Any]:
        failed = [category for category in categories if f"{category}:{group.name}" in failures]
        status = "planned" if not categories else "failed" if len(failed) == len(categories) else (
            "partial" if failed else "audited")
        return {"name": group.name, "stack": group.stack, "file_count": len(group.primary_files),
                "primary_files": list(group.primary_files), "status": status, "failed_categories": failed,
                "partitions": [part.name for part in group.partitions]}

    def _incomplete_entry(self, partition: Partition, groups: list[dict[str, Any]]) -> dict[str, Any] | None:
        omitted = [stack for part, stack in self.omitted if part.name == partition.name]
        failed = [entry["name"] for entry in groups
                  if entry["failed_categories"] and partition.name in entry["partitions"]]
        if not (omitted or failed):
            return None
        reason = "group-ceiling-and-failed" if omitted and failed else "group-ceiling" if omitted else "group-failed"
        return {"partition": partition.name, "root": partition.root, "file_count": len(partition.files),
                "reason": reason, "omitted_stacks": omitted, "failed_groups": failed}
