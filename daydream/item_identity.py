"""Host-assigned durable identities and provenance for merged review items.

Item UIDs survive display renumbering; source UID lists name the pre-merge records an item
derives from. Content fingerprints identify similar defects, whereas these UIDs identify
particular records/items.
"""

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from collections.abc import Iterable, Mapping, MutableMapping, Sequence

    from pydantic import JsonValue


def _uid(item: Mapping[str, object], key: str) -> str:
    value = item.get(key)
    return value if isinstance(value, str) else ""


def stamp_item_uids(items: Sequence[MutableMapping[str, JsonValue]]) -> None:
    """Stamp missing ``item:<n>`` identities in place, preserving existing ones and skipping collisions."""
    taken = {uid for item in items if (uid := _uid(item, "item_uid"))}
    ordinal = 0
    for item in items:
        if _uid(item, "item_uid"):
            continue
        ordinal += 1
        while f"item:{ordinal}" in taken:
            ordinal += 1
        taken.add(uid := f"item:{ordinal}")
        item["item_uid"] = uid


def union_source_uids(*uid_groups: Iterable[object]) -> list[str]:
    """Combine UID iterables in first-seen order, ignoring empty/non-string values."""
    return list(dict.fromkeys(uid for group in uid_groups for uid in group if isinstance(uid, str) and uid))


def item_source_uids(item: Mapping[str, object]) -> list[str]:
    """Nonempty source_uids in first-seen order, else the item's own pre-merge ``uid``.

    Host-appended items may bypass merging and retain only their pre-merge UID; several items
    may derive from one record, so source UIDs never identify an item."""
    raw = item.get("source_uids")
    own = _uid(item, "uid")
    return (union_source_uids(raw) if isinstance(raw, list) else []) or ([own] if own else [])
