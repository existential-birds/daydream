"""Shared atomic JSON/byte writers and tolerant, schema-aware model-output JSON extraction."""

from __future__ import annotations

import json
import os
import re
import tempfile
import threading
from collections.abc import Callable, Iterator
from contextlib import suppress
from dataclasses import dataclass
from pathlib import Path
from typing import cast

from pydantic import JsonValue

JsonSchema = dict[str, JsonValue]
"""A strict structured-output schema, as ``output_schema.strict_model_schema`` renders it."""

_UMASK_LOCK = threading.Lock()


def _fsync_directory(path: Path) -> None:
    """Fsync a directory to persist a published rename."""
    fd = os.open(path, os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def umask_derived_mode() -> int:
    """Return 0o666 & ~umask; /proc avoids the serialized read-and-restore fallback."""
    with suppress(OSError, ValueError, StopIteration):
        status = Path("/proc/self/status").read_bytes().splitlines()
        return 0o666 & ~int(next(line for line in status if line.startswith(b"Umask:")).split()[1], 8)
    with _UMASK_LOCK:
        current = os.umask(0)
        os.umask(current)
    return 0o666 & ~current


def _publish_staged(path: Path, tmp: Path, *, dir_fsync: bool, mode: int | None) -> None:
    """Rename a staged temp into ``path``; remove it if publication fails."""
    try:
        tmp.replace(path)
        if mode is not None:
            path.chmod(mode)
        if dir_fsync:
            _fsync_directory(path.parent)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise


def _stage_bytes(path: Path, content: bytes, *, fsync: bool, mode: int | None) -> Path:
    """Write ``content`` to a fresh sibling temp of ``path``, creating parents, and return the temp."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, name = tempfile.mkstemp(dir=path.parent, suffix=".tmp")
    tmp = Path(name)
    try:
        with os.fdopen(fd, "wb") as stream:
            stream.write(content)
            stream.flush()
            if fsync:
                os.fsync(stream.fileno())
        if mode is not None:
            tmp.chmod(mode)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise
    return tmp


def atomic_write_bytes(
    path: Path, content: bytes, *, fsync: bool = True, dir_fsync: bool = False, mode: int | None = None
) -> None:
    """Publish bytes through an exclusive sibling temp and atomic rename.

    fsync flushes staged bytes; mode chmods both temp and final path; dir_fsync persists the rename."""
    _publish_staged(path, _stage_bytes(path, content, fsync=fsync, mode=mode), dir_fsync=dir_fsync, mode=mode)


def atomic_write_json(
    path: Path,
    data: object,
    *,
    sort_keys: bool = False,
    default: Callable[[object], object] | None = None,
    trailing_newline: bool = False,
) -> None:
    """Serialize indented JSON, optionally add a newline, and publish via atomic_write_bytes."""
    text = json.dumps(data, indent=2, sort_keys=sort_keys, default=default) + ("\n" if trailing_newline else "")
    atomic_write_bytes(path, text.encode("utf-8"))


def canonical_json(payload: object) -> str:
    return json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def read_json_object(path: Path) -> dict[str, object]:
    """Read an object; absent, unreadable, undecodable or non-object data yields {}."""
    try:
        loaded = json.loads(path.read_text(encoding="utf-8"))
    except OSError, ValueError:
        return {}
    return loaded if isinstance(loaded, dict) else {}


def string_list(value: object) -> list[str]:
    """Return the non-empty strings in *value*, or ``[]`` when it is not a list."""
    return [item for item in value if isinstance(item, str) and item] if isinstance(value, list) else []


# --- Strict-schema validation over the keyword subset ``strict_model_schema`` emits. ---

_TYPES: dict[str, Callable[[object], bool]] = {
    "object": lambda v: isinstance(v, dict),
    "array": lambda v: isinstance(v, list),
    "string": lambda v: isinstance(v, str),
    "boolean": lambda v: isinstance(v, bool),
    "null": lambda v: v is None,
    "number": lambda v: isinstance(v, int | float) and not isinstance(v, bool),
    "integer": lambda v: (isinstance(v, int) and not isinstance(v, bool)) or (isinstance(v, float) and v.is_integer()),
}


def _same(value: object, candidate: object) -> bool:
    return value == candidate and isinstance(value, bool) == isinstance(candidate, bool)


def _leaf(applies: str | None, ok: Callable[[object, object], bool]) -> Callable[[object, object], bool]:
    return lambda value, rule: (applies is not None and not _TYPES[applies](value)) or ok(value, rule)


def _items(value: object, rule: object) -> bool:
    return not isinstance(value, list) or all(validates_schema(item, cast("JsonSchema", rule)) for item in value)


_CHECKS: dict[str, Callable[[object, object], bool]] = {
    "type": _leaf(None, lambda v, r: any(_TYPES[str(t)](v) for t in (r if isinstance(r, list) else [r]))),
    "enum": _leaf(None, lambda v, r: any(_same(v, c) for c in cast("list[object]", r))),
    "const": _leaf(None, _same),
    "pattern": _leaf("string", lambda v, r: re.search(cast("str", r), cast("str", v)) is not None),
    "minLength": _leaf("string", lambda v, r: len(cast("str", v)) >= cast("int", r)),
    "maxLength": _leaf("string", lambda v, r: len(cast("str", v)) <= cast("int", r)),
    "minItems": _leaf("array", lambda v, r: len(cast("list[object]", v)) >= cast("int", r)),
    "maxItems": _leaf("array", lambda v, r: len(cast("list[object]", v)) <= cast("int", r)),
    "minimum": _leaf("number", lambda v, r: cast("float", v) >= cast("float", r)),
    "maximum": _leaf("number", lambda v, r: cast("float", v) <= cast("float", r)),
    "exclusiveMinimum": _leaf("number", lambda v, r: cast("float", v) > cast("float", r)),
    "exclusiveMaximum": _leaf("number", lambda v, r: cast("float", v) < cast("float", r)),
    "multipleOf": _leaf("number", lambda v, r: cast("float", v) % cast("float", r) == 0),
    "anyOf": lambda v, r: any(validates_schema(v, branch) for branch in cast("list[JsonSchema]", r)),
    "items": _items,
    # Annotations, and object keywords that ``_valid_object`` checks once per object.
    **dict.fromkeys(
        ("properties", "required", "additionalProperties", "title", "description", "default", "format"),
        lambda _v, _r: True,
    ),
}


def _valid_object(value: dict[str, object], schema: JsonSchema) -> bool:
    properties = cast("dict[str, JsonSchema]", schema.get("properties", {}))
    if not set(cast("list[str]", schema.get("required", []))) <= value.keys():
        return False
    extra = schema.get("additionalProperties", True)
    rules = ((properties.get(name, extra), child) for name, child in value.items())
    return all(
        rule is not False and (not isinstance(rule, dict) or validates_schema(child, rule)) for rule, child in rules
    )


def validates_schema(value: object, schema: JsonSchema) -> bool:
    """Return whether ``value`` validates against ``schema`` (the strict full gate).

    An unsupported schema keyword fails closed with ``ValueError``."""
    if unsupported := schema.keys() - _CHECKS.keys():
        raise ValueError(f"unsupported output schema keyword {sorted(unsupported)[0]!r}")
    if not all(_CHECKS[key](value, rule) for key, rule in schema.items()):
        return False
    return not isinstance(value, dict) or _valid_object(value, schema)


@dataclass(frozen=True)
class SchemaAwareSelection:
    """One schema-aware extraction decision: the selected candidate (None when nothing was accepted)
    and the number of decoded spans considered."""

    value: object
    candidate_count: int


Candidate = tuple[int, object, int]
"""``(start, value, span length)`` of one decodable JSON span."""


def _strip_json_fences(text: str) -> str:
    """Strip whitespace and a surrounding markdown fence (with any language tag)."""
    cleaned = text.strip()
    if not cleaned.startswith("```"):
        return cleaned
    lines = cleaned.split("\n")[1:]
    if lines and lines[-1].strip() == "```":
        lines = lines[:-1]
    return "\n".join(lines).strip()


def _spans(cleaned: str, opener: str) -> Iterator[Candidate]:
    """Every decodable span starting at ``opener``; a parsed span's smaller children are skipped."""
    decoder = json.JSONDecoder()
    start = cleaned.find(opener)
    while start != -1:
        try:
            parsed, end = decoder.raw_decode(cleaned, start)
        except ValueError:
            end = start + 1  # Invalid or unbalanced: a nested span may still be valid JSON.
        else:
            yield start, parsed, end - start
        start = cleaned.find(opener, end)


def _json_candidates(text: str) -> list[Candidate]:
    """The whole fence-stripped text when it parses, then every ``{``/``[`` span, deduplicated."""
    cleaned = _strip_json_fences(text)
    if not cleaned:
        return []
    candidates: list[Candidate] = []
    with suppress(ValueError):
        candidates.append((0, json.loads(cleaned), len(cleaned)))
    for opener in "{[":
        candidates.extend(span for span in _spans(cleaned, opener) if span not in candidates)
    return candidates


def _largest_span(candidates: list[Candidate]) -> Candidate:
    """The longest candidate; a tie goes to the earlier slot, so objects beat equal arrays."""
    return max(candidates, key=lambda item: item[2])


def extract_json(text: str) -> object:
    """Decode stripped/fence-unwrapped JSON, else return the largest valid object/array, else None.

    The largest span favors structured output over incidental prose brackets such as metadata["sender"]."""
    candidates = _json_candidates(text)
    return _largest_span(candidates)[1] if candidates else None


Accept = Callable[[object, JsonSchema], bool]


def extract_json_by_schema(
    text: str, *, schema: JsonSchema, accept: Accept, require_complete_root: bool = False
) -> SchemaAwareSelection:
    """Return the *last* candidate in document order that ``accept`` admits.

    Selection is schema-driven rather than size-driven, so a trailing empty result outranks
    a larger incidental object. ``require_complete_root`` admits only complete outer spans.
    """
    if require_complete_root:
        return _complete_envelope(text, schema, accept)
    candidates = _json_candidates(text)
    for _, value, _ in sorted(candidates, key=lambda item: item[0], reverse=True):
        if accept(value, schema):
            return SchemaAwareSelection(value, len(candidates))
    return SchemaAwareSelection(None, len(candidates))


_OPENING_FENCE = re.compile(r"```(?:json)?[ \t]*\r?\n")
_CLOSING_FENCE = re.compile(r"```[ \t]*(?:\r?\n|$)")
_STRUCTURE = re.compile(r"```|[{}\[\]]")
_MAX_ROOTS = 128


def _scan_roots(text: str) -> tuple[list[object], bool]:
    """Decode complete outer spans; report whether the packaging around them was well formed."""
    decoder = json.JSONDecoder()
    roots: list[object] = []
    cursor, fenced = 0, False
    while (token := _STRUCTURE.search(text, cursor)) is not None:
        cursor = token.start()
        fence = (_CLOSING_FENCE if fenced else _OPENING_FENCE).match(text, cursor)
        if fence is not None:
            fenced, cursor = not fenced, fence.end()
            continue
        if token.group() in {"```", "]", "}"} or len(roots) >= _MAX_ROOTS:
            return roots, False
        try:
            root, cursor = decoder.raw_decode(text, cursor)
        except ValueError, RecursionError:
            return roots, False
        roots.append(root)
    return roots, not fenced


def _admitted_roots(roots: list[object], schema: JsonSchema, accept: Accept) -> tuple[list[object], bool]:
    """Accepted roots (or a lone wrapper's child) and whether any schema-shaped root was rejected."""
    fields = set(cast("dict[str, object]", schema.get("properties", {}))) | set(
        cast("list[str]", schema.get("required", []))
    )
    accepted: list[object] = []
    invalid = False
    for root in roots:
        if accept(root, schema):
            accepted.append(root)
        elif isinstance(root, dict) and fields.intersection(root):
            invalid = True
        elif isinstance(root, dict) and len(root) == 1 and accept(child := next(iter(root.values())), schema):
            accepted.append(child)
    return accepted, invalid


def _complete_envelope(text: str, schema: JsonSchema, accept: Accept) -> SchemaAwareSelection:
    """Consume complete outer spans; malformed packaging never exposes descendants."""
    roots, well_formed = _scan_roots(text)
    if not well_formed:
        return SchemaAwareSelection(None, len(roots))
    accepted, invalid = _admitted_roots(roots, schema, accept)
    return SchemaAwareSelection(accepted[0] if len(accepted) == 1 and not invalid else None, len(roots))
