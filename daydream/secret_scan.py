"""Fail-closed secret gate for record egress, sharing credential shapes with live redaction.

Only value-constrained credential shapes refuse egress; name/template heuristics
such as ``SORT_KEY=...`` or ``${API_TOKEN}`` do not identify a credential, and
userinfo made entirely of interpolation slots is a template, not a secret.
"""

from __future__ import annotations

import json
import re
from typing import TYPE_CHECKING

from daydream.credential_patterns import (
    _QUERY_CREDENTIAL_PATTERN,
    _SCP_USERINFO_PATTERN,
    _TOKEN_ONLY_USERINFO_PATTERN,
    _URL_CREDENTIAL_PATTERN,
)
from daydream.redaction import _API_KEY_PATTERN, _JWT_PATTERN, _PEM_KEY_PATTERN

if TYPE_CHECKING:
    from collections.abc import Iterator

_BLOCKING_PATTERNS = (
    _URL_CREDENTIAL_PATTERN, _TOKEN_ONLY_USERINFO_PATTERN, _SCP_USERINFO_PATTERN, _QUERY_CREDENTIAL_PATTERN,
    _PEM_KEY_PATTERN, _API_KEY_PATTERN, _JWT_PATTERN,
)
# Entire {cfg.DB_USER}, {password}, or ${PGPASSWORD} slots are templates.
# Userinfo captures greedily include string quotes/prefixes (e.g. f"{cfg.DB_USER}),
# so absorb those too. Quotes are excluded by RFC 3986; prefix letters require
# a following quote, keeping mixed literal values such as pw{n} blocking.
_PLACEHOLDER_PART_PATTERN = re.compile(r"""(?:[A-Za-z]{0,2}["'`])?\$?\{[^{}]*\}["'`]?""")


def _userinfo_parts(pattern: re.Pattern[str], match: re.Match[str]) -> list[str] | None:
    """Split each userinfo rule's capture into colon-separated parts; None for other rules.

    All three overlapping userinfo rules need this; otherwise the wider token-only
    rule would still block templates accepted by the scheme-bearing rule.
    """
    if pattern is _URL_CREDENTIAL_PATTERN:
        return [match.group(2), match.group(3)]
    if pattern is _TOKEN_ONLY_USERINFO_PATTERN:
        return match.group(0)[len(match.group(1)) :].removesuffix("@").split(":")
    if pattern is _SCP_USERINFO_PATTERN:
        return match.group(1).removesuffix("@").split(":")
    return None


def _has_blocking_match(text: str) -> bool:
    for pattern in _BLOCKING_PATTERNS:
        for match in pattern.finditer(text):
            # Redaction markers are already-safe output, not secrets.
            if "[REDACTED_" in match.group(0):
                continue
            parts = _userinfo_parts(pattern, match)
            if not parts or not all(_PLACEHOLDER_PART_PATTERN.fullmatch(part) for part in parts):
                return True
    return False


def _string_leaves(value: object) -> Iterator[str]:
    if isinstance(value, dict):
        for child in value.values():
            yield from _string_leaves(child)
    elif isinstance(value, list):
        for child in value:
            yield from _string_leaves(child)
    elif isinstance(value, str):
        yield value


def contains_blocking_secret(serialized_json: str) -> bool:
    """Scan decoded JSON string leaves for multiline secrets, and the serialized text for keys."""
    leaves = _string_leaves(json.loads(serialized_json))
    return _has_blocking_match(serialized_json) or any(_has_blocking_match(leaf) for leaf in leaves)
