"""Syntactic guards and framing exemptions for structured credential redaction.

Keeps Daydream's ephemeral anti-prompt-injection host delimiter token and
non-literal code expressions (calls, subscripts, attribute access, templates,
closing quotes, compound code block headers) intact without weakening
fail-closed redaction of real secret literals, API keys, bearer tokens, env
vars, or private keys.
"""

from __future__ import annotations

import re
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from collections.abc import Callable

#: Exact framing prefix emitted by committed-review prompts for per-dispatch nonces.
HOST_TOKEN_FRAMING_PREFIX = "This dispatch's host token: "

_HEX_CHARS = frozenset("0123456789abcdefABCDEF")
_PYTHON_STRING_PREFIXES = frozenset({"f", "r", "b", "u", "fr", "rf", "br", "rb"})
_NON_SECRET_CODE_CONSTANTS = frozenset({"None", "True", "False", "null", "true", "false", "undefined", "nil"})
_PRIMITIVE_TYPE_NAMES = frozenset(
    {"str", "int", "float", "bool", "bytes", "Any", "object", "string", "number", "boolean"}
)
_COLON_EXEMPT_VALUES = _PRIMITIVE_TYPE_NAMES | _NON_SECRET_CODE_CONSTANTS
_PREFIX_EXPR_KEYWORDS = frozenset({"await", "yield", "not", "new", "typeof", "lambda"})
_MAX_LOOKAROUND = 256
_MAX_HOST_PREFIX_LOOKBACK = 32

_CODE_IDENT_CHAIN = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*(?:\??\.[A-Za-z_][A-Za-z0-9_]*)*$")
_ALTERNATING_CASE_PATTERN = re.compile(r"[a-z][A-Z][a-z][A-Z]")
_DIGIT_RUN_PATTERN = re.compile(r"\d+")

# Preceding context before unquoted ``token:`` for Daydream's framing line,
# allowing literal escape sequences (\n/\t/\r) and escaped apostrophes in source.
_HOST_TOKEN_BEFORE_KEY_PATTERN = re.compile(
    r"(?:^|[^A-Za-z0-9_]|\\[ntr])This dispatch(?:'|\\')s host \Z",
    re.IGNORECASE,
)

# Only ephemeral hex nonces or documentation/template placeholders are exempt
# after Daydream's host-token prefix; arbitrary opaque strings still redact.
_HOST_TOKEN_VALUE_PATTERN = re.compile(
    r"^(?:[0-9a-fA-F]{4,64}|<[A-Za-z0-9_.\- ]{1,40}>|\{[A-Za-z_][A-Za-z0-9_.]*(?:![rsa])?\})$"
)

_CLOSING_QUOTE_FOLLOW_PATTERN = re.compile(
    r"[^\S\n\r]*(?:[\r\n#),\]}:;.]|(?:\+|==|!=|<=?|>=?|\?\?|\|\||&&)|$)"
    r"|[^\S\n\r]+(?:in|not|and|or|if|else)(?=[^\S\n\r])"
)
_PREFIX_OPERAND_PATTERN = re.compile(r"[^\S\n\r]+(?=[A-Za-z_(\"'\[\{!~])")
_BINARY_EXPR_TAIL_PATTERN = re.compile(
    r"[^\S\n\r]+(?:\+|-|\*|//?|%|\|\||&&|\?\?|\|)[^\S\n\r]+\S"
)
_TERNARY_EXPR_TAIL_PATTERN = re.compile(r"[^\S\n\r]+if[^\S\n\r]+\S[^\n\r]*?[^\S\n\r]+else[^\S\n\r]+\S")
_LOGICAL_EXPR_TAIL_PATTERN = re.compile(
    r"[^\S\n\r]+(?:or|and)[^\S\n\r]+"
    r"(?:[A-Za-z_][A-Za-z0-9_.]*(?=[(\[.,)\]}#\r\n]|[^\S\n\r]+(?:or|and)\b|$)"
    r"|\"[^\"]*\"|'[^']*'|[\[\(\{])"
)
_TEMPLATE_INTERP_INNER = re.compile(r"^[A-Za-z_][A-Za-z0-9_.]*(?:![rsa])?$")
_CODE_BLOCK_HEADER_PREFIX = re.compile(
    r"[ \t]*[+-]?[ \t]*(?:class|if|elif|while|for|with|except|match|case)\s+"
)
_NEXT_SENSITIVE_PAIR_PATTERN = re.compile(
    r"[^\S\n\r]*[;&]+[^\S\n\r]*(['\"]?)([A-Za-z_][A-Za-z0-9_.\-]*)\1[^\S\n\r]*[:=]"
)
_BARE_COLON_BOUNDARY_PATTERN = re.compile(r"[^\S\n\r]*[,}\]\r\n]")
_ENV_CALL_OR_SUBSCRIPT_PREFIX = re.compile(r"^([A-Za-z_][A-Za-z0-9_]*(?:\??\.[A-Za-z_][A-Za-z0-9_]*)*)([(\[])")


def _is_apostrophe(text: str, index: int) -> bool:
    """Return True when ``text[index]`` is a word apostrophe, not a string opener."""
    if index == 0:
        return False
    prev = text[index - 1]
    if not (prev.isalnum() or prev == "_"):
        return False
    start = index - 1
    while start > 0 and (text[start - 1].isalnum() or text[start - 1] == "_"):
        start -= 1
    return text[start:index].lower() not in _PYTHON_STRING_PREFIXES


class LineQuoteScanner:
    """Monotonic O(n) tracker for single-line quote state across a text scan."""

    def __init__(self, text: str) -> None:
        self._text = text
        self._pos = 0
        self._quote: str | None = None
        self._escaped = False

    def quote_at(self, target: int) -> str | None:
        """Advance monotonically to *target* and return the active quote char, if any."""
        text = self._text
        i = self._pos
        quote = self._quote
        escaped = self._escaped
        while i < target:
            ch = text[i]
            if ch in "\n\r":
                quote = None
                escaped = False
            elif quote is not None:
                if escaped:
                    escaped = False
                elif ch == "\\":
                    escaped = True
                elif ch == quote:
                    quote = None
            elif ch == '"':
                quote = '"'
            elif ch == "'" and not _is_apostrophe(text, i):
                quote = "'"
            i += 1
        self._pos = target
        self._quote = quote
        self._escaped = escaped
        return quote


def _is_plain_code_identifier(segment: str) -> bool:
    """Return True for ordinary code identifiers, False for hex/token-like blobs."""
    if not _is_callee_identifier(segment):
        return False
    return sum(ch.isdigit() for ch in segment) <= 1


def _is_callee_identifier(segment: str) -> bool:
    """Return True for ordinary call/subscript identifiers (allowing e.g. sha256/base64)."""
    if len(segment) >= 8 and all(ch in _HEX_CHARS for ch in segment):
        return False
    digit_runs = _DIGIT_RUN_PATTERN.findall(segment)
    if len(digit_runs) > 1 or any(len(run) >= 4 for run in digit_runs):
        return False
    if len(segment) >= 12:
        if _ALTERNATING_CASE_PATTERN.search(segment) is not None:
            return False
        transitions = sum(
            segment[i - 1].islower() and segment[i].isupper() for i in range(1, len(segment))
        )
        if transitions >= 5:
            return False
    return True


def _all_callee_segments(chain: str) -> bool:
    return all(_is_callee_identifier(seg) for seg in chain.replace("?.", ".").split("."))


def _at_code_value_boundary(tail: str) -> bool:
    return not tail or tail[0] in " \t\r\n,)]};#"


def _is_host_token_framing_pair(text: str, match: re.Match[str]) -> bool:
    """Exempt Daydream's anti-injection host-token line when carrying a nonce or placeholder."""
    if match.group(1) or match.group(2).lower() != "token" or ":" not in match.group(3) or match.group(6) is not None:
        return False
    lookback = max(0, match.start() - _MAX_HOST_PREFIX_LOOKBACK)
    if _HOST_TOKEN_BEFORE_KEY_PATTERN.search(text, lookback, match.start()) is None:
        return False
    raw = match.group(4) if match.group(4) is not None else match.group(5)
    if raw is None:
        raw = match.group(8)
        if len(raw) >= 2 and raw[0] == "`" and raw[-1] == "`":
            raw = raw[1:-1]
    return _HOST_TOKEN_VALUE_PATTERN.fullmatch(raw) is not None


def _is_code_expression_rhs(key: str, sep: str, value: str, tail: str) -> bool:
    """Return True when a bare ``key = value`` match is a non-literal code expression."""
    if _CODE_IDENT_CHAIN.fullmatch(value) is None:
        return False
    if tail.startswith(("(", "[")):
        return _all_callee_segments(value)
    if (
        (value in _NON_SECRET_CODE_CONSTANTS and _at_code_value_boundary(tail))
        or (value in _PREFIX_EXPR_KEYWORDS and _PREFIX_OPERAND_PATTERN.match(tail) is not None)
    ):
        return True
    if "." in value and _at_code_value_boundary(tail):
        return all(_is_plain_code_identifier(seg) for seg in value.replace("?.", ".").split("."))
    return _is_compound_or_forwarded_rhs(key, sep, value, tail)


def _is_compound_or_forwarded_rhs(key: str, sep: str, value: str, tail: str) -> bool:
    """Check binary/ternary expressions and self-forwarded keyword arguments."""
    if key == value and "." not in key and sep == "=" and tail[:1] in (",", ")"):
        return True
    if not _is_plain_code_identifier(value):
        return False
    if _BINARY_EXPR_TAIL_PATTERN.match(tail) is not None:
        return True
    spaced_assign = len(sep) >= 3 and sep[0] in " \t" and sep[-1] in " \t"
    if not spaced_assign:
        return False
    return (
        _TERNARY_EXPR_TAIL_PATTERN.match(tail) is not None
        or _LOGICAL_EXPR_TAIL_PATTERN.match(tail) is not None
    )


def _closing_quote_value_start(
    text: str, match: re.Match[str], quotes: LineQuoteScanner
) -> int | None:
    """Return the index right after a closing string quote misread as an opening value quote."""
    if match.group(1):
        return None
    if match.group(4) is not None:
        quote_char, val_start = '"', match.start(4)
    elif match.group(5) is not None:
        quote_char, val_start = "'", match.start(5)
    else:
        return None
    if quotes.quote_at(match.start()) != quote_char:
        return None
    if _CLOSING_QUOTE_FOLLOW_PATTERN.match(text, val_start) is not None:
        return val_start
    return None


def exempt_pair_resume_pos(
    text: str, match: re.Match[str], quotes: LineQuoteScanner
) -> int | None:
    """Return the scan resume index when a sensitive pair is non-secret code/framing, else None."""
    close_end = _closing_quote_value_start(text, match, quotes)
    if close_end is not None:
        return close_end
    if _is_host_token_framing_pair(text, match):
        return match.end()
    bare, key = match.group(8), match.group(2)
    if bare is None or match.group(1) or _CODE_IDENT_CHAIN.fullmatch(key) is None:
        return None
    tail = text[match.end() : match.end() + _MAX_LOOKAROUND]
    sep = match.group(3)
    is_exempt = (
        _is_code_expression_rhs(key, sep, bare, tail)
        if "=" in sep
        else bare in _COLON_EXEMPT_VALUES and _at_code_value_boundary(tail)
    )
    return match.end() if is_exempt else None


def bare_value_redactable(
    sep: str, text: str, end: int, is_sensitive_key: Callable[[str], bool]
) -> bool:
    """Redact bare assignments; colon text needs a boundary or next sensitive pair.

    This preserves prose such as "the token: is now available".
    """
    if "=" in sep:
        return True
    if end >= len(text) or _BARE_COLON_BOUNDARY_PATTERN.match(text, end) is not None:
        return True
    next_pair = _NEXT_SENSITIVE_PAIR_PATTERN.match(text, end)
    return next_pair is not None and is_sensitive_key(next_pair.group(2))


def _is_exempt_env_var_match(match: re.Match[str]) -> bool:
    """Return True when an uppercase ``NAME = expr`` match is a non-literal code expression."""
    raw_val = match.group(2)
    sep = match.string[match.end(1) : match.start(2)]
    spaced = len(sep) >= 3 and sep[0] in " \t" and sep[-1] in " \t"
    prefix_match = _ENV_CALL_OR_SUBSCRIPT_PREFIX.match(raw_val)
    if prefix_match is not None:
        callee, opener = prefix_match.group(1), prefix_match.group(2)
        closer = ")" if opener == "(" else "]"
        if _all_callee_segments(callee) and (spaced or "." in callee or raw_val.endswith(closer)):
            return True
    if raw_val in _NON_SECRET_CODE_CONSTANTS:
        return True
    if spaced and "." in raw_val and _CODE_IDENT_CHAIN.fullmatch(raw_val) is not None:
        return all(_is_plain_code_identifier(seg) for seg in raw_val.replace("?.", ".").split("."))
    return False


def redact_env_var(match: re.Match[str]) -> str:
    """Redact env-style assignments while preserving non-literal code expressions."""
    return match.group(0) if _is_exempt_env_var_match(match) else f"{match.group(1)}=[REDACTED_ENV_VAR]"


def _is_exempt_inline_block(block: str) -> bool:
    """Return True for empty ``{}``/``[]`` literals and ``{ident}`` template placeholders."""
    if block[0] == "{" and block.endswith("}"):
        inner = block[1:-1].strip()
        return not inner or _TEMPLATE_INTERP_INNER.fullmatch(inner) is not None
    return block[0] == "[" and block.endswith("]") and not block[1:-1].strip()


def _is_exempt_code_block_header(text: str, candidate: re.Match[str]) -> bool:
    """Return True for Python/code compound headers such as ``class AppCredentials:`` or ``if token:``."""
    if candidate.group(1) != "" or ":" not in candidate.group(3):
        return False
    lookback = max(0, candidate.start() - _MAX_LOOKAROUND)
    newline_pos = text.rfind("\n", lookback, candidate.start())
    if newline_pos == -1 and lookback > 0:
        return False
    return _CODE_BLOCK_HEADER_PREFIX.match(text, newline_pos + 1, candidate.start()) is not None


def redactable_block_end(
    text: str, candidate: re.Match[str], find_end: Callable[[str, int], int]
) -> int:
    """Return the block end offset to redact, or ``candidate.end()`` if exempt."""
    start = candidate.end()
    block_end = find_end(text, start)
    if block_end == start:
        return start
    exempt = (
        _is_exempt_inline_block(text[start:block_end])
        if text[start] in "[{"
        else _is_exempt_code_block_header(text, candidate)
    )
    return start if exempt else block_end
