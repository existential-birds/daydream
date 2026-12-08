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
    from collections.abc import Iterator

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
    r"\.[A-Za-z_][A-Za-z0-9_]*(?=[(\[.])"
    r"|[^\S\n\r]*(?:"
    r"[\r\n]|$"
    r"|[)\]}](?=$|[\s,)\]};:.\[(+\-=!<>?&|])"
    r"|[,;:#](?=$|[\s)\]}])"
    r"|(?:\+|==|!=|<=?|>=?|\?\?|\|\||&&)(?=[^\S\n\r])"
    r")"
    r"|[^\S\n\r]+(?:in|not|and|or|if|else)(?=[^\S\n\r])"
)
_CALL_SUBSCRIPT_START_PATTERN = re.compile(
    r"^(?:\([^\S\n\r]*\)"
    r"|[(\[]\s*(?:"
    r"[fFrRbBuU]{0,2}[\"'`]"
    r"|[(\[{\*]"
    r"|-?\d+(?:\.\d+)?(?=$|[\s,)\]:+\-*/%&|<>!])"
    r"|[A-Za-z_][A-Za-z0-9_.]*(?=$|[\s,)\]\(=:+\-*/%&|<>!\[])"
    r"))"
)
_INVALID_UNQUOTED_CALL_CHARS = frozenset("@$#\\")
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
_CODE_BLOCK_HEADER_KEYWORDS = ("class", "if", "elif", "while", "for", "with", "except", "match", "case")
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


def _scan_quote_state(
    text: str, start: int, end: int, *, quote: str | None = None, escaped: bool = False
) -> tuple[str | None, bool]:
    """Advance single-line quote state across ``text[start:end]``."""
    i = start
    while i < end:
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
    return quote, escaped


class LineQuoteScanner:
    """Monotonic O(n) tracker for single-line quote state across a text scan."""

    def __init__(self, text: str) -> None:
        self._text = text
        self._pos = 0
        self._quote: str | None = None
        self._escaped = False
        self._balanced_line_end = -1
        self._balanced_result = False

    def quote_at(self, target: int) -> str | None:
        """Advance monotonically to *target* and return the active quote char, if any."""
        self._quote, self._escaped = _scan_quote_state(
            self._text, self._pos, target, quote=self._quote, escaped=self._escaped
        )
        self._pos = target
        return self._quote

    def line_quotes_balanced(self, pos: int) -> bool:
        """Return True iff the line containing *pos* ends with no unclosed quote."""
        if pos < self._balanced_line_end:
            return self._balanced_result
        self.quote_at(pos)
        text = self._text
        nl = text.find("\n", pos)
        cr = text.find("\r", pos)
        ends = [idx for idx in (nl, cr) if idx != -1]
        line_end = min(ends) if ends else len(text)
        end_quote, _ = _scan_quote_state(text, pos, line_end, quote=self._quote, escaped=self._escaped)
        self._balanced_line_end = line_end
        self._balanced_result = end_quote is None
        return self._balanced_result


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


def _is_single_segment_callee(segment: str) -> bool:
    """Return True for a digit-free ordinary single-segment function/container identifier."""
    return _is_callee_identifier(segment) and not any(ch.isdigit() for ch in segment)


def _all_callee_segments(chain: str) -> bool:
    return all(_is_callee_identifier(seg) for seg in chain.replace("?.", ".").split("."))


def _is_spaced_assign(sep: str) -> bool:
    return len(sep) >= 3 and sep[0] in " \t" and sep[-1] in " \t"


def _quoted_end(tail: str, start: int) -> int | None:
    """Index after the string opened at ``start``; an unterminated string runs to the end.

    A backslash escapes the next character except a newline, so a backslash-continued line
    before the final one is not a call argument (None).
    """
    quote, index = tail[start], start + 1
    while index < len(tail):
        char = tail[index]
        if char == quote:
            return index + 1
        if char == "\\" and tail[index + 1 : index + 2] == "\n":
            return index + 1 if index + 2 == len(tail) else None
        index += 2 if char == "\\" else 1
    return len(tail)


def _call_tokens(tail: str) -> Iterator[tuple[int, str]]:
    """Yield the index and character of each unquoted token; a backslash-continued string yields ``"\\"``."""
    index = 0
    while index < len(tail):
        if tail[index] not in "\"'`":
            yield index, tail[index]
            index += 1
            continue
        end = _quoted_end(tail, index)
        if end is None:
            yield index, "\\"
            return
        index = end


def _scan_call_closer(tail: str) -> int | None:
    """Return matching closer index for ``tail[0]`` in ``([``, or -1 if unclosed, or None if invalid.

    One left-to-right pass skips quoted strings, so the scan stays linear in ``tail``.
    """
    opener = tail[0]
    closer = ")" if opener == "(" else "]"
    depth = 0
    for index, ch in _call_tokens(tail):
        if ch in "\n\r":
            return -1
        if ch in _INVALID_UNQUOTED_CALL_CHARS:
            return None
        if ch == opener:
            depth += 1
        elif ch == closer:
            depth -= 1
            if depth == 0:
                return index
    return -1


def _is_valid_call_or_subscript_tail(tail: str) -> bool:
    """Return True when ``tail`` starting with ``(`` or ``[`` has valid code call/subscript shape."""
    if _CALL_SUBSCRIPT_START_PATTERN.match(tail) is None:
        return False
    close_idx = _scan_call_closer(tail)
    if close_idx is None:
        return False
    if close_idx == -1:
        return True
    after = tail[close_idx + 1 : close_idx + 2]
    return not (after and (after.isalnum() or after == "_"))


def _is_valid_call_or_subscript(sep: str, callee: str, tail: str) -> bool:
    """Validate callee shape, spacing, and argument syntax for ``key = callee(...)`` / ``callee[...]``."""
    has_dot = "." in callee
    if not (_all_callee_segments(callee) if has_dot else _is_single_segment_callee(callee)):
        return False
    if not _is_valid_call_or_subscript_tail(tail):
        return False
    if _is_spaced_assign(sep) or has_dot:
        return True
    return tail.startswith("()") and (len(tail) == 2 or not (tail[2].isalnum() or tail[2] == "_"))


def _at_code_value_boundary(tail: str) -> bool:
    return not tail or tail[0] in " \t\r\n,)]};#"


def _is_host_token_framing_pair(text: str, pair: re.Match[str], value: re.Match[str]) -> bool:
    """Exempt Daydream's anti-injection host-token line when carrying a nonce or placeholder."""
    if pair.group(1) or pair.group(2).lower() != "token" or ":" not in pair.group(3) or value.group(3) is not None:
        return False
    lookback = max(0, pair.start() - _MAX_HOST_PREFIX_LOOKBACK)
    if _HOST_TOKEN_BEFORE_KEY_PATTERN.search(text, lookback, pair.start()) is None:
        return False
    raw = value.group(1) if value.group(1) is not None else value.group(2)
    if raw is None:
        raw = value.group(5)
        if len(raw) >= 2 and raw[0] == "`" and raw[-1] == "`":
            raw = raw[1:-1]
    return _HOST_TOKEN_VALUE_PATTERN.fullmatch(raw) is not None


def _is_code_expression_rhs(key: str, sep: str, value: str, tail: str) -> bool:
    """Return True when a bare ``key = value`` match is a non-literal code expression."""
    if _CODE_IDENT_CHAIN.fullmatch(value) is None:
        return False
    if tail.startswith(("(", "[")):
        return _is_valid_call_or_subscript(sep, value, tail)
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
    if not _is_spaced_assign(sep):
        return False
    return (
        _TERNARY_EXPR_TAIL_PATTERN.match(tail) is not None
        or _LOGICAL_EXPR_TAIL_PATTERN.match(tail) is not None
    )


def _is_closing_quote_value(
    text: str, pair: re.Match[str], value: re.Match[str], quotes: LineQuoteScanner
) -> bool:
    """Return True when a matched quoted value actually begins with a closing string quote."""
    if pair.group(1):
        return False
    if value.group(1) is not None:
        quote_char, val_start = '"', value.start(1)
    elif value.group(2) is not None:
        quote_char, val_start = "'", value.start(2)
    else:
        return False
    if quotes.quote_at(pair.start()) != quote_char or not quotes.line_quotes_balanced(pair.start()):
        return False
    return _CLOSING_QUOTE_FOLLOW_PATTERN.match(text, val_start) is not None


def is_exempt_pair(
    text: str, pair: re.Match[str], value: re.Match[str], quotes: LineQuoteScanner
) -> bool:
    """Return True when a sensitive key/value pair is non-secret code or Daydream host-token framing."""
    if pair.group(3).endswith("=") and text.startswith("=", pair.end()):
        return True
    if _is_closing_quote_value(text, pair, value, quotes) or _is_host_token_framing_pair(text, pair, value):
        return True
    bare, key = value.group(5), pair.group(2)
    if bare is None or pair.group(1) or _CODE_IDENT_CHAIN.fullmatch(key) is None:
        return False
    tail = text[value.end() : value.end() + _MAX_LOOKAROUND]
    sep = pair.group(3)
    return (
        _is_code_expression_rhs(key, sep, bare, tail)
        if "=" in sep
        else bare in _COLON_EXEMPT_VALUES and _at_code_value_boundary(tail)
    )


def _is_exempt_env_var_match(match: re.Match[str]) -> bool:
    """Return True when an uppercase ``NAME = expr`` match is a non-literal code expression."""
    raw_val = match.group(2)
    sep = match.string[match.end(1) : match.start(2)]
    prefix_match = _ENV_CALL_OR_SUBSCRIPT_PREFIX.match(raw_val)
    if prefix_match is not None:
        callee = prefix_match.group(1)
        if _is_valid_call_or_subscript(sep, callee, raw_val[len(callee) :]):
            return True
    if raw_val in _NON_SECRET_CODE_CONSTANTS:
        return True
    if _is_spaced_assign(sep) and "." in raw_val and _CODE_IDENT_CHAIN.fullmatch(raw_val) is not None:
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


def _is_exempt_code_block_header(text: str, pair: re.Match[str]) -> bool:
    """Return True for Python/code compound headers such as ``class AppCredentials:`` or ``if token:``."""
    if pair.group(1) != "" or ":" not in pair.group(3):
        return False
    lookback = max(0, pair.start() - _MAX_LOOKAROUND)
    newline_pos = text.rfind("\n", lookback, pair.start())
    if newline_pos == -1 and lookback > 0:
        return False
    # Hand-scanned (an optional diff marker, then a keyword and whitespace) so the lookback stays linear.
    line = text[newline_pos + 1 : pair.start()].lstrip(" \t")
    if line.startswith(("+", "-")):
        line = line[1:].lstrip(" \t")
    return any(line.startswith(word) and line.removeprefix(word)[:1].isspace() for word in _CODE_BLOCK_HEADER_KEYWORDS)


def is_exempt_block(text: str, pair: re.Match[str], block_start: int, block_end: int) -> bool:
    """Return True when a structured block candidate is a non-secret code construct."""
    if text[block_start] in "[{":
        return _is_exempt_inline_block(text[block_start:block_end])
    return _is_exempt_code_block_header(text, pair)
