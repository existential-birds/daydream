"""Syntactic exemptions for structured credential redaction.

Keeps Daydream's host-token framing line and non-literal code expressions (calls, subscripts, attribute
chains, templates, closing quotes, compound code block headers) intact without weakening redaction of
real secret literals. Every pattern is linear-time: no nested or overlapping quantifiers.
"""

from __future__ import annotations

import functools
import re

#: Exact framing prefix emitted by committed-review prompts for per-dispatch nonces.
HOST_TOKEN_FRAMING_PREFIX = "This dispatch's host token: "
# Code-expression exemptions: a sensitive name bound to a call, constant or expression is not a literal.
_CONSTANTS = frozenset({"None", "True", "False", "null", "true", "false", "undefined", "nil"})
_COLON_EXEMPT = _CONSTANTS | {"str", "int", "float", "bool", "bytes", "Any", "object", "string", "number", "boolean"}
_PREFIX_KEYWORDS = frozenset({"await", "yield", "not", "new", "typeof", "lambda"})
_STRING_PREFIXES = frozenset({"f", "r", "b", "u", "fr", "rf", "br", "rb"})
_IDENT_CHAIN = re.compile(r"[A-Za-z_]\w*(?:\??\.[A-Za-z_]\w*)*")
_HEX_BLOB = re.compile(r"[0-9a-fA-F]{8,}")
_DIGIT_RUN = re.compile(r"\d+")
_ALTERNATING_CASE = re.compile(r"[a-z][A-Z][a-z][A-Z]")
_CAMEL_STEP = re.compile(r"[a-z](?=[A-Z])")
_SPACE = r"[^\S\n\r]"
_CALL_START = re.compile(
    rf"\({_SPACE}*\)|[(\[]\s*(?:[fFrRbBuU]{{0,2}}[\"'`]|[(\[{{*]|-?\d+(?:\.\d+)?(?=$|[\s,)\]:+\-*/%&|<>!])"
    r"|[A-Za-z_][\w.]*(?=$|[\s,)\](=:+\-*/%&|<>!\[]))"
)
_CALL_TOKEN = re.compile(r"""(["'`])(?:\\.|(?!\1)[^\\\n])*\1?|.""", re.DOTALL)
_PREFIX_OPERAND = re.compile(rf"{_SPACE}+(?=[A-Za-z_(\"'\[{{!~])")
_BINARY_TAIL = rf"{_SPACE}+(?:\+|-|\*|//?|%|\|\||&&|\?\?|\|){_SPACE}+\S"
_EXPR_TAIL = {
    False: re.compile(_BINARY_TAIL),
    True: re.compile(
        rf"{_BINARY_TAIL}|{_SPACE}+if{_SPACE}+\S[^\n\r]*?{_SPACE}+else{_SPACE}+\S"
        rf"|{_SPACE}+(?:or|and){_SPACE}+(?:[A-Za-z_][\w.]*(?=[(\[.,)\]}}#\r\n]|{_SPACE}+(?:or|and)\b|$)"
        r"|\"[^\"]*\"|'[^']*'|[\[\(\{])"
    ),
}
_CLOSING_QUOTE_FOLLOW = re.compile(
    rf"\.[A-Za-z_]\w*(?=[(\[.])|{_SPACE}*(?:[\r\n]|$|[)\]}}](?=$|[\s,)\]}};:.\[(+\-=!<>?&|])"
    rf"|[,;:#](?=$|[\s)\]}}])|(?:\+|==|!=|<=?|>=?|\?\?|\|\||&&)(?={_SPACE}))"
    rf"|{_SPACE}+(?:in|not|and|or|if|else)(?={_SPACE})"
)
_HEADER_KEYWORDS = ("class", "if", "elif", "while", "for", "with", "except", "match", "case")
_MAX_LOOKBACK = 256
_TEMPLATE_SLOT = re.compile(r"\{\s*(?:[A-Za-z_][\w.]*(?:![rsa])?\s*)?\}|\[\s*\]")
# Daydream's anti-injection framing line keeps an ephemeral hex nonce or a documented placeholder.
_HOST_TOKEN_BEFORE = re.compile(r"(?:^|[^A-Za-z0-9_]|\\[ntr])This dispatch(?:'|\\')s host \Z", re.IGNORECASE)
_HOST_TOKEN_VALUE = re.compile(r"`?(?:[0-9a-fA-F]{4,64}|<[A-Za-z0-9_.\- ]{1,40}>|\{[A-Za-z_][\w.]*(?:![rsa])?\})`?")
_NEWLINE = re.compile(r"[\r\n]")
_AT_BOUNDARY = re.compile(r"[ \t\r\n,)\]};#]|\Z")
_WORD = re.compile(r"\w")


def _is_identifier(segment: str, *, max_digits: int) -> bool:
    """An ordinary code identifier, not a hex, digit-heavy or random-case token blob."""
    runs = _DIGIT_RUN.findall(segment)
    noisy = len(segment) >= 12 and (_ALTERNATING_CASE.search(segment) or len(_CAMEL_STEP.findall(segment)) >= 5)
    return (
        not (_HEX_BLOB.fullmatch(segment) or len(runs) > 1 or any(len(run) >= 4 for run in runs) or noisy)
        and sum(map(str.isdigit, segment)) <= max_digits
    )


def _segments(chain: str, *, max_digits: int) -> bool:
    return all(_is_identifier(part, max_digits=max_digits) for part in chain.replace("?.", ".").split("."))


def _call_close(tail: str) -> int | None:
    """Index of the closer matching ``tail[0]``; -1 when unclosed on its line, None for non-code characters."""
    opener, closer, depth = tail[0], ")" if tail[0] == "(" else "]", 0
    for token in _CALL_TOKEN.finditer(tail):
        char = token[0]
        if char in "\n\r":
            return -1
        if char in "@$#\\":
            return None
        depth += (char == opener) - (char == closer)
        if depth == 0:
            return token.start()
    return -1


def _spaced(sep: str) -> bool:
    """``key = value`` / ``key : value`` spacing: blanks, one ``=`` or ``:``, blanks (no regex: linear)."""
    return len(sep) >= 3 and sep[0] in " \t" and sep[-1] in " \t" and sep.strip(" \t") in (":", "=")


def _is_call(sep: str, callee: str, tail: str) -> bool:
    """``key = callee(...)`` / ``callee[...]`` with code-shaped callee, spacing and arguments."""
    dotted = "." in callee
    if not _segments(callee, max_digits=99 if dotted else 0) or not _CALL_START.match(tail):
        return False
    if (close := _call_close(tail)) is None or (close >= 0 and _WORD.match(tail, close + 1)):
        return False
    return _spaced(sep) or dotted or (tail.startswith("()") and not _WORD.match(tail, 2))


def _is_code_expression(key: str, sep: str, value: str, tail: str) -> bool:
    """Whether a bare ``key = value`` names a call, constant, attribute chain or expression, not a literal."""
    if not _IDENT_CHAIN.fullmatch(value):
        return False
    if tail.startswith(("(", "[")):
        return _is_call(sep, value, tail)
    if _AT_BOUNDARY.match(tail) and (value in _CONSTANTS or ("." in value and _segments(value, max_digits=1))):
        return True
    if (value in _PREFIX_KEYWORDS and _PREFIX_OPERAND.match(tail)) or (
        key == value and "." not in key and sep == "=" and tail[:1] in (",", ")")
    ):
        return True
    return _segments(value, max_digits=1) and bool(_EXPR_TAIL[_spaced(sep)].match(tail))


class QuoteScanner:
    """Single-line quote state before each index, computed once per text in one linear pass."""

    def __init__(self, text: str) -> None:
        self.text = text

    @functools.cached_property
    def states(self) -> list[str | None]:
        states, quote, escaped, text = list[str | None](), None, False, self.text
        for index, char in enumerate(text):
            states.append(quote)
            if char in "\n\r" or (quote is not None and not escaped and char == quote):
                quote, escaped = None, False
            elif quote is not None:
                escaped = not escaped and char == "\\"
            elif char == '"' or (char == "'" and not self._apostrophe(index)):
                quote = char
        return [*states, quote]

    def _apostrophe(self, index: int) -> bool:
        """A word apostrophe (user's), not a string opener (``f'...'``)."""
        start = index
        while start > 0 and (self.text[start - 1].isalnum() or self.text[start - 1] == "_"):
            start -= 1
        return start < index and self.text[start:index].lower() not in _STRING_PREFIXES

    def closing(self, position: int, quote: str) -> bool:
        """Whether ``position`` sits inside ``quote`` on a line whose quotes balance."""
        newline = _NEWLINE.search(self.text, position)
        return self.states[position] == quote and self.states[newline.start() if newline else len(self.text)] is None


def _is_host_token(text: str, pair: re.Match[str], value: re.Match[str]) -> bool:
    raw = next((group for group in (value[1], value[2], value[5]) if group is not None), "")
    return (
        not pair[1]
        and pair[2].lower() == "token"
        and ":" in pair[3]
        and _HOST_TOKEN_BEFORE.search(text, max(0, pair.start() - 32), pair.start()) is not None
        and _HOST_TOKEN_VALUE.fullmatch(raw) is not None
    )


def is_exempt_pair(text: str, pair: re.Match[str], value: re.Match[str], quotes: QuoteScanner) -> bool:
    """A comparison, a closing string quote, host-token framing, or a non-literal code expression."""
    key, sep, bare = pair[2], pair[3], value[5]
    quoted = (value[1] is not None and '"', value.start(1)) if value[2] is None else ("'", value.start(2))
    if (sep.endswith("=") and text.startswith("=", pair.end())) or _is_host_token(text, pair, value):
        return True
    if not pair[1] and quoted[0] and quotes.closing(pair.start(), quoted[0]):
        return _CLOSING_QUOTE_FOLLOW.match(text, quoted[1]) is not None
    if bare is None or pair[1] or not _IDENT_CHAIN.fullmatch(key):
        return False
    tail = text[value.end() : value.end() + 256]
    if "=" in sep:
        return _is_code_expression(key, sep, bare, tail)
    return bare in _COLON_EXEMPT and _AT_BOUNDARY.match(tail) is not None


def redact_env_var(match: re.Match[str]) -> str:
    """``NAME=[REDACTED_ENV_VAR]`` unless the uppercase assignment is a code expression."""
    callee, sep, text = _IDENT_CHAIN.match(match[2]), match.string[match.end(1) : match.start(2)], match.string
    if callee and _is_code_expression(
        match[1], sep, callee[0], text[(end := match.start(2) + callee.end()) : end + 256]
    ):
        return match[0]
    return f"{match[1]}=[REDACTED_ENV_VAR]"


def is_exempt_block(text: str, pair: re.Match[str], start: int, end: int) -> bool:
    """An empty literal or ``{ident}`` template slot, or the body of a compound header (``if token:``)."""
    if text[start] in "[{":
        return _TEMPLATE_SLOT.fullmatch(text, start, end) is not None
    if pair[1] or ":" not in pair[3]:
        return False
    lookback = max(0, pair.start() - _MAX_LOOKBACK)
    if (newline := text.rfind("\n", lookback, pair.start())) == -1 and lookback > 0:
        return False
    # Hand-scanned (optional diff marker, keyword, whitespace) so the bounded lookback stays linear.
    line = text[newline + 1 : pair.start()].lstrip(" \t")
    line = line[1:].lstrip(" \t") if line.startswith(("+", "-")) else line
    return any(line.startswith(word) and line.removeprefix(word)[:1].isspace() for word in _HEADER_KEYWORDS)
