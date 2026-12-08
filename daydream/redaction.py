"""Fail-closed redaction for logs, backend events, telemetry and records, plus the egress secret gate.

One text policy (literals, flat rules, sensitive pairs) and one container walker build every copy;
a failing leaf becomes ``FAILED`` and sets ``RedactOutcome.failed``, never passing raw text."""
from __future__ import annotations

import contextlib
import functools
import json
import math
import re
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, cast
from urllib.parse import parse_qsl, unquote, urlencode, urlsplit, urlunsplit

from daydream.redaction_filters import LineQuoteScanner, is_exempt_block, is_exempt_pair, redact_env_var

if TYPE_CHECKING:
    from collections.abc import Callable, Iterable, Mapping

FAILED = "[REDACTION_FAILED]"
_CREDENTIAL = "[REDACTED_CREDENTIAL]"
_PEM_HEADER = r"(?:RSA |EC |DSA |OPENSSH |ENCRYPTED )?PRIVATE KEY"
_PEM_KEY_REDACTED_MARKER = "[REDACTED_PEM_KEY]"


@dataclass(frozen=True, slots=True)
class RedactOutcome[T]:
    """A redacted copy, whether redaction changed it, and whether any part failed closed."""

    value: T
    changed: bool
    failed: bool


_URL_CREDENTIAL = re.compile(r'''(https?://)([^:@/\s"`]+):([^@/\s"`]+)@''', re.IGNORECASE)
_TOKEN_USERINFO = re.compile(r'''(https?://)[^@/\s"`]+@''', re.IGNORECASE)
_SCP_USERINFO = re.compile(r'''(?<![^\s@/:"'`])([^\s@/:"'`][^\s@/:"`]*:[^\s@/:"`]+@)([^/\s@:"`]+:)(?=\S)''')
_QUERY_CREDENTIAL = re.compile(r'''([?&])(access_token|credential|key|password|secret|token)=[^&\s"`#]+''', re.I)
_PEM_KEY = re.compile(rf"-----BEGIN {_PEM_HEADER}-----.*?-----END {_PEM_HEADER}-----", re.DOTALL)
_PEM_TAIL = re.compile(rf"-----BEGIN {_PEM_HEADER}-----(?!.*-----END {_PEM_HEADER}-----).*\Z", re.DOTALL)
# Whole secret-name segments only: MONKEY_PATCH, KEYBOARD_LAYOUT and AUTHOR stay public.
_ENV_VAR = re.compile(r"\b((?:[A-Z][A-Z0-9]*_)*(?:KEY|SECRET|TOKEN|PASSWORD|PASSWD|CREDENTIALS?|API_?KEY|AUTH)"
                      r"(?:_[A-Z0-9]+)*)[ \t]*=[ \t]*([^\s;]+)")
_API_KEY = re.compile(r"\b(?:sk-[\w\-]{6,}|ghp_[A-Za-z0-9]{6,}|ghs_[A-Za-z0-9]{6,}|xoxb-[A-Za-z0-9\-]{6,}"
                      r"|AKIA[A-Z0-9]{16})\b")
_JWT = re.compile(r"\beyJ[\w\-]{4,}\.[\w\-]{4,}\.[\w\-]{4,}\b")
_URL_SECRET_KEYS = frozenset({"access_token", "api_key", "apikey", "auth", "authorization", "credential", "key",
                              "password", "secret", "sig", "signature", "token"})
_URL_SECRET_SUFFIXES = ("_token", "_secret", "_password", "_signature", "_credential", "_api_key")
_HOME_PATH = re.compile(r"(/Users/|/home/|[A-Z]:\\Users\\)([^/\\\s]+)")


# URL and env rules precede API keys to keep names; PEM (and a stream's unterminated tail) precedes env.
_REDACTION_RULES: tuple[tuple[re.Pattern[str], str | Callable[[re.Match[str]], str]], ...] = (
    (_URL_CREDENTIAL, r"\1[REDACTED_USER]:[REDACTED_API_KEY]@"),
    (_TOKEN_USERINFO, lambda match: f"{match.group(1)}[REDACTED_USER]"
     f"{':[REDACTED_API_KEY]' if ':' in match.group(0)[len(match.group(1)):] else ''}@"),
    (_SCP_USERINFO, r"[REDACTED_USER]:[REDACTED_API_KEY]@\2"),  # user:pw@host; git@host:path has no password
    (_QUERY_CREDENTIAL, r"\1\2=[REDACTED_CREDENTIAL]"),
    (_PEM_KEY, _PEM_KEY_REDACTED_MARKER),
    (_PEM_TAIL, _PEM_KEY_REDACTED_MARKER),
    (_ENV_VAR, redact_env_var),
    (_API_KEY, "[REDACTED_API_KEY]"),
    (_JWT, "[REDACTED_JWT]"),
    (_HOME_PATH, r"\1[REDACTED_USER]"),
)
_USERINFO_RULES = (_URL_CREDENTIAL, _TOKEN_USERINFO, _SCP_USERINFO)
_BLOCKING_RULES = (*_USERINFO_RULES, _QUERY_CREDENTIAL, _PEM_KEY, _API_KEY, _JWT)
_MARKER = r"\[REDACTED(?:_[A-Z0-9]+)*\]|<redacted>"  # Improve's markers too; complete markers survive later passes
_MARKER_PATTERN = re.compile(_MARKER, re.IGNORECASE)
_SENSITIVE_NAMES = ("api_key", "apikey", "auth", "authorization", "cookie", "credential", "credentials", "password",
                    "passwd", "private_key", "secret", "token")
_KEY_BOUNDARY = re.compile(r"(?<=[a-z0-9])(?=[A-Z])|[^A-Za-z0-9]+")
_NATIVE_FIELDS = {"api_key": ("key",), "oauth": ("access", "refresh")}
_NAME = r"(?:[\w.\-]|\\u[0-9a-fA-F]{4})+"  # JSON may spell any name character as \uXXXX
_NATIVE_TAG = re.compile(rf"""(?<!\\)(\\*)["']({_NAME})\1["'][ \t]*:[ \t]*\1["']({_NAME})\1["']""")
# Linear: anchored at run starts; keys may be JSON-escaped (\"ty\u0070e\") at any nesting depth.
_KEY_SEPARATOR = re.compile(rf"(?<![\w.\-\\])(\\*['\"]?)({_NAME})\1([ \t]*[:=][ \t]*)")
_VALUE = re.compile(
    r"\"((?:\\.|[^\"\\])*)(?:\"|\\?$)|'((?:\\.|[^'\\])*)(?:'|\\?$)|(Basic|Bearer|Token)[ \t]+([^\s,;\"']+)"
    rf"|((?:(?i:{_MARKER})|[^;&\s\"'\[\]{{}}():,]|[;&]++(?![ \t]*[A-Za-z_][\w.\-]*[ \t]*[:=]))++)"
)
_BRACKET_TOKEN = re.compile(r"\"(?:\\.|[^\"\\])*\"?|'(?:\\.|[^'\\])*'?|[\[\]{}]")
_YAML_BLOCK = re.compile(r"(?:(?:\n[ \t]*(?=\n))*\n[ \t]+\S[^\n]*)+")
_JSON_STRING = re.compile(r'"(?:\\.|[^"\\])*"')
#: Decode a name's JSON ``\\uXXXX`` escapes.
_unescaped: Callable[[str], str] = functools.partial(re.compile(r"\\u([0-9a-fA-F]{4})").sub,
                                                     lambda match: chr(int(match[1], 16)))
_PLACEHOLDER = re.compile(r"""(?:[A-Za-z]{0,2}["'`])?\$?\{[^{}]*\}["'`]?""")  # whole {cfg.DB_USER} template slots


def is_sensitive_key(key: str) -> bool:
    """Match names ending in or segmented by a credential name: apiKey, client-secret, not tokenizer or a marker."""
    normalized = _KEY_BOUNDARY.sub("_", _MARKER_PATTERN.sub("", key)).lower().strip("_")
    return normalized.endswith(_SENSITIVE_NAMES) or not set(_SENSITIVE_NAMES).isdisjoint(normalized.split("_"))


_LOGPROB_LEAF_KEYS = frozenset({"token", "logprob"})
_LOGPROB_ENTRY_KEYS = frozenset({"token", "logprob", "top_logprobs"})


def _is_valid_logprob_entry(container: Mapping[Any, Any], *, allow_top: bool) -> bool:
    """Return True iff *container* is strictly a valid LLM logprob dict (no raw byte arrays)."""
    allowed = _LOGPROB_ENTRY_KEYS if allow_top else _LOGPROB_LEAF_KEYS
    if not container.keys() <= allowed or not isinstance(container.get("token"), str):
        return False
    logprob = container.get("logprob")
    if not isinstance(logprob, (int, float)) or isinstance(logprob, bool) or not math.isfinite(float(logprob)):
        return False
    if "top_logprobs" not in container:
        return True
    top = container["top_logprobs"]
    return isinstance(top, list) and all(
        isinstance(item, dict) and _is_valid_logprob_entry(item, allow_top=False) for item in top
    )


def _is_logprob_token_field(key: object, container: Mapping[Any, Any]) -> bool:
    """Return True for an LLM logprob entry's ``token`` text (still scanned for inline secrets)."""
    return key == "token" and _is_valid_logprob_entry(container, allow_top=True)


def is_credential_field(key: object, container: Mapping[Any, Any]) -> bool:
    """Sensitive names, plus native ``{"type": "api_key"|"oauth"}`` credential fields."""
    if _is_logprob_token_field(key, container):
        return False
    native = _NATIVE_FIELDS.get(str(container.get("type")), ())
    return isinstance(key, str) and (key in native or is_sensitive_key(key))


def _sensitive_text(value: str) -> str:
    """Keep complete markers; every other part of a sensitive value is removed."""
    markers = _MARKER_PATTERN.findall(value)
    if markers and not _MARKER_PATTERN.sub("", value).strip():
        return value
    return " ".join(markers) or _CREDENTIAL


def _escaped_close(text: str, quote: str, start: int) -> int:
    """End of the first ``quote`` at or after ``start`` not preceded by a backslash, else the text end."""
    index = text.find(quote, start)
    while index > 0 and text[index - 1] == "\\":
        index = text.find(quote, index + 1)
    return len(text) if index == -1 else index + len(quote)


def _colon_value_ends(text: str, index: int) -> bool:
    """Whether only spaces/tabs separate ``index`` from a value terminator or the text end."""
    while index < len(text) and text[index] in " \t":
        index += 1
    return index == len(text) or text[index] in ",}]\r\n;&"


def _block_span(text: str, pair: re.Match[str], *, armed: bool) -> tuple[int, str] | None:
    """End and replacement of a bracketed (quote-aware, else to text end), JSON-escaped string or YAML block value."""
    start = pair.end()
    if text.startswith(("[", "{"), start) and not _MARKER_PATTERN.match(text, start):
        end, depth = len(text), 0
        for token in _BRACKET_TOKEN.finditer(text, start):
            depth += {"[": 1, "{": 1, "]": -1, "}": -1}.get(token.group(), 0)
            if depth == 0:
                end = token.end()
                break
        return None if not armed and is_exempt_block(text, pair, start, end) else (end, f'"{_CREDENTIAL}"')
    slashes = len(text[start : start + 63]) - len(text[start : start + 63].lstrip("\\"))
    if slashes and text.startswith('"', start + slashes):  # a JSON-escaped string ends at its own quote depth
        escaped = text[start : start + slashes + 1]
        return _escaped_close(text, escaped, start + len(escaped)), f"{escaped}{_CREDENTIAL}{escaped}"
    block = _YAML_BLOCK.match(text, start)
    if block is None or (not armed and is_exempt_block(text, pair, start, block.end())):
        return None
    return block.end(), f'"{_CREDENTIAL}"'


def _value_span(
    text: str, pair: re.Match[str], quotes: LineQuoteScanner, *, armed: bool
) -> tuple[int, str] | None:
    """Return a sensitive value's end and replacement; bare colon values need a boundary ("token: is ready")."""
    if (span := _block_span(text, pair, armed=armed)) is not None:
        return span
    value = _VALUE.match(text, pair.end())
    if value is None or (not armed and is_exempt_pair(text, pair, value, quotes)):
        return None
    quoted, single, scheme, token, bare = value.groups()
    raw = next((group for group in (quoted, single, token, bare) if group is not None), "")
    safe = _sensitive_text(raw)
    if not raw or safe == raw or (
            bare is not None and ":" in pair.group(3) and not _colon_value_ends(text, value.end())):
        return None
    if scheme:
        return value.end(), f"{scheme} {safe}"
    quote = "" if bare is not None and _MARKER_PATTERN.search(raw) else "'" if single is not None else '"'
    return value.end(), f"{quote}{safe}{quote}"


def _redact_pairs(text: str) -> str:
    """Redact sensitive key/value pairs; scanning resumes inside every public value."""
    out, position, quotes = list[str](), 0, LineQuoteScanner(text)
    # A native tag anywhere (even in a truncated, quoted or prose-embedded record) arms its fields, but only at
    # its own escape depth, so a quoted nested record cannot arm outer keys.
    native = {(len(depth), field) for depth, name, kind in _NATIVE_TAG.findall(text) if _unescaped(name) == "type"
              for field in _NATIVE_FIELDS.get(_unescaped(kind), ())}
    for pair in _KEY_SEPARATOR.finditer(text):
        key = _unescaped(pair.group(2))
        armed = (len(pair.group(1).rstrip("'\"")), key) in native
        if pair.start() < position or not (armed or is_sensitive_key(key)):
            continue
        span = _value_span(text, pair, quotes, armed=armed)
        if span is not None:
            out += [text[position:pair.end()], span[1]]
            position = span[0]
    return "".join(out) + text[position:]


def scrub_literals(text: str, literals: Iterable[str]) -> str:
    """Replace known literal credentials, longest first so no fragment of a longer one survives."""
    for secret in sorted(literals, key=len, reverse=True):
        text = text.replace(secret, _CREDENTIAL)
    return text


def _redact_plain(text: str, literals: Iterable[str] = ()) -> str:
    """Apply the full text policy without decoding JSON."""
    text = scrub_literals(text, literals)
    for pattern, replacement in _REDACTION_RULES:
        text = pattern.sub(replacement, text)
    return _redact_pairs(text)


class _Walk:
    """One redaction pass; ``failed`` records any leaf that failed closed."""

    def __init__(self, literals: Iterable[str]) -> None:
        self.literals = frozenset(literals)
        self.failed = False

    def text(self, value: str, *, sensitive: bool = False, decode: bool = True) -> str:
        try:
            if sensitive:
                return _sensitive_text(value)
            safe = (self._decoded(value) if decode else None) or _redact_plain(value, self.literals)
            return safe.encode("utf-8", errors="backslashreplace").decode("utf-8")
        except Exception:  # noqa: BLE001 - fail closed at every host boundary
            self.failed = True
            return FAILED

    def _decoded(self, value: str) -> str | None:
        """Redact a JSON document leaf by leaf so an unfinished secret cannot consume its envelope."""
        with contextlib.suppress(ValueError):
            decoded = json.loads(value) if value.lstrip().startswith(("{", "[", '"')) else None
            if isinstance(decoded, (dict, list, str)):
                safe = self.walk(decoded)
                return value if safe == decoded else json.dumps(safe, ensure_ascii=False)
        return None

    def walk(self, value: object, *, sensitive: bool = False) -> object:
        match value:
            case str():
                return self.text(value, sensitive=sensitive)
            case dict():
                return self._mapping(value, sensitive=sensitive)
            case list() | tuple():
                items = [self.walk(item, sensitive=sensitive) for item in value]
                return items if isinstance(value, list) else tuple(items)
            case _:
                return value

    def _mapping(self, value: dict[Any, Any], *, sensitive: bool) -> dict[Any, Any]:
        """Redact keys too; a redacted key that collides takes the next free `` (n)`` suffix, losing no entry."""
        keys = {key: self.text(key, decode=False) if isinstance(key, str) else key for key in value}
        taken, out = {safe for key, safe in keys.items() if safe == key}, {}
        for key, item in value.items():
            safe, suffix = keys[key], 1
            while safe != key and safe in taken:
                suffix += 1
                safe = f"{keys[key]} ({suffix})"
            taken.add(safe)
            out[safe] = self.walk(item, sensitive=sensitive or is_credential_field(key, value))
        return out


def redact[T](value: T, *, sensitive: bool = False, literals: Iterable[str] = ()) -> RedactOutcome[T]:
    """Return a fresh redacted copy of text or JSON-like containers; never mutate or raise."""
    walk = _Walk(literals)
    try:
        safe = walk.walk(value, sensitive=sensitive)
    except Exception:  # noqa: BLE001 - an unexpected container fails closed whole
        return RedactOutcome(cast("T", FAILED), changed=True, failed=True)
    return RedactOutcome(cast("T", safe), changed=walk.failed or safe != value, failed=walk.failed)


def redact_value(value: Any) -> Any:  # noqa: ANN401 - JSON-like values keep their caller's type
    """Return a recursively redacted copy; sensitive ancestors mask every string leaf."""
    return redact(value).value


#: Redact text, decoding JSON documents so their structure survives.
redact_structured_text: Callable[[str], str] = redact_value


def redact_text(value: str) -> str:
    """Apply the text policy without decoding JSON; a failure replaces the whole text."""
    return _Walk(()).text(value, decode=False)


def _is_blocking(pattern: re.Pattern[str], match: re.Match[str]) -> bool:
    """Markers are safe output; userinfo made entirely of interpolation slots is a template."""
    userinfo = (match.group(0).partition("://")[2] or match.group(0)).partition("@")[0]
    return "[REDACTED_" not in match.group(0) and not (pattern in _USERINFO_RULES and all(
        _PLACEHOLDER.fullmatch(part) for part in userinfo.split(":")))


def contains_blocking_secret(serialized_json: str) -> bool:
    """Refuse egress of value-shaped credentials in the serialized text or any decoded string."""
    json.loads(serialized_json)
    texts = [serialized_json, *(json.loads(token) for token in _JSON_STRING.findall(serialized_json))]
    return any(_is_blocking(rule, match) for text in texts for rule in _BLOCKING_RULES for match in rule.finditer(text))


#: Variables whose values are operator credentials; flag-like values protect nothing. ``AUTH`` must be a whole
#: name segment, so author identities (``GIT_AUTHOR_NAME``) and the agent socket path stay public.
_SECRET_ENV_NAME = re.compile(
    r"KEY|TOKEN|SECRET|PASSWORD|HEADERS|(?<![A-Z0-9])AUTH(?:ORIZATION)?(?![A-Z0-9])(?!_SOCK)", re.IGNORECASE)
_FLAG_VALUES = frozenset({"true", "false", "yes", "no", "on", "off", "1", "0", "enabled", "disabled", "null", "none"})


def environment_secrets(environ: Mapping[str, str]) -> frozenset[str]:
    """Harvest literals from secret-named variables, OTel header pairs (or fragments) and endpoint userinfo."""
    secrets: set[str] = set()
    for name, value in environ.items():
        if value and value.casefold() not in _FLAG_VALUES and _SECRET_ENV_NAME.search(name):
            fragments = (unquote(header.partition("=")[2] if "=" in header else header).strip()
                         for header in (value.split(",") if "HEADERS" in name.upper() else ()))
            credentials = [fragment for fragment in fragments if fragment.casefold() not in _FLAG_VALUES]
            secrets.update((value, *credentials, *(credential.partition(" ")[2] for credential in credentials)))
        if "ENDPOINT" in name or name.endswith("_URL"):
            with contextlib.suppress(ValueError):
                userinfo = (urlsplit(value).username, urlsplit(value).password)
                secrets.update(part for item in userinfo if item for part in (item, unquote(item)))
    return frozenset(secret for secret in secrets if secret)


def _url_secret(key: str) -> bool:
    normalized = key.casefold().replace("-", "_")
    return normalized in _URL_SECRET_KEYS or normalized.endswith(_URL_SECRET_SUFFIXES)


def redact_url(value: str, *, limit: int) -> str | None:
    """A shareable HTTP(S) link: no userinfo or control characters, signed query values blanked; else ``None``."""
    try:
        parsed = None if not value.isprintable() or " " in value else urlsplit(value)
    except ValueError:
        return None
    if parsed is None or parsed.scheme not in ("http", "https") or not parsed.hostname or "@" in parsed.netloc:
        return None
    query = urlencode([(key, _CREDENTIAL if _url_secret(key) else item)
                       for key, item in parse_qsl(parsed.query, keep_blank_values=True)])
    redacted = redact_structured_text(urlunsplit(parsed._replace(query=query)))
    return None if redacted == "[REDACTION_FAILED]" or len(redacted) > limit else redacted
