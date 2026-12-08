"""Redaction positives, clean-input negatives, field coverage, and fail-closed behavior."""

from __future__ import annotations

import copy
import json
from typing import TYPE_CHECKING, Any, cast

import pytest

from daydream.backends import RequestControls, RequestEvent
from daydream.clock import now_iso
from daydream.evidence.steps import merge_step_redaction, redact_step, request_context
from daydream.redaction import (
    RedactOutcome,
    contains_blocking_secret,
    environment_secrets,
    redact,
    redact_structured_text,
    redact_text,
    redact_value,
    scrub_literals,
)

if TYPE_CHECKING:
    from collections.abc import Iterable

_FAILED = "[REDACTION_FAILED]"
_FLAGS = {"daydream_phase": "review", "daydream_run_flow": "normal"}
_PEM_KINDS = ("RSA ", "PKCS8 ", "ENCRYPTED ", "OPENSSH ", "EC ", "DSA ")
_PEMS = {
    kind: f"-----BEGIN {header}PRIVATE KEY-----\nMIIEKEYBODY{index}x/y+z=\n-----END {header}PRIVATE KEY-----"
    for index, (kind, header) in enumerate((kind, kind.replace("PKCS8 ", "")) for kind in _PEM_KINDS)
}
_NONCE = "1854586a2514c562d3d437defe81bd18"


def _boom(text: str, literals: Iterable[str] = ()) -> str:
    """Fail the text policy on leaves that mention a secret or trigger; other leaves stay real."""
    if "secret" in text or "trigger" in text:
        raise RuntimeError("boom")
    return scrub_literals(text, literals)


def _flags(*surfaces: str, failed: bool = False) -> dict[str, Any]:
    flags = {**_FLAGS, "redacted": True, "redacted_surfaces": list(surfaces)}
    return {**flags, "redaction_failed": True} if failed else flags


def _step(source: str = "agent", **fields: object) -> dict[str, Any]:
    """A minimal transcript step carrying the review phase flags."""
    return {"step_id": 2, "timestamp": now_iso(), "source": source, "message": "ok", "extra": dict(_FLAGS), **fields}


def _redact(step: dict[str, Any]) -> dict[str, Any]:
    """redact_step over a test-built step, returned as raw JSON for inspection."""
    return redact_step(step)


def _context(system_prompt: str | None, tools: object) -> tuple[object, ...]:
    """The redacted request-context prompt, tools and flags of one effective request."""
    event = RequestEvent(
        prompt="go", controls=RequestControls("pi"), system_prompt=system_prompt, tools=cast("Any", tools)
    )
    _entry, record = request_context(event)
    if record is None:
        return (None, None, {})
    return record.system_prompt, record.tools, record.extra or {}


def test_redactor_fails_closed_per_text_per_leaf_and_per_container(monkeypatch: pytest.MonkeyPatch) -> None:
    arguments = {
        "edits": [
            {"path": "/Users/alice/repo/trigger.py", "edit_type": "replace"},
            {"path": "/Users/alice/repo/other.py", "edit_type": "delete"},
        ],
        "count": 42,
    }
    original = copy.deepcopy(arguments)
    with monkeypatch.context() as patch:
        patch.setattr("daydream.redaction.scrub_literals", _boom)
        # A failing policy replaces the whole text and flags the step.
        assert redact_text("OPENAI_API_KEY=sk-leaksecret123") == _FAILED
        failed = _redact(_step("user", message="OPENAI_API_KEY=sk-leaksecret123"))
        assert failed["message"] == _FAILED
        assert failed["extra"] == _flags("message", failed=True)
        # A failing leaf loses only itself; siblings and the caller's mapping survive.
        step = _redact(_step(tool_calls=[{"tool_call_id": "e", "function_name": "Edit", "arguments": arguments}]))
    assert step["tool_calls"][0]["arguments"] == {
        "edits": [
            {"path": _FAILED, "edit_type": "replace"},
            {"path": "/Users/[REDACTED_USER]/repo/other.py", "edit_type": "delete"},
        ],
        "count": 42,
    }
    assert arguments == original
    assert step["extra"] == _flags("tool_calls", failed=True)
    # An unexpected container failure (a reference cycle) withholds that surface whole, never raw text.
    cyclic: list[object] = ["sk-leak-cycle"]
    cyclic.append(cyclic)
    outcome: RedactOutcome[object] = redact({"items": cyclic})
    assert outcome == RedactOutcome(_FAILED, changed=True, failed=True)


def test_structured_text_boundaries_are_idempotent_and_identity_on_public_text() -> None:
    public = "defpasswd:\nplain: 1\n"
    assert redact_structured_text(public) == public
    assert redact_text(public) == public
    long_result = redact_structured_text("a" * 2_000 + "=x token=opaque-scan-canary")
    assert long_result.startswith("a" * 2_000 + "=x token=")
    assert "opaque-scan-canary" not in long_result
    # An internal semicolon cannot expose the residual of a sensitive assignment.
    for name in ("api_key", "TOKEN"):
        residual = redact_structured_text(name + "=opaque-prefix-canary;opaque-tail-canary")
        assert "opaque-" not in residual
        assert redact_structured_text(residual) == residual
    assert redact_structured_text("TOKEN=a;API_KEY=b") == "TOKEN=[REDACTED_ENV_VAR];API_KEY=[REDACTED_ENV_VAR]"
    # An unterminated secret leaf inside a JSON string keeps the envelope valid and its siblings intact.
    envelope = json.loads(redact_structured_text(json.dumps({"message": 'refresh_token="leaf-canary', "count": 0})))
    assert envelope == {"message": 'refresh_token="[REDACTED_CREDENTIAL]"', "count": 0}
    redacted = redact_structured_text("refresh_token:[REDACTED]opaque-first-canary&api_key=opaque-second-canary")
    assert redacted == 'refresh_token:[REDACTED]&api_key="[REDACTED_CREDENTIAL]"'
    assert redact_structured_text(redacted) == redacted
    # Inline brace/bracket values are consumed whole, quote-aware, through their matching close or text end.
    for source, expected in (
        (
            'log apiKey: {"nested": "opaque", "q": "a\\"}b", "list": [1, {"x": 2}]} tail',
            'log apiKey: "[REDACTED_CREDENTIAL]" tail',
        ),
        ("apiKey = ['opaque-canary', {'k': ']'}] tail", 'apiKey = "[REDACTED_CREDENTIAL]" tail'),
        ('apiKey: {"unbalanced": "opaque-canary"', 'apiKey: "[REDACTED_CREDENTIAL]"'),
    ):
        assert redact_structured_text(source) == expected
    # Secret-bearing keys that redact alike keep every entry, without displacing an existing public key.
    safe = "Cookie: [REDACTED_CREDENTIAL]"
    colliding = {"Cookie: first-key-canary": 1, "Cookie: second-key-canary": 2, safe: 3, safe + " (2)": 4}
    collided = redact_structured_text(json.dumps(colliding))
    assert "-canary" not in collided
    assert redact_structured_text(collided) == collided
    assert sorted(json.loads(collided).values()) == [1, 2, 3, 4]
    assert {safe: 3, safe + " (2)": 4}.items() <= json.loads(collided).items()
    # A key redacted on an earlier pass is a marker, not a credential name: its public value survives.
    marked = redact({"note sk-opaque-key-canary": "public value"}).value
    assert marked == {"note [REDACTED_API_KEY]": "public value"}
    assert redact(marked).value == marked


_UNCHANGED = (
    f"This dispatch's host token: {_NONCE}\n",
    f"{_NONCE} This dispatch's host token: {_NONCE}\n",
    f'This dispatch\'s host token: "{_NONCE}"',
    f"This dispatch's host token: '{_NONCE}'",
    f"This dispatch's host token: `{_NONCE}`",
    r"\nThis dispatch\'s host token: 0000" + "\n# System Prompt",
    "This dispatch's host token: <token>",
    'This dispatch\'s host token: "<32-char hex nonce>"',
    'This dispatch\'s host token: "{token}"',
    r'f"\nThis dispatch\'s host token: {token}\n"',
    'token = prompt.split(" ", 1)[0]',
    'AUTH_TOKEN = prompt.split(" ", 1)[0]',
    'API_KEY = os.environ["API_KEY"]',
    "API_KEY=get_key()",
    "SECRET_KEY = config.secret_key",
    "HOST_TOKEN = None",
    'token = data["token"]',
    "token = base64.b64encode(raw)",
    "token = self._token",
    "token = obj?.auth",
    "token = get_token()",
    "token = get_token(\n    req\n)",
    "token = obj.wrap(inner(x))",
    "token = prefix + suffix",
    "token = cached or fallback",
    "token = raw if raw else default",
    "token = await fetch_token()",
    "token = None",
    "token = []",
    "token = {}",
    "if token == expected:",
    'assert token == "abc"',
    "def foo(token: str, auth: bool) -> None:",
    "    token: str",
    'standing, _, token = d["system"].rpartition("\\nThis dispatch\'s host token: ")',
    "line.startswith(r'token: ')",
    "'token: ' + value",
    "line.startswith('token: ')",
    's.split("token: ", 1)',
    '"token: " in line',
    '"token: ".strip()',
    'x = "token: "; y = "secret: "',
    "class AppCredentials:\n    app_id: int\n",
    "def check(token: str) -> str:\n    if token:\n        return token\n",
    "gh_api(target_dir, url, auth=auth)",
    'f"token: {token!r}"',
)
# (sample, canary that must not survive)
_MUST_REDACT = (
    ("This dispatch's host token: sk-real-secret-123456", "sk-real-secret-123456"),
    ("This dispatch's host token: Bearer opaque-real-secret", "opaque-real-secret"),
    ("This dispatch's host token: opaque-real-secret", "opaque-real-secret"),
    ('This dispatch\'s host token: "opaque-real-secret"', "opaque-real-secret"),
    (f"This dispatch's host token: {_NONCE};opaque-tail", "opaque-tail"),
    ('token = "opaque-real-secret"', "opaque-real-secret"),
    ("token = 'opaque-real-secret'", "opaque-real-secret"),
    ("token = opaque-real-secret", "opaque-real-secret"),
    ("token = v1.a9f8e7d6c5b4", "a9f8e7d6c5b4"),
    ("token = live.secret123", "secret123"),
    ("token = key.aBcDeFgHiJkLmN", "aBcDeFgHiJkLmN"),
    ("token = key.xxYyyZzzMmmNnnPpp", "xxYyyZzzMmmNnnPpp"),
    ("token = deadbeef + x", "deadbeef"),
    ("API_KEY = v1.a9f8e7d6c5b4", "a9f8e7d6c5b4"),
    ("DB_PASSWORD=p4ssw0rd(secret)", "p4ssw0rd"),
    ("DB_PASSWORD=p4ssw0rd(secret)", "secret"),
    ("PASSWORD=hunter2(p@ss)", "hunter2"),
    ("PASSWORD = hunter2(p@ss)", "p@ss"),
    ("PASSWORD=foo.bar(a,p@ss)", "p@ss"),
    ("API_KEY=foo.bar(1)tail", "tail"),
    ("API_KEY=mykey(secret)", "mykey"),
    ("password=hunter2(p@ss)", "hunter2"),
    ("token = secret1234(x)", "secret1234"),
    ("API_KEY=mykey(1)tail", "tail"),
    ('API_KEY = "real-secret-literal"', "real-secret-literal"),
    ('token = make_token(secret="nested-secret")', "nested-secret"),
    ('API_KEY = get("sk-nested-key-123456")', "sk-nested-key-123456"),
    ("User's config has token='opaque-apostrophe-secret'", "opaque-apostrophe-secret"),
    ("users' token='opaque-plural-secret'", "opaque-plural-secret"),
    ('error: unmatched " in input; token="real-unmatched-secret"', "real-unmatched-secret"),
    ('error: unmatched " in input; password=";hunter2"', "hunter2"),
    ('error: unmatched " in input; password=",hunter2"', "hunter2"),
    ('error: unmatched " in input; password="#hunter2"', "hunter2"),
    ('err: unmatched "; password=";hunter2"; note="', "hunter2"),
    ('err: unmatched "; password=",hunter2"; note="', "hunter2"),
    ('err: unmatched "; password="#hunter2"; note="', "hunter2"),
    ('err: unmatched "; password=".secret"; note="', "secret"),
    ('err: unmatched "; password=")hunter2"; note="', "hunter2"),
    ("log: password=hunter2 and status=401", "hunter2"),
    ("log: password = mysecret or try again", "mysecret"),
    ('Client(password="password")', '"password"'),
    ("curl -d password=password", "=password"),
    ("apiKey: {secret: opaque-canary}", "opaque-canary"),
    ('"apiKey":\n  nested: opaque-quoted-yaml\n', "opaque-quoted-yaml"),
    ('if token:\n    password = "nested-in-if-secret"\n', "nested-in-if-secret"),
    ("x" * 300 + " if token:\n    nested: opaque-long-line-canary\n", "opaque-long-line-canary"),
    ('x = "token: "; secret="tail"', '"tail"'),
    (f"This dispatch's host token: {_NONCE}; api_key=tail", "=tail"),
)


def test_host_token_framing_and_code_expressions_stay_while_literals_redact() -> None:
    """Host-token framing lines and non-literal code expressions stay intact without weakening secrets."""
    for sample in _UNCHANGED:
        assert redact(sample) == RedactOutcome(sample, changed=False, failed=False), sample
    for sample, canary in _MUST_REDACT:
        redacted = redact_structured_text(sample)
        assert canary not in redacted, sample
        assert redact_structured_text(redacted) == redacted, sample
    # Closing-quote preservation still redacts a trailing secret on the same line, and host-token keeps its nonce.
    assert redact_structured_text('x = "token: "; secret="tail"') == 'x = "token: "; secret="[REDACTED_CREDENTIAL]"'
    assert redact_structured_text(f"This dispatch's host token: {_NONCE}; api_key=t").endswith(
        f'{_NONCE}; api_key="[REDACTED_CREDENTIAL]"'
    )
    framing = {"system": f"Policy\nThis dispatch's host token: {_NONCE}\n", "code": _UNCHANGED[10]}
    assert not contains_blocking_secret(json.dumps(framing))
    # Committed-review request context and step keep host-token parity and code unflagged (#2078).
    assert _context(framing["system"], None) == (framing["system"], None, {})
    step = _step(message=f"{_NONCE} {framing['system']}Checked `{_UNCHANGED[10]}`.", reasoning_content=_UNCHANGED[9])
    assert _redact(step) == step


@pytest.mark.parametrize("form", ["mapping", "json", "json-string"])
@pytest.mark.parametrize(("kind", "field"), [("api_key", "key"), ("oauth", "access")])
def test_native_tagged_credentials_use_context_without_masking_public_keys(form: str, kind: str, field: str) -> None:
    """A native ``type`` tag (first in a mapping, last in text) arms its credential fields; public fields keep data."""
    secrets = (
        {"key": "opaque-native-key-canary"}
        if kind == "api_key"
        else {
            "refresh": "opaque-native-refresh-canary",
            "accountId": "offline-account",
            "expires": 9000000000,
            "access": "[REDACTED_API_KEY]opaque-native-access-canary",
        }
    )
    credential = {"type": kind, **secrets} if form == "mapping" else {**secrets, "type": kind}
    public = {"type": "record", "key": "public-key", "access": "public-access", "refresh": "public-refresh"}
    payload = {"data": credential, "public": public, "usage": {"input": 0, "output": None}}
    original = copy.deepcopy(payload)
    text = json.dumps(json.dumps(payload)) if form == "json-string" else json.dumps(payload)
    loaded: Any = redact_value(payload) if form == "mapping" else json.loads(redact_structured_text(text))
    result: dict[str, Any] = json.loads(loaded) if form == "json-string" else loaded
    assert "-canary" not in json.dumps(result)
    assert {key: result[key] for key in ("public", "usage")} == {"public": public, "usage": payload["usage"]}
    assert result["data"]["type"] == kind
    assert result["data"].get("accountId") == secrets.get("accountId")
    assert result["data"][field] in {"[REDACTED_API_KEY]", "[REDACTED_CREDENTIAL]"}
    assert payload == original
    assert redact_value(result) == result
    safe = json.dumps({"type": kind, field: "[REDACTED_API_KEY]"})[:-1]
    assert redact_structured_text(safe) == safe
    assert redact_structured_text(safe[:-1]) == safe[:-1]


_FRAGMENT = '{"type":"KIND","FIELD":"opaque-context-canary'
_RECORD = '{"type":"KIND","FIELD":"opaque-context-canary"}'
# A native type tag anywhere in a truncated or prose-embedded record arms its fields, but only at its own depth.
_NATIVE_AUTH_FRAGMENTS = (
    *[
        (prefix + text, (prefix,))
        for prefix in ("", '{"data":', "Here's the data: ", 'Read "data: ', "it's\n", '"')
        for text in (_FRAGMENT, '{"FIELD":"opaque-context-canary","type":"KIND"')
    ],
    *[
        (prefix + text, ())
        for prefix in ("", '{"data":')
        for text in (
            r'{"ty\u0070e":"ESC_KIND","ESC_FIELD":"opaque-context-canary',
            r'{"ESC_FIELD":"opaque-context-canary","ty\u0070e":"ESC_KIND"',
        )
    ],
    ("Read " + json.dumps("data: " + _RECORD) + " trailing prose", ("Read ", "data: ")),
    ("Read " + json.dumps("data: " + _RECORD[:-2]), ("Read ", "data: ")),
    ("Read " + json.dumps("outer prose: " + json.dumps("data: " + _RECORD)), ("Read ", "data: ")),
)


@pytest.mark.parametrize("kind", ["api_key", "oauth"])
def test_native_auth_fragments_respect_observed_scope(kind: str) -> None:
    field = "key" if kind == "api_key" else "access"
    escaped = {"ESC_KIND": f"\\u{ord(kind[0]):04x}{kind[1:]}", "ESC_FIELD": f"\\u{ord(field[0]):04x}{field[1:]}"}
    for source, public in _NATIVE_AUTH_FRAGMENTS:
        text = source
        for name, value in (*escaped.items(), ("KIND", kind), ("FIELD", field)):
            text = text.replace(name, value)
        result = redact_structured_text(text)
        assert "opaque-context-canary" not in result, text
        assert all(value in result for value in public), text
        assert redact_structured_text(result) == result, text
    assert "opaque" not in redact_structured_text('{"type":"oauth","refresh":"opaque-context-canary')
    assert "u004" not in redact_structured_text('{"type":"api_key","key":"[REDACTED]\\u004')
    # A key before any tag, or beside a tag nested one escape level deeper, stays public.
    nested = json.dumps('{"type":"api_key"}')[1:-1]
    for text in ('{"key":"public-before-type', '{"key":"public-sibling","note":"' + nested + '"} trailing'):
        assert redact_structured_text(text) == text


def test_redactor_sanitizes_http_observation_and_preserves_its_layout() -> None:
    """Header alternatives and embedded bearer tokens must all survive traversal into observations."""
    headers = ("Authorization", "Proxy-Authorization", "X-Api-Key", "X-Auth-Token", "Cookie", "Set-Cookie")
    content = "".join(f"{name}: opaque-sentinel\n" for name in headers) + (
        "authorization: Bearer opaque-token-xyz\n  authorization: Bearer opaque-token-xyz\n"
        'curl -H "Authorization: Bearer opaque-token-xyz" https://api\n'
        "Cookie: session=opaque-sentinel\nsaw Authorization: Bearer opaque-token-xyz in the log\nnext line stays"
    )
    out = _redact(_step(observation={"results": [{"content": content}]}))
    assert out["observation"]["results"][0]["content"] == "".join(
        f'{name}: "[REDACTED_CREDENTIAL]"\n' for name in headers
    ) + (
        "authorization: Bearer [REDACTED_CREDENTIAL]\n  authorization: Bearer [REDACTED_CREDENTIAL]\n"
        'curl -H "Authorization: Bearer [REDACTED_CREDENTIAL]" https://api\n'
        'Cookie: "[REDACTED_CREDENTIAL]"\nsaw Authorization: Bearer [REDACTED_CREDENTIAL] in the log\nnext line stays'
    )
    assert out["extra"] == _flags("observation")


_CERTIFICATE = "-----BEGIN CERTIFICATE-----\nMIIDdzCCAl+gAwIBAgIEAgAAuTANBgkq\n-----END CERTIFICATE-----"
_SAFE = '"[REDACTED_CREDENTIAL]"'
_LOOKALIKES = ("MONKEY_PATCH=enabled", "KEYBOARD_LAYOUT=qwerty", "AUTHOR=alice", "TOKENIZED=yes", "KEYSTORE=/x")
# (input, redacted) lines of one diagnostic; lookalike names are ordinary configuration, not credentials.
_ROTATION = (
    *[(f"{kind}KEY: {pem}", f"{kind}KEY: [REDACTED_PEM_KEY]") for kind, pem in _PEMS.items()],
    *[
        (f"{kind.strip()}_PRIVATE_KEY={pem}", f"{kind.strip()}_PRIVATE_KEY=[REDACTED_ENV_VAR]")
        for kind, pem in _PEMS.items()
    ],
    (_CERTIFICATE, _CERTIFICATE),
    ("path=/Users/ka/app.py path=/home/alice/foo", "path=/Users/[REDACTED_USER]/app.py path=/home/[REDACTED_USER]/foo"),
    ("path=C:\\Users\\bob\\repo", "path=C:\\Users\\[REDACTED_USER]\\repo"),
    ("thought: sk-test-secret123abc", "thought: [REDACTED_API_KEY]"),
    ("jwt eyJhbGciOiJIUzI1NiJ9.eyJzdWIiOiIxMjM0In0.aBcDeF12345", "jwt [REDACTED_JWT]"),
    ("ghs_abc123DEF456ghi789jkl012; Slack xoxb-test456abcdef", "[REDACTED_API_KEY]; Slack [REDACTED_API_KEY]"),
    *[(line, line) for line in _LOOKALIKES],
    (f"Streamed: {_PEMS['OPENSSH '].rsplit('-----END', 1)[0]}", "Streamed: [REDACTED_PEM_KEY]"),
)
_CONFIGS = (
    # Decoded JSON keeps its structure; every leaf beneath a sensitive key is masked.
    (
        '{"credentials": {"apiKey": "x"}, "profiles": [{"apiKey": {"nested": "x"}}, {"apiKey": {\n  "n": "x"\n}}]}',
        f'{{"credentials": {{"apiKey": {_SAFE}}}, "profiles": [{{"apiKey": {{"nested": {_SAFE}}}}}, '
        f'{{"apiKey": {{"n": {_SAFE}}}}}]}}',
    ),
    ("{'client_secret': 'opaque'}", "{'client_secret': '[REDACTED_CREDENTIAL]'}"),
    (
        "1apiKey:\n  nested: x\ndefauthorization:\n  nested: x\nplain: 1\napiKey:\n  nested: x",
        f"1apiKey:{_SAFE}\ndefauthorization:{_SAFE}\nplain: 1\napiKey:{_SAFE}",
    ),
    (
        'apiKey: x\nclient-secret = x\n1AUTHORIZATION = x\ndefauthorization: "x"\nnullpasswd=1\nsuperclient_secret = x',
        f"apiKey: {_SAFE}\nclient-secret = {_SAFE}\n1AUTHORIZATION = {_SAFE}\ndefauthorization: {_SAFE}\n"
        f"nullpasswd={_SAFE}\nsuperclient_secret = {_SAFE}",
    ),
)


def test_credential_rotation_diagnostic_redacts_every_family_and_preserves_siblings() -> None:
    """Certificates, paths and config structure stay while every credential family is removed."""
    assert redact_text("\n".join(line for line, _ in _ROTATION)) == "\n".join(safe for _, safe in _ROTATION)
    assert [redact_structured_text(text) for text, _ in _CONFIGS] == [safe for _, safe in _CONFIGS]
    # Sensitive keys redact plain values (and everything beneath them); lookalike keys keep their data.
    arguments = {"password": "x", "auth": {"metadata": "x"}, "max_tokens": 5, "tokenizer": "bpe", "keyStore": "ks"}
    safe = {"password": "[REDACTED_CREDENTIAL]", "auth": {"metadata": "[REDACTED_CREDENTIAL]"}}
    assert redact_value(arguments) == {**arguments, **safe}


def test_redact_step_tracks_redaction_flags_and_canonical_surfaces(monkeypatch: pytest.MonkeyPatch) -> None:
    """redact_step stamps canonical surfaces only when modified and isolates fail-closed leaves."""
    assert "extra" not in _redact({"step_id": 1, "timestamp": now_iso(), "source": "user", "message": "plain"})
    # Missing optional subkeys and a pre-existing [REDACTION_FAILED] stay unflagged.
    clean = _step(
        message=[{"type": "text"}, {"type": "text", "text": _FAILED}],
        reasoning_content="plain",
        tool_calls=[{"tool_call_id": "t0", "function_name": "noop"}],
        observation={"results": [{"source_call_id": "t0", "content": None}]},
    )
    assert _redact(clean) == clean
    # Message-only redaction leaves non-text content parts untouched.
    parts = [{"type": "text", "text": "key=sk-test-secret123abc"}, {"type": "image", "source": {"path": "s.png"}}]
    message = _redact(_step("user", message=parts))
    assert message["message"] == [{"type": "text", "text": "key=[REDACTED_API_KEY]"}, parts[1]]
    assert message["extra"] == _flags("message")
    # Native tool details are an observation surface too; surfaces keep canonical order.
    multi = _redact(
        _step(
            reasoning_content="sk-reason-secret-123",
            tool_calls=[{"arguments": {"token": "v"}}],
            observation={
                "results": [{"content": "ok", "extra": {"details": {"path": "/tmp/o", "note": "TOKEN=sk-x1"}}}]
            },
        )
    )
    assert multi["observation"]["results"][0]["extra"]["details"] == {
        "path": "/tmp/o",
        "note": "TOKEN=[REDACTED_ENV_VAR]",
    }
    assert multi["extra"] == _flags("reasoning_content", "tool_calls", "observation")
    with monkeypatch.context() as patch:
        patch.setattr("daydream.redaction.scrub_literals", _boom)
        # A failed leaf on every surface is flagged even where the text already mentioned the marker.
        failed = _redact(
            _step(
                message=[{"type": "text", "text": f"Prompt on {_FAILED} and a trigger"}],
                reasoning_content="trigger",
                tool_calls=[{"arguments": {"items": ["trigger"]}}],
                observation={"results": [{"content": [{"type": "text", "text": "trigger"}]}]},
            )
        )
    assert failed["message"] == [{"type": "text", "text": _FAILED}]
    assert failed["observation"]["results"][0]["content"] == [{"type": "text", "text": _FAILED}]
    assert failed["extra"] == _flags("message", "reasoning_content", "tool_calls", "observation", failed=True)
    # Late surfaces merge in canonical order without losing prior metadata.
    merged = merge_step_redaction({**_flags("message")}, surfaces={"observation"}, failed=False)
    assert merged == _flags("message", "observation")


def test_request_context_contracts(monkeypatch: pytest.MonkeyPatch) -> None:
    """request_context normalizes, scrubs, flags failed leaves and withholds unencodable tools."""
    assert _context(None, None) == (None, None, {})
    tools = ({"name": "read", "description": _FAILED, "parameters": {"required": ("path",)}},)
    assert _context(f"{_FAILED} clean", tools) == (
        f"{_FAILED} clean",
        [{**tools[0], "parameters": {"required": ["path"]}}],
        {},
    )
    withheld = [{"_redaction": _FAILED}]
    failed = {"redacted": True, "redacted_surfaces": ["system_prompt", "tools"], "redaction_failed": True}
    with monkeypatch.context() as patch:
        patch.setattr("daydream.redaction.scrub_literals", _boom)
        assert _context("secret prompt", [{"name": "secret-reader"}]) == (_FAILED, withheld, failed)
    # Non-finite JSON values (NaN) and non-iterable tools fail closed only on tools.
    for bad in ([{"name": "read", "parameters": {"n": float("nan")}}], object()):
        assert _context("clean", bad) == ("clean", withheld, {**failed, "redacted_surfaces": ["tools"]})


def test_operator_literals_and_egress_gate_share_the_credential_shapes() -> None:
    """Env literals are scrubbed from every leaf and key; only value-shaped credentials block egress."""
    literals = environment_secrets(
        {
            "SERVICE_TOKEN": "opaque-literal-value",
            "FEATURE_AUTH": "true",
            "PROXY_AUTH": "opaque-auth-value",
            "OTEL_EXPORTER_OTLP_HEADERS": "authorization=Bearer%20opaque-header-value,malformed-fragment,x-debug=on",
            "OTEL_EXPORTER_OTLP_ENDPOINT": "https://user:opaque%40pw@collector.example.com",
            "GIT_AUTHOR_NAME": "root",
            "SSH_AUTH_SOCK": "/tmp/agent.sock",
        }
    )
    assert {"opaque-header-value", "malformed-fragment", "opaque@pw", "opaque-auth-value"} <= literals
    assert not {"true", "on", "root", "/tmp/agent.sock"} & literals
    outcome = redact({"note opaque-literal-value": ["see opaque-header-value", '{"ok":true}']}, literals=literals)
    assert outcome == RedactOutcome(
        {"note [REDACTED_CREDENTIAL]": ["see [REDACTED_CREDENTIAL]", '{"ok":true}']}, changed=True, failed=False
    )
    templates = (
        'SORT_KEY = "created_at"',
        "PRIMARY_KEY = 'id'",
        "AUTH=none",
        "API_TOKEN=${API_TOKEN}",
        'DSN = f"postgresql://{cfg.DB_USER}:{cfg.DB_PASSWORD}@{cfg.DB_HOST}:{cfg.DB_PORT}/{cfg.DB_NAME}"',
        'REMOTE = f"https://{cfg.GH_USER}:{cfg.GH_PASSWORD}@github.com/{o}/{r}.git"',
        'url = "https://{user}:{password}@registry.example.com/simple"',
        "https://user:[REDACTED_PASSWORD]@github.com/o/r.git",
    )
    secrets = (
        'token = "ghp_canaryfake123"',
        'aws_key = "AKIAIOSFODNN7EXAMPLE"',
        'openai = "sk-abcdef1234567890"',
        'jwt = "eyJhbGciOiJIUzI1NiJ9.eyJzdWIiOiIxIn0.dBjftJeZ4CVPmB92K27uhbUJU1p1r_wW1gFWFOEjXk"',
        'url = "https://api.example.com/v1/x?token=s3cr3tvalue"',
        'remote = "https://x-access-token@github.com/o/r"',
        "deploy:s3cr3tvalue@host.example.com:/srv/app",
        "postgresql://real:s3cr3tvalue@db.example.com:5432/app",
        _PEMS["RSA "],
    )
    assert not contains_blocking_secret(json.dumps({"config": "\n".join(templates)}))
    for secret in secrets:
        assert contains_blocking_secret(json.dumps({"evidence": {"lines": ["clean", secret]}})), secret
        assert not contains_blocking_secret(json.dumps(redact_structured_text(secret))), secret
    assert contains_blocking_secret(json.dumps({secrets[0]: "value"}))  # keys are scanned too
    # LLM logprob entries keep ordinary token text while still scrubbing inline secrets.
    valid = {"token": "hi", "logprob": -0.1, "top_logprobs": [{"token": "sk-abcdef1234567890", "logprob": -0.2}]}
    assert redact_value(valid) == {**valid, "top_logprobs": [{"token": "[REDACTED_API_KEY]", "logprob": -0.2}]}
    # Byte arrays, non-string tokens, extra keys, and invalid logprob types remain credentials.
    for bad in (
        {"token": "opaque", "logprob": -0.1, "bytes": [104, 105]},
        {"token": {"nested": "opaque"}, "logprob": -0.1},
        {"token": "opaque", "logprob": True},
        {"token": "opaque", "logprob": float("nan")},
        {"token": "opaque", "logprob": -0.1, "top_logprobs": [{"token": "x", "logprob": -0.1, "extra": 1}]},
    ):
        assert "opaque" not in str(redact_value(bad)), bad
