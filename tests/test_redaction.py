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
_FAILED, _NONCE = "[REDACTION_FAILED]", "1854586a2514c562d3d437defe81bd18"
_FLAGS = {"daydream_phase": "review", "daydream_run_flow": "normal"}
_PEM_KINDS = ("RSA ", "PKCS8 ", "ENCRYPTED ", "OPENSSH ", "EC ", "DSA ")
_PEMS = {kind: f"-----BEGIN {header}PRIVATE KEY-----\nMIIEKEYBODY{index}x/y+z=\n-----END {header}PRIVATE KEY-----"
         for index, (kind, header) in enumerate((k, k.replace("PKCS8 ", "")) for k in _PEM_KINDS)}
def _boom(text: str, literals: Iterable[str] = ()) -> str:
    if "secret" in text or "trigger" in text:
        raise RuntimeError("boom")
    return scrub_literals(text, literals)
def _flags(*surfaces: str, failed: bool = False) -> dict[str, Any]:
    flags = {**_FLAGS, "redacted": True, "redacted_surfaces": list(surfaces)}
    return {**flags, "redaction_failed": True} if failed else flags
def _step(source: str = "agent", **fields: object) -> dict[str, Any]:
    return {"step_id": 2, "timestamp": now_iso(), "source": source, "message": "ok", "extra": dict(_FLAGS), **fields}
def _redact(step: dict[str, Any]) -> dict[str, Any]:
    return redact_step(step)
def _context(system_prompt: str | None, tools: object) -> tuple[object, ...]:
    event = RequestEvent(prompt="go", controls=RequestControls("pi"), system_prompt=system_prompt,
                         tools=cast("Any", tools))
    _entry, record = request_context(event)
    return (None, None, {}) if record is None else (record.system_prompt, record.tools, record.extra or {})
def test_redactor_fails_closed_per_text_per_leaf_and_per_container(monkeypatch: pytest.MonkeyPatch) -> None:
    arguments = {"edits": [{"path": "/Users/alice/repo/trigger.py", "edit_type": "replace"},
                           {"path": "/Users/alice/repo/other.py", "edit_type": "delete"}], "count": 42}
    original = copy.deepcopy(arguments)
    with monkeypatch.context() as patch:
        patch.setattr("daydream.redaction.scrub_literals", _boom)
        assert redact_text("OPENAI_API_KEY=sk-leaksecret123") == _FAILED
        failed = _redact(_step("user", message="OPENAI_API_KEY=sk-leaksecret123"))
        assert (failed["message"], failed["extra"]) == (_FAILED, _flags("message", failed=True))
        step = _redact(_step(tool_calls=[{"tool_call_id": "e", "function_name": "Edit", "arguments": arguments}]))
    assert (step["tool_calls"][0]["arguments"], arguments, step["extra"]) == ({"edits": [
        {"path": _FAILED, "edit_type": "replace"}, {"path": "/Users/[REDACTED_USER]/repo/other.py",
                                                     "edit_type": "delete"}], "count": 42}, original,
        _flags("tool_calls", failed=True))
    cyclic: list[object] = ["sk-leak-cycle"]
    cyclic.append(cyclic)
    expected: RedactOutcome[Any] = RedactOutcome(_FAILED, changed=True, failed=True)
    plain = _redact({"step_id": 1, "timestamp": now_iso(), "source": "user", "message": "plain"})
    assert (redact({"items": cyclic}), "extra" in plain) == (expected, False)
    multi = _redact(_step(reasoning_content="sk-reason-secret-123", tool_calls=[{"arguments": {"token": "v"}}],
                          observation={"results": [{"content": "ok", "extra": {"details": {"note": "TOKEN=sk-x1"}}}]}))
    assert (multi["observation"]["results"][0]["extra"]["details"], multi["extra"],
            merge_step_redaction(_flags("observation"), surfaces={"message"}, failed=False)) == (
        {"note": "TOKEN=[REDACTED_ENV_VAR]"}, _flags("reasoning_content", "tool_calls", "observation"),
        _flags("message", "observation"))
def test_structured_text_boundaries_are_idempotent_and_identity_on_public_text() -> None:
    public = "defpasswd:\nplain: 1\n"
    assert (redact_structured_text(public), redact_text(public)) == (public, public)
    long = redact_structured_text("a" * 2_000 + "=x token=opaque-scan-canary")
    assert (long.startswith("a" * 2_000 + "=x token="), "opaque-scan-canary" in long) == (True, False)
    for name in ("api_key", "TOKEN"):
        residual = redact_structured_text(name + "=opaque-prefix-canary;opaque-tail-canary")
        assert ("opaque-" in residual, redact_structured_text(residual) == residual) == (False, True)
    assert redact_structured_text("TOKEN=a;API_KEY=b") == "TOKEN=[REDACTED_ENV_VAR];API_KEY=[REDACTED_ENV_VAR]"
    envelope = json.loads(redact_structured_text(json.dumps({"message": 'refresh_token="leaf-canary', "count": 0})))
    assert envelope == {"message": 'refresh_token="[REDACTED_CREDENTIAL]"', "count": 0}
    redacted = redact_structured_text("refresh_token:[REDACTED]opaque-first-canary&api_key=opaque-second-canary")
    assert (redacted, redact_structured_text(redacted)) == ('refresh_token:[REDACTED]&api_key="[REDACTED_CREDENTIAL]"',
                                                             redacted)
    for source, expected in (
            ('log apiKey: {"nested": "opaque", "q": "a\\"}b", "list": [1, {"x": 2}]} tail',
             'log apiKey: "[REDACTED_CREDENTIAL]" tail'),
            ("apiKey = ['opaque-canary', {'k': ']'}] tail", 'apiKey = "[REDACTED_CREDENTIAL]" tail'),
            ('apiKey: {"unbalanced": "opaque-canary"', 'apiKey: "[REDACTED_CREDENTIAL]"')):
        assert redact_structured_text(source) == expected
    safe = "Cookie: [REDACTED_CREDENTIAL]"
    collided = redact_structured_text(json.dumps(
        {"Cookie: first-key-canary": 1, "Cookie: second-key-canary": 2, safe: 3, safe + " (2)": 4}))
    loaded = json.loads(collided)
    assert ("-canary" in collided, redact_structured_text(collided) == collided, sorted(loaded.values()),
            {safe: 3, safe + " (2)": 4}.items() <= loaded.items()) == (False, True, [1, 2, 3, 4], True)
    marked = redact({"note sk-opaque-key-canary": "public value"}).value
    assert (marked, redact(marked).value) == ({"note [REDACTED_API_KEY]": "public value"}, marked)
_UNCHANGED = (
    f"This dispatch's host token: {_NONCE}\n", f"{_NONCE} This dispatch's host token: {_NONCE}\n",
    f'This dispatch\'s host token: "{_NONCE}"', f"This dispatch's host token: '{_NONCE}'",
    f"This dispatch's host token: `{_NONCE}`", r"\nThis dispatch\'s host token: 0000" + "\n# System Prompt",
    "This dispatch's host token: <token>", 'This dispatch\'s host token: "<32-char hex nonce>"',
    'This dispatch\'s host token: "{token}"', r'f"\nThis dispatch\'s host token: {token}\n"',
    'token = prompt.split(" ", 1)[0]', 'AUTH_TOKEN = prompt.split(" ", 1)[0]', 'API_KEY = os.environ["API_KEY"]',
    "API_KEY=get_key()", "SECRET_KEY = config.secret_key", "HOST_TOKEN = None", 'token = data["token"]',
    "token = base64.b64encode(raw)", "token = self._token", "token = obj?.auth", "token = get_token()",
    "token = get_token(\n    req\n)", "token = obj.wrap(inner(x))", "token = prefix + suffix",
    "token = cached or fallback", "token = raw if raw else default", "token = await fetch_token()", "token = None",
    "token = []", "token = {}", "if token == expected:", 'assert token == "abc"',
    "def foo(token: str, auth: bool) -> None:", "    token: str",
    'standing, _, token = d["system"].rpartition("\\nThis dispatch\'s host token: ")', "line.startswith(r'token: ')",
    "'token: ' + value", "line.startswith('token: ')", 's.split("token: ", 1)', '"token: " in line',
    '"token: ".strip()', 'x = "token: "; y = "secret: "', "class AppCredentials:\n    app_id: int\n",
    "def check(token: str) -> str:\n    if token:\n        return token\n", "gh_api(target_dir, url, auth=auth)",
    'f"token: {token!r}"')
_MUST_REDACT = (
    ("This dispatch's host token: sk-real-secret-123456", "sk-real-secret-123456"),
    ("This dispatch's host token: Bearer opaque-real-secret", "opaque-real-secret"),
    ("This dispatch's host token: opaque-real-secret", "opaque-real-secret"),
    ('This dispatch\'s host token: "opaque-real-secret"', "opaque-real-secret"),
    (f"This dispatch's host token: {_NONCE};opaque-tail", "opaque-tail"),
    ('token = "opaque-real-secret"', "opaque-real-secret"), ("token = 'opaque-real-secret'", "opaque-real-secret"),
    ("token = opaque-real-secret", "opaque-real-secret"), ("token = v1.a9f8e7d6c5b4", "a9f8e7d6c5b4"),
    ("token = live.secret123", "secret123"), ("token = key.aBcDeFgHiJkLmN", "aBcDeFgHiJkLmN"),
    ("token = key.xxYyyZzzMmmNnnPpp", "xxYyyZzzMmmNnnPpp"), ("token = deadbeef + x", "deadbeef"),
    ("API_KEY = v1.a9f8e7d6c5b4", "a9f8e7d6c5b4"), ("DB_PASSWORD=p4ssw0rd(secret)", "p4ssw0rd"),
    ("DB_PASSWORD=p4ssw0rd(secret)", "secret"), ("PASSWORD=hunter2(p@ss)", "hunter2"),
    ("PASSWORD = hunter2(p@ss)", "p@ss"), ("PASSWORD=foo.bar(a,p@ss)", "p@ss"), ("API_KEY=foo.bar(1)tail", "tail"),
    ("API_KEY=mykey(secret)", "mykey"), ("password=hunter2(p@ss)", "hunter2"), ("token = secret1234(x)", "secret1234"),
    ("API_KEY=mykey(1)tail", "tail"), ('API_KEY = "real-secret-literal"', "real-secret-literal"),
    ('token = make_token(secret="nested-secret")', "nested-secret"),
    ('API_KEY = get("sk-nested-key-123456")', "sk-nested-key-123456"),
    ("User's config has token='opaque-apostrophe-secret'", "opaque-apostrophe-secret"),
    ("users' token='opaque-plural-secret'", "opaque-plural-secret"),
    ('error: unmatched " in input; token="real-unmatched-secret"', "real-unmatched-secret"),
    *[(f'error: unmatched " in input; password="{v}"', "hunter2") for v in (';hunter2', ',hunter2', '#hunter2')],
    *[(f'err: unmatched "; password="{v}"; note="', c) for v, c in ((';hunter2', "hunter2"), (',hunter2', "hunter2"),
                                                                     ('#hunter2', "hunter2"), ('.secret', "secret"),
                                                                     (')hunter2', "hunter2"))],
    ("log: password=hunter2 and status=401", "hunter2"), ("log: password = mysecret or try again", "mysecret"),
    ('Client(password="password")', '"password"'), ("curl -d password=password", "=password"),
    ("apiKey: {secret: opaque-canary}", "opaque-canary"), ('"apiKey":\n  nested: opaque-quoted-yaml\n',
                                                           "opaque-quoted-yaml"),
    ('if token:\n    password = "nested-in-if-secret"\n', "nested-in-if-secret"),
    ("x" * 300 + " if token:\n    nested: opaque-long-line-canary\n", "opaque-long-line-canary"),
    ('x = "token: "; secret="tail"', '"tail"'), (f"This dispatch's host token: {_NONCE}; api_key=tail", "=tail"))
def test_host_token_framing_and_code_expressions_stay_while_literals_redact() -> None:
    for sample in _UNCHANGED:
        assert redact(sample) == RedactOutcome(sample, changed=False, failed=False), sample
    for sample, canary in _MUST_REDACT:
        redacted = redact_structured_text(sample)
        assert (canary in redacted, redact_structured_text(redacted) == redacted) == (False, True), sample
    assert redact_structured_text('x = "token: "; secret="tail"') == 'x = "token: "; secret="[REDACTED_CREDENTIAL]"'
    assert redact_structured_text(f"This dispatch's host token: {_NONCE}; api_key=t").endswith(
        f'{_NONCE}; api_key="[REDACTED_CREDENTIAL]"')
    framing = {"system": f"Policy\nThis dispatch's host token: {_NONCE}\n", "code": _UNCHANGED[10]}
    step = _step(message=f"{_NONCE} {framing['system']}Checked `{_UNCHANGED[10]}`.", reasoning_content=_UNCHANGED[9])
    assert (not contains_blocking_secret(json.dumps(framing)), _context(framing["system"], None), _redact(step)) == (
        True, (framing["system"], None, {}), step)
@pytest.mark.parametrize("form", ["mapping", "json", "json-string"])
@pytest.mark.parametrize(("kind", "field"), [("api_key", "key"), ("oauth", "access")])
def test_native_tagged_credentials_use_context_without_masking_public_keys(form: str, kind: str, field: str) -> None:
    secrets = {"key": "opaque-native-key-canary"} if kind == "api_key" else {
        "refresh": "opaque-native-refresh-canary", "accountId": "offline-account", "expires": 9000000000,
        "access": "[REDACTED_API_KEY]opaque-native-access-canary"}
    credential = {"type": kind, **secrets} if form == "mapping" else {**secrets, "type": kind}
    public = {"type": "record", "key": "public-key", "access": "public-access", "refresh": "public-refresh"}
    payload = {"data": credential, "public": public, "usage": {"input": 0, "output": None}}
    original, text = copy.deepcopy(payload), json.dumps(
        json.dumps(payload) if form == "json-string" else payload)
    loaded: Any = redact_value(payload) if form == "mapping" else json.loads(redact_structured_text(text))
    result: dict[str, Any] = json.loads(loaded) if form == "json-string" else loaded
    assert ("-canary" in json.dumps(result), {k: result[k] for k in ("public", "usage")}, result["data"]["type"],
            result["data"].get("accountId"), result["data"][field] in {"[REDACTED_API_KEY]", "[REDACTED_CREDENTIAL]"},
            payload == original, redact_value(result) == result) == (
        False, {"public": public, "usage": payload["usage"]}, kind, secrets.get("accountId"), True, True, True)
    safe = json.dumps({"type": kind, field: "[REDACTED_API_KEY]"})[:-1]
    assert (redact_structured_text(safe) == safe, redact_structured_text(safe[:-1]) == safe[:-1]) == (True, True)
_FRAGMENT = '{"type":"KIND","FIELD":"opaque-context-canary'
_RECORD = '{"type":"KIND","FIELD":"opaque-context-canary"}'
_NATIVE_AUTH_FRAGMENTS = (
    *[(p + t, (p,)) for p in ("", '{"data":', "Here's the data: ", 'Read "data: ', "it's\n", '"')
      for t in (_FRAGMENT, '{"FIELD":"opaque-context-canary","type":"KIND"')],
    *[(p + t, ()) for p in ("", '{"data":') for t in (
        r'{"ty\u0070e":"ESC_KIND","ESC_FIELD":"opaque-context-canary',
        r'{"ESC_FIELD":"opaque-context-canary","ty\u0070e":"ESC_KIND"')],
    ("Read " + json.dumps("data: " + _RECORD) + " trailing prose", ("Read ", "data: ")),
    ("Read " + json.dumps("data: " + _RECORD[:-2]), ("Read ", "data: ")),
    ("Read " + json.dumps("outer prose: " + json.dumps("data: " + _RECORD)), ("Read ", "data: ")))
@pytest.mark.parametrize("kind", ["api_key", "oauth"])
def test_native_auth_fragments_respect_observed_scope(kind: str) -> None:
    field = "key" if kind == "api_key" else "access"
    escaped = {"ESC_KIND": f"\\u{ord(kind[0]):04x}{kind[1:]}", "ESC_FIELD": f"\\u{ord(field[0]):04x}{field[1:]}"}
    for source, public in _NATIVE_AUTH_FRAGMENTS:
        text = source
        for name, value in (*escaped.items(), ("KIND", kind), ("FIELD", field)):
            text = text.replace(name, value)
        result = redact_structured_text(text)
        assert ("opaque-context-canary" in result, all(v in result for v in public),
                redact_structured_text(result) == result) == (False, True, True), text
    assert "opaque" not in redact_structured_text('{"type":"oauth","refresh":"opaque-context-canary')
    assert "u004" not in redact_structured_text('{"type":"api_key","key":"[REDACTED]\\u004')
    nested = json.dumps('{"type":"api_key"}')[1:-1]
    for text in ('{"key":"public-before-type', '{"key":"public-sibling","note":"' + nested + '"} trailing'):
        assert redact_structured_text(text) == text
_CERTIFICATE = "-----BEGIN CERTIFICATE-----\nMIIDdzCCAl+gAwIBAgIEAgAAuTANBgkq\n-----END CERTIFICATE-----"
_SAFE = '"[REDACTED_CREDENTIAL]"'
_LOOKALIKES = ("MONKEY_PATCH=enabled", "KEYBOARD_LAYOUT=qwerty", "AUTHOR=alice", "TOKENIZED=yes", "KEYSTORE=/x")
_HEADERS = ("Authorization", "Proxy-Authorization", "X-Api-Key", "X-Auth-Token", "Cookie", "Set-Cookie")
_ROTATION = (
    *[(f"{k}KEY: {pem}", f"{k}KEY: [REDACTED_PEM_KEY]") for k, pem in _PEMS.items()],
    *[(f"{k.strip()}_PRIVATE_KEY={pem}", f"{k.strip()}_PRIVATE_KEY=[REDACTED_ENV_VAR]") for k, pem in _PEMS.items()],
    (_CERTIFICATE, _CERTIFICATE), ("path=C:\\Users\\bob\\repo", "path=C:\\Users\\[REDACTED_USER]\\repo"),
    ("path=/Users/ka/app.py path=/home/alice/foo", "path=/Users/[REDACTED_USER]/app.py path=/home/[REDACTED_USER]/foo"),
    ("thought: sk-test-secret123abc", "thought: [REDACTED_API_KEY]"),
    ("jwt eyJhbGciOiJIUzI1NiJ9.eyJzdWIiOiIxMjM0In0.aBcDeF12345", "jwt [REDACTED_JWT]"),
    ("ghs_abc123DEF456ghi789jkl012; Slack xoxb-test456abcdef", "[REDACTED_API_KEY]; Slack [REDACTED_API_KEY]"),
    *[(line, line) for line in _LOOKALIKES], *[(f"{n}: opaque-sentinel", f"{n}: {_SAFE}") for n in _HEADERS],
    ("  authorization: Bearer opaque-token-xyz", "  authorization: Bearer [REDACTED_CREDENTIAL]"),
    ('curl -H "Authorization: Bearer opaque-token-xyz" https://api',
     'curl -H "Authorization: Bearer [REDACTED_CREDENTIAL]" https://api'),
    ("Cookie: session=opaque-sentinel", f"Cookie: {_SAFE}"),
    ("saw Authorization: Bearer opaque-token-xyz in it", "saw Authorization: Bearer [REDACTED_CREDENTIAL] in it"),
    (f"Streamed: {_PEMS['OPENSSH '].rsplit('-----END', 1)[0]}", "Streamed: [REDACTED_PEM_KEY]"))
_CONFIGS = (
    ('{"credentials": {"apiKey": "x"}, "profiles": [{"apiKey": {"nested": "x"}}, {"apiKey": {\n  "n": "x"\n}}]}',
     f'{{"credentials": {{"apiKey": {_SAFE}}}, "profiles": [{{"apiKey": {{"nested": {_SAFE}}}}}, '
     f'{{"apiKey": {{"n": {_SAFE}}}}}]}}'),
    ("{'client_secret': 'opaque'}", "{'client_secret': '[REDACTED_CREDENTIAL]'}"),
    ("1apiKey:\n  nested: x\ndefauthorization:\n  nested: x\nplain: 1\napiKey:\n  nested: x",
     f"1apiKey:{_SAFE}\ndefauthorization:{_SAFE}\nplain: 1\napiKey:{_SAFE}"),
    ('apiKey: x\nclient-secret = x\n1AUTHORIZATION = x\ndefauthorization: "x"\nnullpasswd=1\nsuperclient_secret = x',
     f"apiKey: {_SAFE}\nclient-secret = {_SAFE}\n1AUTHORIZATION = {_SAFE}\ndefauthorization: {_SAFE}\n"
     f"nullpasswd={_SAFE}\nsuperclient_secret = {_SAFE}"))
def test_credential_rotation_diagnostic_redacts_every_family_and_preserves_siblings() -> None:
    assert (redact_text("\n".join(line for line, _ in _ROTATION)) == "\n".join(safe for _, safe in _ROTATION),
            [redact_structured_text(text) for text, _ in _CONFIGS] == [safe for _, safe in _CONFIGS]) == (True, True)
    arguments = {"password": "x", "auth": {"metadata": "x"}, "max_tokens": 5, "tokenizer": "bpe", "keyStore": "ks"}
    assert redact_value(arguments) == {**arguments, "password": "[REDACTED_CREDENTIAL]",
                                       "auth": {"metadata": "[REDACTED_CREDENTIAL]"}}
def test_request_context_contracts(monkeypatch: pytest.MonkeyPatch) -> None:
    tools = ({"name": "read", "description": _FAILED, "parameters": {"required": ("path",)}},)
    withheld = [{"_redaction": _FAILED}]
    failed = {"redacted": True, "redacted_surfaces": ["system_prompt", "tools"], "redaction_failed": True}
    assert (_context(None, None), _context(f"{_FAILED} clean", tools)) == (
        (None, None, {}), (f"{_FAILED} clean", [{**tools[0], "parameters": {"required": ["path"]}}], {}))
    with monkeypatch.context() as patch:
        patch.setattr("daydream.redaction.scrub_literals", _boom)
        assert _context("secret prompt", [{"name": "secret-reader"}]) == (_FAILED, withheld, failed)
    for bad in ([{"name": "read", "parameters": {"n": float("nan")}}], object()):
        assert _context("clean", bad) == ("clean", withheld, {**failed, "redacted_surfaces": ["tools"]})
def test_operator_literals_and_egress_gate_share_the_credential_shapes() -> None:
    literals = environment_secrets({
        "SERVICE_TOKEN": "opaque-literal-value", "FEATURE_AUTH": "true", "PROXY_AUTH": "opaque-auth-value",
        "OTEL_EXPORTER_OTLP_HEADERS": "authorization=Bearer%20opaque-header-value,malformed-fragment,x-debug=on",
        "OTEL_EXPORTER_OTLP_ENDPOINT": "https://user:opaque%40pw@collector.example.com", "GIT_AUTHOR_NAME": "root",
        "SSH_AUTH_SOCK": "/tmp/agent.sock"})
    outcome = redact({"note opaque-literal-value": ["see opaque-header-value", '{"ok":true}']}, literals=literals)
    assert ({"opaque-header-value", "malformed-fragment", "opaque@pw", "opaque-auth-value"} <= literals,
            not {"true", "on", "root", "/tmp/agent.sock"} & literals, outcome == RedactOutcome(
                {"note [REDACTED_CREDENTIAL]": ["see [REDACTED_CREDENTIAL]", '{"ok":true}']}, changed=True,
                failed=False)) == (True, True, True)
    templates = ('SORT_KEY = "created_at"', "PRIMARY_KEY = 'id'", "AUTH=none", "API_TOKEN=${API_TOKEN}",
                 'DSN = f"postgresql://{cfg.DB_USER}:{cfg.DB_PASSWORD}@{cfg.DB_HOST}:{cfg.DB_PORT}/{cfg.DB_NAME}"',
                 'REMOTE = f"https://{cfg.GH_USER}:{cfg.GH_PASSWORD}@github.com/{o}/{r}.git"',
                 'url = "https://{user}:{password}@registry.example.com/simple"',
                 "https://user:[REDACTED_PASSWORD]@github.com/o/r.git")
    secrets = ('token = "ghp_canaryfake123"', 'aws_key = "AKIAIOSFODNN7EXAMPLE"', 'openai = "sk-abcdef1234567890"',
               'jwt = "eyJhbGciOiJIUzI1NiJ9.eyJzdWIiOiIxIn0.dBjftJeZ4CVPmB92K27uhbUJU1p1r_wW1gFWFOEjXk"',
               'url = "https://api.example.com/v1/x?token=s3cr3tvalue"',
               'remote = "https://x-access-token@github.com/o/r"', "deploy:s3cr3tvalue@host.example.com:/srv/app",
               "postgresql://real:s3cr3tvalue@db.example.com:5432/app", _PEMS["RSA "])
    assert not contains_blocking_secret(json.dumps({"config": "\n".join(templates)}))
    for secret in secrets:
        assert (contains_blocking_secret(json.dumps({"evidence": {"lines": ["clean", secret]}})),
                contains_blocking_secret(json.dumps(redact_structured_text(secret)))) == (True, False), secret
    assert contains_blocking_secret(json.dumps({secrets[0]: "value"}))
    valid = {"token": "hi", "logprob": -0.1, "top_logprobs": [{"token": "sk-abcdef1234567890", "logprob": -0.2}]}
    assert redact_value(valid) == {**valid, "top_logprobs": [{"token": "[REDACTED_API_KEY]", "logprob": -0.2}]}
    for bad in ({"token": "opaque", "logprob": -0.1, "bytes": [104, 105]},
                {"token": {"nested": "opaque"}, "logprob": -0.1}, {"token": "opaque", "logprob": True},
                {"token": "opaque", "logprob": float("nan")},
                {"token": "opaque", "logprob": -0.1, "top_logprobs": [{"token": "x", "logprob": -0.1, "extra": 1}]}):
        assert "opaque" not in str(redact_value(bad)), bad
