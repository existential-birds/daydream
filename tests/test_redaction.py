"""Redaction positives, clean-input negatives, field coverage, and fail-closed behavior."""

from __future__ import annotations

import copy
import json
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import pytest

from daydream import redaction as redaction_mod
from daydream.backends import RequestControls, RequestEvent
from daydream.clock import now_iso
from daydream.evidence.steps import merge_step_redaction, redact_step, request_context
from daydream.redaction import (
    RedactOutcome,
    contains_blocking_secret,
    environment_secrets,
    redact,
    redact_structured_text,
    redact_value,
)

Step = dict[str, Any]


_REAL_PLAIN = redaction_mod._redact_plain


@dataclass(frozen=True)
class _Context:
    system_prompt: str | None
    tools: list[Any] | None
    redacted: bool
    redacted_surfaces: tuple[str, ...]
    redaction_failed: bool


def _context(system_prompt: str | None, tools: Any) -> _Context:
    """The redacted request-context record of one effective request, or an empty context."""
    _entry, record = request_context(RequestEvent(prompt="go", controls=RequestControls("pi"),
                                                  system_prompt=system_prompt, tools=tools))
    if record is None:
        return _Context(None, None, False, (), False)
    flags = record.extra or {}
    return _Context(record.system_prompt, record.tools, bool(flags.get("redacted")),
                    tuple(flags.get("redacted_surfaces", ())), bool(flags.get("redaction_failed")))


def _boom(text: str, literals: Any = ()) -> str:
    """Fail the text policy on leaves that mention a secret or trigger; keys and other leaves stay real."""
    if "secret" in text or "trigger" in text:
        raise RuntimeError("boom")
    return _REAL_PLAIN(text, literals)


def _present(**fields: Any) -> dict[str, Any]:
    return {key: value for key, value in fields.items() if value is not None}


def _check_case(check: Callable[..., None], case: tuple[Any, ...]) -> None:
    """Run one table row, naming it in the failure report."""
    try:
        check(*case)
    except BaseException as error:
        error.add_note(f"redaction case: {case!r}")
        raise


def _user_step(message: Any) -> Step:
    """Construct a minimal user Step with *message* (test helper)."""
    return {"step_id": 1, "timestamp": now_iso(), "source": "user", "message": message,
            "extra": {"daydream_phase": "review", "daydream_run_flow": "normal"}}


def _agent_step(message: str = "ok", reasoning_content: str | None = None,
    tool_calls: list[dict[str, Any]] | None = None, observation: dict[str, Any] | None = None,
) -> Step:
    """Construct a minimal agent step (test helper)."""
    return _present(step_id=2, timestamp=now_iso(), source="agent", model_name="opus", message=message,
        reasoning_content=reasoning_content, tool_calls=tool_calls, observation=observation,
        extra={"daydream_phase": "review", "daydream_run_flow": "normal"},
    )


def test_redactor_fails_closed_per_rule_per_key_and_per_field(monkeypatch: pytest.MonkeyPatch) -> None:
    class _BoomPattern:
        def sub(self, *_args: object, **_kwargs: object) -> str:
            raise RuntimeError("boom")

    # A failing first rule replaces the whole text.
    with monkeypatch.context() as patch:
        patch.setattr(redaction_mod, "_REDACTION_RULES",
                      ((_BoomPattern(), "[REDACTED_API_KEY]"), *redaction_mod._REDACTION_RULES[1:]))
        assert redaction_mod.redact_text("OPENAI_API_KEY=sk-leakthis123") == "[REDACTION_FAILED]"
        out = redact_step(_user_step("OPENAI_API_KEY=sk-leakthis123"))
        assert out["message"] == "[REDACTION_FAILED]"
        assert out["extra"] == {
            "daydream_phase": "review",
            "daydream_run_flow": "normal",
            "redacted": True,
            "redacted_surfaces": ["message"],
            "redaction_failed": True,
        }

    # A failing leaf loses only itself; siblings and the caller's mapping survive.
    arguments = {'edits': [{'path': '/Users/alice/repo/trigger.py', 'edit_type': 'replace'},
                           {'path': '/Users/alice/repo/other.py', 'edit_type': 'delete'}],
                 'count': 42, 'flags': ['a', 'b'], 'config': {'x': 1, 'y': [1, 2, 3]}}
    original = copy.deepcopy(arguments)
    with monkeypatch.context() as patch:
        patch.setattr(redaction_mod, '_redact_plain', _boom)
        step = redact_step(_agent_step(tool_calls=[dict(
            tool_call_id='edit', function_name='Edit', arguments=arguments,
        )]))
    result = step["tool_calls"][0]["arguments"]
    assert result['count'] == 42 and result['flags'] == ['a', 'b'] and result['config'] == arguments['config']
    assert result['edits'] == [{'path': '[REDACTION_FAILED]', 'edit_type': 'replace'},
                               {'path': '/Users/[REDACTED_USER]/repo/other.py', 'edit_type': 'delete'}]
    assert arguments == original
    assert step["extra"] == {
        "daydream_phase": "review",
        "daydream_run_flow": "normal",
        "redacted": True,
        "redacted_surfaces": ["tool_calls"],
        "redaction_failed": True,
    }

    # An unexpected container failure (a reference cycle) withholds that surface whole, never raw text.
    cyclic: list[object] = ["sk-leak-cycle"]
    cyclic.append(cyclic)
    outcome: RedactOutcome[object] = redact({"items": cyclic})
    assert outcome == RedactOutcome("[REDACTION_FAILED]", changed=True, failed=True)


_PKCS1_PEM = (
    "-----BEGIN RSA PRIVATE KEY-----\n"
    "MIIEpAIBAAKCAQEA0Z3VS5JJcds3xfn/ygWyF8PbnGPgjF\n"
    "-----END RSA PRIVATE KEY-----"
)
_PKCS8_PEM = ("-----BEGIN PRIVATE KEY-----\n" "MIIEvgIBADANBgkqhkiG9w0BAQEFAASC\n" "-----END PRIVATE KEY-----")
_ENCRYPTED_PEM = (
    "-----BEGIN ENCRYPTED PRIVATE KEY-----\n"
    "MIIFCTBHBgkqhkiG9w0BBQ0wOjANBglghkgBZQMEAwEFENCRYPTEDKEYBODY\n"
    "-----END ENCRYPTED PRIVATE KEY-----"
)
_OPENSSH_PEM = (
    "-----BEGIN OPENSSH PRIVATE KEY-----\n"
    "b3BlbnNzaC1rZXktdjEAAAAABG5vbmUAAAAEbm9uZQAAAAEAAABlOPENSSHKEYBODY\n"
    "-----END OPENSSH PRIVATE KEY-----"
)
_EC_PEM = (
    "-----BEGIN EC PRIVATE KEY-----\n"
    "MHcCAQEEIBF8XZQ6ECKEYBODYwJ5fWx8+1FcQ2rY=\n"
    "-----END EC PRIVATE KEY-----"
)
_DSA_PEM = (
    "-----BEGIN DSA PRIVATE KEY-----\n"
    "MIH3AgEAAkEA8qWq6Q2DSAKEYBODYB5QhJ9zQ2nLr3U=\n"
    "-----END DSA PRIVATE KEY-----"
)


def test_structured_text_boundaries_are_idempotent_and_identity_on_public_text() -> None:
    public = 'defpasswd:\nplain: 1\n'
    assert redact_structured_text(public) == public
    assert redaction_mod.redact_text(public) == public
    long_key = 'a' * 2_000 + '=x token=opaque-scan-canary'
    long_result = redact_structured_text(long_key)
    assert long_result.startswith('a' * 2_000 + '=x token=') and 'opaque-scan-canary' not in long_result
    # An internal semicolon cannot expose the residual of a sensitive assignment.
    for name in ('api_key', 'TOKEN'):
        residual = redact_structured_text(name + '=opaque-prefix-canary;opaque-tail-canary')
        assert 'opaque-' not in residual and redact_structured_text(residual) == residual, name
    assert redact_structured_text('TOKEN=a;API_KEY=b') == 'TOKEN=[REDACTED_ENV_VAR];API_KEY=[REDACTED_ENV_VAR]'
    # An unterminated secret leaf inside a JSON string keeps the envelope valid and its siblings intact.
    envelope = json.loads(redact_structured_text(json.dumps({'message': 'refresh_token="leaf-canary', 'count': 0})))
    assert 'leaf-canary' not in json.dumps(envelope) and envelope['count'] == 0
    redacted = redact_structured_text('refresh_token:[REDACTED]opaque-first-canary&api_key=opaque-second-canary')
    assert redacted == 'refresh_token:[REDACTED]&api_key="[REDACTED_CREDENTIAL]"'
    assert redact_structured_text(redacted) == redacted
    # Inline brace/bracket values are consumed whole, quote-aware, through their matching close or text end.
    for source, expected in (
        ('log apiKey: {"nested": "opaque-canary", "q": "a\\"}b", "list": [1, {"x": 2}]} tail',
         'log apiKey: "[REDACTED_CREDENTIAL]" tail'),
        ("apiKey = ['opaque-canary', {'k': ']'}] tail", 'apiKey = "[REDACTED_CREDENTIAL]" tail'),
        ('apiKey: {"unbalanced": "opaque-canary"', 'apiKey: "[REDACTED_CREDENTIAL]"'),
    ):
        assert redact_structured_text(source) == expected
    # Secret-bearing keys that redact alike keep every entry, without displacing an existing public key.
    safe = 'Cookie: [REDACTED_CREDENTIAL]'
    colliding = {'Cookie: first-key-canary': 1, 'Cookie: second-key-canary': 2, safe: 3, safe + ' (2)': 4}
    collided = redact_structured_text(json.dumps(colliding))
    assert '-canary' not in collided and redact_structured_text(collided) == collided
    assert sorted(json.loads(collided).values()) == [1, 2, 3, 4]
    assert {safe: 3, safe + ' (2)': 4}.items() <= json.loads(collided).items()
    # A key redacted on an earlier pass is a marker, not a credential name: its public value survives re-redaction.
    marked = redact({'note sk-opaque-key-canary': 'public value'}).value
    assert marked == {'note [REDACTED_API_KEY]': 'public value'} and redact(marked).value == marked
    _assert_host_token_and_code_expression_boundaries()


def _assert_host_token_and_code_expression_boundaries() -> None:
    """Host-token framing lines and non-literal code expressions stay intact without weakening secrets."""
    nonce = "1854586a2514c562d3d437defe81bd18"
    unchanged = (
        f"This dispatch's host token: {nonce}\n",
        f"{nonce} This dispatch's host token: {nonce}\n",
        f'This dispatch\'s host token: "{nonce}"',
        f"This dispatch's host token: '{nonce}'",
        f"This dispatch's host token: `{nonce}`",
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
    for sample in unchanged:
        outcome = redact(sample)
        assert outcome == RedactOutcome(sample, changed=False, failed=False), sample
    assert not contains_blocking_secret(json.dumps({
        "system": f"Policy\nThis dispatch's host token: {nonce}\n",
        "code": 'token = prompt.split(" ", 1)[0]',
    }))

    must_redact = (
        ("This dispatch's host token: sk-real-secret-123456", "sk-real-secret-123456"),
        ("This dispatch's host token: Bearer opaque-real-secret", "opaque-real-secret"),
        ("This dispatch's host token: opaque-real-secret", "opaque-real-secret"),
        ('This dispatch\'s host token: "opaque-real-secret"', "opaque-real-secret"),
        (f"This dispatch's host token: {nonce};opaque-tail", "opaque-tail"),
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
        ("PASSWORD=hunter2(p@ss)", "p@ss"),
        ("PASSWORD = hunter2(p@ss)", "p@ss"),
        ("PASSWORD=foo.bar(p@ss)", "p@ss"),
        ("PASSWORD=foo.bar(a,p@ss)", "p@ss"),
        ("API_KEY=foo.bar(1)tail", "tail"),
        ("API_KEY=mykey(secret)", "mykey"),
        ("API_KEY=mykey(secret)", "secret"),
        ("password=hunter2(p@ss)", "hunter2"),
        ("token = secret1234(x)", "secret1234"),
        ("API_KEY=mykey(1)tail", "mykey"),
        ("API_KEY=mykey(1)tail", "tail"),
        ('API_KEY = "real-secret-literal"', "real-secret-literal"),
        ('token = make_token(secret="nested-secret")', "nested-secret"),
        ('API_KEY = get("sk-nested-key-123456")', "sk-nested-key-123456"),
        ("User's config has token='opaque-apostrophe-secret'", "opaque-apostrophe-secret"),
        ("users' token='opaque-plural-secret'", "opaque-plural-secret"),
        ('error: unmatched " in input; token="real-unmatched-secret"', "real-unmatched-secret"),
        ('error: unmatched " in input; token="in-secret-value"', "in-secret-value"),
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
    )
    for sample, canary in must_redact:
        redacted = redact_structured_text(sample)
        assert canary not in redacted, sample
        assert redact_structured_text(redacted) == redacted, sample
    # Closing-quote preservation still redacts trailing secrets on the same line, and host-token keeps its nonce.
    for sample, expected in (
        ('x = "token: "; secret="tail"', 'x = "token: "; secret="[REDACTED_CREDENTIAL]"'),
        (
            f"This dispatch's host token: {nonce}; api_key=tail",
            f'This dispatch\'s host token: {nonce}; api_key="[REDACTED_CREDENTIAL]"',
        ),
    ):
        assert redact_structured_text(sample) == expected
        assert redact_structured_text(expected) == expected
    # Committed-review request context and step keep host-token parity and code unflagged (#2078).
    host_prompt = f"Review policy.\nThis dispatch's host token: {nonce}\n"
    assert _context(host_prompt, None) == _Context(host_prompt, None, False, (), False)
    code_step = _agent_step(
        message=f'{nonce} This dispatch\'s host token: {nonce}\nChecked `token = prompt.split(" ", 1)[0]`.',
        reasoning_content='Checking f"\\nThis dispatch\'s host token: {token}\\n".',
        observation={"results": [{"source_call_id": "r1", "content": 'token = prompt.split(" ", 1)[0]\n'}]},
    )
    code_out = redact_step(code_step)
    assert code_out["message"] == code_step["message"] and "redacted" not in code_out["extra"]


_NATIVE_TAGGED_CASES = (
    *[('oauth', 'type-first', form, False) for form in ('mapping', 'json', 'json-string', 'text-parts', 'arguments')],
    ('api_key', 'type-last', 'mapping', True),
    ('oauth', 'type-last', 'json', True),
)


def test_native_tagged_credentials_use_context_without_masking_public_keys() -> None:
    for case in _NATIVE_TAGGED_CASES:
        _check_case(_assert_native_tagged_credential_redacted, case)


def _assert_native_tagged_credential_redacted(kind: str, order: str, form: str, marked: bool) -> None:
    credential: dict[str, object] = ({'type': kind, 'key': 'opaque-native-key-canary'} if kind == 'api_key' else
        {'type': kind, 'access': 'opaque-native-access-canary', 'refresh': 'opaque-native-refresh-canary',
         'accountId': 'offline-account', 'expires': 9000000000})
    field = 'key' if kind == 'api_key' else 'access'
    if marked:
        credential[field] = '[REDACTED_API_KEY]' + str(credential[field])
    if order == 'type-last':
        credential = dict(reversed(list(credential.items())))
    public = {'type': 'record', 'key': 'ordinary-public-key', 'access': 'ordinary-public-access',
              'refresh': 'ordinary-public-refresh'}
    payload = {'data': credential, 'public': public, 'usage': {'input': 0, 'output': None}}
    original = copy.deepcopy(payload)
    if form == 'mapping':
        result = redact_value(payload)
        assert redact_value(result) == result
    elif form == 'arguments':
        out = redact_step(_agent_step(tool_calls=[dict(
            tool_call_id='auth', function_name='Inspect', arguments=credential,
        )]))
        assert out.get("tool_calls") is not None
        result = {**payload, 'data': out["tool_calls"][0]["arguments"]}
    elif form == 'text-parts':
        out = redact_step(_agent_step(observation=dict(results=[dict(
            content=[dict(type='text', text=json.dumps(payload))],
        )])))
        assert out.get("observation") is not None
        parts = out["observation"]["results"][0]["content"]
        assert isinstance(parts, list) and isinstance(parts[0]["text"], str)
        result = json.loads(parts[0]["text"])
    else:
        text = json.dumps(payload)
        text = json.dumps(text) if form == 'json-string' else text
        redacted = redact_structured_text(text)
        assert redact_structured_text(redacted) == redacted
        result = json.loads(redacted)
        result = json.loads(result) if form == 'json-string' else result
    assert '-canary' not in json.dumps(result)
    assert result['public'] == public
    assert result['usage'] == {'input': 0, 'output': None}
    assert result['data']['type'] == kind
    if marked:
        assert result['data'][field] == '[REDACTED_API_KEY]'
    if kind == 'oauth':
        assert result['data']['accountId'] == 'offline-account' and result['data']['expires'] == 9000000000
    assert payload == original
    safe = json.dumps({'type': kind, field: '[REDACTED_API_KEY]'})[:-1]
    assert redact_structured_text(safe) == safe
    assert redact_structured_text(safe[:-1]) == safe[:-1]


_NATIVE_FRAGMENT = '{"type":"KIND","FIELD":"opaque-context-canary'


# A native type tag anywhere in a truncated or prose-embedded record arms its credential fields;
# Pi's own stream is additionally scrubbed of its auth.json literals at the adapter boundary.
_NATIVE_AUTH_FRAGMENT_CASES = (
    *[(kind, prefix + text, 'opaque-context-canary', (prefix,)) for kind in ('api_key', 'oauth')
      for prefix in ('', '{"data":', "Here's the data: ", 'Read "data: ', "it's here\n", '"')
      for text in (_NATIVE_FRAGMENT, '{"FIELD":"opaque-context-canary","type":"KIND"')],
    *[(kind, prefix + text, 'opaque-context-canary', ()) for kind in ('api_key', 'oauth') for prefix in ('', '{"data":')
      for text in (r'{"ty\u0070e":"ESC_KIND","ESC_FIELD":"opaque-context-canary',
                   r'{"ESC_FIELD":"opaque-context-canary","ty\u0070e":"ESC_KIND"')],
    *[(kind, source, 'opaque-context-canary', ('Read ', 'data: ')) for kind in ('api_key', 'oauth')
      for record in ['{"type":"KIND","FIELD":"opaque-context-canary"}']
      for source in ('Read ' + json.dumps('data: ' + record) + ' trailing prose',
                     'Read ' + json.dumps('data: ' + record[:-2]),
                     'Read ' + json.dumps('outer prose: ' + json.dumps('data: ' + record)))],
    ('oauth', '{"type":"KIND","refresh":"opaque-context-canary', 'opaque-context-canary', ()),
    ('api_key', '{"type":"KIND","FIELD":"[REDACTED]' + chr(92) + 'u004', 'u004', ()),
    ('api_key', '{"key":"public-before-type', '', ('public-before-type',)),
    ('api_key', '{"key":"public-sibling","note":"' + json.dumps('{"type":"KIND"}')[1:-1] + '"} trailing',
     '', ('public-sibling',)),
)


def test_native_auth_fragments_respect_observed_scope() -> None:
    for case in _NATIVE_AUTH_FRAGMENT_CASES:
        _check_case(_assert_native_auth_fragment_scope, case)


def _assert_native_auth_fragment_scope(kind: str, source: str, private: str, public: tuple[str, ...]) -> None:
    field = 'key' if kind == 'api_key' else 'access'
    text = source.replace('ESC_KIND', f'{chr(92)}u{ord(kind[0]):04x}{kind[1:]}') \
        .replace('ESC_FIELD', f'{chr(92)}u{ord(field[0]):04x}{field[1:]}') \
        .replace('KIND', kind).replace('FIELD', field)
    result = redact_structured_text(text)
    if private:
        assert private not in result and result != text
    else:
        assert result == text
    assert all(value in result for value in public)
    assert redact_structured_text(result) == result


def test_redactor_sanitizes_http_observation_and_preserves_its_layout() -> None:
    """Header alternatives and embedded bearer tokens must all survive traversal into observations."""
    content = (
        "Authorization: opaque-test-only-sentinel\nauthorization: Bearer opaque-test-only-sentinel\n"
        "Proxy-Authorization: opaque-test-only-sentinel\nX-Api-Key: opaque-test-only-sentinel\n"
        "X-Auth-Token: opaque-test-only-sentinel\nCookie: session=opaque-test-only-sentinel\n"
        "Set-Cookie: opaque-test-only-sentinel\n  authorization: Bearer opaque-token-xyz\n"
        'curl -H "Authorization: Bearer opaque-token-xyz" https://api\n'
        "saw Authorization: Bearer opaque-token-xyz in the log\nnext line stays"
    )
    out = redact_step(_agent_step(observation=dict(results=[dict(content=content)])))
    assert out.get("observation") is not None
    assert out["observation"]["results"][0]["content"] == (
        'Authorization: "[REDACTED_CREDENTIAL]"\nauthorization: Bearer [REDACTED_CREDENTIAL]\n'
        'Proxy-Authorization: "[REDACTED_CREDENTIAL]"\nX-Api-Key: "[REDACTED_CREDENTIAL]"\n'
        'X-Auth-Token: "[REDACTED_CREDENTIAL]"\nCookie: "[REDACTED_CREDENTIAL]"\nSet-Cookie: "[REDACTED_CREDENTIAL]"\n'
        "  authorization: Bearer [REDACTED_CREDENTIAL]\n"
        'curl -H "Authorization: Bearer [REDACTED_CREDENTIAL]" https://api\n'
        "saw Authorization: Bearer [REDACTED_CREDENTIAL] in the log\nnext line stays"
    )


def test_credential_rotation_diagnostic_redacts_independent_documents_and_preserves_siblings() -> None:
    """One native record retains its certificate, paths and config structure while removing every credential family."""
    certificate = "-----BEGIN CERTIFICATE-----\nMIIDdzCCAl+gAwIBAgIEAgAAuTANBgkq\n-----END CERTIFICATE-----"
    out = redact_step(
        _agent_step(
            message=(
                f"RSA: {_PKCS1_PEM}\nPKCS8: {_PKCS8_PEM}\nEncrypted: {_ENCRYPTED_PEM}\n"
                f"SSH: {_OPENSSH_PEM}\nEC: {_EC_PEM}\nDSA: {_DSA_PEM}\nCertificate: {certificate}\n"
                "path=/Users/ka/github/proj/app.py\npath=/home/alice/foo/bar\npath=C:\\Users\\bob\\repo\n"
                f"Streamed: {_OPENSSH_PEM.rsplit('-----END', 1)[0]}"
            ),
            reasoning_content=(
                f"thought: sk-test-secret123abc\nRSA_PRIVATE_KEY={_PKCS1_PEM}\nPKCS8_PRIVATE_KEY={_PKCS8_PEM}\n"
                f"ENCRYPTED_PRIVATE_KEY={_ENCRYPTED_PEM}\nSSH_PRIVATE_KEY={_OPENSSH_PEM}\n"
                f"EC_PRIVATE_KEY={_EC_PEM}\nDSA_PRIVATE_KEY={_DSA_PEM}\n"
                "jwt eyJhbGciOiJIUzI1NiJ9.eyJzdWIiOiIxMjM0In0.aBcDeF12345\n"
                "installation ghs_abc123DEF456ghi789jkl012; Slack xoxb-test456abcdef\n"
                "MONKEY_PATCH=enabled\nKEYBOARD_LAYOUT=qwerty\nAUTHOR=alice\nTOKENIZED=yes\nKEYSTORE=/etc/ks"
            ),
            tool_calls=[dict(tool_call_id="config", function_name="Configure", arguments={
                "password": "opaque-plain-canary", "auth": {"metadata": "opaque-nested-canary"},
                "max_tokens": 5, "tokenizer": "bpe", "passwordless": True, "keyStore": "ks",
            })],
            observation=dict(
                results=[
                    dict(
                        source_call_id="json-config",
                        content=(
                            '{"credentials": {"apiKey": "opaque-test-only-sentinel"}, "profiles": ['
                            '{"apiKey": {"nested": "opaque-test-only-sentinel"}},\n'
                            '{"apiKey": {\n  "nested": "opaque-test-only-sentinel"\n}}], "enabled": true}'
                        ),
                    ),
                    dict(
                        source_call_id="python-config", content="{'client_secret': 'opaque-test-only-sentinel'}"
                    ),
                    dict(
                        source_call_id="yaml-config",
                        content=(
                            "1apiKey:\n  nested: opaque-test-only-sentinel\n"
                            "defauthorization:\n  nested: opaque-test-only-sentinel\n"
                            "nullpasswd:\n  nested: opaque-test-only-sentinel\nplain: 1\n"
                            "apiKey:\n  nested: opaque-test-only-sentinel"
                        ),
                    ),
                    dict(
                        source_call_id="rotation-log",
                        content=(
                            "apiKey: opaque-test-only-sentinel\nclient-secret = opaque-test-only-sentinel\n"
                            '1AUTHORIZATION = opaque-test-only-sentinel\n1apiKey: "opaque-test-only-sentinel"\n'
                            'defauthorization: "opaque-test-only-sentinel"\nnullpasswd=1\n'
                            "superclient_secret = opaque-test-only-sentinel"
                        ),
                    ),
                ]
            ),
        )
    )
    assert out["message"] == (
        "RSA: [REDACTED_PEM_KEY]\nPKCS8: [REDACTED_PEM_KEY]\nEncrypted: [REDACTED_PEM_KEY]\n"
        "SSH: [REDACTED_PEM_KEY]\nEC: [REDACTED_PEM_KEY]\nDSA: [REDACTED_PEM_KEY]\n"
        f"Certificate: {certificate}\npath=/Users/[REDACTED_USER]/github/proj/app.py\n"
        "path=/home/[REDACTED_USER]/foo/bar\npath=C:\\Users\\[REDACTED_USER]\\repo\n"
        "Streamed: [REDACTED_PEM_KEY]"
    )
    assert out.get("reasoning_content") == (
        "thought: [REDACTED_API_KEY]\nRSA_PRIVATE_KEY=[REDACTED_ENV_VAR]\nPKCS8_PRIVATE_KEY=[REDACTED_ENV_VAR]\n"
        "ENCRYPTED_PRIVATE_KEY=[REDACTED_ENV_VAR]\nSSH_PRIVATE_KEY=[REDACTED_ENV_VAR]\n"
        "EC_PRIVATE_KEY=[REDACTED_ENV_VAR]\nDSA_PRIVATE_KEY=[REDACTED_ENV_VAR]\n"
        "jwt [REDACTED_JWT]\ninstallation [REDACTED_API_KEY]; Slack [REDACTED_API_KEY]\n"
        # Lookalike names are ordinary configuration, not credentials.
        "MONKEY_PATCH=enabled\nKEYBOARD_LAYOUT=qwerty\nAUTHOR=alice\nTOKENIZED=yes\nKEYSTORE=/etc/ks"
    )
    # Sensitive keys redact plain values (and everything beneath them); lookalike keys keep their data.
    assert out.get("tool_calls") is not None and out["tool_calls"][0]["arguments"] == {
        "password": "[REDACTED_CREDENTIAL]", "auth": {"metadata": "[REDACTED_CREDENTIAL]"},
        "max_tokens": 5, "tokenizer": "bpe", "passwordless": True, "keyStore": "ks",
    }
    assert out.get("observation") is not None
    assert [(result["source_call_id"], result["content"]) for result in out["observation"]["results"]] == [
        (
            "json-config",
            # Decoded JSON keeps its structure; every leaf beneath a sensitive key is masked.
            '{"credentials": {"apiKey": "[REDACTED_CREDENTIAL]"}, "profiles": [{"apiKey": {"nested": '
            '"[REDACTED_CREDENTIAL]"}}, {"apiKey": {"nested": "[REDACTED_CREDENTIAL]"}}], "enabled": true}',
        ),
        ("python-config", "{'client_secret': '[REDACTED_CREDENTIAL]'}"),
        (
            "yaml-config",
            '1apiKey:"[REDACTED_CREDENTIAL]"\ndefauthorization:"[REDACTED_CREDENTIAL]"\n'
            'nullpasswd:"[REDACTED_CREDENTIAL]"\nplain: 1\napiKey:"[REDACTED_CREDENTIAL]"',
        ),
        (
            "rotation-log",
            'apiKey: "[REDACTED_CREDENTIAL]"\nclient-secret = "[REDACTED_CREDENTIAL]"\n'
            '1AUTHORIZATION = "[REDACTED_CREDENTIAL]"\n1apiKey: "[REDACTED_CREDENTIAL]"\n'
            'defauthorization: "[REDACTED_CREDENTIAL]"\nnullpasswd="[REDACTED_CREDENTIAL]"\n'
            'superclient_secret = "[REDACTED_CREDENTIAL]"',
        ),
    ]


def test_redact_step_tracks_redaction_flags_and_canonical_surfaces(monkeypatch: pytest.MonkeyPatch) -> None:
    """redact_step stamps canonical surfaces only when modified and isolates result/fail-closed errors."""
    # Clean step without extra does not gain an empty extra dict.
    minimal_clean = {"step_id": 1, "timestamp": now_iso(), "source": "user", "message": "plain"}
    assert "extra" not in redact_step(minimal_clean)

    # Clean step with extra, missing optional subkeys, and pre-existing [REDACTION_FAILED] stays unflagged.
    existing_clean = {
        "step_id": 2,
        "timestamp": now_iso(),
        "source": "agent",
        "message": [{"type": "text"}, {"type": "text", "text": "[REDACTION_FAILED]"}],
        "reasoning_content": "ordinary reasoning",
        "tool_calls": [{"tool_call_id": "t0", "function_name": "noop"}],
        "observation": {"results": [{"source_call_id": "t0", "content": None}]},
        "extra": {"daydream_phase": "review"},
    }
    clean_out = redact_step(existing_clean)
    assert clean_out["message"][0] == {"type": "text"} and "text" not in clean_out["message"][0]
    assert clean_out["extra"] == {"daydream_phase": "review"}

    # Message-only redaction stamps only ["message"] and leaves non-text content parts untouched.
    parts = [
        {"type": "text", "text": "key=sk-test-secret123abc"},
        {"type": "image", "source": {"media_type": "image/png", "path": "screenshot.png"}},
        {"type": "text", "text": "clean text"},
    ]
    msg_out = redact_step(_user_step(parts))
    assert "sk-test-secret123abc" not in msg_out["message"][0]["text"]
    assert "[REDACTED_API_KEY]" in msg_out["message"][0]["text"]
    assert msg_out["message"][1] == parts[1] and msg_out["message"][2] == parts[2]
    assert msg_out["extra"] == {
        "daydream_phase": "review",
        "daydream_run_flow": "normal",
        "redacted": True,
        "redacted_surfaces": ["message"],
    }

    # Multi-surface redaction without message change keeps canonical order.
    multi_out = redact_step(
        _agent_step(
            message="clean message",
            reasoning_content="thought sk-reason-secret-123",
            tool_calls=[{"tool_call_id": "tc1", "function_name": "f", "arguments": {"token": "secret-val"}}],
            observation={"results": [{"source_call_id": "tc1", "content": "Authorization: Bearer secret-obs"}]},
        )
    )
    assert multi_out["extra"] == {
        "daydream_phase": "review",
        "daydream_run_flow": "normal",
        "redacted": True,
        "redacted_surfaces": ["reasoning_content", "tool_calls", "observation"],
    }

    # Clean and non-text results are unchanged; a failed leaf is withheld and flagged.
    assert redact({"source_call_id": "a", "content": 123}) == RedactOutcome(
        {"source_call_id": "a", "content": 123}, changed=False, failed=False)
    # Native tool details are an observation surface too: redacted in place, paths kept.
    details = redact_step(_agent_step(observation={"results": [{"source_call_id": "sd", "content": "clean body",
        "extra": {"details": {"fullOutputPath": "/tmp/out", "note": "TOKEN=sk-details-secret"}}}]}))
    assert details["observation"]["results"][0]["extra"]["details"] == {
        "fullOutputPath": "/tmp/out", "note": "TOKEN=[REDACTED_ENV_VAR]"}
    assert details["extra"]["redacted_surfaces"] == ["observation"]
    with monkeypatch.context() as patch:
        patch.setattr(redaction_mod, "_redact_plain", _boom)
        assert redact({"source_call_id": "e", "content": [{"type": "text", "text": "sk-secret"}]}) == RedactOutcome(
            {"source_call_id": "e", "content": [{"type": "text", "text": "[REDACTION_FAILED]"}]},
            changed=True, failed=True)
        # A failed leaf on every surface is flagged even where the text already mentioned the marker.
        leaf_out = redact_step({
            **_agent_step(
                reasoning_content="trigger reasoning",
                tool_calls=[{"tool_call_id": "tc2", "function_name": "f", "arguments": {"items": ["trigger"]}}],
                observation={"results": [{"source_call_id": "tc2", "content": "trigger obs"}]},
            ),
            "message": [{"type": "text", "text": "Prompt discussing [REDACTION_FAILED] and a trigger"}],
        })
        assert leaf_out["message"] == [{"type": "text", "text": "[REDACTION_FAILED]"}]
        assert leaf_out["extra"] == {
            "daydream_phase": "review",
            "daydream_run_flow": "normal",
            "redacted": True,
            "redacted_surfaces": ["message", "reasoning_content", "tool_calls", "observation"],
            "redaction_failed": True,
        }

    # merge_step_redaction merges late surfaces in canonical order without losing prior metadata.
    merged = merge_step_redaction(
        {"daydream_phase": "review", "redacted": True, "redacted_surfaces": ["message"]},
        surfaces={"observation"},
        failed=False,
    )
    assert merged == {
        "daydream_phase": "review",
        "redacted": True,
        "redacted_surfaces": ["message", "observation"],
    }


def test_request_context_contracts(monkeypatch: pytest.MonkeyPatch) -> None:
    """request_context normalizes, scrubs, flags failed leaves and withholds unencodable tools."""
    assert _context(None, None) == _Context(None, None, False, (), False)

    # Clean inputs (including tuple sequence normalization and pre-existing [REDACTION_FAILED]) stay unflagged.
    clean_tools: Any = ({"name": "read", "description": "[REDACTION_FAILED]", "parameters": {"required": ("path",)}},)
    assert _context("[REDACTION_FAILED] clean prompt", clean_tools) == _Context(
        system_prompt="[REDACTION_FAILED] clean prompt",
        tools=[{"name": "read", "description": "[REDACTION_FAILED]", "parameters": {"required": ["path"]}}],
        redacted=False,
        redacted_surfaces=(),
        redaction_failed=False,
    )

    # Secrets in system_prompt and tool description/parameters stamp canonical surfaces.
    both = _context(
        "TOKEN=sk-both-prompt",
        [{"name": "read", "description": "Bearer sk-tool-secret-1", "parameters": {"api_key": "sk-param-secret-1"}}],
    )
    assert both.redacted is True and both.redacted_surfaces == ("system_prompt", "tools") and not both.redaction_failed
    assert not any(secret in json.dumps([both.system_prompt, both.tools])
                   for secret in ("sk-both-prompt", "sk-tool-secret-1", "sk-param-secret-1"))

    # A failed leaf withholds the whole tools surface; the prompt keeps only the marker.
    with monkeypatch.context() as patch:
        patch.setattr(redaction_mod, "_redact_plain", _boom)
        assert _context("secret prompt", [{"name": "secret-reader"}]) == _Context(
            system_prompt="[REDACTION_FAILED]",
            tools=[{"_redaction": "[REDACTION_FAILED]"}],
            redacted=True,
            redacted_surfaces=("system_prompt", "tools"),
            redaction_failed=True,
        )

    # Non-finite JSON values (NaN) and non-iterable tools fail closed only on tools.
    for tools in ([{"name": "read", "parameters": {"n": float("nan")}}], object()):
        assert _context("clean", tools) == _Context(
            system_prompt="clean",
            tools=[{"_redaction": "[REDACTION_FAILED]"}],
            redacted=True,
            redacted_surfaces=("tools",),
            redaction_failed=True,
        )


def test_operator_literals_and_egress_gate_share_the_credential_shapes() -> None:
    """Env literals are scrubbed from every leaf and key; only value-shaped credentials block egress."""
    environ = {"SERVICE_TOKEN": "opaque-literal-value", "FEATURE_AUTH": "true", "PROXY_AUTH": "opaque-auth-value",
               "OTEL_EXPORTER_OTLP_HEADERS": "authorization=Bearer%20opaque-header-value,malformed-fragment,x-debug=on",
               "OTEL_EXPORTER_OTLP_ENDPOINT": "https://user:opaque%40pw@collector.example.com",
               "GIT_AUTHOR_NAME": "root", "SSH_AUTH_SOCK": "/tmp/agent.sock"}
    literals = environment_secrets(environ)
    assert {"opaque-header-value", "malformed-fragment", "opaque@pw", "opaque-auth-value"} <= literals
    assert not {"true", "on", "root", "/tmp/agent.sock"} & literals
    outcome = redact({"note opaque-literal-value": ["see opaque-header-value", '{"ok":true}']}, literals=literals)
    assert outcome == RedactOutcome({"note [REDACTED_CREDENTIAL]": ["see [REDACTED_CREDENTIAL]", '{"ok":true}']},
                                    changed=True, failed=False)

    templates = (
        'SORT_KEY = "created_at"', "PRIMARY_KEY = 'id'", "AUTH=none", "API_TOKEN=${API_TOKEN}",
        'DSN = f"postgresql://{cfg.DB_USER}:{cfg.DB_PASSWORD}@{cfg.DB_HOST}:{cfg.DB_PORT}/{cfg.DB_NAME}"',
        'REMOTE = f"https://{cfg.GH_USER}:{cfg.GH_PASSWORD}@github.com/{o}/{r}.git"',
        'url = "https://{user}:{password}@registry.example.com/simple"',
        "https://user:[REDACTED_PASSWORD]@github.com/o/r.git",
    )
    secrets = (
        'token = "ghp_canaryfake123"', 'aws_key = "AKIAIOSFODNN7EXAMPLE"', 'openai = "sk-abcdef1234567890"',
        'jwt = "eyJhbGciOiJIUzI1NiJ9.eyJzdWIiOiIxIn0.dBjftJeZ4CVPmB92K27uhbUJU1p1r_wW1gFWFOEjXk"',
        'url = "https://api.example.com/v1/x?token=s3cr3tvalue"', 'remote = "https://x-access-token@github.com/o/r"',
        "deploy:s3cr3tvalue@host.example.com:/srv/app", "postgresql://real:s3cr3tvalue@db.example.com:5432/app",
        "-----BEGIN RSA PRIVATE KEY-----\nMIIBOgIBAAJBAKj34GkxFhD90vcNLYLInFEX6Ppy1tPf9Cnzk4Oc=\n"
        "-----END RSA PRIVATE KEY-----",
    )
    assert not contains_blocking_secret(json.dumps({"config": "\n".join(templates)}))
    for secret in secrets:
        assert contains_blocking_secret(json.dumps({"evidence": {"lines": ["clean", secret]}})), secret
        assert not contains_blocking_secret(json.dumps(redact_structured_text(secret))), secret
    # Keys are scanned too, not only decoded values.
    assert contains_blocking_secret(json.dumps({secrets[0]: "value"}))
    # LLM logprob entries preserve ordinary token text while still scrubbing inline secrets;
    # bytes arrays, non-string tokens, extra keys, and invalid logprob types remain credentials.
    valid_lp = {"token": "hi", "logprob": -0.1, "top_logprobs": [{"token": "sk-abcdef1234567890", "logprob": -0.2}]}
    assert redact_value(valid_lp) == {
        "token": "hi", "logprob": -0.1, "top_logprobs": [{"token": "[REDACTED_API_KEY]", "logprob": -0.2}],
    }
    for bad_lp in (
        {"token": "opaque", "logprob": -0.1, "bytes": [104, 105]},
        {"token": {"nested": "opaque"}, "logprob": -0.1},
        {"token": "opaque", "logprob": -0.1, "extra": 1},
        {"token": "opaque", "logprob": True},
        {"token": "opaque", "logprob": float("nan")},
        {"token": "opaque", "logprob": -0.1, "top_logprobs": [{"token": "x", "logprob": -0.1, "extra": 1}]},
    ):
        assert "opaque" not in str(redact_value(bad_lp)), bad_lp
