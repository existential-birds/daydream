import json
from typing import TYPE_CHECKING

from daydream.backends import ResultEvent, TextEvent, ToolResultEvent, ToolStartEvent
from daydream.evidence.models import DaydreamPhase
from daydream.redaction import contains_blocking_secret, redact_text
from tests.harness.trajectory import make_recorder, read_trajectory

if TYPE_CHECKING:
    from pathlib import Path

    from pydantic import JsonValue

_C = "opaque-canary-credential"
_USER, _KEY = "[REDACTED_USER]", "[REDACTED_API_KEY]"
_CASES: dict[str, tuple[str, str]] = {
    "registry": (f"https://{_C}@registry.example.com/pkg", f"https://{_USER}@registry.example.com/pkg"),
    "uppercase": (f"HTTPS://user:{_C}@registry.example.com/pkg", f"HTTPS://{_USER}:{_KEY}@registry.example.com/pkg"),
    "deploy": (f"deploy:{_C}@host.example.com:/srv/app", f"{_USER}:{_KEY}@host.example.com:/srv/app"),
    "database": (f"postgresql://user:{_C}@db.example.com:5432/app",
                 f"postgresql://{_USER}:{_KEY}@db.example.com:5432/app"),
    "fragment": (f"https://example.com/pkg?access_token={_C}&ref=main#section",
                 "https://example.com/pkg?access_token=[REDACTED_CREDENTIAL]&ref=main#section"),
    "template": ('postgresql://$${DB_USER}:***@$${DB_HOST}:$${DB_PORT}/$${DB_NAME}',
                 f"postgresql://{_USER}:{_KEY}@$${{DB_HOST}}:$${{DB_PORT}}/$${{DB_NAME}}"),
    "public": ("https://example.com/pkg?ref=main", "https://example.com/pkg?ref=main"),
    "ssh": ("git@github.com:org/repo.git", "git@github.com:org/repo.git"), "safe": ("preserve", "preserve")}


async def test_recorded_url_shapes_are_redacted_and_pass_the_egress_secret_check(tmp_path: Path) -> None:
    payload: dict[str, JsonValue] = {key: pair[0] for key, pair in _CASES.items()}
    expected = {key: pair[1] for key, pair in _CASES.items()}
    recorder = make_recorder(tmp_path)
    async with recorder, recorder.invocation(phase=DaydreamPhase.REVIEW) as invocation:
        invocation.observe(TextEvent(text=json.dumps(payload)))
        invocation.observe(ToolStartEvent(id="read-1", name="read", input=payload))
        invocation.observe(ToolResultEvent(id="read-1", output=json.dumps(payload), is_error=False))
        invocation.observe(ResultEvent(structured_output=None, continuation=None))
    serialized = recorder.path.read_text()
    step = next(step for step in read_trajectory(recorder.path)["steps"] if step["source"] == "agent")
    assert all((json.loads(step["message"]) == expected, step["tool_calls"][0]["arguments"] == expected))
    assert json.loads(step["observation"]["results"][0]["content"]) == expected
    assert all((redact_text(step["message"]) == step["message"], _C not in serialized))
    assert not any(contains_blocking_secret(line) for line in serialized.splitlines())
    for text in ("https://user:can'ary@host/path", "https://u'ser:canary@host/path", "deploy:can'ary@host:/path",
                 "https://example.com?token=can'ary&ref=main"):
        assert contains_blocking_secret(json.dumps(text))
        redacted = redact_text(text)
        assert not any(part in redacted for part in ("canary", "can'ary", "ary"))
        assert not contains_blocking_secret(json.dumps(redacted))
