"""Live trajectory redaction must satisfy the record-egress secret check."""

import json
from typing import TYPE_CHECKING

from daydream.backends import ResultEvent, TextEvent, ToolResultEvent, ToolStartEvent
from daydream.evidence.models import DaydreamPhase
from daydream.redaction import contains_blocking_secret, redact_text
from tests.harness.trajectory import make_recorder, read_trajectory

if TYPE_CHECKING:
    from pathlib import Path

    from pydantic import JsonValue


async def test_recorded_url_shapes_are_redacted_and_pass_the_egress_secret_check(tmp_path: Path) -> None:
    """One complete endpoint configuration retains safe context through all recorded surfaces."""
    payload: dict[str, JsonValue] = {
        "registry": "https://opaque-canary-credential@registry.example.com/pkg",
        "uppercase": "HTTPS://user:opaque-canary-credential@registry.example.com/pkg",
        "deploy": "deploy:opaque-canary-credential@host.example.com:/srv/app",
        "database": "postgresql://user:opaque-canary-credential@db.example.com:5432/app",
        "fragment": "https://example.com/pkg?access_token=opaque-canary-credential&ref=main#section",
        "template": 'postgresql://$${DB_USER}:***@$${DB_HOST}:$${DB_PORT}/$${DB_NAME}',
        "public": "https://example.com/pkg?ref=main", "ssh": "git@github.com:org/repo.git", "safe": "preserve",
    }
    expected = {
        "registry": "https://[REDACTED_USER]@registry.example.com/pkg",
        "uppercase": "HTTPS://[REDACTED_USER]:[REDACTED_API_KEY]@registry.example.com/pkg",
        "deploy": "[REDACTED_USER]:[REDACTED_API_KEY]@host.example.com:/srv/app",
        "database": "postgresql://[REDACTED_USER]:[REDACTED_API_KEY]@db.example.com:5432/app",
        "fragment": "https://example.com/pkg?access_token=[REDACTED_CREDENTIAL]&ref=main#section",
        "template": 'postgresql://[REDACTED_USER]:[REDACTED_API_KEY]@$${DB_HOST}:$${DB_PORT}/$${DB_NAME}',
        "public": "https://example.com/pkg?ref=main", "ssh": "git@github.com:org/repo.git", "safe": "preserve",
    }
    recorder = make_recorder(tmp_path)
    async with recorder, recorder.invocation(phase=DaydreamPhase.REVIEW) as invocation:
        invocation.observe(TextEvent(text=json.dumps(payload)))
        invocation.observe(ToolStartEvent(id="read-1", name="read", input=payload))
        invocation.observe(ToolResultEvent(id="read-1", output=json.dumps(payload), is_error=False))
        invocation.observe(ResultEvent(structured_output=None, continuation=None))
    serialized = recorder.path.read_text()
    step = next(step for step in read_trajectory(recorder.path)["steps"] if step["source"] == "agent")
    assert json.loads(step["message"]) == expected
    assert step["tool_calls"][0]["arguments"] == expected
    assert json.loads(step["observation"]["results"][0]["content"]) == expected
    assert redact_text(step["message"]) == step["message"]
    assert "opaque-canary-credential" not in serialized
    assert not any(contains_blocking_secret(line) for line in serialized.splitlines())
    # Apostrophes are legal RFC 3986 sub-delimiters, including in userinfo.
    for text in ("https://user:can'ary@host/path", "https://u'ser:canary@host/path", "deploy:can'ary@host:/path",
                 "https://example.com?token=can'ary&ref=main"):
        assert contains_blocking_secret(json.dumps(text))
        redacted = redact_text(text)
        assert "canary" not in redacted
        assert "can'ary" not in redacted
        assert "ary" not in redacted
        assert not contains_blocking_secret(json.dumps(redacted))
