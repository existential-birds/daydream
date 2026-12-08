"""Pin shared failure classification; test_agent_retry covers its production consumer."""
from __future__ import annotations

from daydream.retry import FailureClass, classify_failure, decode_retry_seconds, parse_message_retry_hint


def test_declared_and_permanent_classes_win_over_transient_messages_and_never_retry() -> None:
    class _Declared(Exception):
        failure_class = FailureClass.TOOL_POLICY
        retryable = True

    class _Configured(Exception):
        category = "auth_config"
        retryable = True

    for error, expected in [(_Declared("429 rate limit exceeded"), FailureClass.TOOL_POLICY),
                            (_Configured("503 service unavailable"), FailureClass.AUTH_CONFIG),
                            (RuntimeError("429: invalid api key"), FailureClass.PERMANENT)]:
        assert (classify_failure(error).failure_class, classify_failure(error).retries_allowed) == (expected, False)


def test_retry_hints_refuse_invalid_evidence() -> None:
    # One decode rule: numeric strings accepted, everything invalid refused.
    for raw in (True, "nonsense", None, "inf", -1):
        assert decode_retry_seconds(raw) is None
    for message in ('429: {"metadata":{"headers":{"Other":"5","Retry-After":-1}}}',
                    '429: {"metadata":{"headers":"nope"}}',
                    '429: {"metadata":{"headers":{"Retry-After":"10"}'):
        assert parse_message_retry_hint(message) is None
    assert parse_message_retry_hint('{"metadata":{"headers":{"retry-after":"3"}}} retry-after: 9') == 3.0
    assert parse_message_retry_hint("slow down; Retry-After: 2.5") == 2.5
