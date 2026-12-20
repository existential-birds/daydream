"""Observed native identity admission for trace attributes."""
from __future__ import annotations

from daydream.observability.spans import admit_observed_identity_list


def test_observed_identity_lists_admit_namespaces_and_omit_unsafe_or_overflowing_lists() -> None:
    safe = ["opus", "claude-opus-4-5-20250901", "nous/deepseek-v4", "provider//model", "glm-4.6"]
    assert admit_observed_identity_list([*safe, "opus"], max_chars=256) == (tuple(safe), None)
    assert admit_observed_identity_list(["Fireworks", "Nous"], max_chars=128) == (("Fireworks", "Nous"), None)
    admitted, diagnostic = admit_observed_identity_list([f"model-{i}" for i in range(17)], max_chars=256)
    assert (admitted, diagnostic) == (None, "config_list_overflow")
    for unsafe in ("/Users/ka/private/model", "C:\\repo\\model", "~/secret", "home/ka/model", "Users/ka/model",
                   "a\x00b", "a\nb", "abc\u202ered", "line\u2028sep", "AKIAIOSFODNN7EXAMPLE", "password=hunter2",
                   "[REDACTED_CREDENTIAL]", "[REDACTED_API_KEY]", "[withheld: 3 characters, sha256 abc]",
                   "[REDACTION_FAILED]", "<redacted>", "m" * 257, "", None, 5):
        # One unsafe member poisons the whole list: a partial list would claim complete identity evidence.
        assert admit_observed_identity_list(["ok/model", unsafe], max_chars=256) == (
            None, "config_list_member_unsafe"), repr(unsafe)
    assert admit_observed_identity_list("opus", max_chars=256) == (None, "config_list_member_unsafe")
