import pytest

from daydream.diagnostics import format_verbose_exception, sanitize_verbose_message
from daydream.git.models import GitError


def _raise_implicit_chain() -> None:
    try:
        raise KeyError("implicit-inner")  # noqa: TRY301 - the handled exception becomes implicit context
    except KeyError:
        raise ValueError("implicit-outer: https://svc-user:svc-pa55@example.com with svc-ghp-abc "  # noqa: B904
                         "from /var/tmp/svc-ghp-abc/key")


def test_verbose_diagnostic_preserves_structure_within_privacy_and_size_bounds(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    canary = "ghp_" + "A" * 16
    hidden_local = canary  # noqa: F841 - traceback locals must stay private
    environ = {"GITHUB_TOKEN": "svc-ghp-abc", "API_ENDPOINT_URL": "https://svc-user:svc-pa55@example.com"}
    with pytest.raises(ValueError, match="implicit-outer") as raised:
        _raise_implicit_chain()
    captured = raised.value
    captured.add_note("operator hint: check disk space")
    out = format_verbose_exception(captured, environ=environ)
    assert "occurred while handling the following" in out
    assert "KeyError" in out
    assert out.index("implicit-outer") < out.index("implicit-inner")
    assert all(part in out for part in ("operator hint: check disk space", "[REDACTED_CREDENTIAL]"))
    assert all(part not in out for part in (canary, "hidden_local", "svc-ghp-abc", "svc-user", "svc-pa55"))
    outer = RuntimeError("x" * 100_000 + " token=ghp_" + "R" * 10 + " " + "y" * 100_000)
    outer.__cause__ = GitError("root tail")
    out = format_verbose_exception(outer)
    assert all((all(part not in out for part in ("ghp_", "R" * 10)), len(out.encode("utf-8")) <= 65536))
    assert out.count("[VERBOSE_DIAGNOSTIC_TRUNCATED]") == 1
    near_bound = format_verbose_exception(RuntimeError("x" * (65536 - 220) + "token=ghp_" + "W" * 8 + " tail"))
    assert all(("ghp_" not in near_bound, all(part in near_bound for part in ("[REDACTED", "tail"))))
    monkeypatch.setattr("daydream.diagnostics.redact",
                        lambda *_args, **_kwargs: (_ for _ in ()).throw(RuntimeError("redaction boom")))
    assert format_verbose_exception(RuntimeError("any")) == "[VERBOSE_DIAGNOSTIC_UNAVAILABLE]"

    class Hostile(Exception):
        def __str__(self) -> str:
            raise RuntimeError("hostile str")

    assert format_verbose_exception(Hostile()) == "[VERBOSE_DIAGNOSTIC_UNAVAILABLE]"
    assert sanitize_verbose_message(Hostile()) == ""
