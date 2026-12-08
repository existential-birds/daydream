"""Operator observability configuration, independent of reviewed repository settings."""

import pytest

from daydream.cli import main
from daydream.observability.config import ObservabilityConfig, ObservabilityError, resolve_observability_config


def test_operator_settings_off_wins_and_invalid_values_are_not_echoed(monkeypatch: pytest.MonkeyPatch) -> None:
    assert resolve_observability_config(disabled=True, environ={
        "DAYDREAM_TRACE_TO": "broken secret value", "DAYDREAM_TRACE_CONTENT": "invalid", "OTEL_SERVICE_NAME": "\n",
    }) == ObservabilityConfig()
    for env in ({"DAYDREAM_TRACE_TO": "langsmith,langsmith"}, {"DAYDREAM_TRACE_TO": "langsmith,,otlp"},
                {"OTEL_SERVICE_NAME": "\nsecret"}):
        with pytest.raises(ObservabilityError) as exc:
            resolve_observability_config(environ=env)
        assert "secret" not in str(exc.value)
    for key in ("DAYDREAM_TRACE_TO", "OTEL_SERVICE_NAME"):
        monkeypatch.delenv(key, raising=False)
    monkeypatch.setenv("DAYDREAM_TRACE_CONTENT", "invalid")
    with pytest.raises(SystemExit) as exit_info:
        main(["/tmp/project"])
    assert exit_info.value.code == 2
