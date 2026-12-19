"""Fresh interpreters: stale editable installs fail tracing actionably without breaking the off path or CLI."""
import os
import subprocess
import sys
import textwrap

SCRIPT = textwrap.dedent("""\
    import importlib.abc, sys, anyio
    class MissingDependency(importlib.abc.MetaPathFinder):
        def find_spec(self, fullname, path, target=None):
            if fullname.startswith("opentelemetry.exporter.otlp.proto.common"):
                raise ModuleNotFoundError("private import diagnostic", name=fullname)
    sys.meta_path.insert(0, MissingDependency())
    from daydream.run_record.stream import parse_run
    from daydream.cli import main
    from daydream.observability.config import ObservabilityConfig, ObservabilityError
    from daydream.observability.runtime import BUILTIN_TRACE_EXPORTERS, current_session
    from daydream.observability.spans import trace_run
    assert set(BUILTIN_TRACE_EXPORTERS) >= {"langsmith", "honeyhive", "otlp"}
    async def run(destination):
        try:
            async with trace_run(ObservabilityConfig(destinations=tuple(filter(None, [destination]))), flow="review"):
                assert not destination, "agent work must not start with missing dependencies"
        except ObservabilityError as exc:
            message = str(exc)
            assert all((destination, "tracing dependencies" in message.lower(),
                        "uv tool install --reinstall --editable ." in message, "uv run daydream" in message,
                        "private import diagnostic" not in message)), message
        assert current_session() is None
    for destination in ("", "otlp", "langsmith"):
        anyio.run(run, destination)
    """)
def test_missing_tracing_dependency() -> None:
    env = {key: value for key, value in os.environ.items() if not key.startswith(("OTEL_", "_OTEL_"))}
    result=subprocess.run([sys.executable,"-c",SCRIPT],env=env,capture_output=True,text=True,timeout=30,check=False)
    assert result.returncode == 0, result.stdout + result.stderr
