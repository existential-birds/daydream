"""Hermetic replay/readback verification: immutable deadlines against a slow loopback peer, replay gates
that fail before any send, and stored-row reconciliation of replayed generations."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path
from types import ModuleType, SimpleNamespace
from typing import Any

import anyio
import pytest

from tests.harness.fake_clock import ControlledCancelScopes
from tests.harness.git_helpers import commit, git, init_repo
from tests.harness.otlp import ScriptedResponse, cancel_httpx_after_first_chunk, otlp_collector

ROOT = Path(__file__).resolve().parents[1]
FIXTURES = ROOT / "tests" / "fixtures" / "observability_contract"
REPLAY_FIXTURE = ROOT / "tests" / "fixtures" / "pi_jsonl" / "long_generation_replay.jsonl"
SECRET = "sk-test-verifier-secret-9f3c"
RUN_ID, SESSION = "bf50285e-72d2-4ce5-a9e6-bd913fecae15", "29cb884b-712b-4de4-b478-3652932ff5dc"


def _load_script(name: str) -> ModuleType:
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


_verifier = _load_script("verify_observability_readback")
_replay = _load_script("replay_observability_acceptance")


async def test_immutable_budget_truncates_slow_peers(monkeypatch: pytest.MonkeyPatch) -> None:
    """An unfinished streaming peer is cut off at the immutable deadline and observed closed."""
    receipt = {"schema_version": 1, "contract_version": "94f432d", "run_id": RUN_ID,
               "reviewed_commit": "023fc5b7ff8d44357aa41fccdf98db5a0455e396",
               "acceptance_kind": "representative_real_run",
               "session_id": "7f3e9a2c-1111-4222-8333-444455556666", "flow": "trace-field-mappings-test",
               "capture_mode": "full", "destinations": ["honeyhive"], "langsmith_project": "daydream-test",
               "started_at": "2026-09-07T00:00:00Z", "ended_at": "2026-09-07T00:01:00Z", "model_call_count": 0,
               "operational_cost_usd": 0}
    controlled = ControlledCancelScopes()
    monkeypatch.setattr(_verifier, "anyio", SimpleNamespace(
        BrokenResourceError=anyio.BrokenResourceError, ClosedResourceError=anyio.ClosedResourceError,
        current_time=lambda: 10.0, fail_after=controlled.fail_after))
    cancel_httpx_after_first_chunk(monkeypatch, controlled)
    with otlp_collector(ScriptedResponse(headers={"Content-Type": "application/json"}, body=b'{"events":',
                                         hang=True)) as peer:
        monkeypatch.setenv("HH_API_URL", peer.base_url)
        monkeypatch.setenv("HH_API_KEY", SECRET)
        result = await _verifier.verify_readback(receipt, _verifier.load_matrix(FIXTURES / "readback-matrix.json"), 0.5)
        assert (result["stored_contract_passed"], result["terminal"]) == (False, _verifier.DISPOSITION_TIMEOUT)
        assert controlled.delays == [pytest.approx(0.5)]
        assert peer.chunk_sent.wait(10), "peer never sent its first chunk"  # set after flush: wait, never race
        assert peer.peer_closed.wait(10), "peer never observed client closure"
    assert [entry["op"] for entry in result["request_log"]] == ["search"]
    assert all(entry["offset_ms"] < 500 for entry in result["request_log"])


def test_replay_gate_fixture_hash_mismatch_fails_before_send(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str],
) -> None:
    for key, value in {"HH_API_URL": "http://127.0.0.1:9", "HH_API_KEY": SECRET, "LANGSMITH_API_KEY": SECRET,
                       "LANGSMITH_PROJECT": "daydream-test", "DAYDREAM_TRACE_TO": "otlp,honeyhive,langsmith",
                       "DAYDREAM_ACCEPTANCE_KIND": "sanitized_protocol_replay"}.items():
        monkeypatch.setenv(key, value)  # the unreachable endpoint proves the gate fails before any send
    bad_fixture = tmp_path / "bad.jsonl"
    bad_fixture.write_bytes(REPLAY_FIXTURE.read_bytes() + b'{"type":"extra"}\n')
    fake_pi = tmp_path / "fake-pi"
    fake_pi.write_text(f'#!/bin/sh\n# daydream-sanitized-protocol-replay-fake-pi\ncat "{REPLAY_FIXTURE}"\n')
    fake_pi.chmod(0o755)
    repo = tmp_path / "public-repo"
    repo.mkdir()
    (repo / "README.md").write_text("# Public fixture repository\n")
    init_repo(repo)
    git(repo, "add", "README.md")
    commit(repo, "initial fixture commit")
    git(repo, "remote", "add", "origin", "https://github.com/earendil-works/pi-coding-agent.git")
    receipt_path = tmp_path / "receipt.json"
    assert _replay.run_replay(manifest_path=FIXTURES / "replay-manifest.json", fixture_path=bad_fixture,
                              repo_path=repo, fake_pi=fake_pi, receipt_path=receipt_path) == 1
    assert not receipt_path.exists()
    assert "gate=identity" in capsys.readouterr().out


def _hh_event(event_id: str, event_type: str, **metadata: object) -> dict[str, Any]:
    return {"id": event_id, "session_id": SESSION, "event_name": "daydream.run", "event_type": event_type,
            "metadata": {"daydream.run.id": RUN_ID, **metadata}, "inputs": {}, "outputs": {}, "config": {},
            "metrics": {}, "feedback": [], "user_properties": {}}


def _generation(event_id: str, started_ms: int, end_ns: int) -> dict[str, Any]:
    return _hh_event(event_id, "model", **{"daydream.generation.native_started_at_unix_ms": started_ms,
                                           "daydream.generation.native_started_at_unix_ns": started_ms * 1_000_000,
                                           "daydream.generation.sealed_end_unix_ns": end_ns,
                                           "daydream.generation.duration_ns": end_ns - started_ms * 1_000_000})


def test_replay_reconcile_accepts_second_generation_distinct_timing_and_missing_model() -> None:
    """Only the first replay generation is bound to the manifest's historical timing; later generations stay
    self-consistent. Missing stored model evidence is allowed; a present wrong model fails."""
    generations = [_generation("first", 1788690314289, 1788690709621000000),
                   _generation("second", 1788690314500, 1788690709624202000)]
    # One identity-bearing LangSmith row (association metadata at extra.metadata) satisfies its destination.
    langsmith = {"run_id": RUN_ID, "runs": [{
        "id": "ls-run-1", "name": "daydream.run", "run_type": "chain", "status": "success", "trace_id": "trace-1",
        "start_time": "2026-09-07T00:00:00Z", "end_time": "2026-09-07T00:01:00Z", "parent_run_id": None,
        "extra": {"metadata": {"daydream_run_id": RUN_ID, "daydream.session.id": "dd-session-1"}}}]}
    matrix = json.loads((FIXTURES / "readback-matrix.json").read_text())

    def compare(**billed: object) -> list[dict[str, Any]]:
        rows = [_hh_event("billed", "chain", **{"gen_ai.usage.cost": 0.00402781, **billed}), *generations]
        stored: list[dict[str, Any]] = _verifier.compare_stored(
            {"honeyhive": {"rows": rows}, "langsmith": langsmith}, matrix, acceptance_kind="sanitized_protocol_replay")
        return stored

    assert compare() == []
    assert any(row.get("field") == "honeyhive.rows[0].gen_ai.response.model"
               for row in compare(**{"gen_ai.response.model": "some-other-model"}))
