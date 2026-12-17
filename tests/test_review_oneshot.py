"""Tests for Seam 3: opt-in stateless one-shot HTTP backend and escalation fast path (#2114)."""

from __future__ import annotations

import asyncio
import hashlib
import json
from typing import TYPE_CHECKING, Any, cast

import httpx
import pytest

from daydream import clock
from daydream.backends import AgentRequest, DiagnosticEvent, HostToolOutput, JsonOutput, UsageEvent
from daydream.backends.openai_compat import (
    ONE_SHOT_MAX_RESPONSE_BYTES,
    ONE_SHOT_SCHEMAS,
    ONE_SHOT_SEARCH_GUIDANCE,
    OneShotConfig,
    OneShotHttpBackend,
)
from daydream.committed_review_model import AttemptRecord, ReviewedDecision, Settings
from daydream.committed_review_prompts import (
    DispatchPromptOptions,
    build_dispatch_instructions,
    validate_operator_instructions,
)
from daydream.context_fulfillment import FULFILL_TOTAL_MAX_BYTES, fulfill_context_need
from daydream.evidence.models import DAYDREAM_DIRNAME, DaydreamRunFlow, run_directory, run_document_path
from daydream.evidence.recorder import EvidenceRecorder
from daydream.first_message_context import supplied_target_context
from daydream.git.snapshot import capture_source
from daydream.host_tools import HostToolBinding, HostToolEndpoint
from daydream.redaction_filters import HOST_TOKEN_FRAMING_PREFIX
from daydream.review_budget import BudgetLedger, ReasonCode
from daydream.review_engine import Review
from daydream.review_oneshot import (
    OneShotOutcome,
    create_one_shot_backend,
    is_one_shot_eligible,
    plan_one_shot_fallback,
    record_one_shot_settings,
    run_one_shot_attempt,
    validate_one_shot_config,
)
from daydream.review_result import analyzed_subject
from daydream.review_stage_inputs import StageInputs
from tests.harness.fake_clock import FakeClock
from tests.harness.git_helpers import commit, git, init_repo, seed_feature_branch, write_and_stage

if TYPE_CHECKING:
    from collections.abc import AsyncIterator, Callable, Sequence
    from pathlib import Path

    from daydream.host_tool_state import JsonObject

BASE: dict[str, str | bytes] = {
    "api.py": "VALUE = 1\nOTHER = 1\n",
    "caller.py": "TOTAL = 10 / 1\n",
}
FEATURE: dict[str, str | bytes] = {
    "api.py": "VALUE = 0\nOTHER = 1\n",
    "caller.py": "TOTAL = 10 / 0\n",
}
_MODEL = "deepseek/deepseek-v4.1-flash-1214"


@pytest.fixture(autouse=True)
def fake_clock(monkeypatch: pytest.MonkeyPatch) -> FakeClock:
    return FakeClock(monotonic_value=100.0).install(monkeypatch)


def _review_from_repo(repo: Path, work_dir: Path) -> tuple[Review, Path]:
    base_sha, head = git(repo, "rev-parse", "main"), git(repo, "rev-parse", "HEAD")
    captured = capture_source(repo, work_dir / "captured", base_sha=base_sha, head_sha=head, local=False, exclude=[])
    diff_path = work_dir / "diff.patch"
    diff_path.write_text(captured.diff, encoding="utf-8")
    inputs = StageInputs.capture(diff_path, captured.files, captured)
    subject = analyzed_subject("committed", head, base_sha, hashlib.sha256(captured.diff.encode()).hexdigest())
    return Review(inputs, "run-oneshot", subject, root=captured.root), diff_path


def _make_review(
    tmp_path: Path,
    base: dict[str, str | bytes] | None = None,
    feature: dict[str, str | bytes] | None = None,
) -> tuple[Review, Path]:
    repo = tmp_path / "subject"
    seed_feature_branch(repo, base=base or BASE, feature=feature or FEATURE)
    return _review_from_repo(repo, tmp_path)


def _make_renamed_review(tmp_path: Path, old_path: str, new_path: str, content: str) -> Review:
    repo = tmp_path / "subject"
    init_repo(repo)
    write_and_stage(repo, old_path, content)
    commit(repo, "base")
    git(repo, "checkout", "-b", "feature")
    git(repo, "mv", old_path, new_path)
    commit(repo, "rename")
    review, _ = _review_from_repo(repo, tmp_path)
    return review


class _ReusableTransport(httpx.AsyncBaseTransport):
    def __init__(self, handler: Callable[[httpx.Request], httpx.Response]) -> None:
        self._handler = handler
        self.closed = False
        self.calls = 0

    async def handle_async_request(self, request: httpx.Request) -> httpx.Response:
        if self.closed:
            raise RuntimeError("shared transport was closed")
        self.calls += 1
        return self._handler(request)

    async def aclose(self) -> None:
        self.closed = True


class _UnreadStream(httpx.AsyncByteStream):
    def __init__(self) -> None:
        self.read_started = False

    async def __aiter__(self) -> AsyncIterator[bytes]:
        self.read_started = True
        yield b"x" * 16


class _OversizedStream(httpx.AsyncByteStream):
    def __init__(self, total_chunks: int = 20, chunk_size: int = 64 * 1024) -> None:
        self._total_chunks = total_chunks
        self._chunk_size = chunk_size
        self.chunks_yielded = 0

    async def __aiter__(self) -> AsyncIterator[bytes]:
        for _ in range(self._total_chunks):
            self.chunks_yielded += 1
            yield b"a" * self._chunk_size


def _source(review: Review, file: str, side: str = "new") -> str:
    return next(opt.source_id for opt in review.targets[file].source_options if opt.side == side)


def _chat_response(
    content: dict[str, object] | str,
    *,
    status_code: int = 200,
    usage: dict[str, object] | None = None,
    finish_reason: str = "stop",
    msg_id: str = "chatcmpl-oneshot-1",
    model: str = _MODEL,
) -> httpx.Response:
    text = content if isinstance(content, str) else json.dumps(content)
    body: dict[str, object] = {
        "id": msg_id,
        "model": model,
        "choices": [{"index": 0, "message": {"role": "assistant", "content": text}, "finish_reason": finish_reason}],
    }
    if usage is not None:
        body["usage"] = usage
    return httpx.Response(status_code, json=body)


def _budget(limit: int = 20, wall_s: float = 60.0) -> BudgetLedger:
    return BudgetLedger("committed:oneshot", deadline=clock.monotonic() + wall_s, limit=limit, start_floor=1)


def _config(
    transport: httpx.AsyncBaseTransport,
    *,
    endpoint_url: str = "https://api.example.com/v1",
    api_key: str | None = "sk-test-secret-123456",
    headers: dict[str, str] | None = None,
) -> OneShotConfig:
    return OneShotConfig(
        endpoint_url=endpoint_url,
        model=_MODEL,
        provider="deepseek",
        api_key=api_key,
        headers=headers or {},
        transport=transport,
    )


def _claim_payload(review: Review, *, file: str = "api.py", source_id: str | None = None) -> dict[str, Any]:
    cited = source_id or _source(review, file)
    return {
        "uid": "",
        "revision": 0,
        "title": "Zero divisor introduced",
        "payload": {
            "claim": "VALUE changes to zero, triggering ZeroDivisionError in callers.",
            "trigger": "caller.py divides by zero.",
            "consequence": "Unhandled ZeroDivisionError at runtime.",
            "grounds": "api.py sets VALUE = 0 on line 1.",
            "file": file,
            "line": 1,
            "severity": "high",
            "evidence_refs": [{"source_id": cited, "basis": "supplied_diff", "source_range": None}],
        },
    }


def _reviewed(*targets: str) -> list[dict[str, Any]]:
    return [{"target_id": t, "status": "reviewed", "reason": "", "evidence_refs": []} for t in targets]


@pytest.mark.parametrize(
    "kwargs",
    [
        {"endpoint_url": "http://api.example.com/v1", "model": _MODEL},
        {"endpoint_url": "ftp://localhost/v1", "model": _MODEL},
        {"endpoint_url": "https://user:pass@api.example.com/v1", "model": _MODEL},
        {"endpoint_url": "https://token@api.example.com/v1", "model": _MODEL},
        {"endpoint_url": "https://api.example.com/v1?api_key=abc", "model": _MODEL},
        {"endpoint_url": "https://api.example.com/v1#frag", "model": _MODEL},
        {"endpoint_url": "https:///v1", "model": _MODEL},
        {"endpoint_url": "https://api.example.com/v1", "model": "   "},
        {"endpoint_url": "https://api.example.com/v1", "model": _MODEL, "provider": ""},
        {"endpoint_url": "https://api.example.com/v1", "model": _MODEL, "timeout_s": 0.0},
        {"endpoint_url": "https://api.example.com/v1", "model": _MODEL, "timeout_s": float("nan")},
        {"endpoint_url": "https://api.example.com/v1", "model": _MODEL, "timeout_s": True},
        {"endpoint_url": "https://api.example.com/v1", "model": _MODEL, "max_discovery_targets": 0},
        {"endpoint_url": "https://api.example.com/v1", "model": _MODEL, "max_discovery_targets": True},
        {"endpoint_url": "https://api.example.com/v1", "model": _MODEL, "max_discovery_bytes": -1},
        {"endpoint_url": "https://api.example.com/v1", "model": _MODEL, "discovery": 1},
        {"endpoint_url": "https://api.example.com/v1", "model": _MODEL, "challenge": 0},
        {"endpoint_url": "https://api.example.com/v1", "model": _MODEL, "api_key_env": "  "},
        {"endpoint_url": "https://api.example.com/v1", "model": _MODEL, "api_key": 123},
        {"endpoint_url": "https://api.example.com/v1", "model": _MODEL, "headers": ["not-a-mapping"]},
        {"endpoint_url": "https://api.example.com/v1", "model": _MODEL, "headers": {" ": "val"}},
        {"endpoint_url": "https://api.example.com/v1", "model": _MODEL, "reasoning_effort": "turbo"},
        {"endpoint_url": "https://api.example.com/v1", "model": _MODEL, "reasoning_effort": 123},
    ],
)
def test_one_shot_config_rejects_invalid_inputs(kwargs: dict[str, Any]) -> None:
    with pytest.raises(ValueError, match="one-shot"):
        OneShotConfig(**kwargs)


def test_one_shot_config_allows_https_and_loopback_and_hides_secrets() -> None:
    for url in ("https://api.example.com/v1", "http://127.0.0.1:8080/v1", "http://localhost:9000", "http://[::1]:8000"):
        cfg = OneShotConfig(
            endpoint_url=url,
            model=_MODEL,
            provider="openai-compatible",
            api_key="sk-super-secret-value",
            api_key_env="FALLBACK_KEY",
            headers={"X-Secret-Header": "hdr-secret-value"},
        )
        rendered = repr(cfg)
        assert "sk-super-secret-value" not in rendered
        assert "hdr-secret-value" not in rendered
        assert "X-Secret-Header" not in rendered
        assert cfg.bind_identity() == {"endpoint_url": url, "model": _MODEL, "provider": "openai-compatible"}
        assert cfg.resolve_api_key({"FALLBACK_KEY": "env-key"}) == "sk-super-secret-value"

    env_cfg = OneShotConfig(endpoint_url="https://api.example.com/v1", model=_MODEL, api_key="", api_key_env="MY_KEY")
    assert env_cfg.resolve_api_key({"MY_KEY": "from-env"}) == "from-env"
    assert env_cfg.resolve_api_key({}) is None
    assert OneShotConfig(endpoint_url="https://api.example.com/v1", model=_MODEL).resolve_api_key({}) is None
    assert validate_one_shot_config(None) is None
    assert validate_one_shot_config(env_cfg) is env_cfg
    with pytest.raises(ValueError, match="OneShotConfig"):
        validate_one_shot_config("not-a-config")


async def test_eligibility_gates_for_discovery_challenge_and_other_kinds(tmp_path: Path) -> None:
    review, _ = _make_review(tmp_path)
    (disc_id,) = review.plan("discovery", [("api.py", "caller.py")])
    disc = review.attempts[disc_id]
    cfg = OneShotConfig(endpoint_url="https://api.example.com/v1", model=_MODEL)

    assert not is_one_shot_eligible(None, disc, review, supply=True, incremental=False, has_omitted_claims=False)
    assert is_one_shot_eligible(cfg, disc, review, supply=True, incremental=False, has_omitted_claims=False)
    assert not is_one_shot_eligible(cfg, disc, review, supply=False, incremental=False, has_omitted_claims=False)
    assert not is_one_shot_eligible(cfg, disc, review, supply=True, incremental=True, has_omitted_claims=False)

    disabled = OneShotConfig(endpoint_url="https://api.example.com/v1", model=_MODEL, discovery=False)
    assert not is_one_shot_eligible(disabled, disc, review, supply=True, incremental=False, has_omitted_claims=False)

    small_count = OneShotConfig(endpoint_url="https://api.example.com/v1", model=_MODEL, max_discovery_targets=1)
    assert not is_one_shot_eligible(small_count, disc, review, supply=True, incremental=False, has_omitted_claims=False)

    small_bytes = OneShotConfig(endpoint_url="https://api.example.com/v1", model=_MODEL, max_discovery_bytes=10)
    assert not is_one_shot_eligible(small_bytes, disc, review, supply=True, incremental=False, has_omitted_claims=False)

    review.close(disc_id)
    for kind in ("follow_up", "cross_assignment"):
        (other_id,) = review.plan(kind, [("api.py",)])
        assert not is_one_shot_eligible(
            cfg, review.attempts[other_id], review, supply=True, incremental=False, has_omitted_claims=False
        )
        review.close(other_id)

    # Hard-denied security paths (current and pre-rename) fail discovery eligibility
    auth_review, _ = _make_review(
        tmp_path / "auth", base={"auth/login.py": "OK = True\n"}, feature={"auth/login.py": "OK = False\n"}
    )
    (auth_id,) = auth_review.plan("discovery", [("auth/login.py",)])
    assert not is_one_shot_eligible(
        cfg, auth_review.attempts[auth_id], auth_review, supply=True, incremental=False, has_omitted_claims=False
    )
    rename_review = _make_renamed_review(tmp_path / "rename_auth", "auth/login.py", "plain.py", "OK = True\n")
    (rename_id,) = rename_review.plan("discovery", [("plain.py",)])
    assert not is_one_shot_eligible(
        cfg, rename_review.attempts[rename_id], rename_review, supply=True, incremental=False, has_omitted_claims=False
    )

    # Challenge eligibility requires challenge=True, non-empty claims, and zero omitted claims
    (seed_id,) = review.plan("discovery", [("api.py", "caller.py")])
    binding, _ = review.open(seed_id, budget=_budget(), reserves={}, incremental=False)
    async with binding.attempt(HostToolEndpoint):
        payload: dict[str, Any] = {"targets": _reviewed("api.py", "caller.py"), "claims": [_claim_payload(review)]}
        binding.admit("seed-1", "structured_output", payload, terminal=True)
        binding.submit("seed-1", payload)
    review.close(seed_id)
    claim = next(iter(review.claims.values()))
    (chal_id,) = review.plan("challenge", claims=[{claim.uid: claim.revision}])
    chal = review.attempts[chal_id]
    no_chal = OneShotConfig(endpoint_url="https://api.example.com/v1", model=_MODEL, challenge=False)
    assert is_one_shot_eligible(cfg, chal, review, supply=False, incremental=False, has_omitted_claims=False)
    assert not is_one_shot_eligible(cfg, chal, review, supply=False, incremental=False, has_omitted_claims=True)
    assert not is_one_shot_eligible(no_chal, chal, review, supply=False, incremental=False, has_omitted_claims=False)


def _assert_discovery_evidence(
    recorder: EvidenceRecorder, review: Review, claim_uid: str
) -> None:
    _, raw_doc = recorder.reference().validated("run-oneshot")
    doc = cast("dict[str, Any]", raw_doc)
    extra = doc["extra"]
    (context,) = extra["request_contexts"].values()
    assert (context["tools"], context["tools_sha256"]) == ([], hashlib.sha256(b"[]").hexdigest())
    recorded_prompt = context["system_prompt"]
    assert "SECRET_OPERATOR_CANARY_RULE_99" not in recorded_prompt
    assert "[withheld:" in recorded_prompt

    subtrajectories = extra["subtrajectories"]
    assert len(subtrajectories) == 1
    invocation = subtrajectories[0]
    assert invocation["requests"][0]["backend"] == "one_shot_http"
    assert invocation["requests"][0]["controls"]["tool_count"] == 0
    assert review.provenance.created[claim_uid] == (recorder.trajectory_id, invocation["invocation_id"])

    agent_step = next(step for step in doc["steps"] if step["source"] == "agent")
    assert agent_step["tool_calls"][0]["function_name"] == "structured_output"
    tool_call_id = agent_step["tool_calls"][0]["tool_call_id"]
    assert agent_step["observation"]["results"][0]["source_call_id"] == tool_call_id
    assert agent_step["observation"]["results"][0]["extra"]["is_error"] is False
    metrics = agent_step["metrics"]
    assert (metrics["prompt_tokens"], metrics["completion_tokens"], metrics["cached_tokens"]) == (1000, 200, 400)
    assert metrics["extra"]["reasoning_tokens"] == 40
    # 1000 input (cached falls back to input) @ $0.10/1M + 200 output @ $0.40/1M = $0.00018
    assert metrics["cost_usd"] == pytest.approx(0.00018)


async def test_discovery_one_shot_direct_admission_records_evidence_and_provenance(tmp_path: Path) -> None:
    review, _ = _make_review(tmp_path)
    (attempt_id,) = review.plan("discovery", [("api.py", "caller.py")])
    captured_requests: list[tuple[str, dict[str, str], dict[str, Any]]] = []

    def handler(req: httpx.Request) -> httpx.Response:
        captured_requests.append((str(req.url), dict(req.headers), json.loads(req.content)))
        return _chat_response(
            {"targets": _reviewed("api.py", "caller.py"), "claims": [_claim_payload(review)],
             "need_more_context": None},
            usage={"prompt_tokens": 1000, "completion_tokens": 200,
                   "prompt_tokens_details": {"cached_tokens": 400},
                   "completion_tokens_details": {"reasoning_tokens": 40}},
        )

    operator = validate_operator_instructions("SECRET_OPERATOR_CANARY_RULE_99")
    assert operator is not None
    instructions = build_dispatch_instructions(
        "discovery", "Check correctness.", "tok-frame-1",
        DispatchPromptOptions(supplied=True, incremental_admission=False, focused_cross=False,
                              advisory_hints=False, operator=operator),
    )
    cfg = _config(httpx.MockTransport(handler), headers={"X-Custom-Header": "ok"})
    recorder = EvidenceRecorder(
        path=run_document_path(run_directory(tmp_path / "evidence" / DAYDREAM_DIRNAME, "run-oneshot")),
        run_flow=DaydreamRunFlow.COMMITTED_REVIEW, target_dir=tmp_path / "evidence", session_id="run-oneshot",
    )

    async with recorder:
        outcome = await run_one_shot_attempt(
            cfg, review, review.attempts[attempt_id], instructions=instructions,
            prompt="tok-frame-1 Review api.py and caller.py", budget=_budget(),
            reserves={"challenge_s": 30.0}, recorded_system_prompt=operator.recorded,
        )

    assert outcome == OneShotOutcome(settled=True, escalate=False, reason=None, stop=None)
    assert len(captured_requests) == 1
    req_url, req_headers, req_body = captured_requests[0]
    assert (req_url, req_headers["authorization"], req_headers["x-custom-header"]) == (
        "https://api.example.com/v1/chat/completions", "Bearer sk-test-secret-123456", "ok"
    )
    assert (req_body["model"], req_body["temperature"]) == (_MODEL, 0)
    assert "tools" not in req_body
    assert req_body["response_format"]["json_schema"]["schema"] == ONE_SHOT_SCHEMAS["discovery"]
    assert ONE_SHOT_SEARCH_GUIDANCE in req_body["messages"][0]["content"]
    assert "SECRET_OPERATOR_CANARY_RULE_99" in req_body["messages"][0]["content"]

    assert isinstance(review.decisions["api.py"], ReviewedDecision)
    assert isinstance(review.decisions["caller.py"], ReviewedDecision)
    claim = next(iter(review.claims.values()))
    assert claim.attempt_id == attempt_id
    record = review.log[0]
    assert isinstance(record, AttemptRecord)
    assert (record.route, record.accepted, record.settled, record.cleanup_complete, record.stop) == (
        "one_shot", True, True, True, None
    )
    _assert_discovery_evidence(recorder, review, claim.uid)

    settings: Settings = {}
    record_one_shot_settings(settings, cfg, outcome, "discovery")
    assert settings["one_shot"] == {
        "endpoint_url": "https://api.example.com/v1", "provider": "deepseek", "model": _MODEL,
        "attempts": 1, "settled": 1, "escalations": 0,
        "by_kind": {"discovery": {"attempts": 1, "settled": 1, "escalations": 0}},
    }


async def test_challenge_one_shot_direct_admission_judges_fresh(tmp_path: Path) -> None:
    review, _ = _make_review(tmp_path)
    (disc_id,) = review.plan("discovery", [("api.py", "caller.py")])

    def _shared_handler(req: httpx.Request) -> httpx.Response:
        schema_props = json.loads(req.content)["response_format"]["json_schema"]["schema"]["properties"]
        if "verdicts" not in schema_props:
            return _chat_response({
                "targets": _reviewed("api.py", "caller.py"),
                "claims": [_claim_payload(review)],
                "need_more_context": None,
            })
        claim = next(iter(review.claims.values()))
        return _chat_response({
            "verdicts": [{
                "uid": claim.uid,
                "revision": claim.revision,
                "verdict": "confirmed",
                "duplicate_of": None,
                "grounds": "Verified division by zero in caller.py against api.py.",
                "evidence_refs": [],
            }],
            "claims": [],
            "need_more_context": None,
        })

    # Reusing one caller-supplied transport across consecutive attempts on the same OneShotConfig must not close it.
    transport = _ReusableTransport(_shared_handler)
    shared_cfg = _config(transport, endpoint_url="https://api.example.com/v1/chat/completions")
    disc_out = await run_one_shot_attempt(
        shared_cfg, review, review.attempts[disc_id],
        instructions="Discover.", prompt="Check.", budget=_budget(), reserves={},
    )
    assert disc_out.settled is True
    assert transport.closed is False
    claim = next(iter(review.claims.values()))

    (chal_id,) = review.plan("challenge", claims=[{claim.uid: claim.revision}])
    assert chal_id != claim.revised_by
    chal_out = await run_one_shot_attempt(
        shared_cfg, review, review.attempts[chal_id],
        instructions="Challenge.", prompt="Verify claim.", budget=_budget(), reserves={},
    )

    assert chal_out == OneShotOutcome(settled=True, escalate=False, reason=None, stop=None)
    assert (transport.closed, transport.calls) == (False, 2)
    judged = review.claims[claim.uid]
    assert judged.disposition == "confirmed"
    assert judged.judged_fresh() is True
    assert isinstance(review.log[-1], AttemptRecord)
    assert (review.log[-1].route, review.log[-1].accepted) == ("one_shot", True)
    await transport.aclose()
    assert transport.closed is True


async def _assert_escalation_fallback(
    review: Review, cfg: OneShotConfig, attempt_id: str, outcome: OneShotOutcome
) -> None:
    attempt = review.attempts[attempt_id]
    is_challenge = attempt.kind == "challenge"
    keys = (
        tuple(f"{uid}@{rev}" for uid, rev in outcome.remaining_claims.items())
        if is_challenge
        else outcome.remaining_targets
    )

    def _plan_same() -> str:
        if is_challenge:
            return review.plan("challenge", claims=[outcome.remaining_claims])[0]
        return review.plan("discovery", [outcome.remaining_targets])[0]

    def _assert_assigned(new_id: str | None, old_id: str) -> str:
        assert new_id is not None
        assert new_id != old_id
        assert review.attempts[new_id].kind == attempt.kind
        if is_challenge:
            assert review.attempts[new_id].claims == outcome.remaining_claims
        else:
            assert review.attempts[new_id].targets == outcome.remaining_targets
        assert review.owners == dict.fromkeys(keys, new_id)
        return new_id

    # Default keep_ownership=False released ownership; fallback replans and fails closed if already held.
    fallback_id = _assert_assigned(plan_one_shot_fallback(review, attempt, outcome), attempt_id)
    with pytest.raises(ValueError, match="attempts take only"):
        plan_one_shot_fallback(review, attempt, outcome)
    review.close(fallback_id)
    assert review.owners == {}

    # keep_ownership=True preserves ownership on the original attempt until atomic continue_attempt transfer.
    held_id = _plan_same()
    held_out = await run_one_shot_attempt(
        cfg, review, review.attempts[held_id], instructions="Retry.", prompt="Check.",
        budget=_budget(), reserves={}, keep_ownership=True,
    )
    assert (held_out.settled, held_out.escalate, held_out.stop) == (False, True, None)
    assert review.owners == dict.fromkeys(keys, held_id)
    with pytest.raises(ValueError, match="attempts take only"):
        _plan_same()
    held_fb = _assert_assigned(plan_one_shot_fallback(review, review.attempts[held_id], held_out), held_id)
    with pytest.raises(ValueError, match="attempts take only"):
        plan_one_shot_fallback(review, review.attempts[held_id], held_out)
    review.close(held_fb)
    assert review.owners == {}


async def test_need_more_context_escalation_is_atomic_for_discovery_and_challenge(tmp_path: Path) -> None:
    review, _ = _make_review(tmp_path)
    (disc_id,) = review.plan("discovery", [("api.py", "caller.py")])
    # Even when targets and claims are populated alongside need_more_context, NOTHING may install.
    disc_cfg = _config(
        httpx.MockTransport(
            lambda _req: _chat_response({
                "targets": _reviewed("api.py", "caller.py"),
                "claims": [_claim_payload(review)],
                "need_more_context": {
                    "reason": "Need full caller graph across untouched modules.",
                    "paths": ["caller.py"],
                    "symbols": ["TOTAL"],
                },
            })
        )
    )
    disc_out = await run_one_shot_attempt(
        disc_cfg, review, review.attempts[disc_id],
        instructions="Discover.", prompt="Check.", budget=_budget(), reserves={},
    )
    assert (disc_out.settled, disc_out.escalate, disc_out.stop) == (False, True, None)
    assert disc_out.remaining_targets == ("api.py", "caller.py")
    assert review.decisions == {}
    assert review.claims == {}
    assert review.owners == {}
    assert isinstance(review.log[-1], AttemptRecord)
    assert (review.log[-1].route, review.log[-1].accepted, review.log[-1].stop) == ("one_shot_escalated", False, None)
    await _assert_escalation_fallback(review, disc_cfg, disc_id, disc_out)

    # Seed one claim, then escalate challenge with verdicts populated alongside need_more_context
    (seed_id,) = review.plan("discovery", [("api.py", "caller.py")])
    seed_cfg = _config(
        httpx.MockTransport(
            lambda _req: _chat_response({
                "targets": _reviewed("api.py", "caller.py"),
                "claims": [_claim_payload(review)],
                "need_more_context": None,
            })
        )
    )
    seed_out = await run_one_shot_attempt(
        seed_cfg, review, review.attempts[seed_id],
        instructions="Discover.", prompt="Check.", budget=_budget(), reserves={},
    )
    assert plan_one_shot_fallback(review, review.attempts[seed_id], seed_out) is None
    claim = next(iter(review.claims.values()))
    (chal_id,) = review.plan("challenge", claims=[{claim.uid: claim.revision}])
    chal_cfg = _config(
        httpx.MockTransport(
            lambda _req: _chat_response({
                "verdicts": [{
                    "uid": claim.uid,
                    "revision": claim.revision,
                    "verdict": "rejected",
                    "duplicate_of": None,
                    "grounds": "Premature guess.",
                    "evidence_refs": [],
                }],
                "claims": [],
                "need_more_context": {"reason": "Need caller tests.", "paths": ["tests/test_api.py"], "symbols": []},
            })
        )
    )
    chal_out = await run_one_shot_attempt(
        chal_cfg, review, review.attempts[chal_id],
        instructions="Challenge.", prompt="Verify.", budget=_budget(), reserves={},
    )
    assert (chal_out.settled, chal_out.escalate, chal_out.stop) == (False, True, None)
    assert chal_out.remaining_claims == {claim.uid: claim.revision}
    assert review.claims[claim.uid].disposition == "unresolved"
    assert review.claims[claim.uid].verdicts == []
    assert review.owners == {}
    assert isinstance(review.log[-1], AttemptRecord)
    assert (review.log[-1].route, review.log[-1].accepted, review.log[-1].stop) == ("one_shot_escalated", False, None)
    await _assert_escalation_fallback(review, chal_cfg, chal_id, chal_out)

    settings: Settings = {}
    record_one_shot_settings(settings, disc_cfg, disc_out, "discovery")
    record_one_shot_settings(settings, chal_cfg, chal_out, "challenge")
    one_shot = settings["one_shot"]
    assert isinstance(one_shot, dict)
    assert (one_shot["attempts"], one_shot["settled"], one_shot["escalations"]) == (2, 0, 2)


async def test_operational_and_domain_failures_fail_open_to_escalation(tmp_path: Path) -> None:
    review, _ = _make_review(tmp_path)

    def _connect_error(req: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("refused sk-test-secret-123456", request=req)

    def _read_timeout(req: httpx.Request) -> httpx.Response:
        raise httpx.ReadTimeout("timed out before wall deadline", request=req)

    unread_stream = _UnreadStream()
    oversized_stream = _OversizedStream()

    cases = (
        ("http_500", lambda _req: httpx.Response(500, text="server error sk-test-secret-123456")),
        ("connect_error", _connect_error),
        ("read_timeout", _read_timeout),
        ("oversized_content_length", lambda _req: httpx.Response(
            200, headers={"Content-Length": str(ONE_SHOT_MAX_RESPONSE_BYTES + 1)}, stream=unread_stream)),
        ("oversized_stream", lambda _req: httpx.Response(200, stream=oversized_stream)),
        ("non_json_body", lambda _req: httpx.Response(
            200, content=b"<html>502</html>", headers={"Content-Length": "invalid"})),
        ("empty_choices", lambda _req: httpx.Response(200, json={"id": "x", "choices": [], "usage": {}})),
        ("missing_content", lambda _req: httpx.Response(200, json={"id": "x", "choices": [{"message": {}}]})),
        ("malformed_json", lambda _req: _chat_response("{not valid json")),
        ("non_dict_json", lambda _req: _chat_response("[1, 2]")),
        ("nan_json", lambda _req: _chat_response('{"targets": NaN}')),
        ("schema_error", lambda _req: _chat_response({"targets": _reviewed("api.py"), "unexpected_extra": True})),
        ("bad_source_id", lambda _req: _chat_response({
            "targets": _reviewed("api.py", "caller.py"),
            "claims": [_claim_payload(review, source_id="source:99999")],
            "need_more_context": None,
        })),
    )

    for case, handler in cases:
        (attempt_id,) = review.plan("discovery", [("api.py", "caller.py")])
        outcome = await run_one_shot_attempt(
            _config(httpx.MockTransport(handler)),
            review,
            review.attempts[attempt_id],
            instructions="Discover.",
            prompt="Check.",
            budget=_budget(),
            reserves={},
        )
        assert (outcome.settled, outcome.escalate, outcome.stop) == (False, True, None), case
        assert outcome.remaining_targets == ("api.py", "caller.py"), case
        assert review.decisions == {}, case
        assert review.claims == {}, case
        assert review.owners == {}, case
        assert isinstance(review.log[-1], AttemptRecord)
        assert (review.log[-1].route, review.log[-1].accepted, review.log[-1].stop) == (
            "one_shot_escalated", False, None
        )
    assert unread_stream.read_started is False
    assert 1 <= oversized_stream.chunks_yielded < 20

    # CR/LF headers are refused; opaque api_key and bare bearer tokens in headers are scrubbed from diagnostics.
    with pytest.raises(ValueError, match="headers"):
        OneShotConfig(endpoint_url="https://api.example.com/v1", model="m", headers={"X-Bad": "a\r\nb"})
    opaque_key, opaque_hdr = "OPAQUE-KEY-98765", "OPAQUE-HDR-43210"

    def _leaky_error(req: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError(f"leaked {opaque_key} and {opaque_hdr}", request=req)

    leaky_cfg = OneShotConfig(
        endpoint_url="https://api.example.com/v1", model="m", api_key=opaque_key,
        headers={"Authorization": f"Bearer {opaque_hdr}"}, transport=httpx.MockTransport(_leaky_error),
    )
    scrub_binding = HostToolBinding(accept=lambda _v: {"ok": True}, deadline=clock.monotonic() + 30.0)
    scrub_events = [ev async for ev in OneShotHttpBackend(leaky_cfg).execute(
        tmp_path, AgentRequest("go", output=HostToolOutput(ONE_SHOT_SCHEMAS["discovery"], scrub_binding)))]
    diags = [ev for ev in scrub_events if isinstance(ev, DiagnosticEvent)]
    assert len(diags) == 1
    assert opaque_key not in diags[0].message
    assert opaque_hdr not in diags[0].message


async def test_partial_submission_escalates_remaining_targets_only(tmp_path: Path) -> None:
    review, _ = _make_review(tmp_path)
    (attempt_id,) = review.plan("discovery", [("api.py", "caller.py")])
    cfg = _config(
        httpx.MockTransport(
            lambda _req: _chat_response({"targets": _reviewed("api.py"), "claims": [], "need_more_context": None})
        )
    )
    outcome = await run_one_shot_attempt(
        cfg, review, review.attempts[attempt_id],
        instructions="Discover.", prompt="Check.", budget=_budget(), reserves={},
    )
    assert (outcome.settled, outcome.escalate, outcome.reason) == (False, True, "partial_submission")
    assert outcome.remaining_targets == ("caller.py",)
    assert isinstance(review.decisions["api.py"], ReviewedDecision)
    assert "caller.py" not in review.decisions
    assert review.owners == {}


async def test_hard_stops_cancellation_and_backend_guards_fail_closed(
    tmp_path: Path, fake_clock: FakeClock
) -> None:
    review, diff_path = _make_review(tmp_path)
    cfg = _config(httpx.MockTransport(lambda _req: _chat_response({"targets": [], "claims": []})))

    (expired_id,) = review.plan("discovery", [("api.py",)])
    expired_out = await run_one_shot_attempt(
        cfg, review, review.attempts[expired_id],
        instructions="Discover.", prompt="Check.", budget=_budget(wall_s=0.0), reserves={},
    )
    assert (expired_out.settled, expired_out.escalate) == (False, False)
    assert expired_out.stop is not None
    assert expired_out.stop.code == ReasonCode.HOST_WALL_BUDGET_EXHAUSTION

    # ReadTimeout right at the wall deadline fails closed as HOST_WALL_BUDGET_EXHAUSTION
    (timeout_id,) = review.plan("discovery", [("api.py",)])

    def deadline_timeout(req: httpx.Request) -> httpx.Response:
        fake_clock.advance(10.0)
        raise httpx.ReadTimeout("deadline hit", request=req)

    timeout_out = await run_one_shot_attempt(
        _config(httpx.MockTransport(deadline_timeout)),
        review, review.attempts[timeout_id], instructions="Discover.", prompt="Check.",
        budget=_budget(wall_s=5.0), reserves={},
    )
    assert (timeout_out.settled, timeout_out.escalate) == (False, False)
    assert timeout_out.stop is not None
    assert timeout_out.stop.code == ReasonCode.HOST_WALL_BUDGET_EXHAUSTION

    # Cancellation records INTERRUPTION and re-raises
    (cancel_id,) = review.plan("discovery", [("caller.py",)])
    with pytest.raises(asyncio.CancelledError):
        await run_one_shot_attempt(
            _config(httpx.MockTransport(lambda _req: (_ for _ in ()).throw(asyncio.CancelledError()))),
            review, review.attempts[cancel_id], instructions="Discover.", prompt="Check.",
            budget=_budget(), reserves={},
        )
    assert isinstance(review.log[-1], AttemptRecord)
    assert review.log[-1].stop is not None
    assert review.log[-1].stop.code == ReasonCode.INTERRUPTION

    # Mid-flight and pre-dispatch captured-source drift fail closed with input_unavailable
    for tamper in (True, False):
        (drift_id,) = review.plan("discovery", [("api.py",)])
        if tamper:
            def _tamper(_req: httpx.Request) -> httpx.Response:
                diff_path.write_text("tampered\n", encoding="utf-8")
                return _chat_response({"targets": _reviewed("api.py"), "claims": [], "need_more_context": None})
            drift_cfg = _config(httpx.MockTransport(_tamper))
        else:
            drift_cfg = cfg
        drift_out = await run_one_shot_attempt(
            drift_cfg, review, review.attempts[drift_id],
            instructions="Discover.", prompt="Check.", budget=_budget(), reserves={},
        )
        assert (drift_out.settled, drift_out.escalate) == (False, False)
        assert "api.py" not in review.decisions
        binding = review.attempts[drift_id].binding
        assert binding is not None
        assert binding.fatal_error is not None
        assert binding.fatal_error.code == "input_unavailable"
    await _assert_post_accept_fatal_fails_closed(tmp_path)


async def _assert_post_accept_fatal_fails_closed(tmp_path: Path) -> None:
    review_post, _ = _make_review(tmp_path / "post_accept")
    (post_id,) = review_post.plan("discovery", [("api.py",)])
    orig_open = review_post.open

    def _failing_open(*args: object, **kwargs: object) -> tuple[HostToolBinding, JsonObject]:
        b, s = orig_open(*args, **kwargs)  # type: ignore[arg-type]
        replacement = HostToolBinding(
            accept=lambda _args: (_ for _ in ()).throw(RuntimeError("post-accept crash")),
            budget=b.budget, host_tools=b.host_tools, allowed_tools=b.allowed_tools,
            protected_submission=b.protected_submission, validate=b.validate, reserves=b.reserves,
        )
        review_post.attempts[post_id].binding = replacement
        return replacement, s

    review_post.open = _failing_open  # type: ignore[method-assign]
    post_out = await run_one_shot_attempt(
        _config(httpx.MockTransport(
            lambda _req: _chat_response({"targets": _reviewed("api.py"), "claims": [], "need_more_context": None})
        )),
        review_post, review_post.attempts[post_id],
        instructions="Discover.", prompt="Check.", budget=_budget(), reserves={},
    )
    assert (post_out.settled, post_out.escalate) == (False, False)
    assert post_out.stop is not None
    post_binding = review_post.attempts[post_id].binding
    assert post_binding is not None
    post_fatal = post_binding.fatal_error
    assert post_fatal is not None
    assert post_fatal.preacceptance is False


async def test_backend_guards_unknown_model_pricing_and_active_cancel(tmp_path: Path) -> None:
    started, release = asyncio.Event(), asyncio.Event()

    async def slow_handler(_req: httpx.Request) -> httpx.Response:
        started.set()
        await release.wait()
        return _chat_response({"targets": [], "claims": [], "need_more_context": None},
                              model="unpriced-custom-model",
                              usage={"prompt_tokens": 10, "completion_tokens": 5})

    cfg = OneShotConfig(
        endpoint_url="https://api.example.com/v1", model="unpriced-custom-model",
        provider="custom", api_key=None, transport=httpx.MockTransport(slow_handler),
    )
    backend = OneShotHttpBackend(cfg)
    assert backend.bind_review_context(tmp_path) == {
        "backend": "one_shot_http", "endpoint_url": "https://api.example.com/v1",
        "model": "unpriced-custom-model", "provider": "custom",
    }
    with pytest.raises(ValueError, match="host_tools"):
        backend.execute(tmp_path, AgentRequest("hello"))
    with pytest.raises(ValueError, match="host_tools"):
        backend.execute(tmp_path, AgentRequest("hello", output=JsonOutput(ONE_SHOT_SCHEMAS["discovery"])))
    binding = HostToolBinding(accept=lambda _v: {"ok": True}, deadline=clock.monotonic() + 30.0)
    with pytest.raises(ValueError, match="host_tools"):
        backend.execute(tmp_path, AgentRequest("hello", output=HostToolOutput({}, binding)))

    stream = backend.execute(
        tmp_path, AgentRequest("go", output=HostToolOutput(ONE_SHOT_SCHEMAS["discovery"], binding), instructions="sys")
    )

    async def consume() -> list[object]:
        return [ev async for ev in stream]

    task = asyncio.create_task(consume())
    await started.wait()
    await backend.cancel()
    release.set()
    events = await task
    usage_events = [ev for ev in events if isinstance(ev, UsageEvent)]
    assert len(usage_events) == 1
    assert (usage_events[0].cost_usd, usage_events[0].cost_source) == (None, None)
    assert binding.accepted is True


def _make_twoshot_review(tmp_path: Path) -> Review:
    repo = tmp_path / "twoshot"
    base: dict[str, str | bytes] = {
        "api.py": "from helper import compute_fee\n\ndef charge(amount: int) -> int:\n    return compute_fee(amount)\n",
        "helper.py": "def compute_fee(amount: int) -> int:\n    return amount // 20\n",
        "extra.py": "def lookup_rate(tier: str) -> int:\n    return 5 if tier == 'pro' else 10\n",
        "notes.txt": "plain text note about lookup_rate\n",
        "deleted_mod.py": "def legacy_rule() -> int:\n    return 42\n",
        "auth/secrets.py": "API_SECRET = 'never-expose-me'\n",
    }
    feature: dict[str, str | bytes] = {
        "api.py": ("from helper import compute_fee\n\n"
                   "def charge(amount: int) -> int:\n    return compute_fee(amount) + 1\n"),
        "helper.py": base["helper.py"],
        "extra.py": base["extra.py"],
        "notes.txt": base["notes.txt"],
        "auth/secrets.py": base["auth/secrets.py"],
    }
    seed_feature_branch(repo, base=base, feature=feature)
    (repo / "deleted_mod.py").unlink()
    git(repo, "add", "-A")
    git(repo, "commit", "-qm", "drop deleted_mod")
    review, _ = _review_from_repo(repo, tmp_path)
    return review


def _track_async_clients(monkeypatch: pytest.MonkeyPatch) -> tuple[list[httpx.AsyncClient], list[httpx.AsyncClient]]:
    created: list[httpx.AsyncClient] = []
    closed: list[httpx.AsyncClient] = []

    class _TrackedAsyncClient(httpx.AsyncClient):
        def __init__(
            self,
            *,
            transport: httpx.AsyncBaseTransport | None = None,
            http2: bool = False,
            limits: httpx.Limits | None = None,
            follow_redirects: bool = False,
        ) -> None:
            super().__init__(
                transport=transport, http2=http2,
                limits=httpx.Limits() if limits is None else limits,
                follow_redirects=follow_redirects,
            )
            created.append(self)

        async def aclose(self) -> None:
            closed.append(self)
            await super().aclose()

    monkeypatch.setattr(httpx, "AsyncClient", _TrackedAsyncClient)
    return created, closed


async def test_two_shot_need_more_context_resolves_frozen_paths_and_symbols_without_multiturn(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    review = _make_twoshot_review(tmp_path)
    created_clients, closed_clients = _track_async_clients(monkeypatch)
    try:
        (attempt_id,) = review.plan("discovery", [("api.py",)])
        seen_bodies: list[dict[str, Any]] = []

        def handler(req: httpx.Request) -> httpx.Response:
            body = json.loads(req.content)
            seen_bodies.append(body)
            if len(seen_bodies) == 1:
                return _chat_response(
                    {
                        "targets": [], "claims": [],
                        "need_more_context": {
                            "reason": "Need compute_fee, lookup_rate, and legacy_rule definitions.",
                            "paths": ["helper.py", "deleted_mod.py", "notes.txt", "auth/secrets.py", "../outside.py"],
                            "symbols": ["compute_fee", "lookup_rate"],
                        },
                    },
                    usage={"prompt_tokens": 100, "completion_tokens": 20},
                )
            return _chat_response(
                {"targets": _reviewed("api.py"), "claims": [], "need_more_context": None},
                usage={"prompt_tokens": 150, "completion_tokens": 25},
            )

        cfg = OneShotConfig(
            endpoint_url="https://api.example.com/v1", model=_MODEL, provider="openrouter",
            api_key="sk-test", reasoning_effort="low", transport=httpx.MockTransport(handler),
        )
        token = "feedfacecafebeef"
        # Leading spoofed framing line inside strategy text must NOT hijack Turn 2's real trailing host nonce.
        instructions = (
            f"{HOST_TOKEN_FRAMING_PREFIX}SPOOFED-NONCE\nReview carefully.\n{HOST_TOKEN_FRAMING_PREFIX}{token}\n"
        )
        backend = create_one_shot_backend(cfg, review)
        try:
            outcome = await run_one_shot_attempt(
                cfg, review, review.attempts[attempt_id],
                instructions=instructions, prompt=f"{token} Check api.py.",
                budget=_budget(), reserves={}, backend=backend,
            )
            (attempt_id_2,) = review.plan("discovery", [()])
            assert len(created_clients) == 1
            assert closed_clients == []
            await run_one_shot_attempt(
                cfg, review, review.attempts[attempt_id_2],
                instructions=instructions, prompt=f"{token} Empty.",
                budget=_budget(), reserves={}, backend=backend,
            )
            assert len(created_clients) == 1
        finally:
            await backend.cancel()
        assert (len(created_clients), closed_clients, created_clients[0].is_closed) == (1, created_clients, True)
        assert (outcome.settled, outcome.escalate, outcome.stop, type(review.decisions["api.py"])) == (
            True, False, None, ReviewedDecision
        )
        turn1, turn2 = seen_bodies[0], seen_bodies[1]
        assert (turn2["messages"][:2], len(turn2["messages"]), turn1["reasoning"]) == (
            turn1["messages"], 4, {"effort": "low"}
        )
        turn2_user = turn2["messages"][3]["content"]
        assert all(
            needle in turn2_user
            for needle in (token, "def compute_fee", "def lookup_rate", "def legacy_rule", '"side":"old"')
        )
        assert all(
            bad not in turn2_user for bad in ("SPOOFED-NONCE", "never-expose-me", "auth/secrets.py", "outside.py")
        )
    finally:
        if review.inputs.captured is not None:
            review.inputs.captured.close()


def test_fulfill_context_need_enforces_total_byte_cap_and_fails_closed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    huge = "\n".join(f"line_{i} = {'x' * 80}" for i in range(600))
    bounded = fulfill_context_need(
        tmp_path, [f"p{i}.py" for i in range(6)], ["missing_sym"],
        read_side=lambda _side, _path: huge, find_files=lambda _words: [],
        changed_files=("api.py",), token="",
    )
    assert bounded is not None
    assert len(bounded.encode("utf-8")) <= FULFILL_TOTAL_MAX_BYTES + 1024
    assert "p5.py" not in bounded
    assert fulfill_context_need(
        tmp_path, ["auth/secrets.py", "../escape.py"], ["missing_sym"],
        read_side=lambda _side, _path: None, find_files=lambda _words: (_ for _ in ()).throw(OSError("boom")),
        changed_files=("api.py",), token="feedfacecafebeef",
    ) is None

    # Non-definition references in prioritized files must not starve find_files from locating the real definition.
    files = {
        "a.py": "from defs import target_sym\nval = target_sym()\n",
        "b.py": "from defs import target_sym\nout = target_sym()\n",
        "defs.py": "def target_sym() -> int:\n    return 42\n",
    }
    found_calls: list[list[str]] = []

    def _find(words: object) -> list[str]:
        assert isinstance(words, list)
        found_calls.append(list(words))
        return ["defs.py"]

    resolved = fulfill_context_need(
        tmp_path, [], ["target_sym"],
        read_side=lambda side, path: files.get(path) if side == "new" else None,
        find_files=_find, changed_files=("a.py", "b.py"), token="tok",
    )
    assert found_calls == [["target_sym"]]
    assert resolved is not None
    assert "def target_sym() -> int:" in resolved

    # Expired wall budget stops _frozen_direct_imports without reading remaining changed files.
    reads: list[str] = []
    times = iter([100.0, 200.0, 200.0])
    monkeypatch.setattr("daydream.context_fulfillment.time.monotonic", lambda: next(times, 200.0))

    def _read_tracked(_s: str, path: str) -> str | None:
        reads.append(path)
        return files.get(path)

    assert fulfill_context_need(
        tmp_path, [], ["target_sym"], read_side=_read_tracked,
        find_files=lambda _w: ["defs.py"], changed_files=("a.py", "b.py"), token="tok",
    ) is None
    assert reads == []


def test_supplied_target_context_multi_function_hunk_split_parts_and_long_caller_line(tmp_path: Path) -> None:
    repo = tmp_path / "target_ctx_edges"
    base_mod = (
        "import math\n\ndef first_op(x: int) -> int:\n    return x + 1\n\n"
        "def second_op(x: int) -> int:\n    return x + 2\n"
    )
    feat_mod = (
        "import math\n\ndef first_op(x: int) -> int:\n    return x * 10\n\n"
        "def second_op(x: int) -> int:\n    return x * 20\n"
    )
    huge_prefix = "\n".join(f"pad_{i} = '{'x' * 400}'" for i in range(10))
    caller = f"{huge_prefix}\nval = first_op(1)\nreturn val\n"
    seed_feature_branch(
        repo,
        base={"pkg/ops.py": base_mod, "pkg/caller.py": caller},
        feature={"pkg/ops.py": feat_mod, "pkg/caller.py": caller},
    )
    review, _ = _review_from_repo(repo, tmp_path / "edges_state")
    try:
        orig = review.targets["pkg/ops.py"]
        diff = review.inputs.diffs["pkg/ops.py"]
        part1 = orig.model_copy(update={"target_id": "part:000001"})
        part2 = orig.model_copy(update={"target_id": "part:000002"})
        blocks = supplied_target_context(
            review.root, [(part1, diff), (part2, diff)], ("pkg/ops.py",),
            read_side=review.source_text, find_files=lambda words: review.files_with_all("new", words),
        )
        # Single hunk editing both adjacent functions must emit enclosing_definition for BOTH.
        enc_bodies = [body for meta, body in blocks if meta["target_id"] == "part:000001"
                      and meta["context"] == "enclosing_definition"]
        assert any("def first_op" in b for b in enc_bodies)
        assert any("def second_op" in b for b in enc_bodies)
        # Split hunk targets on the same file must each keep their own imports block (not cross-suppressed).
        assert any(m["target_id"] == "part:000001" and m["context"] == "imports" for m, _ in blocks)
        assert any(m["target_id"] == "part:000002" and m["context"] == "imports" for m, _ in blocks)
        # Direct caller with >2 KiB preceding lines must still include the actual call line (never preceding pad only).
        caller_blocks = [body for meta, body in blocks if meta["target_id"] == "part:000001"
                         and meta["context"] == "direct_caller"]
        assert len(caller_blocks) == 1
        assert "first_op(1)" in caller_blocks[0]
    finally:
        if review.inputs.captured is not None:
            review.inputs.captured.close()


async def test_reasoning_effort_wire_mapping_and_empty_context_need(tmp_path: Path) -> None:
    seen: list[dict[str, Any]] = []

    def handler(req: httpx.Request) -> httpx.Response:
        seen.append(json.loads(req.content))
        if len(seen) == 1:
            return _chat_response({
                "targets": [], "claims": [],
                "need_more_context": {"reason": "Need runtime trace.", "paths": [], "symbols": []},
            })
        return _chat_response({"targets": [], "claims": [], "need_more_context": None})

    cases = (
        ("openrouter", "https://api.example.com/v1", "off", "reasoning", "reasoning_effort", {"effort": "none"}),
        ("openai-compatible", "https://openrouter.ai/api/v1", "medium", "reasoning", "reasoning_effort",
         {"effort": "medium"}),
        ("openai-compatible", "https://api.openai.com/v1", "max", "reasoning_effort", "reasoning", "xhigh"),
    )
    for provider, url, effort, expected_key, absent_key, expected_val in cases:
        cfg = OneShotConfig(
            endpoint_url=url, model=_MODEL, provider=provider,
            reasoning_effort=effort, transport=httpx.MockTransport(handler),
        )
        backend = OneShotHttpBackend(cfg)
        binding = HostToolBinding(accept=lambda v: v, deadline=clock.monotonic() + 30.0)
        try:
            _ = [ev async for ev in backend.execute(
                tmp_path, AgentRequest("go", output=HostToolOutput(ONE_SHOT_SCHEMAS["discovery"], binding))
            )]
        finally:
            await backend.cancel()
        assert seen[-1][expected_key] == expected_val
        assert absent_key not in seen[-1]


def test_enriched_supplied_target_context_includes_old_def_container_caller_and_test_snippet(
    tmp_path: Path,
) -> None:
    repo = tmp_path / "enriched"
    long_body = "\n".join(f"    step_{i} = cents + {i}  # filler line {i:03d} for caller window" for i in range(60))
    base: dict[str, str | bytes] = {
        "pkg/calc.py": (
            "import math\n\n"
            "class Ledger:\n"
            "    currency: str = 'USD'\n\n"
            "    def compute_tax(self, cents: int) -> int:\n"
            "        return math.floor(cents * 0.05)\n\n"
            "    def unchanged_fee(self, cents: int) -> int:\n"
            "        return cents\n"
        ),
        "pkg/checkout.py": (
            "from pkg.calc import Ledger\n\n"
            "def finalize(cents: int) -> int:\n"
            f"{long_body}\n"
            "    return Ledger().compute_tax(cents)\n"
        ),
        "pkg/mod_caller.py": "from pkg.calc import Ledger\nRESULT = Ledger().compute_tax(50)\n",
        "auth/denied_caller.py": "from pkg.calc import Ledger\nSECRET = Ledger().compute_tax(1)\n",
        "tests/test_calc.py": "from pkg.calc import Ledger\nassert Ledger().compute_tax(100) == 5\n",
    }
    feature: dict[str, str | bytes] = {
        **base,
        "pkg/calc.py": (
            "import math\n\n"
            "class Ledger:\n"
            "    currency: str = 'USD'\n\n"
            "    def compute_tax(self, cents: int) -> int:\n"
            "        return math.ceil(cents * 0.08)\n\n"
            "    def unchanged_fee(self, cents: int) -> int:\n"
            "        return cents\n"
        ),
    }
    seed_feature_branch(repo, base=base, feature=feature)
    review, _ = _review_from_repo(repo, tmp_path)
    try:
        assert supplied_target_context(review.root, [], ()) == []
        target = review.targets["pkg/calc.py"]
        blocks = supplied_target_context(
            review.root, [(target, review.inputs.diffs["pkg/calc.py"])], ("pkg/calc.py",),
            read_side=review.source_text,
            find_files=lambda words: review.files_with_all("new", words),
        )
        kinds = {str(meta["context"]) for meta, _ in blocks}
        assert {
            "enclosing_definition", "old_definition", "enclosing_container",
            "imports", "direct_caller", "matching_test_path", "matching_test_snippet",
        } <= kinds
        old_block = next(body for meta, body in blocks if meta["context"] == "old_definition")
        assert "math.floor(cents * 0.05)" in old_block
        assert "unchanged_fee" not in old_block
        assert "class Ledger:" in next(body for meta, body in blocks if meta["context"] == "enclosing_container")
        callers = {str(meta["path"]): body for meta, body in blocks if meta["context"] == "direct_caller"}
        # Long caller falls back to window around the call site (never omits compute_tax); denied/test callers excluded.
        assert "pkg/checkout.py" in callers
        assert "compute_tax" in callers["pkg/checkout.py"]
        assert "pkg/mod_caller.py" in callers
        assert "auth/denied_caller.py" not in callers
        assert "tests/test_calc.py" not in callers
        # No-def matching test file falls back cleanly to head lines.
        assert "assert Ledger().compute_tax(100) == 5" in next(
            body for meta, body in blocks if meta["context"] == "matching_test_snippet"
        )
    finally:
        if review.inputs.captured is not None:
            review.inputs.captured.close()


async def test_one_shot_emits_usage_on_fatal_admit_and_records_replaced_system_prompt(tmp_path: Path) -> None:
    from daydream.backends import RequestEvent, UsageEvent  # noqa: PLC0415
    from daydream.backends.openai_compat import ONE_SHOT_SEARCH_GUIDANCE  # noqa: PLC0415
    from daydream.host_tools import HostToolFatal  # noqa: PLC0415

    # 1. HostToolFatal raised during binding.submit must still emit the completed turn's UsageEvent.
    def fatal_accept(_payload: dict[str, Any]) -> dict[str, Any]:
        raise HostToolFatal("authority closed", code="authority_closed")

    cfg = OneShotConfig(
        endpoint_url="https://api.example.com/v1", model=_MODEL,
        transport=httpx.MockTransport(lambda _r: _chat_response(
            {"targets": [], "claims": [], "need_more_context": None},
            usage={"prompt_tokens": 111, "completion_tokens": 22},
        )),
    )
    backend = OneShotHttpBackend(cfg)
    binding = HostToolBinding(accept=fatal_accept, deadline=clock.monotonic() + 30.0)
    usages: list[UsageEvent] = []

    async def _drain() -> None:
        async for ev in backend.execute(
            tmp_path, AgentRequest("go", output=HostToolOutput(ONE_SHOT_SCHEMAS["discovery"], binding)),
        ):
            if isinstance(ev, UsageEvent):
                usages.extend([ev])

    try:
        with pytest.raises(HostToolFatal, match="authority closed"):
            await _drain()
    finally:
        await backend.cancel()
    assert len(usages) == 1
    assert (usages[0].usage.input_tokens, usages[0].usage.output_tokens) == (111, 22)

    # 2. Non-need_more_context schema records the transformed system_prompt in RequestEvent and prompt_bytes.
    plain_schema: dict[str, Any] = {
        "type": "object", "properties": {"answer": {"type": "string"}}, "required": ["answer"],
        "additionalProperties": False,
    }
    sent_bodies: list[dict[str, Any]] = []

    def plain_handler(req: httpx.Request) -> httpx.Response:
        sent_bodies.append(json.loads(req.content))
        return _chat_response({"answer": "ok"})

    plain_backend = OneShotHttpBackend(OneShotConfig(
        endpoint_url="https://api.example.com/v1", model=_MODEL, transport=httpx.MockTransport(plain_handler),
    ))
    plain_binding = HostToolBinding(accept=lambda v: v, deadline=clock.monotonic() + 30.0)
    raw_instructions = f"Review packet.\n{ONE_SHOT_SEARCH_GUIDANCE}"
    try:
        events = [ev async for ev in plain_backend.execute(
            tmp_path, AgentRequest(
                "go", instructions=raw_instructions, output=HostToolOutput(plain_schema, plain_binding),
            ),
        )]
    finally:
        await plain_backend.cancel()
    req_ev = next(ev for ev in events if isinstance(ev, RequestEvent))
    sent_sys = sent_bodies[0]["messages"][0]["content"]
    assert req_ev.system_prompt == sent_sys
    assert "need_more_context" not in (req_ev.system_prompt or "")
    assert plain_binding.prompt_bytes == len(f"{sent_sys}go".encode())


def test_target_context_fits_huge_defs_preserves_deleted_files_and_pure_deletions(tmp_path: Path) -> None:
    huge_lines = "\n".join(f"        step_{i} = x + {i}  # {'p' * 95}" for i in range(90))
    base: dict[str, str | bytes] = {
        "pkg/big.py": (
            "import math\n\nclass Engine:\n    scale: int = 2\n\n"
            f"    def compute_big(self, x: int) -> int:\n{huge_lines}\n        return math.floor(x)\n"
        ),
        "pkg/gone.py": (
            "import os\n\nclass Legacy:\n    def retired_op(self, v: int) -> int:\n        return len(os.sep) + v\n"
        ),
        "pkg/trim.py": (
            "import sys\n\nclass Trimmer:\n    def shrink_me(self, n: int) -> int:\n"
            "        dead_a = n + 1\n        dead_b = n + 2\n        return n + len(sys.argv)\n"
        ),
        "pkg/caller.py": (
            "from pkg.big import Engine\nfrom pkg.gone import Legacy\nfrom pkg.trim import Trimmer\n"
            "A = Engine().compute_big(1)\nB = Legacy().retired_op(2)\nC = Trimmer().shrink_me(3)\n"
        ),
    }
    feature: dict[str, str | bytes] = {
        "pkg/big.py": (
            "import math\n\nclass Engine:\n    scale: int = 2\n\n"
            f"    def compute_big(self, x: int) -> int:\n{huge_lines}\n        return math.ceil(x)\n"
        ),
        "pkg/trim.py": (
            "import sys\n\nclass Trimmer:\n    def shrink_me(self, n: int) -> int:\n"
            "        return n + len(sys.argv)\n"
        ),
        "pkg/caller.py": base["pkg/caller.py"],
    }
    seed_feature_branch(tmp_path / "edge_ctx", base=base, feature=feature)
    git(tmp_path / "edge_ctx", "rm", "pkg/gone.py")
    commit(tmp_path / "edge_ctx", "delete pkg/gone.py")
    review, _ = _review_from_repo(tmp_path / "edge_ctx", tmp_path / "edge_ctx_state")
    try:
        # 1. Huge enclosing_definition (>8 KiB) in a 4-target batch truncates to whole lines without aborting context.
        big_t = review.targets["pkg/big.py"]
        dummies = [big_t.model_copy(update={"target_id": f"pad:{i}"}) for i in range(3)]
        big_blocks = supplied_target_context(
            review.root, [(big_t, review.inputs.diffs["pkg/big.py"]), *((d, "") for d in dummies)], ("pkg/big.py",),
            read_side=review.source_text, find_files=lambda w: review.files_with_all("new", w),
        )
        assert {"enclosing_definition", "old_definition"} <= {
            str(m["context"]) for m, _ in big_blocks if m["target_id"] == "pkg/big.py"
        }
        enc_meta, enc_body = next((m, b) for m, b in big_blocks if m["context"] == "enclosing_definition")
        assert len(enc_body.encode()) <= 4 * 1024
        assert isinstance(enc_meta["source_range"], dict)
        assert enc_meta["source_range"]["start"] == 6

        # 2. Deleted-file target receives side="old" definition, container, imports, and surviving caller.
        gone_blocks = supplied_target_context(
            review.root, [(review.targets["pkg/gone.py"], review.inputs.diffs["pkg/gone.py"])], ("pkg/gone.py",),
            read_side=review.source_text, find_files=lambda w: review.files_with_all("new", w),
        )
        assert {"old_definition", "enclosing_container", "imports", "direct_caller"} <= {
            str(m["context"]) for m, _ in gone_blocks
        }
        assert any(
            m["side"] == "old" and "def retired_op" in b
            for m, b in gone_blocks if m["context"] == "old_definition"
        )

        # 3. Pure-deletion zero-context hunk (@@ -5,2 +4,0 @@) still emits enclosing, old, container, and caller blocks.
        zero_ctx_diff = (
            "diff --git a/pkg/trim.py b/pkg/trim.py\n--- a/pkg/trim.py\n+++ b/pkg/trim.py\n"
            "@@ -5,2 +4,0 @@\n-        dead_a = n + 1\n-        dead_b = n + 2\n"
        )
        trim_blocks = supplied_target_context(
            review.root, [(review.targets["pkg/trim.py"], zero_ctx_diff)], ("pkg/trim.py",),
            read_side=review.source_text, find_files=lambda w: review.files_with_all("new", w),
        )
        assert {"enclosing_definition", "old_definition", "enclosing_container", "direct_caller"} <= {
            str(m["context"]) for m, _ in trim_blocks
        }
    finally:
        if review.inputs.captured is not None:
            review.inputs.captured.close()


def test_symbol_window_fallback_and_cached_bounded_files_with_all(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    from daydream.context_fulfillment import fulfill_context_need  # noqa: PLC0415
    from daydream.review_stage_inputs import SourceResolver  # noqa: PLC0415

    long_const = "\n".join(f"PAD_{i} = '{'z' * 750}'" for i in range(10)) + "\nTARGET_CONST = 42\n"
    seed_feature_branch(
        tmp_path / "cache_ctx",
        base={"pkg/a.py": "x = 1\n", "pkg/long_const.py": long_const},
        feature={"pkg/a.py": "x = 2\n", "pkg/long_const.py": long_const},
    )
    review, _ = _review_from_repo(tmp_path / "cache_ctx", tmp_path / "cache_ctx_state")
    try:
        fulfilled = fulfill_context_need(
            review.root, (), ("TARGET_CONST",),
            read_side=review.source_text, find_files=lambda _w: ["pkg/long_const.py"],
            changed_files=("pkg/a.py",), token="tok",
        )
        assert fulfilled is not None
        assert "TARGET_CONST = 42" in fulfilled

        grep_calls: list[tuple[str, tuple[str, ...], float]] = []
        real_fwa = SourceResolver.require_files_with_all

        def spy_fwa(self: SourceResolver, side: str, words: Sequence[str], *, timeout: float = 60.0) -> list[str]:
            grep_calls.append((side, tuple(words), timeout))
            return real_fwa(self, side, words, timeout=timeout)

        monkeypatch.setattr(SourceResolver, "require_files_with_all", spy_fwa)
        assert review.files_with_all("new", ["TARGET_CONST"], timeout=0.0) == []
        assert grep_calls == []
        first = review.files_with_all("new", ["TARGET_CONST"], timeout=1.25)
        second = review.files_with_all("new", ["target_const"], timeout=1.25)
        assert first == second == ["pkg/long_const.py"]
        assert len(grep_calls) == 1
        assert grep_calls[0][2] == 1.25
    finally:
        if review.inputs.captured is not None:
            review.inputs.captured.close()


def test_fulfill_overloads_dedup_framing_budget_determinism_and_find_files_slot(tmp_path: Path) -> None:
    from daydream.context_fulfillment import FULFILL_TOTAL_MAX_BYTES, fulfill_context_need  # noqa: PLC0415

    overloaded = (
        "from typing import overload\n\n"
        "@overload\ndef parse_val(raw: str) -> str: ...\n\n"
        "@overload\ndef parse_val(raw: int) -> int: ...\n\n"
        "def parse_val(raw: str | int) -> str | int:\n    return raw\n"
    )
    files = {
        "pkg/overloads.py": overloaded,
        "pkg/ch_a.py": "from pkg.imp1 import helper_one\nfrom pkg.imp2 import helper_two\nX = SHARED_LIMIT + 1\n",
        "pkg/ch_b.py": "Y = SHARED_LIMIT + 2\n",
        "pkg/imp1.py": "def helper_one() -> int:\n    return SHARED_LIMIT\n",
        "pkg/imp2.py": "def helper_two() -> int:\n    return SHARED_LIMIT\n",
        "pkg/consts.py": "SHARED_LIMIT = 99\n",
        "pkg/big1.py": "\n".join(f"L1_{i} = '{'a' * 100}'" for i in range(60)) + "\n",
        "pkg/big2.py": "\n".join(f"L2_{i} = '{'b' * 100}'" for i in range(60)) + "\n",
        "pkg/big3.py": "\n".join(f"L3_{i} = '{'c' * 100}'" for i in range(60)) + "\n",
        "pkg/big4.py": "\n".join(f"L4_{i} = '{'d' * 100}'" for i in range(60)) + "\n",
        "pkg/big5.py": "\n".join(f"L5_{i} = '{'e' * 100}'" for i in range(60)) + "\n",
    }
    seed_feature_branch(
        tmp_path / "fulfill_r3", base=files,
        feature={**files, "pkg/ch_a.py": files["pkg/ch_a.py"] + "# changed\n"},
    )
    repo = tmp_path / "fulfill_r3"

    def reader(side: str, path: str) -> str | None:
        return files.get(path) if side == "new" else None

    # 1. Multiple same-name definitions (overload stubs + impl) in one file are ALL emitted by _scan_definitions.
    ov = fulfill_context_need(
        repo, (), ("parse_val",), read_side=reader, find_files=lambda _w: ["pkg/overloads.py"],
        changed_files=("pkg/ch_a.py",), token="tok",
    )
    assert ov is not None
    assert "return raw" in ov
    assert ov.count('"symbol":"parse_val"') == 3

    # 2. Requesting BOTH path and symbol already defined in that path does NOT emit a duplicate window block.
    both = fulfill_context_need(
        repo, ("pkg/overloads.py",), ("parse_val",), read_side=reader,
        find_files=lambda _w: ["pkg/overloads.py"], changed_files=("pkg/ch_a.py",), token="tok",
    )
    assert both is not None
    assert both.count("Fulfilled context block:") == 3

    # 3. Rendered turn-2 prompt strictly respects FULFILL_TOTAL_MAX_BYTES including header & token framing.
    framed = fulfill_context_need(
        repo, ("pkg/big1.py", "pkg/big2.py", "pkg/big3.py", "pkg/big4.py", "pkg/big5.py"), (),
        read_side=reader, find_files=lambda _w: [], changed_files=("pkg/ch_a.py",), token="t" * 48,
    )
    assert framed is not None
    assert len(framed.encode("utf-8")) <= FULFILL_TOTAL_MAX_BYTES

    # 4. Window fallback reserves capacity for find_files defining file even when 2 prioritized files reference symbol.
    win_a = fulfill_context_need(
        repo, (), ("SHARED_LIMIT",), read_side=reader,
        find_files=lambda _w: ["pkg/ch_a.py", "pkg/imp1.py", "pkg/consts.py"],
        changed_files=("pkg/ch_b.py", "pkg/ch_a.py"), token="tok",
    )
    win_b = fulfill_context_need(
        repo, (), ("SHARED_LIMIT",), read_side=reader,
        find_files=lambda _w: ["pkg/ch_a.py", "pkg/imp1.py", "pkg/consts.py"],
        changed_files=("pkg/ch_a.py", "pkg/ch_b.py"), token="tok",
    )
    assert win_a is not None
    assert "SHARED_LIMIT = 99" in win_a
    # 5. Deterministic regardless of changed_files input order.
    assert win_a == win_b


def test_diff_hunk_lines_lf_only_and_candidate_clears_stale_subsumed_by() -> None:
    from daydream.committed_review_model import (  # noqa: PLC0415
        AssignedRef,
        Claim,
        ClaimPayload,
        DuplicateVerdict,
        LineRange,
    )
    from daydream.diff_parser import diff_hunk_lines  # noqa: PLC0415
    from daydream.review_admission import ClaimProvenance  # noqa: PLC0415

    # Embedded Unicode line breaks (\f, \u2028) inside diff lines must not split lines or forge @@ headers.
    diff = (
        "diff --git a/a.py b/a.py\n--- a/a.py\n+++ b/a.py\n"
        "@@ -1,2 +1,2 @@\n"
        "-old_line = 'a\x0c@@ -99,1 +99,1 @@'\n"
        "+new_line = 'b\u2028+fake'\n"
        " keep = 1\n"
    )
    assert diff_hunk_lines(diff) == ([1], [(1, 1)], [])

    # Stale DuplicateVerdict from revision 1 must not populate subsumed_by on unresolved revision 2.
    ref = AssignedRef(
        source_id="s1", target_id="a.py", path="a.py", side="new",
        source_range=LineRange(start=1, end=1), basis="supplied_diff",
    )
    payload = ClaimPayload(
        claim="Bug.", trigger="Call.", consequence="Fail.", grounds="Seen.",
        file="a.py", line=1, severity="medium", evidence_refs=[ref],
    )
    dup_v = DuplicateVerdict(
        uid="c2", revision=1, duplicate_of="c1", grounds="same", attempt_id="a1", evidence_refs=[ref],
    )
    revised_claim = Claim(
        uid="c2", item_uid="item:c2", id=2, revision=2, title="T", payload=payload,
        attempt_id="a1", revised_by="a2", disposition="unresolved", verdicts=[dup_v],
    )
    dup_claim = Claim(
        uid="c2", item_uid="item:c2", id=2, revision=1, title="T", payload=payload,
        attempt_id="a1", revised_by="a1", disposition="duplicate", verdicts=[dup_v],
    )
    prov = ClaimProvenance()
    assert prov.candidate(revised_claim, survived=False)["subsumed_by"] == []
    assert prov.candidate(dup_claim, survived=False)["subsumed_by"] == ["c1"]


async def test_cancel_during_context_resolution_skips_turn2(tmp_path: Path) -> None:
    import threading  # noqa: PLC0415

    import anyio  # noqa: PLC0415

    # cancel() racing turn-1 context_resolver must NOT proceed to turn 2 or reopen an HTTP client.
    resolver_entered = threading.Event()
    resolver_release = threading.Event()
    http_calls = 0

    def handler(_req: httpx.Request) -> httpx.Response:
        nonlocal http_calls
        http_calls += 1
        return _chat_response({
            "targets": [], "claims": [],
            "need_more_context": {"reason": "need helper", "paths": ["pkg/h.py"], "symbols": []},
        })

    def slow_resolver(_need: object, _tok: str) -> str:
        resolver_entered.set()
        resolver_release.wait(timeout=5.0)
        return "fulfilled context"

    cfg = OneShotConfig(
        endpoint_url="https://api.example.com/v1", model=_MODEL, transport=httpx.MockTransport(handler),
    )
    backend = OneShotHttpBackend(cfg, context_resolver=slow_resolver)
    binding = HostToolBinding(accept=lambda v: v, deadline=clock.monotonic() + 30.0)

    async def _run() -> list[Any]:
        return [ev async for ev in backend.execute(
            tmp_path, AgentRequest("go", output=HostToolOutput(ONE_SHOT_SCHEMAS["discovery"], binding)),
        )]

    task = asyncio.create_task(_run())
    await anyio.to_thread.run_sync(resolver_entered.wait, 5.0)
    await backend.cancel()
    resolver_release.set()
    await task
    assert http_calls == 1


def test_direct_caller_skips_import_scales_beyond_four_targets_and_dedups_normalized_paths(tmp_path: Path) -> None:
    from daydream.context_fulfillment import fulfill_context_need  # noqa: PLC0415

    # Direct caller skips import line to select actual call site; >4 targets share 32 KiB without starving #5/#6.
    pad = "\n".join(f"    v_{i} = x + {i}  # {'k' * 75}" for i in range(60))
    base: dict[str, str | bytes] = {
        "pkg/calc.py": "def compute_tax(x: int) -> int:\n    return x\n",
        "pkg/use_tax.py": (
            "from pkg.calc import compute_tax\n" + "\n".join(f"X_{i} = {i}" for i in range(25))
            + "\ndef invoke_tax(v: int) -> int:\n    return compute_tax(v)\n"
        ),
        **{f"pkg/m{i}.py": f"def fn_{i}(x: int) -> int:\n{pad}\n    return x\n" for i in range(6)},
    }
    feature: dict[str, str | bytes] = {
        **base,
        "pkg/calc.py": "def compute_tax(x: int) -> int:\n    return x + 1\n",
        **{f"pkg/m{i}.py": f"def fn_{i}(x: int) -> int:\n{pad}\n    return x + 1\n" for i in range(6)},
    }
    seed_feature_branch(tmp_path / "scale6", base=base, feature=feature)
    review, _ = _review_from_repo(tmp_path / "scale6", tmp_path / "scale6_state")
    try:
        calc_blocks = supplied_target_context(
            review.root, [(review.targets["pkg/calc.py"], review.inputs.diffs["pkg/calc.py"])], ("pkg/calc.py",),
            read_side=review.source_text, find_files=lambda w: review.files_with_all("new", w),
        )
        caller_body = next(b for m, b in calc_blocks if m["context"] == "direct_caller")
        assert "def invoke_tax" in caller_body
        six_pairs = [(review.targets[f"pkg/m{i}.py"], review.inputs.diffs[f"pkg/m{i}.py"]) for i in range(6)]
        six_blocks = supplied_target_context(
            review.root, six_pairs, tuple(f"pkg/m{i}.py" for i in range(6)), read_side=review.source_text,
        )
        assert {str(m["target_id"]) for m, _ in six_blocks} == {f"pkg/m{i}.py" for i in range(6)}

        # 3. Duplicate normalized paths (pkg/calc.py and ./pkg/calc.py) do NOT re-emit the whole file.
        dedup = fulfill_context_need(
            review.root, ("pkg/calc.py", "./pkg/calc.py"), ("compute_tax",),
            read_side=review.source_text, find_files=lambda _w: [], changed_files=("pkg/calc.py",), token="tok",
        )
        assert dedup is not None
        assert dedup.count("Fulfilled context block:") == 1
        assert '"context":"requested_path"' not in dedup
    finally:
        if review.inputs.captured is not None:
            review.inputs.captured.close()


def test_metadata_budget_mixed_hunk_new_def_and_changed_constant_fallback(tmp_path: Path) -> None:
    from daydream.committed_review_prompts import instruction_json  # noqa: PLC0415
    from daydream.context_fulfillment import fulfill_context_need  # noqa: PLC0415
    from daydream.target_context import SUPPLIED_CONTEXT_MESSAGE_MAX_BYTES  # noqa: PLC0415

    # 1. Mixed hunk: deletion inside alpha() + addition in neighboring beta() yields new-side def for BOTH alpha and
    #    beta, while replacing a method header inside Box does not falsely pull in the whole class Box definition.
    base: dict[str, str | bytes] = {
        "pkg/mixed.py": (
            "def alpha() -> int:\n"
            '    """old docstring"""\n'
            "    return 1\n"
            "\n"
            "def beta() -> int:\n"
            "    return 2\n"
            "\n"
            "class Box:\n"
            "    def keep(self) -> int:\n"
            "        return 1\n"
            "\n"
            "    def edit(self) -> int:\n"
            "        return 2\n"
        ),
        "pkg/const_mod.py": (
            "from pkg.ref_a import use_a\nfrom pkg.ref_b import use_b\n\n"
            "CHANGED_LIMIT = 42\n\n"
            "def run() -> int:\n    return use_a() + use_b()\n"
        ),
        "pkg/ref_a.py": "from pkg.const_mod import CHANGED_LIMIT\ndef use_a() -> int:\n    return CHANGED_LIMIT\n",
        "pkg/ref_b.py": "from pkg.const_mod import CHANGED_LIMIT\ndef use_b() -> int:\n    return CHANGED_LIMIT + 1\n",
    }
    feature: dict[str, str | bytes] = {
        **base,
        "pkg/mixed.py": (
            "def alpha() -> int:\n"
            "    return 1\n"
            "\n"
            "def beta() -> int:\n"
            "    extra = 3\n"
            "    return 2 + extra\n"
            "\n"
            "class Box:\n"
            "    def keep(self) -> int:\n"
            "        return 1\n"
            "\n"
            "    def edit(self, scale: int = 1) -> int:\n"
            "        return 2 * scale\n"
        ),
        "pkg/const_mod.py": base["pkg/const_mod.py"] + "# touched\n",  # type: ignore[operator]
    }
    seed_feature_branch(tmp_path / "r5_ctx", base=base, feature=feature)
    review, _ = _review_from_repo(tmp_path / "r5_ctx", tmp_path / "r5_ctx_state")
    try:
        mixed_blocks = supplied_target_context(
            review.root, [(review.targets["pkg/mixed.py"], review.inputs.diffs["pkg/mixed.py"])], ("pkg/mixed.py",),
            read_side=review.source_text,
        )
        new_defs = [b for m, b in mixed_blocks if m["context"] == "enclosing_definition"]
        old_defs = [b for m, b in mixed_blocks if m["context"] == "old_definition"]
        assert any("def alpha(" in b for b in new_defs)
        assert any("def beta(" in b for b in new_defs)
        assert any("def alpha(" in b for b in old_defs)
        assert not any(b.startswith("class Box:") for b in new_defs)

        # 2. Metadata + body bytes strictly obey both per-target cap and 32 KiB message cap.
        big_targets = [
            (review.targets["pkg/mixed.py"].model_copy(update={"target_id": f"pkg/mixed.py#slot_{i}"}),
             review.inputs.diffs["pkg/mixed.py"])
            for i in range(40)
        ]
        capped = supplied_target_context(review.root, big_targets, ("pkg/mixed.py",), read_side=review.source_text)
        per_target = SUPPLIED_CONTEXT_MESSAGE_MAX_BYTES // len(big_targets)
        by_tid: dict[str, int] = {}
        for meta, body in capped:
            tid = str(meta["target_id"])
            by_tid[tid] = by_tid.get(tid, 0) + len(instruction_json(meta).encode()) + len(body.encode())
        assert sum(by_tid.values()) <= SUPPLIED_CONTEXT_MESSAGE_MAX_BYTES
        assert all(used <= per_target for used in by_tid.values())

        # 3. Fallback windows never let 2 direct-import files starve a changed-file module constant.
        fulfilled = fulfill_context_need(
            review.root, (), ("CHANGED_LIMIT",),
            read_side=review.source_text,
            find_files=lambda _w: ["pkg/const_mod.py", "pkg/ref_a.py", "pkg/ref_b.py"],
            changed_files=("pkg/const_mod.py",), token="tok",
        )
        assert fulfilled is not None
        assert "CHANGED_LIMIT = 42" in fulfilled
    finally:
        if review.inputs.captured is not None:
            review.inputs.captured.close()


def test_import_only_files_excluded_from_direct_callers_and_fallback_bucket_first_pass(tmp_path: Path) -> None:
    from daydream.context_fulfillment import fulfill_context_need  # noqa: PLC0415

    # Two import-only re-export files must NOT fill _CALLER_MAX_BLOCKS=2 and crowd out real_caller.py,
    # and an import-only first file in a fallback bucket must NOT block scanning the real defining file.
    core_base = (
        "from pkg.re_a import BUCKET_TOKEN\nfrom pkg.re_b import real_use\n\n"
        "def compute_fee(v: int) -> int:\n    return v\n"
    )
    base: dict[str, str | bytes] = {
        "pkg/core.py": core_base,
        "pkg/re_a.py": "from pkg.defs import BUCKET_TOKEN\nfrom pkg.core import compute_fee\n",
        "pkg/re_b.py": (
            "from pkg.core import compute_fee\nfrom pkg.defs import BUCKET_TOKEN\n\n"
            "def real_use(x: int) -> int:\n    return BUCKET_TOKEN + x\n"
        ),
        "pkg/defs.py": "BUCKET_TOKEN = 777\n",
        "pkg/real_caller.py": (
            "from pkg.core import compute_fee\n\n"
            "def checkout(v: int) -> int:\n    return compute_fee(v)\n"
        ),
    }
    feature: dict[str, str | bytes] = {
        **base,
        "pkg/core.py": core_base.replace("return v", "return v + 1"),
    }
    seed_feature_branch(tmp_path / "r6_imports", base=base, feature=feature)
    review, _ = _review_from_repo(tmp_path / "r6_imports", tmp_path / "r6_imports_state")
    try:
        blocks = supplied_target_context(
            review.root, [(review.targets["pkg/core.py"], review.inputs.diffs["pkg/core.py"])], ("pkg/core.py",),
            read_side=review.source_text,
            find_files=lambda _w: ["pkg/re_a.py", "pkg/re_b.py", "pkg/real_caller.py"],
        )
        caller_paths = [str(m["path"]) for m, _ in blocks if m["context"] == "direct_caller"]
        assert caller_paths == ["pkg/real_caller.py"]

        # Bucket direct_only = [pkg/re_a.py (import-only), pkg/re_b.py (uses BUCKET_TOKEN)];
        # allow_imports=False skips pkg/re_a.py so pkg/re_b.py wins the direct_only bucket slot.
        fulfilled = fulfill_context_need(
            review.root, (), ("BUCKET_TOKEN",),
            read_side=review.source_text,
            find_files=lambda _w: ["pkg/re_a.py", "pkg/re_b.py"],
            changed_files=("pkg/core.py",), token="tok",
        )
        assert fulfilled is not None
        assert "def real_use" in fulfilled
        assert "pkg/re_a.py" not in fulfilled
    finally:
        if review.inputs.captured is not None:
            review.inputs.captured.close()


def test_caller_dedup_retries_second_symbol_and_fallback_respects_file_cap(tmp_path: Path) -> None:
    from daydream import context_fulfillment  # noqa: PLC0415

    # 1. File importing first modified symbol without calling it must still be checked for the second symbol.
    mod_base = (
        "from pkg.helper import TRI_CONST\n\n"
        "def first_op(x: int) -> int:\n    return x\n\n"
        "def second_op(x: int) -> int:\n    return x + TRI_CONST\n"
    )
    base: dict[str, str | bytes] = {
        "pkg/mod.py": mod_base,
        "pkg/helper.py": "TRI_CONST = 11\n",
        "pkg/extra.py": "VAL = TRI_CONST + 1\n",
        "pkg/mixed_caller.py": (
            "from pkg.mod import first_op, second_op\n\n"
            "def invoke(v: int) -> int:\n    return second_op(v)\n"
        ),
    }
    feature: dict[str, str | bytes] = {
        **base,
        "pkg/mod.py": (
            mod_base.replace("return x\n", "return x + 1\n").replace("x + TRI_CONST\n", "x + TRI_CONST + 1\n")
        ),
    }
    seed_feature_branch(tmp_path / "r7_cap", base=base, feature=feature)
    review, _ = _review_from_repo(tmp_path / "r7_cap", tmp_path / "r7_cap_state")
    try:
        blocks = supplied_target_context(
            review.root, [(review.targets["pkg/mod.py"], review.inputs.diffs["pkg/mod.py"])], ("pkg/mod.py",),
            read_side=review.source_text,
            find_files=lambda _w: ["pkg/mixed_caller.py"],
        )
        callers = [(str(m["path"]), b) for m, b in blocks if m["context"] == "direct_caller"]
        assert len(callers) == 1
        assert callers[0][0] == "pkg/mixed_caller.py"
        assert "def invoke" in callers[0][1]

        # 2. Fallback window pass strictly honors _MAX_FILES_PER_SYMBOL=2 even when all 3 buckets match.
        capped = context_fulfillment.fulfill_context_need(
            review.root, (), ("TRI_CONST",),
            read_side=review.source_text,
            find_files=lambda _w: ["pkg/mod.py", "pkg/helper.py", "pkg/extra.py"],
            changed_files=("pkg/mod.py",), token="tok",
        )
        assert capped is not None
        assert capped.count("Fulfilled context block:") == 2
        assert "pkg/extra.py" in capped
    finally:
        if review.inputs.captured is not None:
            review.inputs.captured.close()


def test_old_side_removed_symbols_and_ast_verified_direct_callers(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    import time as time_mod  # noqa: PLC0415

    from daydream import target_context  # noqa: PLC0415
    from daydream.context_fulfillment import fulfill_context_need  # noqa: PLC0415

    # 1. Modified file removes legacy_helper() and OLD_FLAG on new side -> fulfillment resolves both from side="old".
    # 2. Non-code README, comment-only file, and same-named def must NOT be emitted as direct_caller.
    base: dict[str, str | bytes] = {
        "pkg/mod.py": (
            "OLD_FLAG = 99\n\n"
            "def legacy_helper(v: int) -> int:\n    return v * OLD_FLAG\n\n"
            "def active_op(v: int) -> int:\n    return v\n"
        ),
        "README.md": "See active_op(1) in documentation.\n",
        "pkg/comment_only.py": "# active_op(1)\nNOTE = 'active_op(2)'\n",
        "pkg/shadow_def.py": "def active_op(v: int) -> int:\n    return v\n",
        "pkg/real_call.py": "from pkg.mod import active_op\n\ndef entry(v: int) -> int:\n    return active_op(v)\n",
    }
    feature: dict[str, str | bytes] = {
        **base,
        "pkg/mod.py": "def active_op(v: int) -> int:\n    return v + 1\n",
    }
    seed_feature_branch(tmp_path / "r8_old_and_caller", base=base, feature=feature)
    review, _ = _review_from_repo(tmp_path / "r8_old_and_caller", tmp_path / "r8_old_and_caller_state")
    try:
        old_fn = fulfill_context_need(
            review.root, (), ("legacy_helper",),
            read_side=review.source_text, find_files=lambda _w: [],
            changed_files=("pkg/mod.py",), token="tok",
        )
        assert old_fn is not None
        assert '"side":"old"' in old_fn
        assert "def legacy_helper" in old_fn

        old_const = fulfill_context_need(
            review.root, (), ("OLD_FLAG",),
            read_side=review.source_text, find_files=lambda _w: [],
            changed_files=("pkg/mod.py",), token="tok",
        )
        assert old_const is not None
        assert '"side":"old"' in old_const
        assert "OLD_FLAG = 99" in old_const

        blocks = supplied_target_context(
            review.root, [(review.targets["pkg/mod.py"], review.inputs.diffs["pkg/mod.py"])], ("pkg/mod.py",),
            read_side=review.source_text,
            find_files=lambda _w: ["README.md", "pkg/comment_only.py", "pkg/shadow_def.py", "pkg/real_call.py"],
        )
        caller_paths = [str(m["path"]) for m, _ in blocks if m["context"] == "direct_caller"]
        assert caller_paths == ["pkg/real_call.py"]

        # 3. Caller scan checks deadline lazily per match instead of eagerly confining all search hits.
        confined_calls: list[str] = []
        orig_safe = target_context.safe_frozen_path
        ticks = iter([0.0, 0.0, 10.0, 10.0])

        def _counting_safe(repo_p: Path, raw_p: str) -> str | None:
            confined_calls.append(raw_p)
            return orig_safe(repo_p, raw_p)

        monkeypatch.setattr(target_context, "safe_frozen_path", _counting_safe)
        monkeypatch.setattr(time_mod, "monotonic", lambda: next(ticks, 10.0))
        list(target_context._caller_candidates(  # noqa: SLF001
            review.root, "pkg/mod.py", ("active_op",),
            lambda _w: ["pkg/real_call.py", "pkg/comment_only.py", "pkg/shadow_def.py"],
            deadline=1.0,
        ))
        assert confined_calls == ["pkg/real_call.py"]
    finally:
        if review.inputs.captured is not None:
            review.inputs.captured.close()


def test_rename_old_symbol_same_name_owner_matching_test_method_and_old_imports(tmp_path: Path) -> None:
    from daydream.backends.openai_compat import ContextNeed  # noqa: PLC0415
    from daydream.review_oneshot import build_context_resolver  # noqa: PLC0415

    # 1. File with two classes defining render() edits ONLY Alpha.render and drops `import decimal`.
    # 2. Matching test file wraps test_alpha_render inside a large class (>3 KiB of earlier setup/methods).
    # 3. Renamed file pkg/legacy_mod.py -> pkg/renamed_mod.py removes dropped_in_rename() and DROPPED_CONST.
    big_setup = "\n".join(f"        self.slot_{i} = '{'z' * 75}'" for i in range(45))
    base: dict[str, str | bytes] = {
        "pkg/render.py": (
            "import decimal\nimport math\n\n"
            "class Alpha:\n"
            "    def render(self, x: int) -> int:\n"
            "        return int(decimal.Decimal(x))\n\n"
            "class Beta:\n"
            "    def render(self, x: int) -> int:\n"
            "        return math.floor(x)\n"
        ),
        "tests/test_render.py": (
            "from pkg.render import Alpha\n\n"
            "class TestRender:\n"
            f"    def setUp(self) -> None:\n{big_setup}\n\n"
            "    def test_alpha_render(self) -> None:\n"
            "        assert Alpha().render(5) == 6\n"
        ),
        "pkg/legacy_mod.py": (
            "DROPPED_CONST = 12\n\n"
            "def dropped_in_rename(v: int) -> int:\n    return v + DROPPED_CONST\n\n"
            "def kept_fn(v: int) -> int:\n    return v\n"
        ),
    }
    feature: dict[str, str | bytes] = {
        "pkg/render.py": (
            "import math\n\n"
            "class Alpha:\n"
            "    def render(self, x: int) -> int:\n"
            "        bonus = 1\n"
            "        return x + bonus\n\n"
            "class Beta:\n"
            "    def render(self, x: int) -> int:\n"
            "        return math.floor(x)\n"
        ),
        "tests/test_render.py": base["tests/test_render.py"],
        "pkg/renamed_mod.py": "def kept_fn(v: int) -> int:\n    return v + 1\n",
    }
    repo = tmp_path / "r10_ctx"
    seed_feature_branch(repo, base=base, feature=feature)
    git(repo, "rm", "pkg/legacy_mod.py")
    commit(repo, "remove pre-rename file")
    review, _ = _review_from_repo(repo, tmp_path / "r10_state")
    try:
        blocks = supplied_target_context(
            review.root, [(review.targets["pkg/render.py"], review.inputs.diffs["pkg/render.py"])],
            ("pkg/render.py", "pkg/renamed_mod.py"), read_side=review.source_text,
        )
        old_defs = [b for m, b in blocks if m["context"] == "old_definition"]
        assert len(old_defs) == 1
        assert "decimal.Decimal" in old_defs[0]
        assert "math.floor" not in old_defs[0]
        old_imports = [b for m, b in blocks if m["context"] == "imports" and m.get("side") == "old"]
        assert any("import decimal" in b for b in old_imports)
        test_snip = next(b for m, b in blocks if m["context"] == "matching_test_snippet")
        assert "def test_alpha_render" in test_snip
        assert "self.slot_0" not in test_snip

        resolver = build_context_resolver(review)
        resolved = resolver(
            ContextNeed(reason="need removed defs", paths=[], symbols=["dropped_in_rename", "DROPPED_CONST"]), "tok",
        )
        assert resolved is not None
        assert "pkg/legacy_mod.py" in resolved
        assert "def dropped_in_rename" in resolved
        assert "DROPPED_CONST = 12" in resolved
    finally:
        if review.inputs.captured is not None:
            review.inputs.captured.close()


def test_large_and_unindexed_import_only_files_do_not_crowd_out_real_symbol_windows(tmp_path: Path) -> None:
    """Files > 256 KiB or with unindexed suffixes still skip import statements on the non-import fallback pass."""
    padding = "# " + ("p" * 98) + "\n"
    big_pad = padding * 2800  # > 256 KiB (_MAX_INDEX_BLOB_BYTES)
    files: dict[str, str] = {
        "big_imp_a.py": "from defs import RARE_MARKER\n" + big_pad,
        "big_imp_b.py": "from defs import (\n    RARE_MARKER,\n)\n" + big_pad,
        "imp_c.rb": 'require "RARE_MARKER"\n',
        "real_use.py": "VAL = RARE_MARKER + 1\n",
        "big_both.py": "from defs import OTHER_MARKER\n" + big_pad + "RESULT = OTHER_MARKER * 2\n",
        "big_only_imp.py": "from defs import ONLY_IMPORTED_BIG\n" + big_pad,
        "big_unclosed.py": "from defs import (\n" + big_pad + "RESULT = UNCLOSED_MARKER + 1\n",
    }

    def read_side(side: str, path: str) -> str | None:
        return files.get(path) if side == "new" else None

    def find_files(needles: Sequence[str]) -> list[str]:
        needle = needles[0]
        return [p for p, body in files.items() if needle in body]

    resolved = fulfill_context_need(
        tmp_path, [], ["RARE_MARKER", "OTHER_MARKER", "ONLY_IMPORTED_BIG", "UNCLOSED_MARKER"],
        read_side=read_side, find_files=find_files, changed_files=[], token="tok",
    )
    assert resolved is not None
    # Large and unindexed import-only files must NOT consume the 2-file budget ahead of real_use.py.
    assert "real_use.py" in resolved
    assert "VAL = RARE_MARKER + 1" in resolved
    assert "big_imp_a.py" not in resolved
    assert "big_imp_b.py" not in resolved
    assert "imp_c.rb" not in resolved
    # Large file with both import and usage must return the usage window, not line 1.
    assert "big_both.py" in resolved
    assert "RESULT = OTHER_MARKER * 2" in resolved
    assert "from defs import OTHER_MARKER" not in resolved
    # Large file with ONLY an import still resolves on the allow_imports=True fallback pass.
    assert "big_only_imp.py" in resolved
    assert "from defs import ONLY_IMPORTED_BIG" in resolved
    # Malformed unclosed import does not mask subsequent usage lines.
    assert "big_unclosed.py" in resolved
    assert "RESULT = UNCLOSED_MARKER + 1" in resolved


def test_match_old_overloads_and_removed_constant_prefers_old_over_new_import_or_comment(tmp_path: Path) -> None:
    """Overloads match unseen old spans, and removed constants resolve side='old' ahead of new imports/comments."""
    from daydream.tree_sitter_index import Definition, match_old_definitions  # noqa: PLC0415

    # Two overloads in the same class where the second target is closer to the first old span than to the second.
    old_defs = [Definition("Parser", 1, 12), Definition("parse", 2, 4), Definition("parse", 10, 12)]
    new_all = [Definition("Parser", 1, 12), Definition("parse", 2, 4), Definition("parse", 5, 7)]
    matched = match_old_definitions(old_defs, new_all, [new_all[1], new_all[2]], set())
    assert [(d.name, d.line, d.end_line) for d in matched] == [("parse", 2, 4), ("parse", 10, 12)]

    # Removed module constants OLD_FLAG, OLD_BIG_FLAG, OLD_STR_FLAG, OLD_IF_FLAG are mentioned only in
    # new-side imports, comments, directive-like comments, or string literals.
    padding = "# " + ("p" * 98) + "\n"
    big_pad = padding * 2800
    old_blobs = {
        "pkg/mod.py": "OLD_FLAG = True\nOLD_BIG_FLAG = 42\n",
        "pkg/extra.py": "OLD_STR_FLAG = 7\nOLD_IF_FLAG = 9\n",
    }
    new_blobs = {
        "pkg/mod.py": '# OLD_FLAG was removed here\nx = 1  # replaced OLD_FLAG\nmsg = "OLD_STR_FLAG removed"\n',
        "pkg/extra.py": '"""OLD_STR_FLAG docstring"""\n',
        "consumer.py": "from pkg.mod import OLD_FLAG\n",
        "big_comment.ts": "/* OLD_BIG_FLAG removed */\n" + big_pad.replace("# ", "// ") + "// OLD_BIG_FLAG\n",
        "big_py_if.py": '# if OLD_IF_FLAG\n# else OLD_IF_FLAG\nmsg = "OLD_IF_FLAG"\n' + big_pad,
        "live_code.py": 'VAL = ACTIVE_FLAG  # comment\nLABEL = "/* keep" + STR_FLAG\nFMT = f"v={FSTR_FLAG}"\n',
        "defs.h": "#define C_DEF_FLAG 1\n// C_DEF_FLAG comment\n",
    }

    def read_side(side: str, path: str) -> str | None:
        return (old_blobs if side == "old" else new_blobs).get(path)

    def find_files(needles: Sequence[str]) -> list[str]:
        needle = needles[0]
        return [p for p, body in new_blobs.items() if needle in body]

    resolved = fulfill_context_need(
        tmp_path, [],
        ["OLD_FLAG", "OLD_BIG_FLAG", "OLD_STR_FLAG", "OLD_IF_FLAG", "ACTIVE_FLAG", "STR_FLAG", "FSTR_FLAG",
         "C_DEF_FLAG"],
        read_side=read_side, find_files=find_files, changed_files=["pkg/mod.py", "pkg/extra.py"], token="tok",
    )
    assert resolved is not None
    # All removed constants must resolve from side="old" instead of new-side import/comment/string mentions.
    assert '"side":"old"' in resolved
    assert "OLD_FLAG = True" in resolved
    assert "OLD_BIG_FLAG = 42" in resolved
    assert "OLD_STR_FLAG = 7" in resolved
    assert "OLD_IF_FLAG = 9" in resolved
    assert "from pkg.mod import OLD_FLAG" not in resolved
    assert "# OLD_FLAG was removed here" not in resolved
    assert "/* OLD_BIG_FLAG removed */" not in resolved
    assert "# if OLD_IF_FLAG" not in resolved
    assert 'msg = "OLD_STR_FLAG removed"' not in resolved
    # Real new-side code lines (inline comment, '/*' in string, f-string interpolation, C #define) resolve on new.
    assert "VAL = ACTIVE_FLAG" in resolved
    assert 'LABEL = "/* keep" + STR_FLAG' in resolved
    assert 'FMT = f"v={FSTR_FLAG}"' in resolved
    assert "#define C_DEF_FLAG 1" in resolved


def test_source_resolver_files_with_all_returns_empty_on_git_timeout(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """``SourceResolver.files_with_all`` returns ``[]`` on timeout and ``Review.files_with_all`` does not cache it."""
    from daydream.git.models import GitTimeoutError  # noqa: PLC0415
    from daydream.review_stage_inputs import SourceResolver  # noqa: PLC0415

    repo = tmp_path / "timeout_repo"
    seed_feature_branch(repo, base={"a.py": "alpha = 1\n"}, feature={"a.py": "alpha = 2\n"})
    review, _ = _review_from_repo(repo, tmp_path / "timeout_state")
    try:
        assert review.inputs.captured is not None
        git_cls = type(review.inputs.captured.git)
        real_run = git_cls.run
        resolver = SourceResolver(review.subject, repo, {}, captured=review.inputs.captured)
        calls = 0

        def _timeout_once(self: object, *args: object, **kwargs: object) -> object:
            nonlocal calls
            calls += 1
            if calls in {1, 2}:
                raise GitTimeoutError("grep timed out")
            return real_run(self, *args, **kwargs)  # type: ignore[arg-type]

        monkeypatch.setattr(git_cls, "run", _timeout_once)
        assert resolver.files_with_all("new", ["alpha"], timeout=0.05) == []
        # Timed-out Review.files_with_all returns [] without caching so the next call retries and succeeds.
        assert review.files_with_all("new", ["alpha"], timeout=0.05) == []
        assert review.files_with_all("new", ["alpha"], timeout=5.0) == ["a.py"]
        assert calls == 3
        # Subsequent lookup hits the cached completed result without invoking git grep again.
        assert review.files_with_all("new", ["alpha"], timeout=5.0) == ["a.py"]
        assert calls == 3
    finally:
        if review.inputs.captured is not None:
            review.inputs.captured.close()


def test_fulfill_large_multiline_strings_floor_division_and_strict_block_cap(tmp_path: Path) -> None:
    """Large-file scanning skips multiline strings, keeps Python ``//`` code, and enforces 6 KiB total block cap."""
    from daydream.context_fulfillment import FULFILL_BLOCK_MAX_BYTES  # noqa: PLC0415

    pad = ("# " + ("p" * 98) + "\n") * 2800
    old_blobs = {"pkg/mod.py": "DOC_FLAG = 1\nTPL_FLAG = 2\n"}
    new_blobs = {
        "pkg/mod.py": "pass\n",
        "big_py.py": (
            '"""Module docstring\n'
            "DOC_FLAG mentioned inside multiline docstring\n"
            '"""\n'
            + pad
            + "QUOT = total // DIV_FLAG\n"
        ),
        "big_ts.ts": (
            "const note = `multiline template\n"
            "TPL_FLAG inside template\n"
            "`;\n"
            + pad.replace("# ", "// ")
            + "const LIVE_TS = 1;\n"
        ),
        "very/long/nested/path/for/block_cap_check.py": "".join(
            f"LINE_{i:04d} = " + ("x" * 90) + "\n" for i in range(120)
        ),
    }

    def read_side(side: str, path: str) -> str | None:
        return (old_blobs if side == "old" else new_blobs).get(path)

    def find_files(needles: Sequence[str]) -> list[str]:
        needle = needles[0]
        return [p for p, body in new_blobs.items() if needle in body]

    token = "t" * 32
    resolved = fulfill_context_need(
        tmp_path, ["very/long/nested/path/for/block_cap_check.py"], ["DOC_FLAG", "TPL_FLAG", "DIV_FLAG"],
        read_side=read_side, find_files=find_files, changed_files=["pkg/mod.py"], token=token,
    )
    assert resolved is not None
    # Multiline docstring & template mentions must NOT preempt side="old" definitions.
    assert "DOC_FLAG = 1" in resolved
    assert "TPL_FLAG = 2" in resolved
    assert "DOC_FLAG mentioned inside multiline docstring" not in resolved
    assert "TPL_FLAG inside template" not in resolved
    # Python floor division ``//`` must NOT be stripped as a comment.
    assert "QUOT = total // DIV_FLAG" in resolved
    # Every emitted block chunk (framing + metadata + body) must strictly stay <= FULFILL_BLOCK_MAX_BYTES.
    marker = f"\n{token} Fulfilled context block:\n"
    parts = resolved.split(marker)[1:]
    assert len(parts) >= 2
    for part in parts:
        chunk = marker + part
        assert len(chunk.encode("utf-8")) <= FULFILL_BLOCK_MAX_BYTES
