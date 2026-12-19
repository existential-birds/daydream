"""Shared System 1 payloads and one-shot HTTP fixtures for review tests."""
from __future__ import annotations

import json
from typing import TYPE_CHECKING, Any

import httpx

from daydream import system1 as s1
from daydream.backends.openai_compat import OneShotConfig
from daydream.config import DEFAULT_SYSTEM1_MODEL

if TYPE_CHECKING:
    from collections.abc import Callable, Coroutine, Mapping
    from pathlib import Path

    import pytest
type Handler = Callable[[httpx.Request], httpx.Response] | Callable[[httpx.Request], Coroutine[None, None, \
 httpx.Response]]
_CLIENT = s1.System1Client
GUARD_OK = {'prompt_injection_attempt': {'type': 'noul', 'noul': 0.01}}
MODEL, KEY, URL = "deepseek/deepseek-v4.1-flash-1214", "sk-test-secret-123456", "https://api.example.com/v1"
def noul(prob: float) -> dict[str, Any]: return {'type': 'noul', 'noul': prob}
def choice(value: str) -> dict[str, Any]: return {'type': 'choice', 'choice': value}
def score(value: float) -> dict[str, Any]: return {'type': 'score', 'score': value}
def s1_response(answers: dict[str, Any], *, tokens: int = 50, output_tokens: int = 0, cached_tokens: int | None = None,
                cost: float | None = None, model: str = DEFAULT_SYSTEM1_MODEL) -> httpx.Response:
    usage = {'input_tokens': tokens, 'output_tokens': output_tokens, **(
        {'input_tokens_details': {'cached_tokens': cached_tokens}} if cached_tokens else {}),
        **({'cost': cost} if cost is not None else {})}
    return httpx.Response(200, json={'model': model, 'answers': answers, 'usage': usage})
def s1_503(_req: httpx.Request | None = None) -> httpx.Response:
    return httpx.Response(503, json={'error': {'message': 'down'}})
def s1_client(handler: Handler, **client: object) -> s1.System1Client:
    config = s1.System1Config(client=s1.ClientConfig.model_validate({'enabled': True, 'api_key': 'k', **client}))
    return _CLIENT(config, transport=httpx.MockTransport(handler))
def patch_s1(monkeypatch: pytest.MonkeyPatch, handler: Handler, target: str = 'daydream.system1.System1Client') -> None:
    monkeypatch.setattr(target, lambda cfg: _CLIENT(cfg, transport=httpx.MockTransport(handler)))
def target_ans(*, non_behavioral: float, cross_file: float, tier: str, risk: float | None,
               injection: float = 0.01) -> dict[str, Any]:
    return {'non_behavioral': noul(non_behavioral), 'cross_file_contract': noul(cross_file), 'risk_tier': choice(tier),
            'defect_risk': {'type': 'refusal'} if risk is None else score(risk), 'prompt_injection_attempt':
            noul(injection)}
def claim_ans(*, invalid: float, search: float, severity: str, injection: float = 0.01) -> dict[str, Any]:
    return {'obviously_invalid': noul(invalid), 'needs_repo_search': noul(search), 'severity': choice(severity),
            'prompt_injection_attempt': noul(injection)}
def claim_record(uid: str, file: str, line: int, severity: str, title: str, **fields: str) -> dict[str, Any]:
    payload = {'claim': 'Bug.', 'trigger': 'Call.', 'consequence': 'Fail.', 'grounds': 'Diff.', **fields}
    return {'uid': uid, 'revision': 1, 'title': title, 'payload': {'file': file, 'line': line, 'severity': severity,
            **payload}}
def s1_request(request: httpx.Request) -> tuple[set[str], dict[str, Any]]:
    body = json.loads(request.content.decode('utf-8'))
    return (set(body['questions']), body['state'])
def write_files(root: Path, files: dict[str, str]) -> None:
    for rel, text in files.items():
        (root / rel).parent.mkdir(parents=True, exist_ok=True)
        (root / rel).write_text(text, encoding='utf-8')
def chat_response(content: Mapping[str, object] | str, *, usage: dict[str, object] | None = None,
                  model: str = MODEL, headers: dict[str, str] | None = None,
                  extra: dict[str, object] | None = None) -> httpx.Response:
    text = content if isinstance(content, str) else json.dumps(content)
    body: dict[str, object] = {"id": "chatcmpl-oneshot-1", "model": model, "choices": [{"index": 0, "message": {
        "role": "assistant", "content": text}, "finish_reason": "stop"}], **({} if usage is None else {"usage": usage}),
        **({} if extra is None else extra)}
    try:
        return httpx.Response(200, json=body, headers=headers)
    except ValueError:
        return httpx.Response(200, content=json.dumps(body, allow_nan=True), headers=headers)
def one_shot_config(transport: httpx.AsyncBaseTransport, *, endpoint_url: str = URL, api_key: str | None = KEY,
                    headers: dict[str, str] | None = None, provider: str = "deepseek",
                    model: str = MODEL) -> OneShotConfig:
    return OneShotConfig(endpoint_url=endpoint_url, model=model, provider=provider, api_key=api_key,
                         headers=headers or {}, transport=transport)
def mock_one_shot(handler: Callable[[httpx.Request], httpx.Response], *, endpoint_url: str = URL,
                  api_key: str | None = KEY, headers: dict[str, str] | None = None) -> OneShotConfig:
    return one_shot_config(httpx.MockTransport(handler), endpoint_url=endpoint_url, api_key=api_key, headers=headers)
def fast_one_shot(handler: Callable[[httpx.Request], httpx.Response], *, challenge: bool = True) -> OneShotConfig:
    return OneShotConfig(endpoint_url="https://api.example.test/v1", model="fast-model", provider="test-provider",
                         api_key=None, transport=httpx.MockTransport(handler), challenge=challenge)
