import base64
import json
from typing import Any

import httpx
import pytest

from scriptmark.llm.anthropic import AnthropicProvider
from scriptmark.llm.base import ImagePart, LLMRequest, ProviderError, RetryableProviderError, TextPart

SCHEMA = {"type": "object", "properties": {"answer": {"type": "string"}}}
OK = {
    "content": [{"type": "text", "text": 'Here: {"answer": "x"}'}],
    "usage": {"input_tokens": 20, "output_tokens": 7},
}


def request() -> LLMRequest:
    return LLMRequest(
        system="Grade.",
        parts=(TextPart("hi"), ImagePart(b"png", "image/png")),
        schema_name="out",
        json_schema=SCHEMA,
        max_tokens=500,
        temperature=0.2,
    )


def make(handler: Any, sleeps: list[float] | None = None, **kw: Any) -> AnthropicProvider:
    p = AnthropicProvider(
        api_key="ak-secret",
        model="claude-haiku-5-5",
        client=httpx.Client(transport=httpx.MockTransport(handler)),
        **kw,
    )
    p._sleep = (sleeps if sleeps is not None else []).append  # type: ignore[method-assign]
    return p


def test_payload_and_usage() -> None:
    seen: list[httpx.Request] = []

    def handler(req: httpx.Request) -> httpx.Response:
        seen.append(req)
        return httpx.Response(200, json=OK)

    resp = make(handler).complete_json(request())
    r = seen[0]
    assert str(r.url) == "https://api.anthropic.com/v1/messages"
    assert r.headers["x-api-key"] == "ak-secret"
    assert r.headers["anthropic-version"] == "2023-06-01"
    body = json.loads(r.content)
    assert body["model"] == "claude-haiku-5-5"
    assert body["max_tokens"] == 500
    assert body["temperature"] == 0.2
    assert "Grade." in body["system"]
    assert "single JSON object" in body["system"]
    content = body["messages"][0]["content"]
    assert content[0] == {"type": "text", "text": "hi"}
    assert content[1] == {
        "type": "image",
        "source": {"type": "base64", "media_type": "image/png", "data": base64.b64encode(b"png").decode()},
    }
    assert resp.data == {"answer": "x"}
    assert resp.usage.input_tokens == 20
    assert resp.usage.output_tokens == 7
    assert resp.usage.calls == 1


def test_529_retried_then_ok() -> None:
    calls = {"n": 0}

    def handler(req: httpx.Request) -> httpx.Response:
        calls["n"] += 1
        return httpx.Response(529, text="overloaded") if calls["n"] == 1 else httpx.Response(200, json=OK)

    sleeps: list[float] = []
    assert make(handler, sleeps).complete_json(request()).data == {"answer": "x"}
    assert len(sleeps) == 1


def test_exhausted_and_auth() -> None:
    with pytest.raises(RetryableProviderError):
        make(lambda r: httpx.Response(529)).complete_json(request())
    with pytest.raises(ProviderError, match="API key"):
        make(lambda r: httpx.Response(401)).complete_json(request())


def test_max_tokens_stop_reason_is_format_error() -> None:
    from scriptmark.llm.base import ResponseFormatError

    body = {"content": [{"type": "text", "text": '{"answer": "x'}], "stop_reason": "max_tokens"}
    with pytest.raises(ResponseFormatError, match="cut off"):
        make(lambda r: httpx.Response(200, json=body)).complete_json(request())


def test_invalid_api_key_rejected() -> None:
    with pytest.raises(ProviderError) as ei:
        AnthropicProvider(api_key="ak-secret\u201c", model="m")
    assert "secret" not in str(ei.value)


def test_local_protocol_error_not_retried() -> None:
    def handler(req: httpx.Request) -> httpx.Response:
        raise httpx.LocalProtocolError("bad header")

    with pytest.raises(ProviderError) as ei:
        make(handler).complete_json(request())
    assert not isinstance(ei.value, RetryableProviderError)
