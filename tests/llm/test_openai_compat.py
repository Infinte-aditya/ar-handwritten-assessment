import base64
import json
from typing import Any

import httpx
import pytest

from scriptmark.llm.base import ImagePart, LLMRequest, ProviderError, RetryableProviderError, TextPart
from scriptmark.llm.openai_compat import OpenAICompatProvider

SCHEMA = {"type": "object", "properties": {"answer": {"type": "string"}}, "required": ["answer"]}
OK_BODY = {
    "choices": [{"message": {"content": '```json\n{"answer": "42"}\n```'}}],
    "usage": {"prompt_tokens": 11, "completion_tokens": 5},
}


def request() -> LLMRequest:
    return LLMRequest(
        system="You are a grader.",
        parts=(TextPart("Read this"), ImagePart(b"\xff\xd8abc", "image/jpeg")),
        schema_name="out",
        json_schema=SCHEMA,
    )


def make(handler: Any, sleeps: list[float] | None = None, **kw: Any) -> OpenAICompatProvider:
    client = httpx.Client(transport=httpx.MockTransport(handler))
    p = OpenAICompatProvider(api_key="sk-secret", model="m1", base_url="https://x.test/v1/", client=client, **kw)
    p._sleep = (sleeps if sleeps is not None else []).append  # type: ignore[method-assign]
    return p


def test_payload_shape_and_parse() -> None:
    seen: list[httpx.Request] = []

    def handler(req: httpx.Request) -> httpx.Response:
        seen.append(req)
        return httpx.Response(200, json=OK_BODY)

    resp = make(handler).complete_json(request())
    r = seen[0]
    assert str(r.url) == "https://x.test/v1/chat/completions"
    assert r.headers["authorization"] == "Bearer sk-secret"
    body = json.loads(r.content)
    assert body["model"] == "m1"
    assert body["response_format"] == {"type": "json_object"}
    assert body["max_tokens"] == 2000
    system = body["messages"][0]
    assert system["role"] == "system"
    assert "You are a grader." in system["content"]
    assert '"answer"' in system["content"]
    assert "Respond with a single JSON object only." in system["content"]
    content = body["messages"][1]["content"]
    assert content[0] == {"type": "text", "text": "Read this"}
    assert content[1]["image_url"]["url"] == "data:image/jpeg;base64," + base64.b64encode(b"\xff\xd8abc").decode()
    assert resp.data == {"answer": "42"}
    assert resp.usage.input_tokens == 11
    assert resp.usage.output_tokens == 5
    assert resp.usage.calls == 1
    assert resp.model == "m1"
    assert resp.cached is False


def test_schema_mode_and_none_mode() -> None:
    bodies: list[dict[str, Any]] = []

    def handler(req: httpx.Request) -> httpx.Response:
        bodies.append(json.loads(req.content))
        return httpx.Response(200, json=OK_BODY)

    make(handler, json_mode="schema").complete_json(request())
    make(handler, json_mode="none").complete_json(request())
    assert bodies[0]["response_format"] == {
        "type": "json_schema",
        "json_schema": {"name": "out", "schema": SCHEMA, "strict": False},
    }
    assert "response_format" not in bodies[1]


def test_extra_headers() -> None:
    seen: list[httpx.Request] = []

    def handler(req: httpx.Request) -> httpx.Response:
        seen.append(req)
        return httpx.Response(200, json=OK_BODY)

    make(handler, extra_headers={"X-Title": "scriptmark"}).complete_json(request())
    assert seen[0].headers["x-title"] == "scriptmark"


def test_retry_after_honoured() -> None:
    calls = {"n": 0}

    def handler(req: httpx.Request) -> httpx.Response:
        calls["n"] += 1
        if calls["n"] == 1:
            return httpx.Response(429, headers={"Retry-After": "7"}, text="slow down")
        return httpx.Response(200, json=OK_BODY)

    sleeps: list[float] = []
    assert make(handler, sleeps).complete_json(request()).data == {"answer": "42"}
    assert len(sleeps) == 1
    assert 7 <= sleeps[0] <= 20


def test_retry_after_capped() -> None:
    calls = {"n": 0}

    def handler(req: httpx.Request) -> httpx.Response:
        calls["n"] += 1
        if calls["n"] == 1:
            return httpx.Response(429, headers={"Retry-After": "999"})
        return httpx.Response(200, json=OK_BODY)

    sleeps: list[float] = []
    make(handler, sleeps).complete_json(request())
    assert sleeps == [20]


def test_503_exhausts_retries() -> None:
    calls = {"n": 0}

    def handler(req: httpx.Request) -> httpx.Response:
        calls["n"] += 1
        return httpx.Response(503, text="down")

    sleeps: list[float] = []
    with pytest.raises(RetryableProviderError):
        make(handler, sleeps, max_retries=3).complete_json(request())
    assert calls["n"] == 3
    assert len(sleeps) == 2
    assert sleeps[1] > sleeps[0]


def test_auth_failure_not_retried() -> None:
    calls = {"n": 0}

    def handler(req: httpx.Request) -> httpx.Response:
        calls["n"] += 1
        return httpx.Response(401, text="nope")

    with pytest.raises(ProviderError, match="API key") as exc:
        make(handler).complete_json(request())
    assert not isinstance(exc.value, RetryableProviderError)
    assert calls["n"] == 1
    assert "sk-secret" not in str(exc.value)


def test_400_response_format_falls_back_once() -> None:
    bodies: list[dict[str, Any]] = []

    def handler(req: httpx.Request) -> httpx.Response:
        body = json.loads(req.content)
        bodies.append(body)
        if "response_format" in body:
            return httpx.Response(400, json={"error": {"message": "response_format is not supported"}})
        return httpx.Response(200, json=OK_BODY)

    assert make(handler).complete_json(request()).data == {"answer": "42"}
    assert len(bodies) == 2
    assert "response_format" not in bodies[1]


def test_other_400_is_error() -> None:
    def handler(req: httpx.Request) -> httpx.Response:
        return httpx.Response(400, text="bad image")

    with pytest.raises(ProviderError, match="400"):
        make(handler).complete_json(request())


def test_timeout_is_retried() -> None:
    calls = {"n": 0}

    def handler(req: httpx.Request) -> httpx.Response:
        calls["n"] += 1
        if calls["n"] == 1:
            raise httpx.ReadTimeout("slow", request=req)
        return httpx.Response(200, json=OK_BODY)

    sleeps: list[float] = []
    assert make(handler, sleeps).complete_json(request()).data == {"answer": "42"}
    assert len(sleeps) == 1


def test_connection_error_exhausts() -> None:
    def handler(req: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("refused", request=req)

    with pytest.raises(RetryableProviderError):
        make(handler, max_retries=2).complete_json(request())


def test_malformed_body_is_format_error() -> None:
    from scriptmark.llm.base import ResponseFormatError

    def handler(req: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"choices": [{"message": {"content": "no json"}}]})

    with pytest.raises(ResponseFormatError):
        make(handler).complete_json(request())


def test_repr_hides_key() -> None:
    p = make(lambda r: httpx.Response(200, json=OK_BODY))
    assert "sk-secret" not in repr(p)


def test_length_finish_reason_is_format_error() -> None:
    from scriptmark.llm.base import ResponseFormatError

    body = {"choices": [{"finish_reason": "length", "message": {"content": '{"answer": "4'}}]}
    with pytest.raises(ResponseFormatError, match="cut off"):
        make(lambda r: httpx.Response(200, json=body)).complete_json(request())


def test_required_keys_passed_to_parser() -> None:
    body = {"choices": [{"message": {"content": '{"answer": "a"} {"other": 1}'}}]}
    assert make(lambda r: httpx.Response(200, json=body)).complete_json(request()).data == {"answer": "a"}


@pytest.mark.parametrize("key", ["sk-secret\u201c123", "sk bad", "sk-ba\nd", "", "sk-\u00e9"])
def test_invalid_api_key_rejected_without_leak(key: str) -> None:
    with pytest.raises(ProviderError) as ei:
        OpenAICompatProvider(api_key=key, model="m", base_url="https://x.test/v1")
    assert "secret" not in repr(ei.value) and "sk-" not in str(ei.value)
    assert "re-copy" in str(ei.value) or "empty" in str(ei.value)


def test_api_key_is_stripped() -> None:
    seen: list[httpx.Request] = []

    def handler(req: httpx.Request) -> httpx.Response:
        seen.append(req)
        return httpx.Response(200, json=OK_BODY)

    client = httpx.Client(transport=httpx.MockTransport(handler))
    OpenAICompatProvider(api_key="  sk-x \n", model="m", base_url="https://x.test/v1", client=client).complete_json(
        request()
    )
    assert seen[0].headers["authorization"] == "Bearer sk-x"


def test_transport_encoding_error_is_provider_error_without_key() -> None:
    def handler(req: httpx.Request) -> httpx.Response:
        raise httpx.LocalProtocolError("Illegal header value b'Bearer sk-secret'")

    with pytest.raises(ProviderError) as ei:
        make(handler).complete_json(request())
    assert not isinstance(ei.value, RetryableProviderError)
    assert "sk-secret" not in repr(ei.value)


def test_max_attempts_default_and_alias() -> None:
    calls = {"n": 0}

    def handler(req: httpx.Request) -> httpx.Response:
        calls["n"] += 1
        return httpx.Response(503, text="down")

    with pytest.raises(RetryableProviderError):
        make(handler).complete_json(request())
    assert calls["n"] == 4
    calls["n"] = 0
    with pytest.raises(RetryableProviderError):
        make(handler, max_attempts=2).complete_json(request())
    assert calls["n"] == 2


def test_429_uses_longer_backoff() -> None:
    sleeps: list[float] = []
    with pytest.raises(RetryableProviderError):
        make(lambda r: httpx.Response(429, text="slow"), sleeps, max_attempts=3).complete_json(request())
    assert sleeps[0] >= 2.0 and sleeps[1] >= 4.0
