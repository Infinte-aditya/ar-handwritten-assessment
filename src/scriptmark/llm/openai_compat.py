"""OpenAI-compatible ``/chat/completions`` provider (NVIDIA, OpenRouter, OpenAI, local servers)."""

from __future__ import annotations

import base64
import contextlib
import json
import logging
import random
import time
from collections.abc import Callable
from typing import Any, Literal

import httpx

from scriptmark.llm.base import (
    ImagePart,
    LLMRequest,
    LLMResponse,
    ProviderError,
    ResponseFormatError,
    RetryableProviderError,
    validate_api_key,
)
from scriptmark.llm.jsonparse import extract_json_object
from scriptmark.llm.pricing import estimate_cost
from scriptmark.models import Usage

logger = logging.getLogger("scriptmark.llm")

RETRYABLE_STATUS = frozenset({408, 409, 429})
MAX_RETRY_AFTER = 20.0
DEFAULT_ATTEMPTS = 4
JSON_ONLY = "Respond with a single JSON object only."


def system_with_schema(request: LLMRequest) -> str:
    """System prompt plus the JSON schema text and the JSON-only instruction."""
    schema = json.dumps(request.json_schema, indent=2)
    return f"{request.system}\n\nThe JSON object must match this JSON schema:\n{schema}\n\n{JSON_ONLY}"


def is_retryable_status(status: int) -> bool:
    return status in RETRYABLE_STATUS or status >= 500


def retry_delay(attempt: int, response: httpx.Response | None) -> float:
    """Exponential backoff plus jitter (base 0.5 s, 2 s after a 429), honouring ``Retry-After`` (capped)."""
    base = 2.0 if response is not None and response.status_code == 429 else 0.5
    delay = base * 2**attempt + random.uniform(0, 0.25)
    if response is not None:
        with contextlib.suppress(ValueError):
            delay = max(delay, float(response.headers.get("Retry-After", "0")))
    return min(delay, MAX_RETRY_AFTER)


def post_with_retry(
    client: httpx.Client,
    url: str,
    *,
    headers: dict[str, str],
    payload: dict[str, Any],
    attempts: int,
    sleep: Callable[[float], None],
    allow_status: Callable[[httpx.Response], bool] = lambda r: False,
) -> httpx.Response:
    """POST with retries on transient failures.

    Returns the first non-retryable response (any status). ``allow_status`` lets the caller
    take a response even though it would otherwise be retried. Raises
    ``RetryableProviderError`` once ``attempts`` are used up.
    """
    attempts = max(1, attempts)
    last = "unknown error"
    for attempt in range(attempts):
        response: httpx.Response | None = None
        try:
            response = client.post(url, headers=headers, json=payload)
        except (UnicodeEncodeError, httpx.LocalProtocolError):
            raise ProviderError("the request could not be encoded (check the API key and base URL)") from None
        except httpx.TimeoutException:
            last = "request timed out"
        except httpx.TransportError as exc:
            last = f"connection error ({type(exc).__name__})"
        else:
            if allow_status(response) or not is_retryable_status(response.status_code):
                return response
            last = f"HTTP {response.status_code}"
        if attempt + 1 < attempts:
            delay = retry_delay(attempt, response)
            logger.warning("transient model error (%s); retry %d/%d in %.1fs", last, attempt + 1, attempts - 1, delay)
            sleep(delay)
    raise RetryableProviderError(f"model call failed after {attempts} attempts: {last}")


def raise_for_status(response: httpx.Response) -> None:
    """Map a non-2xx response to ``ProviderError`` (never includes request headers)."""
    status = response.status_code
    if status < 400:
        return
    if status in (401, 403):
        raise ProviderError("authentication failed — check the API key")
    raise ProviderError(f"model API returned HTTP {status}: {response.text[:300]}")


def _text_of(content: Any) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "".join(p.get("text", "") for p in content if isinstance(p, dict))
    return ""


class OpenAICompatProvider:
    """Provider for any server that speaks the OpenAI chat-completions protocol."""

    def __init__(
        self,
        *,
        api_key: str,
        model: str,
        base_url: str,
        name: str = "openai-compatible",
        timeout: float = 90,
        max_attempts: int | None = None,
        max_retries: int | None = None,
        client: httpx.Client | None = None,
        extra_headers: dict[str, str] | None = None,
        json_mode: Literal["schema", "object", "none"] = "object",
    ) -> None:
        self.name = name
        self.model = model
        self._api_key = validate_api_key(api_key)
        self._url = base_url.rstrip("/") + "/chat/completions"
        self._max_attempts = max_attempts if max_attempts is not None else (max_retries or DEFAULT_ATTEMPTS)
        self._client = client or httpx.Client(timeout=timeout)
        self._extra_headers = dict(extra_headers or {})
        self._json_mode = json_mode
        self._sleep: Callable[[float], None] = time.sleep

    def __repr__(self) -> str:
        return f"OpenAICompatProvider(name={self.name!r}, model={self.model!r})"

    def _payload(self, request: LLMRequest, mode: str) -> dict[str, Any]:
        content: list[dict[str, Any]] = []
        for part in request.parts:
            if isinstance(part, ImagePart):
                b64 = base64.b64encode(part.data).decode()
                content.append({"type": "image_url", "image_url": {"url": f"data:{part.media_type};base64,{b64}"}})
            else:
                content.append({"type": "text", "text": part.text})
        payload: dict[str, Any] = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": system_with_schema(request)},
                {"role": "user", "content": content},
            ],
            "max_tokens": request.max_tokens,
            "temperature": request.temperature,
        }
        if mode == "schema":
            payload["response_format"] = {
                "type": "json_schema",
                "json_schema": {"name": request.schema_name, "schema": request.json_schema, "strict": False},
            }
        elif mode == "object":
            payload["response_format"] = {"type": "json_object"}
        return payload

    def _post(self, payload: dict[str, Any]) -> httpx.Response:
        headers = {
            "Authorization": f"Bearer {self._api_key}",
            "Content-Type": "application/json",
            **self._extra_headers,
        }
        return post_with_retry(
            self._client,
            self._url,
            headers=headers,
            payload=payload,
            attempts=self._max_attempts,
            sleep=lambda s: self._sleep(s),
        )

    def complete_json(self, request: LLMRequest) -> LLMResponse:
        started = time.perf_counter()
        mode = self._json_mode
        response = self._post(self._payload(request, mode))
        if response.status_code == 400 and mode != "none" and "response_format" in response.text.lower():
            logger.info("server rejected response_format; retrying without it")
            response = self._post(self._payload(request, "none"))
        raise_for_status(response)
        latency_ms = int((time.perf_counter() - started) * 1000)
        try:
            body = response.json()
            choice = body["choices"][0]
            text = _text_of(choice["message"]["content"])
            finish = choice.get("finish_reason")
        except (ValueError, KeyError, IndexError, TypeError) as exc:
            raise ResponseFormatError("unexpected response shape from model API") from exc
        if finish == "length":
            raise ResponseFormatError("model output was cut off (max_tokens)")
        raw_usage = body.get("usage") or {}
        tokens_in = int(raw_usage.get("prompt_tokens") or 0)
        tokens_out = int(raw_usage.get("completion_tokens") or 0)
        usage = Usage(
            input_tokens=tokens_in,
            output_tokens=tokens_out,
            cost_usd=estimate_cost(self.model, tokens_in, tokens_out),
            latency_ms=latency_ms,
            calls=1,
        )
        data = extract_json_object(text, request.json_schema.get("required"))
        return LLMResponse(data=data, usage=usage, model=self.model, raw_text=text)
