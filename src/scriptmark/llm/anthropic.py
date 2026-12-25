"""Anthropic Messages API provider."""

from __future__ import annotations

import base64
import logging
import time
from collections.abc import Callable
from typing import Any

import httpx

from scriptmark.llm.base import ImagePart, LLMRequest, LLMResponse, ResponseFormatError, validate_api_key
from scriptmark.llm.jsonparse import extract_json_object
from scriptmark.llm.openai_compat import DEFAULT_ATTEMPTS, post_with_retry, raise_for_status, system_with_schema
from scriptmark.llm.pricing import estimate_cost
from scriptmark.models import Usage

logger = logging.getLogger("scriptmark.llm")

ANTHROPIC_VERSION = "2023-06-01"


class AnthropicProvider:
    """Provider for ``/v1/messages``."""

    name = "anthropic"

    def __init__(
        self,
        *,
        api_key: str,
        model: str,
        timeout: float = 90,
        max_attempts: int | None = None,
        max_retries: int | None = None,
        client: httpx.Client | None = None,
        base_url: str = "https://api.anthropic.com",
    ) -> None:
        self.model = model
        self._api_key = validate_api_key(api_key)
        self._url = base_url.rstrip("/") + "/v1/messages"
        self._max_attempts = max_attempts if max_attempts is not None else (max_retries or DEFAULT_ATTEMPTS)
        self._client = client or httpx.Client(timeout=timeout)
        self._sleep: Callable[[float], None] = time.sleep

    def __repr__(self) -> str:
        return f"AnthropicProvider(model={self.model!r})"

    def _payload(self, request: LLMRequest) -> dict[str, Any]:
        content: list[dict[str, Any]] = []
        for part in request.parts:
            if isinstance(part, ImagePart):
                source = {
                    "type": "base64",
                    "media_type": part.media_type,
                    "data": base64.b64encode(part.data).decode(),
                }
                content.append({"type": "image", "source": source})
            else:
                content.append({"type": "text", "text": part.text})
        return {
            "model": self.model,
            "max_tokens": request.max_tokens,
            "temperature": request.temperature,
            "system": system_with_schema(request),
            "messages": [{"role": "user", "content": content}],
        }

    def complete_json(self, request: LLMRequest) -> LLMResponse:
        started = time.perf_counter()
        headers = {
            "x-api-key": self._api_key,
            "anthropic-version": ANTHROPIC_VERSION,
            "content-type": "application/json",
        }
        response = post_with_retry(
            self._client,
            self._url,
            headers=headers,
            payload=self._payload(request),
            attempts=self._max_attempts,
            sleep=lambda s: self._sleep(s),
        )
        raise_for_status(response)
        latency_ms = int((time.perf_counter() - started) * 1000)
        try:
            body = response.json()
            blocks = [b for b in body["content"] if b.get("type", "text") == "text"]
            if not blocks:
                raise IndexError("no text blocks")
            text = "".join(str(b["text"]) for b in blocks)
        except (ValueError, KeyError, IndexError, TypeError, AttributeError) as exc:
            raise ResponseFormatError("unexpected response shape from Anthropic API") from exc
        if body.get("stop_reason") == "max_tokens":
            raise ResponseFormatError("model output was cut off (max_tokens)")
        raw_usage = body.get("usage") or {}
        tokens_in = int(raw_usage.get("input_tokens") or 0)
        tokens_out = int(raw_usage.get("output_tokens") or 0)
        usage = Usage(
            input_tokens=tokens_in,
            output_tokens=tokens_out,
            cost_usd=estimate_cost(self.model, tokens_in, tokens_out),
            latency_ms=latency_ms,
            calls=1,
        )
        return LLMResponse(
            data=extract_json_object(text, request.json_schema.get("required")),
            usage=usage,
            model=self.model,
            raw_text=text,
        )
