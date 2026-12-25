"""Shared in-memory ``Provider`` for pipeline/engine tests (no network)."""

from __future__ import annotations

import copy
import threading
from collections.abc import Callable
from typing import Any

from scriptmark.llm.base import LLMRequest, LLMResponse, ProviderError, RetryableProviderError
from scriptmark.llm.jsonparse import extract_json_object
from scriptmark.models import Usage

Reply = dict[str, Any] | str
Responder = Callable[[LLMRequest], Reply] | list[Reply]

CALL_USAGE = Usage(input_tokens=100, output_tokens=20, cost_usd=0.001, latency_ms=5, calls=1)


class FakeProvider:
    """Answers each request from ``responder`` (a callable or a list consumed in order) and records it.

    A ``str`` reply is parsed like a real provider would (fences/prose stripped). The first ``fail_times`` calls
    raise ``error`` (default ``RetryableProviderError``); with ``error`` and ``fail_times=0`` every call raises.
    """

    def __init__(
        self,
        responder: Responder,
        *,
        name: str = "fake",
        model: str = "fake-1",
        fail_times: int = 0,
        error: ProviderError | None = None,
    ) -> None:
        self.name = name
        self.model = model
        self.requests: list[LLMRequest] = []
        self._scripted = responder if isinstance(responder, list) else None
        self._fn = None if isinstance(responder, list) else responder
        self._fail_times = fail_times
        self._error = error
        self._lock = threading.Lock()

    def complete_json(self, request: LLMRequest) -> LLMResponse:
        with self._lock:
            self.requests.append(request)
            n = len(self.requests)
            if (self._error is not None and self._fail_times == 0) or n <= self._fail_times:
                raise self._error or RetryableProviderError("fake provider: service unavailable (503)")
            if self._scripted is not None:
                if not self._scripted:
                    raise AssertionError("FakeProvider ran out of scripted replies")
                reply = self._scripted.pop(0)
        if self._fn is not None:
            reply = self._fn(request)
        data = extract_json_object(reply) if isinstance(reply, str) else copy.deepcopy(reply)
        return LLMResponse(data=data, usage=CALL_USAGE, model=self.model, raw_text=str(reply))

    def by_schema(self, schema_name: str) -> list[LLMRequest]:
        """Recorded requests whose ``schema_name`` matches."""
        return [r for r in self.requests if r.schema_name == schema_name]
