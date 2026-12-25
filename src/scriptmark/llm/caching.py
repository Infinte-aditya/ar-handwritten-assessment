"""On-disk response cache, also used to record and replay demo runs."""

from __future__ import annotations

import hashlib
import json
import logging
import os
import uuid
from datetime import UTC, datetime
from pathlib import Path
from typing import Literal

from scriptmark.llm.base import LLMRequest, LLMResponse, Provider, ProviderError
from scriptmark.models import Usage

logger = logging.getLogger("scriptmark.llm")

CacheMode = Literal["readwrite", "read", "replay", "write"]


class CachingProvider:
    """Wrap a provider with a ``<cache_key>.json`` file cache.

    ``readwrite`` reads and writes; ``read`` only reads; ``write`` only writes (never reads: used to
    record a demo run); requests carrying ``metadata["replay_key"]`` are keyed on it (plus the schema
    name) instead of on their bytes, so a recording survives re-encoded images; ``replay`` never calls a model and
    raises on a miss (``inner`` may be ``None``).
    """

    def __init__(self, inner: Provider | None, directory: Path, *, mode: CacheMode = "readwrite") -> None:
        self._inner = inner
        self._dir = Path(directory)
        self._mode = mode
        self.name = "replay" if inner is None else inner.name
        self.model = (inner.model if inner is not None else "") or "recorded"

    def __repr__(self) -> str:
        return f"CachingProvider(name={self.name!r}, model={self.model!r}, mode={self._mode!r})"

    def _path(self, request: LLMRequest) -> Path:
        replay_key = request.metadata.get("replay_key")
        if replay_key:
            digest = hashlib.sha256(f"{replay_key}|{request.schema_name}".encode()).hexdigest()[:32]
        else:
            digest = request.cache_key()
        return self._dir / f"{digest}.json"

    def invalidate(self, request: LLMRequest) -> None:
        """Forget the stored response for ``request`` (also in any wrapped cache)."""
        self._path(request).unlink(missing_ok=True)
        if isinstance(self._inner, CachingProvider):
            self._inner.invalidate(request)

    def _load(self, request: LLMRequest) -> LLMResponse | None:
        path = self._path(request)
        try:
            stored = json.loads(path.read_text(encoding="utf-8"))
            data = stored["data"]
            if not isinstance(data, dict):
                raise TypeError("data is not an object")
            usage = Usage.model_validate(stored.get("usage") or {})
            model = str(stored.get("model") or self.model)
        except FileNotFoundError:
            return None
        except (OSError, ValueError, KeyError, TypeError) as exc:
            logger.warning("ignoring unreadable cache file %s (%s)", path.name, type(exc).__name__)
            return None
        cached_usage = Usage(
            input_tokens=usage.input_tokens, output_tokens=usage.output_tokens, calls=0, cached_calls=1
        )
        return LLMResponse(data=data, usage=cached_usage, model=model, cached=True)

    def _store(self, request: LLMRequest, response: LLMResponse) -> None:
        payload = {
            "model": response.model,
            "data": response.data,
            "usage": response.usage.model_dump(),
            "created_at": datetime.now(UTC).isoformat(),
            "schema_name": request.schema_name,
        }
        path = self._path(request)
        tmp = path.with_name(f"{path.name}.{os.getpid()}.{uuid.uuid4().hex[:8]}.tmp")
        try:
            self._dir.mkdir(parents=True, exist_ok=True)
            tmp.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
            os.replace(tmp, path)
        except OSError as exc:
            logger.warning("could not write cache file %s (%s)", path.name, type(exc).__name__)
            tmp.unlink(missing_ok=True)

    def complete_json(self, request: LLMRequest) -> LLMResponse:
        if self._mode != "write":
            hit = self._load(request)
            if hit is not None:
                return hit
        if self._inner is None or self._mode == "replay":
            raise ProviderError("no recorded response for this request (demo mode)")
        response = self._inner.complete_json(request)
        if self._mode in ("readwrite", "write"):
            self._store(request, response)
        return response
