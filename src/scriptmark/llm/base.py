"""Provider interface: one structured-JSON call with text and image parts."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from typing import Any, Protocol, runtime_checkable

from scriptmark.models import Usage


@dataclass(frozen=True)
class TextPart:
    text: str


@dataclass(frozen=True)
class ImagePart:
    data: bytes
    media_type: str = "image/jpeg"

    @property
    def sha256(self) -> str:
        return hashlib.sha256(self.data).hexdigest()


ContentPart = TextPart | ImagePart


@dataclass(frozen=True)
class LLMRequest:
    """A single model call that must return a JSON object matching ``json_schema``."""

    system: str
    parts: tuple[ContentPart, ...]
    schema_name: str
    json_schema: dict[str, Any]
    max_tokens: int = 2000
    temperature: float = 0.0
    metadata: dict[str, str] = field(default_factory=dict, compare=False, hash=False)

    def cache_key(self) -> str:
        """Model-independent hash of everything that determines the answer."""
        h = hashlib.sha256()
        h.update(self.system.encode())
        for part in self.parts:
            if isinstance(part, TextPart):
                h.update(b"T" + part.text.encode())
            else:
                h.update(b"I" + part.media_type.encode() + part.sha256.encode())
        h.update(json.dumps(self.json_schema, sort_keys=True).encode())
        h.update(f"{self.schema_name}|{self.max_tokens}|{self.temperature}".encode())
        return h.hexdigest()[:32]

    @property
    def image_count(self) -> int:
        return sum(1 for p in self.parts if isinstance(p, ImagePart))


@dataclass
class LLMResponse:
    data: dict[str, Any]
    usage: Usage
    model: str
    raw_text: str = ""
    cached: bool = False


class ProviderError(RuntimeError):
    """A model call failed and should not be retried (bad key, bad request...)."""


class RetryableProviderError(ProviderError):
    """Transient failure: timeout, 429, 5xx, connection reset."""


class ResponseFormatError(ProviderError):
    """The model answered, but not with valid JSON matching the schema."""


def validate_api_key(key: str) -> str:
    """Strip ``key`` and require printable ASCII without whitespace; never echoes the value."""
    cleaned = (key or "").strip()
    if not cleaned:
        raise ProviderError("API key is empty")
    if not all(0x21 <= ord(c) <= 0x7E for c in cleaned):
        raise ProviderError("API key contains invalid characters — re-copy it")
    return cleaned


@runtime_checkable
class Provider(Protocol):
    name: str
    model: str

    def complete_json(self, request: LLMRequest) -> LLMResponse:
        """Run the request and return the parsed JSON object.

        Implementations retry transient failures themselves and raise
        ``ProviderError`` (or a subclass) when they give up.
        """
        ...
