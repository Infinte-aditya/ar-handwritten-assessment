"""Build the configured provider, wrapped in the disk cache."""

from __future__ import annotations

import hashlib
import re

from scriptmark.config import KEY_ENV_VARS, Settings
from scriptmark.llm.anthropic import AnthropicProvider
from scriptmark.llm.base import Provider, ProviderError
from scriptmark.llm.caching import CachingProvider
from scriptmark.llm.openai_compat import OpenAICompatProvider


def _safe(name: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]", "_", name)


def _build_real(settings: Settings) -> Provider:
    provider = settings.provider
    if settings.api_key is None:
        if provider == "openai-compatible":
            key = "not-needed"
        else:
            var = KEY_ENV_VARS.get(provider, "SCRIPTMARK_API_KEY")
            raise ProviderError(f"No API key for provider '{provider}': set {var} (or SCRIPTMARK_API_KEY)")
    else:
        key = settings.api_key.get_secret_value()
    model = settings.resolved_model()
    base_url = settings.resolved_base_url()
    if provider == "anthropic":
        return AnthropicProvider(
            api_key=key, model=model, timeout=settings.timeout, base_url=base_url or "https://api.anthropic.com"
        )
    if not base_url:
        raise ProviderError("provider 'openai-compatible' needs a base URL: set SCRIPTMARK_BASE_URL")
    headers = (
        {"HTTP-Referer": "https://github.com/scriptmark", "X-Title": "scriptmark"} if provider == "openrouter" else {}
    )
    return OpenAICompatProvider(
        api_key=key,
        model=model,
        base_url=base_url,
        name=provider,
        timeout=settings.timeout,
        extra_headers=headers,
        json_mode="object",
    )


def build_provider(settings: Settings) -> Provider:
    """Return the provider for ``settings`` (cached; replay-only for the ``replay`` provider)."""
    if settings.provider == "replay":
        if settings.replay_dir is None:
            raise ProviderError("replay provider needs a recordings directory: set SCRIPTMARK_REPLAY_DIR")
        return CachingProvider(None, settings.replay_dir, mode="replay")
    real = _build_real(settings)
    url_hash = hashlib.sha256((settings.resolved_base_url() or "").encode()).hexdigest()[:8]
    cache = settings.cache_dir / _safe(settings.provider) / f"{_safe(settings.resolved_model())}-{url_hash}"
    provider: Provider = CachingProvider(real, cache)
    if settings.record and settings.replay_dir is not None:
        provider = CachingProvider(provider, settings.replay_dir, mode="write")
    return provider
