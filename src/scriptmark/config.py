"""Runtime settings, read from environment variables."""

from __future__ import annotations

import os
import sys
from collections.abc import Mapping
from pathlib import Path
from typing import Literal, Self

from pydantic import BaseModel, Field, SecretStr

from scriptmark.llm.base import ProviderError

ProviderName = Literal["nvidia", "openrouter", "openai", "anthropic", "openai-compatible", "replay"]

DEFAULT_MODELS: dict[str, str] = {
    "nvidia": "nvidia/nemotron-3.5-super-vl-120b-a12b",
    "openrouter": "google/gemini-2.5-flash",
    "openai": "gpt-4.1-mini",
    "anthropic": "claude-haiku-5-5",
}
DEFAULT_BASE_URLS: dict[str, str] = {
    "nvidia": "https://integrate.api.nvidia.com/v1",
    "openrouter": "https://openrouter.ai/api/v1",
    "openai": "https://api.openai.com/v1",
    "anthropic": "https://api.anthropic.com",
}
KEY_ENV_VARS: dict[str, str] = {
    "nvidia": "NVIDIA_API_KEY",
    "openrouter": "OPENROUTER_API_KEY",
    "openai": "OPENAI_API_KEY",
    "anthropic": "ANTHROPIC_API_KEY",
}


def _default_data_dir(env: Mapping[str, str]) -> Path:
    if sys.platform == "win32":
        return Path(env.get("LOCALAPPDATA") or Path.home() / "AppData" / "Local") / "scriptmark"
    if sys.platform == "darwin":
        return Path.home() / "Library" / "Application Support" / "scriptmark"
    base = env.get("XDG_DATA_HOME")
    return (Path(base) if base else Path.home() / ".local" / "share") / "scriptmark"


class Settings(BaseModel):
    provider: ProviderName = "nvidia"
    model: str | None = None
    base_url: str | None = None
    api_key: SecretStr | None = None
    cache_dir: Path
    data_dir: Path
    replay_dir: Path | None = None
    record: bool = False
    max_concurrency: int = Field(default=4, ge=1)
    timeout: float = Field(default=90, gt=0)

    def resolved_model(self) -> str:
        if self.model:
            return self.model
        if self.provider == "replay":
            return "recorded"
        try:
            return DEFAULT_MODELS[self.provider]
        except KeyError:
            raise ProviderError(f"provider '{self.provider}' has no default model: set SCRIPTMARK_MODEL") from None

    def resolved_base_url(self) -> str | None:
        return self.base_url or DEFAULT_BASE_URLS.get(self.provider)

    @classmethod
    def from_env(cls, env: Mapping[str, str] | None = None) -> Self:
        e: Mapping[str, str] = os.environ if env is None else env

        def get(name: str) -> str | None:
            value = e.get(name, "").strip()
            return value or None

        provider = get("SCRIPTMARK_PROVIDER") or "nvidia"
        # Provider-specific variable first so switching provider never sends one vendor's key to another.
        key = None
        for var in (KEY_ENV_VARS.get(provider), "SCRIPTMARK_API_KEY", "VISION_API_KEY"):
            if key is None and var:
                key = get(var)
        data_dir = Path(get("SCRIPTMARK_DATA_DIR") or _default_data_dir(e)).expanduser()
        cache_dir = get("SCRIPTMARK_CACHE_DIR")
        replay_dir = get("SCRIPTMARK_REPLAY_DIR")
        fields: dict[str, object] = {
            "provider": provider,
            "model": get("SCRIPTMARK_MODEL"),
            "base_url": get("SCRIPTMARK_BASE_URL"),
            "api_key": key,
            "data_dir": data_dir,
            "cache_dir": Path(cache_dir).expanduser() if cache_dir else data_dir / "cache",
            "replay_dir": Path(replay_dir).expanduser() if replay_dir else None,
            "record": (get("SCRIPTMARK_RECORD") or "").lower() in {"1", "true", "yes", "on"},
        }
        if (v := get("SCRIPTMARK_MAX_CONCURRENCY")) is not None:
            fields["max_concurrency"] = v
        if (v := get("SCRIPTMARK_TIMEOUT")) is not None:
            fields["timeout"] = v
        return cls.model_validate(fields)
