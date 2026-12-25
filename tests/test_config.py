from pathlib import Path

import pytest
from pydantic import ValidationError

from scriptmark.config import Settings


def test_defaults() -> None:
    s = Settings.from_env({})
    assert s.provider == "nvidia"
    assert s.resolved_model() == "nvidia/nemotron-3.5-super-vl-120b-a12b"
    assert s.resolved_base_url() == "https://integrate.api.nvidia.com/v1"
    assert s.api_key is None
    assert s.cache_dir == s.data_dir / "cache"
    assert s.data_dir == Path.home() / ".local/share/scriptmark" or s.data_dir.name.lower().startswith("scriptmark")
    assert (s.record, s.max_concurrency, s.timeout, s.replay_dir) == (False, 4, 90, None)


@pytest.mark.parametrize(
    ("provider", "model", "base"),
    [
        ("openrouter", "google/gemini-2.5-flash", "https://openrouter.ai/api/v1"),
        ("openai", "gpt-4.1-mini", "https://api.openai.com/v1"),
        ("anthropic", "claude-haiku-5-5", "https://api.anthropic.com"),
    ],
)
def test_provider_defaults(provider: str, model: str, base: str) -> None:
    s = Settings.from_env({"SCRIPTMARK_PROVIDER": provider})
    assert s.resolved_model() == model
    assert s.resolved_base_url() == base


def test_overrides() -> None:
    s = Settings.from_env(
        {
            "SCRIPTMARK_PROVIDER": "openai-compatible",
            "SCRIPTMARK_MODEL": "m",
            "SCRIPTMARK_BASE_URL": "http://localhost:1234/v1",
            "SCRIPTMARK_DATA_DIR": "/tmp/sm",
            "SCRIPTMARK_REPLAY_DIR": "/tmp/replay",
            "SCRIPTMARK_RECORD": "true",
            "SCRIPTMARK_MAX_CONCURRENCY": "8",
            "SCRIPTMARK_TIMEOUT": "12.5",
        }
    )
    assert s.resolved_model() == "m"
    assert s.resolved_base_url() == "http://localhost:1234/v1"
    assert s.cache_dir == Path("/tmp/sm/cache")
    assert s.replay_dir == Path("/tmp/replay")
    assert s.record is True
    assert (s.max_concurrency, s.timeout) == (8, 12.5)


def test_api_key_fallbacks() -> None:
    assert Settings.from_env({"NVIDIA_API_KEY": "n"}).api_key.get_secret_value() == "n"  # type: ignore[union-attr]
    env = {"SCRIPTMARK_PROVIDER": "anthropic", "ANTHROPIC_API_KEY": "a", "NVIDIA_API_KEY": "n"}
    assert Settings.from_env(env).api_key.get_secret_value() == "a"  # type: ignore[union-attr]
    env = {"SCRIPTMARK_PROVIDER": "openrouter", "VISION_API_KEY": "v"}
    assert Settings.from_env(env).api_key.get_secret_value() == "v"  # type: ignore[union-attr]
    env = {"SCRIPTMARK_API_KEY": "explicit"}
    assert Settings.from_env(env).api_key.get_secret_value() == "explicit"  # type: ignore[union-attr]


def test_key_never_in_repr() -> None:
    s = Settings.from_env({"SCRIPTMARK_API_KEY": "super-secret-key"})
    assert "super-secret-key" not in repr(s)
    assert "super-secret-key" not in str(s)
    assert "super-secret-key" not in s.model_dump_json()


def test_bad_provider_and_blank_values() -> None:
    with pytest.raises(ValidationError):
        Settings.from_env({"SCRIPTMARK_PROVIDER": "bogus"})
    assert Settings.from_env({"SCRIPTMARK_MODEL": "  ", "SCRIPTMARK_API_KEY": ""}).model is None


def test_provider_specific_key_beats_generic_and_no_cross_vendor_leak() -> None:
    env = {"SCRIPTMARK_API_KEY": "generic", "NVIDIA_API_KEY": "n"}
    assert Settings.from_env(env).api_key.get_secret_value() == "n"  # type: ignore[union-attr]
    env = {"SCRIPTMARK_PROVIDER": "openai-compatible", "SCRIPTMARK_API_KEY": "generic", "NVIDIA_API_KEY": "n"}
    assert Settings.from_env(env).api_key.get_secret_value() == "generic"  # type: ignore[union-attr]
    env = {"SCRIPTMARK_PROVIDER": "openai", "NVIDIA_API_KEY": "n"}
    assert Settings.from_env(env).api_key is None


@pytest.mark.parametrize(
    "var,val", [("SCRIPTMARK_MAX_CONCURRENCY", "0"), ("SCRIPTMARK_TIMEOUT", "0"), ("SCRIPTMARK_TIMEOUT", "-3")]
)
def test_bounds(var: str, val: str) -> None:
    with pytest.raises(ValidationError):
        Settings.from_env({var: val})
