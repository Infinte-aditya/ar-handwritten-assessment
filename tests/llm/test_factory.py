from pathlib import Path

import pytest

from scriptmark.config import Settings
from scriptmark.llm.base import LLMRequest, LLMResponse, ProviderError, TextPart
from scriptmark.llm.caching import CachingProvider
from scriptmark.llm.factory import build_provider
from scriptmark.llm.openai_compat import OpenAICompatProvider
from scriptmark.models import Usage


def settings(tmp_path: Path, **env: str) -> Settings:
    return Settings.from_env({"SCRIPTMARK_DATA_DIR": str(tmp_path), **env})


def test_missing_key_names_env_var(tmp_path: Path) -> None:
    with pytest.raises(ProviderError, match="NVIDIA_API_KEY"):
        build_provider(settings(tmp_path))
    with pytest.raises(ProviderError, match="ANTHROPIC_API_KEY"):
        build_provider(settings(tmp_path, SCRIPTMARK_PROVIDER="anthropic"))


def test_openai_compatible_needs_base_url(tmp_path: Path) -> None:
    with pytest.raises(ProviderError, match="SCRIPTMARK_BASE_URL"):
        build_provider(
            settings(tmp_path, SCRIPTMARK_PROVIDER="openai-compatible", SCRIPTMARK_API_KEY="k", SCRIPTMARK_MODEL="m")
        )


def test_builds_cached_provider(tmp_path: Path) -> None:
    p = build_provider(settings(tmp_path, NVIDIA_API_KEY="k"))
    assert isinstance(p, CachingProvider)
    assert isinstance(p._inner, OpenAICompatProvider)
    assert p._inner._json_mode == "object"
    assert p.model == "nvidia/nemotron-3.5-super-vl-120b-a12b"
    assert p._dir.parent == tmp_path / "cache" / "nvidia"
    assert p._dir.name.startswith("nvidia_nemotron-3.5-super-vl-120b-a12b-")


def test_cache_dir_keyed_on_base_url(tmp_path: Path) -> None:
    kw = {"SCRIPTMARK_PROVIDER": "openai-compatible", "SCRIPTMARK_MODEL": "m", "SCRIPTMARK_API_KEY": "k"}
    a = build_provider(settings(tmp_path, SCRIPTMARK_BASE_URL="http://a.test/v1", **kw))
    b = build_provider(settings(tmp_path, SCRIPTMARK_BASE_URL="http://b.test/v1", **kw))
    assert isinstance(a, CachingProvider) and isinstance(b, CachingProvider)
    assert a._dir != b._dir


def test_openrouter_headers(tmp_path: Path) -> None:
    p = build_provider(settings(tmp_path, SCRIPTMARK_PROVIDER="openrouter", OPENROUTER_API_KEY="k"))
    assert isinstance(p, CachingProvider)
    inner = p._inner
    assert isinstance(inner, OpenAICompatProvider)
    assert inner._extra_headers["X-Title"] == "scriptmark"
    assert "HTTP-Referer" in inner._extra_headers


def test_replay(tmp_path: Path) -> None:
    with pytest.raises(ProviderError, match="REPLAY_DIR"):
        build_provider(settings(tmp_path, SCRIPTMARK_PROVIDER="replay"))
    p = build_provider(settings(tmp_path, SCRIPTMARK_PROVIDER="replay", SCRIPTMARK_REPLAY_DIR=str(tmp_path / "r")))
    assert p.name == "replay"


def test_record_writes_replay_dir(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    class Fake:
        name = "fake"
        model = "fake-1"

        def complete_json(self, request: LLMRequest) -> LLMResponse:
            return LLMResponse(data={"ok": True}, usage=Usage(calls=1), model="fake-1")

    monkeypatch.setattr("scriptmark.llm.factory._build_real", lambda s: Fake())
    rdir = tmp_path / "replay"
    s = settings(tmp_path, NVIDIA_API_KEY="k", SCRIPTMARK_RECORD="1", SCRIPTMARK_REPLAY_DIR=str(rdir))
    req = LLMRequest(system="s", parts=(TextPart("q"),), schema_name="n", json_schema={})
    build_provider(s).complete_json(req)
    assert (rdir / f"{req.cache_key()}.json").exists()
    assert CachingProvider(None, rdir, mode="replay").complete_json(req).data == {"ok": True}


def test_record_layer_does_not_read_other_models_answers(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    class Fake:
        name = "fake"

        def __init__(self, model: str) -> None:
            self.model = model

        def complete_json(self, request: LLMRequest) -> LLMResponse:
            return LLMResponse(data={"m": self.model}, usage=Usage(calls=1), model=self.model)

    req = LLMRequest(system="s", parts=(TextPart("q"),), schema_name="n", json_schema={})
    rdir = tmp_path / "replay"
    out = []
    for model in ("A", "B"):
        monkeypatch.setattr("scriptmark.llm.factory._build_real", lambda s, m=model: Fake(m))
        s = settings(
            tmp_path, NVIDIA_API_KEY="k", SCRIPTMARK_MODEL=model, SCRIPTMARK_RECORD="1", SCRIPTMARK_REPLAY_DIR=str(rdir)
        )
        out.append(build_provider(s).complete_json(req).data)
    assert out == [{"m": "A"}, {"m": "B"}]
