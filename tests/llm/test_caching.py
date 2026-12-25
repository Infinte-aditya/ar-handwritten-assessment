import json
from pathlib import Path

import pytest

from scriptmark.llm.base import LLMRequest, LLMResponse, ProviderError, TextPart
from scriptmark.llm.caching import CachingProvider
from scriptmark.models import Usage


class FakeProvider:
    name = "fake"
    model = "fake-1"

    def __init__(self) -> None:
        self.calls = 0

    def complete_json(self, request: LLMRequest) -> LLMResponse:
        self.calls += 1
        usage = Usage(input_tokens=10, output_tokens=4, cost_usd=0.5, latency_ms=30, calls=1)
        return LLMResponse(data={"n": self.calls}, usage=usage, model=self.model)


def req(text: str = "q") -> LLMRequest:
    return LLMRequest(system="s", parts=(TextPart(text),), schema_name="out", json_schema={"type": "object"})


def test_second_call_hits_disk(tmp_path: Path) -> None:
    inner = FakeProvider()
    p = CachingProvider(inner, tmp_path / "c")
    first = p.complete_json(req())
    second = p.complete_json(req())
    assert inner.calls == 1
    assert first.cached is False
    assert second.cached is True
    assert second.data == {"n": 1}
    assert second.usage.calls == 0
    assert second.usage.cached_calls == 1
    assert second.usage.input_tokens == 10
    assert second.usage.cost_usd == 0
    assert (tmp_path / "c" / f"{req().cache_key()}.json").exists()
    assert not list((tmp_path / "c").glob("*.tmp"))
    stored = json.loads((tmp_path / "c" / f"{req().cache_key()}.json").read_text())
    assert set(stored) >= {"model", "data", "usage", "created_at", "schema_name"}


def test_different_requests_miss(tmp_path: Path) -> None:
    inner = FakeProvider()
    p = CachingProvider(inner, tmp_path)
    p.complete_json(req("a"))
    p.complete_json(req("b"))
    assert inner.calls == 2


def test_new_instance_reads_existing(tmp_path: Path) -> None:
    CachingProvider(FakeProvider(), tmp_path).complete_json(req())
    inner = FakeProvider()
    assert CachingProvider(inner, tmp_path).complete_json(req()).cached
    assert inner.calls == 0


def test_corrupt_file_ignored_and_overwritten(tmp_path: Path) -> None:
    path = tmp_path / f"{req().cache_key()}.json"
    path.write_text("{not json")
    inner = FakeProvider()
    p = CachingProvider(inner, tmp_path)
    assert p.complete_json(req()).cached is False
    assert json.loads(path.read_text())["data"] == {"n": 1}
    assert p.complete_json(req()).cached is True


def test_replay_miss_raises(tmp_path: Path) -> None:
    p = CachingProvider(None, tmp_path, mode="replay")
    assert p.name == "replay"
    assert p.model == "recorded"
    with pytest.raises(ProviderError, match="no recorded response"):
        p.complete_json(req())


def test_replay_hit(tmp_path: Path) -> None:
    CachingProvider(FakeProvider(), tmp_path).complete_json(req())
    assert CachingProvider(None, tmp_path, mode="replay").complete_json(req()).data == {"n": 1}


def test_read_mode_does_not_write(tmp_path: Path) -> None:
    inner = FakeProvider()
    p = CachingProvider(inner, tmp_path, mode="read")
    p.complete_json(req())
    p.complete_json(req())
    assert inner.calls == 2
    assert not list(tmp_path.glob("*.json"))


def test_name_and_model_from_inner(tmp_path: Path) -> None:
    p = CachingProvider(FakeProvider(), tmp_path)
    assert (p.name, p.model) == ("fake", "fake-1")


def keyed(text: str, rk: str | None, *, schema: str = "out") -> LLMRequest:
    meta = {"replay_key": rk} if rk else {}
    return LLMRequest(system="s", parts=(TextPart(text),), schema_name=schema, json_schema={}, metadata=meta)


def test_replay_key_survives_changed_content(tmp_path: Path) -> None:
    inner = FakeProvider()
    CachingProvider(inner, tmp_path, mode="write").complete_json(keyed("jpeg-bytes-A", "rk1"))
    replay = CachingProvider(None, tmp_path, mode="replay")
    assert replay.complete_json(keyed("jpeg-bytes-B", "rk1")).data == {"n": 1}
    with pytest.raises(ProviderError):
        replay.complete_json(keyed("jpeg-bytes-B", "rk2"))
    with pytest.raises(ProviderError):
        replay.complete_json(keyed("jpeg-bytes-B", "rk1", schema="other"))


def test_write_mode_never_reads(tmp_path: Path) -> None:
    a, b = FakeProvider(), FakeProvider()
    CachingProvider(a, tmp_path, mode="write").complete_json(req())
    resp = CachingProvider(b, tmp_path, mode="write").complete_json(req())
    assert b.calls == 1 and resp.cached is False


def test_invalidate_evicts_and_propagates(tmp_path: Path) -> None:
    inner = FakeProvider()
    inner_cache = CachingProvider(inner, tmp_path / "in")
    outer = CachingProvider(inner_cache, tmp_path / "out", mode="write")
    outer.complete_json(req())
    outer.invalidate(req())
    outer.invalidate(req())  # idempotent
    assert not list((tmp_path / "out").glob("*.json"))
    assert not list((tmp_path / "in").glob("*.json"))
    inner_cache.complete_json(req())
    assert inner.calls == 2
