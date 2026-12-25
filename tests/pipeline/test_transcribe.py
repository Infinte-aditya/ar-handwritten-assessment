"""Transcription prompts, requests and normalisation of messy model output."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import pytest

from fakes import FakeProvider
from scriptmark.key import load_key
from scriptmark.llm.base import ImagePart, LLMRequest, ProviderError, RetryableProviderError, TextPart
from scriptmark.models import AnswerKey, BBox
from scriptmark.pipeline import prompts
from scriptmark.pipeline.transcribe import Transcriber

DEMO_KEY = Path(__file__).resolve().parents[2] / "demo" / "keys" / "science_quiz.json"


@pytest.fixture(scope="module")
def key() -> AnswerKey:
    return load_key(DEMO_KEY)


def page(h: int = 1400, w: int = 1000, value: int = 255) -> np.ndarray:
    return np.full((h, w, 3), value, np.uint8)


def texts(req: LLMRequest) -> str:
    return req.system + "\n" + "\n".join(p.text for p in req.parts if isinstance(p, TextPart))


def answers(*items: dict[str, object]) -> dict[str, object]:
    return {"answers": list(items)}


def ans(qid: str, text: str = "x", conf: object = 0.95, **extra: object) -> dict[str, object]:
    return {"question_id": qid, "text": text, "legible": True, "confidence": conf, **extra}


# --------------------------------------------------------------------------
# Prompts / requests
# --------------------------------------------------------------------------


def test_crops_request_has_one_labelled_image_per_question(key: AnswerKey) -> None:
    crops = {q.id: f"jpeg-{q.id}".encode() for q in key.questions}
    req = prompts.transcribe_crops_request(key, crops)
    assert req.image_count == len(key.questions)
    assert req.json_schema == prompts.TRANSCRIBE_SCHEMA
    pairs = [(a, b) for a, b in zip(req.parts, req.parts[1:], strict=False) if isinstance(b, ImagePart)]
    assert [a.text for a, _ in pairs if isinstance(a, TextPart)] == [
        f"Answer region for {q.id}:" for q in key.questions
    ]
    assert [b.data for _, b in pairs] == list(crops.values())


def test_transcribe_prompts_never_leak_expected_answers(key: AnswerKey) -> None:
    for req in (
        prompts.transcribe_crops_request(key, {q.id: b"x" for q in key.questions}),
        prompts.transcribe_whole_page_request(key, [b"p1", b"p2"]),
    ):
        body = texts(req)
        assert "Newton" not in body  # Q1 answer
        assert "sunlit half" not in body  # Q8 model answer
        assert "States that the moon reflects" not in body  # Q8 criterion
        for q in key.questions:
            assert q.id in body
        assert "exactly" in req.system.lower()
        assert "crossed" in req.system.lower()


def test_whole_page_request_one_image_per_page_and_asks_for_bbox(key: AnswerKey) -> None:
    req = prompts.transcribe_whole_page_request(key, [b"p1", b"p2"])
    assert req.image_count == 2
    labels = [a.text for a, b in zip(req.parts, req.parts[1:], strict=False) if isinstance(b, ImagePart)]
    assert labels == ["Page 1:", "Page 2:"]
    assert "bbox" in req.system
    assert "page" in req.system


def test_schemas_are_json_schema_objects() -> None:
    assert prompts.TRANSCRIBE_SCHEMA["type"] == "object"
    assert "answers" in prompts.TRANSCRIBE_SCHEMA["required"]
    item = prompts.TRANSCRIBE_SCHEMA["properties"]["answers"]["items"]
    assert {"question_id", "text", "legible", "confidence"} <= set(item["required"])
    assert {"criteria", "confidence", "feedback"} <= set(prompts.RUBRIC_SCHEMA["required"])


# --------------------------------------------------------------------------
# Whole page
# --------------------------------------------------------------------------


def test_whole_page_blanks_header_on_every_page(key: AnswerKey) -> None:
    fp = FakeProvider([answers(*(ans(q.id) for q in key.questions))])
    Transcriber(fp).whole_page(key, [page(value=0), page(value=0)])
    imgs = [p for p in fp.requests[0].parts if isinstance(p, ImagePart)]
    assert len(imgs) == 2
    for im in imgs:
        dec = cv2.imdecode(np.frombuffer(im.data, np.uint8), cv2.IMREAD_GRAYSCALE)
        h = dec.shape[0]
        assert dec[: int(h * 0.10)].min() > 240  # header band blanked
        assert dec[int(h * 0.2) :].max() < 15  # rest untouched


def test_whole_page_normalises_messy_output(key: AnswerKey) -> None:
    fenced = """Sure! Here are the answers:
```json
{"answers": [
  {"question_id": "q1", "text": "  N ", "legible": true, "confidence": "0.9", "page": 1, "bbox": [0.1, 0.2, 0.5, 0.1],
   "extra": "ignored"},
  {"question_id": "Q2", "text": "?", "legible": true, "confidence": 0.97},
  {"question_id": "Q3", "text": "x = 3", "legible": true, "confidence": 1.7, "page": 2, "bbox": [0.9, 0.5, 0.3, 0.2]},
  {"question_id": "Q4", "text": "[blank]", "legible": true, "confidence": -0.3},
  {"question_id": "Q6", "text": "50 km/h", "legible": "false", "confidence": "high",
   "bbox": {"x": 0.1, "y": 0.1, "w": 0.2, "h": 0.1, "page": 1}},
  {"question_id": "Q7", "text": "H2O", "legible": true, "confidence": 0.8, "bbox": [0, 0, 0, 0]},
  {"question_id": "Q8", "text": "-", "legible": true, "confidence": 0.9, "bbox": [120, 340, 400, 80]},
  {"question_id": "Q99", "text": "stray", "legible": true, "confidence": 0.9}
], "comment": "extra top-level key"}
```"""
    fp = FakeProvider([fenced])
    got, usage, warnings = Transcriber(fp).whole_page(key, [page(), page()])
    assert list(got) == key.question_ids
    assert got["Q1"].text == "N"
    assert got["Q1"].confidence == pytest.approx(0.9)
    assert got["Q1"].bbox == BBox(x=0.1, y=0.2, w=0.5, h=0.1, page=0)
    assert got["Q2"].text == "" and got["Q2"].confidence == pytest.approx(0.97)
    assert got["Q3"].confidence == 1.0
    assert got["Q3"].bbox is not None and got["Q3"].bbox.page == 1
    assert got["Q3"].bbox.x == pytest.approx(0.9) and got["Q3"].bbox.w == pytest.approx(0.1)  # clipped into page
    assert got["Q4"].text == "" and got["Q4"].confidence == 0.0
    assert got["Q6"].legible is False and got["Q6"].confidence == 0.0
    assert got["Q6"].bbox == BBox(x=0.1, y=0.1, w=0.2, h=0.1, page=0)
    assert got["Q7"].bbox is None  # degenerate
    assert got["Q8"].text == "" and got["Q8"].bbox is None  # pixel coordinates are not normalised
    assert got["Q5"].text == "" and got["Q5"].confidence == 0.0  # missing → blank, unsure
    assert usage.calls == 1
    assert any("model returned no answer for Q5" in w for w in warnings)
    assert any("Q99" in w for w in warnings)
    assert "Q99" not in got


def test_whole_page_accepts_answers_keyed_by_id_and_merges_continuations(key: AnswerKey) -> None:
    reply = {"answers": {"Q1": {"text": "Newton", "confidence": 0.9, "legible": True}}}
    got, _, _ = Transcriber(FakeProvider([reply])).whole_page(key, [page()])
    assert got["Q1"].text == "Newton"

    split = answers(
        ans("Q4", "Plants use light", 0.9, page=1, bbox=[0.1, 0.8, 0.8, 0.15]),
        ans("Q4", "and water", 0.7, page=2, bbox=[0.1, 0.1, 0.8, 0.1]),
    )
    got, _, _ = Transcriber(FakeProvider([split])).whole_page(key, [page(), page()])
    assert got["Q4"].text == "Plants use light\nand water"
    assert got["Q4"].confidence == pytest.approx(0.7)
    assert got["Q4"].bbox is not None and got["Q4"].bbox.page == 0


def test_bbox_without_page_only_trusted_on_single_page_scripts(key: AnswerKey) -> None:
    reply = answers(ans("Q1", "N", 0.9, bbox=[0.1, 0.1, 0.2, 0.1]))
    one, _, _ = Transcriber(FakeProvider([reply])).whole_page(key, [page()])
    assert one["Q1"].bbox == BBox(x=0.1, y=0.1, w=0.2, h=0.1, page=0)
    two, _, _ = Transcriber(FakeProvider([reply])).whole_page(key, [page(), page()])
    assert two["Q1"].bbox is None  # which page? unknown → no box rather than a box on the wrong page
    assert two["Q1"].text == "N"


def test_whole_page_rejects_unusable_reply(key: AnswerKey) -> None:
    with pytest.raises(ProviderError):
        Transcriber(FakeProvider([{"nothing": "here"}])).whole_page(key, [page()])


def test_provider_failure_propagates(key: AnswerKey) -> None:
    fp = FakeProvider([], error=RetryableProviderError("timeout"))
    with pytest.raises(RetryableProviderError):
        Transcriber(fp).whole_page(key, [page()])


def test_illegible_marker_text_becomes_illegible_blank(key: AnswerKey) -> None:
    got, _, _ = Transcriber(FakeProvider([answers(ans("Q1", "[illegible]", 0.2))])).whole_page(key, [page()])
    assert got["Q1"].text == "" and got["Q1"].legible is False


def test_notes_are_kept(key: AnswerKey) -> None:
    reply = answers(ans("Q3", "x = 3", 0.9, notes="crossed out: x = 8"))
    got, _, _ = Transcriber(FakeProvider([reply])).whole_page(key, [page()])
    assert got["Q3"].notes == "crossed out: x = 8"


# --------------------------------------------------------------------------
# Crops
# --------------------------------------------------------------------------


def test_crops_uses_given_bboxes_not_the_models(key: AnswerKey) -> None:
    crops = {"Q1": page(200, 1000), "Q2": page(200, 1000)}
    boxes = {"Q1": BBox(x=0.1, y=0.2, w=0.8, h=0.1, page=0), "Q2": BBox(x=0.1, y=0.4, w=0.8, h=0.1, page=1)}
    reply = answers(ans("Q1", "N", 0.9, bbox=[0.5, 0.5, 0.1, 0.1]), ans("Q2", "B", 0.8))
    fp = FakeProvider([reply])
    got, usage, warnings = Transcriber(fp).crops(key, crops, boxes)
    req = fp.requests[0]
    assert req.image_count == 2
    assert got["Q1"].bbox == boxes["Q1"] and got["Q2"].bbox == boxes["Q2"]
    assert got["Q1"].text == "N"
    # Questions without a crop are blank and flagged by a warning.
    assert got["Q8"].text == "" and got["Q8"].confidence == 0.0
    assert any("Q8" in w for w in warnings)
    assert usage.calls == 1


def test_replay_key_survives_reencoded_images(key: AnswerKey, tmp_path: Path) -> None:
    from scriptmark.llm.caching import CachingProvider

    reply = answers(*[ans(q.id, "x", page=1) for q in key.questions])
    recorder = CachingProvider(FakeProvider([reply]), tmp_path, mode="write")
    Transcriber(recorder).whole_page(key, [page(value=255)], source_digest="abc")
    replay = CachingProvider(None, tmp_path, mode="replay")
    # Slightly different pixels -> different JPEG bytes, same logical request.
    out, _, _ = Transcriber(replay).whole_page(key, [page(value=250)], source_digest="abc")
    assert set(out) == set(key.question_ids)
    with pytest.raises(ProviderError):
        Transcriber(replay).whole_page(key, [page(value=250)], source_digest="other")
    with pytest.raises(ProviderError):  # no digest -> byte-hash key -> miss
        Transcriber(replay).whole_page(key, [page(value=250)])


def test_crops_replay_key_and_prompt_version(key: AnswerKey) -> None:
    crops = {q.id: b"j" for q in key.questions}
    r1 = prompts.transcribe_crops_request(key, crops, replay_key="k")
    assert r1.metadata["replay_key"] == "k" and r1.metadata["step"] == "transcribe"
    assert "replay_key" not in prompts.transcribe_crops_request(key, crops).metadata
    assert prompts.PROMPT_VERSION == "2026-12-25.1"
    assert r1 == prompts.transcribe_crops_request(key, crops)  # metadata not compared
