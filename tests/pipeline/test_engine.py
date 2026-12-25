"""GradingEngine end to end with a fake provider and synthetic page images."""

from __future__ import annotations

import random
import re
import threading
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pytest

import scriptmark
from fakes import CALL_USAGE, FakeProvider
from imaging._synth import photo, to_bgr
from scriptmark.imaging.sheets import generate_layouts, render_sheet
from scriptmark.key import load_key
from scriptmark.llm.base import LLMRequest, RetryableProviderError, TextPart
from scriptmark.models import AnswerKey, Override, RubricQuestion
from scriptmark.pipeline import EngineError, EngineSettings, GradingEngine
from scriptmark.rules import grade_rule, supports_rules

DEMO_KEY = Path(__file__).resolve().parents[2] / "demo" / "keys" / "science_quiz.json"

FULL = {
    "Q1": "N",
    "Q2": "B",
    "Q3": "2x + 5 = 11\n2x = 6\nx = 3",
    "Q4": "Plants use sunlight, carbon dioxide and water to make glucose and release oxygen.",
    "Q5": "2",
    "Q6": "50 km/h",
    "Q7": "H2O",
    "Q8": "The moon reflects light from the sun. Half is always lit and we see more or less of it as it orbits.",
}


@pytest.fixture(scope="module")
def key() -> AnswerKey:
    return load_key(DEMO_KEY)


@pytest.fixture(scope="module")
def sheet_pngs(key: AnswerKey, tmp_path_factory: pytest.TempPathFactory) -> list[Path]:
    """The demo key's 2 template pages, rendered and saved as PNG files."""
    out = tmp_path_factory.mktemp("sheets")
    paths = []
    for layout in generate_layouts(key):
        p = out / f"page_{layout.page_index + 1}.png"
        cv2.imwrite(str(p), to_bgr(render_sheet(key, layout)))
        paths.append(p)
    return paths


@pytest.fixture(scope="module")
def blank_png(tmp_path_factory: pytest.TempPathFactory) -> Path:
    p = tmp_path_factory.mktemp("paper") / "blank.png"
    cv2.imwrite(str(p), np.full((1600, 1200, 3), 250, np.uint8))
    return p


def requested_ids(req: LLMRequest, key: AnswerKey) -> list[str]:
    labels = [p.text for p in req.parts if isinstance(p, TextPart)]
    crop_ids = [m.group(1) for t in labels if (m := re.fullmatch(r"Answer region for (.+):", t))]
    return crop_ids or key.question_ids


def responder(
    key: AnswerKey, texts: dict[str, str] | None = None, *, conf: float = 0.95, rubric: dict[str, Any] | None = None
) -> Callable[[LLMRequest], dict[str, Any]]:
    texts = FULL if texts is None else texts

    def reply(req: LLMRequest) -> dict[str, Any]:
        if req.schema_name == "rubric_grade":
            return rubric or {
                "criteria": [
                    {"criterion_id": c, "awarded": m, "evidence": "..."} for c, m in (("c1", 1), ("c2", 1), ("c3", 2))
                ],
                "confidence": 0.9,
                "feedback": "Well explained.",
            }
        return {
            "answers": [
                {
                    "question_id": q,
                    "text": texts.get(q, ""),
                    "legible": True,
                    "confidence": conf,
                    "page": 1,
                    "bbox": [0.1, 0.2, 0.6, 0.1],
                }
                for q in requested_ids(req, key)
            ]
        }

    return reply


# --------------------------------------------------------------------------
# Mode selection and requests
# --------------------------------------------------------------------------


def test_auto_picks_template_for_rendered_sheets(key: AnswerKey, sheet_pngs: list[Path]) -> None:
    fp = FakeProvider(responder(key))
    result = GradingEngine(fp).grade_script(key, sheet_pngs, student_ref="Asha")
    assert result.mode == "template"
    (treq,) = fp.by_schema("transcription")
    assert treq.image_count == len(key.questions)  # one crop per question, never the name box
    labels = [p.text for p in treq.parts if isinstance(p, TextPart) and p.text.startswith("Answer region")]
    assert labels == [f"Answer region for {q}:" for q in key.question_ids]
    assert "Asha" not in "\n".join(p.text for r in fp.requests for p in r.parts if isinstance(p, TextPart))
    assert [g.question_id for g in result.grades] == key.question_ids
    assert result.final_total == key.total_marks
    assert result.warnings == []
    assert result.student_ref == "Asha"
    assert result.pages == [str(p) for p in sheet_pngs]
    assert result.model == "fake-1" and result.engine_version == scriptmark.__version__
    assert result.key_fingerprint == key.fingerprint() and result.key_title == key.title
    # 1 transcription call + 1 rubric call, usage summed.
    assert result.usage.calls == 2
    assert result.usage.input_tokens == 2 * CALL_USAGE.input_tokens
    assert result.usage.cost_usd == pytest.approx(2 * CALL_USAGE.cost_usd)


def test_template_bboxes_follow_upload_order(key: AnswerKey, sheet_pngs: list[Path]) -> None:
    fp = FakeProvider(responder(key))
    result = GradingEngine(fp).grade_script(key, list(reversed(sheet_pngs)))
    q1, q8 = result.grade("Q1").transcription.bbox, result.grade("Q8").transcription.bbox
    assert q1 is not None and q8 is not None
    assert q8.page == 0 and q1.page == 1  # page 2 of the sheet was uploaded first
    layout = generate_layouts(key)[0]
    expected = layout.bbox("Q1")
    assert q1.x == pytest.approx(expected.x, abs=0.01) and q1.y == pytest.approx(expected.y, abs=0.01)
    assert q1.w == pytest.approx(expected.w, abs=0.01) and q1.h == pytest.approx(expected.h, abs=0.01)


def test_template_bbox_is_in_photo_coordinates(key: AnswerKey, tmp_path: Path) -> None:
    layouts = generate_layouts(key)
    paths = []
    for layout in layouts:
        p = tmp_path / f"photo_{layout.page_index}.jpg"
        cv2.imwrite(str(p), photo(to_bgr(render_sheet(key, layout)), jitter=0.03, seed=layout.page_index + 3))
        paths.append(p)
    result = GradingEngine(FakeProvider(responder(key))).grade_script(key, paths)
    assert result.mode == "template"
    box = result.grade("Q1").transcription.bbox
    assert box is not None
    canonical = layouts[0].bbox("Q1")
    # The sheet covers ~75% of the photo's width, centred, so the box is narrower than on the canonical page.
    assert box.w < canonical.w * 0.9
    assert 0.05 < box.x < 0.3


def test_auto_picks_whole_page_for_plain_paper(key: AnswerKey, blank_png: Path) -> None:
    fp = FakeProvider(responder(key))
    result = GradingEngine(fp).grade_script(key, [blank_png, blank_png.read_bytes()])
    assert result.mode == "whole_page"
    (treq,) = fp.by_schema("transcription")
    assert treq.image_count == 2
    assert result.pages == [str(blank_png)]  # bytes are not stored
    assert result.grade("Q1").transcription.bbox is not None


def test_mixed_pages_fall_back_to_whole_page_with_warning(
    key: AnswerKey, sheet_pngs: list[Path], blank_png: Path
) -> None:
    fp = FakeProvider(responder(key))
    result = GradingEngine(fp).grade_script(key, [sheet_pngs[0], blank_png])
    assert result.mode == "whole_page"
    assert fp.by_schema("transcription")[0].image_count == 2
    assert any("Page 2" in w and "not recognised" in w for w in result.warnings)


def test_template_mode_required_but_not_detected(key: AnswerKey, blank_png: Path) -> None:
    fp = FakeProvider(responder(key))
    with pytest.raises(EngineError, match="Page 1"):
        GradingEngine(fp).grade_script(key, [blank_png], mode="template")
    assert fp.requests == []


def test_whole_page_mode_forced_on_sheet(key: AnswerKey, sheet_pngs: list[Path]) -> None:
    fp = FakeProvider(responder(key))
    result = GradingEngine(fp).grade_script(key, sheet_pngs, mode="whole_page")
    assert result.mode == "whole_page"
    assert fp.by_schema("transcription")[0].image_count == 2


def test_missing_template_page_flags_its_questions(key: AnswerKey, sheet_pngs: list[Path]) -> None:
    fp = FakeProvider(responder(key))
    result = GradingEngine(fp).grade_script(key, [sheet_pngs[0]])
    assert result.mode == "template"
    q8 = result.grade("Q8")
    assert q8.transcription.text == "" and q8.needs_review
    assert any("Q8" in w for w in result.warnings)
    assert fp.by_schema("rubric_grade") == []


def test_unreadable_page_raises_engine_error(key: AnswerKey) -> None:
    with pytest.raises(EngineError, match="Page 1"):
        GradingEngine(FakeProvider([])).grade_script(key, [b"not an image"])
    with pytest.raises(EngineError):
        GradingEngine(FakeProvider([])).grade_script(key, [])


# --------------------------------------------------------------------------
# Grading behaviour
# --------------------------------------------------------------------------


def test_messy_whole_page_reply_normalised(key: AnswerKey, blank_png: Path) -> None:
    raw = (
        "```json\n"
        '{"answers": [{"question_id": "Q1", "text": "N", "legible": true, "confidence": "0.9", "note": 1},'
        '{"question_id": "Q3", "text": "x = 3", "legible": true, "confidence": 3}], "x": 1}\n```'
    )
    fp = FakeProvider([raw])
    result = GradingEngine(fp).grade_script(key, [blank_png])
    assert result.grade("Q1").awarded == 2 and result.grade("Q1").confidence == pytest.approx(0.9)
    assert result.grade("Q3").confidence == 1.0
    missing = result.grade("Q5")
    assert missing.awarded == 0 and missing.needs_review
    assert any("no answer for" in w and "Q5" in w for w in result.warnings)
    assert fp.by_schema("rubric_grade") == []  # Q8 missing → blank → no rubric call


def test_blank_answers_score_zero_without_rubric_call(key: AnswerKey, blank_png: Path) -> None:
    texts = {**FULL, "Q8": "?", "Q4": ""}
    fp = FakeProvider(responder(key, texts, conf=0.95))
    result = GradingEngine(fp).grade_script(key, [blank_png])
    assert fp.by_schema("rubric_grade") == []
    assert result.grade("Q8").awarded == 0 and result.grade("Q4").awarded == 0
    assert not result.grade("Q8").needs_review  # the model was sure it was blank
    assert result.final_total == key.total_marks - 9


def test_blank_but_unsure_is_flagged(key: AnswerKey, blank_png: Path) -> None:
    fp = FakeProvider(responder(key, {**FULL, "Q8": ""}, conf=0.5))
    result = GradingEngine(fp).grade_script(key, [blank_png])
    assert result.grade("Q8").needs_review


def test_transcription_failure_returns_flagged_result(key: AnswerKey, sheet_pngs: list[Path]) -> None:
    fp = FakeProvider([], error=RetryableProviderError("429 Too Many Requests"))
    result = GradingEngine(fp).grade_script(key, sheet_pngs)
    assert len(result.grades) == len(key.questions)
    assert all(g.needs_review and g.awarded == 0 for g in result.grades)
    assert all(any(r.startswith("model error: ") for r in g.review_reasons) for g in result.grades)
    assert result.warnings and "429" in " ".join(result.warnings)
    assert len(fp.requests) == 1  # no rubric calls after the transcription failed


def test_rubric_failure_mid_batch_only_flags_that_question(key: AnswerKey, blank_png: Path) -> None:
    def reply(req: LLMRequest) -> dict[str, Any]:
        if req.schema_name == "rubric_grade":
            raise RetryableProviderError("timeout")
        return responder(key)(req)

    result = GradingEngine(FakeProvider(reply)).grade_script(key, [blank_png])
    assert result.grade("Q8").needs_review and result.grade("Q8").awarded == 0
    assert not result.grade("Q1").needs_review
    assert any("Q8" in w for w in result.warnings)


def test_rubric_concurrency_keeps_key_order() -> None:
    key = AnswerKey.model_validate(
        {
            "title": "Essays",
            "questions": [
                {
                    "id": f"E{i}",
                    "scheme": "rubric",
                    "marks": 2,
                    "criteria": [{"id": "c", "description": "d", "marks": 2}],
                }
                for i in range(6)
            ],
        }
    )
    active = 0
    peak = 0
    lock = threading.Lock()

    def reply(req: LLMRequest) -> dict[str, Any]:
        nonlocal active, peak
        if req.schema_name != "rubric_grade":
            return {
                "answers": [
                    {"question_id": q.id, "text": f"essay {q.id}", "legible": True, "confidence": 0.9}
                    for q in key.questions
                ]
            }
        with lock:
            active += 1
            peak = max(peak, active)
        time.sleep(random.uniform(0.01, 0.05))
        with lock:
            active -= 1
        qid = next(p.text for p in req.parts if isinstance(p, TextPart)).split()[1]
        return {"criteria": [{"criterion_id": "c", "awarded": int(qid[1:]) % 3}], "confidence": 0.9, "feedback": qid}

    eng = GradingEngine(FakeProvider(reply), EngineSettings(max_concurrency=3))
    result = eng.grade_text(key, {q.id: f"essay {q.id}" for q in key.questions})
    assert [g.question_id for g in result.grades] == key.question_ids
    assert [g.feedback for g in result.grades] == [[q.id] for q in key.questions]
    assert 1 < peak <= 3


def test_progress_reports_phases(key: AnswerKey, sheet_pngs: list[Path]) -> None:
    calls: list[tuple[str, float]] = []
    GradingEngine(FakeProvider(responder(key))).grade_script(
        key, sheet_pngs, progress=lambda s, f: calls.append((s, f))
    )
    labels = [s for s, _ in calls]
    assert labels[0] == "Reading handwriting" and "Marking" in labels
    assert calls[-1] == ("Done", 1.0)
    fractions = [f for _, f in calls]
    assert fractions == sorted(fractions) and all(0 <= f <= 1 for f in fractions)


def test_progress_callback_errors_do_not_break_grading(key: AnswerKey, blank_png: Path) -> None:
    def bad(_: str, __: float) -> None:
        raise RuntimeError("UI went away")

    result = GradingEngine(FakeProvider(responder(key))).grade_script(key, [blank_png], progress=bad)
    assert result.final_total == key.total_marks


def test_concurrent_scripts_are_independent(key: AnswerKey, blank_png: Path) -> None:
    engine = GradingEngine(FakeProvider(responder(key)))
    results: dict[str, float] = {}

    def run(name: str) -> None:
        results[name] = engine.grade_script(key, [blank_png], student_ref=name).final_total

    threads = [threading.Thread(target=run, args=(f"s{i}",)) for i in range(4)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert results == {f"s{i}": key.total_marks for i in range(4)}


def test_settings_thresholds_are_used(key: AnswerKey, blank_png: Path) -> None:
    fp = FakeProvider(responder(key, conf=0.8))
    strict = GradingEngine(fp, EngineSettings(transcription_threshold=0.9)).grade_script(key, [blank_png])
    assert strict.grade("Q1").needs_review
    lenient = GradingEngine(fp).grade_script(key, [blank_png])
    assert not lenient.grade("Q1").needs_review


# --------------------------------------------------------------------------
# Regrade
# --------------------------------------------------------------------------


def test_regrade_keeps_changed_override_and_resets_approval(key: AnswerKey, blank_png: Path) -> None:
    fp = FakeProvider(responder(key, {**FULL, "Q1": "Nevton"}, conf=0.6))
    engine = GradingEngine(fp)
    result = engine.grade_script(key, [blank_png])
    assert result.grade("Q1").awarded == 0 and result.grade("Q1").needs_review
    old_bbox = result.grade("Q1").transcription.bbox
    result.overrides["Q1"] = Override(awarded=1.0, approved=True, comment="spelling slip")
    result.overrides["Q3"] = Override(awarded=None, approved=True)

    new = engine.regrade_question(key, result, "Q1", "Newton")
    g = new.grade("Q1")
    assert g.transcription.text == "Newton" and g.transcription.corrected_by_teacher
    assert g.transcription.confidence == 1.0 and g.transcription.bbox == old_bbox
    assert g.awarded == 2 and not g.needs_review
    ov = new.overrides["Q1"]
    assert ov.awarded == 1.0 and ov.approved is False and ov.comment == "spelling slip"
    assert new.overrides["Q3"].approved  # other questions untouched
    assert new.script_id == result.script_id
    # Original result unchanged.
    assert result.grade("Q1").transcription.text == "Nevton" and result.overrides["Q1"].approved


def test_regrade_drops_override_equal_to_old_suggestion(key: AnswerKey, blank_png: Path) -> None:
    engine = GradingEngine(FakeProvider(responder(key, {**FULL, "Q1": "Nevton"})))
    result = engine.grade_script(key, [blank_png])
    result.overrides["Q1"] = Override(awarded=0.0, approved=True)
    new = engine.regrade_question(key, result, "Q1", "N")
    assert "Q1" not in new.overrides
    assert new.final_mark("Q1") == 2


def test_regrade_rubric_calls_model_and_adds_usage(key: AnswerKey, blank_png: Path) -> None:
    fp = FakeProvider(responder(key))
    engine = GradingEngine(fp)
    result = engine.grade_script(key, [blank_png])
    before = len(fp.by_schema("rubric_grade"))
    new = engine.regrade_question(key, result, "Q8", "The moon reflects sunlight.")
    assert len(fp.by_schema("rubric_grade")) == before + 1
    assert new.usage.calls == result.usage.calls + 1
    assert new.grade("Q8").transcription.corrected_by_teacher


def test_regrade_unknown_question(key: AnswerKey, blank_png: Path) -> None:
    engine = GradingEngine(FakeProvider(responder(key)))
    result = engine.grade_script(key, [blank_png])
    with pytest.raises(EngineError):
        engine.regrade_question(key, result, "Q42", "x")


# --------------------------------------------------------------------------
# Typed answers
# --------------------------------------------------------------------------


def test_grade_text_matches_rules_totals(key: AnswerKey) -> None:
    typed = {"q1": "Newton", "Q2": "C", "q3": "3", "Q4": "light and water", "Q5": "two", "Q6": "49.8", "Q7": "CO2"}
    fp = FakeProvider([])
    result = GradingEngine(fp).grade_text(key, typed, student_ref="S1")
    expected = sum(
        grade_rule(q, typed.get(q.id, typed.get(q.id.lower(), ""))).awarded for q in key.questions if supports_rules(q)
    )
    assert result.final_total == expected
    assert result.mode == "whole_page" and result.student_ref == "S1" and result.pages == []
    assert all(g.transcription.confidence == 1.0 for g in result.grades)
    assert fp.requests == []  # Q8 unanswered → no rubric call
    assert isinstance(key.question("Q8"), RubricQuestion)
    assert not result.grade("Q8").needs_review


def test_grade_text_unknown_ids_warn(key: AnswerKey) -> None:
    result = GradingEngine(FakeProvider([])).grade_text(key, {"Q1": "N", "Q77": "?"})
    assert any("Q77" in w for w in result.warnings)
    assert result.final_total == 2
