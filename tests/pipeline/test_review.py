"""needs_review flags from confidences, legibility, blanks, errors and partial rubric credit."""

from __future__ import annotations

from scriptmark.models import GradeSource, QuestionGrade, Scheme, Transcription
from scriptmark.pipeline.review import apply_review_flags


def grade(
    *,
    text: str = "answer",
    t_conf: float = 0.95,
    legible: bool = True,
    conf: float | None = None,
    awarded: float = 2.0,
    max_marks: float = 2.0,
    scheme: Scheme = "exact",
    source: GradeSource = "rules",
    reasons: list[str] | None = None,
) -> QuestionGrade:
    return QuestionGrade(
        question_id="Q1",
        scheme=scheme,
        transcription=Transcription(question_id="Q1", text=text, confidence=t_conf, legible=legible),
        awarded=awarded,
        max_marks=max_marks,
        confidence=t_conf if conf is None else conf,
        source=source,
        needs_review=bool(reasons),
        review_reasons=reasons or [],
    )


def test_confident_grade_not_flagged() -> None:
    g = apply_review_flags(grade())
    assert not g.needs_review and g.review_reasons == []


def test_low_transcription_confidence() -> None:
    g = apply_review_flags(grade(t_conf=0.6))
    assert g.needs_review
    assert len(g.review_reasons) == 1  # one reason, not also "low grade confidence" for the same cause
    assert "handwriting" in g.review_reasons[0].lower()


def test_low_model_grade_confidence() -> None:
    g = apply_review_flags(grade(scheme="rubric", source="model", conf=0.5, awarded=2, max_marks=2))
    assert g.needs_review
    assert any("mark" in r.lower() for r in g.review_reasons)


def test_illegible_flagged() -> None:
    g = apply_review_flags(grade(legible=False))
    assert g.needs_review and any("read" in r.lower() for r in g.review_reasons)


def test_blank_confident_not_flagged_blank_unsure_flagged() -> None:
    assert not apply_review_flags(grade(text="", t_conf=0.9, awarded=0)).needs_review
    g = apply_review_flags(grade(text="", t_conf=0.4, awarded=0))
    assert g.needs_review
    assert len(g.review_reasons) == 1 and "blank" in g.review_reasons[0].lower()


def test_model_error_kept() -> None:
    g = apply_review_flags(grade(scheme="rubric", source="model", conf=0.0, awarded=0, reasons=["model error: boom"]))
    assert g.needs_review
    assert g.review_reasons == ["model error: boom"]


def test_partial_rubric_credit_with_moderate_confidence() -> None:
    kw = {"scheme": "rubric", "source": "model", "awarded": 1.5, "max_marks": 4.0}
    flagged = apply_review_flags(grade(conf=0.8, **kw))  # type: ignore[arg-type]
    assert flagged.needs_review and any("partial" in r.lower() for r in flagged.review_reasons)
    assert not apply_review_flags(grade(conf=0.9, **kw)).needs_review  # type: ignore[arg-type]
    # Partial credit from deterministic rules is not flagged for that reason.
    assert not apply_review_flags(grade(conf=0.8, scheme="keywords", awarded=3, max_marks=5)).needs_review


def test_idempotent_and_returns_copy() -> None:
    original = grade(t_conf=0.5)
    once = apply_review_flags(original)
    twice = apply_review_flags(once)
    assert once.review_reasons == twice.review_reasons
    assert not original.needs_review


def test_custom_thresholds() -> None:
    assert not apply_review_flags(grade(t_conf=0.6), transcription_threshold=0.5, grade_threshold=0.5).needs_review
    g = grade(scheme="rubric", source="model", conf=0.75)
    assert apply_review_flags(g, grade_threshold=0.8).needs_review
    assert not apply_review_flags(g).needs_review
