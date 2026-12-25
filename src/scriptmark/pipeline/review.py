"""Decide which suggested marks a teacher must look at, and say why in plain words."""

from __future__ import annotations

from scriptmark.models import QuestionGrade
from scriptmark.pipeline.grade import MODEL_ERROR_PREFIX
from scriptmark.pipeline.normalize import MERGED_NOTE

PARTIAL_RUBRIC_THRESHOLD = 0.85

ILLEGIBLE = "The handwriting could not be read clearly."
BLANK_UNSURE = "The answer looks blank, but the reader was not sure — check the page."
PARTIAL_RUBRIC = "Partial credit on an open answer — please check the mark."
ZERO_RUBRIC = "No credit for a written answer — please check the mark."
MERGED_PARTS = "The reader found more than one piece for this answer and joined them — check the answer is complete."


def _pct(value: float) -> str:
    return f"{value:.0%}"


def apply_review_flags(
    grade: QuestionGrade, *, transcription_threshold: float = 0.75, grade_threshold: float = 0.70
) -> QuestionGrade:
    """Return a copy with ``needs_review``/``review_reasons`` set. Existing reasons are kept; idempotent."""
    t = grade.transcription
    reasons = list(grade.review_reasons)
    has_model_error = any(r.startswith(MODEL_ERROR_PREFIX) for r in reasons)
    computed: list[str] = []
    reading_doubt = t.confidence < transcription_threshold
    if not t.legible:
        computed.append(ILLEGIBLE)
    if t.is_blank:
        if reading_doubt:
            computed.append(BLANK_UNSURE)
    elif reading_doubt:
        computed.append(f"Low confidence reading the handwriting ({_pct(t.confidence)}).")
    if MERGED_NOTE in t.notes and not t.corrected_by_teacher:
        computed.append(MERGED_PARTS)
    # A low marking confidence is its own reason, except when it is only the reading doubt copied over (rules
    # grades reuse the reading confidence) which has already been reported; and not when the model failed.
    same_cause = reading_doubt and grade.confidence >= t.confidence
    if not has_model_error and grade.confidence < grade_threshold and not same_cause:
        computed.append(f"Low confidence in the suggested mark ({_pct(grade.confidence)}).")
    if not has_model_error and grade.scheme == "rubric" and grade.confidence < PARTIAL_RUBRIC_THRESHOLD:
        if grade.status == "partial":
            computed.append(PARTIAL_RUBRIC)
        elif grade.status == "zero" and not t.is_blank:
            computed.append(ZERO_RUBRIC)
    for reason in computed:
        if reason not in reasons:
            reasons.append(reason)
    return grade.model_copy(update={"needs_review": bool(reasons), "review_reasons": reasons})
