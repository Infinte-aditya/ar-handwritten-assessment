"""Decide which suggested marks a teacher must look at, and say why in plain words."""

from __future__ import annotations

from scriptmark.models import QuestionGrade
from scriptmark.pipeline.grade import MODEL_ERROR_PREFIX

PARTIAL_RUBRIC_THRESHOLD = 0.85

ILLEGIBLE = "The handwriting could not be read clearly."
BLANK_UNSURE = "The answer looks blank, but the reader was not sure — check the page."
PARTIAL_RUBRIC = "Partial credit on an open answer — please check the mark."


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
    if not t.legible:
        computed.append(ILLEGIBLE)
    if t.is_blank:
        if t.confidence < transcription_threshold:
            computed.append(BLANK_UNSURE)
    elif t.confidence < transcription_threshold:
        computed.append(f"Low confidence reading the handwriting ({_pct(t.confidence)}).")
    # Marking confidence is only its own reason when it is lower than the reading confidence (rules grades copy
    # the reading confidence, so this fires only for the model's own doubt), and not when the model failed.
    if not has_model_error and grade.confidence < grade_threshold and grade.confidence < t.confidence:
        computed.append(f"Low confidence in the suggested mark ({_pct(grade.confidence)}).")
    if (
        not has_model_error
        and grade.scheme == "rubric"
        and grade.status == "partial"
        and grade.confidence < PARTIAL_RUBRIC_THRESHOLD
    ):
        computed.append(PARTIAL_RUBRIC)
    for reason in computed:
        if reason not in reasons:
            reasons.append(reason)
    return grade.model_copy(update={"needs_review": bool(reasons), "review_reasons": reasons})
