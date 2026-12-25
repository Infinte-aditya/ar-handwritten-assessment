"""Shared builders for constructing models directly in tests."""

from __future__ import annotations

from scriptmark.models import (
    AnswerKey,
    BBox,
    ExactQuestion,
    Override,
    QuestionGrade,
    ScriptResult,
    Transcription,
    Usage,
)


def make_key(marks: tuple[float, ...] = (2.0, 3.0), title: str = "Test paper") -> AnswerKey:
    """Key with exact questions ``1..n`` worth ``marks``."""
    qs = [ExactQuestion(id=str(i + 1), prompt=f"Prompt {i + 1}", marks=m, answer="x") for i, m in enumerate(marks)]
    return AnswerKey(title=title, questions=qs)


def make_grade(
    qid: str,
    awarded: float,
    max_marks: float,
    *,
    text: str = "ans",
    needs_review: bool = False,
    confidence: float = 0.9,
    bbox: BBox | None = None,
    feedback: list[str] | None = None,
) -> QuestionGrade:
    return QuestionGrade(
        question_id=qid,
        scheme="exact",
        transcription=Transcription(question_id=qid, text=text, confidence=confidence, bbox=bbox),
        awarded=awarded,
        max_marks=max_marks,
        confidence=confidence,
        feedback=feedback or [],
        source="rules",
        needs_review=needs_review,
    )


def make_result(
    key: AnswerKey,
    awarded: list[float],
    *,
    student: str = "",
    script_id: str | None = None,
    overrides: dict[str, Override] | None = None,
    texts: list[str] | None = None,
    pages: list[str] | None = None,
    cost: float = 0.0,
    needs_review: set[str] | None = None,
    bboxes: dict[str, BBox] | None = None,
) -> ScriptResult:
    grades = [
        make_grade(
            q.id,
            a,
            q.marks,
            text=(texts[i] if texts else f"answer {q.id}"),
            needs_review=q.id in (needs_review or set()),
            bbox=(bboxes or {}).get(q.id),
        )
        for i, (q, a) in enumerate(zip(key.questions, awarded, strict=True))
    ]
    kwargs: dict[str, object] = {"script_id": script_id} if script_id else {}
    return ScriptResult(
        student_ref=student,
        key_title=key.title,
        key_fingerprint=key.fingerprint(),
        mode="whole_page",
        pages=pages or [],
        grades=grades,
        overrides=overrides or {},
        usage=Usage(cost_usd=cost, calls=1, latency_ms=100),
        model="test-model",
        **kwargs,  # type: ignore[arg-type]
    )
