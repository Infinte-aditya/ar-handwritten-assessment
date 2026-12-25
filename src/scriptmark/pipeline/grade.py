"""Per-question grading: deterministic rules where possible, the model only for rubric questions."""

from __future__ import annotations

import math
import re
from typing import Any

from scriptmark.llm.base import Provider, ProviderError, ResponseFormatError
from scriptmark.models import CriterionResult, Question, QuestionGrade, RubricQuestion, Transcription, Usage
from scriptmark.pipeline import prompts
from scriptmark.pipeline.normalize import coerce_confidence, coerce_number, coerce_str
from scriptmark.rules import grade_rule, parse_number, supports_rules

MODEL_ERROR_PREFIX = "model error: "
MODEL_ERROR_FEEDBACK = "This answer could not be marked automatically; your teacher will mark it."


def round_half(value: float, maximum: float) -> float:
    """Round to the nearest 0.5 (halves round up) and clamp into ``[0, maximum]``."""
    return min(maximum, max(0.0, math.floor(value * 2 + 0.5) / 2))


def model_error_grade(question: Question, transcription: Transcription, message: str) -> QuestionGrade:
    """Zero mark, zero confidence, flagged: the teacher must mark this one."""
    return QuestionGrade(
        question_id=question.id,
        scheme=question.scheme,
        transcription=transcription,
        awarded=0.0,
        max_marks=question.marks,
        confidence=0.0,
        feedback=[MODEL_ERROR_FEEDBACK],
        source="model",
        needs_review=True,
        review_reasons=[f"{MODEL_ERROR_PREFIX}{message}"],
    )


def _criterion_entries(data: dict[str, Any]) -> dict[str, dict[str, Any]]:
    raw = data.get("criteria")
    out: dict[str, dict[str, Any]] = {}
    if isinstance(raw, list):
        for item in raw:
            if isinstance(item, dict):
                cid = item.get("criterion_id", item.get("id", item.get("criterion")))
                if cid is not None:
                    out.setdefault(str(cid).strip().casefold(), item)
    elif isinstance(raw, dict):
        for cid, item in raw.items():
            out.setdefault(str(cid).strip().casefold(), item if isinstance(item, dict) else {"awarded": item})
    else:
        raise ResponseFormatError("the model's reply did not contain a 'criteria' list")
    return out


def parse_rubric(data: dict[str, Any], question: RubricQuestion) -> tuple[list[CriterionResult], float, str, list[str]]:
    """Normalise a rubric reply → ``(criteria, model confidence, feedback, ids the model did not mark)``."""
    entries = _criterion_entries(data)
    results: list[CriterionResult] = []
    unmarked: list[str] = []
    for c in question.criteria:
        entry = entries.get(c.id.casefold())
        if entry is None:
            unmarked.append(c.id)
            entry = {}
        raw = coerce_number(entry.get("awarded", entry.get("marks", entry.get("score"))))
        results.append(
            CriterionResult(
                criterion_id=c.id,
                description=c.description,
                awarded=round_half(raw or 0.0, c.marks),
                max_marks=c.marks,
                evidence=coerce_str(entry.get("evidence")),
            )
        )
    if len(unmarked) == len(question.criteria):
        raise ResponseFormatError("the model did not mark any of the rubric criteria")
    return results, coerce_confidence(data.get("confidence")), coerce_str(data.get("feedback")), unmarked


_ANSWER_LINE = re.compile(r"^\s*(?:final\s+)?ans(?:wer)?\b", re.IGNORECASE)


def final_answer(text: str) -> str:
    """The student's final numeric answer from shown working, as a teacher would read it.

    Uses an explicit "Ans:" line if there is one, else the last line containing a number, and takes what follows
    the last "=" (``"2x = 6\nx = 3"`` → ``"3"``). Falls back to the whole text when no number is found.
    """
    lines = [ln for ln in text.splitlines() if ln.strip()]
    marked = [ln for ln in lines if _ANSWER_LINE.match(ln)]
    with_numbers = [ln for ln in lines if parse_number(ln) is not None]
    line = (marked or with_numbers or [""])[-1]
    candidate = line.rsplit("=", 1)[-1]
    return candidate if parse_number(candidate) is not None else text


def _rules_grade(question: Question, transcription: Transcription) -> QuestionGrade:
    answer = final_answer(transcription.text) if question.scheme == "numeric" else transcription.text
    rr = grade_rule(question, answer)
    return QuestionGrade(
        question_id=question.id,
        scheme=question.scheme,
        transcription=transcription,
        awarded=min(rr.awarded, question.marks),
        max_marks=question.marks,
        confidence=transcription.confidence,
        feedback=rr.feedback,
        criteria=rr.criteria,
        source="rules",
    )


def _blank_rubric_grade(question: RubricQuestion, transcription: Transcription) -> QuestionGrade:
    return QuestionGrade(
        question_id=question.id,
        scheme=question.scheme,
        transcription=transcription,
        awarded=0.0,
        max_marks=question.marks,
        confidence=transcription.confidence,
        feedback=["No answer given."],
        criteria=[
            CriterionResult(criterion_id=c.id, description=c.description, awarded=0.0, max_marks=c.marks)
            for c in question.criteria
        ],
        source="rules",
    )


def grade_question(
    question: Question, transcription: Transcription, provider: Provider | None
) -> tuple[QuestionGrade, Usage]:
    """Grade one transcribed answer. Never raises for model problems: they become a flagged zero."""
    if supports_rules(question):
        return _rules_grade(question, transcription), Usage()
    if not isinstance(question, RubricQuestion):  # pragma: no cover - every non-rule scheme is rubric
        raise TypeError(f"unsupported scheme {question.scheme!r}")
    if transcription.is_blank:
        return _blank_rubric_grade(question, transcription), Usage()
    if provider is None:
        return model_error_grade(question, transcription, "no model is configured for rubric marking"), Usage()
    try:
        response = provider.complete_json(prompts.rubric_request(question, transcription.text))
    except ProviderError as e:
        return model_error_grade(question, transcription, str(e) or type(e).__name__), Usage()
    try:
        criteria, model_conf, feedback, unmarked = parse_rubric(response.data, question)
    except ProviderError as e:
        return model_error_grade(question, transcription, str(e)), response.usage
    reasons = []
    if unmarked:
        reasons.append(f"The model did not mark criterion {', '.join(unmarked)}, so it was given 0.")
    grade = QuestionGrade(
        question_id=question.id,
        scheme=question.scheme,
        transcription=transcription,
        awarded=min(question.marks, round(sum(c.awarded for c in criteria), 4)),
        max_marks=question.marks,
        confidence=min(transcription.confidence, model_conf),
        feedback=[feedback] if feedback else [],
        criteria=criteria,
        source="model",
        needs_review=bool(reasons),
        review_reasons=reasons,
    )
    return grade, response.usage
