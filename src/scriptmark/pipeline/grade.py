"""Per-question grading: deterministic rules where possible, the model only for rubric questions."""

from __future__ import annotations

import math
import re
from typing import Any

from scriptmark.llm.base import LLMRequest, Provider, ProviderError, ResponseFormatError
from scriptmark.models import EPS, CriterionResult, Question, QuestionGrade, RubricQuestion, Transcription, Usage
from scriptmark.pipeline import prompts
from scriptmark.pipeline.normalize import coerce_award, coerce_confidence, coerce_str
from scriptmark.rules import canonical, grade_rule, supports_rules

MODEL_ERROR_PREFIX = "model error: "
UNCERTAIN_CONFIDENCE = 0.5  # rules were unsure: below review.apply_review_flags' grade threshold
FINAL_ANSWER_DISAGREES = (
    "The circled/final answer and the rest of the answer would be marked differently — check which one the "
    "student meant."
)
AWARD_KEYS = ("awarded", "marks", "score", "points", "mark")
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


def _raw_award(entry: dict[str, Any]) -> Any:
    for k in AWARD_KEYS:
        if entry.get(k) is not None:
            return entry[k]
    return None


def parse_rubric(data: dict[str, Any], question: RubricQuestion) -> tuple[list[CriterionResult], float, str, list[str]]:
    """Normalise a rubric reply → ``(criteria, model confidence, feedback, review reasons)``.

    A criterion the model left out, or gave an unreadable award ("two"), is unmarked (0, and a review reason).
    A negative award, or one above the criterion's maximum, is clamped but also flagged.
    """
    entries = _criterion_entries(data)
    results: list[CriterionResult] = []
    unmarked: list[str] = []
    reasons: list[str] = []
    for c in question.criteria:
        entry = entries.get(c.id.casefold())
        raw = coerce_award(_raw_award(entry)) if entry is not None else None
        if raw is None:
            unmarked.append(c.id)
        elif raw > c.marks + EPS:
            reasons.append(f"The model gave {c.id} more than its maximum ({c.marks:g}); check the mark.")
        elif raw < -EPS:
            reasons.append(f"The model gave {c.id} a negative mark; check the mark.")
        results.append(
            CriterionResult(
                criterion_id=c.id,
                description=c.description,
                awarded=round_half(raw or 0.0, c.marks),
                max_marks=c.marks,
                evidence=coerce_str((entry or {}).get("evidence")),
            )
        )
    if len(unmarked) == len(question.criteria):
        raise ResponseFormatError("the model did not mark any of the rubric criteria")
    if unmarked:
        reasons.insert(0, f"The model did not mark criterion {', '.join(unmarked)}, so it was given 0.")
    return results, coerce_confidence(data.get("confidence")), coerce_str(data.get("feedback")), reasons


def _evidence_missing(criteria: list[CriterionResult], answer: str) -> list[str]:
    """Ids of criteria that earned marks on a quote that is not in the student's answer (a hallucination sign)."""
    haystack = canonical(answer)
    bad = []
    for c in criteria:
        if c.awarded <= 0 or not c.evidence.strip():
            continue
        fragments = [canonical(f) for f in re.split(r"\.{3}|\u2026", c.evidence)]
        if any(f and f not in haystack for f in fragments):
            bad.append(c.criterion_id)
    return bad


_FINAL_ANSWER_SCHEMES = frozenset({"numeric", "choice", "exact"})


def _rules_grade(question: Question, transcription: Transcription) -> QuestionGrade:
    text, final = transcription.text.strip(), transcription.final_answer.strip()
    use_final = bool(final) and bool(text) and question.scheme in _FINAL_ANSWER_SCHEMES
    rr = grade_rule(question, final if use_final else text)
    if use_final and canonical(final) != canonical(text):
        whole = grade_rule(question, text)
        if abs(whole.awarded - rr.awarded) > EPS:
            rr.uncertain.append(FINAL_ANSWER_DISAGREES)
    confidence = min(transcription.confidence, UNCERTAIN_CONFIDENCE) if rr.uncertain else transcription.confidence
    return QuestionGrade(
        question_id=question.id,
        scheme=question.scheme,
        transcription=transcription,
        awarded=min(rr.awarded, question.marks),
        max_marks=question.marks,
        confidence=confidence,
        feedback=[*rr.feedback, *(f"Check: {r}" for r in rr.uncertain)],
        criteria=rr.criteria,
        source="rules",
        needs_review=bool(rr.uncertain),
        review_reasons=list(rr.uncertain),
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


def _forget(provider: Provider, request: LLMRequest, error: ProviderError) -> None:
    """Drop a cached unusable reply so that grading again asks the model again."""
    invalidate = getattr(provider, "invalidate", None)
    if isinstance(error, ResponseFormatError) and callable(invalidate):
        invalidate(request)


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
    request = prompts.rubric_request(question, transcription.text)
    try:
        response = provider.complete_json(request)
    except ProviderError as e:
        _forget(provider, request, e)
        return model_error_grade(question, transcription, str(e) or type(e).__name__), Usage()
    try:
        criteria, model_conf, feedback, reasons = parse_rubric(response.data, question)
    except ProviderError as e:
        _forget(provider, request, e)
        return model_error_grade(question, transcription, str(e)), response.usage
    missing = _evidence_missing(criteria, transcription.text)
    if missing:
        reasons.append(f"The model's quoted evidence for {', '.join(missing)} isn't in the student's answer.")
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
