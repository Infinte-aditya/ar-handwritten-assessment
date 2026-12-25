"""Deterministic grading rules for exact, numeric, choice and keywords questions."""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass, field
from typing import Any

from scriptmark.models import (
    ChoiceQuestion,
    CriterionResult,
    ExactQuestion,
    KeywordsQuestion,
    NumericQuestion,
    Question,
)

NUMBER_RE = re.compile(r"-?\d+(?:\.\d+)?(?:\s*/\s*-?\d+)?", re.ASCII)


def canonical(text: Any) -> str:
    """Normalise text for comparison: unicode, case, labels, punctuation, spaces."""
    s = unicodedata.normalize("NFKC", str(text if text is not None else ""))
    s = s.casefold().strip()
    s = re.sub(r"^(?:ans(?:wer)?|sol(?:ution)?)\s*[:\-.]\s*", "", s)
    s = re.sub(r"[^0-9a-z/+\-=*. ]+", " ", s)
    s = re.sub(r"\s+", " ", s)
    return s.strip(" .")


def mentions(text: str, keyword: str) -> bool:
    """True when the canonical keyword appears as a whole word/phrase in text."""
    kw = canonical(keyword)
    if not kw:
        return False
    return re.search(rf"(?<!\w){re.escape(kw)}(?!\w)", text) is not None


def parse_number(text: Any) -> float | None:
    """Extract the first number from an answer (supports decimals and fractions)."""
    raw = unicodedata.normalize("NFKC", str(text if text is not None else "")).strip()
    match = NUMBER_RE.search(raw)
    if not match:
        return None
    token = re.sub(r"\s+", "", match.group(0))
    try:
        if "/" in token:
            num, den = token.split("/", 1)
            den_val = float(den)
            if den_val == 0:
                return None
            return float(num) / den_val
        return float(token)
    except ValueError:
        return None


def fmt_mark(value: float) -> str:
    """Format a mark without a trailing ``.0``."""
    return str(int(value)) if float(value).is_integer() else f"{value:g}"


@dataclass
class RuleResult:
    """Outcome of grading one answer with deterministic rules."""

    awarded: float
    feedback: list[str] = field(default_factory=list)
    criteria: list[CriterionResult] = field(default_factory=list)


def supports_rules(question: Question) -> bool:
    """True for every scheme except ``rubric`` (which needs the model)."""
    return question.scheme != "rubric"


def grade_rule(question: Question, answer: str) -> RuleResult:
    """Grade ``answer`` against a non-rubric question."""
    if not supports_rules(question):
        raise ValueError(f"{question.id}: scheme {question.scheme!r} cannot be graded by rules")
    answer = (answer or "").strip()
    norm = canonical(answer)
    if not norm:
        return RuleResult(0.0, ["No answer given."])
    if isinstance(question, ExactQuestion):
        return _exact(question, norm)
    if isinstance(question, NumericQuestion):
        return _numeric(question, answer)
    if isinstance(question, ChoiceQuestion):
        return _choice(question, norm)
    if isinstance(question, KeywordsQuestion):
        return _keywords(question, norm)
    raise ValueError(f"Unsupported scheme: {question.scheme}")  # pragma: no cover


def _exact(q: ExactQuestion, norm: str) -> RuleResult:
    accepted = q.accepted_answers
    for a in accepted:
        if canonical(a) == norm:
            return RuleResult(q.marks, [f"Correct: matches accepted answer {a!r}."])
    if q.answer is not None and len(accepted) > 1:
        return RuleResult(0.0, [f"Incorrect. Expected one of: {', '.join(repr(a) for a in accepted)}."])
    return RuleResult(0.0, [f"Incorrect. Expected {q.answer!r}." if q.answer is not None else "Incorrect answer."])


def _numeric(q: NumericQuestion, answer: str) -> RuleResult:
    value = parse_number(answer)
    if value is None:
        return RuleResult(0.0, ["Could not read a number from the answer."])
    if abs(value - q.answer) <= q.tolerance + 1e-9:
        if q.tolerance > 0:
            return RuleResult(
                q.marks, [f"Correct: {fmt_mark(value)} is within ±{fmt_mark(q.tolerance)} of {fmt_mark(q.answer)}."]
            )
        return RuleResult(q.marks, [f"Correct: {fmt_mark(value)}."])
    return RuleResult(0.0, [f"Incorrect: read {fmt_mark(value)}, expected {fmt_mark(q.answer)}."])


def _choice(q: ChoiceQuestion, norm: str) -> RuleResult:
    cleaned = re.sub(r"^(?:option|letter|choice)\s+", "", norm).strip()
    for accepted in q.accepted_answers:
        acc = canonical(accepted)
        if not acc:
            continue
        if cleaned == acc or cleaned.split(" ", 1)[0] == acc:
            return RuleResult(q.marks, [f"Correct: option {accepted}."])
        if len(acc.split()) > 1 and mentions(cleaned, acc):
            return RuleResult(q.marks, [f"Correct: matches option {accepted!r}."])
    return RuleResult(0.0, [f"Incorrect. Expected option {q.answer!r}."])


def _keywords(q: KeywordsQuestion, norm: str) -> RuleResult:
    awarded = 0.0
    feedback: list[str] = []
    criteria: list[CriterionResult] = []
    for n, point in enumerate(q.key_points, start=1):
        hit = next((kw for kw in point.keywords if mentions(norm, kw)), None)
        if hit is not None:
            awarded += point.marks
            feedback.append(f"+{fmt_mark(point.marks)} {point.point} (matched {hit!r})")
        else:
            feedback.append(f"+0 missed: {point.point}")
        criteria.append(
            CriterionResult(
                criterion_id=f"kp{n}",
                description=point.point,
                awarded=point.marks if hit is not None else 0.0,
                max_marks=point.marks,
                evidence=hit or "",
            )
        )
    return RuleResult(min(awarded, q.marks), feedback, criteria)
