"""Domain types shared by every layer of scriptmark.

Engine output (``QuestionGrade``) is kept separate from the teacher's decision
(``Override``): the model only ever *suggests* a mark, the final mark is
``ScriptResult.final_mark(question_id)``.
"""

from __future__ import annotations

import uuid
from datetime import UTC, datetime
from typing import Annotated, Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

Scheme = Literal["exact", "numeric", "choice", "keywords", "rubric"]
PageMode = Literal["whole_page", "template"]
GradeSource = Literal["rules", "model", "teacher"]
Status = Literal["full", "partial", "zero"]

GRADE_BANDS: tuple[tuple[float, str], ...] = (
    (90.0, "A+"),
    (80.0, "A"),
    (70.0, "B"),
    (60.0, "C"),
    (50.0, "D"),
    (0.0, "F"),
)

EPS = 1e-9

LAYOUT_FINGERPRINT_VERSION = "v1"
"""Bump when the template-sheet geometry changes so old printed sheets are no longer matched to new layouts."""


def utcnow() -> datetime:
    return datetime.now(UTC)


def new_id() -> str:
    return uuid.uuid4().hex[:12]


def grade_band(percentage: float) -> str:
    return next(label for threshold, label in GRADE_BANDS if percentage >= threshold - EPS)


def status_for(awarded: float, max_marks: float) -> Status:
    if awarded >= max_marks - EPS:
        return "full"
    if awarded <= EPS:
        return "zero"
    return "partial"


class StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True, allow_inf_nan=False)


# --------------------------------------------------------------------------
# Answer key
# --------------------------------------------------------------------------


class KeyPoint(StrictModel):
    point: str
    keywords: list[str] = Field(min_length=1)
    marks: float = Field(default=1.0, gt=0)

    @field_validator("keywords")
    @classmethod
    def _non_blank(cls, v: list[str]) -> list[str]:
        cleaned = [k for k in (s.strip() for s in v) if k]
        if not cleaned:
            raise ValueError("needs at least one non-empty keyword")
        return cleaned


class RubricCriterion(StrictModel):
    id: str = Field(min_length=1)
    description: str = Field(min_length=1)
    marks: float = Field(gt=0)


class _QuestionBase(StrictModel):
    id: str = Field(min_length=1, max_length=32, pattern=r"^[A-Za-z0-9_.\-]+$")
    prompt: str = ""
    marks: float = Field(gt=0)
    answer_lines: int = Field(default=3, ge=1, le=30, description="Writing lines on the template sheet")


class ExactQuestion(_QuestionBase):
    scheme: Literal["exact"] = "exact"
    answer: str | None = None
    accept: list[str] = Field(default_factory=list)

    @field_validator("answer", mode="before")
    @classmethod
    def _stringify(cls, v: Any) -> Any:
        return None if v is None else str(v)

    @field_validator("accept", mode="before")
    @classmethod
    def _stringify_list(cls, v: Any) -> Any:
        return [str(x) for x in v] if isinstance(v, list) else v

    @model_validator(mode="after")
    def _has_answer(self) -> ExactQuestion:
        if not [a for a in self.accepted_answers if a.strip()]:
            raise ValueError(f"{self.id}: exact scheme needs 'answer' and/or 'accept'")
        return self

    @property
    def accepted_answers(self) -> list[str]:
        out = [self.answer] if self.answer is not None else []
        return out + [a for a in self.accept if a not in out]


class NumericQuestion(_QuestionBase):
    scheme: Literal["numeric"]
    answer: float
    tolerance: float = Field(default=0.0, ge=0)
    unit: str | None = None

    @field_validator("answer", mode="before")
    @classmethod
    def _no_bool(cls, v: Any) -> Any:
        if isinstance(v, bool):
            raise ValueError("numeric 'answer' must be a number")
        return v


class ChoiceQuestion(_QuestionBase):
    scheme: Literal["choice"]
    answer: str
    accept: list[str] = Field(default_factory=list)
    options: list[str] = Field(default_factory=list)

    @property
    def accepted_answers(self) -> list[str]:
        return [self.answer, *[a for a in self.accept if a != self.answer]]


class KeywordsQuestion(_QuestionBase):
    scheme: Literal["keywords"]
    key_points: list[KeyPoint] = Field(min_length=1)


class RubricQuestion(_QuestionBase):
    """Open-ended question graded by the model against explicit criteria."""

    scheme: Literal["rubric"]
    criteria: list[RubricCriterion] = Field(min_length=1)
    model_answer: str | None = None
    guidance: str | None = None

    @model_validator(mode="after")
    def _criteria_sum(self) -> RubricQuestion:
        total = sum(c.marks for c in self.criteria)
        if abs(total - self.marks) > 1e-6:
            raise ValueError(f"{self.id}: rubric criteria marks sum to {total:g}, question is worth {self.marks:g}")
        ids = [c.id for c in self.criteria]
        if len(set(ids)) != len(ids):
            raise ValueError(f"{self.id}: duplicate rubric criterion id")
        return self


Question = Annotated[
    ExactQuestion | NumericQuestion | ChoiceQuestion | KeywordsQuestion | RubricQuestion,
    Field(discriminator="scheme"),
]


class AnswerKey(StrictModel):
    title: str = Field(min_length=1)
    subject: str | None = None
    instructions: str | None = None
    questions: list[Question] = Field(min_length=1)

    @field_validator("questions", mode="before")
    @classmethod
    def _default_scheme(cls, v: Any) -> Any:
        """Questions without a ``scheme`` are ``exact`` (prototype key format)."""
        if isinstance(v, list):
            return [{**q, "scheme": "exact"} if isinstance(q, dict) and "scheme" not in q else q for q in v]
        return v

    @model_validator(mode="after")
    def _unique_ids(self) -> AnswerKey:
        seen: set[str] = set()
        for q in self.questions:
            folded = q.id.casefold()
            if folded in seen:
                raise ValueError(f"Duplicate question id: {q.id}")
            seen.add(folded)
        return self

    @property
    def total_marks(self) -> float:
        return round(sum(q.marks for q in self.questions), 4)

    @property
    def question_ids(self) -> list[str]:
        return [q.id for q in self.questions]

    def question(self, question_id: str) -> Question:
        for q in self.questions:
            if q.id == question_id:
                return q
        raise KeyError(question_id)

    def fingerprint(self) -> str:
        """Stable 8-char hash of the key; printed on template sheets."""
        import hashlib

        return hashlib.sha256(self.model_dump_json().encode()).hexdigest()[:8]

    def layout_fingerprint(self) -> str:
        """Stable 8-char hash of what fixes the printed answer-sheet layout: the ordered question ids and their
        ``answer_lines`` (plus a layout version). Unlike ``fingerprint()`` it does not change when accepted
        answers, tolerances, marks, prompts, rubric text or the title are edited after printing."""
        import hashlib
        import json

        layout = [[q.id, q.answer_lines] for q in self.questions]
        payload = json.dumps([LAYOUT_FINGERPRINT_VERSION, layout], separators=(",", ":"), ensure_ascii=False)
        return hashlib.sha256(payload.encode()).hexdigest()[:8]


# --------------------------------------------------------------------------
# Engine results
# --------------------------------------------------------------------------


class BBox(StrictModel):
    """Normalised box (0..1) on a page image. ``page`` is the 0-based page index."""

    x: float = Field(ge=0, le=1)
    y: float = Field(ge=0, le=1)
    w: float = Field(gt=0, le=1)
    h: float = Field(gt=0, le=1)
    page: int = Field(default=0, ge=0)

    @model_validator(mode="after")
    def _inside(self) -> BBox:
        if self.x + self.w > 1 + 1e-6 or self.y + self.h > 1 + 1e-6:
            raise ValueError("bbox extends past the page")
        return self


class Usage(StrictModel):
    input_tokens: int = 0
    output_tokens: int = 0
    cost_usd: float = 0.0
    latency_ms: int = 0
    calls: int = 0
    cached_calls: int = 0

    def __add__(self, other: Usage) -> Usage:
        return Usage(
            input_tokens=self.input_tokens + other.input_tokens,
            output_tokens=self.output_tokens + other.output_tokens,
            cost_usd=round(self.cost_usd + other.cost_usd, 8),
            latency_ms=self.latency_ms + other.latency_ms,
            calls=self.calls + other.calls,
            cached_calls=self.cached_calls + other.cached_calls,
        )


class Transcription(StrictModel):
    question_id: str
    text: str = ""
    confidence: float = Field(default=0.0, ge=0, le=1)
    legible: bool = True
    bbox: BBox | None = None
    notes: str = ""
    corrected_by_teacher: bool = False
    final_answer: str = Field(
        default="", description="The answer the student circled/boxed/wrote last, as read by the model; '' if unclear"
    )

    @property
    def is_blank(self) -> bool:
        return not self.text.strip()


class CriterionResult(StrictModel):
    criterion_id: str
    description: str
    awarded: float = Field(ge=0)
    max_marks: float = Field(gt=0)
    evidence: str = ""


class QuestionGrade(StrictModel):
    question_id: str
    scheme: Scheme
    transcription: Transcription
    awarded: float = Field(ge=0)
    max_marks: float = Field(gt=0)
    confidence: float = Field(ge=0, le=1)
    feedback: list[str] = Field(default_factory=list)
    criteria: list[CriterionResult] = Field(default_factory=list)
    source: GradeSource
    needs_review: bool = False
    review_reasons: list[str] = Field(default_factory=list)

    @model_validator(mode="after")
    def _clamp(self) -> QuestionGrade:
        if self.awarded > self.max_marks + EPS:
            raise ValueError(f"{self.question_id}: awarded {self.awarded} exceeds max {self.max_marks}")
        return self

    @property
    def status(self) -> Status:
        return status_for(self.awarded, self.max_marks)


class Override(StrictModel):
    """The teacher's decision for one question."""

    awarded: float | None = Field(default=None, ge=0)
    approved: bool = False
    comment: str = ""
    at: datetime = Field(default_factory=utcnow)
    actor: str = "teacher"


class ScriptResult(StrictModel):
    script_id: str = Field(default_factory=new_id)
    student_ref: str = ""
    key_title: str
    key_fingerprint: str
    mode: PageMode
    pages: list[str] = Field(default_factory=list, description="Local paths of the page images")
    grades: list[QuestionGrade]
    overrides: dict[str, Override] = Field(default_factory=dict)
    usage: Usage = Field(default_factory=Usage)
    model: str = ""
    warnings: list[str] = Field(default_factory=list)
    created_at: datetime = Field(default_factory=utcnow)
    engine_version: str = ""

    def grade(self, question_id: str) -> QuestionGrade:
        for g in self.grades:
            if g.question_id == question_id:
                return g
        raise KeyError(question_id)

    def final_mark(self, question_id: str) -> float:
        ov = self.overrides.get(question_id)
        if ov is not None and ov.awarded is not None:
            return ov.awarded
        return self.grade(question_id).awarded

    def is_approved(self, question_id: str) -> bool:
        ov = self.overrides.get(question_id)
        return bool(ov and ov.approved)

    @property
    def max_total(self) -> float:
        return round(sum(g.max_marks for g in self.grades), 4)

    @property
    def suggested_total(self) -> float:
        return round(sum(g.awarded for g in self.grades), 4)

    @property
    def final_total(self) -> float:
        return round(sum(self.final_mark(g.question_id) for g in self.grades), 4)

    @property
    def percentage(self) -> float:
        return round(self.final_total / self.max_total * 100.0, 1) if self.max_total else 0.0

    @property
    def grade_band(self) -> str:
        return grade_band(self.percentage)

    @property
    def needs_review_count(self) -> int:
        return sum(1 for g in self.grades if g.needs_review and not self.is_approved(g.question_id))

    @property
    def fully_approved(self) -> bool:
        return all(self.is_approved(g.question_id) for g in self.grades)


AuditAction = Literal["graded", "regraded", "override", "approve", "unapprove", "comment", "export", "delete"]


class AuditEvent(StrictModel):
    event_id: str = Field(default_factory=new_id)
    script_id: str
    question_id: str | None = None
    action: AuditAction
    before: dict[str, Any] = Field(default_factory=dict)
    after: dict[str, Any] = Field(default_factory=dict)
    actor: str = "teacher"
    at: datetime = Field(default_factory=utcnow)
