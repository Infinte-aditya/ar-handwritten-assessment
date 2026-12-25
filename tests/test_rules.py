"""Tests for deterministic grading rules (ported from prototype/test_marker.py)."""

from __future__ import annotations

from typing import Any

import pytest
from pydantic import TypeAdapter

from scriptmark.models import Question, RubricQuestion
from scriptmark.rules import canonical, fmt_mark, grade_rule, mentions, parse_number, supports_rules

_QA: TypeAdapter[Question] = TypeAdapter(Question)


def q(**raw: Any) -> Any:
    raw.setdefault("id", "Q")
    return _QA.validate_python(raw)


def test_canonical_normalises_case_labels_punctuation() -> None:
    assert canonical("  Answer: The  Force. ") == "the force"
    assert canonical("H₂O") == "h2o"
    assert canonical(None) == ""


def test_parse_number() -> None:
    assert parse_number("x = 3") == 3.0
    assert parse_number("50 km/h") == 50.0
    assert parse_number("-2.5") == -2.5
    assert parse_number("3/4") == 0.75
    assert parse_number("1/0") is None
    assert parse_number("no number here") is None


def test_mentions_whole_words_only() -> None:
    assert mentions("uses sunlight to grow", "sunlight")
    assert mentions("carbon dioxide is used", "carbon dioxide")
    assert not mentions("the forcefield", "force")
    assert not mentions("solar powered", "sola")
    assert not mentions("anything", "  ")


def test_fmt_mark() -> None:
    assert fmt_mark(2.0) == "2"
    assert fmt_mark(1.5) == "1.5"


def test_exact() -> None:
    k = q(marks=2, scheme="exact", answer="Newton", accept=["N"])
    assert grade_rule(k, " newton ").awarded == 2.0
    assert grade_rule(k, "N").awarded == 2.0
    assert grade_rule(k, "Joule").awarded == 0.0
    blank = grade_rule(k, "")
    assert blank.awarded == 0.0 and blank.feedback == ["No answer given."]


def test_exact_default_scheme_via_key_only_accept() -> None:
    k = q(marks=1, scheme="exact", accept=["two"])
    assert grade_rule(k, "Two.").awarded == 1.0


def test_numeric_tolerance() -> None:
    k = q(marks=3, scheme="numeric", answer=50, tolerance=0.5)
    assert grade_rule(k, "50 km/h").awarded == 3.0
    assert grade_rule(k, "50.4").awarded == 3.0
    assert grade_rule(k, "51").awarded == 0.0
    assert grade_rule(k, "lots").awarded == 0.0


def test_choice() -> None:
    k = q(marks=2, scheme="choice", answer="B", accept=["Mitochondria"])
    for answer in ("B", "b", "Option B", "B) Mitochondria", "Mitochondria", "mitochondria"):
        assert grade_rule(k, answer).awarded == 2.0, answer
    assert grade_rule(k, "C) Ribosome").awarded == 0.0
    assert grade_rule(k, "").awarded == 0.0
    assert grade_rule(k, "Nucleus").awarded == 0.0


def _kw(marks: float, points: list[tuple[str, list[str], float]]) -> Any:
    return q(
        marks=marks,
        scheme="keywords",
        key_points=[{"point": p, "keywords": k, "marks": m} for p, k, m in points],
    )


def test_keywords_partial_credit() -> None:
    k = _kw(4, [("light", ["light", "sunlight"], 2), ("oxygen", ["oxygen", "o2"], 2)])
    full = grade_rule(k, "Plants use sunlight and release oxygen")
    assert full.awarded == 4.0
    assert [c.criterion_id for c in full.criteria] == ["kp1", "kp2"]
    part = grade_rule(k, "Plants use sunlight")
    assert part.awarded == 2.0
    assert len(part.feedback) == 2
    assert [c.awarded for c in part.criteria] == [2.0, 0.0]
    assert grade_rule(k, "plants").awarded == 0.0
    assert grade_rule(k, "").awarded == 0.0


def test_keywords_capped_at_question_marks() -> None:
    k = _kw(3, [("a", ["alpha"], 2), ("b", ["beta"], 2)])
    res = grade_rule(k, "alpha beta")
    assert res.awarded == 3.0
    assert res.awarded <= k.marks


def test_rubric_rejected() -> None:
    k = q(
        marks=1,
        scheme="rubric",
        criteria=[{"id": "c1", "description": "d", "marks": 1}],
    )
    assert isinstance(k, RubricQuestion)
    assert not supports_rules(k)
    with pytest.raises(ValueError):
        grade_rule(k, "anything")


def test_supports_rules() -> None:
    assert supports_rules(q(marks=1, scheme="exact", answer="x"))
    assert supports_rules(q(marks=1, scheme="numeric", answer=1))
