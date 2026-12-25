"""Tests for deterministic grading rules (ported from prototype/test_marker.py)."""

from __future__ import annotations

from typing import Any

import pytest
from pydantic import TypeAdapter

from scriptmark.models import Question, RubricQuestion
from scriptmark.rules import canonical, fmt_mark, grade_rule, mentions, parse_final_number, parse_number, supports_rules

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


# --- review fixes: T1-I1 (unicode), T1-I2 (numbers), T1-I3 (choice), T1-M2 (negation) ---


def test_canonical_unicode() -> None:
    assert canonical("café") == canonical("cafe") == "cafe"
    assert canonical("प्रकाश संश्लेषण") == "प्रकाश संश्लेषण"
    assert canonical("a\u2212b") == "a-b" and canonical("a\u2013b") == "a-b"
    assert canonical("H₂O") == "h2o"


def test_non_latin_answers_match() -> None:
    k = q(marks=1, scheme="exact", answer="प्रकाश")
    res = grade_rule(k, "प्रकाश")
    assert res.awarded == 1.0 and not res.uncertain
    assert grade_rule(q(marks=1, scheme="exact", answer="café"), "Cafe").awarded == 1.0
    kw = _kw(1, [("p", ["प्रकाश"], 1)])
    assert grade_rule(kw, "यह प्रकाश है").awarded == 1.0


def test_uncomparable_answer_is_not_called_blank() -> None:
    res = grade_rule(q(marks=1, scheme="exact", answer="x"), "???")
    assert res.awarded == 0.0 and "No answer given." not in res.feedback
    assert res.uncertain == ["answer could not be compared (unusual characters)"]


def test_parse_number_variants() -> None:
    assert parse_number(".5") == 0.5
    assert parse_number("\u22123") == -3.0
    assert parse_number("1,5") == 1.5
    assert parse_number("1,500") == 1500.0
    assert parse_number("1,234,567") == 1234567.0


def test_parse_final_number() -> None:
    assert parse_final_number("2x + 5 = 11\nx = 3") == 3.0
    assert parse_final_number("2x + 5 = 11\n2x = 6\nx = 3") == 3.0
    assert parse_final_number("Ans: x = 3\ncheck: 2(3) + 5 = 11") == 3.0
    assert parse_final_number("therefore x = 4\nx = 9") == 4.0
    assert parse_final_number("2x = 11 - 5 = 6, x = 6/2 = 3") == 3.0
    assert parse_final_number("x = 150/50") == 3.0
    assert parse_final_number("about three") is None


def test_numeric_uses_final_answer_and_flags_multiple_numbers() -> None:
    k = q(marks=3, scheme="numeric", answer=3)
    ok = grade_rule(k, "2x + 5 = 11\nx = 3")
    assert ok.awarded == 3.0 and not ok.uncertain
    assert grade_rule(k, "x = 3 or 4").uncertain
    assert grade_rule(k, "3\n4").uncertain
    assert not grade_rule(k, "3").uncertain


def test_choice_multiple_options_scores_zero_and_flags() -> None:
    k = q(marks=1, scheme="choice", answer="B", accept=["Mitochondria"])
    for answer in ("B or C", "b, c, d", "B and C", "a b"):
        res = grade_rule(k, answer)
        assert res.awarded == 0.0, answer
        assert res.uncertain == ["more than one option given"], answer
    assert grade_rule(k, "B").awarded == 1.0
    assert grade_rule(k, "B) Mitochondria").awarded == 1.0
    opts = q(marks=1, scheme="choice", answer="B", options=["A) Nucleus", "B) Mitochondria"])
    assert grade_rule(opts, "Nucleus or Mitochondria").uncertain


def test_keyword_negation_is_flagged() -> None:
    k = _kw(2, [("oxygen", ["oxygen"], 2)])
    res = grade_rule(k, "no oxygen is produced")
    assert res.uncertain and "oxygen" in res.uncertain[0]
    assert not grade_rule(k, "plants release oxygen").uncertain
    assert grade_rule(k, "it does not release oxygen").uncertain


# --- review fix 4 (I2): final-answer heuristics and the "expected answer is in the working" safety net ----------


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("x = 3\ncheck: 2(3)+5 = 11", 3),
        ("2x+5=11\n2x=6\nx=3\nLHS = 2(3)+5 = 11 = RHS", 3),
        ("ans is 2x = 6 so x is 3", 3),
        ("In 3 hours it goes 150 km so speed is 50 km/h", 50),
        ("speed = 150/3\n= 50 km/h\n(Q6)", 50),
        ("Verify: 2*3+5 = 11\nx = 3", 3),
        ("(ii)\nx = 3", 3),
    ],
)
def test_final_number_ignores_checks_labels_and_takes_last_number(text: str, expected: float) -> None:
    assert parse_final_number(text) == expected


def test_final_number_falls_back_when_only_check_lines_exist() -> None:
    assert parse_final_number("check: 4 + 7 = 11") == 11


@pytest.mark.parametrize("text", ["x = 6\nso x = 6 (2x = 6 means x = 3 really)", "2(3)+5 = 11\nsorry\nx = 7"])
def test_expected_answer_in_working_but_not_final_is_flagged(text: str) -> None:
    r = grade_rule(q(scheme="numeric", answer=3, marks=3), text)
    assert r.awarded == 0 and any("appears in the working" in u for u in r.uncertain)


def test_clean_wrong_answer_is_not_flagged() -> None:
    r = grade_rule(q(scheme="numeric", answer=3, marks=3), "x = 5")
    assert r.awarded == 0 and r.uncertain == []


def test_final_number_multiline_var_steps() -> None:
    k = q(scheme="numeric", answer=6, marks=3)
    res = grade_rule(k, "x = 11 - 5\nx = 6")
    assert res.awarded == 3.0 and not res.uncertain
    k2 = q(scheme="numeric", answer=3, marks=3)
    res2 = grade_rule(k2, "x = (11 - 5) / 2\nx = 3")
    assert res2.awarded == 3.0 and not res2.uncertain


def test_choice_option_containing_article_a() -> None:
    k = q(marks=2, scheme="choice", answer="B", accept=["A plant"], options=["A) A rock", "B) A plant"])
    res = grade_rule(k, "B) A plant")
    assert res.awarded == 2.0 and not res.uncertain
    res_multi = grade_rule(k, "A) A rock or B) A plant")
    assert res_multi.awarded == 0.0 and res_multi.uncertain == ["more than one option given"]
