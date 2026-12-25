"""Tests for answer-key loading and saving."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from scriptmark.key import AnswerKeyError, load_key, save_key
from scriptmark.models import NumericQuestion

ROOT = Path(__file__).resolve().parent.parent


def write(tmp_path: Path, name: str, text: str) -> Path:
    p = tmp_path / name
    p.write_text(text, encoding="utf-8")
    return p


def test_loads_legacy_object_key(tmp_path: Path) -> None:
    raw = {
        "title": "Sample General Science Quiz",
        "questions": [
            {"id": "Q1", "marks": 2, "answer": "Newton", "accept": ["N"]},
            {"id": "Q2", "marks": 2, "scheme": "choice", "answer": "B", "accept": ["Mitochondria"]},
            {"id": "Q3", "marks": 3, "scheme": "numeric", "answer": 3},
            {
                "id": "Q4",
                "marks": 5,
                "scheme": "keywords",
                "key_points": [{"point": "light", "keywords": ["sunlight"], "marks": 5}],
            },
        ],
    }
    key = load_key(write(tmp_path, "legacy.json", json.dumps(raw)))
    assert key.total_marks == 12
    assert key.question_ids == ["Q1", "Q2", "Q3", "Q4"]
    assert key.question("Q1").scheme == "exact"


def test_bare_list_uses_file_stem_as_title(tmp_path: Path) -> None:
    p = write(tmp_path, "my_quiz.json", json.dumps([{"id": "Q1", "marks": 1, "answer": "yes"}]))
    key = load_key(p)
    assert key.title == "my_quiz"
    assert key.questions[0].scheme == "exact"


def test_yaml_key_loads(tmp_path: Path) -> None:
    p = write(
        tmp_path,
        "k.yaml",
        "title: T\nquestions:\n  - {id: Q1, marks: 2, scheme: exact, answer: Newton}\n",
    )
    assert load_key(p).total_marks == 2
    p2 = write(tmp_path, "k2.yml", "- {id: Q1, marks: 1, answer: x}\n")
    assert load_key(p2).title == "k2"


def test_numeric_string_answer_coerced(tmp_path: Path) -> None:
    p = write(tmp_path, "k.json", json.dumps([{"id": "Q1", "marks": 1, "scheme": "numeric", "answer": "3"}]))
    q = load_key(p).questions[0]
    assert isinstance(q, NumericQuestion)
    assert q.answer == 3.0


def test_numeric_with_unit(tmp_path: Path) -> None:
    p = write(
        tmp_path, "k.json", json.dumps([{"id": "Q1", "marks": 1, "scheme": "numeric", "answer": 5, "unit": "km/h"}])
    )
    q = load_key(p).questions[0]
    assert isinstance(q, NumericQuestion) and q.unit == "km/h"


def test_numeric_bad_answer_message(tmp_path: Path) -> None:
    p = write(
        tmp_path, "science_quiz.json", json.dumps([{"id": "Q3", "marks": 1, "scheme": "numeric", "answer": "abc"}])
    )
    with pytest.raises(AnswerKeyError) as ei:
        load_key(p)
    msg = str(ei.value)
    assert msg.startswith("science_quiz.json: ")
    assert "Q3" in msg and "answer" in msg
    assert "must be a number" in msg


def test_rubric_sum_mismatch(tmp_path: Path) -> None:
    raw = [
        {
            "id": "Q8",
            "marks": 4,
            "scheme": "rubric",
            "criteria": [{"id": "c1", "description": "d", "marks": 1}],
        }
    ]
    with pytest.raises(AnswerKeyError, match="sum to"):
        load_key(write(tmp_path, "k.json", json.dumps(raw)))


def test_duplicate_ids_case_insensitive(tmp_path: Path) -> None:
    raw = [{"id": "Q1", "marks": 1, "answer": "a"}, {"id": "q1", "marks": 1, "answer": "b"}]
    with pytest.raises(AnswerKeyError, match="Duplicate"):
        load_key(write(tmp_path, "k.json", json.dumps(raw)))


def test_one_line_per_problem(tmp_path: Path) -> None:
    raw = [{"id": "Q1", "marks": 0, "answer": "a"}, {"id": "Q2", "marks": 1, "scheme": "magic"}]
    with pytest.raises(AnswerKeyError) as ei:
        load_key(write(tmp_path, "k.json", json.dumps(raw)))
    lines = str(ei.value).splitlines()
    assert len(lines) >= 2
    assert all(line.startswith("k.json: ") for line in lines)


def test_bad_syntax_and_extension(tmp_path: Path) -> None:
    with pytest.raises(AnswerKeyError, match=r"k\.json"):
        load_key(write(tmp_path, "k.json", "{not json"))
    with pytest.raises(AnswerKeyError, match="unsupported"):
        load_key(write(tmp_path, "k.txt", "x"))
    with pytest.raises(AnswerKeyError, match="not found"):
        load_key(tmp_path / "missing.json")


def test_save_roundtrip(tmp_path: Path) -> None:
    key = load_key(ROOT / "demo" / "keys" / "science_quiz.json")
    for name in ("out.json", "out.yaml"):
        save_key(key, tmp_path / name)
        assert load_key(tmp_path / name) == key


def test_nan_and_inf_rejected(tmp_path: Path) -> None:
    p = write(tmp_path, "bad.yaml", "- {id: Q1, marks: 1, scheme: numeric, answer: .nan}\n")
    with pytest.raises(AnswerKeyError):
        load_key(p)
    p2 = write(tmp_path, "bad2.yaml", "- {id: Q1, marks: .inf, scheme: exact, answer: x}\n")
    with pytest.raises(AnswerKeyError):
        load_key(p2)


def test_demo_key_total_24() -> None:
    key = load_key(ROOT / "demo" / "keys" / "science_quiz.json")
    assert key.total_marks == 24
    assert key.title == "Grade 8 General Science — Unit Test"
    assert key.question("Q8").scheme == "rubric"
    assert key.question("Q4").answer_lines == 6


def test_key_with_uncomparable_answer_rejected(tmp_path: Path) -> None:
    f = tmp_path / "k.json"
    f.write_text(json.dumps([{"id": "Q1", "scheme": "exact", "marks": 1, "answer": "???"}]), encoding="utf-8")
    with pytest.raises(AnswerKeyError, match=r"Q1"):
        load_key(f)
    f.write_text(
        json.dumps(
            [
                {
                    "id": "Q2",
                    "scheme": "keywords",
                    "marks": 1,
                    "key_points": [{"point": "p", "keywords": ["!"], "marks": 1}],
                }
            ]
        ),
        encoding="utf-8",
    )
    with pytest.raises(AnswerKeyError, match=r"Q2"):
        load_key(f)


def test_non_latin_key_loads(tmp_path: Path) -> None:
    f = tmp_path / "k.json"
    f.write_text(
        json.dumps([{"id": "Q1", "scheme": "exact", "marks": 1, "answer": "प्रकाश"}], ensure_ascii=False),
        encoding="utf-8",
    )
    assert load_key(f).questions[0].id == "Q1"


def test_save_key_is_atomic(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import os

    f = tmp_path / "k.json"
    f.write_text("ORIGINAL", encoding="utf-8")
    from scriptmark.models import AnswerKey

    new = AnswerKey.model_validate(
        {"title": "t", "questions": [{"id": "Q1", "scheme": "exact", "marks": 1, "answer": "x"}]}
    )

    def boom(*a: object, **k: object) -> None:
        raise OSError("disk full")

    monkeypatch.setattr(os, "replace", boom)
    with pytest.raises(OSError):
        save_key(new, f)
    assert f.read_text(encoding="utf-8") == "ORIGINAL"
    assert [p.name for p in tmp_path.iterdir()] == ["k.json"]
    monkeypatch.undo()
    save_key(new, f)
    assert load_key(f).title == "t"
