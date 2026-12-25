from __future__ import annotations

import json
from pathlib import Path

import pytest

from builders import make_key, make_result
from scriptmark import evaluation as ev


def test_cer_known_values() -> None:
    assert ev.cer("kitten", "sitting") == pytest.approx(3 / 6)
    assert ev.cer("abc", "abc") == 0.0
    assert ev.cer("", "") == 0.0
    assert ev.cer("", "x") == 1.0
    assert ev.cer("Hello, World", "hello world") == 0.0


def test_qwk() -> None:
    assert ev.qwk([1, 2, 3], [1, 2, 3]) == pytest.approx(1.0)
    assert ev.qwk([2, 2, 2], [2, 2, 2]) == 1.0
    assert ev.qwk([0, 1, 2, 3], [3, 2, 1, 0]) < 0
    # hand-computed: 0.5-step bins; one disagreement of 1 category out of 4
    v = ev.qwk([0, 0.5, 1, 1.5], [0, 0.5, 1, 1])
    assert 0.5 < v < 1.0


def test_load_golden(tmp_path: Path) -> None:
    (tmp_path / "golden.json").write_text(
        json.dumps([{"script": "s1", "pages": ["a.png"], "transcriptions": {"1": "x"}, "teacher_marks": {"1": 1.0}}])
    )
    items = ev.load_golden(tmp_path)
    assert items[0].script == "s1"
    assert items[0].pages == [str(tmp_path / "a.png")]


def test_evaluate_results() -> None:
    key = make_key((2.0, 2.0))
    golden = [
        ev.GoldenItem(script="a", pages=[], transcriptions={"1": "cat", "2": "dog"}, teacher_marks={"1": 2, "2": 0}),
        ev.GoldenItem(script="b", pages=[], transcriptions={"1": "cat", "2": "dog"}, teacher_marks={"1": 1, "2": 2}),
    ]
    results = {
        "a": make_result(key, [2, 0], texts=["cat", "dog"]),
        # q1 off by 0.5 (within half), q2 wrong by 2 and flagged
        "b": make_result(key, [1.5, 0], texts=["cxt", "dog"], needs_review={"2"}, cost=0.5),
    }
    rep = ev.evaluate_results(golden, results)
    assert rep.n_scripts == 2 and rep.n_answers == 4
    assert rep.exact_agreement == pytest.approx(2 / 4)
    assert rep.within_half_mark == pytest.approx(3 / 4)
    assert rep.mae == pytest.approx((0 + 0 + 0.5 + 2) / 4)
    assert rep.mean_cer == pytest.approx((0 + 0 + 1 / 3 + 0) / 4)
    assert rep.flagged_rate == pytest.approx(1 / 4)
    assert rep.flagged_precision == pytest.approx(1.0)
    assert rep.total_cost_usd == pytest.approx(0.5)
    assert rep.mean_latency_ms == pytest.approx(100)
    assert len(rep.rows) == 4
    assert "mae" in ev.render_markdown(rep).lower()


def test_evaluate_missing_script_skipped() -> None:
    key = make_key((2.0,))
    golden = [ev.GoldenItem(script="zz", pages=[], transcriptions={"1": "x"}, teacher_marks={"1": 1})]
    rep = ev.evaluate_results(golden, {"a": make_result(key, [1])})
    assert rep.n_answers == 0
    assert rep.missing_scripts == ["zz"]
    assert "zz" in ev.render_markdown(rep)


def test_golden_item_is_strict() -> None:
    with pytest.raises(ValueError):
        ev.GoldenItem.model_validate({"script": "s", "teacher_mark": {"1": 1}})


def test_per_question_qwk() -> None:
    key = make_key((2.0, 4.0))
    golden = [ev.GoldenItem(script=f"s{i}", teacher_marks={"1": float(i % 3), "2": float(i)}) for i in range(4)]
    results = {f"s{i}": make_result(key, [float(i % 3), 4 - i]) for i in range(4)}
    rep = ev.evaluate_results(golden, results)
    assert set(rep.qwk_per_question) == {"1", "2"}
    assert rep.qwk_per_question["1"] == pytest.approx(1.0)
    assert rep.qwk_per_question["2"] < 1.0


def test_cer_non_latin_is_not_zero() -> None:
    assert ev.cer("नमस्ते", "धन्यवाद") > 0.0
