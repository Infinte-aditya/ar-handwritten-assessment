from __future__ import annotations

import csv
import json
from pathlib import Path

import cv2
import numpy as np
import pytest

from builders import make_key, make_result
from scriptmark import export
from scriptmark.models import BBox, Override


def _set():
    key = make_key((2.0, 3.0))
    r1 = make_result(key, [2, 3], student="Ann")  # 100%
    r2 = make_result(key, [1, 1], student="Bob", overrides={"1": Override(awarded=2.0, approved=True)})  # 3/5
    r3 = make_result(key, [0, 0], needs_review={"1"}, cost=0.25)  # unnamed, 0%
    return key, [r1, r2, r3]


def test_csv(tmp_path: Path) -> None:
    key, rs = _set()
    p = tmp_path / "c.csv"
    export.write_class_csv(rs, key, p)
    rows = list(csv.reader(p.open(encoding="utf-8-sig")))
    assert rows[0] == [
        "student", "script_id", "1", "2", "total", "max", "percentage", "grade", "needs_review", "approved",
        "suggested_total",
    ]  # fmt: skip
    assert rows[1][0] == "Ann" and rows[1][4] == "5" and rows[1][6] == "100.0" and rows[1][7] == "A+"
    assert rows[2][2] == "2" and rows[2][4] == "3" and rows[2][10] == "2"
    assert rows[3][0] == f"Script {rs[2].script_id}"
    assert rows[3][8] == "1" and rows[2][9] == "no"


def test_summary_math() -> None:
    key, rs = _set()
    s = export.class_summary(rs, key)
    assert s["count"] == 3
    assert s["mean_percentage"] == pytest.approx((100 + 60 + 0) / 3, abs=0.1)
    assert s["median_percentage"] == 60.0
    assert s["min_percentage"] == 0.0 and s["max_percentage"] == 100.0
    assert s["pass_rate"] == pytest.approx(2 / 3)
    q1 = s["per_question"]["1"]
    assert q1["mean_mark"] == pytest.approx((2 + 2 + 0) / 3)
    assert q1["pct_full_marks"] == pytest.approx(2 / 3)
    # only reviewed questions count: bob's q1 (approved + changed 1->2)
    assert s["reviewed_questions"] == 1
    assert s["model_agreement"] == 0.0
    assert s["total_cost_usd"] == pytest.approx(0.25)


def test_summary_empty() -> None:
    assert export.class_summary([], make_key())["count"] == 0


def test_html_escapes_student_text() -> None:
    key = make_key()
    r = make_result(key, [1, 1], student="<b>Eve</b>", texts=["<script>alert(1)</script>", "ok"])
    html = export.feedback_html(r, key)
    assert "<script>alert(1)</script>" not in html
    assert "&lt;script&gt;" in html and "&lt;b&gt;Eve" in html
    md = export.feedback_markdown(r, key)
    assert "Prompt 1" in md and "1 / 2" in md


def _page(path: Path) -> None:
    ok, buf = cv2.imencode(".png", np.full((100, 100, 3), 255, np.uint8))
    assert ok
    path.write_bytes(buf.tobytes())


def test_annotated_pages(tmp_path: Path) -> None:
    key = make_key()
    p0 = tmp_path / "p0.png"
    _page(p0)
    bb = {"1": BBox(x=0.1, y=0.2, w=0.5, h=0.3), "2": BBox(x=0.1, y=0.6, w=0.5, h=0.3)}
    r = make_result(key, [2, 0], pages=[str(p0), str(tmp_path / "missing.png")], bboxes=bb)
    out = export.annotated_pages(r, key)
    assert len(out) == 1 and out[0][:4] == b"\x89PNG"
    img = cv2.imdecode(np.frombuffer(out[0], np.uint8), cv2.IMREAD_COLOR)
    assert (img != 255).any()


def test_bundle(tmp_path: Path) -> None:
    key = make_key()
    p0 = tmp_path / "p0.png"
    _page(p0)
    bb = {"1": BBox(x=0.1, y=0.2, w=0.5, h=0.3)}
    r1 = make_result(key, [2, 0], student="A/b:c", pages=[str(p0)], bboxes=bb)
    r2 = make_result(key, [1, 1])
    out = export.export_bundle([r1, r2], key, tmp_path / "out")
    assert (out / "summary.json").exists()
    assert json.loads((out / "summary.json").read_text())["count"] == 2
    assert list(out.glob("*.csv"))
    names = sorted(p.name for p in (out / "feedback").iterdir())
    assert "A_b_c.html" in names and f"Script_{r2.script_id}.html" in names
    assert [p.name for p in (out / "annotated").iterdir()] == ["A_b_c_p1.png"]


def test_agreement_is_zero_reviewed_before_review() -> None:
    key = make_key()
    s = export.class_summary([make_result(key, [1, 1])], key)
    assert s["reviewed_questions"] == 0 and s["model_agreement"] == 0.0
    kept = make_result(key, [1, 1], overrides={"1": Override(approved=True), "2": Override(awarded=1.0)})
    s = export.class_summary([kept], key)
    assert s["reviewed_questions"] == 2 and s["model_agreement"] == 1.0


def test_csv_columns_use_question_ids_as_is(tmp_path: Path) -> None:
    from scriptmark.models import AnswerKey, ExactQuestion

    key = AnswerKey(title="T", questions=[ExactQuestion(id="Q1", prompt="p", marks=1, answer="x")])
    p = tmp_path / "c.csv"
    export.write_class_csv([make_result(key, [1])], key, p)
    assert next(csv.reader(p.open(encoding="utf-8-sig")))[2] == "Q1"


def test_annotated_pages_unicode_path(tmp_path: Path) -> None:
    key = make_key()
    d = tmp_path / "José_Müller_हिन्दी"
    d.mkdir()
    p0 = d / "pägé.png"
    _page(p0)
    r = make_result(key, [2, 0], pages=[str(p0)], bboxes={"1": BBox(x=0.1, y=0.2, w=0.5, h=0.3)})
    assert len(export.annotated_pages(r, key)) == 1
    assert [n for n, _ in export.annotated_pages_numbered(r, key)] == [1]


def test_annotated_numbers_skip_unreadable(tmp_path: Path) -> None:
    key = make_key()
    p0, p1 = tmp_path / "a.png", tmp_path / "b.png"
    p0.write_bytes(b"not an image")
    _page(p1)
    r = make_result(key, [2, 0], pages=[str(p0), str(p1)])
    assert [n for n, _ in export.annotated_pages_numbered(r, key)] == [2]


def test_bbox_is_normalised_to_stored_page_image(tmp_path: Path) -> None:
    """Overlay contract (T5-I5): the engine stores boxes relative to the stored page image."""
    key = make_key((2.0,))
    p0 = tmp_path / "photo.png"
    cv2.imwrite(str(p0), np.full((200, 400, 3), 255, np.uint8))  # h=200, w=400
    r = make_result(key, [2], pages=[str(p0)], bboxes={"1": BBox(x=0.25, y=0.5, w=0.5, h=0.25)})
    ((_, png),) = export.annotated_pages_numbered(r, key)
    diff = np.any(cv2.imdecode(np.frombuffer(png, np.uint8), cv2.IMREAD_COLOR) != 255, axis=2)
    # expected pixel rect: x 100..300, y 100..150
    assert diff[105:145, 105:295].any()
    assert not diff[:60, :].any() and not diff[:, :60].any() and not diff[:, 340:].any()


def test_safe_filename_avoids_windows_reserved() -> None:
    for name in ("CON", "prn", "Aux", "nul", "COM1", "lpt9", "con.txt"):
        safe = export.safe_filename(name)
        assert safe.startswith("_"), (name, safe)
