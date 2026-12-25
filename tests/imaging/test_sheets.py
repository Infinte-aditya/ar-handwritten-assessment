from __future__ import annotations

import itertools
import logging
import re
import time
from pathlib import Path

import cv2
import numpy as np
import pytest

from scriptmark.imaging import sheets
from scriptmark.imaging.preprocess import ImageError
from scriptmark.imaging.sheets import (
    DetectedPage,
    Rect,
    SheetLayout,
    crop_questions,
    detect_sheet,
    generate_layouts,
    looks_like_template,
    qr_payload,
    render_sheet,
    render_sheets_pdf,
)
from scriptmark.models import AnswerKey, BBox

from ._synth import alignment_offset, make_key, photo, scribble, to_bgr

W, H = 1240, 1754


def _overlap(a: Rect, b: Rect) -> bool:
    return a.x < b.x + b.w and b.x < a.x + a.w and a.y < b.y + b.h and b.y < a.y + a.h


def _marker_rects() -> list[Rect]:
    return [Rect(x=x, y=y, w=70, h=70) for x, y in [(40, 40), (W - 110, 40), (W - 110, H - 110), (40, H - 110)]]


# ---------------------------------------------------------------------------
# Fixtures (module-scoped: rendering is deterministic and the suite must stay fast)
# ---------------------------------------------------------------------------


@pytest.fixture(scope="module")
def key() -> AnswerKey:
    return make_key(4, lines=3)


@pytest.fixture(scope="module")
def layout(key: AnswerKey) -> SheetLayout:
    (only,) = generate_layouts(key)
    return only


@pytest.fixture(scope="module")
def clean(key: AnswerKey, layout: SheetLayout) -> np.ndarray:
    return to_bgr(render_sheet(key, layout))


@pytest.fixture(scope="module")
def written(clean: np.ndarray, layout: SheetLayout) -> np.ndarray:
    """The clean sheet with fake handwriting in every box, including a 'name' in the name box."""
    rects = [(r.x, r.y, r.w, r.h) for r in [layout.name_box, *layout.question_boxes.values()]]
    return scribble(clean, rects, seed=3)


@pytest.fixture(scope="module")
def big_key() -> AnswerKey:
    return make_key(30, lines=3, title="Long Paper")


# ---------------------------------------------------------------------------
# Layout generation
# ---------------------------------------------------------------------------


def test_generate_layouts_is_deterministic(big_key: AnswerKey) -> None:
    a = generate_layouts(big_key)
    b = generate_layouts(make_key(30, lines=3, title="Long Paper"))
    assert [x.model_dump() for x in a] == [x.model_dump() for x in b]


def _edited(key: AnswerKey, **changes: object) -> AnswerKey:
    """``key`` with Q1 changed (e.g. a new accepted answer added after printing)."""
    data = key.model_dump()
    data["questions"][0].update(changes)
    return AnswerKey.model_validate(data)


def test_layout_fingerprint_ignores_marking_details(key: AnswerKey) -> None:
    fp = key.layout_fingerprint()
    assert re.fullmatch(r"[0-9a-f]{8}", fp)
    edited = _edited(key, accept=["two", "2.0"], prompt="Reworded prompt", marks=3)
    renamed = AnswerKey.model_validate({**key.model_dump(), "title": "Renamed quiz"})
    assert edited.fingerprint() != key.fingerprint() and renamed.fingerprint() != key.fingerprint()
    assert edited.layout_fingerprint() == fp and renamed.layout_fingerprint() == fp
    assert _edited(key, answer_lines=5).layout_fingerprint() != fp
    assert _edited(key, id="Q1a").layout_fingerprint() != fp
    reordered = AnswerKey.model_validate({**key.model_dump(), "questions": key.model_dump()["questions"][::-1]})
    assert reordered.layout_fingerprint() != fp


def test_single_page_layout_fields(key: AnswerKey, layout: SheetLayout) -> None:
    assert layout.exam_fp == key.layout_fingerprint()
    assert layout.content_fp == key.fingerprint()
    assert (layout.page_index, layout.page_count) == (0, 1)
    assert (layout.width, layout.height) == (W, H)
    assert list(layout.question_boxes) == key.question_ids


def test_box_height_follows_answer_lines() -> None:
    key = AnswerKey.model_validate(
        {
            "title": "T",
            "questions": [
                {"id": "a", "marks": 1, "answer": "x", "answer_lines": 1},
                {"id": "b", "marks": 1, "answer": "x", "answer_lines": 5},
            ],
        }
    )
    (lay,) = generate_layouts(key)
    assert lay.question_boxes["a"].h == 40 + 42 * 1
    assert lay.question_boxes["b"].h == 40 + 42 * 5
    assert lay.question_boxes["a"].y < lay.question_boxes["b"].y  # stacked in key order


@pytest.mark.parametrize("n,lines", [(4, 3), (30, 3), (6, 30), (12, 1)])
def test_boxes_inside_page_and_never_overlap(n: int, lines: int) -> None:
    for lay in generate_layouts(make_key(n, lines=lines)):
        rects = [lay.name_box, *lay.question_boxes.values()]
        for r in rects:
            assert r.x >= 0 and r.y >= 0 and r.x + r.w <= lay.width and r.y + r.h <= lay.height
        for a, b in itertools.combinations(rects, 2):
            assert not _overlap(a, b)
        for r, m in itertools.product(rects, _marker_rects()):
            assert not _overlap(r, m)


def test_long_key_paginates_in_order(big_key: AnswerKey) -> None:
    layouts = generate_layouts(big_key)
    assert len(layouts) > 1
    assert [lay.page_index for lay in layouts] == list(range(len(layouts)))
    assert all(lay.page_count == len(layouts) for lay in layouts)
    assert [q for lay in layouts for q in lay.question_boxes] == big_key.question_ids
    assert all(lay.question_boxes for lay in layouts)  # no empty pages
    assert all(lay.name_box == layouts[0].name_box for lay in layouts)  # name box on every page


def test_bbox_is_normalised_and_uses_page_index(big_key: AnswerKey) -> None:
    lay = generate_layouts(big_key)[1]
    qid = next(iter(lay.question_boxes))
    r = lay.question_boxes[qid]
    bb = lay.bbox(qid)
    assert isinstance(bb, BBox)
    assert bb.page == 1
    assert bb.x == pytest.approx(r.x / W) and bb.y == pytest.approx(r.y / H)
    assert bb.w == pytest.approx(r.w / W) and bb.h == pytest.approx(r.h / H)
    with pytest.raises(KeyError):
        lay.bbox("nope")


# ---------------------------------------------------------------------------
# Rendering
# ---------------------------------------------------------------------------


def test_render_sheet_size_and_markers(clean: np.ndarray) -> None:
    assert clean.shape == (H, W, 3)
    grey = cv2.cvtColor(clean, cv2.COLOR_BGR2GRAY)
    d = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
    for marker_id, m in enumerate(_marker_rects()):
        expected = cv2.aruco.generateImageMarker(d, marker_id, 70)
        got = grey[m.y : m.y + 70, m.x : m.x + 70]
        assert np.mean(np.abs(got.astype(int) - expected.astype(int)) < 60) > 0.97, marker_id


def test_render_sheet_qr_payload(key: AnswerKey, clean: np.ndarray) -> None:
    text, _, _ = cv2.QRCodeDetector().detectAndDecode(clean)
    assert text == f"SM1|{key.layout_fingerprint()}|0|{key.fingerprint()}"
    assert qr_payload(key.layout_fingerprint(), 0, key.fingerprint()) == text
    assert qr_payload("abcd1234", 2) == "SM1|abcd1234|2"


def test_sheet_font_env_override(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    candidates = [Path(p) for p in sheets.FONT_CANDIDATES if Path(p).is_file()]
    if not candidates:
        pytest.skip("no TrueType font installed")
    monkeypatch.setenv("SCRIPTMARK_SHEET_FONT", str(candidates[0]))
    font = sheets._font(20)
    assert getattr(font, "path", None) == str(candidates[0])
    # A missing configured font falls back (to a known TTF or Pillow's default) instead of failing the print.
    monkeypatch.setenv("SCRIPTMARK_SHEET_FONT", str(tmp_path / "missing.ttf"))
    fallback = sheets._font(20)
    assert getattr(fallback, "path", None) != str(tmp_path / "missing.ttf")
    key = make_key(2)
    (lay,) = generate_layouts(key)
    assert render_sheet(key, lay).size == (W, H)


def test_sheet_font_prefers_known_unicode_font(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("SCRIPTMARK_SHEET_FONT", raising=False)
    installed = [p for p in sheets.FONT_CANDIDATES if Path(p).is_file()]
    if not installed:
        pytest.skip("no known TrueType font installed")
    assert getattr(sheets._font(18), "path", None) == installed[0]


def test_render_sheet_box_interior_is_mostly_white(clean: np.ndarray, layout: SheetLayout) -> None:
    r = layout.question_boxes["Q1"]
    inner = cv2.cvtColor(clean, cv2.COLOR_BGR2GRAY)[r.y + 40 : r.y + r.h - 4, r.x + 4 : r.x + r.w - 4]
    assert inner.mean() > 235  # only faint ruled lines inside the writing area


def test_render_sheet_truncates_long_prompt() -> None:
    key = AnswerKey.model_validate(
        {"title": "T", "questions": [{"id": "Q1", "marks": 1.5, "answer": "x", "prompt": "very long " * 80}]}
    )
    (lay,) = generate_layouts(key)
    img = to_bgr(render_sheet(key, lay))
    r = lay.question_boxes["Q1"]
    # The label stays on one line: nothing drawn in the writing area below the label strip besides ruled lines.
    grey = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    assert np.min(grey[r.y + 40 : r.y + r.h - 4, r.x + 4 : r.x + r.w - 4]) > 150


def test_render_sheets_pdf(tmp_path: Path, big_key: AnswerKey) -> None:
    out = tmp_path / "sheets.pdf"
    layouts = render_sheets_pdf(big_key, out)
    assert layouts == generate_layouts(big_key)
    data = out.read_bytes()
    assert data.startswith(b"%PDF")
    # Pillow writes PDFs but cannot read them back, so count the page objects directly.
    assert len(re.findall(rb"/Type\s*/Page\b(?!s)", data)) == len(layouts)
    assert b"/MediaBox [ 0 0 595.2 841.92 ]" in data  # 1240x1754 px at 150 dpi = A4 in points


# ---------------------------------------------------------------------------
# Detection round trip
# ---------------------------------------------------------------------------


def _assert_good_detection(page: DetectedPage | None, layout: SheetLayout, clean: np.ndarray) -> DetectedPage:
    assert page is not None, "sheet not detected"
    assert page.layout == layout
    assert page.warped.shape == (H, W, 3)
    assert page.homography.shape == (3, 3)
    r = layout.question_boxes["Q1"]
    crop = crop_questions(page)["Q1"]
    assert abs(crop.shape[0] - (r.h - 34 + 6)) <= 3 and abs(crop.shape[1] - (r.w + 12)) <= 3
    for qid in ("Q1", list(layout.question_boxes)[-1]):  # top and bottom of the page
        b = layout.question_boxes[qid]
        dx, dy = alignment_offset(page.warped, clean, (b.x, b.y, b.w, b.h))
        assert max(abs(dx), abs(dy)) <= 3, f"{qid} misaligned by ({dx}, {dy}) px"
    return page


def test_alignment_metric_detects_misalignment(clean: np.ndarray, layout: SheetLayout) -> None:
    r = layout.question_boxes["Q2"]
    rect = (r.x, r.y, r.w, r.h)
    assert alignment_offset(clean, clean, rect) == (0, 0)
    assert alignment_offset(np.roll(clean, 7, axis=0), clean, rect) == (0, 7)
    assert alignment_offset(np.roll(clean, -5, axis=1), clean, rect) == (-5, 0)


def test_detect_clean_render(key: AnswerKey, layout: SheetLayout, clean: np.ndarray) -> None:
    page = _assert_good_detection(detect_sheet(clean, key), layout, clean)
    assert page.markers_found == 4
    assert page.qr_read and page.content_fingerprint == key.fingerprint()
    h = page.homography / page.homography[2, 2]
    assert np.allclose(h[:2, :2], np.eye(2), atol=0.005) and np.abs(h[:2, 2]).max() < 0.25  # identity to sub-pixel
    assert np.abs(h[2, :2]).max() < 1e-5


def test_detect_finds_right_page_of_multipage_key(big_key: AnswerKey) -> None:
    layouts = generate_layouts(big_key)
    second = to_bgr(render_sheet(big_key, layouts[1]))
    page = detect_sheet(photo(second, seed=5), big_key)
    assert page is not None
    assert page.layout.page_index == 1
    assert list(crop_questions(page)) == list(layouts[1].question_boxes)


ROBUSTNESS = {
    "perspective": {"jitter": 0.08, "seed": 11},
    "rot90": {"rotate": 90, "seed": 12},
    "rot180": {"rotate": 180, "seed": 13},
    "rot270": {"rotate": 270, "seed": 14},
    "scale60": {"scale": 0.6, "seed": 15},
    "dark_noisy": {"darken": 0.55, "noise": 12.0, "seed": 16},
    "blur_shadow_jpeg": {"blur": 2.0, "shadow": True, "jpeg": 40, "seed": 18},
    "everything": {"rotate": 90, "scale": 0.6, "darken": 0.55, "noise": 10.0, "blur": 1.5, "jpeg": 50, "seed": 17},
}


@pytest.mark.parametrize("case", list(ROBUSTNESS))
def test_detect_robust_to_phone_photo_conditions(
    case: str, key: AnswerKey, layout: SheetLayout, clean: np.ndarray, written: np.ndarray
) -> None:
    img = photo(written, **ROBUSTNESS[case])  # type: ignore[arg-type]
    page = _assert_good_detection(detect_sheet(img, key), layout, clean)
    assert page.markers_found == 4


def test_detect_large_phone_photo_quickly(
    key: AnswerKey, layout: SheetLayout, clean: np.ndarray, written: np.ndarray
) -> None:
    img = photo(written, canvas=(3000, 4000), seed=21)
    assert img.shape[:2] == (4000, 3000)
    t0 = time.perf_counter()
    page = detect_sheet(img, key)
    elapsed = time.perf_counter() - t0
    _assert_good_detection(page, layout, clean)
    assert elapsed < 3.0, f"detection took {elapsed:.2f}s on a 12 MP image"


def test_detect_accepts_greyscale(key: AnswerKey, layout: SheetLayout, clean: np.ndarray, written: np.ndarray) -> None:
    grey = cv2.cvtColor(photo(written, seed=22), cv2.COLOR_BGR2GRAY)
    page = detect_sheet(grey, key)
    assert page is not None and page.warped.shape == (H, W, 3)


def test_detect_with_one_marker_hidden(
    key: AnswerKey, layout: SheetLayout, clean: np.ndarray, written: np.ndarray
) -> None:
    covered = written.copy()
    cv2.rectangle(covered, (W - 125, H - 125), (W - 25, H - 25), (255, 255, 255), -1)  # thumb over BR marker
    page = _assert_good_detection(detect_sheet(photo(covered, jitter=0.03, seed=23), key), layout, clean)
    assert page.markers_found == 3


def test_detect_ignores_a_decoy_marker(
    key: AnswerKey, layout: SheetLayout, clean: np.ndarray, written: np.ndarray
) -> None:
    """BR marker covered and a stray id-2 marker (e.g. a sticker or doodle) inside a box: use the 3 good ones."""
    img = written.copy()
    cv2.rectangle(img, (W - 125, H - 125), (W - 25, H - 25), (255, 255, 255), -1)
    decoy = cv2.aruco.generateImageMarker(cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50), 2, 70)
    r = layout.question_boxes["Q2"]
    img[r.y + 60 : r.y + 130, r.x + 500 : r.x + 570] = decoy[..., None]
    page = _assert_good_detection(detect_sheet(photo(img, jitter=0.03, seed=28), key), layout, clean)
    assert page.markers_found == 3


def test_detect_with_two_markers_hidden_returns_none(key: AnswerKey, written: np.ndarray) -> None:
    covered = written.copy()
    cv2.rectangle(covered, (W - 125, 25), (W - 25, H - 25), (255, 255, 255), -1)  # TR and BR gone
    assert detect_sheet(photo(covered, seed=24), key) is None


def test_detect_different_key_returns_none(
    key: AnswerKey, written: np.ndarray, caplog: pytest.LogCaptureFixture
) -> None:
    other = make_key(5, lines=2, title="A Different Quiz")
    assert other.layout_fingerprint() != key.layout_fingerprint()
    with caplog.at_level(logging.WARNING, logger="scriptmark.imaging.sheets"):
        assert detect_sheet(photo(written, seed=25), other) is None
    assert any("different exam" in r.getMessage() for r in caplog.records)


def test_detect_survives_key_edited_after_printing(
    key: AnswerKey, layout: SheetLayout, clean: np.ndarray, written: np.ndarray
) -> None:
    """Adding an accepted answer after the test was sat must not orphan the printed sheets (review T2-I1)."""
    edited = _edited(key, accept=["four", "4.0"])
    page = detect_sheet(photo(written, seed=31), edited)
    assert page is not None and page.qr_read
    assert page.layout.question_boxes == layout.question_boxes
    assert page.content_fingerprint == key.fingerprint() != edited.fingerprint()


def test_same_layout_different_key_is_accepted_but_content_differs(key: AnswerKey, written: np.ndarray) -> None:
    """Only the layout is matched: a different quiz with the same ids and line counts is accepted, and the
    printed content fingerprint is what tells the caller the key is not the one the sheet was printed from."""
    other = make_key(4, lines=3, title="Same Shape, Other Quiz")
    page = detect_sheet(written, other)
    assert page is not None and page.qr_read
    assert page.content_fingerprint == key.fingerprint() != other.fingerprint()


def test_detect_layout_change_returns_none(
    key: AnswerKey, written: np.ndarray, caplog: pytest.LogCaptureFixture
) -> None:
    moved = _edited(key, answer_lines=6)
    with caplog.at_level(logging.WARNING, logger="scriptmark.imaging.sheets"):
        assert detect_sheet(photo(written, seed=32), moved) is None
    assert any("different exam" in r.getMessage() for r in caplog.records)


@pytest.mark.parametrize("legacy_fp", ["content", "layout"])
def test_detect_accepts_legacy_three_field_qr(
    legacy_fp: str, key: AnswerKey, layout: SheetLayout, clean: np.ndarray
) -> None:
    fp = key.fingerprint() if legacy_fp == "content" else key.layout_fingerprint()
    old = layout.model_copy(update={"exam_fp": fp, "content_fp": None})
    img = to_bgr(render_sheet(key, old))
    assert cv2.QRCodeDetector().detectAndDecode(img)[0] == f"SM1|{fp}|0"
    page = _assert_good_detection(detect_sheet(photo(img, jitter=0.03, seed=33), key), layout, clean)
    assert page.qr_read
    assert page.content_fingerprint == (key.fingerprint() if legacy_fp == "content" else None)


def test_legacy_qr_of_other_exam_returns_none(key: AnswerKey, layout: SheetLayout) -> None:
    other = make_key(4, lines=3, title="Another quiz")
    old = layout.model_copy(update={"exam_fp": other.fingerprint(), "content_fp": None})
    assert detect_sheet(to_bgr(render_sheet(key, old)), key) is None


@pytest.mark.parametrize("kind", ["white", "grey", "noise", "page_without_markers"])
def test_detect_no_sheet_returns_none(kind: str, key: AnswerKey, written: np.ndarray) -> None:
    rng = np.random.default_rng(0)
    img = {
        "white": np.full((2000, 1500, 3), 255, np.uint8),
        "grey": np.full((2000, 1500, 3), 128, np.uint8),
        "noise": rng.integers(0, 255, (2000, 1500, 3), dtype=np.uint8),
        "page_without_markers": written[150:-150, 150:-150].copy(),
    }[kind]
    assert detect_sheet(img, key) is None


def _hide_qr(img: np.ndarray) -> np.ndarray:
    out = img.copy()
    qr = cv2.QRCodeDetector().detect(out)[1]
    assert qr is not None
    x0, y0 = qr.reshape(-1, 2).min(axis=0).astype(int) - 12
    x1, y1 = qr.reshape(-1, 2).max(axis=0).astype(int) + 12
    out[y0:y1, x0:x1] = 255
    return out


def test_unreadable_qr_single_page_key_falls_back_to_page_zero(
    key: AnswerKey, layout: SheetLayout, clean: np.ndarray
) -> None:
    page = detect_sheet(photo(_hide_qr(clean), seed=26), key)
    assert page is not None and page.layout == layout
    assert page.qr_read is False and page.content_fingerprint is None  # the caller must warn (review T2-I2)


def test_unrecognised_qr_single_page_key_is_not_read(key: AnswerKey, layout: SheetLayout) -> None:
    junk = layout.model_copy(update={"exam_fp": "zz", "content_fp": None})
    img = to_bgr(render_sheet(key, junk))
    # Overwrite the payload's prefix so it is not an SM1 code at all.
    page = detect_sheet(_replace_qr(img, "https://example.com/not-a-sheet"), key)
    assert page is not None and not page.qr_read


def _replace_qr(img: np.ndarray, payload: str) -> np.ndarray:
    out = _hide_qr(img)
    qr = sheets._qr_image(payload, sheets.QR_SIZE)
    arr = to_bgr(qr)
    out[sheets.QR_Y : sheets.QR_Y + arr.shape[0], sheets.QR_X : sheets.QR_X + arr.shape[1]] = arr
    return out


def test_unreadable_qr_multi_page_key_returns_none(big_key: AnswerKey) -> None:
    sheet = to_bgr(render_sheet(big_key, generate_layouts(big_key)[0]))
    assert detect_sheet(photo(_hide_qr(sheet), seed=27), big_key) is None


@pytest.mark.parametrize("f", [3, 4])
def test_warp_of_high_resolution_photo_is_antialiased(
    f: int, key: AnswerKey, layout: SheetLayout, clean: np.ndarray
) -> None:
    """Thin strokes in a 12-48 MP photo must be area-averaged, not point-sampled into dashes (review T2-M3).

    A 1-px slanted pencil line in a photo at f× canonical size: every canonical column it crosses should keep
    about the same amount of ink. Point sampling (plain INTER_LINEAR) gives a coefficient of variation of ~1.0+.
    """
    big = cv2.resize(clean, None, fx=f, fy=f, interpolation=cv2.INTER_NEAREST)
    r = layout.question_boxes["Q2"]
    rows = [r.y + 60 + 25 * k for k in range(4)]
    for y in rows:
        cv2.line(big, ((r.x + 30) * f, y * f), ((r.x + 1100) * f, (y + 9) * f), (60, 60, 60), 1, cv2.LINE_8)
    img = cv2.copyMakeBorder(big, 200, 200, 200, 200, cv2.BORDER_CONSTANT, value=(120, 125, 130))
    page = detect_sheet(img, key)
    assert page is not None
    grey = cv2.cvtColor(page.warped, cv2.COLOR_BGR2GRAY).astype(np.float64)
    ref = cv2.cvtColor(clean, cv2.COLOR_BGR2GRAY).astype(np.float64)  # minus the printed ruled lines
    for y in rows:
        band = np.s_[y - 3 : y + 14, r.x + 40 : r.x + 1090]
        ink = (ref[band] - grey[band]).sum(axis=0)
        assert ink.mean() == pytest.approx(195 / f, rel=0.25)  # ink is conserved...
        assert ink.std() / ink.mean() < 0.3, "aliased warp: the stroke is dashed"  # ...and evenly spread
    # The homography still maps full-resolution photo pixels to canonical pixels.
    pt = cv2.perspectiveTransform(np.array([[[200 + 600.0 * f, 200 + 900.0 * f]]]), page.homography).reshape(2)
    assert np.allclose(pt, [600 - (f - 1) / (2 * f), 900 - (f - 1) / (2 * f)], atol=1.0)


# ---------------------------------------------------------------------------
# Looks like a template (T2-C1: never send an unrecognised sheet as a whole page)
# ---------------------------------------------------------------------------


def _cover_markers(img: np.ndarray, ids: tuple[int, ...]) -> np.ndarray:
    out = img.copy()
    for i in ids:
        m = _marker_rects()[i]
        out[m.y - 15 : m.y + m.h + 15, m.x - 15 : m.x + m.w + 15] = 255
    return out


def test_looks_like_template_on_sheets(key: AnswerKey, clean: np.ndarray, written: np.ndarray) -> None:
    assert looks_like_template(clean)
    assert looks_like_template(photo(written, seed=40))
    two_hidden = _cover_markers(written, (1, 2))
    assert detect_sheet(photo(two_hidden, seed=41), key) is None
    assert looks_like_template(photo(two_hidden, seed=41))
    only_qr = _cover_markers(written, (0, 1, 2, 3))
    assert looks_like_template(only_qr)
    assert looks_like_template(cv2.cvtColor(photo(two_hidden, seed=42), cv2.COLOR_BGR2GRAY))
    other = make_key(6, lines=2, title="Some other exam")
    assert detect_sheet(written, other) is None and looks_like_template(written)


def test_looks_like_template_false_on_plain_pages(written: np.ndarray) -> None:
    rng = np.random.default_rng(1)
    plain = scribble(
        np.full((1754, 1240, 3), 250, np.uint8), [(60, y, 1100, 160) for y in range(80, 1600, 180)], seed=9
    )
    for img in (
        np.full((2000, 1500, 3), 255, np.uint8),
        rng.integers(0, 255, (2000, 1500, 3), dtype=np.uint8),
        plain,
        photo(plain, seed=43),
    ):
        assert not looks_like_template(img)


def test_looks_like_template_rejects_bad_input() -> None:
    with pytest.raises(ImageError):
        looks_like_template(np.zeros((0, 0), np.uint8))


# ---------------------------------------------------------------------------
# Cropping
# ---------------------------------------------------------------------------


def test_crop_questions_shapes_and_label_strip_excluded(layout: SheetLayout, clean: np.ndarray) -> None:
    page = DetectedPage(layout=layout, warped=clean.copy(), homography=np.eye(3), markers_found=4)
    crops = crop_questions(page)
    assert list(crops) == list(layout.question_boxes)
    assert crops["Q1"].shape == (166 - 34 + 6, 1160 + 12, 3)
    assert crop_questions(page, pad=0)["Q1"].shape == (166 - 34, 1160, 3)
    # The label text (drawn in the top 34 px of the box) is not in the crop: crop rows near the top are blank
    # apart from the box's side borders.
    top = cv2.cvtColor(crop_questions(page, pad=0)["Q1"], cv2.COLOR_BGR2GRAY)[:4, 8:-8]
    assert np.min(top) > 150


def test_crop_questions_never_returns_name_box(layout: SheetLayout, written: np.ndarray) -> None:
    warped = written.copy()
    n = layout.name_box
    warped[n.y : n.y + n.h, n.x : n.x + n.w] = (0, 0, 255)  # paint the name area pure red
    page = DetectedPage(layout=layout, warped=warped, homography=np.eye(3), markers_found=4)
    for qid, crop in crop_questions(page, pad=20).items():
        red = (crop[..., 2] > 200) & (crop[..., 0] < 60) & (crop[..., 1] < 60)
        assert not red.any(), f"name box pixels leaked into crop {qid}"


def test_crops_are_copies(layout: SheetLayout, clean: np.ndarray) -> None:
    page = DetectedPage(layout=layout, warped=clean.copy(), homography=np.eye(3), markers_found=4)
    crop_questions(page)["Q1"][:] = 0
    assert page.warped.min() < 255 and (page.warped == clean).all()
