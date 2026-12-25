from __future__ import annotations

import cv2
import numpy as np

from scriptmark.imaging import overlay
from scriptmark.models import BBox


def _img() -> np.ndarray:
    return np.full((400, 600, 3), 255, dtype=np.uint8)


def test_pixels_change_inside_bbox_only() -> None:
    img = _img()
    item = overlay.OverlayItem(bbox=BBox(x=0.2, y=0.3, w=0.3, h=0.3), label="2/3", status="partial")
    out = overlay.draw_overlay(img, [item])
    diff = np.any(out != img, axis=2)
    x0, y0, x1, y1 = 120, 120, 300, 240
    assert diff[y0 + 5 : y1 - 5, x0 + 5 : x1 - 5].any()
    # far from the box (and its badge) nothing changes
    assert not diff[:60, :].any()
    assert not diff[:, :60].any()
    assert not diff[350:, :].any()


def test_input_not_mutated_and_shape_kept() -> None:
    img = _img()
    before = img.copy()
    out = overlay.draw_overlay(img, [overlay.OverlayItem(BBox(x=0.1, y=0.1, w=0.2, h=0.2), "1/1", "full")])
    assert np.array_equal(img, before)
    assert out.shape == img.shape and out is not img


def test_other_page_skipped() -> None:
    img = _img()
    item = overlay.OverlayItem(BBox(x=0.1, y=0.1, w=0.3, h=0.3, page=1), "0/1", "zero")
    assert np.array_equal(overlay.draw_overlay(img, [item], page=0), img)
    assert not np.array_equal(overlay.draw_overlay(img, [item], page=1), img)


def test_status_colours_differ() -> None:
    img = _img()
    box = BBox(x=0.3, y=0.4, w=0.3, h=0.3)
    cols = []
    for st in ("full", "partial", "zero", "review"):
        out = overlay.draw_overlay(img, [overlay.OverlayItem(box, "1/2", st)])  # type: ignore[arg-type]
        cols.append(tuple(int(v) for v in out[200, 250]))
    assert len(set(cols)) == 4


def test_png_bytes_decode() -> None:
    data = overlay.to_png_bytes(_img())
    assert data[:8] == b"\x89PNG\r\n\x1a\n"
    dec = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
    assert dec.shape == (400, 600, 3)
