from __future__ import annotations

import numpy as np
import pytest

from scriptmark.imaging.redact import DEFAULT_HEADER_FRACTION, blank_header, blank_quad, blank_rect
from scriptmark.imaging.sheets import generate_layouts, render_sheet
from scriptmark.models import BBox

from ._synth import make_key, scribble, to_bgr


def _page(h: int = 400, w: int = 300) -> np.ndarray:
    return np.zeros((h, w, 3), np.uint8)


def test_blank_rect_fills_white_only_inside_box() -> None:
    img = _page()
    out = blank_rect(img, BBox(x=0.1, y=0.25, w=0.5, h=0.25))
    assert (out[100:200, 30:180] == 255).all()
    mask = np.zeros(out.shape[:2], bool)
    mask[100:200, 30:180] = True
    assert (out[~mask] == 0).all()


def test_blank_rect_does_not_mutate_input() -> None:
    img = _page()
    blank_rect(img, BBox(x=0, y=0, w=1, h=1))
    assert (img == 0).all()


def test_blank_rect_covers_fractional_edges_and_greyscale() -> None:
    img = np.zeros((101, 101), np.uint8)
    out = blank_rect(img, BBox(x=0.333, y=0.333, w=0.333, h=0.333))
    # Partially covered edge pixels are blanked too (redaction errs on the side of hiding).
    assert (out[33:68, 33:68] == 255).all()
    assert out.ndim == 2


def test_blank_rect_full_page() -> None:
    out = blank_rect(_page(), BBox(x=0, y=0, w=1, h=1))
    assert (out == 255).all()


def test_blank_header_default_fraction() -> None:
    assert pytest.approx(0.18) == DEFAULT_HEADER_FRACTION
    out = blank_header(_page(h=1000))
    assert (out[:180] == 255).all()
    assert (out[180:] == 0).all()


def test_blank_header_default_covers_template_name_box() -> None:
    """A whole template page blanked with the default header leaves nothing of the name box (review T2-C1)."""
    key = make_key(3)
    (layout,) = generate_layouts(key)
    n = layout.name_box
    page = scribble(to_bgr(render_sheet(key, layout)), [(n.x, n.y, n.w, n.h)], seed=5)
    assert (page[n.y : n.y + n.h, n.x : n.x + n.w] < 128).sum() > 1000  # a name really was written
    out = blank_header(page)
    margin = 10
    assert (out[: n.y + n.h + margin] == 255).all()


def test_blank_header_custom_fraction_and_no_mutation() -> None:
    img = _page(h=200)
    out = blank_header(img, fraction=0.5)
    assert (out[:100] == 255).all() and (out[100:] == 0).all()
    assert (img == 0).all()
    assert (blank_header(img, fraction=0.0) == 0).all()


@pytest.mark.parametrize("fraction", [-0.1, 1.5])
def test_blank_header_rejects_bad_fraction(fraction: float) -> None:
    with pytest.raises(ValueError):
        blank_header(_page(), fraction=fraction)


def test_blank_quad_fills_polygon_with_margin_only() -> None:
    img = _page(h=200, w=200)
    quad = np.array([[50, 50], [150, 60], [140, 150], [60, 140]], np.float64)
    out = blank_quad(img, quad, margin=3)
    assert (out[70:130, 70:130] == 255).all()
    assert out[50, 50].tolist() == [255, 255, 255]  # corners themselves covered
    assert out[47, 50].tolist() == [255, 255, 255]  # ... plus the margin
    assert (out[:40] == 0).all() and (out[165:] == 0).all() and (out[:, :40] == 0).all()
    assert (img == 0).all()


def test_blank_quad_clips_to_image_and_greyscale() -> None:
    img = np.zeros((100, 100), np.uint8)
    out = blank_quad(img, np.array([[-50, -50], [60, -50], [60, 40], [-50, 40]], np.float64))
    assert (out[:40, :60] == 255).all() and (out[45:] == 0).all()
