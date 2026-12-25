from __future__ import annotations

import numpy as np
import pytest

from scriptmark.imaging.redact import blank_header, blank_rect
from scriptmark.models import BBox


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
    out = blank_header(_page(h=1000))
    assert (out[:120] == 255).all()
    assert (out[120:] == 0).all()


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
