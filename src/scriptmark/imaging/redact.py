"""Best-effort redaction: blank regions of a page before it leaves the machine."""

from __future__ import annotations

import math

import numpy as np

from scriptmark.models import BBox


def blank_rect(img: np.ndarray, rect_norm: BBox) -> np.ndarray:
    """Return a copy with the normalised box filled white (partially covered edge pixels included).

    ``rect_norm.page`` is ignored: the caller passes the image of the right page.
    """
    out = img.copy()
    h, w = out.shape[:2]
    x0, y0 = math.floor(rect_norm.x * w), math.floor(rect_norm.y * h)
    x1 = min(w, math.ceil((rect_norm.x + rect_norm.w) * w))
    y1 = min(h, math.ceil((rect_norm.y + rect_norm.h) * h))
    out[y0:y1, x0:x1] = 255
    return out


def blank_header(img: np.ndarray, fraction: float = 0.12) -> np.ndarray:
    """Return a copy with the top ``fraction`` of the page filled white (where names are usually written)."""
    if not 0.0 <= fraction <= 1.0:
        raise ValueError("fraction must be between 0 and 1")
    out = img.copy()
    out[: round(out.shape[0] * fraction)] = 255
    return out
