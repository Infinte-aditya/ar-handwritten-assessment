"""Best-effort redaction: blank regions of a page before it leaves the machine."""

from __future__ import annotations

import math

import cv2
import numpy as np

from scriptmark.models import BBox

DEFAULT_HEADER_FRACTION = 0.18
"""Top share of a page blanked before upload. Covers the name/roll box of a template sheet photographed
squarely (canonical rows 185-280 of 1754, i.e. up to 16 %) plus a margin, and the usual "name" line on plain
paper. Template sheets are never sent whole when they cannot be located precisely (see the engine)."""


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


def blank_header(img: np.ndarray, fraction: float = DEFAULT_HEADER_FRACTION) -> np.ndarray:
    """Return a copy with the top ``fraction`` of the page filled white (where names are usually written)."""
    if not 0.0 <= fraction <= 1.0:
        raise ValueError("fraction must be between 0 and 1")
    out = img.copy()
    out[: round(out.shape[0] * fraction)] = 255
    return out


def blank_quad(img: np.ndarray, corners_px: np.ndarray, *, margin: int = 0) -> np.ndarray:
    """Return a copy with the quadrilateral ``corners_px`` (4×2 pixel coordinates, any order around the shape)
    filled white, grown by ``margin`` px on every side. Parts outside the image are ignored."""
    if margin < 0:
        raise ValueError("margin must be >= 0")
    out = img.copy()
    mask = np.zeros(out.shape[:2], np.uint8)
    pts = np.rint(np.asarray(corners_px, np.float64).reshape(-1, 2)).astype(np.int32)
    cv2.fillConvexPoly(mask, cv2.convexHull(pts), 255)
    grown = cv2.dilate(mask, np.ones((2 * margin + 1, 2 * margin + 1), np.uint8)) if margin else mask
    out[grown > 0] = 255
    return out
