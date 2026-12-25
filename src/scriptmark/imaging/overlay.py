"""Draw mark overlays (coloured boxes + label badges) on page images."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from scriptmark.models import BBox, Status

# BGR
COLOURS: dict[str, tuple[int, int, int]] = {
    "full": (80, 160, 40),
    "partial": (0, 170, 240),
    "zero": (50, 50, 215),
    "review": (170, 60, 140),
}
FILL_ALPHA = 0.22


@dataclass(frozen=True)
class OverlayItem:
    bbox: BBox
    label: str
    status: Status | Literal["review"]
    note: str = ""


def _glyph(img: np.ndarray, status: str, cx: int, cy: int, r: int) -> None:
    """Draw a tick / cross / tilde / question mark in white with cv2 lines."""
    white = (255, 255, 255)
    t = max(2, r // 4)
    if status == "full":
        pts = [(cx - r, cy), (cx - r // 3, cy + r * 2 // 3), (cx + r, cy - r * 2 // 3)]
        cv2.polylines(img, [np.array(pts, np.int32)], False, white, t, cv2.LINE_AA)
    elif status == "zero":
        cv2.line(img, (cx - r, cy - r), (cx + r, cy + r), white, t, cv2.LINE_AA)
        cv2.line(img, (cx - r, cy + r), (cx + r, cy - r), white, t, cv2.LINE_AA)
    elif status == "partial":
        xs = np.linspace(cx - r, cx + r, 12)
        pts = [(int(x), int(cy + (r // 2) * np.sin((x - cx + r) / (2 * r) * 2 * np.pi))) for x in xs]
        cv2.polylines(img, [np.array(pts, np.int32)], False, white, t, cv2.LINE_AA)
    else:
        cv2.ellipse(img, (cx, cy - r // 3), (r // 2, r // 2), 0, 180, 400, white, t, cv2.LINE_AA)
        cv2.line(img, (cx + r // 2 - 1, cy - r // 3 + 2), (cx, cy + r // 6), white, t, cv2.LINE_AA)
        cv2.circle(img, (cx, cy + r * 2 // 3), max(1, t // 2 + 1), white, -1, cv2.LINE_AA)


def draw_overlay(img: np.ndarray, items: list[OverlayItem], page: int = 0) -> np.ndarray:
    """Return a copy of ``img`` (BGR) with each item of ``page`` boxed and badged."""
    out = img.copy()
    h, w = out.shape[:2]
    shaded = out.copy()
    boxes: list[tuple[OverlayItem, int, int, int, int]] = []
    for it in items:
        if it.bbox.page != page:
            continue
        x0, y0 = int(it.bbox.x * w), int(it.bbox.y * h)
        x1, y1 = int((it.bbox.x + it.bbox.w) * w), int((it.bbox.y + it.bbox.h) * h)
        cv2.rectangle(shaded, (x0, y0), (x1, y1), COLOURS[it.status], -1)
        boxes.append((it, x0, y0, x1, y1))
    if not boxes:
        return out
    out = cv2.addWeighted(shaded, FILL_ALPHA, out, 1 - FILL_ALPHA, 0)
    thick = max(2, w // 400)
    for it, x0, y0, x1, y1 in boxes:
        cv2.rectangle(out, (x0, y0), (x1, y1), COLOURS[it.status], thick, cv2.LINE_AA)

    font = ImageFont.load_default(size=max(12, w // 30))
    badges: list[tuple[int, int, str]] = []
    probe = ImageDraw.Draw(Image.new("RGB", (1, 1)))
    for it, _x0, y0, x1, _y1 in boxes:
        tb = probe.textbbox((0, 0), it.label, font=font)
        tw, th = int(tb[2] - tb[0]), int(tb[3] - tb[1])
        pad = max(3, th // 4)
        gr = max(5, th // 2)
        bw, bh = pad * 3 + 2 * gr + tw, th + 2 * pad
        bx1 = min(w, max(bw, x1))
        by0 = y0 - bh if y0 - bh >= 0 else y0
        bx0 = bx1 - bw
        cv2.rectangle(out, (bx0, by0), (bx1, by0 + bh), COLOURS[it.status], -1)
        _glyph(out, it.status, bx0 + pad + gr, by0 + bh // 2, gr)
        badges.append((bx0 + 2 * pad + 2 * gr, by0 + pad - int(tb[1]), it.label))

    pil = Image.fromarray(cv2.cvtColor(out, cv2.COLOR_BGR2RGB))
    draw = ImageDraw.Draw(pil)
    for tx, ty, label in badges:
        draw.text((tx, ty), label, font=font, fill=(255, 255, 255))
    return cv2.cvtColor(np.asarray(pil), cv2.COLOR_RGB2BGR)


def to_png_bytes(img: np.ndarray) -> bytes:
    ok, buf = cv2.imencode(".png", img)
    if not ok:
        raise ValueError("PNG encoding failed")
    return buf.tobytes()
