"""Synthetic "phone photo" helpers for imaging tests (no real photos needed)."""

from __future__ import annotations

import cv2
import numpy as np

from scriptmark.models import AnswerKey


def make_key(n: int = 4, lines: int = 3, title: str = "Unit Test Quiz") -> AnswerKey:
    """An answer key with ``n`` exact questions of ``lines`` writing lines each."""
    return AnswerKey.model_validate(
        {
            "title": title,
            "questions": [
                {
                    "id": f"Q{i}",
                    "prompt": f"What is {i} + {i}? Show your working clearly.",
                    "marks": 2,
                    "answer": str(2 * i),
                    "answer_lines": lines,
                }
                for i in range(1, n + 1)
            ],
        }
    )


def to_bgr(pil_img: object) -> np.ndarray:
    """PIL RGB image -> BGR uint8 array."""
    arr = np.asarray(pil_img.convert("RGB"))  # type: ignore[attr-defined]
    return cv2.cvtColor(arr, cv2.COLOR_RGB2BGR)


def scribble(img: np.ndarray, rects: list[tuple[int, int, int, int]], seed: int = 0) -> np.ndarray:
    """Draw fake handwriting (random wobbly pen strokes) inside each ``(x, y, w, h)`` rect."""
    rng = np.random.default_rng(seed)
    out = img.copy()
    for x, y, w, h in rects:
        for _ in range(6):
            n = int(rng.integers(5, 12))
            x0 = int(rng.integers(x + 10, x + max(11, w // 2)))
            y0 = int(rng.integers(y + 45, max(y + 46, y + h - 10)))
            xs = x0 + np.cumsum(rng.integers(5, 25, n))
            ys = y0 + rng.integers(-12, 12, n)
            pts = np.stack([np.clip(xs, x, x + w - 2), np.clip(ys, y, y + h - 2)], axis=1).astype(np.int32)
            cv2.polylines(out, [pts], False, (90, 40, 20), 3, cv2.LINE_AA)
    return out


def photo(
    sheet: np.ndarray,
    *,
    canvas: tuple[int, int] = (2200, 2900),
    jitter: float = 0.08,
    scale: float = 1.0,
    rotate: int = 0,
    darken: float = 1.0,
    noise: float = 0.0,
    blur: float = 0.0,
    shadow: bool = False,
    jpeg: int = 0,
    seed: int = 1,
) -> np.ndarray:
    """Simulate a phone photo: perspective-jittered sheet on a grey background, then rotate/scale/darken/noise,
    optional defocus blur (sigma), a lighting gradient across the page, and JPEG compression (quality)."""
    rng = np.random.default_rng(seed)
    cw, ch = canvas
    h, w = sheet.shape[:2]
    # Sheet nominally centred covering ~75% of the canvas, corners jittered by ±jitter of canvas size.
    sw, sh = 0.75 * cw, 0.75 * cw * h / w
    if sh > 0.85 * ch:
        sh, sw = 0.85 * ch, 0.85 * ch * w / h
    x0, y0 = (cw - sw) / 2, (ch - sh) / 2
    dst = np.array([[x0, y0], [x0 + sw, y0], [x0 + sw, y0 + sh], [x0, y0 + sh]], np.float32)
    dst += rng.uniform(-jitter, jitter, (4, 2)).astype(np.float32) * np.array([cw, ch], np.float32) * 0.5
    src = np.array([[0, 0], [w, 0], [w, h], [0, h]], np.float32)
    m = cv2.getPerspectiveTransform(src, dst)
    bg = np.full((ch, cw, 3), (120, 125, 130), np.uint8)
    out = cv2.warpPerspective(sheet, m, (cw, ch), dst=bg, borderMode=cv2.BORDER_TRANSPARENT, flags=cv2.INTER_LINEAR)
    if rotate == 90:
        out = cv2.rotate(out, cv2.ROTATE_90_CLOCKWISE)
    elif rotate == 180:
        out = cv2.rotate(out, cv2.ROTATE_180)
    elif rotate == 270:
        out = cv2.rotate(out, cv2.ROTATE_90_COUNTERCLOCKWISE)
    if scale != 1.0:
        out = cv2.resize(out, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    if darken != 1.0 or noise:
        f = out.astype(np.float32) * darken
        if noise:
            f += rng.normal(0, noise, f.shape).astype(np.float32)
        out = np.clip(f, 0, 255).astype(np.uint8)
    if blur:
        out = cv2.GaussianBlur(out, (0, 0), blur)
    if shadow:
        oh, ow = out.shape[:2]
        gain = (
            np.linspace(1.0, 0.35, ow, dtype=np.float32)[None, :] * np.linspace(1.0, 0.8, oh, dtype=np.float32)[:, None]
        )
        out = np.clip(out * gain[..., None], 0, 255).astype(np.uint8)
    if jpeg:
        decoded = cv2.imdecode(cv2.imencode(".jpg", out, [cv2.IMWRITE_JPEG_QUALITY, jpeg])[1], cv2.IMREAD_COLOR)
        assert decoded is not None
        out = decoded
    return out


def alignment_offset(warped: np.ndarray, reference: np.ndarray, rect: tuple[int, int, int, int]) -> tuple[int, int]:
    """Pixel shift ``(dx, dy)`` of the printed content of ``rect`` in ``warped`` relative to ``reference``.

    Found by normalised cross-correlation of the reference box (with a 10 px margin) inside a ±10 px search window,
    so ``(0, 0)`` means the warp put the box exactly where the canonical layout has it.
    """
    x, y, w, h = rect
    m = 10
    a = cv2.cvtColor(warped, cv2.COLOR_BGR2GRAY)[y - 2 * m : y + h + 2 * m, x - 2 * m : x + w + 2 * m]
    b = cv2.cvtColor(reference, cv2.COLOR_BGR2GRAY)[y - m : y + h + m, x - m : x + w + m]
    res = cv2.matchTemplate(a.astype(np.float32), b.astype(np.float32), cv2.TM_CCOEFF_NORMED)
    _, _, _, (lx, ly) = cv2.minMaxLoc(res)
    return lx - m, ly - m
