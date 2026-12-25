"""Printable template answer sheets: layout, rendering, detection in photos, and cropping.

A sheet is an A4 page at 150 dpi (1240×1754 "canonical" pixels) with four ArUco markers in the corners
(``DICT_4X4_50``, ids 0–3 = TL, TR, BR, BL), a QR code ``SM1|{layout_fp}|{page_index}|{content_fp}``, a name/roll
box that is never sent to the model, and one box per question. A photo of a filled-in sheet is located via the
markers, warped back to canonical pixels, and each question box is cropped exactly.

``layout_fp`` (``AnswerKey.layout_fingerprint``) identifies the printed geometry, so editing accepted answers or
rubric text after printing does not orphan the sheets; ``content_fp`` (``AnswerKey.fingerprint``) records the exact
key the sheets were printed from, so the caller can say when it has changed since. Sheets printed before the
4-field payload (``SM1|{fp}|{page_index}``) are still accepted.
"""

from __future__ import annotations

import functools
import logging
import os
import re
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from pydantic import BaseModel, ConfigDict, Field

from scriptmark.imaging.preprocess import ImageError, downscale, enhance
from scriptmark.models import AnswerKey, BBox

log = logging.getLogger(__name__)

# --- Canonical geometry (pixels at 150 dpi) --------------------------------------------------------------
PAGE_W, PAGE_H = 1240, 1754
MARKER_SIZE = 70
MARKER_MARGIN = 40
ARUCO_DICT = cv2.aruco.DICT_4X4_50
MARKER_IDS = (0, 1, 2, 3)  # TL, TR, BR, BL

BOX_X = MARKER_MARGIN
BOX_W = PAGE_W - 2 * MARKER_MARGIN
LINE_HEIGHT = 42
BOX_HEADER = 40
LABEL_STRIP = 34
BOX_GAP = 14

QR_SIZE = 150
QR_X, QR_Y = PAGE_W - MARKER_MARGIN - MARKER_SIZE - 20 - QR_SIZE, 22
TITLE_X = MARKER_MARGIN + MARKER_SIZE + 20
NAME_Y, NAME_H = 185, 95
CONTENT_TOP = NAME_Y + NAME_H + 20
CONTENT_BOTTOM = PAGE_H - MARKER_MARGIN - MARKER_SIZE - 20

QR_PREFIX = "SM1"
FONT_ENV = "SCRIPTMARK_SHEET_FONT"
"""Environment variable naming a TrueType/OpenType font for printed sheets (e.g. one covering your script)."""
_WINDOWS_FONTS = Path(os.environ.get("WINDIR", r"C:\Windows")) / "Fonts"
FONT_CANDIDATES: tuple[str, ...] = (
    "/usr/share/fonts/noto/NotoSans-Regular.ttf",  # Arch
    "/usr/share/fonts/truetype/noto/NotoSans-Regular.ttf",  # Debian / Ubuntu
    "/usr/share/fonts/google-noto/NotoSans-Regular.ttf",  # Fedora
    "/usr/share/fonts/opentype/noto/NotoSans-Regular.ttf",
    "/Library/Fonts/NotoSans-Regular.ttf",  # macOS, user-installed Noto
    "/System/Library/Fonts/Supplemental/Arial Unicode.ttf",  # macOS
    "/Library/Fonts/Arial Unicode.ttf",
    str(_WINDOWS_FONTS / "Nirmala.ttf"),  # Windows: Latin plus the Indic scripts
    str(_WINDOWS_FONTS / "segoeui.ttf"),
    str(_WINDOWS_FONTS / "arial.ttf"),
    "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    "/usr/share/fonts/TTF/DejaVuSans.ttf",
)
"""Fonts tried in order when ``SCRIPTMARK_SHEET_FONT`` is unset; Pillow's Latin-only default is the last resort."""
NAME_LABEL = "Name / Roll no. (not sent to AI)"

DETECT_MAX_SIDE = 1600
"""Markers are searched on a copy downscaled to this long side; the warp uses the full-resolution image."""
MAX_REPROJECTION_PX = 12.0
"""Mean marker-corner reprojection error (canonical px) above which a detection is rejected as inconsistent."""
WARP_MAX_OVERSAMPLE = 1.25
"""Photos where the sheet is larger than this many times canonical size are shrunk (area-averaged) to it before
the warp, so thin pencil strokes are averaged rather than point-sampled into gaps and moiré."""

INK = (30, 30, 30)
BORDER = (70, 70, 70)
RULE = (205, 205, 205)


class Rect(BaseModel):
    """Axis-aligned box in canonical sheet pixels."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    x: int = Field(ge=0)
    y: int = Field(ge=0)
    w: int = Field(gt=0)
    h: int = Field(gt=0)


class SheetLayout(BaseModel):
    """Geometry of one printed template page."""

    model_config = ConfigDict(extra="forbid")

    exam_fp: str
    """Layout fingerprint (``AnswerKey.layout_fingerprint``) printed in the QR code and as "Exam …"."""
    content_fp: str | None = None
    """Fingerprint of the full key the sheet is printed from (``AnswerKey.fingerprint``); in the QR code."""
    page_index: int = Field(ge=0)
    page_count: int = Field(ge=1)
    width: int = PAGE_W
    height: int = PAGE_H
    name_box: Rect
    question_boxes: dict[str, Rect]

    def bbox(self, question_id: str) -> BBox:
        """Normalised (0..1) box of a question on this page; ``page`` is this layout's ``page_index``."""
        r = self.question_boxes[question_id]
        return BBox(
            x=r.x / self.width, y=r.y / self.height, w=r.w / self.width, h=r.h / self.height, page=self.page_index
        )


@dataclass(eq=False)
class DetectedPage:
    """A template page found in a photo and warped to canonical pixels."""

    layout: SheetLayout
    warped: np.ndarray = field(repr=False)
    homography: np.ndarray = field(repr=False)
    """3×3 matrix mapping full-resolution photo pixels to canonical sheet pixels."""
    markers_found: int = 4
    qr_read: bool = False
    """True when the QR code was decoded and matched this key; False when the page was assumed to be page 1 of a
    single-page key without reading it (the caller must then ask the teacher to check the script)."""
    content_fingerprint: str | None = None
    """``AnswerKey.fingerprint`` of the key the sheet was printed from, when the QR code says so."""


# --------------------------------------------------------------------------------------------------------
# Layout
# --------------------------------------------------------------------------------------------------------


def _marker_origins(width: int = PAGE_W, height: int = PAGE_H) -> dict[int, tuple[int, int]]:
    far_x, far_y = width - MARKER_MARGIN - MARKER_SIZE, height - MARKER_MARGIN - MARKER_SIZE
    return {0: (MARKER_MARGIN, MARKER_MARGIN), 1: (far_x, MARKER_MARGIN), 2: (far_x, far_y), 3: (MARKER_MARGIN, far_y)}


def _canonical_marker_corners() -> dict[int, np.ndarray]:
    """Each marker's 4 corners (marker's own TL, TR, BR, BL order, as ArUco reports them) in canonical px.

    OpenCV puts pixel centres at integer coordinates, so a marker filling pixels ``x .. x+s-1`` has its outer
    edges at ``x - 0.5`` and ``x + s - 0.5``.
    """
    s = MARKER_SIZE
    return {
        i: np.array([[x, y], [x + s, y], [x + s, y + s], [x, y + s]], np.float32) - 0.5
        for i, (x, y) in _marker_origins().items()
    }


def generate_layouts(key: AnswerKey) -> list[SheetLayout]:
    """Deterministically lay out the key's questions as stacked boxes, paginating as needed."""
    pages: list[dict[str, Rect]] = [{}]
    y = CONTENT_TOP
    for q in key.questions:
        h = BOX_HEADER + LINE_HEIGHT * q.answer_lines
        if y + h > CONTENT_BOTTOM and pages[-1]:
            pages.append({})
            y = CONTENT_TOP
        pages[-1][q.id] = Rect(x=BOX_X, y=y, w=BOX_W, h=h)
        y += h + BOX_GAP
    layout_fp, content_fp = key.layout_fingerprint(), key.fingerprint()
    name_box = Rect(x=BOX_X, y=NAME_Y, w=BOX_W, h=NAME_H)
    return [
        SheetLayout(
            exam_fp=layout_fp,
            content_fp=content_fp,
            page_index=i,
            page_count=len(pages),
            name_box=name_box,
            question_boxes=boxes,
        )
        for i, boxes in enumerate(pages)
    ]


# --------------------------------------------------------------------------------------------------------
# Rendering
# --------------------------------------------------------------------------------------------------------


def _font_path() -> str | None:
    """The configured sheet font if it exists, else the first known Unicode-capable font installed, else None."""
    configured = os.environ.get(FONT_ENV, "").strip()
    if configured:
        if Path(configured).is_file():
            return configured
        _warn_missing_font(configured)
    return next((p for p in FONT_CANDIDATES if Path(p).is_file()), None)


@functools.lru_cache(maxsize=8)
def _warn_missing_font(path: str) -> None:
    log.warning("%s=%r does not exist; using a built-in font for answer sheets", FONT_ENV, path)


@functools.lru_cache(maxsize=32)
def _load_font(path: str | None, size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    if path is not None:
        try:
            return ImageFont.truetype(path, size)
        except OSError:
            log.warning("could not load sheet font %r; using Pillow's default font", path)
    return ImageFont.load_default(size=size)


def _font(size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    """Font for sheet text: ``SCRIPTMARK_SHEET_FONT``, else a known Unicode TTF (Noto Sans...), else Pillow's."""
    return _load_font(_font_path(), size)


def _fit(draw: ImageDraw.ImageDraw, text: str, font: ImageFont.FreeTypeFont | ImageFont.ImageFont, max_w: float) -> str:
    """Collapse whitespace and truncate with an ellipsis so the text fits on one line of ``max_w`` px."""
    text = re.sub(r"\s+", " ", text).strip()
    if draw.textlength(text, font=font) <= max_w:
        return text
    lo, hi = 0, len(text)
    while lo < hi:
        mid = (lo + hi + 1) // 2
        if draw.textlength(text[:mid].rstrip() + "…", font=font) <= max_w:
            lo = mid
        else:
            hi = mid - 1
    return text[:lo].rstrip() + "…"


def qr_payload(exam_fp: str, page_index: int, content_fp: str | None = None) -> str:
    """Text encoded in a sheet's QR code: ``SM1|{layout_fp}|{page_index}|{content_fp}`` (3 fields without one)."""
    base = f"{QR_PREFIX}|{exam_fp}|{page_index}"
    return base if content_fp is None else f"{base}|{content_fp}"


def _qr_image(payload: str, size: int) -> Image.Image:
    """Black-on-white QR (with ≥4-module quiet zone) scaled by whole pixels to at most ``size`` px."""
    matrix = cv2.QRCodeEncoder.create().encode(payload)  # 1 px per module, includes a 2-module quiet zone
    matrix = cv2.copyMakeBorder(matrix, 2, 2, 2, 2, cv2.BORDER_CONSTANT, value=255)
    scale = max(1, size // matrix.shape[0])
    big = cv2.resize(matrix, None, fx=scale, fy=scale, interpolation=cv2.INTER_NEAREST)
    return Image.fromarray(big).convert("RGB")


def render_sheet(key: AnswerKey, layout: SheetLayout) -> Image.Image:
    """Render one printable template page (RGB, canonical size)."""
    img = Image.new("RGB", (layout.width, layout.height), "white")
    draw = ImageDraw.Draw(img)

    aruco = cv2.aruco.getPredefinedDictionary(ARUCO_DICT)
    for marker_id, (x, y) in _marker_origins(layout.width, layout.height).items():
        marker = cv2.aruco.generateImageMarker(aruco, marker_id, MARKER_SIZE)
        img.paste(Image.fromarray(marker).convert("RGB"), (x, y))

    qr = _qr_image(qr_payload(layout.exam_fp, layout.page_index, layout.content_fp), QR_SIZE)
    off = (QR_SIZE - qr.width) // 2
    img.paste(qr, (QR_X + off, QR_Y + off))

    text_w = QR_X - 20 - TITLE_X
    title = f"{key.title} — page {layout.page_index + 1}/{layout.page_count}"
    draw.text((TITLE_X, 44), _fit(draw, title, _font(30), text_w), font=_font(30), fill=INK)
    draw.text((TITLE_X, 88), f"Exam {layout.exam_fp}", font=_font(22), fill=INK)
    draw.text(
        (TITLE_X, 120),
        _fit(draw, "Write only inside the boxes. Do not fold or cover the corner squares.", _font(18), text_w),
        font=_font(18),
        fill=BORDER,
    )

    n = layout.name_box
    draw.rectangle((n.x, n.y, n.x + n.w - 1, n.y + n.h - 1), outline=BORDER, width=2)
    draw.text((n.x + 10, n.y + 8), NAME_LABEL, font=_font(18), fill=BORDER)

    for qid, r in layout.question_boxes.items():
        q = key.question(qid)
        draw.rectangle((r.x, r.y, r.x + r.w - 1, r.y + r.h - 1), outline=BORDER, width=2)
        label = f"{q.id} ({q.marks:g} marks) {q.prompt}"
        draw.text((r.x + 10, r.y + 7), _fit(draw, label, _font(20), r.w - 20), font=_font(20), fill=INK)
        for k in range(1, q.answer_lines):
            ly = r.y + BOX_HEADER + LINE_HEIGHT * k
            draw.line((r.x + 12, ly, r.x + r.w - 13, ly), fill=RULE, width=1)
    return img


def render_sheets_pdf(key: AnswerKey, path: str | Path) -> list[SheetLayout]:
    """Write all template pages of ``key`` to a multipage PDF (150 dpi) and return their layouts."""
    layouts = generate_layouts(key)
    pages = [render_sheet(key, lay) for lay in layouts]
    pages[0].save(Path(path), "PDF", save_all=True, append_images=pages[1:], resolution=150)
    return layouts


# --------------------------------------------------------------------------------------------------------
# Detection
# --------------------------------------------------------------------------------------------------------


def _as_bgr(img: np.ndarray) -> np.ndarray:
    if not isinstance(img, np.ndarray) or img.size == 0 or img.dtype != np.uint8:
        raise ImageError("expected a non-empty uint8 image array")
    if img.ndim == 2:
        return cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    if img.ndim == 3 and img.shape[2] == 4:
        return cv2.cvtColor(img, cv2.COLOR_BGRA2BGR)
    if img.ndim == 3 and img.shape[2] == 3:
        return img
    raise ImageError(f"unsupported image shape {img.shape}")


@functools.lru_cache(maxsize=1)
def _aruco_detector() -> cv2.aruco.ArucoDetector:
    params = cv2.aruco.DetectorParameters()
    params.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
    return cv2.aruco.ArucoDetector(cv2.aruco.getPredefinedDictionary(ARUCO_DICT), params)


def _find_markers(grey: np.ndarray) -> dict[int, np.ndarray]:
    """Sheet markers (ids 0–3) found in ``grey`` as ``{id: 4×2 corners}``; duplicates keep the largest."""
    corners, ids, _ = _aruco_detector().detectMarkers(grey)
    found: dict[int, np.ndarray] = {}
    if ids is None:
        return found
    for c, marker_id in zip(corners, ids.ravel(), strict=True):
        i = int(marker_id)
        quad = c.reshape(4, 2).astype(np.float32)
        if i in MARKER_IDS and (i not in found or cv2.contourArea(quad) > cv2.contourArea(found[i])):
            found[i] = quad
    return found


def _locate_markers(bgr: np.ndarray) -> dict[int, np.ndarray]:
    """Find markers on a downscaled copy (original, enhanced, equalised), then full-res if still incomplete.

    Corners are returned in full-resolution pixel coordinates.
    """
    small, scale = downscale(bgr, DETECT_MAX_SIDE)
    grey = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
    found: dict[int, np.ndarray] = {}
    variants = (lambda: grey, lambda: enhance(grey), lambda: cv2.equalizeHist(grey))
    for make in variants:
        for i, quad in _find_markers(make()).items():
            found.setdefault(i, quad)
        if len(found) == 4:
            break
    found = {i: (q + 0.5) / scale - 0.5 for i, q in found.items()}  # pixel-centre aware rescale
    if len(found) < 4 and scale < 0.75:  # small sheet in a big photo: markers may vanish when downscaled
        for i, quad in _find_markers(cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)).items():
            found.setdefault(i, quad)
    return found


def _fit_homography(src: dict[int, np.ndarray]) -> np.ndarray | None:
    """Least-squares homography from all corners of the given markers to their canonical positions."""
    canon = _canonical_marker_corners()
    ids = sorted(src)
    h, _ = cv2.findHomography(np.concatenate([src[i] for i in ids]), np.concatenate([canon[i] for i in ids]), 0)
    return None if h is None else np.asarray(h, np.float64)


def _homography(found: dict[int, np.ndarray]) -> np.ndarray | None:
    """Photo→canonical homography from the marker corners (4 markers, or 3 with the 4th inferred).

    All corners of every found marker are used (outer corners included). With 3 markers the 12 real corners
    still determine a full homography (the markers' own foreshortening carries the perspective), which is far
    more accurate under perspective than a parallelogram guess; the parallelogram completion is kept as a
    sanity check and as the fallback when the 12-point fit is degenerate.
    """
    if len(found) < 3:
        return None
    sides = [float(np.linalg.norm(q - np.roll(q, 1, axis=0), axis=1).mean()) for q in found.values()]
    if min(sides) < 4 or max(sides) > 3 * min(sides):
        return None  # wildly different marker sizes: at least one is a false positive
    pts = dict(found)
    if len(pts) == 3:
        (missing,) = set(MARKER_IDS) - set(pts)
        opposite, adj_a, adj_b = (missing + 2) % 4, (missing + 1) % 4, (missing + 3) % 4
        pts[missing] = pts[adj_a] + pts[adj_b] - pts[opposite]
    outer = np.array([pts[i][i] for i in MARKER_IDS], np.float32)  # each marker's page-corner-facing corner
    if not cv2.isContourConvex(outer.reshape(-1, 1, 2)) or cv2.contourArea(outer) < 100 * 100:
        return None
    h = _fit_homography(found)
    if h is not None and len(found) == 3:
        canon_outer = _canonical_marker_corners()[missing][missing].reshape(1, 1, 2).astype(np.float64)
        try:
            predicted = cv2.perspectiveTransform(canon_outer, np.linalg.inv(h)).reshape(2)
        except np.linalg.LinAlgError:
            predicted = np.full(2, np.inf)
        diag = float(np.linalg.norm(outer[0] - outer[2]) + np.linalg.norm(outer[1] - outer[3])) / 2
        if not np.linalg.norm(predicted - pts[missing][missing]) < 0.2 * diag:
            log.debug("3-marker homography degenerate; falling back to parallelogram completion")
            h = _fit_homography(pts)
    if h is None:
        return None
    canon = _canonical_marker_corners()
    real_src = np.concatenate([found[i] for i in sorted(found)]).reshape(-1, 1, 2)
    real_dst = np.concatenate([canon[i] for i in sorted(found)])
    err = np.linalg.norm(cv2.perspectiveTransform(real_src, h).reshape(-1, 2) - real_dst, axis=1).mean()
    if err > MAX_REPROJECTION_PX:
        log.debug("marker geometry inconsistent (reprojection error %.1f px)", err)
        return None
    return h


def _best_homography(found: dict[int, np.ndarray]) -> tuple[np.ndarray | None, int]:
    """Homography from all found markers; if 4 are inconsistent (one false positive), the first consistent 3."""
    h = _homography(found)
    if h is not None or len(found) != 4:
        return h, len(found)
    for drop in MARKER_IDS:
        h = _homography({i: q for i, q in found.items() if i != drop})
        if h is not None:
            log.debug("ignoring inconsistent marker %d", drop)
            return h, 3
    return None, len(found)


def _read_qr(warped: np.ndarray) -> str:
    """Decode the sheet QR from the canonical image ('' if unreadable)."""
    qrd = cv2.QRCodeDetector()
    m = 24
    roi = cv2.cvtColor(
        warped[max(0, QR_Y - m) : QR_Y + QR_SIZE + m, max(0, QR_X - m) : QR_X + QR_SIZE + m], cv2.COLOR_BGR2GRAY
    )
    big = cv2.resize(roi, None, fx=2, fy=2, interpolation=cv2.INTER_CUBIC)
    otsu = cv2.threshold(cv2.GaussianBlur(big, (5, 5), 0), 0, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU)[1]
    for candidate in (roi, big, otsu, warped):
        try:
            text, _, _ = qrd.detectAndDecode(candidate)
        except cv2.error:
            continue
        if text:
            return str(text)
    return ""


def _parse_qr(text: str) -> tuple[str, int, str | None] | None:
    """``(fingerprint, page_index, content_fp)`` from an SM1 payload (content_fp is None in the 3-field form)."""
    parts = text.strip().split("|")
    if len(parts) in (3, 4) and parts[0] == QR_PREFIX and parts[1] and parts[2].isdigit():
        return parts[1], int(parts[2]), parts[3] if len(parts) == 4 and parts[3] else None
    return None


def _match_qr(parsed: tuple[str, int, str | None], key: AnswerKey) -> tuple[int, str | None] | None:
    """``(page_index, content_fp)`` when the QR belongs to ``key``'s printed layout, else None.

    The 4-field payload carries the layout fingerprint. A legacy 3-field payload carried the full key fingerprint
    (accepted when it matches the current key exactly) or, if written by a newer printer, the layout fingerprint.
    """
    fp, page_index, content_fp = parsed
    layout_fp = key.layout_fingerprint()
    if content_fp is not None:
        return (page_index, content_fp) if fp == layout_fp else None
    if fp == key.fingerprint():
        return page_index, fp
    if fp == layout_fp:
        return page_index, None
    return None


def _sheet_scale(h: np.ndarray, shape: tuple[int, ...]) -> float:
    """How many photo pixels per canonical pixel the sheet has (linear, averaged over the page); 1.0 if unknown."""
    canon = np.array([[[0, 0]], [[PAGE_W, 0]], [[PAGE_W, PAGE_H]], [[0, PAGE_H]]], np.float64)
    try:
        quad = cv2.perspectiveTransform(canon, np.linalg.inv(h)).reshape(-1, 2).astype(np.float32)
    except (np.linalg.LinAlgError, cv2.error):
        return 1.0
    area = float(cv2.contourArea(quad))
    if not np.isfinite(area) or area <= 0 or area > 4 * shape[0] * shape[1]:
        return 1.0
    return float(np.sqrt(area / (PAGE_W * PAGE_H)))


def _warp(bgr: np.ndarray, h: np.ndarray) -> np.ndarray:
    """Warp the photo to canonical pixels; very high-resolution sheets are area-shrunk first (anti-aliasing)."""
    src, hw = bgr, h
    shrink = WARP_MAX_OVERSAMPLE / _sheet_scale(h, bgr.shape)
    if shrink < 0.95:
        rows, cols = bgr.shape[:2]
        size = (max(1, round(cols * shrink)), max(1, round(rows * shrink)))
        src = cv2.resize(bgr, size, interpolation=cv2.INTER_AREA)
        sx, sy = size[0] / cols, size[1] / rows
        # full-res -> shrunk pixel coordinates, pixel-centre aware (centres at integer coordinates)
        s = np.array([[sx, 0, 0.5 * sx - 0.5], [0, sy, 0.5 * sy - 0.5], [0, 0, 1]], np.float64)
        hw = h @ np.linalg.inv(s)
    return cv2.warpPerspective(
        src, hw, (PAGE_W, PAGE_H), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=(255, 255, 255)
    )


def detect_sheet(img: np.ndarray, key: AnswerKey) -> DetectedPage | None:
    """Find a template sheet of ``key`` in a photo and warp it to canonical pixels.

    Returns ``None`` when fewer than 3 corner markers are found, the geometry is inconsistent, the QR code says
    the sheet belongs to a different exam layout, or the page cannot be identified (unreadable QR on a multi-page
    key). With an unreadable QR on a single-page key the page is assumed to be page 1 and ``qr_read`` is False.
    """
    bgr = _as_bgr(img)
    layouts = generate_layouts(key)
    found = _locate_markers(bgr)
    h, used = _best_homography(found)
    if h is None:
        log.debug("no template sheet found (%d marker(s))", len(found))
        return None
    warped = _warp(bgr, h)

    text = _read_qr(warped)
    parsed = _parse_qr(text) if text else None
    content_fp: str | None = None
    qr_read = False
    if parsed is not None:
        matched = _match_qr(parsed, key)
        if matched is None:
            log.warning(
                "sheet belongs to a different exam (QR fingerprint %s, expected layout %s)",
                parsed[0],
                key.layout_fingerprint(),
            )
            return None
        page_index, content_fp = matched
        if page_index >= len(layouts):
            log.warning("sheet QR names page %d but the key has %d page(s)", page_index + 1, len(layouts))
            return None
        qr_read = True
    elif len(layouts) == 1:
        if text:
            log.warning("unrecognised QR payload %r; assuming page 1 of a single-page key", text)
        else:
            log.warning("sheet QR unreadable; assuming page 1 of a single-page key")
        page_index = 0
    else:
        log.warning("sheet QR unreadable; cannot tell which of %d pages this is", len(layouts))
        return None
    return DetectedPage(
        layout=layouts[page_index],
        warped=warped,
        homography=h,
        markers_found=used,
        qr_read=qr_read,
        content_fingerprint=content_fp,
    )


def looks_like_template(img: np.ndarray) -> bool:
    """True if the photo shows any of the sheet's corner markers or an ``SM1|`` QR code, i.e. it is (probably) a
    printed answer sheet, whether or not it could be located precisely or belongs to this key.

    Used to refuse sending such a page whole to a model, where its name box could not be blanked reliably.
    """
    bgr = _as_bgr(img)
    if _locate_markers(bgr):
        return True
    small, _ = downscale(bgr, DETECT_MAX_SIDE)
    grey = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
    qrd = cv2.QRCodeDetector()
    for candidate in (grey, cv2.equalizeHist(grey)):
        try:
            text, _, _ = qrd.detectAndDecode(candidate)
        except cv2.error:
            continue
        if text:
            return str(text).startswith(QR_PREFIX + "|")
    return False


# --------------------------------------------------------------------------------------------------------
# Cropping
# --------------------------------------------------------------------------------------------------------


def crop_questions(page: DetectedPage, *, pad: int = 6) -> dict[str, np.ndarray]:
    """Crop each question box (minus its label strip) from the warped page; the name box is never returned.

    ``pad`` extends the crop left, right and down (not up, so the printed label stays out).
    """
    if pad < 0:
        raise ValueError("pad must be >= 0")
    lay = page.layout
    hgt, wid = page.warped.shape[:2]
    crops: dict[str, np.ndarray] = {}
    for qid, r in lay.question_boxes.items():
        x0, x1 = max(0, r.x - pad), min(wid, r.x + r.w + pad)
        y0, y1 = r.y + LABEL_STRIP, min(hgt, r.y + r.h + pad)
        crops[qid] = page.warped[y0:y1, x0:x1].copy()
    return crops
