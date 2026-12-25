"""Loading, light enhancement and JPEG encoding of page photos."""

from __future__ import annotations

import io
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageOps, UnidentifiedImageError

MIN_SIDE = 200
"""Images whose short side is below this many pixels are rejected as unusable."""


HEIF_BRANDS = (b"heic", b"heix", b"hevc", b"hevx", b"heim", b"heis", b"mif1", b"msf1")
"""ISO-BMFF ``ftyp`` brands of HEIC/HEIF files (what iPhones save by default)."""

HEIC_MESSAGE = "iPhone HEIC photos are not supported yet — set the camera to 'Most Compatible' or export as JPEG."


class ImageError(ValueError):
    """The input is not a usable page image (unreadable, empty or too small)."""


def _is_heif(head: bytes) -> bool:
    return len(head) >= 12 and head[4:8] == b"ftyp" and head[8:12] in HEIF_BRANDS


def _head(src: str | Path | bytes | bytearray) -> bytes:
    if isinstance(src, bytes | bytearray):
        return bytes(src[:12])
    try:
        with Path(src).open("rb") as f:
            return f.read(12)
    except OSError:
        return b""


def _to_8bit(im: Image.Image) -> Image.Image:
    """Scale high-bit-depth greyscale (16-bit PNG/TIFF scans, float TIFFs) to 8-bit instead of clipping at 255."""
    if im.mode not in ("I", "F") and not im.mode.startswith("I;16"):
        return im
    arr = np.asarray(im).astype(np.float64)
    lo, hi = float(np.min(arr)), float(np.max(arr))
    if im.mode == "F":
        if hi <= 1.0 and lo >= 0.0:  # float images are conventionally 0..1
            arr = arr * 255.0
        elif hi > 255.0 or lo < 0.0:
            arr = (arr - lo) * (255.0 / max(hi - lo, 1e-9))
    elif im.mode.startswith("I;16") or (lo >= 0 and 255 < hi <= 65535):
        arr = arr / 257.0  # 16-bit samples: 0..65535 -> 0..255
    elif lo < 0 or hi > 65535:
        arr = (arr - lo) * (255.0 / max(hi - lo, 1e-9))
    return Image.fromarray(np.clip(np.rint(arr), 0, 255).astype(np.uint8), mode="L")


def load_image(src: str | Path | bytes) -> np.ndarray:
    """Load an image file/bytes as BGR uint8 with EXIF orientation applied.

    16-bit and float greyscale scans are scaled to 8 bits. Raises ``ImageError`` for missing, unreadable (including
    iPhone HEIC, with advice on what to do), empty or too-small (< 200 px short side) images.
    """
    if isinstance(src, bytes | bytearray) and not src:
        raise ImageError("empty image data")
    fp: io.BytesIO | Path = io.BytesIO(src) if isinstance(src, bytes | bytearray) else Path(src)
    try:
        with Image.open(fp) as im:
            im.load()
            rgb = _to_8bit(ImageOps.exif_transpose(im)).convert("RGB")
    except FileNotFoundError as e:
        raise ImageError(f"image file not found: {fp}") from e
    except UnidentifiedImageError as e:
        if _is_heif(_head(src)):
            raise ImageError(HEIC_MESSAGE) from e
        raise ImageError(f"unreadable image: {e}") from e
    except (
        OSError,
        ValueError,
        SyntaxError,
        Image.DecompressionBombError,
    ) as e:
        raise ImageError(f"unreadable image: {e}") from e
    w, h = rgb.size
    if min(w, h) < MIN_SIDE:
        raise ImageError(f"image too small ({w}x{h}); short side must be at least {MIN_SIDE} px")
    return cv2.cvtColor(np.asarray(rgb), cv2.COLOR_RGB2BGR)


def enhance(img: np.ndarray) -> np.ndarray:
    """Mild denoise + CLAHE on lightness; keeps size and colour (greyscale in, greyscale out)."""
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    denoised = cv2.medianBlur(img, 3)
    if denoised.ndim == 2:
        return clahe.apply(denoised)
    lab = cv2.cvtColor(denoised, cv2.COLOR_BGR2LAB)
    lab[..., 0] = clahe.apply(np.ascontiguousarray(lab[..., 0]))
    return cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)


def downscale(img: np.ndarray, max_side: int) -> tuple[np.ndarray, float]:
    """Shrink so the longer side is at most ``max_side`` (never upscales). Returns ``(image, scale)``."""
    if max_side <= 0:
        raise ValueError("max_side must be positive")
    h, w = img.shape[:2]
    scale = min(1.0, max_side / max(h, w))
    if scale >= 1.0:
        return img, 1.0
    size = (max(1, round(w * scale)), max(1, round(h * scale)))
    return cv2.resize(img, size, interpolation=cv2.INTER_AREA), scale


def encode_jpeg(img: np.ndarray, *, max_side: int = 1600, quality: int = 85) -> bytes:
    """Encode BGR/grey image as JPEG, downscaled (aspect kept, never upscaled) to ``max_side``."""
    if not 1 <= quality <= 100:
        raise ValueError("quality must be in 1..100")
    small, _ = downscale(img, max_side)
    ok, buf = cv2.imencode(".jpg", small, [cv2.IMWRITE_JPEG_QUALITY, int(quality)])
    if not ok:
        raise ImageError("JPEG encoding failed")
    return buf.tobytes()
