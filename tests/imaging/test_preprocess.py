from __future__ import annotations

import io
from pathlib import Path

import cv2
import numpy as np
import pytest
from PIL import Image

from scriptmark.imaging.preprocess import ImageError, encode_jpeg, enhance, load_image


def _jpeg_bytes(img: Image.Image, orientation: int | None = None) -> bytes:
    buf = io.BytesIO()
    if orientation is None:
        img.save(buf, "JPEG", quality=95)
    else:
        exif = Image.Exif()
        exif[0x0112] = orientation
        img.save(buf, "JPEG", quality=95, exif=exif)
    return buf.getvalue()


def _marked(w: int = 300, h: int = 220) -> Image.Image:
    """White image with a pure red block in the top-left corner."""
    img = Image.new("RGB", (w, h), "white")
    img.paste((255, 0, 0), (0, 0, 40, 40))
    return img


def test_load_image_from_bytes_returns_bgr_uint8() -> None:
    arr = load_image(_jpeg_bytes(_marked()))
    assert arr.dtype == np.uint8
    assert arr.shape == (220, 300, 3)
    b, g, r = arr[10, 10]
    assert r > 200 and g < 60 and b < 60  # BGR order: red lives in channel 2


def test_load_image_from_path_and_str(tmp_path: Path) -> None:
    p = tmp_path / "page.png"
    _marked().save(p)
    assert load_image(p).shape == (220, 300, 3)
    assert load_image(str(p)).shape == (220, 300, 3)


def test_load_image_honours_exif_orientation() -> None:
    # Orientation 6 = "rotate 90° clockwise to display": stored 300x220 landscape shows as 220x300 portrait,
    # and the stored top-left corner ends up at the top-right.
    arr = load_image(_jpeg_bytes(_marked(), orientation=6))
    assert arr.shape == (300, 220, 3)
    assert arr[10, 220 - 10, 2] > 200 and arr[10, 220 - 10, 1] < 60
    assert arr[10, 10].min() > 200  # top-left is now white


def test_load_image_converts_grey_and_rgba() -> None:
    grey = io.BytesIO()
    Image.new("L", (250, 250), 128).save(grey, "PNG")
    assert load_image(grey.getvalue()).shape == (250, 250, 3)
    rgba = io.BytesIO()
    Image.new("RGBA", (250, 250), (0, 0, 255, 255)).save(rgba, "PNG")
    assert load_image(rgba.getvalue()).shape == (250, 250, 3)


@pytest.mark.parametrize("data", [b"", b"not an image at all", b"\xff\xd8\xff\xe0garbage-jpeg"])
def test_load_image_rejects_garbage(data: bytes) -> None:
    with pytest.raises(ImageError):
        load_image(data)


def test_load_image_rejects_tiny_images() -> None:
    with pytest.raises(ImageError, match="small"):
        load_image(_jpeg_bytes(Image.new("RGB", (800, 150), "white")))


def test_load_image_missing_file(tmp_path: Path) -> None:
    with pytest.raises(ImageError):
        load_image(tmp_path / "nope.jpg")


@pytest.mark.parametrize("fmt", ["PNG", "TIFF"])
def test_load_image_scales_16bit_grey_instead_of_clipping(fmt: str) -> None:
    """A scanner set to 16-bit grey must not come out as an all-white page (review T2-M1)."""
    arr = np.zeros((300, 300), np.uint16)
    arr[:, :100] = 0  # black
    arr[:, 100:200] = 32896  # mid grey (128 * 257)
    arr[:, 200:] = 65535  # white
    buf = io.BytesIO()
    Image.fromarray(arr).save(buf, fmt)
    img = load_image(buf.getvalue())
    assert img.shape == (300, 300, 3) and img.dtype == np.uint8
    assert img[:, :100].max() <= 2
    assert abs(int(img[:, 100:200].mean()) - 128) <= 2
    assert img[:, 200:].min() >= 253


def test_load_image_32bit_int_grey_low_values_kept() -> None:
    """Mode 'I' images holding ordinary 0..255 data are passed through unchanged."""
    arr = np.full((250, 250), 100, np.int32)
    arr[:, :50] = 10
    buf = io.BytesIO()
    Image.fromarray(arr, mode="I").save(buf, "TIFF")
    img = load_image(buf.getvalue())
    assert img[:, 60:].max() == 100 and img[:, :50].max() == 10


@pytest.mark.parametrize("brand", [b"heic", b"heix", b"mif1", b"hevc"])
def test_load_image_heic_gives_actionable_message(brand: bytes, tmp_path: Path) -> None:
    data = b"\x00\x00\x00\x18ftyp" + brand + b"\x00\x00\x00\x00mif1heic" + b"\x00" * 200
    with pytest.raises(ImageError, match=r"HEIC.*Most Compatible"):
        load_image(data)
    p = tmp_path / "IMG_0001.HEIC"
    p.write_bytes(data)
    with pytest.raises(ImageError, match="HEIC"):
        load_image(p)


def test_image_error_is_value_error() -> None:
    assert issubclass(ImageError, ValueError)


def test_enhance_keeps_size_and_colour_and_boosts_contrast() -> None:
    rng = np.random.default_rng(0)
    img = np.full((300, 400, 3), 110, np.uint8)
    cv2.putText(img, "ink", (50, 200), cv2.FONT_HERSHEY_SIMPLEX, 4, (80, 80, 80), 8)
    img = np.clip(img + rng.normal(0, 4, img.shape), 0, 255).astype(np.uint8)
    out = enhance(img)
    assert out.shape == img.shape and out.dtype == np.uint8
    assert out.std() > img.std()  # CLAHE stretches the low-contrast page
    grey = enhance(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY))
    assert grey.shape == (300, 400)


def test_encode_jpeg_downscales_keeping_aspect() -> None:
    img = np.full((3000, 2000, 3), 200, np.uint8)
    data = encode_jpeg(img, max_side=1600, quality=80)
    assert data[:2] == b"\xff\xd8"
    w, h = Image.open(io.BytesIO(data)).size
    assert (w, h) == (1067, 1600)


def test_encode_jpeg_never_upscales() -> None:
    img = np.full((400, 300, 3), 200, np.uint8)
    w, h = Image.open(io.BytesIO(encode_jpeg(img, max_side=1600))).size
    assert (w, h) == (300, 400)


def test_encode_jpeg_quality_affects_size() -> None:
    rng = np.random.default_rng(1)
    img = rng.integers(0, 255, (600, 600, 3), dtype=np.uint8)
    assert len(encode_jpeg(img, quality=30)) < len(encode_jpeg(img, quality=95))


def test_encode_jpeg_validates_arguments() -> None:
    img = np.full((300, 300, 3), 200, np.uint8)
    with pytest.raises(ValueError):
        encode_jpeg(img, max_side=0)
    with pytest.raises(ValueError):
        encode_jpeg(img, quality=101)
