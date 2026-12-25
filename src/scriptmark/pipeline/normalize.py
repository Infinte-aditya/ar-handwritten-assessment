"""The one place where loosely-typed model output is coerced into clean values.

Models return confidences as strings, boxes as lists or dicts, ids in the wrong case and "N/A" for blanks.
Everything here is total: bad input becomes a safe default (or ``None``), never an exception.
"""

from __future__ import annotations

import math
import re
from collections.abc import Iterable
from typing import Any

from scriptmark.models import BBox

BLANK_TOKENS = frozenset({"", "-", "–", "—", "?", "[blank]", "(blank)", "n/a", "[no answer]"})
"""Placeholders meaning "nothing written". Real words such as "none" or "Na" are answers and are kept."""
ILLEGIBLE_TOKENS = frozenset({"[illegible]", "(illegible)", "illegible", "[unreadable]", "unreadable"})
PIXEL_LIMIT = 1.5
"""Box coordinates above this are taken to be pixels (not normalised) and the box is discarded."""


def coerce_confidence(value: Any, default: float = 0.0) -> float:
    """Number or numeric string (``"0.9"``, ``"90%"``) clamped to [0, 1]; anything else → ``default``."""
    if isinstance(value, bool) or value is None:
        return default
    if isinstance(value, str):
        s = value.strip()
        percent = s.endswith("%")
        try:
            num = float(s.rstrip("%").strip())
        except ValueError:
            return default
        if percent:
            num /= 100.0
    elif isinstance(value, int | float):
        num = float(value)
    else:
        return default
    if math.isnan(num):
        return default
    return min(1.0, max(0.0, num))


def coerce_number(value: Any) -> float | None:
    """Finite number from a number or numeric string, else ``None``."""
    if isinstance(value, bool) or value is None:
        return None
    try:
        num = float(value.strip()) if isinstance(value, str) else float(value)
    except (TypeError, ValueError):
        return None
    return num if math.isfinite(num) else None


def coerce_bool(value: Any, default: bool = True) -> bool:
    """``True``/``False`` from bools, ``"true"``/``"no"`` strings and 0/1; anything else → ``default``."""
    if isinstance(value, bool):
        return value
    if isinstance(value, int | float):
        return bool(value)
    if isinstance(value, str):
        s = value.strip().casefold()
        if s in {"true", "yes", "y", "1"}:
            return True
        if s in {"false", "no", "n", "0"}:
            return False
    return default


def coerce_text(value: Any) -> tuple[str, bool]:
    """Return ``(text, illegible_marker)``: stripped text with blank placeholders mapped to ``""``."""
    if value is None:
        return "", False
    text = str(value).strip()
    folded = text.casefold()
    if folded in ILLEGIBLE_TOKENS:
        return "", True
    if folded in BLANK_TOKENS:
        return "", False
    return text, False


def coerce_str(value: Any) -> str:
    """Stripped string, or ``""`` for ``None``/non-scalars."""
    if value is None or isinstance(value, dict | list):
        return ""
    return str(value).strip()


def coerce_page(value: Any, page_count: int) -> int | None:
    """1-based page label from the model → 0-based index clamped into range; ``None`` if unusable."""
    num = coerce_number(value)
    if num is None:
        return 0 if page_count == 1 else None
    return min(page_count, max(1, int(num))) - 1


def coerce_bbox(value: Any, page: int = 0) -> BBox | None:
    """``[x, y, w, h]`` or ``{"x","y","w","h"}`` (normalised 0..1) → ``BBox`` clipped into the page, or ``None``."""
    if isinstance(value, dict):
        folded = {str(k).casefold(): v for k, v in value.items()}
        raw = [
            folded.get(k, folded.get(alt)) for k, alt in (("x", "left"), ("y", "top"), ("w", "width"), ("h", "height"))
        ]
    elif isinstance(value, list | tuple):
        raw = list(value)
    else:
        return None
    if len(raw) != 4:
        return None
    nums = [coerce_number(v) for v in raw]
    if any(n is None for n in nums):
        return None
    x, y, w, h = (float(n) for n in nums)  # type: ignore[arg-type]
    if any(abs(n) > PIXEL_LIMIT for n in (x, y, w, h)) or w <= 0 or h <= 0:
        return None
    x, w = _clip_span(x, w)
    y, h = _clip_span(y, h)
    if w < 1e-3 or h < 1e-3:
        return None
    return BBox(x=x, y=y, w=w, h=h, page=page)


def _clip_span(start: float, length: float) -> tuple[float, float]:
    """Clip ``[start, start + length]`` into [0, 1]; values already inside are returned unchanged."""
    if start >= 0.0 and start + length <= 1.0:
        return start, length
    lo, hi = min(1.0, max(0.0, start)), min(1.0, max(0.0, start + length))
    return lo, hi - lo


def _id_forms(raw: str) -> list[str]:
    s = raw.strip().casefold().rstrip(".:)")
    forms = [s]
    stripped = re.sub(r"^(?:question|ques|qn|q)\s*[.\-#:]?\s*(?=\d)", "", s)
    if stripped != s:
        forms.append(stripped)
    return forms


def match_question_id(raw: Any, question_ids: Iterable[str]) -> str | None:
    """Map a model-supplied id (``"q5"``, ``"Question 5"``, ``"5."``) to a key id, or ``None``."""
    if raw is None or isinstance(raw, dict | list | bool):
        return None
    ids = list(question_ids)
    folded = {q.casefold(): q for q in ids}
    bare: dict[str, str] = {}
    for q in ids:
        for form in _id_forms(q):
            bare.setdefault(form, q)
    for form in _id_forms(str(raw)):
        if form in folded:
            return folded[form]
        if form in bare:
            return bare[form]
    return None
