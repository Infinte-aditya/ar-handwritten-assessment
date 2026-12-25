"""Extract a JSON object from model output that may carry fences or prose."""

from __future__ import annotations

import json
from typing import Any

from scriptmark.llm.base import ResponseFormatError

_DECODER = json.JSONDecoder()


def extract_json_object(text: str) -> dict[str, Any]:
    """Return the first decodable top-level JSON object found in ``text``."""
    if not text or not text.strip():
        raise ResponseFormatError("model returned an empty response")
    pos = text.find("{")
    while pos != -1:
        try:
            value, _ = _DECODER.raw_decode(text, pos)
        except ValueError:
            pos = text.find("{", pos + 1)
            continue
        if isinstance(value, dict):
            return value
        pos = text.find("{", pos + 1)
    raise ResponseFormatError("model response did not contain a JSON object")
