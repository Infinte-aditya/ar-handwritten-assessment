"""Extract a JSON object from model output that may carry fences, reasoning or prose."""

from __future__ import annotations

import json
import re
from collections.abc import Iterable
from typing import Any

from scriptmark.llm.base import ResponseFormatError

_DECODER = json.JSONDecoder()
_THINK_BLOCK = re.compile(r"<think>.*?</think>", re.DOTALL | re.IGNORECASE)
_FENCE = re.compile(r"```(?:json|JSON)?[ \t]*\r?\n?(.*?)```", re.DOTALL)


def _strip_reasoning(text: str) -> str:
    text = _THINK_BLOCK.sub("", text)
    lower = text.lower()
    close = lower.rfind("</think>")
    if close != -1:  # opening tag missing: everything before is reasoning
        text = text[close + len("</think>") :]
    open_at = text.lower().find("<think>")
    if open_at != -1:  # never closed: the rest is unfinished reasoning
        text = text[:open_at]
    return text


def _closing_brace(text: str, start: int) -> int | None:
    """Index just past the brace matching ``text[start]``; ``None`` if the object is never closed."""
    depth = 0
    in_string = False
    i = start
    while i < len(text):
        c = text[i]
        if in_string:
            if c == "\\":
                i += 1
            elif c == '"':
                in_string = False
        elif c == '"':
            in_string = True
        elif c == "{":
            depth += 1
        elif c == "}":
            depth -= 1
            if depth == 0:
                return i + 1
        i += 1
    return None


def _top_level_objects(text: str) -> list[dict[str, Any]]:
    """Complete top-level objects in order. An unclosed object ends the scan (no nested fragments)."""
    found: list[dict[str, Any]] = []
    pos = text.find("{")
    while pos != -1:
        try:
            value, end = _DECODER.raw_decode(text, pos)
        except ValueError:
            end_guess = _closing_brace(text, pos)
            if end_guess is None:
                break
            pos = text.find("{", end_guess)
            continue
        if isinstance(value, dict):
            found.append(value)
        pos = text.find("{", end)
    return found


def _pick(candidates: list[dict[str, Any]], required: list[str]) -> dict[str, Any] | None:
    if not candidates:
        return None
    if required:
        for obj in reversed(candidates):
            if all(k in obj for k in required):
                return obj
    return candidates[-1]


def extract_json_object(text: str, required_keys: Iterable[str] | None = None) -> dict[str, Any]:
    """Return the model's answer object from ``text``.

    ``<think>`` reasoning is ignored; ```json fenced blocks are preferred; with several top-level
    objects the last one wins, or the last one holding every key in ``required_keys``.
    """
    if not text or not text.strip():
        raise ResponseFormatError("model returned an empty response")
    required = list(required_keys or [])
    text = _strip_reasoning(text)
    fenced: list[dict[str, Any]] = []
    for block in _FENCE.findall(text):
        fenced += _top_level_objects(block)
    chosen = _pick(fenced, required) or _pick(_top_level_objects(text), required)
    if chosen is None:
        raise ResponseFormatError("model response did not contain a JSON object")
    return chosen
