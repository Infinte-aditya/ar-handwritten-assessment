"""Load and save answer keys (JSON or YAML)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import yaml
from pydantic import ValidationError

from scriptmark.models import AnswerKey

_YAML = {".yaml", ".yml"}


class AnswerKeyError(ValueError):
    """A key file is missing, unreadable or invalid; the message names the file."""


def _read(path: Path) -> Any:
    suffix = path.suffix.lower()
    if suffix != ".json" and suffix not in _YAML:
        raise AnswerKeyError(f"{path.name}: unsupported key format {suffix!r} (use .json, .yaml or .yml)")
    try:
        text = path.read_text(encoding="utf-8")
    except FileNotFoundError:
        raise AnswerKeyError(f"{path.name}: file not found") from None
    except OSError as exc:
        raise AnswerKeyError(f"{path.name}: cannot read file ({exc.strerror or exc})") from None
    try:
        return yaml.safe_load(text) if suffix in _YAML else json.loads(text)
    except (json.JSONDecodeError, yaml.YAMLError) as exc:
        raise AnswerKeyError(f"{path.name}: invalid {'YAML' if suffix in _YAML else 'JSON'}: {exc}") from None


def _problem(err: Any, raw_questions: list[Any]) -> str:
    loc = err["loc"]
    msg: str = err["msg"].removeprefix("Value error, ")
    qid = ""
    if len(loc) >= 2 and loc[0] == "questions" and isinstance(loc[1], int) and loc[1] < len(raw_questions):
        item = raw_questions[loc[1]]
        qid = str(item.get("id", "")) if isinstance(item, dict) else ""
        qid = qid or f"question #{loc[1] + 1}"
        field = loc[-1]
        if err["type"] in {"float_parsing", "float_type"} and field == "answer":
            msg = "numeric 'answer' must be a number"
        elif err["type"] == "union_tag_invalid":
            msg = f"unknown scheme {item.get('scheme')!r}" if isinstance(item, dict) else msg
        elif err["type"] == "missing":
            msg = f"missing required field {'.'.join(str(p) for p in loc[2:])!r}"
        elif len(loc) > 3 and not msg.startswith(qid):
            msg = f"{'.'.join(str(p) for p in loc[3:])}: {msg}"
    elif loc and loc[0] != "questions":
        msg = f"{'.'.join(str(p) for p in loc)}: {msg}"
    return msg if not qid or msg.startswith(qid) else f"{qid}: {msg}"


def load_key(path: str | Path) -> AnswerKey:
    """Load and validate an answer key. Accepts ``{title, questions}`` or a bare question list."""
    p = Path(path)
    data = _read(p)
    if isinstance(data, list):
        data = {"title": p.stem, "questions": data}
    if not isinstance(data, dict):
        raise AnswerKeyError(f"{p.name}: key must be an object with 'questions' or a list of questions")
    try:
        return AnswerKey.model_validate(data)
    except ValidationError as exc:
        raw_q = data.get("questions")
        raw_questions = raw_q if isinstance(raw_q, list) else []
        lines = [_problem(e, raw_questions) for e in exc.errors()]
        raise AnswerKeyError("\n".join(f"{p.name}: {line}" for line in lines)) from None


def save_key(key: AnswerKey, path: str | Path) -> None:
    """Write ``key`` as JSON or YAML according to the file extension."""
    p = Path(path)
    suffix = p.suffix.lower()
    data = key.model_dump(mode="json", exclude_none=True)
    if suffix in _YAML:
        p.write_text(yaml.safe_dump(data, sort_keys=False, allow_unicode=True), encoding="utf-8")
    elif suffix == ".json":
        p.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    else:
        raise AnswerKeyError(f"{p.name}: unsupported key format {suffix!r} (use .json, .yaml or .yml)")
