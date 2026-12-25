import pytest

from scriptmark.llm.base import ResponseFormatError
from scriptmark.llm.jsonparse import extract_json_object


def test_plain_object() -> None:
    assert extract_json_object('{"a": 1}') == {"a": 1}


def test_fenced_json() -> None:
    assert extract_json_object('```json\n{"a": {"b": [1, 2]}}\n```') == {"a": {"b": [1, 2]}}


def test_prose_around_object() -> None:
    assert extract_json_object('Sure! Here you go: {"x": "a } brace"} hope that helps') == {"x": "a } brace"}


def test_skips_invalid_brace_before_object() -> None:
    assert extract_json_object('note {not json} then {"ok": true}') == {"ok": True}


@pytest.mark.parametrize("text", ["", "no json here", "[1, 2, 3]", '{"a": ', '"string"'])
def test_rejects(text: str) -> None:
    with pytest.raises(ResponseFormatError):
        extract_json_object(text)
