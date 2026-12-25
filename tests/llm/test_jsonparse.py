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


def test_truncated_object_is_not_a_nested_fragment() -> None:
    text = '{"question_id":"Q8","criteria":[{"id":"c1","awarded":1},{"id":"c2",'
    with pytest.raises(ResponseFormatError):
        extract_json_object(text)


def test_think_block_stripped() -> None:
    assert extract_json_object('<think>Maybe {"awarded": 4}? hmm</think>\n{"awarded": 2}') == {"awarded": 2}


def test_think_closing_tag_only_and_unterminated() -> None:
    assert extract_json_object('reasoning {"awarded": 4}</think>{"awarded": 2}') == {"awarded": 2}
    with pytest.raises(ResponseFormatError):
        extract_json_object('<think>still thinking {"awarded": 4}')


def test_last_top_level_object_wins() -> None:
    assert extract_json_object('Example format: {"awarded": 0}. Answer: {"awarded": 3}') == {"awarded": 3}


def test_fenced_block_preferred() -> None:
    text = '{"awarded": 9} but really:\n```json\n{"awarded": 3}\n```\nthanks {"awarded": 7}'
    assert extract_json_object(text) == {"awarded": 3}


def test_required_keys_prefers_matching_object() -> None:
    text = '{"answers": []} then {"note": "done"}'
    assert extract_json_object(text, required_keys=["answers"]) == {"answers": []}
    assert extract_json_object(text, required_keys=["zzz"]) == {"note": "done"}
