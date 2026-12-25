from scriptmark.llm.pricing import estimate_cost


def test_unknown_model_is_free() -> None:
    assert estimate_cost("nobody/unknown", 1000, 1000) == 0.0


def test_known_model_scales() -> None:
    assert estimate_cost("gpt-4.1-mini", 1_000_000, 0) == pytest.approx(0.40)
    assert estimate_cost("gpt-4.1-mini", 0, 1_000_000) == pytest.approx(1.60)


import pytest  # noqa: E402


def test_vendor_prefix_normalised() -> None:
    from scriptmark.llm.pricing import estimate_cost

    assert estimate_cost("openai/gpt-4.1-mini", 1_000_000, 0) == estimate_cost("gpt-4.1-mini", 1_000_000, 0) > 0
    assert estimate_cost("anthropic/claude-haiku-5-5", 1_000_000, 0) > 0
    assert estimate_cost("gemini-2.5-flash", 1_000_000, 0) > 0
