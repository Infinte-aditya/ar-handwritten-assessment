"""Rough per-model price table (USD per million tokens). Costs are estimates only."""

from __future__ import annotations

# model id -> (input $/1M tokens, output $/1M tokens)
_PRICES: dict[str, tuple[float, float]] = {
    "nvidia/nemotron-3.5-super-vl-120b-a12b": (0.0, 0.0),  # free NVIDIA-hosted tier
    "google/gemini-2.5-flash": (0.30, 2.50),
    "gpt-4.1-mini": (0.40, 1.60),
    "claude-haiku-5-5": (1.00, 5.00),
}


def estimate_cost(model: str, input_tokens: int, output_tokens: int) -> float:
    """Estimated USD cost of one call; 0.0 for unknown models."""
    name = model.strip().lower()
    price_in, price_out = _PRICES.get(name) or _PRICES.get(name.rsplit("/", 1)[-1]) or (0.0, 0.0)
    return round((input_tokens * price_in + output_tokens * price_out) / 1_000_000, 8)


# Vendor-prefixed ids ("openai/gpt-4.1-mini") also match by their bare name.
for _name, _price in list(_PRICES.items()):
    _PRICES.setdefault(_name.rsplit("/", 1)[-1], _price)
