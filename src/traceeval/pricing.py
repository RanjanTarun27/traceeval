"""Versioned per-token model pricing table (USD per 1M tokens)."""

from __future__ import annotations

# (input_usd_per_1m, output_usd_per_1m, cached_input_usd_per_1m)
MODEL_PRICING: dict[str, tuple[float, float, float]] = {
    "gpt-4o": (2.50, 10.00, 1.25),
    "gpt-4o-mini": (0.15, 0.60, 0.075),
    "gpt-4.1": (2.00, 8.00, 0.50),
    "gpt-4.1-mini": (0.40, 1.60, 0.10),
    "o3-mini": (1.10, 4.40, 0.55),
    "claude-3-5-sonnet-latest": (3.00, 15.00, 0.30),
    "claude-3-7-sonnet-latest": (3.00, 15.00, 0.30),
    "claude-3-5-haiku-latest": (0.80, 4.00, 0.08),
    "gemini-2.5-pro": (1.25, 10.00, 0.31),
    "gemini-2.5-flash": (0.15, 0.60, 0.0375),
    "atlas-local-heuristic-v1": (0.0, 0.0, 0.0),
    "local": (0.0, 0.0, 0.0),
}


def calculate_cost_usd(
    model: str | None,
    input_tokens: int,
    output_tokens: int,
    cached_tokens: int = 0,
) -> float:
    if not model:
        return 0.0
    key = model.lower().strip()
    pricing = MODEL_PRICING.get(key)
    if pricing is None:
        # Prefix match fallback for dated snapshots (e.g., gpt-4o-mini-2026-01-01).
        for known, vals in MODEL_PRICING.items():
            if key.startswith(known):
                pricing = vals
                break
    if pricing is None:
        pricing = (0.50, 1.50, 0.10)  # conservative default estimate
    in_rate, out_rate, cache_rate = pricing
    billable_in = max(0, input_tokens - max(0, cached_tokens))
    cost = (
        billable_in * in_rate
        + max(0, cached_tokens) * cache_rate
        + max(0, output_tokens) * out_rate
    ) / 1_000_000.0
    return round(cost, 8)
