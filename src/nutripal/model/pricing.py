"""What a model call cost, from its ``usage``: list prices, prompt caching and batch discount.

Prices are USD per million tokens (Anthropic's first-party list prices). A 5-minute cache write
costs 1.25x input and a 1-hour write 2x; a cache read costs each model's read price (0.1x input
unless listed). The Message Batches API halves all of it, cache tokens included.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

BATCH_DISCOUNT = 0.5


@dataclass(frozen=True)
class Price:
    input: float
    output: float
    cache_read: float | None = None  # None: 0.1x input

    @property
    def read(self) -> float:
        return self.cache_read if self.cache_read is not None else 0.1 * self.input


PRICES: dict[str, Price] = {
    "claude-opus-5-5": Price(4.00, 20.00, cache_read=0.20),
    "claude-opus-5": Price(5.00, 25.00),
    "claude-sonnet-5-5": Price(2.00, 10.00, cache_read=0.10),
    "claude-sonnet-5": Price(2.00, 10.00),
    "claude-haiku-5-5": Price(0.10, 0.50),  # prompts up to 100K tokens
    "claude-haiku-4-5": Price(1.00, 5.00),
}


@dataclass(frozen=True)
class Tokens:
    """The billed token counts of one call."""

    input: int = 0
    output: int = 0
    cache_write_5m: int = 0
    cache_write_1h: int = 0
    cache_read: int = 0

    @classmethod
    def of(cls, usage: Any) -> Tokens:
        """From an API ``usage`` object (or a dict with the same keys)."""

        def get(obj: Any, key: str) -> Any:
            return obj.get(key) if isinstance(obj, dict) else getattr(obj, key, None)

        written = get(usage, "cache_creation_input_tokens") or 0
        split = get(usage, "cache_creation")
        hour = (get(split, "ephemeral_1h_input_tokens") or 0) if split is not None else 0
        return cls(
            input=get(usage, "input_tokens") or 0,
            output=get(usage, "output_tokens") or 0,
            cache_write_5m=written - hour,
            cache_write_1h=hour,
            cache_read=get(usage, "cache_read_input_tokens") or 0,
        )

    def as_dict(self) -> dict[str, int]:
        return {
            "input": self.input,
            "output": self.output,
            "cache_write_5m": self.cache_write_5m,
            "cache_write_1h": self.cache_write_1h,
            "cache_read": self.cache_read,
        }


def price_of(model: str) -> Price | None:
    return PRICES.get(model)


def cost_usd(model: str, tokens: Tokens, *, batch: bool = False) -> float | None:
    """The call's cost, or None if the model's price isn't listed here."""
    price = price_of(model)
    if price is None:
        return None
    total = (
        tokens.input * price.input
        + tokens.output * price.output
        + tokens.cache_write_5m * 1.25 * price.input
        + tokens.cache_write_1h * 2.0 * price.input
        + tokens.cache_read * price.read
    ) / 1_000_000
    return total * (BATCH_DISCOUNT if batch else 1.0)
