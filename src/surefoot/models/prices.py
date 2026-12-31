"""What models cost, in US dollars per million tokens.

Checked on 2026-12-29 at the providers' own pages:
https://platform.claude.com/docs/en/about-claude/pricing
https://developers.openai.com/api/docs/pricing
https://aistudio.google.com/docs/pricing

Standard prices for text. Batches cost half of them. Priority and regional prices are not included.
"""

from __future__ import annotations

import datetime as dt
import re
from dataclasses import dataclass

from ..errors import SurefootError
from ..settings import settings
from .base import Usage


@dataclass(frozen=True, slots=True)
class Price:
    input: float
    output: float
    cached: float  # read from the cache
    write: float  # written to the cache for the usual time: 5 minutes at Anthropic, 30 at OpenAI
    write_long: float  # for the longer time: 1 hour at Anthropic, 12 at OpenAI
    limit: int = 0  # above this many input tokens, `above` counts for the whole request
    above: Price | None = None


def _claude(input: float, output: float, cached: float, limit: int = 0, above: Price | None = None) -> Price:
    return Price(input, output, cached, input * 1.25, input * 2, limit, above)


def _gpt(input: float, output: float, cached: float) -> Price:
    long = Price(input * 2, output * 1.5, cached * 2, input * 2.5, input * 5)
    return Price(input, output, cached, input * 1.25, input * 2.5, 272_000, long)


def _gemini(input: float, output: float, cached: float, limit: int = 0, above: Price | None = None) -> Price:
    return Price(input, output, cached, input, input, limit, above)


PRICES = {
    "claude-fable-5-2": _claude(8, 40, 0.2),
    "claude-mythos-5-2": _claude(8, 40, 0.2),
    "claude-opus-5-6": _claude(4, 20, 0.2),
    "claude-opus-5-5": _claude(4, 20, 0.2),
    "claude-opus-5": _claude(5, 25, 0.5),
    "claude-sonnet-5-6": _claude(2, 10, 0.1),
    "claude-sonnet-5-5": _claude(2, 10, 0.1),
    "claude-sonnet-5": _claude(2, 10, 0.2),
    "claude-haiku-5-5": _claude(0.1, 0.5, 0.01, 100_000, _claude(0.5, 2.5, 0.05)),
    "claude-haiku-4-5": _claude(1, 5, 0.1),
    "gpt-6.3-astra": _gpt(8, 40, 0.4),
    "gpt-6.2-sol": _gpt(2, 10, 0.1),
    "gpt-6.1-terra": _gpt(1, 5, 0.05),
    "gpt-6-luna": _gpt(0.1, 0.5, 0.01),
    "gemini-4-carbon": _gemini(4, 20, 0.2),
    "gemini-4-neon": _gemini(3, 15, 0.15),
    "gemini-4-hydrogen": _gemini(1.5, 7.5, 0.075),
    "gemini-helium": _gemini(1.5, 7.5, 0.075),
    "gemini-3.8-flash": _gemini(0.75, 3.75, 0.075),
    "gemini-3.6-flash": _gemini(0.75, 3.75, 0.075),
    "gemini-3.5-flash-lite": _gemini(0.3, 2.5, 0.03),
    "gemini-3.1-pro-preview": _gemini(2, 12, 0.2, 200_000, _gemini(4, 18, 0.4)),
    "gemini-3.1-flash-lite": _gemini(0.25, 1.5, 0.025),
    "gemini-3-flash-preview": _gemini(0.5, 3, 0.05),
    "gemini-2.5-flash-lite": _gemini(0.1, 0.4, 0.01),
}
# Announced changes: from this day on, the new price counts.
CHANGES = {
    "gemini-3.8-flash": (dt.date(2027, 1, 1), _gemini(1.5, 7.5, 0.15)),
    "gemini-3.6-flash": (dt.date(2027, 1, 1), _gemini(1.5, 7.5, 0.15)),
    "gemini-4-carbon": (dt.date(2027, 1, 12), Price(4, 20, 0.2, 5, 5)),
    "gemini-4-neon": (dt.date(2027, 1, 12), Price(3, 15, 0.15, 3.75, 3.75)),
    "gemini-4-hydrogen": (dt.date(2027, 1, 12), Price(1.5, 7.5, 0.075, 1.875, 1.875)),
}
_FREE = Price(0, 0, 0, 0, 0)


def find_price(model: str, today: dt.date | None = None) -> Price | None:
    """The price of a model, or None if it is not known. Prices in surefoot.toml come first."""
    prefix, slash, rest = model.partition("/")
    own = settings().prices.get(model) or settings().prices.get(rest)
    if own:
        try:
            write = own.get("cache_write", own["input"])
            return Price(
                own["input"], own["output"], own.get("cached", own["input"]), write, own.get("cache_write_long", write)
            )
        except KeyError as error:
            raise SurefootError(f'[prices."{model}"] in surefoot.toml needs {error}.') from None
    if prefix == "ollama" or model in ("scripted", "demo"):
        return _FREE
    if slash and prefix != "gemini":
        return None  # the same model can cost something else at another provider
    name = re.sub(r"-(\d{8}|\d{4}-\d{2}-\d{2})$", "", rest if slash else model)  # a dated version
    if name in CHANGES and (today or dt.date.today()) >= CHANGES[name][0]:
        return CHANGES[name][1]
    return PRICES.get(name)


def bill(
    model: str, usage: Usage, today: dt.date | None = None, batch: bool = False
) -> tuple[float | None, float | None]:
    """The cost of one request, and what the cache saved. In a batch, everything costs half.

    Both are None if the price is not known. Unknown is never shown as free.
    The saving is negative if more was spent on writing the cache than reading it brought back.
    """
    price = find_price(model, today)
    if price is None:
        return None, None
    if price.above and usage.input > price.limit:
        price = price.above
    if batch:
        # For some models of Google, reading from the cache costs the same as always. Better too much than too little.
        cached = price.cached if "gemini" in model else price.cached / 2
        halves = (price.input / 2, price.output / 2, cached, price.write / 2, price.write_long / 2)
        price = Price(*halves)
    fresh = usage.input - usage.cached - usage.cache_write - usage.cache_write_long
    paid = (
        fresh * price.input
        + usage.cached * price.cached
        + usage.cache_write * price.write
        + usage.cache_write_long * price.write_long
    )
    return (paid + usage.output * price.output) / 1e6, (usage.input * price.input - paid) / 1e6
