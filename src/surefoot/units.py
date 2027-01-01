"""Costs that are not counted in tokens: seconds of sound, characters of speech, images, searches."""

from __future__ import annotations

import math
import re
from collections.abc import Mapping

from .engine import current
from .errors import SurefootError
from .settings import settings
from .unit_prices import Rate, list_prices

_SECONDS = {"second": 1, "minute": 60, "hour": 3600}


def used(what: str, quantity: float, unit: str, price: float | None = None) -> None:
    """Count something a tool used, so that it is part of the cost of the run.

    ``used("gpt-transcribe", 90, "second")`` knows the list price of common
    models; `surefoot prices` shows them. ``[prices."name"]`` in surefoot.toml
    comes first, and ``price=`` before both, in dollars for one unit. Without
    any price the cost of the run is unknown. Outside of a run this does nothing.
    """
    one, plain = _plain(unit)
    if not (math.isfinite(quantity) and quantity >= 0):
        raise SurefootError(f"used({what!r}, ...) needs a quantity of 0 or more, not {quantity}.")
    if price is not None and not (math.isfinite(price) and price >= 0):
        raise SurefootError(f"used({what!r}, ...) needs a price of 0 or more, not {price}.")
    if run := current.get():
        amount = quantity * one
        if price is not None:
            run.use(what, amount, plain, quantity * price)
            return
        own, listed = settings().prices.get(what, {}), list_prices(what)
        cost = _cost(own, amount, plain)
        cost = _cost(listed, amount, plain) if cost is None else cost
        known = ", ".join([*own, *listed])
        run.use(what, amount, plain, cost, f"it has prices for: {known}" if known else "")


def cost_known(what: str, quantity: float | None, unit: str) -> float | None:
    """What something costs, or None if that is not known."""
    if quantity is None:
        return None
    one, plain = _plain(unit)
    costs = (_cost(p, quantity * one, plain) for p in (settings().prices.get(what, {}), list_prices(what)))
    return next((c for c in costs if c is not None), None)


def cost_of(what: str, quantity: float, unit: str) -> float:
    """What something would cost, as far as it is known. 0 if not."""
    one, plain = _plain(unit)
    for prices in (settings().prices.get(what, {}), list_prices(what)):
        cost = _cost(prices, quantity * one, plain)
        if cost is not None:
            return cost
    return 0


def _plain(unit: str) -> tuple[int, str]:
    """Singular, and all times in seconds, so that quantities can be added up."""
    name = re.sub(r"(?<=ch|sh)es$|(?<=[^s])s$", "", " ".join(unit.lower().split()))
    if not name:
        raise SurefootError("used() needs a unit, such as 'second' or 'image'.")
    return (_SECONDS[name], "second") if name in _SECONDS else (1, name)


def _cost(prices: Mapping[str, Rate], amount: float, unit: str) -> float | None:
    for name, rate in prices.items():
        one, known = _plain(name)
        if known == unit:
            if isinstance(rate, tuple):
                whole = math.ceil(amount)
                return rate[0] + (whole - 1) * rate[1] if whole else 0
            return amount * rate / one
    return None
