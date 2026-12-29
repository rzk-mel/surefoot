"""Costs that are not counted in tokens: seconds of sound, characters of speech, images, searches."""

from __future__ import annotations

import math
import re

from .engine import current
from .errors import SurefootError
from .settings import settings

_SECONDS = {"second": 1, "minute": 60, "hour": 3600}


def used(what: str, quantity: float, unit: str, price: float | None = None) -> None:
    """Count something a tool used, so that it is part of the cost of the run.

    ``used("whisper", 90, "second")`` takes the price from ``[prices.whisper]``
    in surefoot.toml. ``price=`` sets it here, in dollars for one unit. Without
    any price the cost of the run is unknown. Outside of a run this does nothing.
    """
    one, unit = _plain(unit)
    if not (math.isfinite(quantity) and quantity >= 0):
        raise SurefootError(f"used({what!r}, ...) needs a quantity of 0 or more, not {quantity}.")
    if price is not None and not (math.isfinite(price) and price >= 0):
        raise SurefootError(f"used({what!r}, ...) needs a price of 0 or more, not {price}.")
    if run := current.get():
        run.use(what, quantity * one, unit, _find(what, unit) if price is None else price / one)


def _plain(unit: str) -> tuple[int, str]:
    """Singular, and all times in seconds, so that quantities can be added up."""
    name = re.sub(r"(?<=ch|sh)es$|(?<=[^s])s$", "", unit.strip().lower())
    if not name:
        raise SurefootError("used() needs a unit, such as 'second' or 'image'.")
    return (_SECONDS[name], "second") if name in _SECONDS else (1, name)


def _find(what: str, unit: str) -> float | None:
    for name, price in settings().prices.get(what, {}).items():
        one, known = _plain(name)
        if known == unit:
            return price / one
    return None
