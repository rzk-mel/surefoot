"""When a schedule is due: "15m", "08:00", "mon-fri 08:00", or the five fields of cron."""

from __future__ import annotations

import datetime as dt
import re
from functools import lru_cache
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

from .errors import SurefootError
from .settings import settings

_DAYS = ("mon", "tue", "wed", "thu", "fri", "sat", "sun")
_MONTHS = ("jan", "feb", "mar", "apr", "may", "jun", "jul", "aug", "sep", "oct", "nov", "dec")
_FIELDS = (("minute", 0, 59), ("hour", 0, 23), ("day of the month", 1, 31), ("month", 1, 12), ("day of the week", 0, 7))
_FORMS = '"15m", "2h", "1d", "08:00", "mon-fri 08:00", or cron such as "0 8 1 * *"'
_FAR = 366 * 5  # days to look ahead; the 29th of February can be eight years away, but nobody waits for that


def zone_of(name: str) -> ZoneInfo:
    try:
        return ZoneInfo(name)
    except (ZoneInfoNotFoundError, ValueError, OSError):
        raise SurefootError(
            f'There is no time zone {name!r}. Example: "Asia/Jakarta". In small images of Docker, '
            "the list of zones is missing: pip install tzdata"
        ) from None


class When:
    """The moments of a schedule, as seconds since 1970. All servers come to the same ones."""

    def __init__(self, text: str, zone: str = "") -> None:
        self.text = " ".join(text.lower().split())
        self.every = 0
        if found := re.fullmatch(r"(\d+) ?([smhd])", self.text):
            self.every = int(found[1]) * {"s": 1, "m": 60, "h": 3600, "d": 86_400}[found[2]]
            if not self.every:
                raise SurefootError("A schedule needs more than 0 seconds.")
            return
        zone = zone or settings().zone
        if not zone:
            raise SurefootError(
                f'Which clock is meant with {text!r}? every(..., zone="Asia/Jakarta"), or zone = "Asia/Jakarta" in '
                "surefoot.toml. Servers in the cloud use UTC."
            )
        self.zone = zone_of(zone)
        self.fields = _parsed(self.text, text)
        if not self.after(0):
            raise SurefootError(f"{text!r} never happens.")

    def after(self, moment: float) -> float | None:
        """The next moment after this one."""
        if self.every:
            return float((int(moment // self.every) + 1) * self.every)
        day = dt.datetime.fromtimestamp(moment, self.zone).date()
        for ahead in range(_FAR):
            for due in self._on(day + dt.timedelta(ahead)):
                if due > moment:
                    return due
        return None

    def last(self, moment: float, since: float) -> float | None:
        """The newest moment up to this one, but after ``since``."""
        if self.every:
            due = float(int(moment // self.every) * self.every)
            return due if due > since else None
        day = dt.datetime.fromtimestamp(moment, self.zone).date()
        first = dt.datetime.fromtimestamp(since, self.zone).date()
        while day >= first:
            for due in reversed(self._on(day)):
                if since < due <= moment:
                    return due
            day -= dt.timedelta(1)
        return None

    def _on(self, day: dt.date) -> tuple[float, ...]:
        return _moments(day, self.fields, self.zone)


Fields = tuple[frozenset[int], frozenset[int], frozenset[int], frozenset[int], frozenset[int], bool, bool, bool]


@lru_cache(maxsize=512)
def _moments(day: dt.date, fields: Fields, zone: ZoneInfo) -> tuple[float, ...]:
    """All moments on one day of the calendar."""
    minutes, hours, days, months, weekdays, any_day, any_weekday, any_hour = fields
    on_day, on_weekday = day.day in days, day.isoweekday() % 7 in weekdays
    # As in cron: if both are given, one of them is enough.
    fits = on_day and on_weekday if any_day or any_weekday else on_day or on_weekday
    if day.month not in months or not fits:
        return ()
    found = set()
    for hour in hours:
        for minute in minutes:
            wall = dt.datetime.combine(day, dt.time(hour, minute), zone)
            # An hour that is skipped in spring: it happens an hour later by the clock. One that comes twice in autumn:
            # only the first time counts, unless it is meant for every hour.
            found.add(wall.timestamp())
            if any_hour:
                found.add(wall.replace(fold=1).timestamp())
    return tuple(sorted(found))


def _parsed(text: str, given: str) -> Fields:
    names = "|".join(_DAYS)
    if found := re.fullmatch(rf"(?:((?:{names})(?:[-,](?:{names}))*) )?(\d\d?):(\d\d)", text):
        parts = [str(int(found[3])), str(int(found[2])), "*", "*", found[1] or "*"]
    else:
        parts = text.split(" ")
    if len(parts) != 5:
        raise SurefootError(f"{given!r} is no schedule. Possible: {_FORMS}.")
    sets = [_field(part, *about, given) for part, about in zip(parts, _FIELDS, strict=True)]
    weekdays = frozenset(d % 7 for d in sets[4])  # Sunday is 0 and 7
    free = [part.startswith("*") for part in parts]
    return sets[0], sets[1], sets[2], sets[3], weekdays, free[2], free[4], free[1]


def _field(text: str, what: str, low: int, high: int, given: str) -> frozenset[int]:
    names = {n: i for i, n in enumerate(_MONTHS, 1)} if high == 12 else {}
    if high == 7:
        names = {n: i for i, n in enumerate(_DAYS, 1)}
    found = set[int]()
    for piece in text.split(","):
        span, _, step = piece.partition("/")
        first, dash, last = span.partition("-")
        try:
            if span == "*":
                begin, end = low, high
            else:
                begin = names[first] if first in names else int(first)
                end = (names[last] if last in names else int(last)) if dash else high if step else begin
            stride = int(step) if step else 1
        except ValueError:
            raise SurefootError(f"{given!r} is no schedule: {piece!r} is no {what}. Possible: {_FORMS}.") from None
        if high == 7 and begin > end:  # from Saturday to Monday
            end += 7
            found.update((n - 1) % 7 + 1 for n in range(begin, end + 1, max(stride, 1)))
            continue
        if not low <= begin <= end <= high or stride < 1:
            raise SurefootError(f"{given!r} is no schedule: {piece!r} is no {what}. It goes from {low} to {high}.")
        found.update(range(begin, end + 1, stride))
    return frozenset(found)


def moment_of(at: dt.datetime | str) -> float:
    """A point in time that somebody has given."""
    if isinstance(at, str):
        try:
            at = dt.datetime.fromisoformat(at)
        except ValueError:
            raise SurefootError(f'{at!r} is no time. Example: "2027-01-31 08:00".') from None
    if at.tzinfo is None:
        if not settings().zone:
            raise SurefootError(
                f'Which clock is meant with {at}? Add zone = "Asia/Jakarta" to surefoot.toml, or give a datetime with '
                "a time zone."
            )
        at = at.replace(tzinfo=zone_of(settings().zone))
    return at.timestamp()
