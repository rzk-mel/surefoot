"""Limits for each user and for everybody together, counted over all programs that share the folder."""

from __future__ import annotations

import sqlite3
import time
from contextlib import AbstractContextManager
from pathlib import Path
from typing import Any

from .errors import LimitReached, SurefootError
from .guard import guarded
from .loop import in_thread
from .settings import settings

TABLES = """
create table if not exists used (
  id text primary key, space text, user text, at real, seen real, runs integer, cost real, held real, until real);
create index if not exists used_user on used (space, user, at);
"""
_ALL = "all"  # the user of the rows that count everybody together; real users begin with u:
_HOLD = 900  # seconds after which money that was set aside is free again, if a program was killed
_SPANS = {"minute": 60, "hour": 3600, "day": 86_400, "month": 30 * 86_400}


class Limits:
    """How much may be used. ``Agent(limits=Limits(cost_per_day=1, runs_per_minute=5))``

    The times are the last 60 seconds, 24 hours or 30 days, and not calendar days. Costs are in dollars.

    Args:
        runs_per_minute: Runs of one user. Also ``runs_per_hour`` and ``runs_per_day``.
        cost_per_day: Costs of one user. Also ``cost_per_month``.
        total_per_day: Costs of all users together. Also ``total_per_month``.
        name: Agents whose limits have the same name are counted together. Without it, each agent is counted alone.
        path: Where it is counted, if not in .surefoot.
    """

    def __init__(
        self,
        *,
        runs_per_minute: int | None = None,
        runs_per_hour: int | None = None,
        runs_per_day: int | None = None,
        cost_per_day: float | None = None,
        cost_per_month: float | None = None,
        total_per_day: float | None = None,
        total_per_month: float | None = None,
        name: str = "",
        path: str | Path | None = None,
    ) -> None:
        self.runs = {"minute": runs_per_minute, "hour": runs_per_hour, "day": runs_per_day}
        self.costs = {"day": cost_per_day, "month": cost_per_month}
        self.totals = {"day": total_per_day, "month": total_per_month}
        self.name, self.path = name, path
        given = [v for part in (self.runs, self.costs, self.totals) for v in part.values() if v is not None]
        if not given:
            raise SurefootError("Limits needs at least one limit, for example Limits(cost_per_day=1).")
        if any(isinstance(v, bool) or not isinstance(v, int | float) or not v > 0 for v in given):
            raise SurefootError("Every limit has to be more than 0.")

    @property
    def about_cost(self) -> bool:
        return any(v is not None for v in [*self.costs.values(), *self.totals.values()])

    @property
    def about_users(self) -> bool:
        return any(v is not None for v in [*self.runs.values(), *self.costs.values()])

    def _open(self, space: str, *users: str, write: bool = False) -> AbstractContextManager[sqlite3.Connection]:
        file = Path(self.path) if self.path else Path(settings().path) / "limits.db"
        return guarded(file, TABLES, *(("used", space, u) for u in users), write=write)

    def _parts(self, user: Any) -> list[str]:
        """Where a run of this user is counted."""
        return [self._who(user), *([_ALL] if any(v is not None for v in self.totals.values()) else [])]

    def _who(self, user: Any) -> str:
        if user is None and self.about_users:
            raise SurefootError("Limits for each user need to know the user: agent.run(text, user=...).")
        if user is not None and (isinstance(user, bool) or not isinstance(user, str | int)):
            raise SurefootError(f"Limits need a text or a number for each user, not {type(user).__name__}.")
        return "u:" if user is None else f"u:{user}"

    def check(self, user: Any) -> None:
        """Raise before a run starts if it cannot be counted."""
        self._who(user)

    def begin(self, run: str, user: Any, agent: str = "") -> None:
        """Count a run, or raise if there is no room for it."""
        now, space, parts = time.time(), self.name or agent, self._parts(user)
        with self._open(space, *parts, write=True) as db:  # so that two runs cannot both take the last place
            for part in parts:
                _pack(db, space, part, now)
            for span, most in self.runs.items():
                if most is None:
                    continue
                query = "select coalesce(sum(runs), 0), min(at) from used where space = ? and user = ? and at > ?"
                count, first = db.execute(query, (space, parts[0], now - _SPANS[span])).fetchone()
                if count >= most:
                    raise LimitReached(
                        f"{parts[0][2:]} may start {most} runs per {span}. Try again in {_wait(first, span, now)}."
                    )
            left, why, _ = self._left(db, space, parts, now, held=False)
            if left <= 0:
                raise LimitReached(why)
            for part in parts:
                _add(db, f"{part}|{run}", space, part, now, runs=1)

    def spend(self, run: str, user: Any, cost: float | None, agent: str = "", go_on: bool = True) -> None:
        """Write down what a run has cost so far. Raises if a limit is reached and the run wants to go on."""
        if cost is None:
            if self.about_cost and go_on:
                raise LimitReached("Limits need every price, but something was used without one. See run.trace().")
            return
        now, space, parts = time.time(), self.name or agent, self._parts(user)
        with self._open(space, *parts, write=True) as db:
            for part in parts:
                query = "update used set cost = ?, seen = ? where id = ?"
                if not db.execute(query, (cost, now, f"{part}|{run}")).rowcount:
                    _add(db, f"{part}|{run}", space, part, now, runs=1, cost=cost)
            left, why, _ = self._left(db, space, parts, now, held=False)
        if go_on and left <= 0:
            raise LimitReached(why)

    def hold(self, step: str, user: Any, agent: str, want: float, least: float) -> tuple[float, str, bool]:
        """Set money aside for the next step, before it is spent.

        Returns how much there is for it, why not more, and whether others have set some aside that may come back. If it
        is less than ``least``, nothing is set aside.
        """
        now, space, parts = time.time(), self.name or agent, self._parts(user)
        with self._open(space, *parts, write=True) as db:
            for part in parts:
                db.execute("delete from used where id = ?", (f"{part}|hold|{step}",))
            left, why, others = self._left(db, space, parts, now)
            room = min(left, want)
            if room >= least:
                for part in parts:
                    _add(db, f"{part}|hold|{step}", space, part, now, held=room, until=now + _HOLD)
        return room, why, others

    def free(self, step: str, user: Any, agent: str) -> None:
        """The step is over, and its real cost is counted."""
        space, parts = self.name or agent, self._parts(user)
        with self._open(space, *parts, write=True) as db:
            for part in parts:
                db.execute("delete from used where id = ?", (f"{part}|hold|{step}",))

    def _left(
        self, db: sqlite3.Connection, space: str, parts: list[str], now: float, held: bool = True
    ) -> tuple[float, str, bool]:
        """How much may still be spent, what is in the way, and whether some of it is only set aside.

        Without ``held``, money that others have set aside counts as free: most of it comes back.
        """
        best, why, others = float("inf"), "", False
        for part in parts:
            for span, most in (self.totals if part == _ALL else self.costs).items():
                if most is None:
                    continue
                query = (
                    "select coalesce(sum(cost), 0), min(case when cost > 0 then at end), "
                    "coalesce(sum(case when until > ? then held end), 0) "
                    "from used where space = ? and user = ? and at > ?"
                )
                spent, first, aside = db.execute(query, (now, space, part, now - _SPANS[span])).fetchone()
                aside = aside if held else 0
                if most - spent - aside < best:
                    best, others = most - spent - aside, aside > 0
                    # The total is nothing that a single user has to know.
                    text = (
                        "The limit for everybody is reached"
                        if part == _ALL
                        else f"{part[2:]} has used ${spent:.2f} of ${most:.2f}"
                    )
                    why = f"{text} for one {span}. Try again in {_wait(first, span, now)}."
        return best, why, others

    def usage(self, user: Any = None, agent: str = "") -> dict[str, float]:
        """Runs and costs of one user, or of everybody, in the last day and month."""
        now, made, space = time.time(), dict[str, float](), self.name or agent
        one = [] if user is None else [f"u:{user}"]
        with self._open(space, *one) as db:
            for span in ("day", "month"):
                query = (
                    "select coalesce(sum(runs), 0), coalesce(sum(cost), 0) from used where space = ? and at > ? and "
                )
                query += "user = ?" if one else "user != ?"
                values = (space, now - _SPANS[span], *(one or [_ALL]))
                made[f"runs_{span}"], made[f"cost_{span}"] = db.execute(query, values).fetchone()
        return made

    ausage = in_thread(usage)


def _add(
    db: sqlite3.Connection, id: str, space: str, user: str, at: float, *,
    runs: int = 0, cost: float = 0, held: float = 0, until: float = 0,
) -> None:  # fmt: skip
    db.execute("insert into used values (?,?,?,?,?,?,?,?,?)", (id, space, user, at, at, runs, cost, held, until))


def _pack(db: sqlite3.Connection, space: str, user: str, now: float) -> None:
    """Keep it short: one row for every hour that is over for a day, and nothing that is older than two months."""
    mine = "space = ? and user = ?"
    db.execute(f"delete from used where {mine} and (at < ? or (held > 0 and until < ?))",  # noqa: S608
               (space, user, now - 2 * _SPANS["month"], now))  # fmt: skip
    late = 3600 if user == _ALL else _SPANS["day"]
    query = f"select id, at, runs, cost from used where {mine} and held = 0 and seen < ? and id not like '%|hour|%'"  # noqa: S608
    hours: dict[int, list[Any]] = {}
    for row in db.execute(query, (space, user, now - late)).fetchall():
        hours.setdefault(int(row[1] // 3600), []).append(row)
    for hour, rows in hours.items():
        id = f"{user}|hour|{space}|{hour}"
        old = db.execute("select at, runs, cost from used where id = ?", (id,)).fetchone() or (0, 0, 0)
        db.executemany("delete from used where id = ?", [(r[0],) for r in rows])
        db.execute("delete from used where id = ?", (id,))
        # The newest time of the hour, so that nothing is forgotten too early.
        _add(db, id, space, user, max(old[0], *(r[1] for r in rows)),
             runs=old[1] + sum(r[2] for r in rows), cost=old[2] + sum(r[3] for r in rows))  # fmt: skip


def _wait(first: float | None, span: str, now: float) -> str:
    left = max(1.0, (first or now) + _SPANS[span] - now)
    for unit, seconds in (("day", 86_400), ("hour", 3600), ("minute", 60)):
        if left >= seconds:
            count = -int(-left // seconds)
            return f"{count} {unit}{'s' if count > 1 else ''}"
    return f"{-int(-left // 1)} seconds"
