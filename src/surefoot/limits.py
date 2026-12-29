"""Limits for each user and for everybody together, counted over all programs that share the folder."""

from __future__ import annotations

import sqlite3
import time
from contextlib import closing
from pathlib import Path
from typing import Any

from .database import open_database
from .errors import LimitReached, SurefootError
from .settings import settings

_TABLES = """
create table if not exists usage (run text primary key, space text, user text, at real, cost real);
create index if not exists usage_user on usage (space, user, at);
create index if not exists usage_at on usage (space, at);
"""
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

    def _open(self) -> closing[sqlite3.Connection]:
        file = Path(self.path) if self.path else Path(settings().path) / "limits.db"
        return closing(open_database(file, _TABLES))

    def _who(self, user: Any) -> str:
        if user is None and self.about_users:
            raise SurefootError("Limits for each user need to know the user: agent.run(text, user=...).")
        if user is not None and (isinstance(user, bool) or not isinstance(user, str | int)):
            raise SurefootError(f"Limits need a text or a number for each user, not {type(user).__name__}.")
        return "" if user is None else str(user)

    def check(self, user: Any) -> None:
        """Raise before a run starts if it cannot be counted."""
        self._who(user)

    def begin(self, run: str, user: Any, agent: str = "") -> None:
        """Count a run, or raise if there is no room for it."""
        who, now, space = self._who(user), time.time(), self.name or agent
        with self._open() as db, db:
            db.execute("begin immediate")  # so that two runs cannot both take the last place
            for span, most in self.runs.items():
                if most is None:
                    continue
                query = "select count(*), min(at) from usage where space = ? and user = ? and at > ?"
                count, first = db.execute(query, (space, who, now - _SPANS[span])).fetchone()
                if count >= most:
                    raise LimitReached(
                        f"{who} may start {most} runs per {span}. Try again in {_wait(first, span, now)}."
                    )
            self._costs(db, space, who, now)
            db.execute("insert into usage values (?,?,?,?,0)", (run, space, who, now))
            db.execute("delete from usage where at < ?", (now - 2 * _SPANS["month"],))

    def spend(self, run: str, user: Any, cost: float | None, agent: str = "", go_on: bool = True) -> None:
        """Write down what a run has cost so far. Raises if a limit is reached and the run wants to go on."""
        if cost is None:
            if self.about_cost and go_on:
                raise LimitReached("Limits need every price, but something was used without one. See run.trace().")
            return
        with self._open() as db, db:
            db.execute("update usage set cost = ? where run = ?", (cost, run))
            db.commit()  # it was spent, also if the next line raises
            if go_on:
                self._costs(db, self.name or agent, self._who(user), time.time())

    def _costs(self, db: sqlite3.Connection, space: str, who: str, now: float) -> None:
        for limits, mine in ((self.costs, True), (self.totals, False)):
            for span, most in limits.items():
                if most is None:
                    continue
                query = "select coalesce(sum(cost), 0), min(at) from usage where space = ? and at > ? and cost > 0"
                values: list[Any] = [space, now - _SPANS[span]]
                if mine:
                    query += " and user = ?"
                    values.append(who)
                spent, first = db.execute(query, values).fetchone()
                if spent >= most:
                    # The total is nothing that a single user has to know.
                    text = (
                        f"{who} has used ${spent:.2f} of ${most:.2f}" if mine else "The limit for everybody is reached"
                    )
                    raise LimitReached(f"{text} for one {span}. Try again in {_wait(first, span, now)}.")

    def usage(self, user: Any = None, agent: str = "") -> dict[str, float]:
        """Runs and costs of one user, or of everybody, in the last day and month."""
        now, made = time.time(), dict[str, float]()
        with self._open() as db:
            for span in ("day", "month"):
                query = "select count(*), coalesce(sum(cost), 0) from usage where space = ? and at > ?"
                values: list[Any] = [self.name or agent, now - _SPANS[span]]
                if user is not None:
                    query += " and user = ?"
                    values.append(str(user))
                made[f"runs_{span}"], made[f"cost_{span}"] = db.execute(query, values).fetchone()
        return made


def _wait(first: float | None, span: str, now: float) -> str:
    left = max(1.0, (first or now) + _SPANS[span] - now)
    for unit, seconds in (("day", 86_400), ("hour", 3600), ("minute", 60)):
        if left >= seconds:
            count = -int(-left // seconds)
            return f"{count} {unit}{'s' if count > 1 else ''}"
    return f"{-int(-left // 1)} seconds"
