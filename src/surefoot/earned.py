"""Ask less after an agent has been right often enough, one tool at a time, and ask again when something is new."""

from __future__ import annotations

import hashlib
import json
import random
import sqlite3
import time
from collections.abc import Callable, Iterable
from contextlib import AbstractContextManager
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from . import audit
from .database import exists
from .errors import SurefootError
from .guard import guarded
from .settings import settings
from .tools import seconds_of

TABLES = """
create table if not exists earned (
  agent text, tool text, yes integer, seen text, asked real, primary key (agent, tool));
"""
_VALUES = 5  # an argument that has had more different values than this can be anything


@dataclass(slots=True)
class Standing:
    """How far a tool of an agent has come."""

    agent: str
    tool: str
    yes: int  # how often in a row people have agreed without a change
    seen: dict[str, Any]
    asked: float  # when a person has looked the last time


class Earned:
    """``Agent(approve=Earned(after=20))`` stops asking for a tool when people have agreed 20 times in a row.

    It still asks if an argument is new: a number that is higher or lower than all before, or a text that is not one of
    the few that were agreed to. A no, a changed argument or an undo starts the count again. After data from outside was
    read, ``Agent(outside="ask")`` asks in any case.

    Args:
        approve: How people are asked: ``"ask"``, a function, or ``Approval(...)``.
        after: How many times in a row people have to agree.
        tools: Only these tools can earn it. Without it, all can.
        check: The share of calls that people see all the same, so that nobody forgets to look.
        again: Ask once when nobody has looked for so long.
    """

    def __init__(
        self,
        approve: Any = "ask",
        *,
        after: int = 20,
        tools: Iterable[str] | None = None,
        check: float = 0.05,
        again: float | str = "30d",
    ) -> None:
        if approve != "ask" and not callable(approve):
            raise SurefootError('Earned needs people who can say no: "ask", a function or Approval(...).')
        if isinstance(after, bool) or not isinstance(after, int) or after < 1:
            raise SurefootError("after must be a whole number of at least 1.")
        if not 0 <= check <= 1:
            raise SurefootError("check is a share between 0 and 1.")
        if isinstance(tools, str):
            raise SurefootError("tools must be a list of names.")
        self.approve: str | Callable[..., Any] = approve
        self.after, self.share, self.again = after, check, seconds_of(again, "again")
        self.tools = None if tools is None else set(tools)

    def allows(self, agent: str, tool: str, arguments: dict[str, Any]) -> bool:
        """Whether this call may run without a question."""
        if self.tools is not None and tool not in self.tools:
            return False
        with _open() as db:
            s = _read(db, agent, tool)
        return (
            s.yes >= self.after
            and time.time() - s.asked < self.again
            and _known(arguments, s.seen)
            and random.random() >= self.share  # noqa: S311
        )

    def learn(self, agent: str, tool: str, arguments: dict[str, Any], yes: bool) -> None:
        """Remember what a person has said."""
        if self.tools is not None and tool not in self.tools:
            return
        if not yes:
            lose(agent, tool, "a person did not agree")
            return
        with _open(write=True) as db:
            s = _read(db, agent, tool)
            s.yes += 1
            for key, value in arguments.items():
                s.seen[key] = _widen(s.seen.get(key), value)
            # An argument that is missing now was not always there.
            db.execute("insert or replace into earned values (?,?,?,?,?)",
                       (agent, tool, s.yes, json.dumps(s.seen), time.time()))  # fmt: skip
        if s.yes == self.after:
            audit.write("trust earned", agent=agent, tool=tool, after=s.yes)


def lose(agent: str = "", tool: str = "", why: str = "") -> int:
    """Start to count again for a tool of an agent. Without names, for all."""
    if not exists(_file()):
        return 0
    with _open(write=True) as db:
        query = "? in ('', agent) and ? in ('', tool)"
        had = db.execute(f"select agent, tool, yes from earned where {query}", (agent, tool)).fetchall()  # noqa: S608
        db.execute(f"delete from earned where {query}", (agent, tool))  # noqa: S608
    for a, t, yes in had:
        audit.write("trust lost", agent=a, tool=t, had=yes, why=why)
    return len(had)


def standings() -> list[Standing]:
    """How far every tool has come."""
    with _open() as db:
        rows = db.execute("select agent, tool, yes, seen, asked from earned order by agent, tool").fetchall()
    return [Standing(r[0], r[1], r[2], json.loads(r[3]), r[4]) for r in rows]


def _file() -> Path:
    return Path(settings().path) / "earned.db"


def _open(write: bool = False) -> AbstractContextManager[sqlite3.Connection]:
    return guarded(_file(), TABLES, ("earned",), write=write)


def _read(db: sqlite3.Connection, agent: str, tool: str) -> Standing:
    row = db.execute("select yes, seen, asked from earned where agent = ? and tool = ?", (agent, tool)).fetchone()
    return Standing(agent, tool, row[0], json.loads(row[1]), row[2]) if row else Standing(agent, tool, 0, {}, 0)


def _number(value: Any) -> bool:
    return isinstance(value, int | float) and not isinstance(value, bool)


def _print(value: Any) -> str:
    """Only a fingerprint is kept, because arguments can be private."""
    text = json.dumps(value, sort_keys=True, ensure_ascii=False, default=str)
    return hashlib.sha256(text.encode("utf-8", "replace")).hexdigest()[:16]


def _widen(before: Any, value: Any) -> dict[str, Any]:
    now = dict(before or {"values": [], "any": False})
    if _number(value):
        now["low"], now["high"] = min(now.get("low", value), value), max(now.get("high", value), value)
    elif not now["any"] and _print(value) not in now["values"]:
        now["values"] = [*now["values"], _print(value)]
        if len(now["values"]) > _VALUES:
            now["values"], now["any"] = [], True
    return now


def _known(arguments: dict[str, Any], seen: dict[str, Any]) -> bool:
    for key, value in arguments.items():
        known = seen.get(key)
        if known is None:
            return False
        if _number(value):
            if "low" not in known or not known["low"] <= value <= known["high"]:
                return False
        elif not known["any"] and _print(value) not in known["values"]:
            return False
    return True
