"""What agents have done, and how to take it back.

Every tool call that changes something becomes one row. A tool with ``undo=`` can be taken back later, also from
another program.
"""

from __future__ import annotations

import asyncio
import contextvars
import functools
import inspect
import json
import sqlite3
import time
import warnings
from collections.abc import Callable, Mapping, Sequence
from contextlib import closing
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from . import audit
from .database import open_database
from .earned import lose
from .errors import SurefootError
from .guard import Tampered
from .record import new_id
from .schema import plain, to_text
from .settings import settings
from .tools import Tool, _threads

TABLES = """
create table if not exists actions (
  id text primary key, root text, run text, agent text, tool text, arguments text, result text, person text, at real,
  until real, status text, note text, undone real, by text, seal text);
create index if not exists actions_root on actions (root);
"""
Finder = Mapping[str, Tool] | Callable[[str], Tool | None]


@dataclass(slots=True)
class Action:
    """One thing that an agent did."""

    id: str
    root: str  # the outermost run
    run: str
    agent: str
    tool: str
    arguments: dict[str, Any]
    result: Any
    user: str
    at: float
    until: float | None  # the end of the time in which it can be taken back
    status: str = "done"  # done, final, undoing, undone or failed
    note: str = ""
    undone: float | None = None
    by: str = ""

    @property
    def can_undo(self) -> bool:
        return self.status in ("done", "failed") and (self.until is None or time.time() < self.until)

    def __str__(self) -> str:
        inside = ", ".join(f"{k}={str(v)[:30]}" for k, v in self.arguments.items())
        state = {
            "done": "can be undone" if self.can_undo else "too late to undo",
            "final": "cannot be undone",
            "undoing": "being undone, or the program stopped in the middle",
            "undone": f"undone{f' by {self.by}' if self.by else ''}",
            "failed": f"undoing failed: {self.note}",
        }[self.status]
        return f"{self.id}  {self.tool}({inside})  {state}"


def _open() -> closing[sqlite3.Connection]:
    return closing(open_database(Path(settings().path) / "actions.db", TABLES, {"actions": {"seal": "text"}}))


def _read(row: Any) -> Action:
    audit.check_seal("actions", row[:-1], row[-1], f"The action {row[0]}")
    made = Action(*row[:-1])
    made.arguments, made.result = json.loads(row[5]), json.loads(row[6])
    return made


def write_down(root: str, run: str, agent: str, tool: Tool, arguments: dict[str, Any], result: Any, user: Any) -> str:
    """Remember that a tool changed something. Texts are only kept if they are needed for undoing."""
    can = tool.undo is not None
    now = time.time()
    until = now + tool.undo_within if can and tool.undo_within else None
    kept = json.dumps(result if can else None, ensure_ascii=False, default=plain)
    given = json.dumps(arguments if can else {}, ensure_ascii=False, default=plain)
    id = new_id()
    values = (id, root, run, agent, tool.name, given, kept, "" if user is None else str(user)[:200], now, until,
              "done" if can else "final", "", None, "")  # fmt: skip
    with _open() as db, db:
        _put(db, values)
    audit.write("done", str(user or "")[:200], action=id, run=run, agent=agent, tool=tool.name)
    return id


def _put(db: sqlite3.Connection, values: Sequence[Any]) -> None:
    row = (*values, audit.seal("actions", values))
    db.execute(f"insert or replace into actions values ({','.join('?' * len(row))})", row)  # noqa: S608


def _change(id: str, given: str | None, status: str, note: str, undone: float | None, by: str) -> bool:
    """Write a new state. With ``given``, only if the old one is still that."""
    with _open() as db, db:
        db.execute("begin immediate")
        row = db.execute("select * from actions where id = ?", (id,)).fetchone()
        if _read(row).status != (given or row[10]):
            return False
        _put(db, (*row[:10], status, note, undone, by))
        return True


def list_actions(run: str = "", limit: int = 50) -> list[Action]:
    """What was done, newest first. With a run, only what it and the agents inside it did."""
    with _open() as db:
        query = "select * from actions where ? = '' or root = ? or run = ? order by id desc limit ?"
        rows = db.execute(query, (run, run, run, limit)).fetchall()
    found = []
    for row in rows:
        try:
            found.append(_read(row))
        except Tampered as error:  # it must not hide the others
            warnings.warn(str(error), stacklevel=2)
    return found


def get_action(id: str) -> Action:
    with _open() as db:
        rows = db.execute("select * from actions where substr(id, 1, ?) = ? limit 2", (len(id), id)).fetchall()
    if not id or len(rows) != 1:
        raise SurefootError(f"No single action starts with {id!r}.")
    return _read(rows[0])


async def undo_action(id: str, tools: Finder, by: str = "") -> Action:
    """Take one action back."""
    action = await asyncio.to_thread(get_action, id)
    tool = tools(action.tool) if callable(tools) else tools.get(action.tool)
    if tool is None or tool.undo is None:
        raise SurefootError(f"{action.tool} cannot be undone here, because there is no such tool with undo=.")
    if not action.can_undo:
        raise SurefootError(f"This cannot be undone: {action}")
    if not await asyncio.to_thread(_claim, action):
        raise SurefootError("Somebody else is undoing this right now.")
    try:
        said = await _call(tool.undo, action)
    except BaseException as error:
        await asyncio.shield(asyncio.to_thread(_finish, action.id, "failed", f"{type(error).__name__}: {error}", by))
        raise
    text = "" if said is None else to_text(said)
    await asyncio.to_thread(_finish, action.id, "undone", text, by)
    return await asyncio.to_thread(get_action, action.id)


def _claim(action: Action) -> bool:
    return _change(action.id, action.status, "undoing", action.note, None, action.by)


def _finish(id: str, status: str, note: str, by: str) -> None:
    _change(id, None, status, note[:1000], time.time() if status == "undone" else None, by)
    audit.write("undone" if status == "undone" else "undo failed", by, action=id)
    if status == "undone":
        action = get_action(id)
        lose(action.agent, action.tool, "it was taken back")


async def _call(undo: Callable[..., Any], action: Action) -> Any:
    """The function gets what it asks for by name: arguments of the tool, and ``result``."""
    offers = {**action.arguments, "result": action.result}
    takes = inspect.signature(undo).parameters
    if any(p.kind is p.VAR_KEYWORD for p in takes.values()):
        ready = offers
    else:
        ready = {name: offers[name] for name in takes if name in offers}
    if inspect.iscoroutinefunction(undo):
        return await undo(**ready)
    work = functools.partial(contextvars.copy_context().run, undo, **ready)
    return await asyncio.get_running_loop().run_in_executor(_threads, work)


async def undo_run(run: str, tools: Finder, by: str = "") -> list[Action]:
    """Take back everything that a run did, the newest first. Goes on if one of them fails."""
    done = []
    for action in await asyncio.to_thread(list_actions, run, 100_000):
        if action.can_undo:
            try:
                action = await undo_action(action.id, tools, by)
            except Exception:
                action = await asyncio.to_thread(get_action, action.id)
        done.append(action)
    return done
