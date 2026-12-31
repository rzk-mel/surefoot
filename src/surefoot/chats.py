"""Conversations that are kept, so that any server can go on with them."""

from __future__ import annotations

import hashlib
import json
import sqlite3
import threading
import time
from collections.abc import Callable
from pathlib import Path
from typing import TYPE_CHECKING, Any

from .database import exists
from .errors import SurefootError
from .guard import drop_part, guarded
from .journal import holds
from .record import new_id
from .settings import settings

if TYPE_CHECKING:
    from .agent import Agent

TABLES = """
create table if not exists chats (
  id text primary key, name text, person text, called text, messages text, made real, changed real, lock text,
  owner text, seen real, run text);
create index if not exists chats_person on chats (person);
"""
_LEASE = 45.0  # seconds after which a message counts as lost if its program gives no sign of life
_BEAT = 10.0


_BUSY = "The message before this one has no answer yet. Wait for it, or begin another chat."


class ChatBusy(SurefootError):
    """The message before this one has no answer yet."""


def _file() -> Path:
    return Path(settings().path) / "chats.db"


def key_of(name: str, person: str, called: str) -> str:
    """People choose the names of their chats, so the same name of somebody else is another chat."""
    return hashlib.sha256(json.dumps([name, person, called], ensure_ascii=False).encode()).hexdigest()[:40]


class Kept:
    """One conversation of one user with one agent."""

    def __init__(self, agent: Agent, user: Any, called: str) -> None:
        from .wallet import name_of

        if not agent.name:
            raise SurefootError("An agent needs a name for chats that are kept: Agent(..., name=...).")
        if not isinstance(called, str) or not 0 < len(called) <= 200:
            raise SurefootError("The id of a chat must be a text of up to 200 letters.")
        self.agent, self.person, self.called = agent, "" if user is None else name_of(user), called
        self.id, self.owner = key_of(agent.name, self.person, called), ""

    def read(self) -> list[dict[str, Any]]:
        """All messages so far."""
        if not exists(_file()):
            return []
        with guarded(_file(), TABLES, ("chats", self.id)) as db:
            row = db.execute("select messages, lock from chats where id = ?", (self.id,)).fetchone()
        return _opened(row[1], row[0]) if row else []

    def take(self) -> list[dict[str, Any]]:
        """All messages so far, and nobody else may add one until ``put`` or ``let``."""
        from .waiting import _closed, _new_lock

        now, owner = time.time(), new_id()
        with guarded(_file(), TABLES, ("chats", self.id), write=True) as db:
            row = db.execute("select messages, lock, owner, seen, run from chats where id = ?", (self.id,)).fetchone()
            if row and row[2] and now - row[3] < _LEASE:
                raise ChatBusy(_BUSY)
            if row and row[4] and holds(row[4]):  # its program has died, and another one goes on with it
                raise ChatBusy(_BUSY)
            if row:
                db.execute("update chats set owner = ?, seen = ? where id = ?", (owner, now, self.id))
            else:
                lock = _new_lock(self.agent)
                db.execute("insert into chats values (?,?,?,?,?,?,?,?,?,?,?)", (
                    self.id, self.agent.name, self.person, self.called, _closed(lock, "[]"), now, now, lock, owner,
                    now, ""))  # fmt: skip
        self.owner = owner
        _pulse.add(self.id, owner)
        return _opened(row[1], row[0]) if row else []

    def mark(self, run: str) -> None:
        """Which run makes the answer. If it is durable, its answer gets here also after a crash."""
        with guarded(_file(), TABLES, ("chats", self.id), write=True) as db:
            db.execute("update chats set run = ? where id = ? and owner = ?", (run, self.id, self.owner))

    def put(self, messages: list[dict[str, Any]]) -> None:
        """Keep what was said, and let the next message in."""
        from .waiting import _closed

        owner, self.owner = self.owner, ""
        _pulse.remove(self.id)
        with guarded(_file(), TABLES, ("chats", self.id), write=True) as db:
            row = db.execute("select lock, owner from chats where id = ?", (self.id,)).fetchone()
            if row is None or row[1] != owner:
                return  # deleted meanwhile, for example with its user, or lost to another message
            text = _closed(row[0], json.dumps(messages, ensure_ascii=False))
            db.execute("update chats set messages = ?, changed = ?, owner = '', run = '' where id = ?",
                       (text, time.time(), self.id))  # fmt: skip

    def let(self) -> None:
        """There was no answer, so nothing is added."""
        if self.owner:
            owner, self.owner = self.owner, ""
            _pulse.remove(self.id)
            with guarded(_file(), TABLES, ("chats", self.id), write=True) as db:
                db.execute("update chats set owner = '' where id = ? and owner = ?", (self.id, owner))

    def delete(self) -> bool:
        """Forget what was said."""
        return exists(_file()) and _delete(self.id)


def finish(run: str, messages: list[dict[str, Any]]) -> None:
    """Somebody has gone on with a run after a crash. Its answer belongs into the chat that waits for it."""
    from .waiting import _closed

    if not exists(_file()):
        return
    with guarded(_file(), TABLES) as db:
        found = db.execute("select id from chats where run = ?", (run,)).fetchone()
    if not found:
        return
    with guarded(_file(), TABLES, ("chats", found[0]), write=True) as db:
        if row := db.execute("select lock from chats where id = ? and run = ?", (found[0], run)).fetchone():
            text = _closed(row[0], json.dumps(messages, ensure_ascii=False))
            db.execute("update chats set messages = ?, changed = ?, owner = '', run = '' where id = ?",
                       (text, time.time(), found[0]))  # fmt: skip


def _opened(lock: str, text: str) -> list[dict[str, Any]]:
    from .waiting import _opened as opened

    return list(json.loads(opened(lock, text)))


def _delete(id: str) -> bool:
    with guarded(_file(), TABLES, ("chats", id), write=True, wipe=True) as db:
        found = db.execute("delete from chats where id = ?", (id,)).rowcount
    drop_part(_file(), ("chats", id))
    return bool(found)


class _Pulse:
    """Signs of life for chats that wait for an answer."""

    def __init__(self) -> None:
        self.owners: dict[str, str] = {}
        self.lock = threading.Lock()
        self.thread: threading.Thread | None = None

    def add(self, id: str, owner: str) -> None:
        with self.lock:
            self.owners[id] = owner
            if self.thread is None or not self.thread.is_alive():  # also after a fork
                self.thread = threading.Thread(target=self._go, name="surefoot-chats", daemon=True)
                self.thread.start()

    def remove(self, id: str) -> None:
        with self.lock:
            self.owners.pop(id, None)

    def _go(self) -> None:
        while True:
            time.sleep(_BEAT)
            with self.lock:
                now = list(self.owners.items())
                if not now:
                    self.thread = None
                    return
            try:
                with guarded(_file(), TABLES, write=True) as db:
                    for id, owner in now:
                        db.execute("update chats set seen = ? where id = ? and owner = ?", (time.time(), id, owner))
            except (SurefootError, OSError, sqlite3.Error):
                continue  # the next one may work


_pulse = _Pulse()


# -- for the data of a user ------------------------------------------------


def listed(person: str | None = None) -> list[dict[str, Any]]:
    """All chats, or those of one person."""
    if not exists(_file()):
        return []
    with guarded(_file(), TABLES) as db:
        query = "select id, name, person, called, made, changed, messages, lock from chats"
        if person is None:
            rows = db.execute(f"{query} order by made").fetchall()
        else:
            rows = db.execute(f"{query} where person = ? order by made", (person,)).fetchall()
    names = ("id", "agent", "person", "chat", "made", "changed")
    return [dict(zip(names, r[:6], strict=True)) | {"messages": _opened(r[7], r[6])} for r in rows]


def rewrite(id: str, change: Callable[[str], str]) -> None:
    """Change the texts of a chat, for example to take somebody out of it."""
    from .waiting import _closed
    from .waiting import _opened as opened

    with guarded(_file(), TABLES, ("chats", id), write=True, wipe=True) as db:
        if row := db.execute("select messages, lock from chats where id = ?", (id,)).fetchone():
            text = _closed(row[1], change(opened(row[1], row[0])))
            db.execute("update chats set messages = ? where id = ?", (text, id))


def clean(keep: float) -> int:
    """Delete chats in which nobody has said anything for so many seconds."""
    if not exists(_file()):
        return 0
    limit = time.time() - keep
    with guarded(_file(), TABLES) as db:
        ids = [r[0] for r in db.execute("select id from chats where changed < ? and seen < ?", (limit, limit))]
    return sum(map(_delete, ids))
