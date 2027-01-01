"""Conversations that are kept, so that any server can go on with them."""

from __future__ import annotations

import asyncio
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
from .files import pack
from .guard import drop_part, guarded
from .journal import holds, known
from .record import new_id
from .schema import plain
from .settings import settings

if TYPE_CHECKING:
    from .agent import Runnable
    from .engine import Result, Run

TABLES = """
create table if not exists chats (
  id text primary key, name text, person text, called text, messages text, made real, changed real, lock text,
  owner text, seen real, run text, key text, answer text);
create index if not exists chats_run on chats (run);
create index if not exists chats_person on chats (person);
create table if not exists desk (
  id text primary key, agent text, person text, status text, who text, reason text, changed real, unread integer);
create table if not exists said (id text primary key, chat text, n integer, who text, text text, at real);
create index if not exists said_chat on said (chat, n);
"""
_LEASE = 45.0  # seconds after which a message counts as lost if its program gives no sign of life
_BEAT = 10.0
_ONCE = 86_400.0  # seconds for which the answer to a request without a chat is kept
_KEPT = 5_000_000  # bytes of a file that stays in the conversation
_SOON = "?"  # in the place of the run that is about to begin


_UNSURE = (
    "The server died in the middle of this, and nobody knows what was done. Look, and send it with a new key if it is "
    "still to be done."
)
_BUSY = "The message before this one has no answer yet. Wait for it, or begin another chat."


class ChatBusy(SurefootError):
    """The message before this one has no answer yet."""


class Unsure(SurefootError):
    """The program died in the middle of this message, and nobody knows what was done."""


def _file() -> Path:
    return Path(settings().path) / "chats.db"


def key_of(name: str, person: str, called: str) -> str:
    """People choose the names of their chats, so the same name of somebody else is another chat."""
    return hashlib.sha256(json.dumps([name, person, called], ensure_ascii=False).encode()).hexdigest()[:40]


class Kept:
    """One conversation of one user with one agent. With ``once``, only the answer to one request without a chat."""

    def __init__(self, agent: Runnable, user: Any, called: str, once: bool = False, durable: bool = False) -> None:
        from .wallet import name_of

        if not agent.name:
            raise SurefootError("An agent needs a name for chats that are kept: Agent(..., name=...).")
        if not isinstance(called, str) or not 0 < len(called) <= 200:
            raise SurefootError("The id of a chat must be a text of up to 200 letters.")
        self.agent, self.person, self.called = agent, "" if user is None else name_of(user), called
        self.id, self.owner = key_of(agent.name, self.person, called), ""
        self.durable = durable or agent.durable
        if once:
            self.id, self.called = key_of(f"{agent._what} {agent.name}", self.person, f"once {called}"), ""
        self.answer: dict[str, Any] | None = None  # if the message had an answer already

    def read(self) -> list[dict[str, Any]]:
        """All messages so far."""
        if not exists(_file()):
            return []
        with guarded(_file(), TABLES, ("chats", self.id)) as db:
            row = db.execute("select messages, lock from chats where id = ?", (self.id,)).fetchone()
        return _messages(row[1], row[0]) if row else []

    def take(self, key: str = "") -> list[dict[str, Any]]:
        """All messages so far, and nobody else may add one until there is an answer or ``let``.

        If the last message had the same ``key``, nothing begins, and its answer is in ``answer``.
        """
        from .waiting import _closed, _new_lock

        now, owner = time.time(), new_id()
        with guarded(_file(), TABLES, ("chats", self.id), write=True) as db:
            query = "select messages, lock, owner, seen, run, key, answer from chats where id = ?"
            row = db.execute(query, (self.id,)).fetchone()
            if row and row[2] and now - row[3] < _LEASE:
                raise ChatBusy(_BUSY)
            if row and row[4] and holds(row[4]):  # its program has died, and another one goes on with it
                raise ChatBusy(_BUSY)
            if row and key and row[5] == key:
                if not row[4]:
                    self.answer = json.loads(opened(row[1], row[6]))
                    return _messages(row[1], row[0])
                # What is written down has begun. Without that, it is only known that it may have.
                if row[4] != _SOON and (known(row[4]) or (not self.durable and changes(self.agent))):
                    raise Unsure(_UNSURE)
            if row:
                query = "update chats set owner = ?, seen = ?, run = ?, key = ? where id = ?"
                db.execute(query, (owner, now, _SOON, key, self.id))
            else:
                lock = _new_lock(self.agent)
                db.execute("insert into chats values (?,?,?,?,?,?,?,?,?,?,?,?,?)", (
                    self.id, self.agent.name, self.person, self.called, _closed(lock, "[]"), now, now, lock, owner,
                    now, _SOON, key, ""))  # fmt: skip
        self.owner = owner
        _pulse.add(self.id, owner)
        return _messages(row[1], row[0]) if row else []

    def join(self, run: Run) -> None:
        """Let this run make the answer. What it says is here before it counts as done, or a crash could lose it."""

        async def before() -> None:
            await asyncio.to_thread(self._mark, run.id)

        async def after(result: Result) -> None:
            await asyncio.to_thread(self._put, run.id, result)

        run.before, run.after = before, after

    def _mark(self, run: str) -> None:
        with guarded(_file(), TABLES, ("chats", self.id), write=True) as db:
            query = "update chats set run = ? where id = ? and owner = ?"
            if not db.execute(query, (run, self.id, self.owner)).rowcount:
                raise ChatBusy("This took too long to begin, and somebody else goes on with the chat.")

    def _put(self, run: str, result: Result) -> None:
        self.owner = ""
        _pulse.remove(self.id)
        finish(run, result)

    def fail(self, answer: dict[str, Any] | None) -> None:
        """It has failed. Whoever sends the same again gets the same error, or a new try if there is no ``answer``."""
        from .waiting import _closed

        if not self.owner:
            return
        owner, self.owner = self.owner, ""
        _pulse.remove(self.id)
        with guarded(_file(), TABLES, ("chats", self.id), write=True) as db:
            row = db.execute("select lock from chats where id = ? and owner = ?", (self.id, owner)).fetchone()
            if row and answer:
                query = "update chats set answer = ?, owner = '', run = '' where id = ?"
                db.execute(query, (_closed(row[0], json.dumps(answer, ensure_ascii=False)), self.id))
            elif row:
                db.execute("update chats set key = '', owner = '', run = '' where id = ?", (self.id,))

    def write(self, messages: list[dict[str, Any]], answer: dict[str, Any]) -> None:
        """Put this in after ``take``, without a run of the agent."""
        from .waiting import _closed

        owner, self.owner = self.owner, ""
        _pulse.remove(self.id)
        with guarded(_file(), TABLES, ("chats", self.id), write=True) as db:
            row = db.execute("select lock from chats where id = ? and owner = ?", (self.id, owner)).fetchone()
            if not row:
                raise ChatBusy(_BUSY)
            texts = (_closed(row[0], json.dumps(v, ensure_ascii=False, default=plain)) for v in (messages, answer))
            query = "update chats set messages = ?, answer = ?, changed = ?, owner = '', run = '' where id = ?"
            db.execute(query, (*texts, time.time(), self.id))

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


def finish(run: str, result: Result) -> None:
    """The answer of a run belongs into the chat that waits for it, also if another program has begun it."""
    from .waiting import _closed

    if not exists(_file()):
        return
    with guarded(_file(), TABLES) as db:
        found = db.execute("select id from chats where run = ?", (run,)).fetchone()
    if not found:  # it was in no chat, or the chat was deleted meanwhile, for example with its user
        return
    with guarded(_file(), TABLES, ("chats", found[0]), write=True) as db:
        if row := db.execute("select lock, called from chats where id = ? and run = ?", (found[0], run)).fetchone():
            texts = (
                json.dumps(v, ensure_ascii=False, default=plain)
                for v in (_with_files(result) if row[1] else [], shown(result))
            )
            query = "update chats set messages = ?, answer = ?, changed = ?, owner = '', run = '' where id = ?"
            db.execute(query, (*(_closed(row[0], t) for t in texts), time.time(), found[0]))


def _with_files(result: Result) -> list[dict[str, Any]]:
    """The conversation, with what the agent has made, so that people still see it later. Models do not get it again."""
    small = [pack(f) for f in result.files if len(f.data) <= _KEPT]
    if not small or not result.messages or result.messages[-1]["role"] != "assistant":
        return result.messages
    return [*result.messages[:-1], result.messages[-1] | {"shown": small}]


def changes(app: Runnable) -> bool:
    """Whether a run may change something. Steps of a flow and tools that nobody has loaded yet are not known."""
    from .waiting import inside

    if any(callable(s.work) for s in getattr(app, "steps", {}).values()):
        return True
    return any(a.sources or any(t.effect != "read" and (t.hands_over or not t.quiet) for t in a.tools.values())
               for a in inside(app))  # fmt: skip


def shown(result: Result) -> dict[str, Any]:
    """What whoever has asked gets."""
    return {
        "id": result.id, "text": result.text, "output": result.output, "stopped": result.stopped,
        "blocked": bool(result.blocked), "files": [pack(f) for f in result.files],
        "sources": [str(s) for s in result.sources],
    }  # fmt: skip


def opened(lock: str, text: str) -> str:
    from .waiting import _opened

    return _opened(lock, text) if text else ""


def _messages(lock: str, text: str) -> list[dict[str, Any]]:
    return list(json.loads(opened(lock, text)))


def _delete(id: str) -> bool:
    with guarded(_file(), TABLES, ("chats", id), write=True, wipe=True) as db:
        found = db.execute("delete from chats where id = ?", (id,)).rowcount
        db.execute("delete from desk where id = ?", (id,))
        db.execute("delete from said where chat = ?", (id,))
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
        query = "select id, name, person, called, made, changed, messages, lock, answer from chats"
        if person is None:
            rows = db.execute(f"{query} order by made").fetchall()
        else:
            rows = db.execute(f"{query} where person = ? order by made", (person,)).fetchall()
    names = ("id", "agent", "person", "chat", "made", "changed")
    return [
        dict(zip(names, r[:6], strict=True)) | {"messages": _messages(r[7], r[6]), "answer": opened(r[7], r[8])}
        for r in rows
    ]


def rewrite(id: str, change: Callable[[str], str]) -> None:
    """Change the texts of a chat, for example to take somebody out of it."""
    from .waiting import _closed

    with guarded(_file(), TABLES, ("chats", id), write=True, wipe=True) as db:
        if row := db.execute("select messages, answer, lock from chats where id = ?", (id,)).fetchone():
            texts = [_closed(row[2], change(opened(row[2], t))) if t else t for t in row[:2]]
            db.execute("update chats set messages = ?, answer = ? where id = ?", (*texts, id))
            for said, text in db.execute("select id, text from said where chat = ?", (id,)).fetchall():
                values = (
                    _closed(row[2], json.loads(change(json.dumps(opened(row[2], text), ensure_ascii=False)))),
                    said,
                )
                db.execute("update said set text = ? where id = ?", values)


def clean(keep: float) -> int:
    """Delete chats in which nobody has said anything for so many seconds, and single answers after a day."""
    if not exists(_file()):
        return 0
    limit = time.time() - keep
    with guarded(_file(), TABLES) as db:
        query = "select id from chats where (changed < ? and seen < ?) or (called = '' and changed < ? and seen < ?)"
        day = time.time() - min(keep, _ONCE)
        ids = [r[0] for r in db.execute(query, (limit, limit, day, day))]
    return sum(map(_delete, ids))
