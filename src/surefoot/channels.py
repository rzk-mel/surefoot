"""What all bots have in common, in Telegram, Slack, WhatsApp and wherever people write to an agent.

A message is written down before the service may forget it, and an answer before it is sent. So nothing is lost if a
worker dies, and any other worker goes on. In each conversation, one message comes after the other.
"""

from __future__ import annotations

import asyncio
import contextvars
import json
import random
import re
import sqlite3
import threading
import time
import warnings
from collections import defaultdict, deque
from collections.abc import Iterable
from dataclasses import dataclass, field
from functools import partial
from pathlib import Path
from typing import TYPE_CHECKING, Any, ClassVar

from .database import exists
from .errors import ModelError, SurefootError
from .guard import guarded
from .settings import settings

if TYPE_CHECKING:
    from .agent import Agent, Runnable
    from .files import File

TABLES = """
create table if not exists bots (name text primary key, owner text, seen real, next integer);
create table if not exists inbox (
  id text primary key, bot text, person text, chat text, n real, data text, lock text, due real, tries integer);
create index if not exists inbox_next on inbox (bot, chat, n);
create table if not exists outbox (
  id text primary key, bot text, person text, chat text, n real, data text, lock text, due real, tries integer);
create index if not exists outbox_next on outbox (bot, chat, n);
create table if not exists seen (id text primary key, at real);
create index if not exists seen_at on seen (at);
create table if not exists joined (id text primary key, person text, at real);
"""
LEASE = 30.0  # seconds after which another worker does what this one has begun
BEAT = 8.0
_ROOM = 20  # conversations at the same time
_TRIES = 8  # to send an answer
_AGAIN = 5.0  # seconds before a question is put to a busy model again
_JOINED = 30 * 86_400.0  # seconds for which it follows a conversation in which nobody mentions it
_WHATSAPP = 86_400.0 - 60  # seconds after the last message of a customer in which WhatsApp takes an answer
_SEEN = 8 * 86_400.0  # seconds in which a service may send the same message again
TEXTS = {
    "en": {
        "hello": "Hi! What can I do for you?", "new": "We start again. What can I do for you?",
        "limit": "That was a lot at once. Please try again later.",
        "failed": "Sorry, that did not work. Please try again.",
        "kind": "I cannot read that kind of message. Please write it.", "file": "This file cannot be read.",
        "voice": "I could not understand the voice message. Please try again, or write it.",
        "private": "This bot is not for everybody. Your number is {}.",
    },
    "id": {
        "hello": "Halo! Ada yang bisa dibantu?", "new": "Kita mulai dari awal. Ada yang bisa dibantu?",
        "limit": "Pesannya terlalu banyak sekaligus. Coba lagi nanti, ya.",
        "failed": "Maaf, ada yang salah. Silakan coba lagi.",
        "kind": "Maaf, pesan jenis ini belum bisa dibaca. Tolong ditulis, ya.", "file": "File ini tidak bisa dibaca.",
        "voice": "Pesan suaranya belum bisa dipahami. Coba lagi atau tulis saja, ya.",
        "private": "Bot ini tidak untuk umum. Nomor Anda {}.",
    },
}  # fmt: skip


def _file() -> Path:
    return Path(settings().path) / "channels.db"


class Refused(Exception):
    """The service does not want this. ``status`` is 0 if nobody has answered."""

    def __init__(self, status: int, text: str, wait: float = 0) -> None:
        super().__init__(text)
        self.status, self.wait = status, wait


@dataclass
class Arrived:
    """A message as it is written down."""

    id: str
    person: str  # the user for whom the agent works
    chat: str  # the conversation, in the words of the service
    n: float  # its place in the conversation
    data: dict[str, Any]
    joins: bool = False  # from now on, the bot follows this conversation
    follows: bool = False  # it counts only if the bot follows the conversation


@dataclass
class Read:
    """What the message says."""

    text: str
    names: set[str]  # by which only= can know the sender or the place
    number: str  # to tell somebody who may not use it
    language: str = "en"
    group: bool = False
    command: str = ""  # "hello" or "new"
    to: Any = None  # what the answer belongs to
    files: list[File] = field(default_factory=list)


@dataclass
class Bot:
    """An agent in a service. Each service has a class of its own."""

    agent: Agent
    hello: str
    only: set[str]
    per_minute: int
    said: dict[str, deque[float]] = field(default_factory=lambda: defaultdict(deque), repr=False, kw_only=True)

    kind: ClassVar[str] = ""
    longest: ClassVar[int] = 3500  # letters of one message

    @property
    def name(self) -> str:
        return f"{self.kind} {self.agent.name}"

    def check(self) -> str:
        """Raise if a secret is missing. Returns what no other agent may have, too."""
        raise NotImplementedError

    async def listen(self, post: Post) -> None:
        """Get new messages until it is cancelled, and give them to ``post.keep``."""
        raise NotImplementedError

    async def read(self, message: dict[str, Any], chat: str, known: bool) -> Read:
        """Understand a message. ``known`` if the conversation has begun before."""
        raise NotImplementedError

    async def send(self, chat: str, data: dict[str, Any]) -> None:
        """Send a ``text`` or a ``file``."""
        raise NotImplementedError

    async def busy(self, message: dict[str, Any], chat: str) -> None:
        """Show that an answer is being made, until it is cancelled."""

    def too_many(self, person: str) -> bool:
        now, said = time.monotonic(), self.said[person]
        while said and now - said[0] > 60:
            said.popleft()
        said.append(now)
        return len(said) > self.per_minute


def settle(agent: Agent, secrets: Iterable[str], only: Iterable[int | str]) -> set[str]:
    """What is the same for all of them. Returns the names in ``only``."""
    if not agent.name:
        raise SurefootError("An agent needs a name for this: Agent(..., name=...).")
    if wrong := [s for s in secrets if not s.isidentifier()]:
        raise SurefootError(
            f"A token is a secret, and {len(wrong)} of them is in the code. Give the name of an environment variable "
            'instead, such as "TELEGRAM_TOKEN".'
        )
    if isinstance(only, str):
        raise SurefootError("only= takes a list.")
    return {str(o).lstrip("@").casefold() for o in only}


class Closed(SurefootError):
    """The service lets nobody write into this conversation at the moment."""


def check_open(called: str, agent: str) -> None:
    """WhatsApp takes a message only if the customer has written within a day. Otherwise it gets lost without a word."""
    kind, _, chat = called.partition(" ")
    if kind != "whatsapp":
        return
    with guarded(_file(), TABLES) as db:
        row = db.execute("select at from joined where id = ?", (f"{kind} {agent}:{chat}",)).fetchone()
    if not row or time.time() - row[0] > _WHATSAPP:
        raise Closed(
            "WhatsApp only takes an answer within 24 hours after the last message of the customer. It is possible "
            "again as soon as they write."
        )


def pass_on(called: str, agent: str, person: str, text: str, files: list[dict[str, str]], id: str) -> None:
    """What a person has said at the desk goes to the service of the conversation. A second time does nothing."""
    kind, _, chat = called.partition(" ")
    if kind not in ("telegram", "slack", "whatsapp"):
        return
    with guarded(_file(), TABLES, write=True, sure=True) as db:
        if _new(db, f"desk {id}"):
            answers = [*([{"text": text}] if text else []), *({"file": f} for f in files)]
            for n, data in enumerate(answers):
                _add_out(db, f"{id}/{n:04}", f"{kind} {agent}", person, chat, data, "")


def forget(person: str) -> int:
    """Delete what waits for somebody."""
    if not exists(_file()):
        return 0
    with guarded(_file(), TABLES, write=True, wipe=True) as db:
        tables = ("inbox", "outbox", "joined")
        return sum(db.execute(f"delete from {t} where person = ?", (person,)).rowcount for t in tables)  # noqa: S608


def _new(db: sqlite3.Connection, id: str) -> bool:
    """Whether this is here for the first time."""
    return bool(db.execute("insert into seen values (?,?) on conflict (id) do nothing", (id, time.time())).rowcount)


def _add_out(db: sqlite3.Connection, id: str, bot: str, person: str, chat: str, data: Any, lock: str) -> None:
    from .waiting import _closed

    now = time.time()
    values = (id, bot, person, chat, now, _closed(lock, json.dumps(data, ensure_ascii=False)), lock, now, 0)
    db.execute("insert into outbox values (?,?,?,?,?,?,?,?,?) on conflict (id) do nothing", values)


class Post:
    """The part of a worker that runs the bots."""

    def __init__(self, apps: Iterable[Runnable], owner: str) -> None:
        from .waiting import inside

        self.bots: dict[str, Bot] = {
            b.name: b for app in apps for a in {id(a): a for a in [app, *inside(app)]}.values()
            for b in getattr(a, "bots", ())}  # fmt: skip
        secrets = [b.check() for b in self.bots.values()]
        if len(set(secrets)) < len(secrets):
            raise SurefootError("Two agents have the same bot. Each one needs a bot of its own.")
        self.owner = owner
        self.going: dict[str, asyncio.Task[None]] = {}  # conversations that are answered, or sent to, now
        self.listening: dict[str, asyncio.Task[None]] = {}
        self.stopping = False
        self.lock, self.left = threading.Lock(), False
        self.fresh = False  # there is something new, so nobody should sleep

    async def round(self) -> bool:
        """Look once for everything there is to do."""
        if not self.bots or self.stopping:
            return False
        for name, one in self.bots.items():
            if name not in self.listening or self.listening[name].done():
                self.listening[name] = asyncio.create_task(self._listen(one), context=_fresh())
        begun, self.fresh = False, False
        for table, work in (("inbox", self._answer), ("outbox", self._deliver)):
            for row in await asyncio.to_thread(self.take, table):
                begun = True
                key = f"{table} {row['bot']} {row['chat']}"
                self.going[key] = task = asyncio.create_task(self._do(table, row, work), context=_fresh())
                task.add_done_callback(partial(self._ended, key))
        return begun

    def _ended(self, key: str, _: Any) -> None:
        self.going.pop(key, None)
        self.fresh = True  # an answer to send, or the next message

    async def close(self) -> None:
        self.stopping = True
        for task in self.listening.values():
            task.cancel()
        await asyncio.gather(*self.listening.values(), return_exceptions=True)
        if self.going:
            await asyncio.wait(list(self.going.values()), timeout=20)
        for task in self.going.values():
            task.cancel()
        if self.bots:
            await asyncio.to_thread(self.leave)

    async def _listen(self, one: Bot) -> None:
        pause = 1.0
        while not self.stopping:
            began = time.monotonic()
            wait = 0.0
            try:
                await one.listen(self)
            except asyncio.CancelledError:
                raise
            except Refused as error:
                wait = error.wait
                if error.status:  # otherwise only the network was away
                    warnings.warn(f"The bot {one.name} gets nothing at the moment: {error}", stacklevel=2)
            except Exception as error:
                warnings.warn(f"The bot {one.name} gets nothing at the moment: {type(error).__name__}", stacklevel=2)
            pause = 1.0 if time.monotonic() - began > 60 else min(60.0, pause * 2)
            await asyncio.sleep(max(wait, pause * random.uniform(0.4, 0.6)))  # noqa: S311

    # -- the store ---------------------------------------------------------

    def hold(self, name: str) -> int | None:
        """For services where only one may ask: where to go on, or None if another worker asks."""
        with self.lock, guarded(_file(), TABLES, write=True, locks=[("bots", name)]) as db:
            if self.left:  # this thread was late, and must not keep others waiting
                return None
            row = db.execute("select owner, seen, next from bots where name = ?", (name,)).fetchone()
            now = time.time()
            if row and row[0] not in ("", self.owner) and now - row[1] < LEASE:
                return None
            next_ = row[2] if row else 0
            db.execute("insert or replace into bots values (?,?,?,?)", (name, self.owner, now, next_))
            return int(next_)

    def leave(self) -> None:
        self.left = True
        with self.lock, guarded(_file(), TABLES, write=True) as db:
            db.execute("update bots set owner = '' where owner = ?", (self.owner,))

    def keep(self, one: Bot, messages: list[Arrived], next: int | None = None) -> None:
        """Write messages down. Only after that may the service forget them.

        With ``next``, only the one that ``hold`` has chosen may do it, and it goes on there.
        """
        from .waiting import _closed, _new_lock

        lock, now = _new_lock(one.agent), time.time()
        with guarded(_file(), TABLES, write=True, sure=True, locks=[("bots", one.name)]) as db:
            if next is not None:
                row = db.execute("select owner, next from bots where name = ?", (one.name,)).fetchone()
                if not row or row[0] != self.owner:  # this took too long. Another worker gets them, too, and not both
                    return
                db.execute("update bots set next = ? where name = ?", (max(next, row[1]), one.name))
            for m in messages:
                id, place = f"{one.name}:{m.id}", f"{one.name}:{m.chat}"
                if m.joins:
                    db.execute("insert or replace into joined values (?,?,?)", (place, m.person, now))
                if m.follows and not db.execute("select 1 from joined where id = ?", (place,)).fetchone():
                    continue
                if _new(db, id):
                    data = _closed(lock, json.dumps(m.data))
                    values = (id, one.name, m.person, m.chat, m.n, data, lock, now, 0)
                    db.execute("insert into inbox values (?,?,?,?,?,?,?,?,?)", values)
            db.execute("delete from seen where at < ?", (now - _SEEN,))
            db.execute("delete from joined where at < ?", (now - _JOINED,))
        self.fresh = True

    def take(self, table: str) -> list[dict[str, Any]]:
        """The oldest of each conversation, because one comes after the other."""
        from .waiting import _opened

        room, now, taken = _ROOM - len(self.going), time.time(), list[dict[str, Any]]()
        if room <= 0 or not exists(_file()):
            return taken
        marks = ", ".join("?" * len(self.bots))
        query = f"""select id, bot, person, chat, data, lock, tries from {table} t where due <= ? and bot in ({marks})
                    and not exists (select 1 from {table} o where o.bot = t.bot and o.chat = t.chat
                                    and (o.n < t.n or (o.n = t.n and o.id < t.id)))
                    order by due limit ?"""  # noqa: S608
        values = (now, *self.bots, room + len(self.going))
        with guarded(_file(), TABLES) as db:
            rows = db.execute(query, values).fetchall()
        rows = [r for r in rows if f"{table} {r[1]} {r[3]}" not in self.going][:room]
        if not rows:
            return taken
        with guarded(_file(), TABLES, write=True) as db:
            for r in rows:
                update = f"update {table} set due = ?, tries = tries + 1 where id = ? and due <= ?"  # noqa: S608
                if db.execute(update, (now + LEASE, r[0], now)).rowcount:
                    row = dict(zip(("id", "bot", "person", "chat", "data", "lock", "tries"), r, strict=True))
                    row["tries"] += 1
                    row["data"] = json.loads(_opened(r[5], r[4]))
                    taken.append(row)
        return taken

    def set(self, table: str, id: str, wait: float) -> None:
        with guarded(_file(), TABLES, write=True) as db:
            db.execute(f"update {table} set due = ? where id = ?", (time.time() + wait, id))  # noqa: S608

    def done(self, table: str, row: dict[str, Any], answers: Iterable[Any] = ()) -> None:
        """In one step: it is not to be done any more, and its answers are to be sent."""
        with guarded(_file(), TABLES, write=True, sure=True) as db:
            if not db.execute(f"delete from {table} where id = ?", (row["id"],)).rowcount:  # noqa: S608
                return  # another worker was faster, or it was deleted with its user
            for n, data in enumerate(answers):
                _add_out(db, f"{row['id']}/{n:04}", row["bot"], row["person"], row["chat"], data, row["lock"])

    async def _do(self, table: str, row: dict[str, Any], work: Any) -> None:
        async def beat() -> None:
            while True:
                await asyncio.sleep(BEAT)
                await asyncio.to_thread(self.set, table, row["id"], LEASE)

        alive = asyncio.create_task(beat())
        try:
            await work(self.bots[row["bot"]], row)
        except asyncio.CancelledError:
            raise
        except Exception as error:
            text = str(error) if isinstance(error, Refused | SurefootError) else type(error).__name__
            warnings.warn(f"A message of the bot {row['bot']} is tried again: {text}", stacklevel=2)
            await asyncio.to_thread(self.set, table, row["id"], min(300, 2 ** row["tries"]))
        finally:
            alive.cancel()

    # -- answering ---------------------------------------------------------

    async def _answer(self, one: Bot, row: dict[str, Any]) -> None:
        from . import desk
        from .chats import Kept

        kept = Kept(one.agent, row["person"], f"{one.kind} {row['chat']}", durable=True)
        broken = False
        try:
            read = await one.read(row["data"], row["chat"], bool(await asyncio.to_thread(kept.read)))
        except SurefootError as error:  # a file that is too large, or that nobody can read
            read, broken = getattr(error, "read", Read("", set(), "")), True
        texts = TEXTS["id" if read.language.lower().startswith("id") else "en"]

        async def done(*said: str, files: Iterable[Any] = ()) -> None:
            answers: list[dict[str, Any]] = [{"text": part} for s in said for part in split(s, one.longest)]
            answers += [{"file": f} for f in files]
            if read.to is not None and answers:
                answers[0]["to"] = read.to
            await asyncio.to_thread(self.done, "inbox", row, answers)

        if one.only and not read.names & one.only:
            await done(*[] if read.group else [texts["private"].format(read.number)])
            return
        if row["tries"] == 1 and one.too_many(row["person"]):
            await done(texts["limit"])
            return
        if read.command == "hello":
            await done(one.hello or texts["hello"])
            return
        if read.command == "new":
            now = await asyncio.to_thread(desk.state, one.agent, kept.id)
            if not now or now.status == "agent":  # otherwise a colleague would lose it
                await asyncio.to_thread(kept.delete)
                await done(texts["new"])
                return
        if broken:
            await done(texts["file"])
            return
        if not read.text and not read.files:
            await done(texts["kind"])
            return
        busy = asyncio.create_task(one.busy(row["data"], row["chat"]))
        try:
            await self._run(one, row, kept, read, texts, done)
        finally:
            busy.cancel()
            await asyncio.gather(busy, return_exceptions=True)

    async def _run(self, one: Bot, row: dict[str, Any], kept: Any, read: Read, texts: dict[str, str],
                   done: Any) -> None:  # fmt: skip
        from .chats import ChatBusy, Unsure, shown
        from .desk import hold
        from .ears import NoEars, Unheard
        from .errors import BadFile, LimitReached
        from .journal import InDoubt, NotKept, Paused
        from .switch import Stopped

        agent, key, files = one.agent, row["id"], read.files
        later = 0.0
        try:
            if await asyncio.to_thread(hold, agent, kept, read.text, files, key):
                await done()
                return
            history = await asyncio.to_thread(kept.take, key)
            answer = kept.answer
            if not answer:  # otherwise it was answered already, but the note about it got lost
                extra: dict[str, Any] = {"files": files} if files else {}
                result = await agent.arun(
                    read.text, user=row["person"], history=history, _chat=kept, _durable=True, **extra
                )
                answer = shown(result)
            if "error" in answer:
                await done(texts["failed"])
                return
            await done(answer["text"] or ("" if answer["files"] else texts["failed"]), files=answer["files"])
        except (ChatBusy, Paused):  # the message before has no answer yet, or another worker goes on with this one
            later = 2.0
        except (InDoubt, NotKept):
            later = 30.0  # somebody has to look: surefoot resume
        except Unsure:
            await done(texts["failed"])
        except (LimitReached, Stopped):
            await asyncio.to_thread(kept.fail, None)
            await done(texts["limit"])
        except BadFile as error:
            await asyncio.to_thread(kept.fail, None)
            if isinstance(error, NoEars):
                warnings.warn(f"{one.name}: {error}", stacklevel=2)
            await done(
                texts["kind" if isinstance(error, NoEars) else "voice" if isinstance(error, Unheard) else "file"]
            )
        except Exception as error:
            again = isinstance(error, ModelError) and error.retry and row["tries"] < 3
            await asyncio.to_thread(kept.fail, None)
            if not again:
                warnings.warn(f"A message to {one.name} has failed: {type(error).__name__}: {error}", stacklevel=2)
                await done(texts["failed"])
            else:
                later = _AGAIN * row["tries"]
        finally:
            await asyncio.shield(asyncio.to_thread(kept.let))
        if later:
            await asyncio.to_thread(self.set, "inbox", row["id"], later)

    # -- sending -----------------------------------------------------------

    async def _deliver(self, one: Bot, row: dict[str, Any]) -> None:
        try:
            await one.send(row["chat"], row["data"])
        except Refused as error:
            if error.status in (400, 403) or row["tries"] >= _TRIES:  # such as somebody who has blocked the bot
                warnings.warn(f"{one.name} could not send a message: {error}", stacklevel=2)
            else:
                wait = max(error.wait, min(600, 2 ** row["tries"]) * random.uniform(0.8, 1.2))  # noqa: S311
                await asyncio.to_thread(self.set, "outbox", row["id"], wait)
                return
        await asyncio.to_thread(self.done, "outbox", row)


def _fresh() -> contextvars.Context:
    from .engine import alone

    made = contextvars.Context()
    made.run(alone.set, True)
    return made


def split(text: str, longest: int = Bot.longest) -> list[str]:
    """Parts that a service takes, cut where a paragraph, a line or a word ends. Code stays code in every part."""
    parts, rest, inside = [], text.strip(), ""
    while rest:
        if len(rest) + len(inside) <= longest:
            parts.append(inside + rest)
            break
        cut = next((c for end in ("\n\n", "\n", " ") if (c := rest.rfind(end, longest // 2, longest)) > 0), longest)
        part, rest = inside + rest[:cut].rstrip(), rest[cut:].lstrip("\n") if cut < longest else rest[cut:]
        fences = re.findall(r"^```.*$", part, re.M)
        inside = f"{fences[-1]}\n" if len(fences) % 2 else ""
        parts.append(part + ("\n```" if inside else ""))
    return parts
