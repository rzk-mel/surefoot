"""An agent as a bot in Telegram: ``agent.telegram("TELEGRAM_TOKEN")``, and `surefoot work app.py` runs it.

It asks Telegram for new messages, so it needs no address of its own and also runs on a laptop. One worker asks, and any
of them answers. A message is written down before Telegram may forget it, and an answer before it is sent.
"""

from __future__ import annotations

import asyncio
import contextlib
import contextvars
import html
import json
import os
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
from typing import TYPE_CHECKING, Any

from .database import exists
from .errors import ModelError, SurefootError
from .guard import guarded
from .settings import settings

if TYPE_CHECKING:
    from .agent import Agent, Runnable

TABLES = """
create table if not exists bots (name text primary key, owner text, seen real, next integer);
create table if not exists inbox (
  id text primary key, bot text, person text, chat text, n integer, data text, lock text, due real, tries integer);
create index if not exists inbox_next on inbox (bot, chat, n);
create table if not exists outbox (
  id text primary key, bot text, person text, chat text, n real, data text, lock text, due real, tries integer);
create index if not exists outbox_next on outbox (bot, chat, n);
"""
_POLL = 10  # seconds that Telegram waits for something new
_LEASE = 30.0  # seconds after which another worker asks, or does what this one has begun
_BEAT = 8.0
_ROOM = 20  # conversations at the same time
_LONG = 3500  # letters of one message. Telegram allows 4096, and counts some twice
_TRIES = 8
_AGAIN = 5.0  # seconds before a question is put to a busy model again
_LARGEST = 20_000_000  # bytes of a file that a bot can get
_TEXTS = {
    "en": {
        "hello": "Hi! What can I do for you?", "new": "We start again. What can I do for you?",
        "limit": "That was a lot at once. Please try again later.",
        "failed": "Sorry, that did not work. Please try again.",
        "kind": "I cannot read that kind of message. Please write it.", "file": "This file cannot be read.",
        "private": "This bot is not for everybody. Your number is {}.",
    },
    "id": {
        "hello": "Halo! Ada yang bisa dibantu?", "new": "Kita mulai dari awal. Ada yang bisa dibantu?",
        "limit": "Pesannya terlalu banyak sekaligus. Coba lagi nanti, ya.",
        "failed": "Maaf, ada yang salah. Silakan coba lagi.",
        "kind": "Maaf, pesan jenis ini belum bisa dibaca. Tolong ditulis, ya.", "file": "File ini tidak bisa dibaca.",
        "private": "Bot ini tidak untuk umum. Nomor Anda {}.",
    },
}  # fmt: skip


def _file() -> Path:
    return Path(settings().path) / "telegram.db"


@dataclass
class Bot:
    """A bot of an agent."""

    agent: Agent
    token: str  # the name of an environment variable
    hello: str
    only: set[str]
    per_minute: int
    api: str
    groups: bool
    me: dict[str, Any] = field(default_factory=dict, repr=False)  # what Telegram says about the bot
    said: dict[str, deque[float]] = field(default_factory=lambda: defaultdict(deque), repr=False)

    @property
    def name(self) -> str:
        return self.agent.name

    def known(self) -> str:
        value = os.environ.get(self.token, "").strip()
        if not re.fullmatch(r"\d+:[\w-]{20,}", value):
            raise SurefootError(
                f"{self.token} is not set, or is no token of a bot. Write to @BotFather in Telegram: /newbot. Then set "
                f"the token that you get: export {self.token}=..."
            )
        return value


def bot(agent: Agent, token: str, hello: str, only: Iterable[int | str], per_minute: int, api: str,
        groups: bool) -> Bot:  # fmt: skip
    """See Agent.telegram()."""
    if not agent.name:
        raise SurefootError("An agent needs a name for this: Agent(..., name=...).")
    if not token.isidentifier():
        raise SurefootError(
            "The token is a secret. Give the name of an environment variable: telegram('TELEGRAM_TOKEN')."
        )
    if isinstance(only, str):
        raise SurefootError("only= takes a list.")
    names = {str(o).lstrip("@").casefold() for o in only}
    return Bot(agent, token, hello, names, per_minute, api.rstrip("/"), groups)


def chat_name(chat: Any) -> str:
    """How a conversation in Telegram is called here."""
    return f"telegram {chat}"


def pass_on(called: str, agent: str, person: str, text: str, id: str) -> None:
    """What a person has said at the desk goes to Telegram, if the conversation is there."""
    if called.startswith("telegram "):
        with guarded(_file(), TABLES, write=True, sure=True) as db:
            _add_out(db, id, agent, person, called[9:], {"text": text}, "")


def forget(person: str) -> int:
    """Delete what waits for somebody."""
    if not exists(_file()):
        return 0
    with guarded(_file(), TABLES, write=True, wipe=True) as db:
        return sum(db.execute(f"delete from {t} where person = ?", (person,)).rowcount for t in ("inbox", "outbox"))  # noqa: S608


def _add_out(db: sqlite3.Connection, id: str, bot: str, person: str, chat: str, data: Any, lock: str) -> None:
    from .waiting import _closed

    now = time.time()
    text = _closed(lock, json.dumps(data, ensure_ascii=False))
    db.execute(
        "insert into outbox values (?,?,?,?,?,?,?,?,?) on conflict (id) do nothing",
        (id, bot, person, chat, now, text, lock, now, 0),
    )


class _Refused(Exception):
    """Telegram does not want this."""

    def __init__(self, status: int, text: str, wait: float) -> None:
        super().__init__(text)
        self.status, self.wait = status, wait


class Post:
    """The part of a worker that runs the bots."""

    def __init__(self, apps: Iterable[Runnable], owner: str) -> None:
        from .waiting import inside

        self.bots = {b.name: b for app in apps for a in {id(a): a for a in [app, *inside(app)]}.values()
                     for b in getattr(a, "bots", ())}  # fmt: skip
        tokens = [b.known() for b in self.bots.values()]
        if len(set(tokens)) < len(tokens):
            raise SurefootError("Two agents have the same bot. Each one needs its own: /newbot at @BotFather.")
        self.owner = owner
        self.going: dict[str, asyncio.Task[None]] = {}  # conversations that are answered, or sent to, now
        self.asking: dict[str, asyncio.Task[None]] = {}
        self.stopping = False
        self.lock, self.left = threading.Lock(), False
        self.fresh = False  # there is something new, so nobody should sleep

    async def round(self) -> bool:
        """Look once for everything there is to do."""
        if not self.bots or self.stopping:
            return False
        for name, one in self.bots.items():
            if name not in self.asking or self.asking[name].done():
                self.asking[name] = asyncio.create_task(self._ask(one), context=_fresh())
        begun, self.fresh = False, False
        for table, work in (("inbox", self._answer), ("outbox", self._deliver)):
            for row in await asyncio.to_thread(self._take, table):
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
        for task in self.asking.values():
            task.cancel()
        await asyncio.gather(*self.asking.values(), return_exceptions=True)
        if self.going:
            await asyncio.wait(list(self.going.values()), timeout=20)
        for task in self.going.values():
            task.cancel()
        if self.bots:
            await asyncio.to_thread(self._leave)

    # -- Telegram ----------------------------------------------------------

    async def _call(self, one: Bot, method: str, time_: float = 30, files: Any = None, /, **data: Any) -> Any:
        import httpx

        from .models.base import _client

        address = f"{one.api}/bot{one.known()}/{method}"
        more: dict[str, Any] = {"data": data, "files": files} if files else {"json": data}
        try:
            answer = await _client().post(address, timeout=time_, **more)
            made = answer.json()
        except (httpx.HTTPError, ValueError) as error:  # its text can have the address in it, and that has the token
            raise _Refused(0, f"Telegram cannot be reached ({type(error).__name__})", 0) from None
        if not made.get("ok"):
            wait = (made.get("parameters") or {}).get("retry_after") or 0
            raise _Refused(int(made.get("error_code") or 500), str(made.get("description", ""))[:300], float(wait))
        return made["result"]

    async def _ask(self, one: Bot) -> None:
        """Get new messages, as long as no other worker does it."""
        pause, cleared = 1.0, False
        while not self.stopping:
            offset = await asyncio.to_thread(self._hold, one.name)
            if offset is None:
                await asyncio.sleep(_LEASE / 6)
                continue
            try:
                if one.groups and not one.me:
                    one.me = await self._call(one, "getMe")
                found = await self._call(one, "getUpdates", _POLL + 15, offset=offset, timeout=_POLL,
                                         allowed_updates=["message"])  # fmt: skip
                pause = 1.0
            except _Refused as error:
                if error.status == 409 and "webhook" in str(error) and not cleared:
                    cleared = True
                    await self._quietly(one, "deleteWebhook")
                    continue
                if error.status == 401:
                    warnings.warn(f"Telegram does not know the token in {one.token}. Get it again: @BotFather, /token.",
                                  stacklevel=2)  # fmt: skip
                elif error.status == 409:
                    warnings.warn(
                        f"Another program uses the bot of {one.name}, too. Only one can: {error}", stacklevel=2
                    )
                await asyncio.sleep(max(error.wait, pause * random.uniform(0.8, 1.2)))  # noqa: S311
                pause = min(60.0, pause * 2)
                continue
            if found:
                await asyncio.to_thread(self._keep, one, found)
                self.fresh = True

    async def _quietly(self, one: Bot, method: str, **data: Any) -> None:
        with contextlib.suppress(_Refused):
            await self._call(one, method, **data)

    # -- the store ---------------------------------------------------------

    def _hold(self, name: str) -> int | None:
        """Where to go on asking, or None if another worker asks."""
        with self.lock, guarded(_file(), TABLES, write=True, locks=[("bots", name)]) as db:
            if self.left:  # this thread was late, and must not keep others waiting
                return None
            row = db.execute("select owner, seen, next from bots where name = ?", (name,)).fetchone()
            now = time.time()
            if row and row[0] not in ("", self.owner) and now - row[1] < _LEASE:
                return None
            next_ = row[2] if row else 0
            db.execute("insert or replace into bots values (?,?,?,?)", (name, self.owner, now, next_))
            return int(next_)

    def _leave(self) -> None:
        self.left = True
        with self.lock, guarded(_file(), TABLES, write=True) as db:
            db.execute("update bots set owner = '' where owner = ?", (self.owner,))

    def _keep(self, one: Bot, updates: list[dict[str, Any]]) -> None:
        """Write the messages down. Only the next question tells Telegram that they are here."""
        from .waiting import _closed, _new_lock

        lock = _new_lock(one.agent)
        with guarded(_file(), TABLES, write=True, sure=True, locks=[("bots", one.name)]) as db:
            row = db.execute("select owner, next from bots where name = ?", (one.name,)).fetchone()
            if not row or row[0] != self.owner:  # this took too long. Another worker gets them, too, and not both
                return
            updates = [u for u in updates if u["update_id"] >= row[1]]
            for update in updates:
                message = update.get("message") or {}
                chat, sender = message.get("chat") or {}, message.get("from") or {}
                alone = chat.get("type") == "private"
                if not sender or sender.get("is_bot") or not (alone or (one.groups and is_for(message, one.me))):
                    continue
                person = person_of(sender["id"] if alone else f"group{chat['id']}")
                # Each topic of a group is a conversation of its own.
                topic = f"/{message['message_thread_id']}" if message.get("is_topic_message") else ""
                values = (f"{one.name}:{update['update_id']}", one.name, person, f"{chat['id']}{topic}",
                          update["update_id"], _closed(lock, json.dumps(message)), lock, time.time(), 0)  # fmt: skip
                db.execute("insert into inbox values (?,?,?,?,?,?,?,?,?) on conflict (id) do nothing", values)
            if updates:
                last = max(u["update_id"] for u in updates)
                db.execute("update bots set next = ? where name = ?", (last + 1, one.name))

    def _take(self, table: str) -> list[dict[str, Any]]:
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
                if db.execute(update, (now + _LEASE, r[0], now)).rowcount:
                    row = dict(zip(("id", "bot", "person", "chat", "data", "lock", "tries"), r, strict=True))
                    row["tries"] += 1
                    row["data"] = json.loads(_opened(r[5], r[4]))
                    taken.append(row)
        return taken

    def _set(self, table: str, id: str, wait: float) -> None:
        with guarded(_file(), TABLES, write=True) as db:
            db.execute(f"update {table} set due = ? where id = ?", (time.time() + wait, id))  # noqa: S608

    def _done(self, table: str, row: dict[str, Any], answers: list[Any] = ()) -> None:  # type: ignore[assignment]
        """In one step: it is not to be done any more, and its answers are to be sent."""
        with guarded(_file(), TABLES, write=True, sure=True) as db:
            if not db.execute(f"delete from {table} where id = ?", (row["id"],)).rowcount:  # noqa: S608
                return  # another worker was faster, or it was deleted with its user
            for n, data in enumerate(answers):
                _add_out(db, f"{row['id']}/{n:04}", row["bot"], row["person"], row["chat"], data, row["lock"])

    async def _do(self, table: str, row: dict[str, Any], work: Any) -> None:
        async def beat() -> None:
            while True:
                await asyncio.sleep(_BEAT)
                await asyncio.to_thread(self._set, table, row["id"], _LEASE)

        alive = asyncio.create_task(beat())
        try:
            await work(self.bots[row["bot"]], row)
        except asyncio.CancelledError:
            raise
        except Exception as error:
            text = str(error) if isinstance(error, _Refused | SurefootError) else type(error).__name__
            warnings.warn(f"A message of the bot {row['bot']} is tried again: {text}", stacklevel=2)
            await asyncio.to_thread(self._set, table, row["id"], min(300, 2 ** row["tries"]))
        finally:
            alive.cancel()

    # -- answering ---------------------------------------------------------

    async def _answer(self, one: Bot, row: dict[str, Any]) -> None:
        message = row["data"]
        sender, group = message["from"], message["chat"]["type"] != "private"
        texts = _TEXTS["id" if str(sender.get("language_code", "")).startswith("id") else "en"]
        text = (message.get("text") or message.get("caption") or "").strip()

        async def done(*said: str, files: Iterable[Any] = ()) -> None:
            answers: list[dict[str, Any]] = [{"text": part} for s in said for part in split(s)]
            answers += [{"file": f} for f in files]
            if group and answers:  # so that everybody sees to whom it belongs
                answers[0]["to"] = message["message_id"]
            await asyncio.to_thread(self._done, "inbox", row, answers)

        names = {str(sender["id"]), str(sender.get("username", "")).casefold(), str(message["chat"]["id"])}
        if one.only and not names & one.only:
            await done(*[] if group else [texts["private"].format(sender["id"])])
            return
        if row["tries"] == 1 and self._too_many(one, row["person"]):
            await done(texts["limit"])
            return
        command = text.split("@")[0].split(" ")[0] if text.startswith("/") else ""
        if group:
            text = in_group(message, text, one.me)
        if command == "/start":
            await done(one.hello or texts["hello"])
            return
        kept = _kept(one, row)
        if command == "/new":
            from . import desk

            now = await asyncio.to_thread(desk.state, one.agent, kept.id)
            if not now or now.status == "agent":  # otherwise a colleague would lose it
                await asyncio.to_thread(kept.delete)
                await done(texts["new"])
                return
        try:
            files = await self._files(one, message)
        except SurefootError:
            await done(texts["file"])
            return
        if not text and not files:
            await done(texts["kind"])
            return
        typing = asyncio.create_task(self._type(one, row["chat"]))
        try:
            await self._run(one, row, kept, text, files, texts, done)
        finally:
            typing.cancel()

    async def _run(self, one: Bot, row: dict[str, Any], kept: Any, text: str, files: list[Any], texts: dict[str, str],
                   done: Any) -> None:  # fmt: skip
        from .chats import ChatBusy, Unsure, shown
        from .desk import hold
        from .errors import BadFile, LimitReached
        from .files import unpack
        from .journal import InDoubt, NotKept, Paused
        from .switch import Stopped

        agent, key = one.agent, row["id"]
        later = 0.0
        try:
            if await asyncio.to_thread(hold, agent, kept, text, files, key):
                await done()
                return
            history = await asyncio.to_thread(kept.take, key)
            answer = kept.answer
            if not answer:  # otherwise it was answered already, but the note about it got lost
                extra: dict[str, Any] = {"files": files} if files else {}
                result = await agent.arun(text, user=row["person"], history=history, _chat=kept, _durable=True, **extra)
                answer = shown(result)
            if "error" in answer:
                await done(texts["failed"])
                return
            pictures = [f for f in answer["files"] if unpack(f)]
            await done(answer["text"] or ("" if pictures else texts["failed"]), files=pictures)
        except (ChatBusy, Paused):  # the message before has no answer yet, or another worker goes on with this one
            later = 2.0
        except (InDoubt, NotKept):
            later = 30.0  # somebody has to look: surefoot resume
        except Unsure:
            await done(texts["failed"])
        except (LimitReached, Stopped):
            await asyncio.to_thread(kept.fail, None)
            await done(texts["limit"])
        except BadFile:
            await asyncio.to_thread(kept.fail, None)
            await done(texts["file"])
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
            await asyncio.to_thread(self._set, "inbox", row["id"], later)

    def _too_many(self, one: Bot, person: str) -> bool:
        now, said = time.monotonic(), one.said[person]
        while said and now - said[0] > 60:
            said.popleft()
        said.append(now)
        return len(said) > one.per_minute

    async def _type(self, one: Bot, chat: str) -> None:
        chat, _, topic = chat.partition("/")
        where: dict[str, Any] = {"chat_id": chat} | ({"message_thread_id": int(topic)} if topic else {})
        while True:
            await self._quietly(one, "sendChatAction", action="typing", **where)
            await asyncio.sleep(4.5)

    async def _files(self, one: Bot, message: dict[str, Any]) -> list[Any]:
        import httpx

        from .errors import BadFile
        from .files import File
        from .models.base import _client

        wanted = [message["photo"][-1] | {"file_name": "photo.jpg"}] if message.get("photo") else []
        wanted += [message["document"]] if message.get("document") else []
        found = []
        for f in wanted:
            if (f.get("file_size") or 0) > _LARGEST:
                raise BadFile("too large")
            path = (await self._call(one, "getFile", file_id=f["file_id"]))["file_path"]
            try:
                answer = await _client().get(f"{one.api}/file/bot{one.known()}/{path}", timeout=60)
            except httpx.HTTPError as error:
                raise _Refused(0, f"a file could not be loaded ({type(error).__name__})", 0) from None
            if answer.status_code != 200:
                raise _Refused(answer.status_code, "a file could not be loaded", 0)
            found.append(File(answer.content, f.get("file_name") or path.split("/")[-1]))
        return found

    # -- sending -----------------------------------------------------------

    async def _deliver(self, one: Bot, row: dict[str, Any]) -> None:
        from .files import unpack

        data, (chat, _, topic) = row["data"], row["chat"].partition("/")
        where: dict[str, Any] = {"chat_id": chat} | ({"message_thread_id": int(topic)} if topic else {})
        if data.get("to"):
            where["reply_parameters"] = {"message_id": data["to"], "allow_sending_without_reply": True}
        try:
            if "file" in data:
                file = unpack(data["file"])
                picture = file.type in ("image/png", "image/jpeg", "image/webp") and len(file.data) < 9_000_000
                kind = "photo" if picture else "document"
                sent = {k: json.dumps(v) if isinstance(v, dict) else v for k, v in where.items()}
                await self._call(one, f"send{kind.title()}", 60, {kind: (file.name, file.data, file.type)}, **sent)
            else:
                about: dict[str, Any] = where | {"link_preview_options": {"is_disabled": True}}
                try:
                    await self._call(one, "sendMessage", text=as_html(data["text"]), parse_mode="HTML", **about)
                except _Refused as error:
                    if error.status != 400 or "parse" not in str(error):
                        raise
                    await self._call(one, "sendMessage", text=data["text"], **about)
        except _Refused as error:
            if error.status in (400, 403) or row["tries"] >= _TRIES:  # such as somebody who has blocked the bot
                warnings.warn(f"{one.name} could not send a message in Telegram: {error}", stacklevel=2)
            else:
                wait = max(error.wait, min(600, 2 ** row["tries"]) * random.uniform(0.8, 1.2))  # noqa: S311
                await asyncio.to_thread(self._set, "outbox", row["id"], wait)
                return
        await asyncio.to_thread(self._done, "outbox", row)


def person_of(id: Any) -> str:
    """The user for whom the agent works."""
    return f"telegram-{id}"


def is_for(message: dict[str, Any], me: dict[str, Any]) -> bool:
    """Whether somebody in a group talks to the bot: with its name, a command, or an answer to what it has said."""
    text = message.get("text") or message.get("caption") or ""
    name = f"@{me.get('username', '')}".casefold()
    if text.startswith("/"):
        command = text.split()[0].casefold()
        return "@" not in command or command.endswith(name)
    if (message.get("reply_to_message") or {}).get("from", {}).get("id") == me.get("id"):
        return True
    return bool(re.search(re.escape(name) + r"(?!\w)", text.casefold()))


def in_group(message: dict[str, Any], text: str, me: dict[str, Any]) -> str:
    """What the agent reads: who says it, and what it is about."""
    text = re.sub(rf"@{re.escape(me.get('username', ''))}(?!\w)", "", text, flags=re.I)
    before = message.get("reply_to_message") or {}
    about = before.get("text") or before.get("caption") or ""
    if about and before.get("from", {}).get("id") != me.get("id"):  # what the bot has said itself, it knows
        about = f"[In answer to {_name(before)}: {about[:2000]}]\n"
    else:
        about = ""
    return f"{about}{_name(message)}: {text.strip()}" if text.strip() or about else ""


def _name(message: dict[str, Any]) -> str:
    sender = message.get("from") or {}
    return " ".join(str(sender.get("first_name") or sender.get("username") or "Somebody").split())[:64]


def _kept(one: Bot, row: dict[str, Any]) -> Any:
    from .chats import Kept

    return Kept(one.agent, row["person"], chat_name(row["chat"]), durable=True)


def _fresh() -> contextvars.Context:
    from .engine import alone

    made = contextvars.Context()
    made.run(alone.set, True)
    return made


# -- texts -----------------------------------------------------------------


def split(text: str) -> list[str]:
    """Parts that Telegram takes, cut where a paragraph, a line or a word ends. Code stays code in every part."""
    parts, rest, inside = [], text.strip(), ""
    while rest:
        if len(rest) + len(inside) <= _LONG:
            parts.append(inside + rest)
            break
        cut = next((c for end in ("\n\n", "\n", " ") if (c := rest.rfind(end, _LONG // 2, _LONG)) > 0), _LONG)
        part, rest = inside + rest[:cut].rstrip(), rest[cut:].lstrip("\n") if cut < _LONG else rest[cut:]
        fences = re.findall(r"^```.*$", part, re.M)
        inside = f"{fences[-1]}\n" if len(fences) % 2 else ""
        parts.append(part + ("\n```" if inside else ""))
    return parts


_CODE = re.compile(r"```[^\n]*\n(.*?)(?:\n```|\Z)|`([^`\n]+)`", re.S)


def as_html(text: str) -> str:
    """The few forms that models like to use, as Telegram wants them. Everything else stays as it is."""
    made, end = [], 0
    for found in _CODE.finditer(text):
        made.append(_plain(text[end : found.start()]))
        block = found[1] is not None
        inner = html.escape(found[1] if block else found[2], quote=False)
        made.append(f"<pre>{inner}</pre>" if block else f"<code>{inner}</code>")
        end = found.end()
    return "".join([*made, _plain(text[end:])])


def _plain(text: str) -> str:
    text = html.escape(text, quote=False)
    text = re.sub(r"^#{1,6} +(.+?) *#*$", r"<b>\1</b>", text, flags=re.M)
    text = re.sub(r"^(\s*)[*-] +", r"\1• ", text, flags=re.M)
    text = re.sub(r"\*\*(?=\S)([^*\n<>]+?)(?<=\S)\*\*", r"<b>\1</b>", text)

    def link(found: re.Match[str]) -> str:
        return f'<a href="{found[2].replace(chr(34), "%22")}">{found[1]}</a>'

    return re.sub(r"\[([^\]\n<>]+)\]\((https?://[^\s()<>]+)\)", link, text)
