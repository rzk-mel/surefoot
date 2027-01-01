"""People take over a conversation: ``agent.handover(people=["budi"])``.

The agent hands over when somebody wants a person or when it cannot help, and people can take a conversation at any
time, at ``/desk`` of `surefoot serve`. Meanwhile the agent is silent. Afterwards it goes on, and knows what was said.
"""

from __future__ import annotations

import asyncio
import hashlib
import inspect
import json
import re
import sqlite3
import time
import warnings
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from . import audit, chats, engine
from .chats import _BUSY, _LEASE, ChatBusy, Kept, _messages, opened
from .database import exists
from .errors import BadValue, SurefootError
from .files import SOUNDS, SPOKEN, UNHEARD, File, compose, open_parts, pack
from .guard import guarded
from .record import new_id
from .tools import Tool, seconds_of

if TYPE_CHECKING:
    from .agent import Agent

HELD: dict[str, Any] = {  # the answer to a message that waits for a person
    "id": "", "text": "", "output": None, "stopped": False, "blocked": False, "files": [], "sources": [],
    "person": True,
}  # fmt: skip
PICTURES = ("image/png", "image/jpeg", "image/webp", "image/gif")
PLAIN = {*PICTURES, *SOUNDS.values()}  # a browser may show or play these
_TOLD = 2000  # letters of a reason
_ORDER = (
    "Hand this conversation over to a colleague, who is a person. Use it if the user asks for a person, is upset, or "
    "needs something that you cannot do or do not know, but not for what you can do yourself."
)


@dataclass
class Handover:
    """Who takes over the conversations of an agent."""

    people: set[str]
    notify: Callable[[dict[str, Any]], Any] | None
    back: float


@dataclass
class Desk:
    """How a conversation stands."""

    id: str
    agent: str
    person: str  # with whom the agent talks
    status: str = "agent"  # who answers: agent, waiting (for anybody of the people), or person
    who: str = ""  # of the people
    reason: str = ""
    changed: float = 0.0
    unread: int = 0  # messages that no person has answered yet


_NAMES = "id, agent, person, status, who, reason, changed, unread"


def handover(agent: Agent, people: Iterable[str], notify: Any, back: float | str) -> Handover:
    """See Agent.handover()."""
    if isinstance(people, str) or not (names := {p.casefold() for p in people}):
        raise SurefootError("people= takes the names of people, as in `surefoot key add NAME`, in a list.")
    if not agent.name:
        raise SurefootError("An agent needs a name for this: Agent(..., name=...).")
    return Handover(names, notify, seconds_of(back, "back"))


class AskPerson(Tool):
    """What the agent gets for handing over."""

    quiet = True

    def __init__(self, agent: Agent) -> None:
        async def ask_a_person(reason: str) -> str:
            """Hand over.

            Args:
                reason: What it is about, in one or two sentences for the colleague.
            """
            run = engine.current.get()
            id = await asyncio.to_thread(_chat_of, run.root) if run else ""
            if not id:
                raise BadValue("there are no colleagues in this conversation. Say that you cannot help with this")
            await awaits(agent, id, reason)
            return (
                "A colleague will go on with this conversation. Tell the user in one sentence that a person will "
                "answer here. Do not promise when."
            )

        super().__init__(ask_a_person, description=_ORDER, effect="read", private=False)  # it changes nothing else


def _chat_of(run: str) -> str:
    if not exists(chats._file()):
        return ""
    with guarded(chats._file(), chats.TABLES) as db:
        found = db.execute("select id from chats where run = ? and called != ''", (run,)).fetchone()
    return str(found[0]) if found else ""


def _look(db: sqlite3.Connection, id: str) -> Desk | None:
    row = db.execute(f"select {_NAMES} from desk where id = ?", (id,)).fetchone()  # noqa: S608
    if row:
        return Desk(*row)
    chat = db.execute("select id, name, person, changed from chats where id = ? and called != ''", (id,)).fetchone()
    return Desk(chat[0], chat[1], chat[2], changed=chat[3]) if chat else None


def _put(db: sqlite3.Connection, d: Desk) -> None:
    d.changed = time.time()
    values = (d.id, d.agent, d.person, d.status, d.who, d.reason, d.changed, d.unread)
    db.execute("insert or replace into desk values (?,?,?,?,?,?,?,?)", values)


def state(agent: Agent, id: str) -> Desk | None:
    """Who answers in this chat. If the people have forgotten it, the agent does again."""
    if not agent.people or not exists(chats._file()):
        return None
    with guarded(chats._file(), chats.TABLES) as db:
        found = _look(db, id)
    if found and found.status != "agent" and time.time() - found.changed > agent.people.back:
        return _change(id, lambda d: d.__dict__.update(status="agent", who="", unread=0))
    return found


def _change(id: str, change: Callable[[Desk], Any]) -> Desk:
    with guarded(chats._file(), chats.TABLES, write=True, locks=[("desk", id)]) as db:
        found = _look(db, id)
        if not found:
            raise SurefootError("There is no such conversation any more.")
        change(found)
        _put(db, found)
    return found


async def awaits(agent: Agent, id: str, reason: str) -> Desk:
    """The conversation waits for a person from now on."""

    new = False

    def change(d: Desk) -> None:
        nonlocal new
        new = d.status == "agent"
        if new:
            d.status, d.who, d.reason, d.unread = "waiting", "", reason.strip()[:_TOLD], 1

    found = await asyncio.to_thread(_change, id, change)
    if new and agent.people and agent.people.notify:
        about = {"id": id, "agent": found.agent, "person": found.person, "reason": found.reason}
        try:
            if inspect.iscoroutinefunction(agent.people.notify):
                await agent.people.notify(about)
            else:
                await asyncio.to_thread(agent.people.notify, about)
        except Exception as error:  # the conversation waits at the desk in any case
            warnings.warn(f"notify= of {agent.name} has failed: {type(error).__name__}: {error}", stacklevel=2)
    return found


def hold(agent: Agent, kept: Kept, text: str, files: Any, key: str) -> bool:
    """Keep a message for the people if one of them has the conversation. False if the agent has to answer."""
    now = state(agent, kept.id)
    if now is None or now.status == "agent":
        return False
    messages = kept.take(key)
    if kept.answer:  # it was sent again
        return bool(kept.answer.get("person"))
    try:
        message = compose(text, open_parts(files, agent.readers, False) if files else [])
        kept.write([*messages, message | {"at": time.time()}], HELD)
    finally:
        kept.let()
    _change(kept.id, lambda d: d.__dict__.update(unread=d.unread + 1))
    return True


# -- what the people do ----------------------------------------------------


def take(id: str, by: str) -> Desk:
    """From now on, this person answers."""
    before = _change(id, lambda d: d.__dict__.update(status="person", who=by, unread=0))
    audit.write("chat taken", by, chat=id)
    return before


def give_back(id: str, by: str) -> Desk:
    """The agent answers again. It says nothing by itself, but waits for the next message."""
    found = _change(id, lambda d: d.__dict__.update(status="agent", who="", reason="", unread=0))
    audit.write("chat given back", by, chat=id)
    return found


def say(id: str, by: str, text: str, key: str = "", files: Iterable[File] = ()) -> bool:
    """A message of a person into the conversation. False if it was there already."""
    from .channels import check_open, pass_on
    from .waiting import _closed

    now, packed = time.time(), [pack(f) for f in files]
    said = hashlib.sha256(f"{id} {key}".encode()).hexdigest()[:24] if key else new_id()
    with guarded(chats._file(), chats.TABLES) as db:
        place = db.execute("select called from chats where id = ?", (id,)).fetchone()
        whose = _look(db, id)
    if place and whose:
        check_open(place[0], whose.agent)
    with guarded(chats._file(), chats.TABLES, ("chats", id), write=True, locks=[("desk", id)]) as db:
        row = db.execute("select messages, lock, owner, seen, run, called from chats where id = ?", (id,)).fetchone()
        if not row:
            raise SurefootError("There is no such conversation any more.")
        if db.execute("select 1 from said where id = ?", (said,)).fetchone():
            return False
        if (row[2] and now - row[3] < _LEASE) or row[4]:  # the agent is still answering, and would write over it
            raise ChatBusy(_BUSY)
        n = db.execute("select coalesce(max(n), 0) + 1 from said where chat = ?", (id,)).fetchone()[0]
        message: dict[str, Any] = {"role": "assistant", "text": text, "person": by, "at": now, "said": n}
        if packed:  # a model gets no files of its own side, but has to know that there were some
            message |= {"shown": packed, "text": "\n".join([text, *map(_note, packed)]).strip()}
        messages = [*_messages(row[1], row[0]), message]
        made = _closed(row[1], json.dumps(messages, ensure_ascii=False))
        db.execute("update chats set messages = ?, changed = ?, key = '', answer = '' where id = ?", (made, now, id))
        db.execute("insert into said values (?,?,?,?,?,?)", (said, id, n, by, _closed(row[1], text), now))
        found = _look(db, id)
        assert found  # noqa: S101
        found.status, found.who, found.unread = "person", by, 0
        _put(db, found)
    pass_on(row[5], found.agent, found.person, text, packed, said)
    return True


def heard(id: str, after: int) -> list[dict[str, Any]]:
    """What people have said since then. The numbers go up."""
    if not exists(chats._file()):
        return []
    with guarded(chats._file(), chats.TABLES) as db:
        query = """select s.n, s.who, s.text, c.lock from said s join chats c on c.id = s.chat
                   where s.chat = ? and s.n > ? order by s.n"""
        rows = db.execute(query, (id, after)).fetchall()
        if not rows:
            return []
        kept = db.execute("select lock, messages from chats where id = ?", (id,)).fetchone()
    made = [{"n": r[0], "role": "assistant", "name": r[1], "text": opened(r[3], r[2])} for r in rows]
    messages = _messages(*kept) if kept else []
    places = {m["said"]: at for at, m in enumerate(messages) if m.get("said") and _files(m)}
    for one in made:
        if one["n"] in places:
            at = places[one["n"]]
            one["saved"] = _saved(at, enumerate(_files(messages[at])))
            one["files"] = [f["name"] for f in one["saved"]]
    return made


def last(id: str) -> int:
    if not exists(chats._file()):
        return 0
    with guarded(chats._file(), chats.TABLES) as db:
        return int(db.execute("select coalesce(max(n), 0) from said where chat = ?", (id,)).fetchone()[0])


def listed(agents: dict[str, Agent], limit: int = 100, only: str = "") -> list[dict[str, Any]]:
    """Conversations that wait or belong to a person first, and then the newest others. Or ``only`` this one."""
    names = [n for n, a in agents.items() if a.people]
    if not names or not exists(chats._file()):
        return []
    marks = ", ".join("?" * len(names))
    with guarded(chats._file(), chats.TABLES) as db:
        query = f"""select {_NAMES} from desk where status != 'agent' and agent in ({marks}) and ? in ('', id)
                    order by changed limit ?"""  # noqa: S608
        open_ = [Desk(*r) for r in db.execute(query, (*names, only, limit))]
        query = f"""select id, name, person, changed from chats where called != '' and name in ({marks})
                    and ? in ('', id) order by changed desc limit ?"""  # noqa: S608
        rest = [Desk(r[0], r[1], r[2], changed=r[3]) for r in db.execute(query, (*names, only, limit))]
        texts = {}
        for d in open_:
            row = db.execute("select lock, messages from chats where id = ?", (d.id,)).fetchone()
            said = [m for m in _messages(*row) if m["role"] == "user" and m.get("text")] if row else []
            texts[d.id] = said[-1]["text"][:200] if said else ""
    now = time.time()
    open_ = [d for d in open_ if d.id in texts and now - d.changed <= _back(agents, d.agent)]
    known = {d.id for d in open_}
    return [d.__dict__ | {"last": texts.get(d.id, "")} for d in [*open_, *(d for d in rest if d.id not in known)]]


def _back(agents: dict[str, Agent], name: str) -> float:
    people = agents[name].people
    return people.back if people else 0


def read(id: str) -> list[dict[str, Any]]:
    """The whole conversation, as people see it."""
    with guarded(chats._file(), chats.TABLES, ("chats", id)) as db:
        row = db.execute("select lock, messages from chats where id = ?", (id,)).fetchone()
    if not row:
        raise SurefootError("There is no such conversation any more.")
    return said_in(_messages(*row), saved=True)


_INSIDE = re.compile(r'<file name="([^"\n]*)">\n.*?\n</file>(?:\n\n|\Z)', re.S)  # what compose() has made of a document


def _files(m: dict[str, Any]) -> list[dict[str, Any]]:
    """All files of a message: for the model, only for people, and sounds to which nobody has listened yet."""
    return [*(m.get("files") or ()), *(m.get("shown") or ()), *(m.get("unheard") or ())]


def _saved(at: int, files: Iterable[tuple[int, dict[str, str]]]) -> list[dict[str, str]]:
    return [{"at": f"{at}/{n}", "name": f["name"], "type": f["type"]} for n, f in files]


def _note(file: dict[str, str]) -> str:
    return f"[file {file['name']}]"


def said_in(messages: list[dict[str, Any]], saved: bool = False) -> list[dict[str, Any]]:
    """What was said, without what happened in between. With ``saved``, also where to find the files."""
    found = []
    for at, m in enumerate(messages):
        files = [(n, f) for n, f in enumerate(_files(m)) if not f.get("part")]
        names = [f.get("name", "") for _, f in files]
        if m["role"] == "user" and str(m.get("text", "")).startswith('<file name="'):
            m, text = dict(m), m["text"]
            while inside := _INSIDE.match(text):
                names.append(inside[1])
                text = text[inside.end() :]
            m["text"] = text
        if m.get("person") and names:
            m = m | {"text": m["text"].removesuffix("\n".join(_note(f) for _, f in files)).rstrip()}
        spoken = m["role"] == "user" and (UNHEARD in (text := m.get("text", "")) or SPOKEN in text)
        if spoken:
            m = m | {"text": text.replace(UNHEARD, "").replace(SPOKEN, "").strip()}
        if m["role"] not in ("user", "assistant") or not (m.get("text") or names):
            continue
        one = {"role": m["role"], "text": m.get("text", "")}
        found.append(one | ({"name": m["person"]} if m.get("person") else {}) | ({"files": names} if names else {}))
        if spoken:
            found[-1]["spoken"] = True
        if saved and files:
            found[-1]["saved"] = _saved(at, files)
    return found


def file_in(messages: list[dict[str, Any]], at: int, n: int) -> dict[str, str] | None:
    """A file that somebody has sent. Never what a tool has returned, because not everybody may see that."""
    if at < len(messages) and messages[at]["role"] in ("user", "assistant"):
        files = _files(messages[at])
        if n < len(files) and not files[n].get("part"):
            return dict(files[n])
    return None


def file_of(id: str, at: int, n: int) -> dict[str, str] | None:
    """The same, for the people."""
    with guarded(chats._file(), chats.TABLES, ("chats", id)) as db:
        row = db.execute("select lock, messages from chats where id = ?", (id,)).fetchone()
    return file_in(_messages(*row), at, n) if row else None
