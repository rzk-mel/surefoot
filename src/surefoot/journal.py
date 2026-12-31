"""Write down every step of a run, so that another program can go on with it after this one has died.

Only unfinished runs are in here. What has happened is written before the next thing begins, and a tool that changes
something is noted before it starts: if there is no end to it later, nobody knows whether it was done.
"""

from __future__ import annotations

import asyncio
import base64
import contextlib
import json
import os
import platform
import secrets
import sqlite3
import threading
import time
import warnings
from collections.abc import Callable, Iterable, Iterator
from contextlib import closing, contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any, TypeVar, get_type_hints

from .database import begin, exists, open_database
from .errors import BadValue, SurefootError
from .files import File
from .guard import forget_old_marks, guarded, secret
from .identity import Person
from .schema import convert, plain
from .settings import settings

if TYPE_CHECKING:
    from .engine import Run

TABLES = """
create table if not exists kept (
  id text primary key, root text, above text, place text, kind text, name text, user text, status text, owner text,
  started real, seen real, lock text, input text, state text, error text);
create index if not exists kept_root on kept (root);
create index if not exists kept_above on kept (above, place);
create table if not exists kept_messages (run text, n integer, data text, primary key (run, n));
create table if not exists kept_calls (run text, place text, status text, at real, data text, primary key (run, place));
"""
BEAT = 2.0  # seconds between two signs of life
_QUIET = 3 * BEAT  # so long without one is enough if the program is known to be gone
_LEASE = 30.0  # and so long if nobody can look, because it ran on another computer
_LIFE = 30 * 86_400  # seconds after which an unfinished run is deleted
T = TypeVar("T")

place: ContextVar[str] = ContextVar("place", default="")  # which call or step the code that runs now belongs to
busy: ContextVar[bool] = ContextVar("busy", default=False)  # own code runs that must not be left in the middle
job: ContextVar[str] = ContextVar("job", default="")  # the place in a save file of bulk() that a run is for
deciding: ContextVar[Any] = ContextVar("deciding", default=None)  # who answers in doubt


class Taken(SurefootError):
    """Another program goes on with this run, or it was deleted."""


class NotKept(SurefootError):
    """The disk or the database does not work. The run must not go on, because nobody could take it up later."""


class Paused(SurefootError):
    """The run was put down by ``pause_all()``. ``resume_all()`` goes on with it."""


class Held(Paused):
    """A job waits for a person. It makes room for others, and goes on when somebody has decided."""

    def __init__(self, text: str, cases: list[list[str]]) -> None:
        super().__init__(text)
        self.cases = cases  # of each request: its id, the path of its store, and how it stood


@dataclass(slots=True)
class Doubt:
    """Something was running when the program died, and nobody knows whether it was done."""

    run: str
    agent: str
    tool: str  # or the step of a flow
    arguments: dict[str, Any]
    at: float
    key: str  # the same as call_id() inside of the tool

    def __str__(self) -> str:
        inside = ", ".join(f"{k}={str(v)[:60]!r}" for k, v in self.arguments.items())
        when = time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(self.at))
        return f"{self.tool}({inside}) was started at {when}, and the program died before it ended"


@dataclass(slots=True)
class Done:
    """An answer to a doubt: it was done, and this is what it returned."""

    result: Any = None


_LOOK = " Look whether it was done, with the key "


def question_in(error: str) -> tuple[str, str]:
    """What is in doubt, and the key of that call, from the text of an InDoubt that was written down."""
    text, _, rest = error.partition(_LOOK)
    return text.partition("InDoubt: ")[2] or text, rest.partition(",")[0]


def only(key: str, answer: Any) -> Any:
    """An answer for one call. If there is another one in doubt, somebody has to look at that, too."""
    return (lambda doubt: answer if doubt.key == key else None) if key else answer


class InDoubt(SurefootError):
    """A person has to say whether something was done. The run waits for that."""

    def __init__(self, doubt: Doubt, why: str = "") -> None:
        because = f" {why.rstrip('.')}." if why else ""
        super().__init__(
            f"{doubt}.{because}{_LOOK}{doubt.key}, and then: "
            f'resume({doubt.run!r}, doubt="done"), or "again" to do it now, or "stop". '
            "A tool that may simply run twice: @tool(repeat=True). One that can look by itself: @tool(was_done=...). "
            "For the step of a flow: step(..., repeat=True)."
        )
        self.doubt = doubt


@dataclass(slots=True)
class Unfinished:
    """A run that has not come to its end."""

    id: str
    name: str
    user: Any
    status: str  # running, paused, doubt, failed or cancelled
    started: float
    seen: float
    error: str = ""

    def __str__(self) -> str:
        when = time.strftime("%Y-%m-%d %H:%M", time.localtime(self.started))
        return f"{self.id}  {when}  {self.name}  {self.status}{f': {self.error}' if self.error else ''}"


def call_id() -> str:
    """Inside of a tool or step: a name for this call that stays the same if it is repeated after a crash.

    Give it to services that know such keys, for example as ``Idempotency-Key``, and nothing is done twice.
    """
    from .engine import current

    run, where = current.get(), place.get()
    if run is None or not where:
        raise SurefootError("call_id() only works inside of a tool or a step of a flow.")
    return f"{run.id}-{where}"


# -- values ----------------------------------------------------------------


def _ready(value: Any) -> Any:
    if isinstance(value, File):
        return {"$file": [value.name, value.type, base64.b64encode(value.data).decode()]}
    if isinstance(value, bytes):
        return {"$bytes": base64.b64encode(value).decode()}
    return plain(value)


def _back(found: dict[str, Any]) -> Any:
    if len(found) == 1 and "$file" in found:
        name, kind, data = found["$file"]
        return File(base64.b64decode(data), name, kind)
    if len(found) == 1 and "$bytes" in found:
        return base64.b64decode(found["$bytes"])
    return found


def dumps(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, default=_ready)


def loads(text: str) -> Any:
    return json.loads(text, object_hook=_back)


def keepable(value: Any, kind: Any, what: str) -> str:
    """The value as text, or an error if it would not come back as it was."""
    text = dumps(value)
    again = revive(text, kind)
    if type(again) is not type(value) or again != value:
        raise SurefootError(
            f"{what} something of the type {type(value).__name__}, which cannot be written down and read again. "
            "A durable run can keep texts, numbers, lists, dicts and files, and dataclasses and pydantic models if "
            "the function names them as what it returns: def step(...) -> Order."
        )
    return text


def revive(text: str, kind: Any) -> Any:
    value = loads(text)
    try:
        return convert(value, kind)
    except (BadValue, TypeError):
        return value


def kind_of(function: Callable[..., Any]) -> Any:
    try:
        return get_type_hints(function).get("return", Any)
    except Exception:  # names that only a type checker can find
        return Any


def _pack_user(user: Any) -> str:
    if user is None or (isinstance(user, str | int) and not isinstance(user, bool)):
        return json.dumps([str(user), user.how] if isinstance(user, Person) else user, ensure_ascii=False)
    raise SurefootError(f"A durable run needs a text or a number as its user, not {type(user).__name__}.")


def _unpack_user(text: str) -> Any:
    found = json.loads(text)
    return Person(*found) if isinstance(found, list) else found


# -- the file --------------------------------------------------------------


def _file() -> Path:
    return Path(settings().path) / "journal.db"


def _open() -> closing[sqlite3.Connection]:
    db = open_database(_file(), TABLES)
    db.execute("pragma synchronous=full")  # also after the power has failed
    db.execute("pragma secure_delete=on")
    return closing(db)


@contextmanager
def _change(root: str) -> Iterator[sqlite3.Connection]:
    """One transaction. With SUREFOOT_SECRET, the whole run is checked and sealed again."""
    if secret():
        with guarded(_file(), TABLES, ("kept", root), write=True, sure=True) as db:
            yield db
        return
    with _open() as db, db:
        begin(db, ("kept", root))
        yield db


_TOKEN = f"{platform.node()}|{os.getpid()}|{secrets.token_hex(6)}"


def _me() -> str:
    """This program. A forked one is another."""
    global _TOKEN
    if _TOKEN.split("|")[1] != str(os.getpid()):
        _TOKEN = f"{platform.node()}|{os.getpid()}|{secrets.token_hex(6)}"
    return _TOKEN


class Journal:
    """What is written down about one run and the runs inside of it."""

    def __init__(self, root: str, key: str = "") -> None:
        self.root, self.owner = root, f"{_me()}|{secrets.token_hex(4)}"
        self.key = key  # opens the texts of runs with a mask
        self.keys = threading.Lock()
        self.lost = False
        self.run: Run | None = None

    @contextmanager
    def change(self) -> Iterator[sqlite3.Connection]:
        """Only the program that owns the run may write, so two of them can never work on it."""
        with _change(self.root) as db:
            row = db.execute("select owner from kept where id = ?", (self.root,)).fetchone()
            if row is None or row[0] != self.owner:
                self.lost = True
                raise Taken(f"The run {self.root} was taken over by another program, or deleted. This one stops.")
            yield db

    def lock(self) -> Any:
        from cryptography.fernet import Fernet

        return Fernet(self.key.encode())

    # -- beginning and end of the outermost run ----------------------------

    def open(self, db: sqlite3.Connection, run: Run) -> None:
        """The row of a new run."""
        lock = self.new_key() if run.masking else ""
        row = (run.id, run.id, run.kept.job if run.kept else "", run.kind, run.name, _pack_user(run.user), self.owner,
               run.started, time.time(), lock)  # fmt: skip
        db.execute("insert into kept values (?,?,'',?,?,?,?,'running',?,?,?,?,'','','')", row)

    def new_key(self) -> str:
        from .vault import seal

        self.key = base64.urlsafe_b64encode(secrets.token_bytes(32)).decode()
        return seal(self.key)

    def close(self, status: str, error: str = "") -> None:
        """Finished runs are deleted. Others stay for ``resume()``."""
        _heart.remove(self)
        with self.change() as db:
            if status:
                db.execute("update kept set status = ?, error = ?, owner = '' where id = ?", (status, error, self.root))
            else:
                _delete(db, self.root)

    def release(self, error: str) -> None:
        """Leave a run that could not even begin again to the next one who tries."""
        _heart.remove(self)
        if not self.lost:
            with contextlib.suppress(Taken), self.change() as db:
                db.execute(
                    "update kept set status = 'failed', error = ?, owner = '' where id = ?", (error[:2000], self.root)
                )

    @staticmethod
    def claim(id: str, name: str, kind: str, sure: bool = False) -> tuple[Journal, dict[str, Any]]:
        """Take over a run whose program is gone. ``sure`` if that is known already."""
        row = _row(id) if sure else _wait_until_gone(id)
        journal = Journal(id)
        with _change(id) as db:
            now = db.execute(_ONE, (id,)).fetchone()
            if now is None or (now[7], now[8], now[10]) != (row["status"], row["owner"], row["seen"]):
                raise Taken(f"Another program has just taken over the run {id}.")
            if (row["name"], row["kind"]) != (name, kind):
                raise SurefootError(f"The run {id} belongs to {row['kind']} {row['name']!r}, and not to {name!r}.")
            db.execute("update kept set owner = ?, seen = ?, error = '', "
                       "status = case status when 'done' then 'done' else 'running' end where id = ?",
                       (journal.owner, time.time(), id))  # fmt: skip
        # As it is now, and not as it was above: the last words of a dead program can still be on their way to a server.
        row = dict(zip(_NAMES, now, strict=True))
        _heart.add(journal)
        if row["lock"]:
            from .vault import unseal

            journal.key = unseal(json.loads(row["lock"]))
        return journal, row


_NAMES = ("id", "root", "above", "place", "kind", "name", "user", "status", "owner", "started", "seen", "lock", "input",
          "state", "error")  # fmt: skip
_EVERY = f"select {', '.join(_NAMES)} from kept"  # noqa: S608  only the names above
_ONE = f"{_EVERY} where id = ?"


def _delete(db: sqlite3.Connection, root: str) -> None:
    for table in ("kept_messages", "kept_calls"):
        db.execute(f"delete from {table} where run in (select id from kept where root = ?)", (root,))  # noqa: S608
    db.execute("delete from kept where root = ?", (root,))


def delete(root: str) -> None:
    """Delete a run with everything in it. A program that works on it stops at its next step."""
    with _change(root) as db:
        _delete(db, root)


def texts(file: str | Path, root: str) -> list[str]:
    """Everything that is written down about a run. What is encrypted stays so."""
    query = """select input || ' ' || state from kept where root = ?
               union all select data from kept_messages where run in (select id from kept where root = ?)
               union all select data from kept_calls where run in (select id from kept where root = ?)"""
    with closing(open_database(Path(file), TABLES)) as db:
        return [r[0] or "" for r in db.execute(query, (root,) * 3)]


def _row(id: str) -> dict[str, Any]:
    if not exists(_file()):
        raise Taken(f"There is no unfinished run {id!r}.")
    with _open() as db:
        rows = db.execute(f"{_EVERY} where root = id and substr(id, 1, ?) = ? limit 2", (len(id), id)).fetchall()
    if not id or len(rows) != 1:
        raise Taken(f"No single unfinished run starts with {id!r}.")
    return dict(zip(_NAMES, rows[0], strict=True))


def _wait_until_gone(id: str) -> dict[str, Any]:
    """The row, when it is sure that no program works on it. Only the signs of life count, not the clocks."""
    row = _row(id)
    began = time.monotonic()
    while row["status"] == "running":
        if row["owner"] in _heart.owners:
            raise Taken(f"This program is working on the run {id} right now.")
        patience, here = _LEASE, False
        host, pid = [*str(row["owner"]).split("|"), "", ""][:2]
        if host == platform.node():
            here = True
            if not _exists(int(pid or 0)) or int(pid or 0) == os.getpid():
                patience = _QUIET
        quiet = max(time.monotonic() - began, time.time() - row["seen"] if here else 0)
        if quiet >= patience:
            return row
        time.sleep(min(0.25, patience - quiet))
        now = _row(id)
        if now["seen"] != row["seen"]:
            raise Taken(f"Another program is working on the run {id} right now.")
        row = now
    return row


def _exists(pid: int) -> bool:
    """Whether there is a program with this number on this computer."""
    if os.name == "nt":  # os.kill() would end it there
        import ctypes

        system = ctypes.windll.kernel32  # type: ignore[attr-defined, unused-ignore]
        handle = system.OpenProcess(0x1000, False, pid)
        if not handle:
            return bool(system.GetLastError() == 5)  # it is there, but belongs to somebody else
        code = ctypes.c_ulong()
        system.GetExitCodeProcess(handle, ctypes.byref(code))
        system.CloseHandle(handle)
        return code.value == 259
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except OSError:
        return True
    return True


class _Heart:
    """One thread that says every two seconds that this program is alive, also while its event loop is busy."""

    def __init__(self) -> None:
        self.journals: dict[str, Journal] = {}
        self.lock = threading.Lock()
        self.pid = 0

    @property
    def owners(self) -> set[str]:
        return set(self.journals) if self.pid == os.getpid() else set()

    def add(self, journal: Journal) -> None:
        with self.lock:
            if self.pid != os.getpid():  # new, or a fork without this thread
                self.pid, self.journals = os.getpid(), {}
                threading.Thread(target=self._beat, args=(self.pid,), name="surefoot-alive", daemon=True).start()
            self.journals[journal.owner] = journal

    def remove(self, journal: Journal) -> None:
        with self.lock:
            self.journals.pop(journal.owner, None)

    def _beat(self, pid: int) -> None:
        while pid == os.getpid():
            time.sleep(BEAT)
            with self.lock:
                owners = list(self.journals)
            if not owners or not exists(_file()):
                continue
            with contextlib.suppress(sqlite3.Error, OSError), _open() as db, db:
                db.executemany("update kept set seen = ? where owner = ?", [(time.time(), o) for o in owners])


_heart = _Heart()


async def pause_all(timeout: float = 30) -> int:
    """Put all durable runs of this program down before it ends, for example for a new version. Returns how many.

    What a tool is doing now may end first. ``resume_all()`` goes on with them. It takes
    ``timeout`` seconds at most.
    """
    runs = [j.run for j in list(_heart.journals.values()) if j.run]
    for run in runs:
        run.pause()
    until = time.monotonic() + timeout
    while any(j.run in runs for j in list(_heart.journals.values())) and time.monotonic() < until:  # noqa: ASYNC110
        await asyncio.sleep(0.02)
    left = [j.run for j in list(_heart.journals.values()) if j.run in runs]
    if left:
        warnings.warn(f"{len(left)} runs did not stop within {timeout:g} seconds.", stacklevel=2)
    return len(runs) - len(left)


def jobs(name: str, kind: str) -> dict[str, str]:
    """The runs that bulk() has begun and not written to its save file, by their place in it."""
    if not exists(_file()):
        return {}
    with _open() as db:
        query = "select place, id from kept where id = root and place != '' and name = ? and kind = ?"
        return dict(db.execute(query, (name, kind)).fetchall())


def unfinished(name: str = "", kind: str = "") -> list[Unfinished]:
    """All runs that wait for somebody to go on with them, oldest first. Also those that are at work right now."""
    if not exists(_file()):
        return []
    with _open() as db:
        # Those of jobs belong to the queue.
        query = """select id, name, user, status, started, seen, error from kept
                   where id = root and status != 'done' and substr(place, 1, 4) != 'job:'
                   and ? in ('', name) and ? in ('', kind) order by id"""
        rows = db.execute(query, (name, kind)).fetchall()
    return [Unfinished(r[0], r[1], _unpack_user(r[2]), *r[3:]) for r in rows]


def holds(run: str) -> bool:
    """Whether a run is written down here, so that somebody will go on with it."""
    if not exists(_file()):
        return False
    with _open() as db:
        query = """select 1 from kept r join kept k on r.id = k.root
                   where k.id = ? and r.status in ('running', 'paused', 'doubt')"""
        return db.execute(query, (run,)).fetchone() is not None


def known(run: str) -> bool:
    """Whether anything is written down about a run, also if it was cancelled or has failed."""
    if not exists(_file()):
        return False
    with _open() as db:
        return db.execute("select 1 from kept where id = ?", (run,)).fetchone() is not None


_cleaned = 0.0


def _clean() -> None:
    """Now and then, delete what nobody has gone on with for a month."""
    global _cleaned
    if time.monotonic() - _cleaned < 3600 and _cleaned:
        return
    _cleaned = time.monotonic()
    limit = time.time() - _LIFE
    with _open() as db:
        old = [
            r[0] for r in db.execute("select id from kept where id = root and started < ? and seen < ?", (limit, limit))
        ]
    for id in old:
        with contextlib.suppress(SurefootError), _change(id) as db:
            _delete(db, id)
    forget_old_marks(_file(), "kept", f"{int(limit * 1000):011x}")


# -- one run ---------------------------------------------------------------


@dataclass(slots=True)
class Kept:
    """What is known about one run, outermost or inside of another one."""

    journal: Journal
    run: Run
    where: str = ""  # the place in the run around it
    job: str = ""  # somebody collects its result later
    exists: bool = False
    locked: bool = False
    input: dict[str, Any] = field(default_factory=dict)
    state: dict[str, Any] = field(default_factory=dict)
    messages: list[Any] = field(default_factory=list)
    calls: dict[str, dict[str, Any]] = field(default_factory=dict)
    status: str = ""
    counts: dict[str, int] = field(default_factory=dict)  # runs that have begun inside of it, by place and question
    later: tuple[dict[str, Any], list[Any]] | None = None  # goes along with the next thing that is written
    _last: list[Any] = field(default_factory=list)
    _turn: asyncio.Lock = field(default_factory=asyncio.Lock)

    def __post_init__(self) -> None:
        if not self.where:
            self.journal.run = self.run

    def _close(self, text: str) -> str:
        return self.journal.lock().encrypt(text.encode()).decode() if self.locked else text

    def _open(self, text: str) -> str:
        """What was not encrypted is always a dict."""
        return self.journal.lock().decrypt(text.encode()).decode() if text and text[0] != "{" else text

    def load(self, row: dict[str, Any]) -> None:
        """Everything about a run that was begun before."""
        # The key of the outermost run may be there only for a run inside of it.
        self.exists, self.status = True, row["status"]
        self.locked = self.locked or bool(row["input"] and row["input"][0] != "{")
        id = row["id"]
        with _open() as db:
            messages = db.execute("select data from kept_messages where run = ? order by n", (id,)).fetchall()
            calls = db.execute("select place, status, at, data from kept_calls where run = ? order by at, place", (id,))
            self.calls = {p: {"at": at, **loads(self._open(d)), "status": s} for p, s, at, d in calls.fetchall()}
        self.input, self.state = (loads(self._open(row[k]) or "{}") for k in ("input", "state"))
        self.messages = [loads(self._open(m[0])) for m in messages]
        self._last = list(self.messages)

    def _put(self, db: sqlite3.Connection, state: dict[str, Any] | None, messages: list[Any] | None,
             calls: Iterable[tuple[str, str, dict[str, Any]]], status: str = "running") -> None:  # fmt: skip
        id, now = self.run.id, time.time()
        if not self.exists and self.where:
            run = self.run
            db.execute("insert into kept values (?,?,?,?,?,?,?,?,'',?,?,?,'','','')", (
                id, self.journal.root, run.above.id if run.above else "", self.where, run.kind, run.name,
                _pack_user(run.user), status, run.started, now, "x" if self.locked else ""))  # fmt: skip
        if not self.exists:
            db.execute("update kept set input = ? where id = ?", (self._close(dumps(self.input)), id))
        if state is not None:
            db.execute("update kept set state = ? where id = ?", (self._close(dumps(state)), id))
        if self.where or status == "done":  # with a result, it is over in the same moment
            db.execute("update kept set status = ? where id = ?", (status, id))
        if messages is not None:
            same = 0
            for a, b in zip(self._last, messages, strict=False):
                if a is not b:
                    break
                same += 1
            if same < len(self._last):
                db.execute("delete from kept_messages where run = ? and n >= ?", (id, same))
            rows = [(id, n, self._close(dumps(m))) for n, m in enumerate(messages[same:], same)]
            db.executemany("insert or replace into kept_messages values (?,?,?)", rows)
        for where, how, data in calls:
            db.execute("insert or replace into kept_calls values (?,?,?,?,?)",
                       (id, where, how, now, self._close(dumps({"at": now, **data}))))  # fmt: skip

    async def save(self, state: dict[str, Any] | None = None, messages: list[Any] | None = None,
                   calls: Iterable[tuple[str, str, dict[str, Any]]] = (), status: str = "running") -> None:  # fmt: skip
        """Write it down before anything else happens."""
        async with self._turn:  # a result must never be there without the question that it belongs to
            if self.later:
                before, talk = self.later
                state, messages = state or before, talk if messages is None else messages
            await self._save(state, None if messages is None else list(messages), list(calls), status)
            self.later = None

    async def flush(self) -> None:
        """Write down what was put aside."""
        if self.later:
            await self.save()

    async def _save(self, state: dict[str, Any] | None, messages: list[Any] | None,
                    calls: list[tuple[str, str, dict[str, Any]]], status: str) -> None:  # fmt: skip

        def write() -> None:
            if not self.exists and not self.where:
                _clean()
                _heart.add(self.journal)
                with _change(self.run.id) as db:
                    self.journal.open(db, self.run)
                    self._put(db, state, messages, calls, status)
                return
            with self.journal.change() as db:
                self._put(db, state, messages, calls, status)

        try:
            await asyncio.to_thread(write)
        except (OSError, sqlite3.Error) as error:
            raise NotKept(f"The run cannot be written down, so it stops here: {error}") from error
        self.exists = True
        if messages is not None:
            self._last = messages
        for where, how, data in calls:
            self.calls[where] = {"status": how, "at": time.time(), **data}

    async def end(self, error: BaseException | None, stopped: bool) -> None:
        """The outermost run is over, or cannot go on now."""
        from .switch import Stopped

        if error and self.exists and not self.journal.lost:
            with contextlib.suppress(SurefootError):
                await self.flush()
        if self.where:
            return
        if not self.exists or self.journal.lost:
            _heart.remove(self.journal)
            return
        status = "failed" if error and not stopped else "done" if self.job else ""
        if isinstance(error, asyncio.CancelledError):
            status = "cancelled"
        elif isinstance(error, Paused | Stopped):
            status = "paused"
        elif isinstance(error, InDoubt):
            status = "doubt"
        try:
            text = f"{type(error).__name__}: {error}"[:2000] if error and status not in ("", "done", "paused") else ""
            await asyncio.shield(asyncio.to_thread(self.journal.close, status, text))
        except (SurefootError, OSError, sqlite3.Error) as wrong:
            warnings.warn(f"The end of the run {self.run.id} could not be written down: {wrong}", stacklevel=2)


async def enter(run: Run, durable: bool, question: str) -> Kept | None:
    """Find out whether this run is written down, and what is known about it from before."""
    above = run.above.kept if run.above else None
    if above and not above.exists:  # something before the first step, such as a guard for the question
        return None
    if run.kept or (not above and not durable and not job.get()):  # it was given by resume(), or nobody wants it
        return run.kept
    if above is None:
        if not run.name:
            raise SurefootError("A durable agent or flow needs a name, so that its runs can be found again: name=...")
        _pack_user(run.user)
        return Kept(Journal(run.id), run, job=job.get(), locked=run.masking is not None)
    # Inside of a durable run: the same question at the same place is the same run.
    here = json.dumps([place.get(), run.kind, run.name, _short(question)])
    above.counts[here] = number = above.counts.get(here, 0) + 1
    where = f"{here}#{number}"
    kept = Kept(above.journal, run, where, locked=run.masking is not None)

    def find() -> None:
        with _open() as db:
            row = db.execute(f"{_EVERY} where above = ? and place = ?", (above.run.id, where)).fetchone()
        if row:
            known = dict(zip(_NAMES, row, strict=True))
            run.id, run.started = known["id"], known["started"]
            kept.load(known)
        elif kept.locked:
            with kept.journal.keys:  # several runs may begin at the same time
                if not kept.journal.key:
                    with kept.journal.change() as db:
                        db.execute("update kept set lock = ? where id = ?", (kept.journal.new_key(), kept.journal.root))

    if above.exists:
        await asyncio.to_thread(find)
    return kept


def _short(question: str) -> str:
    import hashlib

    return hashlib.sha256(question.encode()).hexdigest()[:16]


async def ask_about(doubt: Doubt) -> Any:
    """Who knows whether it was done? "again", "done", "stop" or ``Done(result)``."""
    import inspect

    who = deciding.get()
    answer = who
    if callable(who):
        try:
            answer = who(doubt)
            answer = await answer if inspect.isawaitable(answer) else answer
        except Exception as error:  # it must not look as if the tool had failed, or the model would try again
            raise InDoubt(doubt, f"The function for doubts failed: {type(error).__name__}: {error}") from error
    if answer is None:
        raise InDoubt(doubt)
    if answer not in ("again", "done", "stop") and not isinstance(answer, Done):
        raise InDoubt(doubt, f'The answer must be "again", "done", "stop" or Done(result), not {answer!r}')
    return answer
