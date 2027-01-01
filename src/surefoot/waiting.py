"""Work for later: a queue that survives everything, schedules, and the program that does the work.

A job is a run that begins in another program. Every run of a job is written down like one with ``durable=True``, so a
worker that dies loses nothing, and another one goes on in the middle. What was finished is not done again.
"""

from __future__ import annotations

import asyncio
import contextlib
import datetime as dt
import hashlib
import json
import os
import platform
import signal
import sqlite3
import threading
import time
import warnings
from collections.abc import Callable, Iterable
from dataclasses import dataclass, field
from functools import partial
from typing import TYPE_CHECKING, Any

from . import audit, channels, journal, letters
from .errors import NeedsApproval, SurefootError
from .guard import forget_old_marks, guarded
from .journal import (
    Done,
    Held,
    InDoubt,
    Paused,
    Taken,
    _exists,
    _me,
    _pack_user,
    _unpack_user,
    dumps,
    loads,
    only,
    question_in,
    revive,
)
from .loop import check_outside, in_thread, wait_for
from .record import new_id
from .settings import settings
from .switch import Stopped, astopped
from .tools import seconds_of
from .when import When, moment_of

if TYPE_CHECKING:
    from pathlib import Path

    from .agent import Agent, Runnable

TABLES = (
    """
create table if not exists jobs (
  id text primary key, kind text, name text, user text, given text, once text, first integer, due real, made real,
  status text, tries integer, most integer, owner text, seen real, begun real, ended real, result text, error text,
  wish text, lock text);
create index if not exists jobs_next on jobs (status, due);
create index if not exists jobs_once on jobs (name, once);
create table if not exists schedules (id text primary key, last real);
"""
    + letters.TABLES
)
_NAMES = ("id", "kind", "name", "user", "given", "once", "first", "due", "made", "status", "tries", "most", "owner",
          "seen", "begun", "ended", "result", "error", "wish", "lock")  # fmt: skip
_EVERY = f"select {', '.join(_NAMES)} from jobs"  # noqa: S608  only the names above
_OPEN = ("waiting", "running", "approval", "doubt")
BEAT = 2.0  # seconds between two signs of life
_QUIET = 3 * BEAT  # so long without one is enough if the worker is known to be gone
_LEASE = 30.0  # and so long if nobody can look
_AGAIN = (10.0, 60.0, 300.0, 1800.0)  # seconds before the second, third, ... try
_WAITS = "waits:"  # and then the requests for which a job waits
_HELD = 30.0  # seconds before a look whether an emergency stop is over


# -- one job ---------------------------------------------------------------


@dataclass
class Job:
    """Something that is done later, or was done. It shows the state of the moment when it was read: ``refresh()``."""

    id: str
    name: str  # of the agent or flow
    kind: str
    user: Any
    input: Any
    status: str  # waiting, running, approval, done, failed, doubt or cancelled
    due: float
    made: float
    tries: int = 0
    begun: float | None = None
    ended: float | None = None
    output: Any = None
    text: str = ""
    cost: float | None = None
    run: str = ""
    error: str = ""
    files: list[Any] = field(default_factory=list, repr=False)
    key: str = ""

    def __str__(self) -> str:
        given = self.input if isinstance(self.input, str) else dumps(self.input)
        when = time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(self.due))
        more = f"  {self.error}" if self.error else ""
        return f"{self.id}  {self.status:<9}  {when}  {self.name}  {' '.join(given.split())[:60]!r}{more[:300]}"

    @property
    def over(self) -> bool:
        return self.status not in _OPEN

    def refresh(self) -> Job:
        """Read it again."""
        self.__dict__.update(find(self.id).__dict__)
        return self

    def result(self, timeout: float | None = None) -> Any:
        """Wait for the end and return the output. Raises if there is none."""
        check_outside("result", "await job.aresult()")
        return wait_for(self.aresult(timeout))

    async def aresult(self, timeout: float | None = None) -> Any:
        """result() for async code."""
        until = None if timeout is None else time.monotonic() + timeout
        pause = 0.05
        while not (await self.arefresh()).over:
            if self.status == "doubt":
                raise SurefootError(f"The job {self.id} waits for somebody. {self.error}")
            if until is not None and time.monotonic() >= until:
                raise TimeoutError(f"The job {self.id} is still {self.status} after {timeout:g} seconds.")
            await asyncio.sleep(pause)
            pause = min(1.0, pause * 1.5)
        if self.status != "done":
            raise SurefootError(f"The job {self.id} was {self.status}{f': {self.error}' if self.error else '.'}")
        return self.output

    def cancel(self, *, by: str = "") -> bool:
        """Do not do it. One that is at work stops at its next step. False if it was over already."""

        def change(row: dict[str, Any]) -> bool:
            if row["status"] not in _OPEN:
                return False
            if row["status"] == "running":
                row["wish"] = "stop"
            else:
                row |= {"status": "cancelled", "ended": time.time()}
            return True

        done = _update(self.id, change)
        if done:
            audit.write("job cancelled", by, job=self.id)
            if self.refresh().status != "running":
                _drop_run(self.id, self.name, self.kind)
        return done

    def again(self, *, by: str = "") -> bool:
        """Try one again that has failed. It goes on where it has failed. False if it has not."""

        def change(row: dict[str, Any]) -> bool:
            if row["status"] != "failed":
                return False
            row |= {"status": "waiting", "due": time.time(), "most": row["tries"] + 1, "error": "", "ended": None}
            return True

        done = _update(self.id, change)
        if done:
            audit.write("job tried again", by, job=self.id)
        return done

    def decide(self, doubt: str | Done, *, by: str = "") -> bool:
        """Say what to do if a worker has died in the middle of something: "done", "again", "stop" or Done(result).

        It is for the call that ``error`` names. If there is another one, the job waits again after that.
        """
        if doubt not in ("again", "done", "stop") and not isinstance(doubt, Done):
            raise SurefootError(f'It must be "again", "done", "stop" or Done(result), not {doubt!r}.')
        answer = {"done": doubt.result} if isinstance(doubt, Done) else {"say": doubt}

        def change(row: dict[str, Any]) -> bool:
            if row["status"] != "doubt":
                return False
            key = question_in(_opened(row["lock"], row["error"]) if row["error"] else "")[1]
            wish = _closed(row["lock"], dumps(answer | {"key": key}))
            row |= {"status": "waiting", "due": time.time(), "wish": wish, "error": ""}
            return True

        done = _update(self.id, change)
        if done:
            audit.write("job decided", by, job=self.id, said="done" if isinstance(doubt, Done) else doubt)
        return done

    arefresh, acancel = in_thread(refresh), in_thread(cancel)
    aagain, adecide = in_thread(again), in_thread(decide)


def _job(row: dict[str, Any], kind: Any = Any) -> Job:
    given = loads(_opened(row["lock"], row["given"]))
    got = loads(_opened(row["lock"], row["result"])) if row["result"] else {}
    output = revive(dumps(got["output"]), kind) if got and kind is not Any else got.get("output")
    error = _opened(row["lock"], row["error"]) if row["error"] else ""
    return Job(row["id"], row["name"], row["kind"], _unpack_user(row["user"]), given["given"], row["status"],
               row["due"], row["made"], row["tries"], row["begun"], row["ended"], output, got.get("text", ""),
               got.get("cost"), got.get("run", ""), error, got.get("files", []), row["once"])  # fmt: skip


# -- the store -------------------------------------------------------------


def _file() -> Path:
    from pathlib import Path

    return Path(settings().path) / "queue.db"


def _there() -> bool:
    from .database import exists

    return exists(_file())


def _row(db: sqlite3.Connection, id: str) -> dict[str, Any] | None:
    found = db.execute(f"{_EVERY} where id = ?", (id,)).fetchone()
    return dict(zip(_NAMES, found, strict=True)) if found else None


def _put(db: sqlite3.Connection, row: dict[str, Any]) -> None:
    query = f"insert or replace into jobs values ({','.join('?' * len(_NAMES))})"  # noqa: S608
    db.execute(query, tuple(row[n] for n in _NAMES))


def _update(id: str, change: Callable[[dict[str, Any]], bool]) -> bool:
    """Change one job while nobody else can."""
    with guarded(_file(), TABLES, ("jobs", id), write=True, sure=True) as db:
        row = _row(db, id)
        if row is None:
            raise SurefootError(f"There is no job {id!r} any more.")
        before = row["status"]
        if not change(row):
            return False
        _put(db, row)
        letters.write(db, row, before)
        return True


def _closed(lock: str, text: str) -> str:
    return _cipher(lock).encrypt(text.encode()).decode() if lock else text


def _opened(lock: str, text: str) -> str:
    return _cipher(lock).decrypt(text.encode()).decode() if lock else text


def _cipher(lock: str) -> Any:
    """For agents with a mask: what the model must not see does not lie around here either."""
    from cryptography.fernet import Fernet

    from .vault import unseal

    if lock not in _ciphers:
        _ciphers[lock] = Fernet(unseal(json.loads(lock)).encode())
    return _ciphers[lock]


_ciphers: dict[str, Any] = {}
_my_lock: dict[str, str] = {}  # one key for all jobs of this program, because making one takes a moment


def inside(app: Runnable) -> list[Agent]:
    """The agents that do the work, also inside of flows in flows."""
    from .agent import Agent, Runnable

    steps = getattr(app, "steps", None)
    if steps is None:
        return [app] if isinstance(app, Agent) else []
    return [a for s in steps.values() if isinstance(s.work, Runnable) for a in inside(s.work)]


def _new_lock(what: Runnable) -> str:
    masks = [what, *(s.work for s in getattr(what, "steps", {}).values())]
    if not any(getattr(w, "mask", None) for w in masks):
        return ""
    from .vault import PASSWORD, seal

    by = os.environ.get(PASSWORD, "")
    if by not in _my_lock:
        import base64

        _my_lock[by] = seal(base64.urlsafe_b64encode(os.urandom(32)).decode())
    return _my_lock[by]


def find(id: str) -> Job:
    """One job by its id. The beginning is enough."""
    if _there() and id:
        with guarded(_file(), TABLES) as db:
            rows = db.execute("select id from jobs where substr(id, 1, ?) = ? limit 2", (len(id), id)).fetchall()
        if len(rows) == 1:
            with guarded(_file(), TABLES, ("jobs", rows[0][0])) as db:
                if row := _row(db, rows[0][0]):
                    return _job(row, _kinds.get((row["kind"], row["name"]), Any))
    raise SurefootError(f"No single job starts with {id!r}.")


_kinds: dict[tuple[str, str], Any] = {}  # what agents of this program return


def of_user(who: str) -> list[dict[str, Any]]:
    """The rows of all jobs for somebody."""
    if not _there():
        return []
    with guarded(_file(), TABLES) as db:
        rows = [dict(zip(_NAMES, r, strict=True)) for r in db.execute(f"{_EVERY} order by id")]
    return [r for r in rows if str(_unpack_user(r["user"]) or "") == who]


def listed(status: str = "", name: str = "", limit: int = 100) -> list[Job]:
    """The newest jobs first. ``status`` is waiting, running, approval, done, failed, doubt or cancelled."""
    if not _there():
        return []
    with guarded(_file(), TABLES) as db:
        query = f"{_EVERY} where ? in ('', status) and ? in ('', name) order by id desc limit ?"
        rows = db.execute(query, (status, name, limit)).fetchall()
    return [_job(dict(zip(_NAMES, r, strict=True))) for r in rows]


# -- putting something in --------------------------------------------------


def add(what: Runnable, given: Any, *, user: Any = None, delay: float | str | None = None,
        at: dt.datetime | str | None = None, key: str = "", first: int = 0, tries: int = 3, files: Any = None,
        history: Any = None, outside: str = "") -> Job:  # fmt: skip
    """See Runnable.later()."""
    from .agent import Agent

    _check(what)
    if delay is not None and at is not None:
        raise SurefootError("delay= or at=, not both.")
    if isinstance(tries, bool) or not isinstance(tries, int) or tries < 1:
        raise SurefootError("tries must be 1 or more.")
    now = time.time()
    due = now + seconds_of(delay, "delay") if delay else moment_of(at) if at is not None else now
    more: dict[str, Any] = {"outside": outside} if outside else {}
    if isinstance(what, Agent):
        if not isinstance(given, str):
            raise SurefootError(f"An agent takes text, not {type(given).__name__}.")
        if files:
            from .files import open_file

            ready = [files] if isinstance(files, str | bytes) or not isinstance(files, Iterable) else files
            more["files"] = [open_file(f) for f in ready]  # as they are now, and not as they will be then
        if history:
            more["history"] = history
    elif files or history:
        raise SurefootError("files= and history= are for agents. A flow takes them as part of its input.")
    try:
        text = dumps({"given": given, "more": more})
        if json.loads(dumps(given)) != given and not isinstance(what, Agent):
            raise TypeError
    except (TypeError, ValueError):
        raise SurefootError(
            f"The input of a job has to be texts, numbers, lists and dicts, not {type(given).__name__}."
        ) from None
    lock = _new_lock(what)
    row = dict.fromkeys(_NAMES, "") | {
        "id": new_id(), "kind": what._what, "name": what.name, "user": _pack_user(user), "given": _closed(lock, text),
        "once": key, "first": first, "due": due, "made": now, "status": "waiting", "tries": 0, "most": tries,
        "seen": now, "begun": None, "ended": None, "lock": lock,
    }  # fmt: skip
    id = str(row["id"])
    locks = [("once", what._what, what.name, key)] if key else []
    with guarded(_file(), TABLES, ("jobs", id), write=True, sure=True, locks=locks) as db:
        if key:
            query = "select id from jobs where name = ? and once = ? and kind = ? order by id limit 1"
            if old := db.execute(query, (what.name, key, what._what)).fetchone():
                id = old[0]
        if id == row["id"]:
            _put(db, row)
    _wake.set()
    return find(id)


def _check(what: Runnable) -> None:
    """Find out now what could not work later."""
    from .agent import Agent
    from .bulk import _refuse_questions

    if not what.name:
        raise SurefootError("Work for later needs a name, so that the worker can find who does it: name=...")
    for work in [what, *(s.work for s in getattr(what, "steps", {}).values())]:
        if isinstance(work, Agent):
            _refuse_questions(work, "A worker")
    if isinstance(what, Agent):
        _kinds[what._what, what.name] = what.output


_wake = threading.Event()  # a worker in the same program does not have to wait for its next look


# -- schedules -------------------------------------------------------------


@dataclass
class Schedule:
    """Something that an agent or flow does again and again."""

    what: Runnable
    when: When
    given: Any  # or a function that gets the time and returns it
    user: Any
    name: str
    late: float
    overlap: bool
    tries: int

    @property
    def id(self) -> str:
        return f"{self.what._what}:{self.what.name}:{self.name}"

    @property
    def next(self) -> float:
        return self.when.after(time.time()) or 0

    def fire(self, now: float) -> Job | None:
        """Make a job if it is time. Many workers can ask at once, and only one job comes out."""
        with guarded(_file(), TABLES) as db:
            row = db.execute("select last from schedules where id = ?", (self.id,)).fetchone()
        if row and (self.when.after(row[0]) or now + 1) > now:
            return None
        with guarded(_file(), TABLES, write=True, sure=True, locks=[("schedule", self.id)]) as db:
            row = db.execute("select last from schedules where id = ?", (self.id,)).fetchone()
            if row is None:  # new: begin with the next time, and not with one before it existed
                db.execute("insert into schedules values (?,?)", (self.id, now))
                return None
        due = self.when.last(now, row[0])
        if due is None:
            return None
        job = None
        # First the job, then the note. If the worker dies in between, the key keeps the job from coming twice.
        if now - due <= self.late and (self.overlap or not self._busy()):
            given = self.given(dt.datetime.fromtimestamp(due, getattr(self.when, "zone", dt.UTC))) if callable(
                self.given) else self.given  # fmt: skip
            if given is not None:
                job = add(self.what, given, user=self.user, key=f"every:{self.name}:{due:.0f}", tries=self.tries)
        with guarded(_file(), TABLES, write=True, sure=True, locks=[("schedule", self.id)]) as db:
            db.execute("update schedules set last = ? where id = ? and last < ?", (due, self.id, due))
        return job

    def _busy(self) -> bool:
        """Whether the job of the last time is not over yet."""
        with guarded(_file(), TABLES) as db:
            query = """select 1 from jobs where name = ? and kind = ? and status in ('waiting', 'running', 'approval')
                       and substr(once, 1, ?) = ? limit 1"""
            start = f"every:{self.name}:"
            return db.execute(query, (self.what.name, self.what._what, len(start), start)).fetchone() is not None

    def __str__(self) -> str:
        when = dt.datetime.fromtimestamp(self.next, getattr(self.when, "zone", None)).astimezone(
            getattr(self.when, "zone", None))  # fmt: skip
        return f"{when:%Y-%m-%d %H:%M:%S %Z}  {self.when.text:<16}  {self.what.name}  {self.name}"


def schedule(what: Runnable, when: str, given: Any, *, zone: str = "", user: Any = None, name: str = "",
             late: float | str = "1h", overlap: bool = False, tries: int = 3) -> Schedule:  # fmt: skip
    """See Runnable.every()."""
    _check(what)
    made = When(when, zone)
    if not name:
        about = given.__qualname__ if callable(given) else dumps(given)
        name = hashlib.sha256(f"{made.text}|{zone or settings().zone}|{user}|{about}".encode()).hexdigest()[:8]
    if any(s.name == name for s in what.schedules):
        raise SurefootError(f"{what.name} has a schedule {name!r} already. Give each one a name= of its own.")
    return Schedule(what, made, given, user, name, seconds_of(late, "late"), overlap, tries)


# -- the worker ------------------------------------------------------------


class Worker:
    """Does the jobs of some agents and flows."""

    def __init__(self, apps: Iterable[Runnable], parallel: int = 20, look: float = 1.0, once: bool = False,
                 doubt: Any = None, keep: float | str = "7d",
                 tell: Callable[[str], None] | None = None) -> None:  # fmt: skip
        self.apps = {(a._what, a.name): a for a in apps}
        if not self.apps:
            raise SurefootError("A worker needs at least one agent or flow with a name.")
        if parallel < 1:
            raise SurefootError("parallel must be at least 1.")
        for app in self.apps.values():
            _check(app)
        self.parallel, self.look, self.once, self.doubt = parallel, look, once, doubt
        self.keep, self.tell = seconds_of(keep, "keep"), tell
        self.owner = f"{_me()}|{new_id()[-8:]}"
        self.at_work: dict[str, asyncio.Task[None]] = {}
        self.others: dict[str, tuple[Any, float]] = {}  # the last sign of life of other workers, and when it was seen
        self.resumed: dict[str, asyncio.Task[None]] = {}  # durable runs that are no jobs
        self.post = letters.Post(self.apps)
        self.bots = channels.Post(self.apps.values(), self.owner)
        self.stopping = False
        self.done = self.failed = 0
        self.cleaned = self.searched = float("-inf")

    # -- finding work ------------------------------------------------------

    def _where(self) -> tuple[str, list[str]]:
        """Only what this worker knows how to do."""
        names = [v for pair in self.apps for v in pair]
        return "(" + " or ".join(["(kind = ? and name = ?)"] * len(self.apps)) + ")", names

    def _next(self, room: int) -> list[dict[str, Any]]:
        """Take up to so many jobs."""
        mine, names = self._where()
        now = time.time()
        with guarded(_file(), TABLES) as db:
            query = f"select id from jobs where status = 'waiting' and due <= ? and {mine} order by first desc, due, id"  # noqa: S608
            ids = [r[0] for r in db.execute(f"{query} limit ?", (now, *names, room * 2))]
        taken: list[dict[str, Any]] = []

        def take(row: dict[str, Any]) -> bool:
            if row["status"] != "waiting" or row["due"] > now:
                return False  # another worker was faster
            row |= {"status": "running", "owner": self.owner, "seen": time.time(), "tries": row["tries"] + 1,
                    "begun": row["begun"] or time.time()}  # fmt: skip
            taken.append(row)
            return True

        for id in ids:
            if len(taken) == room:
                break
            with contextlib.suppress(SurefootError):  # deleted a moment ago
                self._sure(id, take)
        return taken

    def _sure(self, id: str, change: Callable[[dict[str, Any]], bool]) -> None:
        from .guard import Tampered

        try:
            _update(id, change)
        except Tampered as error:  # it must not stop all others
            warnings.warn(f"The job {id} is left alone: {error}", stacklevel=2)

    def _take_over(self) -> None:
        """Put jobs back whose worker is gone. Only signs of life count, and not the clocks of other computers."""
        mine, names = self._where()
        with guarded(_file(), TABLES) as db:
            query = f"select id, owner, seen from jobs where status = 'running' and owner != ? and {mine}"  # noqa: S608
            rows = db.execute(query, (self.owner, *names)).fetchall()
        now = time.monotonic()
        before, self.others = self.others, {}
        for id, owner, seen in rows:
            sign = (owner, seen)
            since = before[id][1] if id in before and before[id][0] == sign else now
            self.others[id] = sign, since
            host, pid = [*owner.split("|"), "", ""][:2]
            quiet, patience = now - since, _LEASE
            if host == platform.node():
                quiet = max(quiet, time.time() - seen)
                gone = not _exists(int(pid or 0))
                patience = _QUIET if gone or int(pid or 0) == os.getpid() else _LEASE
            if quiet < patience:
                continue

            def free(row: dict[str, Any], sign: Any = sign) -> bool:
                if row["status"] != "running" or (row["owner"], row["seen"]) != sign:
                    return False
                # A try that a crash has ended counts, or a job that kills its worker would do so for ever.
                over = row["tries"] >= row["most"] + 3
                row |= {"status": "failed" if over else "waiting", "owner": "", "due": time.time()}
                if over:
                    text = f"{row['tries']} workers have died while they were at it."
                    row |= {"ended": time.time(), "error": _closed(row["lock"], text)}
                return True

            with contextlib.suppress(SurefootError):
                self._sure(id, free)

    def _decided(self) -> None:
        """Go on with jobs for which a person has decided, or has not in time."""
        from .approvals import standing

        mine, names = self._where()
        with guarded(_file(), TABLES) as db:
            query = f"select id, wish from jobs where status = 'approval' and {mine} order by id"  # noqa: S608
            rows = db.execute(query, names).fetchall()

        def go(row: dict[str, Any]) -> bool:
            if row["status"] != "approval":
                return False
            row |= {"status": "waiting", "due": time.time(), "wish": "", "error": ""}
            return True

        open_ = dict[str, dict[str, str]]()  # by store, because all jobs together need only one look
        for id, wish in rows:
            cases = json.loads(wish[len(_WAITS) :])
            for path in {c[1] for c in cases} - open_.keys():
                open_[path] = standing(path)
            if any(open_[path].get(case) != stood for case, path, stood in cases):
                with contextlib.suppress(SurefootError):
                    self._sure(id, go)

    # -- doing it ----------------------------------------------------------

    async def _do(self, row: dict[str, Any]) -> None:
        app, label = self.apps[row["kind"], row["name"]], f"job:{row['id']}"
        end: dict[str, Any]
        try:
            end = await self._run(app, label, row)
        except Held as error:
            end = {
                "status": "approval",
                "tries": row["tries"] - 1,
                "error": str(error),
                "wish": _WAITS + dumps(error.cases),
            }
        except Paused:
            end = {"status": "waiting", "tries": row["tries"] - 1, "due": time.time()}
        except Stopped as error:
            end = {"status": "waiting", "tries": row["tries"] - 1, "due": time.time() + _HELD, "error": str(error)}
        except InDoubt as error:
            end = {"status": "doubt", "error": str(error), "tries": row["tries"] - 1}
        except Taken:
            return  # another worker has it now
        except asyncio.CancelledError:
            end = {"status": "waiting", "tries": row["tries"] - 1, "due": time.time()}
            await asyncio.shield(asyncio.to_thread(self._finish, row, end))
            raise
        except Exception as error:
            text = f"{type(error).__name__}: {error}"[:2000]
            if row["tries"] < row["most"] and not isinstance(error, NeedsApproval):  # nobody will be there later either
                wait = _AGAIN[min(row["tries"], len(_AGAIN)) - 1]
                end = {"status": "waiting", "due": time.time() + wait, "error": text}
            else:
                end = {"status": "failed", "ended": time.time(), "error": text}
        await asyncio.to_thread(self._finish, row, end)

    async def _run(self, app: Runnable, label: str, row: dict[str, Any]) -> dict[str, Any]:
        given = await asyncio.to_thread(lambda: loads(_opened(row["lock"], row["given"])))
        begun = (await asyncio.to_thread(journal.jobs, app.name, app._what)).get(label)
        if begun:
            made = await app._go_on(begun, self._answer(row), sure=True)
        else:
            journal.job.set(label)  # this is a task of its own
            made = await app.arun(given["given"], user=_unpack_user(row["user"]), **given["more"])
        result = {"output": made.output, "text": made.text, "cost": made.cost, "run": made.id, "files": made.files}
        end = {"status": "done", "result": dumps(result), "ended": time.time(), "error": "", "run": made.id}
        if made.stopped:  # half a result is not what was wanted
            end |= {"status": "cancelled", "error": await astopped(app.name) or "It was stopped."}
        return end

    def _answer(self, row: dict[str, Any]) -> Any:
        """What somebody has said about a doubt, or who can say it."""
        if not row["wish"] or row["wish"] == "stop" or row["wish"].startswith(_WAITS):
            return self.doubt
        answer = loads(_opened(row["lock"], row["wish"]))
        if not isinstance(answer, dict):  # from before there were keys
            return answer
        said = only(answer.get("key", ""), Done(answer["done"]) if "done" in answer else answer["say"])
        if not callable(said) or not self.doubt:
            return said
        return lambda doubt: said(doubt) or (self.doubt(doubt) if callable(self.doubt) else self.doubt)

    def _finish(self, row: dict[str, Any], end: dict[str, Any]) -> None:
        run, kept = end.pop("run", ""), False

        def change(now: dict[str, Any]) -> bool:
            nonlocal kept
            if now["status"] != "running" or now["owner"] != self.owner:
                return False  # taken over, or deleted: whoever has it now says how it ends
            if now["wish"] == "stop" and end["status"] in ("waiting", "approval", "failed", "doubt"):
                end.update(status="cancelled", ended=time.time(), wish="")
            closed = {n: _closed(now["lock"], end[n]) for n in ("result", "error") if end.get(n)}
            now |= {"owner": "", "wish": "", **end, **closed}
            kept = True
            return True

        try:
            _update(row["id"], change)
        except SurefootError:  # it was deleted, for example with its user
            kept = True
            end["status"] = "cancelled"
        if kept and end["status"] in ("done", "cancelled"):
            if run:
                journal.delete(run)  # only now is nobody interested in it
            else:
                _drop_run(row["id"], row["name"], row["kind"])
        if kept and self.tell:
            self.tell(f"{row['id']}  {end['status']:<9}  {row['name']}  {end.get('error', '')[:200]}".rstrip())
        self.done += end["status"] == "done"
        self.failed += end["status"] in ("failed", "doubt")

    # -- the loop ----------------------------------------------------------

    def _beat(self) -> None:
        """In a thread, so that it also goes on while a tool holds up the loop."""
        while not self.over.wait(BEAT):
            ids = list(self.at_work)
            if not ids:
                continue
            try:
                with guarded(_file(), TABLES, write=True) as db:
                    for id in ids:
                        db.execute("update jobs set seen = ? where id = ? and owner = ?", (time.time(), id, self.owner))
                with guarded(_file(), TABLES) as db:
                    query = "select id from jobs where owner = ? and status = 'running' and wish = 'stop'"
                    stop = {r[0] for r in db.execute(query, (self.owner,))}
            except (SurefootError, OSError, sqlite3.Error):
                continue  # the next one may work
            for run in _runs_of(f"job:{id}" for id in stop):
                run.stop()

    async def go(self) -> tuple[int, int]:
        """Until somebody stops it. With ``once``, until nothing is left that can be done now."""
        self.over = threading.Event()
        beat = threading.Thread(target=self._beat, name="surefoot-worker", daemon=True)
        beat.start()
        try:
            while not self.stopping:
                _wake.clear()
                found = await self._round()
                try:
                    found |= await self.post.round()
                    found |= await self.bots.round()
                except (OSError, sqlite3.Error) as error:
                    warnings.warn(f"The queue cannot be read now: {error}", stacklevel=2)
                if (
                    self.once
                    and not found
                    and not self.at_work
                    and not self.resumed
                    and not self.post.going
                    and not self.bots.going
                ):
                    break
                await self._pause()
        finally:
            self.stopping = True
            await asyncio.shield(self._put_down())
            await asyncio.shield(self.post.close())
            await asyncio.shield(self.bots.close())
            self.over.set()
        return self.done, self.failed

    async def _round(self) -> bool:
        """Look once for everything there is to do."""
        now = time.time()
        for app in self.apps.values():
            for one in app.schedules:
                try:
                    await asyncio.to_thread(one.fire, now)
                except Exception as error:  # one wrong function must not stop the others
                    warnings.warn(f"The schedule {one.name} of {app.name} failed: {error}", stacklevel=2)
        await self._others()
        if not await asyncio.to_thread(_there):
            return False
        try:
            await asyncio.to_thread(self._take_over)
            await asyncio.to_thread(self._decided)
            room = self.parallel - len(self.at_work)
            rows = await asyncio.to_thread(self._next, room) if room > 0 else []
        except (OSError, sqlite3.Error) as error:
            warnings.warn(f"The queue cannot be read now: {error}", stacklevel=2)
            return False
        for row in rows:
            task = asyncio.create_task(self._do(row), context=_fresh())
            self.at_work[row["id"]] = task
            task.add_done_callback(partial(self._ended, row["id"]))
        if time.monotonic() - self.cleaned > 3600:
            self.cleaned = time.monotonic()
            await asyncio.to_thread(clean, self.keep)
        return bool(rows)

    def _ended(self, id: str, task: asyncio.Task[None]) -> None:
        self.at_work.pop(id, None)
        _wake.set()
        if not task.cancelled() and (error := task.exception()):  # it stays there, and is taken up later
            warnings.warn(f"The end of the job {id} could not be written down: {error}", stacklevel=2)

    async def _others(self) -> None:
        """Runs of durable=True whose program has died."""
        if time.monotonic() - self.searched < _LEASE / 2:
            return
        self.searched = time.monotonic()
        for app in self.apps.values():
            for run in await app.ainterrupted():
                if run.status in ("running", "paused") and run.id not in self.resumed:
                    task = asyncio.create_task(self._go_on(app, run.id), context=_fresh())
                    self.resumed[run.id] = task
                    task.add_done_callback(partial(self._gone_on, run.id))

    async def _go_on(self, app: Runnable, id: str) -> None:
        with contextlib.suppress(Exception):  # its error is written down with it
            await app.aresume(id, doubt=self.doubt)

    def _gone_on(self, id: str, _: Any) -> None:
        self.resumed.pop(id, None)

    async def _pause(self) -> None:
        until = time.monotonic() + self.look
        while time.monotonic() < until and not self.bots.fresh and not _wake.is_set() and not self.stopping:  # noqa: ASYNC110
            await asyncio.sleep(0.02)

    async def _put_down(self, timeout: float = 25) -> None:
        """What a tool does now may end. The rest goes on in another worker."""
        until = time.monotonic() + timeout
        while (self.at_work or self.resumed) and time.monotonic() < until:
            for run in _runs_of([f"job:{id}" for id in self.at_work], set(self.resumed)):
                run.pause()
            await asyncio.sleep(0.05)
        left = [*self.at_work.values(), *self.resumed.values()]
        for task in left:
            task.cancel()
        if left:
            await asyncio.wait(left, timeout=5)


def _fresh() -> Any:
    """Every job begins without anything around it, also if the worker was started inside of a run."""
    import contextvars

    from .engine import alone, in_job

    made = contextvars.Context()
    made.run(in_job.set, True)
    made.run(alone.set, True)  # also nobody who answers questions of an MCP server
    return made


def _runs_of(labels: Iterable[str], ids: Iterable[str] = ()) -> list[Any]:
    wanted, known = set(labels), set(ids)
    return [j.run for j in list(journal._heart.journals.values())
            if j.run and j.run.kept and (j.run.kept.job in wanted or j.root in known)]  # fmt: skip


def _drop_run(id: str, name: str, kind: str) -> None:
    if run := journal.jobs(name, kind).get(f"job:{id}"):
        journal.delete(run)


def clean(keep: float) -> int:
    """Delete jobs that have been over for so many seconds. Returns how many."""
    limit, count = time.time() - keep, 0
    with guarded(_file(), TABLES) as db:
        query = "select id, name, kind from jobs where status in ('done', 'failed', 'cancelled') and ended < ?"
        old = db.execute(query, (limit,)).fetchall()
    for id, name, kind in old:
        delete(id, name, kind)
        count += 1
    # The versions of ids that are older than every job that is left.
    with guarded(_file(), TABLES) as db:
        oldest = db.execute("select min(id) from jobs").fetchone()[0] or f"{int(limit * 1000):011x}"
    before = min(str(oldest)[:11], f"{int(limit * 1000):011x}")
    forget_old_marks(_file(), "jobs", before)
    return count


def delete(id: str, name: str, kind: str) -> None:
    """Take a job away with everything about it."""
    _drop_run(id, name, kind)
    with guarded(_file(), TABLES, ("jobs", id), write=True, wipe=True) as db:
        db.execute("delete from jobs where id = ?", (id,))
        db.execute("delete from letters where job = ?", (id,))


async def awork(*apps: Runnable, parallel: int = 20, look: float = 1.0, once: bool = False, doubt: Any = None,
                keep: float | str = "7d") -> tuple[int, int]:  # fmt: skip
    """Do the jobs and schedules of these agents and flows, and go on with what others have left unfinished.

    It runs until it is cancelled. Then tools that are at work may finish, and the rest goes on in another worker.
    You can start as many as you like, on as many servers as you like.

    Args:
        parallel: How many jobs at the same time. One that waits for an approval makes room for others.
        look: Seconds between two looks into the queue.
        once: End when nothing is left that can be done now. For services with a clock of their own.
        doubt: What to do if a worker has died in the middle of something, as for ``resume()``. Without it, such a job
            waits for somebody: ``surefoot jobs``.
        keep: How long jobs that are over can be looked at.

    Returns how many were done, and how many have failed or need somebody.
    """
    return await Worker(apps, parallel, look, once, doubt, keep).go()


def work(*apps: Runnable, **options: Any) -> tuple[int, int]:
    """awork() for a program that does nothing else. Ctrl+C and the end of the server stop it in good order."""
    check_outside("work", "await awork(...)")
    main = threading.current_thread() is threading.main_thread()

    async def go() -> tuple[int, int]:
        worker = Worker(apps, **options)
        loop, before = asyncio.get_running_loop(), {}

        def stop(*_: Any) -> None:
            if worker.stopping:
                raise KeyboardInterrupt  # the second time, at once
            worker.stopping = True

        if main:
            for name in ("SIGINT", "SIGTERM"):
                number = getattr(signal, name)
                before[number] = signal.signal(number, lambda *_: loop.call_soon_threadsafe(stop))
        try:
            return await worker.go()
        finally:
            for number, old in before.items():
                signal.signal(number, old)

    return asyncio.run(go())


find_job, afind_job = find, in_thread(find)
