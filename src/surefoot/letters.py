"""Tell other programs how jobs end: ``agent.tell("https://shop.example/agents", secret="SHOP_SECRET")``.

What is to be told is written down together with the end of the job, so it cannot get lost between the two. It is sent
again until the other side has it, for three days, and has the same id each time.
"""

from __future__ import annotations

import asyncio
import datetime as dt
import hashlib
import json
import os
import random
import sqlite3
import time
import warnings
from collections.abc import Iterable
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any
from urllib.parse import urlsplit

from .errors import SurefootError
from .record import new_id
from .schema import plain
from .webhooks import key_of, sign

if TYPE_CHECKING:
    from .agent import Runnable
    from .waiting import Job

TABLES = """
create table if not exists letters (
  id text primary key, job text, kind text, name text, type text, target text, due real, tries integer, made real);
create index if not exists letters_next on letters (target, due);
"""
TYPES = ("done", "failed", "cancelled", "approval", "doubt")
_AGAIN = (5, 60, 300, 1800, 7200, 18_000, 36_000, 50_000, 72_000, 86_400)  # seconds until the next try
_LEASE = 60.0  # seconds that one try has before another worker does it
_TIME = 20.0  # and that the other side has for its answer
_MOST = 200_000  # letters of an output; more has to be fetched
_LOCAL = ("127.0.0.1", "localhost", "::1")


@dataclass
class Target:
    """Somebody who wants to know."""

    address: str
    secret: str  # the name of an environment variable
    when: tuple[str, ...]
    result: bool

    @property
    def id(self) -> str:
        """In the store instead of the address, so that nobody can send results elsewhere by changing it."""
        return hashlib.sha256(self.address.encode()).hexdigest()[:20]

    def known(self) -> str:
        value = os.environ.get(self.secret, "").strip()
        if len(key_of(value)) < 16:
            raise SurefootError(
                f"{self.secret} is not set or too short. It is the secret with which {self.address} can check who "
                f"tells it something. `surefoot secret --webhook` makes one."
            )
        return value


def target(address: str, secret: str, when: Iterable[str], result: bool) -> Target:
    """See Runnable.tell()."""
    parts = urlsplit(address)
    if parts.scheme != "https" and not (parts.scheme == "http" and parts.hostname in _LOCAL):
        raise SurefootError(f"The address has to begin with https://, not {address!r}.")
    if not secret.isidentifier():
        raise SurefootError("secret= is the name of an environment variable, and not the secret itself.")
    wanted = (when,) if isinstance(when, str) else tuple(when)
    if not wanted or set(wanted) - set(TYPES):
        raise SurefootError(f"when= takes some of {', '.join(TYPES)}, not {wanted}.")
    return Target(address, secret, wanted, result)


_nobody = set[tuple[str, str]]()  # agents and flows of this program for which nobody wants to know anything


def write(db: sqlite3.Connection, row: dict[str, Any], before: str) -> None:
    """Called whenever a job has changed. Whoever changes it may not know who wants to hear of it, but workers do."""
    if row["status"] != before and row["status"] in TYPES and (row["kind"], row["name"]) not in _nobody:
        now = time.time()
        values = (new_id(), row["id"], row["kind"], row["name"], row["status"], "", now, 0, now)
        db.execute("insert into letters values (?,?,?,?,?,?,?,?,?)", values)


class Post:
    """The part of a worker that sends letters."""

    def __init__(self, apps: dict[tuple[str, str], Runnable]) -> None:
        self.apps = {k: a for k, a in apps.items() if a.targets}
        _nobody.difference_update(self.apps)
        _nobody.update(apps.keys() - self.apps.keys())
        self.going = set[asyncio.Task[None]]()
        for app in self.apps.values():
            for one in app.targets:
                one.known()

    async def round(self) -> bool:
        """Send what is due. True if there was something."""
        from .waiting import _there

        if not self.apps or not await asyncio.to_thread(_there):
            return False
        rows, new = await asyncio.to_thread(self._take)
        for row in rows:
            task = asyncio.create_task(self._send(*row))
            self.going.add(task)
            task.add_done_callback(self.going.discard)
        return bool(rows) or new

    async def close(self) -> None:
        if self.going:
            await asyncio.wait(self.going, timeout=_TIME)
        for task in self.going:
            task.cancel()

    def _take(self) -> tuple[list[tuple[str, str, str, float, int, Target]], bool]:
        from . import waiting
        from .guard import guarded

        room, now, taken, fresh = 20 - len(self.going), time.time(), [], False
        if room <= 0:
            return [], False
        mine = " or ".join(["(kind = ? and name = ?)"] * len(self.apps))
        names = [v for pair in self.apps for v in pair]
        query = f"select id, job, kind, name, type, target, tries, made from letters where due <= ? and ({mine}) order by due limit ?"  # noqa: S608, E501
        with guarded(waiting._file(), waiting.TABLES) as db:
            if not db.execute(query, (now, *names, 1)).fetchall():
                return [], False
        with guarded(waiting._file(), waiting.TABLES, write=True, locks=[("letters",)]) as db:
            for id, job, kind, name, type, wanted, tries, made in db.execute(query, (now, *names, room)).fetchall():
                targets = {t.id: t for t in self.apps[kind, name].targets if type in t.when}
                if not wanted:  # new: one letter for each that wants to know it
                    fresh = True
                    db.execute("delete from letters where id = ?", (id,))
                    for one in targets:
                        new = (f"{id}-{one[:6]}", job, kind, name, type, one, now, 0, made)
                        db.execute("insert into letters values (?,?,?,?,?,?,?,?,?)", new)
                elif wanted not in targets:  # it is not in the program any more
                    db.execute("delete from letters where id = ?", (id,))
                else:
                    db.execute("update letters set due = ?, tries = ? where id = ?", (now + _LEASE, tries + 1, id))
                    taken.append((id, job, type, made, tries + 1, targets[wanted]))
        return taken, fresh

    async def _send(self, id: str, job_id: str, type: str, made: float, tries: int, to: Target) -> None:
        import httpx

        from .models.base import _client
        from .waiting import afind_job

        try:
            job = await afind_job(job_id)
        except SurefootError:  # deleted meanwhile, for example with its user
            await asyncio.to_thread(self._over, id)
            return
        if type in ("approval", "doubt") and job.status != type:  # decided meanwhile
            await asyncio.to_thread(self._over, id)
            return
        body = json.dumps(_content(job, type, made, to.result), ensure_ascii=False, default=plain)
        raw = body.encode("utf-8", "replace")
        stamp = str(int(time.time()))
        headers = {"Content-Type": "application/json", "User-Agent": "surefoot", "webhook-id": id,
                   "webhook-timestamp": stamp, "webhook-signature": sign(to.known(), id, stamp, raw)}  # fmt: skip
        wait, why = 0.0, ""
        try:
            async with _client().stream("POST", to.address, content=raw, headers=headers, timeout=_TIME) as answer:
                if answer.is_success:
                    await asyncio.to_thread(self._over, id)
                    return
                why = f"it answered {answer.status_code}"
                if answer.is_redirect:
                    why += ", which is another address. Use that one"
                if answer.status_code == 410:
                    tries = len(_AGAIN) + 1
                given = answer.headers.get("retry-after", "")
                wait = min(float(given), 86_400) if given.isascii() and given.isdigit() else 0
        except (httpx.HTTPError, httpx.InvalidURL) as error:
            why = f"it cannot be reached ({type_name(error)})"
        if tries > len(_AGAIN):
            warnings.warn(f"{to.address} was not told that the job {job_id} is {type}: {why}.", stacklevel=2)
            await asyncio.to_thread(self._over, id)
            return
        due = time.time() + max(wait, _AGAIN[tries - 1] * random.uniform(0.8, 1.2))  # noqa: S311
        await asyncio.to_thread(self._later, id, due)

    def _over(self, id: str) -> None:
        self._change("delete from letters where id = ?", (id,))

    def _later(self, id: str, due: float) -> None:
        self._change("update letters set due = ? where id = ?", (due, id))

    def _change(self, query: str, values: tuple[Any, ...]) -> None:
        from . import waiting
        from .guard import guarded

        with guarded(waiting._file(), waiting.TABLES, write=True) as db:
            db.execute(query, values)


def type_name(error: Exception) -> str:
    return type(error).__name__


def _content(job: Job, type: str, made: float, result: bool) -> dict[str, Any]:
    data: dict[str, Any] = {"id": job.id, "agent": job.name, "status": type, "key": job.key,
                            "user": None if job.user is None else str(job.user), "created": job.made,
                            "ended": job.ended}  # fmt: skip
    if type == "done" and result:
        output = json.dumps(job.output, ensure_ascii=False, default=plain)
        if len(output) + len(job.text) <= _MOST:
            data |= {"text": job.text, "output": job.output}
        else:
            data["too_long"] = True
    if type in ("failed", "doubt") and result:
        data["error"] = job.error
    stamp = dt.datetime.fromtimestamp(made, dt.UTC).isoformat().replace("+00:00", "Z")
    return {"type": f"job.{type}", "timestamp": stamp, "data": data}
