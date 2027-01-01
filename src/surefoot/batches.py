"""bulk(batch=True): the questions of many runs go to the provider together, and cost half.

Every run works as always, with tools and everything. Only its questions to models wait here until all runs wait. Then
they are sent, and the answers come within a day, mostly much sooner.

What was sent is written down before, without the questions themselves. So a program that ends meanwhile finds the
answers when it is started again, and nothing is paid for twice.
"""

from __future__ import annotations

import asyncio
import contextlib
import hashlib
import json
import random
import time
import warnings
from collections import Counter
from collections.abc import AsyncIterator, Awaitable, Callable
from contextvars import ContextVar
from dataclasses import dataclass, field, replace
from functools import partial
from pathlib import Path
from typing import Any, TypeVar

from .database import exists
from .errors import ModelError, SurefootError
from .guard import guarded
from .models import Model
from .models.base import Reply, Request
from .models.places import Line, Place, State, refused
from .record import new_id
from .settings import settings

TABLES = """
create table if not exists batches (
  label text primary key, space text, place text, handle text, remote text, count integer, made real);
create table if not exists questions (key text primary key, space text, label text, n integer);
create index if not exists questions_label on questions (label);
"""
_CALM = 0.3  # seconds without a new question, if all runs wait
_QUIET = 10.0  # seconds without a new question, if some runs still do something else
_LOOK = (2.0, 60.0)  # seconds between two looks, first and later
_KEEP = 30 * 86_400  # so long the providers keep answers
_TRIES = 6
T = TypeVar("T")
_LOST = 15.0  # seconds until a batch is in the list of the provider

here: ContextVar[Batches | None] = ContextVar("surefoot_batches", default=None)
row: ContextVar[str] = ContextVar("surefoot_row", default="")  # which input a run belongs to


@dataclass
class _Question:
    key: str
    line: dict[str, Any]
    answer: asyncio.Future[Line]


@dataclass
class _Batch:
    label: str
    count: int
    done: asyncio.Task[dict[str, Line] | None] = field(init=False)  # None if it was never sent


async def ask(model: Model, request: Request) -> AsyncIterator[str | Reply]:
    """Like ``model.stream``, also if there are batches at the moment."""
    if model.options:
        request = replace(request, options={**request.options, **model.options})
    if (batches := here.get()) and (place := batches.place(model)):
        asked = batches.ask(model, place, request)
        if batches.loop is not asyncio.get_running_loop():  # inside of a tool that is not async
            yield await asyncio.wrap_future(asyncio.run_coroutine_threadsafe(asked, batches.loop))
        else:
            yield await asked
        return
    async for item in model.stream(request):
        yield item


def _file() -> Path:
    return Path(settings().path) / "batches.db"


class Batches:
    """The questions of one ``bulk()``. ``space`` is the same when it is called again."""

    def __init__(self, space: str) -> None:
        self.space = hashlib.sha256(space.encode()).hexdigest()[:24]
        self.runs = 0  # that are at work
        self.asking = 0  # questions without an answer
        self.places: dict[int, Place | None] = {}
        self.new: dict[str, tuple[Place, list[_Question]]] = {}
        self.sent: dict[str, _Batch] = {}
        self.asked = Counter[str]()
        self.last = 0.0
        self.tasks = set[asyncio.Task[Any]]()
        self.open = 0  # batches at the providers
        self.over = False
        self.show: Callable[[], None] = lambda: None
        self.loop = asyncio.get_running_loop()

    async def __aenter__(self) -> Batches:
        await asyncio.to_thread(self._clean)
        self._start(self._watch())
        return self

    async def __aexit__(self, kind: Any, error: Any, trace: Any) -> None:
        self.over = kind is None
        for task in self.tasks:
            task.cancel()
        await asyncio.gather(*self.tasks, return_exceptions=True)
        if self.over:  # nobody will ask for these answers again
            await self._forget()
        elif self.open:
            warnings.warn(
                f"{self.open} batches go on at the provider. Repeat the same call to get their answers.", stacklevel=2
            )

    def place(self, model: Model) -> Place | None:
        if id(model) not in self.places:
            self.places[id(model)] = model.batches()
        return self.places[id(model)]

    def _start(self, work: Any) -> asyncio.Task[Any]:
        task = asyncio.create_task(work)
        self.tasks.add(task)
        task.add_done_callback(self.tasks.discard)
        return task

    # -- questions ---------------------------------------------------------

    async def ask(self, model: Model, place: Place, request: Request) -> Reply:
        self.asking += 1
        try:
            while True:
                form, body = getattr(model, "_form", ""), place.body(request)
                line = await self._line(place, body)
                if line.body is not None:
                    made = await place.read(line.body, request)
                    made.batch = True
                    return made
                error = refused(line, model.name)
                simpler = getattr(model, "simpler", None)
                if not (simpler and simpler(request, error, form)):
                    raise error
        finally:
            self.asking -= 1

    async def _line(self, place: Place, body: dict[str, Any]) -> Line:
        """The answer to a question that is asked now, or was asked by a program before this one."""
        text = json.dumps([self.space, row.get(), place.id, body], sort_keys=True, default=str)
        key = hashlib.sha256(text.encode("utf-8", "replace")).hexdigest()[:40]
        self.asked[key] += 1  # the same question again is a new one, because the first answer was no good
        key = f"{key}-{self.asked[key]}"
        while found := await asyncio.to_thread(self._known, key):
            label, n = found
            answers = await asyncio.shield(self._batch(place, label).done)
            if answers is not None:
                return answers.get(f"{label}-{n}") or Line(None, "the provider has lost the answer", 0, True)
        question = _Question(key, body, asyncio.get_running_loop().create_future())
        self.new.setdefault(place.id, (place, []))[1].append(question)
        self.last = time.monotonic()
        return await question.answer

    async def _watch(self) -> None:
        """Send what there is when nothing more will come soon."""
        while True:
            await asyncio.sleep(0.05)
            calm = time.monotonic() - self.last
            if self.new and calm > (_CALM if self.asking >= self.runs else _QUIET):
                new, self.new = self.new, {}
                for place, questions in new.values():
                    for part in _parts(place, [q for q in questions if not q.answer.done()]):
                        self._start(self._send(place, part))

    # -- batches -----------------------------------------------------------

    async def _send(self, place: Place, questions: list[_Question]) -> None:
        try:
            await self._send_all(place, questions)
        except asyncio.CancelledError:
            raise
        except Exception as error:
            for q in questions:
                if not q.answer.done():
                    q.answer.set_exception(error)

    async def _send_all(self, place: Place, questions: list[_Question]) -> None:
        for attempt in range(_TRIES * 10):
            label = f"surefoot-{new_id()}"
            batch = _Batch(label, len(questions))
            lines = [_text(place.line(f"{label}-{n}", q.line)) for n, q in enumerate(questions)]
            remote = await self._begin(place, label, questions, lines)
            batch.done = self._start(self._follow(place, label, remote))
            self.sent[label] = batch
            try:
                answers = await asyncio.shield(batch.done)
            except _Full as full:
                del self.sent[label]
                await asyncio.to_thread(self._drop, label)
                if len(questions) > 1 and self.open == 0:  # alone, and still too much
                    half = len(questions) // 2
                    self._start(self._send(place, questions[half:]))
                    questions = questions[:half]
                elif self.open == 0 and attempt >= _TRIES:
                    raise ModelError(f"{place.model.name}: {full}") from None
                await _wait(min(attempt, 5))
                continue
            for n, q in enumerate(questions):
                if not q.answer.done():
                    lost = Line(None, "the provider gave no answer to this question", 0, True)
                    q.answer.set_result((answers or {}).get(f"{label}-{n}") or lost)
            del self.sent[label]  # the answers can be large
            return
        raise ModelError(f"{place.model.name} had no room for a batch for a long time.")

    async def _begin(self, place: Place, label: str, questions: list[_Question], lines: list[str]) -> str:
        """Send it, exactly once. If nobody knows whether it has arrived, look."""
        handle = await _patiently(partial(place.bring, label, lines))
        await asyncio.to_thread(self._write, label, place.id, handle, questions)
        for attempt in range(_TRIES):
            begun = time.time()
            try:
                remote = await place.begin(label, handle, lines)
                break
            except ModelError as error:
                if error.status == 0 or error.status >= 500:  # it may have begun without us knowing
                    await asyncio.sleep(_LOST)
                    if found := await self._find(place, label, handle, len(questions), begun):
                        remote = found
                        break
                if not error.retry or attempt == _TRIES - 1:
                    await asyncio.to_thread(self._drop, label)
                    raise
                await _wait(attempt, error.wait)
        await asyncio.to_thread(self._begun, label, remote)
        return remote

    async def _find(self, place: Place, label: str, handle: str, count: int, since: float) -> str:
        found = await _patiently(partial(place.find, handle, count, since - 300))
        with_others = await asyncio.to_thread(self._remotes)
        found = [f for f in found if f not in with_others]
        for remote in found if not handle else ():  # only its answers say whose it is
            state = await self._until_over(place, remote)
            if any(id.startswith(label) for id in await _patiently(partial(place.answers, remote, state))):
                return remote
        return found[0] if found and handle else ""

    def _batch(self, place: Place, label: str) -> _Batch:
        """One that was sent before."""
        if label not in self.sent:
            batch = _Batch(label, 0)
            batch.done = self._start(self._again(place, label))
            self.sent[label] = batch
        return self.sent[label]

    async def _again(self, place: Place, label: str) -> dict[str, Line] | None:
        handle, remote, count, made = await asyncio.to_thread(self._read, label)
        if not remote:  # the program died just when it was sent
            await asyncio.sleep(max(0.0, made + _LOST - time.time()))
            remote = await self._find(place, label, handle, count, made)
            if not remote:
                await asyncio.to_thread(self._drop, label)
                return None
            await asyncio.to_thread(self._begun, label, remote)
        try:
            return await self._follow(place, label, remote)
        except _Full:
            await asyncio.to_thread(self._drop, label)
            return None

    async def _follow(self, place: Place, label: str, remote: str) -> dict[str, Line]:
        self.open += 1
        self.show()
        try:
            state = await self._until_over(place, remote)
            if state.full:
                raise _Full(state.failed)
            if state.failed:
                await asyncio.to_thread(self._drop, label)
                raise ModelError(f"{place.model.name} has refused the batch: {state.failed}")
            return await _patiently(partial(place.answers, remote, state))
        finally:
            self.open -= 1

    async def _until_over(self, place: Place, remote: str) -> State:
        pause = _LOOK[0]
        while not (state := await _patiently(partial(place.state, remote))).over:
            await asyncio.sleep(pause * random.uniform(0.9, 1.1))  # noqa: S311
            pause = min(_LOOK[1], pause * 1.3)
        return state

    # -- what is written down ----------------------------------------------

    def _known(self, key: str) -> tuple[str, int] | None:
        with guarded(_file(), TABLES) as db:
            found = db.execute("select label, n from questions where key = ?", (key,)).fetchone()
        return (found[0], found[1]) if found else None

    def _write(self, label: str, place: str, handle: str, questions: list[_Question]) -> None:
        with guarded(_file(), TABLES, write=True, sure=True) as db:
            values = (label, self.space, place, handle, "", len(questions), time.time())
            db.execute("insert into batches values (?,?,?,?,?,?,?)", values)
            for n, q in enumerate(questions):
                db.execute("insert or replace into questions values (?,?,?,?)", (q.key, self.space, label, n))

    def _begun(self, label: str, remote: str) -> None:
        with guarded(_file(), TABLES, write=True, sure=True) as db:
            db.execute("update batches set remote = ? where label = ?", (remote, label))

    def _read(self, label: str) -> tuple[str, str, int, float]:
        with guarded(_file(), TABLES) as db:
            query = "select handle, remote, count, made from batches where label = ?"
            found = db.execute(query, (label,)).fetchone()
        if not found:
            raise SurefootError("Another program works on the same file at the moment.")
        return found[0], found[1], found[2], found[3]

    def _remotes(self) -> set[str]:
        with guarded(_file(), TABLES) as db:
            return {r[0] for r in db.execute("select remote from batches")}

    def _drop(self, label: str) -> None:
        with guarded(_file(), TABLES, write=True) as db:
            db.execute("delete from questions where label = ?", (label,))
            db.execute("delete from batches where label = ?", (label,))

    def _clean(self) -> None:
        if not exists(_file()):
            return
        with guarded(_file(), TABLES, write=True) as db:
            old = time.time() - _KEEP
            db.execute("delete from questions where label in (select label from batches where made < ?)", (old,))
            db.execute("delete from batches where made < ?", (old,))

    async def _forget(self) -> None:
        """Everything is saved here now, so nothing has to stay there."""
        places = {p.id: p for p in self.places.values() if p}
        for id, handle, remote in await asyncio.to_thread(self._mine):
            if remote and id in places:
                with contextlib.suppress(ModelError, KeyError, ValueError):  # most goes by itself after a month
                    await places[id].forget(remote, handle)
        await asyncio.to_thread(self._drop_mine)

    def _mine(self) -> list[tuple[str, str, str]]:
        with guarded(_file(), TABLES) as db:
            query = "select place, handle, remote from batches where space = ?"
            return [(r[0], r[1], r[2]) for r in db.execute(query, (self.space,))]

    def _drop_mine(self) -> None:
        with guarded(_file(), TABLES, write=True) as db:
            db.execute("delete from questions where space = ?", (self.space,))
            db.execute("delete from batches where space = ?", (self.space,))


class _Full(Exception):
    """The provider has no room for the batch now."""


def _text(line: dict[str, Any]) -> str:
    return json.dumps(line, ensure_ascii=False).encode("utf-8", "replace").decode()


def _parts(place: Place, questions: list[_Question]) -> list[list[_Question]]:
    parts: list[list[_Question]] = []
    size = 0
    for q in questions:
        length = len(json.dumps(q.line, ensure_ascii=False).encode("utf-8", "replace")) + 200
        if not parts or len(parts[-1]) >= place.most or size + length > place.size:
            parts.append([])
            size = 0
        parts[-1].append(q)
        size += length
    return parts


async def _wait(attempt: int, least: float = 0) -> None:
    await asyncio.sleep(least + min(300.0, 5 * 2.0**attempt) * random.uniform(0.8, 1.2))  # noqa: S311


async def _patiently(what: Callable[[], Awaitable[T]]) -> T:
    """Looking costs nothing, so a network that is away for some hours is no reason to give up."""
    attempt = 0
    while True:
        try:
            return await what()
        except ModelError as error:
            if not error.retry or attempt > 200:
                raise
            await _wait(min(attempt, 5), error.wait)
            attempt += 1
