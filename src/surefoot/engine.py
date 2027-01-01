"""The loop that runs an agent: ask the model, run its tools, repeat."""

from __future__ import annotations

import asyncio
import contextvars
import dataclasses
import inspect
import json
import random
import sqlite3
import sys
import threading
import time
import traceback
from collections import deque
from collections.abc import AsyncIterator, Awaitable, Callable, Iterable
from contextlib import asynccontextmanager
from dataclasses import dataclass, field, replace
from typing import TYPE_CHECKING, Any

from . import seeing
from .actions import Action, list_actions, undo_run, write_down
from .auto import hand_over_tool
from .context import Gauge, shrink, size
from .database import at_work
from .earned import Earned
from .errors import BadValue, LimitReached, ModelError, NeedsApproval, SurefootError
from .files import PDF, File, Handed, Part, compose, handed, light, open_parts, pack, smaller, unpack
from .guard import Tampered
from .guards import Blocked, Guard
from .journal import Done, Doubt, InDoubt, Kept, NotKept, Paused, Taken, ask_about, busy, dumps, enter, place, revive
from .limits import Limits
from .loop import check_outside, submit
from .mask import RULE, Masking, Restorer
from .models import Message, Model, Reply, Request, Usage, bill
from .origins import ORDER, Origins, Outside
from .record import Recorder, new_id, recorder, run_row
from .schema import convert, schema_of, to_text
from .settings import settings
from .sources import RULES, NoSources, Source, SourceList, clean, judge, packed
from .switch import LOOK, Stopped, astopped
from .tools import Tool, offer

if TYPE_CHECKING:
    from .agent import Agent

RETRIES = 5  # about 15 seconds in total; fewer when there is another model to try
SPARE = " Try again later, or name a second model to fall back to: model=['first', 'second']."
PATIENCE = 65  # the longest wait that a provider may ask for; limits per minute need up to 60 seconds
LONGEST_ANSWER, SHORTEST_ANSWER = 32_000, 200  # tokens that are reckoned with if costs are limited
WAIT_FOR_MONEY = 30  # seconds for other runs to give back what they have set aside
BACKOFF = 0.5  # seconds before the first retry, doubled every time
RESULT_LIMIT = 60_000  # characters of one tool result
# Set around runs behind an address, where nobody sits at a terminal, whatever the rest of the program does.
alone: contextvars.ContextVar[bool] = contextvars.ContextVar("surefoot_alone", default=False)
in_job: contextvars.ContextVar[bool] = contextvars.ContextVar("surefoot_in_job", default=False)
_NOBODY = "Nobody can be asked here. The owner has to allow this tool with approve= or ask=False."
current: contextvars.ContextVar[Run | None] = contextvars.ContextVar("surefoot_run", default=None)


@dataclass(slots=True)
class Event:
    """Something that happened during a run.

    ``type`` is ``text``, ``tool_start``, ``tool_end``, ``ask``, ``approval``, ``question``,
    ``say``, ``shrink``, ``retry``, ``switch``, ``step_start``, ``step_end`` or ``done``.
    """

    type: str
    text: str = ""
    name: str = ""
    data: Any = None
    run: str = ""


@dataclass(slots=True)
class Ask:
    """A question to a person: may this tool run?"""

    tool: str
    arguments: dict[str, Any]
    agent: str
    run: str
    declared: bool  # False if the tool never said whether it changes something
    id: str = field(default_factory=new_id)
    user: Any = None  # who the agent works for
    preview: str = ""  # what would happen, from @tool(preview=...)
    requester: str = ""  # the name of the user, for Approval
    outside: list[str] = field(default_factory=list)  # tools whose data from outside was read before


Answer = bool | str | dict[str, Any]  # yes or no, "always", the reason for no, or yes with these arguments


@dataclass
class Result:
    """The outcome of a run."""

    output: Any
    text: str
    id: str
    messages: list[Message] = field(repr=False, default_factory=list)
    usage: Usage = field(default_factory=Usage)
    cost: float | None = None
    saved: float | None = None  # what the provider's cache saved; negative if it did not pay off
    seconds: float = 0
    stopped: bool = False
    blocked: str = ""  # why a guard has put its own words in the place of the answer
    log: list[str] = field(repr=False, default_factory=list)
    files: list[File] = field(default_factory=list)  # what tools made or returned
    sources: list[Source] = field(default_factory=list)  # what the numbers in the text stand for
    tools: Callable[[str], Tool | None] | None = field(repr=False, default=None)  # used ones that can be undone

    def __str__(self) -> str:
        return self.text

    @property
    def actions(self) -> list[Action]:
        """What this run changed, newest first."""
        return list_actions(self.id, 100_000)

    def undo(self, *, by: str = "") -> list[Action]:
        """Take back everything that can be taken back. Look at the status of each action afterwards."""
        check_outside("undo", "await result.aundo()")
        return submit(self.aundo(by=by)).result()

    async def aundo(self, *, by: str = "") -> list[Action]:
        """undo() for async code."""
        return await undo_run(self.id, self.tools or {}, by)

    def trace(self) -> str:
        """The steps of this run as text."""
        return "\n".join(self.log)


class Run:
    """The state of one run. Shared by agents and flows."""

    def __init__(self, kind: str, name: str, model_name: str, given: Any, emit: Callable[[Event], None] | None,
                 user: Any = None) -> None:  # fmt: skip
        parent = current.get()
        self.user: Any = parent.user if user is None and parent else user  # who it works for
        self.id, self.kind, self.name, self.model_name = new_id(), kind, name, model_name
        self.parent = parent.id if parent else ""
        self.above = parent
        self.inside: list[Run] = []
        if parent:
            parent.inside.append(self)
        # A nested run reports to whoever watches the outer one.
        self.emit: Callable[[Event], None] | None = emit or (parent.emit if parent else None)
        self.input, self.shown_output = given, None
        self.root: str = parent.root if parent else self.id
        self.known: dict[str, Tool] = {}  # tools with undo= that were used
        self.masking: Masking | None = parent.masking if parent else None  # agents inside hide the same data
        self.limits: Limits | None = None
        self.max_cost: float | None = None
        self.aside: dict[str, float] = {}  # money for steps that are going on
        self.origins = Origins()  # what was read from outside
        self.outside: Outside = parent.outside if parent else "trust"  # what that means for tools that change things
        self.sources: SourceList | None = None  # set if every answer has to name its sources
        self.started = time.time()
        self.ended: float | None = None
        self.status, self.error = "running", ""
        self.usage = Usage()
        self.lock = threading.Lock()  # tools count what they use from their own threads
        self.cost: float | None = 0.0
        self.saved: float | None = 0.0
        self.inbox: deque[str] = deque()
        self.stopping = False
        self.asking: asyncio.Task[Any] | None = None
        self.loop: asyncio.AbstractEventLoop | None = None
        self.log: list[str] = []
        self.files: list[File] = []
        self.show: Callable[[dict[str, Any]], Awaitable[str]] | None = None  # preview of the tool that asks now
        self.messages: list[Message] = []  # the conversation so far
        self.recorder: Recorder | None = recorder()
        self.full = settings().record == "full"
        self.kept: Kept | None = None  # what is written down, if it has to survive a crash
        self.durable = False  # also if the agent does not say so
        self.before: Callable[[], Awaitable[None]] | None = None  # for the chat that waits for this run
        self.after: Callable[[Result], Awaitable[None]] | None = None
        self.pausing = False
        self.counted: dict[str, float] = {}  # what runs inside have cost that is in the numbers of this one

    # -- what the outside can do -------------------------------------------

    def stop(self) -> None:
        """Stop as soon as it is safe: at once while the model writes, after the current tool otherwise."""
        self.stopping = True
        for run in list(self.inside):
            run.stop()
        if self.loop and self.asking:
            self.loop.call_soon_threadsafe(self._cancel)

    def pause(self) -> None:
        """Stop in a way that ``resume_all()`` can go on with it."""
        self.pausing = True
        self.stop()

    @property
    def paused(self) -> bool:
        return self.pausing or (self.above is not None and self.above.paused)

    def put_down(self) -> None:
        """Raise if this run has to go on in another program."""
        if self.paused:
            raise Paused(f"The run {self.id} was paused. resume_all() goes on with it.")

    def _cancel(self) -> None:
        if self.asking:
            self.asking.cancel()

    def say(self, text: str) -> None:
        """Add a message. The model sees it on its next turn."""
        self.inbox.append(text)

    @property
    def halted(self) -> bool:
        return self.stopping or (self.above is not None and self.above.halted)

    async def enter(self) -> None:
        """Whether this run may begin: nobody has stopped it, and the user has something left."""
        if why := await astopped(self.name):
            go_on = "" if "--seal" in why else " `surefoot start` lets it go on."
            raise Stopped(f"{self.name or self.kind} does not run, because {why.rstrip('.')}.{go_on}")
        limits, self.limits = self.limits, None  # a run that is refused is not counted
        if limits:
            if not (self.kept and self.kept.exists):  # it was counted when it began
                await asyncio.to_thread(limits.begin, self.id, self.user, self.name)
            self.limits = limits

    async def watch(self) -> None:
        """End the run when somebody uses `surefoot stop` while it waits for something."""
        while not self.stopping:
            await asyncio.sleep(LOOK)
            if why := await astopped(self.name):
                self.note("stop", data={"reason": why}, line=f"  {why}")
                self.stop()

    def spent(self) -> float | None:
        """What it has cost so far, with the runs inside it that are not over yet."""
        parts = [self.cost, *(r.spent() for r in list(self.inside))]
        return None if None in parts else sum(p for p in parts if p is not None)

    async def count(self, go_on: bool = True) -> None:
        """Tell the limits of this run and of those around it what was used."""
        run: Run | None = self
        while run:
            if run.limits:
                await asyncio.to_thread(run.limits.spend, run.id, run.user, run.spent(), run.name, go_on)
            run = run.above

    async def set_aside(self, want: float, least: float, step: str) -> tuple[float, str]:
        """Money for the next step from all limits around it. Waits a little if other runs have set some aside."""
        until = time.monotonic() + WAIT_FOR_MONEY
        room, why = want, ""
        for r in self.around():
            if r.max_cost is not None:
                left = r.max_cost - (r.spent() or 0) - sum(r.aside.values())
                if left < room:
                    room, why = left, f"The run has ${max(left, 0):.4f} left of max_cost=${r.max_cost:.4f}."
            if r.limits is None or not r.limits.about_cost:
                continue
            while True:
                have, text, others = await asyncio.to_thread(r.limits.hold, step, r.user, r.name, want, least)
                if have >= want or not others or time.monotonic() > until or self.halted:
                    break
                await asyncio.sleep(0.1)
            if have < room:
                room, why = have, text
        if room < least:
            await self.step_over(step)
            raise LimitReached(f"The next step could cost more than what is left. {why}")
        for r in self.around():
            r.aside[step] = room
        return room, why

    def around(self) -> Iterable[Run]:
        """This run and those that wait for it, the inner one first."""
        run: Run | None = self
        while run:
            yield run
            run = run.above

    async def step_over(self, step: str) -> None:
        """Count what the step has really cost, and give back what was set aside."""
        for r in self.around():
            r.aside.pop(step, None)
        await self.count(False)
        for r in self.around():
            if r.limits and r.limits.about_cost:
                await asyncio.to_thread(r.limits.free, step, r.user, r.name)

    async def reckon(self, model: Model, tokens: int, step: str) -> int:
        """Set the highest cost of a question to a model aside. Returns how long the answer may be, 0 for any length."""
        if not self.costs_limited:
            return 0
        # Writing to the cache can cost more than reading without it.
        read = max(bill(model.name, Usage(tokens))[0] or 0, bill(model.name, Usage(tokens, cache_write=tokens))[0] or 0)
        each = ((bill(model.name, Usage(tokens, 1_000_000))[0] or 0) - (bill(model.name, Usage(tokens))[0] or 0)) / 1e6
        if not read and not each:  # free, or without a price, which was reported before
            return 0
        room, _ = await self.set_aside(read + LONGEST_ANSWER * each, read + SHORTEST_ANSWER * each, step)
        return min(LONGEST_ANSWER, int((room - read) / each)) if each else LONGEST_ANSWER

    @asynccontextmanager
    async def paying(self, highest: float) -> AsyncIterator[None]:
        """Set money aside for something with a known highest cost, and count afterwards what it was."""
        if not highest or not self.costs_limited:
            yield
            return
        step = new_id()
        await self.set_aside(highest, highest, step)
        try:
            yield
        finally:
            await asyncio.shield(self.step_over(step))

    async def leave(self) -> None:
        """Count the last costs, also if the run was cancelled or has failed."""
        try:
            await asyncio.shield(self.step_over(self.id))
        except (OSError, sqlite3.Error, Tampered) as error:
            self.note("error", "limits", {"error": f"the costs could not be counted: {error}"})

    def origins_around(self) -> list[str]:
        """The names of everything outside that this run or those around it have read."""
        return list(dict.fromkeys(name for r in self.around() for name in r.origins.texts))

    @property
    def costs_limited(self) -> bool:
        return any(r.max_cost is not None or (r.limits is not None and r.limits.about_cost) for r in self.around())

    # -- recording ---------------------------------------------------------

    def tell(self, kind: str, text: str = "", name: str = "", data: Any = None) -> None:
        if self.masking:
            text = self.masking.show(text)
        if self.emit:
            self.emit(Event(kind, text, name, data, self.id))

    def note(self, kind: str, name: str = "", data: Any = None, seconds: float = 0, line: str = "") -> None:
        if self.masking:
            line, data = self.masking.hide(line), self.masking.data(data)
        if line:
            self.log.append(line)
        if self.recorder:
            keep = data if self.full or kind == "error" else {k: v for k, v in (data or {}).items() if k in _HARMLESS}
            self.recorder.queue.put(("event", (self.id, time.time() - seconds, seconds, kind, name, keep or {})))

    def keep(self, files: Iterable[File]) -> None:
        """Store files next to the record."""
        if self.recorder and self.full and (self.masking is None or self.masking.files is True):
            for file in files:
                self.recorder.queue.put(("file", (file.key, file.data)))

    def numbers(self) -> dict[str, Any]:
        """What has been used so far, for the journal."""
        with self.lock:
            return {"cost": self.cost, "saved": self.saved, "usage": dataclasses.asdict(self.usage),
                    "counted": dict(self.counted)}  # fmt: skip

    def recall(self, state: dict[str, Any]) -> None:
        """The other way round, after a crash."""
        if state:
            self.cost, self.saved, self.usage = state["cost"], state["saved"], Usage(**state["usage"])
            self.counted = state["counted"]

    def begin(self) -> None:
        self.loop = asyncio.get_running_loop()
        if self.masking:
            self.input = self.masking.data(self.input)
        if self.recorder:
            self.recorder.queue.put(run_row(self))

    def end(self, status: str, output: Any = None, error: str = "") -> None:
        if self.masking:
            output, error = self.masking.data(output), self.masking.hide(error)
        self.status, self.shown_output, self.error, self.ended = status, output, error, time.time()
        if self.above:
            # A run inside can end twice, if the program has died soon after the first time.
            known = self.above.counted.get(self.id)
            if known is None:
                with self.above.lock:
                    self.above.usage.add(self.usage)
            self.above.charge(None if self.cost is None else self.cost - (known or 0), self.saved if not known else 0)
            self.above.counted[self.id] = self.cost or 0
            self.above.inside.remove(self)
            self.above.files += self.files
            self.above.known |= self.known
            self.above.origins.join(self.origins)
        if self.recorder:
            self.recorder.queue.put(run_row(self))

    def charge(self, amount: float | None, saved: float | None) -> None:
        with self.lock:
            self.cost = None if amount is None or self.cost is None else self.cost + amount
            self.saved = None if saved is None or self.saved is None else self.saved + saved

    def account(self, kind: str, model: Model, reply: Reply, seconds: float) -> None:
        """Count an answer that is not part of the conversation, such as a summary."""
        price, saved = bill(model.name, reply.usage, batch=reply.batch)
        with self.lock:
            self.usage.add(reply.usage)
        self.charge(price, saved)
        data = {
            "model": model.name,
            "text": reply.text,
            "tokens_in": reply.usage.input,
            "tokens_out": reply.usage.output,
            **_cache(reply.usage),
            "cost": price,
            "saved": saved,
        }
        self.note(kind, model.name, data, seconds)

    def use(self, what: str, quantity: float, unit: str, cost: float | None, hint: str = "") -> None:
        """Count something that is not a token. ``cost`` is None if it is not known."""
        with self.lock:
            self.usage.add(Usage(units={unit: quantity}))
        self.charge(cost, 0)
        shown = f"cost unknown{hint and f' ({hint})'}" if cost is None else f"${cost:.4f}"
        data = {"unit": unit, "quantity": quantity, "cost": cost}
        self.note("use", what, data, line=f"           used {what}: {amounts({unit: quantity})}, {shown}")


def amounts(units: dict[str, float]) -> str:
    return ", ".join(f"{q:,.10g} x {unit}" for unit, q in units.items())


# Safe to keep when record = "metadata".
_HARMLESS = frozenset(
    (
        "tokens_in",
        "tokens_out",
        "tokens_cached",
        "tokens_written",
        "cost",
        "saved",
        "first_token",
        "model",
        "ok",
        "answer",
        "action",
        "unit",
        "quantity",
    )
)


@asynccontextmanager
async def running(run: Run, durable: bool, question: str) -> AsyncIterator[None]:
    """Everything around a run that is the same for agents and flows."""
    with at_work():
        async with _running(run, durable, question):
            yield


@asynccontextmanager
async def _running(run: Run, durable: bool, question: str) -> AsyncIterator[None]:
    token = current.set(run)
    try:
        run.kept = await enter(run, durable, question)
        if run.kept and run.kept.exists:
            run.recall(run.kept.state.get("numbers", {}))
    except BaseException:
        current.reset(token)
        if run.above:
            run.above.inside.remove(run)
        raise
    run.begin()
    if run.kept and run.kept.exists:
        run.note("resume", line="  goes on after an interruption")
    watch = asyncio.ensure_future(run.watch())
    wrong: BaseException | None = None
    try:
        await run.enter()
        yield
    except asyncio.CancelledError as error:
        wrong = error
        run.end("stopped", error="cancelled")
        raise
    except Paused as error:
        wrong = error
        run.end("paused")
        raise
    except BaseException as error:
        wrong = error
        run.note("error", type(error).__name__, {"error": str(error), "trace": traceback.format_exc()})
        run.end("failed", error=f"{type(error).__name__}: {error}")
        raise
    finally:
        watch.cancel()
        current.reset(token)
        if run.kept:
            await run.kept.end(wrong, run.stopping and not run.paused)


async def run_agent(agent: Agent, given: Message, history: list[Message], run: Run, files: Any = None) -> Result:
    """Run an agent to the end."""
    started = time.perf_counter()
    if run.before:
        await run.before()
    try:
        async with running(run, agent.durable or run.durable, f"{given['text']}{history and dumps(history)}"):
            if run.kept and run.kept.status == "done":  # an agent inside, whose answer is known already
                result = _known_result(agent, run)
            else:
                await agent.load()
                if files and not (run.kept and run.kept.exists):
                    given |= await _attached(agent, run, given["text"], files)
                if any("unheard" in m for m in history):
                    from .ears import catch_up

                    history = await catch_up(history, agent, run)
                result = await _Loop(agent, run).go(given, history)
                if run.kept and (run.kept.where or run.kept.job):
                    await _keep_result(agent, run, result)
            run.end("stopped" if result.stopped else "done", result.output)
            if run.masking:
                show = run.masking.show
                result.text, result.output = show(result.text), run.masking.each(result.output, show)
                result.messages = [run.masking.real(m) for m in result.messages]
            result.files = run.files
            if run.after:
                await run.after(result)
    finally:
        await run.leave()
    result.usage, result.cost, result.saved = run.usage, run.cost, run.saved
    result.tools = run.known.get
    result.seconds = time.perf_counter() - started
    result.log = [f"{agent.name or 'agent'} ({result.seconds:.2f}s, {_money(run)})", *run.log]
    run.tell("done", result.text, data=result)
    return result


async def _keep_result(agent: Agent, run: Run, result: Result) -> None:
    """An agent inside of a durable run is not asked again if the outer one has to go on later."""
    assert run.kept  # noqa: S101
    state = {
        "numbers": run.numbers(), "text": result.text, "output": dumps(result.output), "stopped": result.stopped,
        "blocked": result.blocked, "sources": packed(result.sources), "files": run.files, "values":
        run.masking.values if run.masking else {}, "origins": run.origins.packed(),
    }  # fmt: skip
    await run.kept.save(state, result.messages, status="done")


def _known_result(agent: Agent, run: Run) -> Result:
    assert run.kept  # noqa: S101
    s = run.kept.state
    if run.masking:
        run.masking.values |= s["values"]
    run.files, output = s["files"], revive(s["output"], agent.output)
    run.origins.unpack(s["origins"])
    made = Result(output, s["text"], run.id, run.kept.messages, stopped=s["stopped"], blocked=s["blocked"])
    made.sources = [Source(x["number"], x["title"], x["text"]) for x in s["sources"]]
    return made


async def _attached(agent: Agent, run: Run, text: str, files: Any) -> Message:
    """The question with its files. They are read in a thread, because a long document must not hold up other runs."""
    from .eyes import look_over

    parts = await asyncio.to_thread(open_parts, files, agent.readers, bool(agent.eyes))
    if any(p.file and p.file.is_sound for p in parts):
        from .ears import listen_over

        parts, spoken = await listen_over(parts, agent, run)
        text = "\n\n".join(filter(None, [text, *spoken]))
    message = compose(text, await look_over(parts, agent.eyes) if agent.eyes else parts)
    if run.masking and run.masking.files is False and any(not f.get("part") for f in message.get("files", ())):
        raise SurefootError('Mask(files=False) does not allow pictures and PDFs. files="text" reads them here.')
    return message


def _money(run: Run) -> str:
    if run.cost is None:
        return "cost unknown"
    return f"${run.cost:.4f}" + (f", cache saved ${run.saved:.4f}" if run.saved and run.saved >= 0.00005 else "")


def _cache(usage: Usage) -> dict[str, int]:
    return {"tokens_cached": usage.cached, "tokens_written": usage.cache_write + usage.cache_write_long}


class _Loop:
    def __init__(self, agent: Agent, run: Run) -> None:
        self.agent, self.run, self.gauge = agent, run, Gauge()
        self.instructions = agent.instructions() if callable(agent.instructions) else agent.instructions
        self.own_instructions = self.instructions
        self.answer_guards = [g for g in agent.guards if g.looks_at("answer")]
        self.hold_back = bool(self.answer_guards) or bool(agent.require_sources)  # nobody reads it before the check
        self.wrap, self.schema = False, None
        if agent.output is not str:
            schema = schema_of(agent.output)
            self.wrap = "properties" not in schema  # providers want an object at the top
            self.schema = (
                {"type": "object", "properties": {"value": schema}, "required": ["value"]} if self.wrap else schema
            )
        self.tools = list(agent.tools.values())
        self.fixed = len(self.instructions) + sum(len(t.description) + len(str(t.schema)) for t in self.tools)
        self.sent = 0  # messages that are already in the record
        self.shown = False
        self.at = 0  # which of the models is in use
        self.always: set[str] = set()
        self.easy = len(agent.auto.easy) if agent.auto else 0  # so many of the models are the cheap ones
        self.slips = 0  # wrong tool calls
        self.turn, self.mistakes, self.question = 0, 0, ""
        self.help = hand_over_tool(self.step_up) if agent.auto else None

    async def go(self, given: Message, history: list[Message]) -> Result:
        agent, run = self.agent, self.run
        mask = run.masking
        if run.kept and run.kept.exists:
            return await self._go_on(self._recall())
        messages = run.messages = [*history, given]
        if mask:
            messages = run.messages = [await mask.ready(m) for m in messages]
        run.origins.start([*history, given])
        run.keep(unpack(f) for f in given.get("files", ()))
        own = len(self.instructions)
        if agent.memory:
            notes = await agent.memory.recall(given["text"], run.user)
            if "<notes>" in notes:
                run.origins.private = "the memory"
            self.instructions += notes
        if agent.auto:
            hard, why = await agent.auto.is_hard(given["text"])
            if hard:
                self.step_up(why)
        self.sent = len(history)
        if agent.require_sources:
            run.sources = SourceList(history)
            self.instructions += RULES
        if mask:
            await mask.learn(self.instructions)
            self.instructions = mask.hide(self.instructions) + RULE
        if run.outside != "trust":
            self.instructions += run.origins.rule
        self.fixed += len(self.instructions) - own
        if refused := await self._look_at_question(messages, given["text"]):
            return refused
        self.question = given["text"]
        if run.kept:
            run.kept.input = {"question": self.question, "instructions": self.instructions, "mark": run.origins.mark,
                              "own": self.own_instructions, "outside": run.outside}  # fmt: skip
        return await self._go_on(messages)

    async def _keep(self, messages: list[Message]) -> None:
        """Write down where the run is."""
        if self.run.kept:
            await self.run.kept.save(self._state(), messages)

    def _state(self) -> dict[str, Any]:
        run = self.run
        state = {
            "numbers": run.numbers(), "sent": self.sent, "at": self.at, "easy": self.easy, "slips": self.slips,
            "always": sorted(self.always), "turn": self.turn, "mistakes": self.mistakes, "private": run.origins.private,
        }  # fmt: skip
        return state | ({"values": run.masking.values, "learned": run.masking.learned} if run.masking else {})

    def _recall(self) -> list[Message]:
        """The other way round: go on where another program has stopped."""
        run, kept = self.run, self.run.kept
        assert kept  # noqa: S101
        s, before = kept.state, len(self.instructions)
        self.question, self.instructions = kept.input["question"], kept.input["instructions"]
        self.own_instructions = kept.input["own"]
        self.fixed += len(self.instructions) - before
        self.sent, self.at, self.easy, self.slips = s["sent"], s["at"], s["easy"], s["slips"]
        self.always, self.turn, self.mistakes = set(s["always"]), s["turn"], s["mistakes"]
        if run.masking:
            run.masking.recall(s["values"], s["learned"])
        messages = run.messages = list(kept.messages)
        run.origins.mark = kept.input["mark"]
        run.outside = max(run.outside, kept.input.get("outside", "trust"), key=ORDER.index)
        run.origins.start(messages)
        run.origins.private = s["private"]
        if self.agent.require_sources:
            run.sources = SourceList(messages)
        for call in kept.calls.values():
            run.files += call.get("files", [])
            tool = self.agent.tools.get(call.get("tool", ""))
            if tool and tool.undo and call.get("action"):
                run.known[tool.name] = tool
        return messages

    async def _go_on(self, messages: list[Message]) -> Result:
        agent, run, mask = self.agent, self.run, self.run.masking
        guards, question = self.answer_guards, self.question
        known = bool(run.kept and run.kept.exists)  # whether all of it is written down
        if messages and messages[-1]["role"] == "assistant" and messages[-1].get("calls"):  # it died while tools ran
            messages += await self._use_tools(messages[-1]["calls"])
            self._within_budget()
            self.turn += 1
        for turn in range(self.turn, agent.max_steps):
            self.turn = turn
            if turn:
                await run.count()
            for said in await self._hear(messages):
                known = False
                if refused := await self._look_at_question(messages, said):
                    return refused
            if run.halted:
                return self._stopped(messages)
            if shorter := await shrink(messages, agent.context_limit, self.gauge, self.fixed, self._summarize):
                messages, action = shorter
                if run.origins.texts:  # a summary can repeat what was read outside
                    messages[0] = messages[0] | {"origin": ", ".join(run.origins.texts)}
                if run.origins.private:
                    messages[0] = messages[0] | {"private": True}
                self.sent = min(self.sent, len(messages))
                run.note("shrink", data={"action": action}, line=f"  {action}")
                run.tell("shrink", action)
                known = False
            if not known:
                await self._keep(messages)
                known = True  # from here on, the results of tools are written down one by one
            reply, model, partial = await self._ask(messages)
            if reply is None:
                if partial.strip():
                    messages.append({"role": "assistant", "text": partial})
                return self._stopped(messages, partial)
            answer: Message = {
                "role": "assistant",
                "text": reply.text,
                "calls": reply.calls,
                "raw": reply.raw,
                "by": model,
            }
            messages.append(answer)
            if reply.calls:
                if run.kept:  # together with the beginning of the first tool, which saves time
                    run.kept.later = self._state(), list(messages)
                messages += await self._use_tools(reply.calls)
                self._within_budget()
                continue
            if run.inbox:
                continue
            if self.schema is None and run.sources is None and not guards:
                return Result(reply.text, reply.text, run.id, messages)
            try:
                if run.sources is None:
                    value = reply.text if self.schema is None else self._parse(reply)
                    await self._look_at_answer(reply.text, question)
                    if guards:
                        run.tell("text", reply.text)
                    kept = [m for m in messages if not m.get("rejected")]
                    return Result(value, reply.text, run.id, kept)
                cited = run.sources.cited(reply.text)
                if isinstance(agent.require_sources, Model):
                    await judge(agent.require_sources, reply.text, cited)
                    self._within_budget()
                text = clean(reply.text)
                await self._look_at_answer(text, question)
                run.note("sources", data={"cited": packed(cited)}, line=f"  {len(cited)} sources named")
                run.tell("text", text)
                kept = [m for m in messages if not m.get("rejected")]
                return Result(text, text, run.id, kept, sources=cited)
            except _Unfit as error:
                self.mistakes += 1
                run.note("guard", error.guard.name, {"reason": str(error), "action": "answer rejected"},
                         line=f"  answer rejected by {error.guard.name}: {error}")  # fmt: skip
                if self.mistakes > 2:
                    return self._blocked(messages, error.guard, str(error), "answer")
                messages[-1] = messages[-1] | {"rejected": True}
                again = f"That answer is not allowed: {error}. Give another one, and do not mention this."
                messages.append({"role": "user", "text": mask.hide(again) if mask else again, "rejected": True})
            except BadValue as error:
                self.mistakes += 1
                self.step_up("the answer had the wrong form")
                if self.mistakes > 2 and run.sources is not None:
                    raise NoSources(f"The model gave no answer with good sources after 3 tries: {error}") from None
                if self.mistakes > 2:
                    raise SurefootError(f"The model did not give a valid answer after 3 tries: {error}") from None
                run.note("retry", data={"error": str(error)}, line=f"  answer rejected: {error}")
                messages.append({"role": "user", "text": f"That answer is not valid: {error}. Answer again."})
        raise LimitReached(
            f"{agent.name or 'The agent'} was not done after {agent.max_steps} steps. "
            "Look at the trace with `surefoot dev`, or raise max_steps."
        )

    async def _look_at_question(self, messages: list[Message], text: str) -> Result | None:
        for guard in self.agent.guards:
            if guard.looks_at("question") and (why := await guard.look(text, **self._about(text))):
                self.run.note("guard", guard.name, {"reason": why, "action": "question refused"},
                              line=f"  question refused by {guard.name}: {why}")  # fmt: skip
                return self._blocked(messages, guard, why, "question")
        return None

    async def _look_at_answer(self, text: str, question: str) -> None:
        if not self.answer_guards:
            return
        real = self.run.masking.show(text) if self.run.masking else text
        for guard in self.answer_guards:
            if why := await guard.look(real, **self._about(question)):
                raise _Unfit(guard, why)
        self._within_budget()

    def _about(self, question: str) -> dict[str, Any]:
        given = self.agent.instructions
        own = given if isinstance(given, str) else self.own_instructions
        return {"user": self.run.user, "question": question, "instructions": own}

    def _blocked(self, messages: list[Message], guard: Guard, why: str, what: str) -> Result:
        if not guard.say:
            raise Blocked(f"The {what} was not let through by {guard.name}: {why}.", why)
        kept = [m for m in messages if not m.get("rejected")]
        if kept[-1]["role"] == "assistant":
            kept.pop()  # nobody has read it, so it is not part of the conversation
        kept.append({"role": "assistant", "text": guard.say})
        self.run.tell("text", guard.say)
        return Result(guard.say if self.schema is None else None, guard.say, self.run.id, kept, blocked=why)

    def step_up(self, why: str) -> None:
        """Let the strong model go on, if there is one and it is not at work yet."""
        if self.at < self.easy:
            self.at, self.easy = self.easy, 0  # once is enough
            model = self.agent.models[self.at].name
            self.run.note("switch", model, {"reason": why, "action": "stronger model"}, line=f"  {why} -> {model}")
            self.run.tell("switch", why, model)

    async def _hear(self, messages: list[Message]) -> list[str]:
        heard = []
        while self.run.inbox:
            text = self.run.inbox.popleft()
            message: Message = {"role": "user", "text": text}
            messages.append(await self.run.masking.ready(message) if self.run.masking else message)
            self.run.note("say", data={"text": text}, line=f"  user added: {text[:80]}")
            self.run.tell("say", text)
            heard.append(text)
        return heard

    def _stopped(self, messages: list[Message], text: str = "") -> Result:
        self.run.put_down()
        self.run.log.append("  stopped")
        if self.hold_back:  # half an answer cannot be checked
            text = ""
            if messages and messages[-1]["role"] == "assistant" and not messages[-1].get("calls"):
                messages = messages[:-1]
        return Result(text if self.schema is None else None, text, self.run.id, messages, stopped=True)

    def _parse(self, reply: Reply) -> Any:
        if reply.cut:
            raise BadValue("it was cut off at the output limit")
        text = reply.text.strip()
        if text.startswith("```"):  # some models wrap JSON in a code block
            text = text.partition("\n")[2].rpartition("```")[0]
        try:
            value = json.loads(text)
        except ValueError as error:
            raise BadValue(f"it is not JSON ({error})") from None
        if self.run.masking:
            value = self.run.masking.each(value, self.run.masking.show)
        if self.wrap:
            if not isinstance(value, dict) or "value" not in value:
                raise BadValue('it needs the form {"value": ...}')
            value = value["value"]
        return convert(value, self.agent.output, "answer")

    # -- model -------------------------------------------------------------

    async def _ask(self, messages: list[Message]) -> tuple[Reply | None, str, str]:
        """Ask the models in order until one answers. The last item is unfinished text after a stop."""
        run = self.run
        tools = [*self.tools, self.help] if self.help and self.at < self.easy else self.tools
        request = Request(self.instructions, list(messages), tools, self.schema, self.agent.options)
        pieces: list[str] = []
        # Stay with the model that answered last: the first one is probably still busy.
        models = [*self.agent.models[self.at :], *self.agent.models[: self.at]]
        last = models[-1]
        plain = request
        for model in models:
            request = replace(plain, most=await self._reckon(model, messages))
            retries = RETRIES if model is last else RETRIES // 2
            for attempt in range(retries + 1):
                started = time.perf_counter()
                first: list[float] = []
                run.asking = asyncio.ensure_future(self._listen(model, request, pieces, started, first))
                try:
                    if run.halted:
                        run.asking.cancel()
                    reply = await run.asking
                except asyncio.CancelledError:
                    if not run.halted:
                        raise
                    return None, model.name, "".join(pieces)
                except ModelError as error:
                    # After visible text, a second try would show it twice.
                    patience = PATIENCE if model is last else 5
                    again = error.retry and not pieces and attempt < retries and error.wait <= patience
                    if not again and (model is last or pieces):
                        if attempt:
                            spare = SPARE if len(self.agent.models) == 1 else ""
                            error.args = (f"{error} (Tried {attempt + 1} times.{spare})",)
                        raise
                    wait = error.wait + BACKOFF * 2**attempt * random.uniform(0.8, 1.2) if again else 0  # noqa: S311
                    what = f"retry in {wait:.1f}s" if again else "next model"
                    run.note("retry", model.name, {"error": str(error), "action": what}, line=f"  {error} -> {what}")
                    run.tell("retry", str(error), model.name)
                    if not again:
                        break
                    if await self._pause(wait):
                        return None, model.name, ""
                    continue
                finally:
                    run.asking = None
                self.at = self.agent.models.index(model)
                self._account(model, messages, reply, time.perf_counter() - started, first)
                if request.most:
                    await run.step_over(run.id)
                if reply.cut and 0 < request.most < LONGEST_ANSWER:
                    raise LimitReached("The answer was cut off, because there was not enough money left for all of it.")
                return reply, model.name, ""
        raise AssertionError("unreachable")

    async def _reckon(self, model: Model, messages: list[Message]) -> int:
        if not self.run.costs_limited:
            return 0
        words = self.instructions + "".join(t.description + str(t.schema) for t in self.tools)
        return await self.run.reckon(model, self.gauge.at_most(messages, words), self.run.id)

    async def _pause(self, seconds: float) -> bool:
        """Wait before the next try. True if the user pressed stop."""
        self.run.asking = asyncio.ensure_future(asyncio.sleep(seconds))
        if self.run.halted:
            self.run.asking.cancel()
        try:
            await self.run.asking
        except asyncio.CancelledError:
            if not self.run.halted:
                raise
        return self.run.halted

    async def _listen(
        self, model: Model, request: Request, pieces: list[str], started: float, first: list[float]
    ) -> Reply:
        restorer = Restorer(self.run.masking) if self.run.masking else None

        def show(text: str) -> None:
            if text and self.run.emit and not self.hold_back:
                self.run.emit(Event("text", text, run=self.run.id))

        async for item in seeing.stream(model, request):
            if isinstance(item, Reply):
                show(restorer.end() if restorer else "")
                return item
            if not first:
                first.append(time.perf_counter() - started)
            pieces.append(item)
            show(restorer.add(item) if restorer else item)
        raise ModelError(f"{model.name} gave no complete answer.", retry=True)

    def _account(self, model: Model, messages: list[Message], reply: Reply, seconds: float, first: list[float]) -> None:
        price, saved = bill(model.name, reply.usage, batch=reply.batch)
        self.run.usage.add(reply.usage)
        self.run.charge(price, saved)
        self.gauge.learn(size(messages) + self.fixed, reply.usage.input)
        data = {
            "model": model.name,
            "new": [{k: v for k, v in light(m).items() if k not in ("raw", "sources")} for m in messages[self.sent :]],
            "text": reply.text,
            "calls": reply.calls,
            "tokens_in": reply.usage.input,
            "tokens_out": reply.usage.output,
            **_cache(reply.usage),
            "cost": price,
            "saved": saved,
            "first_token": first[0] if first else None,
        }
        if not self.shown:
            data["instructions"], self.shown = self.instructions, True
        self.sent = len(messages) + 1  # the answer itself is already recorded here
        what = ", ".join(c["name"] for c in reply.calls) or reply.text[:60].replace("\n", " ")
        self.run.note("model", model.name, data, seconds, f"  {seconds:6.2f}s  {model.name} -> {what}")

    async def _summarize(self, text: str) -> str:
        from .rank import ask_model

        return await ask_model(self.agent.models[0], Request("", [{"role": "user", "text": text}]), "summary")

    def _within_budget(self) -> None:
        limit = self.agent.max_cost
        if limit is None:
            return
        if self.run.cost is None:  # every model was checked at the start, so this came from a tool
            raise LimitReached("max_cost needs every price, but a tool used something without one. See run.trace().")
        if self.run.cost > limit:
            raise LimitReached(f"The run has cost ${self.run.cost:.4f}, more than max_cost=${limit:.4f}.")

    # -- tools -------------------------------------------------------------

    async def _use_tools(self, calls: list[dict[str, Any]]) -> list[Message]:
        """Lookups that follow each other run at the same time. Everything else keeps its order."""
        done: list[Message] = []
        group: list[tuple[str, dict[str, Any]]] = []
        for number, call in enumerate([*calls, None]):
            where = f"{self.turn}.{number}"
            known = self.agent.tools.get(call["name"]) if call else None
            if call and known and known.effect == "read" and not known.ask:
                group.append((where, call))
                continue
            if group:
                # If one of them ends the run, the others still have to finish, or nobody counts what they cost.
                got = await asyncio.gather(*(self._use(w, c) for w, c in group), return_exceptions=True)
                if wrong := next((g for g in got if isinstance(g, BaseException)), None):
                    raise wrong
                done += [g for g in got if not isinstance(g, BaseException)]
                group = []
            if call:
                done.append(await self._use(where, call))
        return done

    async def _use(self, where: str, call: dict[str, Any]) -> Message:
        token = place.set(where)
        try:
            return await self._use_here(where, call)
        finally:
            place.reset(token)

    async def _use_here(self, where: str, call: dict[str, Any]) -> Message:
        run, name, args = self.run, call["name"], call["args"]
        before = run.kept.calls.get(where) if run.kept else None
        if before and before["status"] == "done":
            message: Message = before["message"]
            if message.get("origin"):
                run.origins.add(message["origin"], message["text"])
            if message.get("private"):
                run.origins.private = run.origins.private or name
            if run.sources is not None:
                run.sources.all |= {x["number"]: Source(**x) for x in message.get("sources", ())}
            return message
        begun = before is not None and before["status"] == "started"  # nobody knows whether it has ended
        mask = run.masking
        if mask:
            args = mask.each(args, mask.show)
        started = time.perf_counter()
        ok, value, text = False, None, ""
        tool: Tool | None = None
        got: Handed | None = None
        changed = action = origin = ""
        named: list[Source] = []
        run.tell("tool_start", name=name, data=args)
        run.note("tool_start", name, {"id": call["id"], "args": args})
        try:
            run.put_down()
            if run.halted:
                raise _Refused("The user stopped the run before this tool started.")
            if why := await astopped(self.agent.name, name):
                if begun:
                    raise Stopped(f"{name} must not run now, because {why}. Nobody knows whether it was done before.")
                raise _Refused(f"This tool must not run now, because {why}.")
            tool = self.help if self.help and name == self.help.name else self.agent.tools.get(name)
            if tool is None and before and begun:
                raise InDoubt(self._question(name, before, where))
            if tool is None:
                raise BadValue(f"there is no tool {name!r}; available: {', '.join(self.agent.tools) or 'none'}")
            if "__broken__" in args:
                raise BadValue("the arguments are not a JSON object")
            strict = "" if begun else self._after_outside(tool)
            if strict == "block":
                raise _Refused(
                    f"This tool must not run after data from outside was read ({', '.join(run.origins_around())}). "
                    "Tell the user what you wanted to do."
                )
            if begun and before:
                args = before["args"]  # somebody has agreed to these already
            elif (tool.ask and name not in self.always) or strict:
                if run.kept:
                    await run.kept.flush()  # people take their time
                allowed = await self._permission(tool, args, strict == "ask")
                started = time.perf_counter()  # waiting for a person is not the tool's time
                if allowed != args:
                    changed = f"The user changed the arguments to {json.dumps(allowed, ensure_ascii=False)}.\n"
                    args = allowed
            origin = name if tool.outside else ""
            again, value, blind = True, None, False
            if begun and before:
                again, value, changed = await self._doubt(tool, args, before, where)
                blind = bool(changed)
            careful = (tool.after_crash != "again" or tool.once_for > 0) and tool is not self.help
            if again:
                if run.kept and careful:
                    await run.kept.save(calls=[(where, "started", {"tool": name, "args": args})])
                elif run.kept:
                    await run.kept.flush()  # so that the model is not asked for the same again
                own = busy.set(busy.get() or careful)
                try:
                    async with run.paying(tool.max_cost):
                        value = await tool.call(args)
                finally:
                    busy.reset(own)
            got = handed(value)
            text, ok = changed + (got.text if got else to_text(value)), True
            if tool.effect != "read" and tool is not self.help and not tool.quiet:
                if tool.undo:
                    run.known[name] = tool
                action = await self._write_down(tool, args, value, blind)
            if run.sources is not None and tool is not self.help:
                text, named = _numbered(run.sources, name, args, value, text)
        except (NeedsApproval, LimitReached, InDoubt, NotKept, Paused, Stopped, Taken, asyncio.CancelledError):
            raise
        except _Refused as error:
            text = str(error)
        except Exception as error:
            text = f"Error: {error}" if isinstance(error, BadValue) else f"Error: {type(error).__name__}: {error}"
            if isinstance(error, BadValue):
                self.slips += 1
                if self.slips == 2:
                    self.step_up("two tool calls were wrong")
            else:
                run.note("error", name, {"error": text, "trace": traceback.format_exc()})
        private = ok and not origin and tool is not None and tool.private and tool is not self.help
        private = private and tool is not None and not (tool.hands_over or tool.quiet)
        if private:
            run.origins.private = run.origins.private or name
        if origin:  # also an error message can be written by somebody outside
            run.origins.add(origin, text)
        real = text
        if mask:
            await mask.learn(text)
            text = mask.hide(text)  # before it is cut, because half a number cannot be recognized
        if len(text) > RESULT_LIMIT:
            text = f"{text[:RESULT_LIMIT]}\n[cut: {len(text) - RESULT_LIMIT} more characters]"
        if origin and run.outside != "trust":
            text = run.origins.wrap(origin, text)
        seconds = time.perf_counter() - started
        line = f"  {seconds:6.2f}s  {name}({_short(args)}) -> {text[:60]!r}"
        files = got.files if got else []
        run.files += files
        run.keep(files)
        kept = {"files": [{"name": f.name, "type": f.type, "key": f.key} for f in files]} if files else {}
        run.note("tool_end", name, {"id": call["id"], "result": text, "ok": ok, **kept}, seconds, line)
        run.tell(
            "tool_end",
            text if mask is None else real[:RESULT_LIMIT],
            name,
            {"ok": ok, "value": value, "seconds": seconds, "action": action},
        )
        message = {"role": "tool", "id": call["id"], "name": name, "text": text, "error": not ok}
        shown = [f for f in files if f.is_image or f.type == PDF or (self.agent.eyes and f.type.startswith("image/"))]
        if got and got.look and shown:
            if self.agent.eyes:
                from .eyes import look_over

                seen = compose("", await look_over([Part(f.name, f) for f in shown], self.agent.eyes))
                message |= {"text": f"{text}\n{seen['text']}".strip(), "files": seen.get("files", [])}
            else:
                message["files"] = [pack(smaller(f)) for f in shown]
            if mask:
                message = await mask.ready(message, strict=False)
        if origin:
            message["origin"] = origin
        if private:
            message["private"] = True
        if named:
            message["sources"] = packed(named)
        if run.kept:
            data = {"message": message, "tool": name, "action": action, "files": files}
            await run.kept.save(self._state(), calls=[(where, "done", data)])
        return message

    def _question(self, tool: str, before: dict[str, Any], where: str) -> Doubt:
        root = list(self.run.around())[-1]
        return Doubt(root.id, self.agent.name, tool, before["args"], before["at"], f"{self.run.id}-{where}")

    async def _doubt(
        self, tool: Tool, args: dict[str, Any], before: dict[str, Any], where: str
    ) -> tuple[bool, Any, str]:
        """The tool was running when the program died. Returns whether to run it again, or else what it has returned."""
        # The clocks of two servers are never quite the same, so not to the last moment.
        if tool.repeat and (not tool.once_for or time.time() - before["at"] < tool.once_for * 0.9):
            return True, None, ""
        key = f"{self.run.id}-{where}"
        if tool.was_done:
            try:
                found = await offer(tool.was_done, {**args, "key": key})
            except Exception as error:  # the model must not read this as a failure of the tool
                why = f"was_done failed: {type(error).__name__}: {error}"
                raise InDoubt(self._question(tool.name, before, where), why) from error
            if found is None or found is False:
                return True, None, ""
            answer: Any = Done(None if found is True else found)
        else:
            answer = await ask_about(self._question(tool.name, before, where))
        self.run.note("answer", tool.name, {"answer": "done" if isinstance(answer, Done) else answer, "reason":
                      "it was running when the program died"})  # fmt: skip
        if answer == "again":
            return True, None, ""
        if answer == "stop":
            for run in self.run.around():
                run.stop()
            raise _Refused("Nobody knows whether this was done, because the program died meanwhile. The run ends here.")
        if isinstance(answer, Done) and answer.result is not None:
            return False, answer.result, ""
        return False, None, "This was done, but what it returned is not known, because the program died meanwhile.\n"

    async def _write_down(self, tool: Tool, args: dict[str, Any], value: Any, blind: bool = False) -> str:
        """Remember the change. It has happened already, so a full disk must not make it look like a failure."""
        run = self.run
        if blind and tool.undo and "result" in inspect.signature(tool.undo).parameters:
            tool = Tool(tool.function, name=tool.name)  # its undo needs what nobody knows
        try:
            return await asyncio.to_thread(write_down, run.root, run.id, self.agent.name, tool, args, value, run.user)
        except (OSError, sqlite3.Error, Tampered) as error:
            run.note("error", tool.name, {"error": f"the action could not be written down: {error}"})
            return ""

    def _after_outside(self, tool: Tool) -> str:
        """What the rule about data from outside says for this tool: "ask", "block" or nothing."""
        rule = self.run.outside
        if rule == "trust" or tool is self.help or tool.hands_over or not self.run.origins_around():
            return ""
        # A search does not change anything, but its words can carry away what is yours.
        carries = tool.sends and any(r.origins.private for r in self.run.around())
        return rule if tool.effect != "read" or carries else ""

    async def _permission(self, tool: Tool, args: dict[str, Any], strict: bool = False) -> dict[str, Any]:
        """Ask whether the tool may run. Returns the arguments, which a person may have changed."""
        run = self.run
        how: Any = self.agent.approve
        if how == "auto":
            if not strict:
                return args
            how = "ask"  # nobody has agreed to do what a stranger has written
        tool.valid(args)  # nobody should have to look at a call that cannot work
        ask = Ask(tool.name, args, self.agent.name, run.id, tool.effect is not None, user=run.user)

        async def show(arguments: dict[str, Any]) -> str:
            lines = [await tool.show(arguments), *(r.origins.about(arguments) for r in run.around())]
            own = next((r.origins.private for r in run.around() if r.origins.private), "")
            if tool.sends and own and run.origins_around():
                lines.append(f"It sends its arguments to others, and it has read your own data before ({own}).")
            return "\n".join(line for line in lines if line)

        ask.outside = run.origins_around()
        ask.preview, run.show = await show(args), show
        answer: Any
        earned = how if isinstance(how, Earned) else None
        if earned:
            free = not strict and await asyncio.to_thread(earned.allows, self.agent.name, tool.name, args)
            if free:
                run.note("answer", tool.name, {"answer": "earned"}, line=f"  {tool.name} has earned to run unasked")
                return args
            how = earned.approve

        async def learn(yes: bool) -> None:
            if earned:
                await asyncio.to_thread(earned.learn, self.agent.name, tool.name, args, yes)

        if callable(how):
            answer = how(ask)
            answer = await answer if inspect.isawaitable(answer) else answer
        else:
            run.tell("ask", name=tool.name, data=ask)
            if in_job.get():  # its owner looks at jobs that have failed, and not at what the model says about it
                raise _nobody_here(ask)
            answer = _NOBODY if alone.get() else await asker(ask)
        if isinstance(answer, dict):
            run.note("answer", tool.name, {"answer": "changed", "before": args, "arguments": answer})
            await learn(False)
            return answer
        if answer == "always" and not earned:  # with Earned, it is not one person who decides that
            self.always.add(tool.name)
        said = answer if isinstance(answer, str) and answer != "always" else ""
        run.note("answer", tool.name, {"answer": "yes" if answer and not said else "no", "reason": said})
        await learn(bool(answer) and not said)
        if said or not answer:
            raise _Refused(f"The user did not allow this.{f' Reason: {said}' if said else ''}")
        return args


class _Unfit(Exception):
    """A guard did not like the answer."""

    def __init__(self, guard: Guard, why: str) -> None:
        super().__init__(why)
        self.guard = guard


class _Refused(Exception):
    pass


def _numbered(sources: SourceList, tool: str, args: dict[str, Any], value: Any, text: str) -> tuple[str, list[Source]]:
    """A result with a number for every passage, or one number for all of it."""
    passages = getattr(value, "passages", None)
    if isinstance(passages, list):
        named = [sources.add(p.title or tool, p.text) for p in passages]
        return "\n\n".join(f"{s}\n{s.text}" for s in named) or text, named
    one = sources.add(f"{tool}({_short(args)})", text)
    return f"{one}\n{text}", [one]


def _short(args: dict[str, Any]) -> str:
    return ", ".join(f"{k}={str(v)[:30]!r}" if isinstance(v, str) else f"{k}={str(v)[:30]}" for k, v in args.items())


_terminal = asyncio.Lock()


def _nobody_here(ask: Ask) -> NeedsApproval:
    if ask.outside:
        return NeedsApproval(
            f"{ask.tool} wants to change something after data from outside was read ({', '.join(ask.outside)}), and "
            'there is nobody to ask here. Pass a function or Approval(...) as approve=, or outside="block".'
        )
    fix = f'If it only looks things up, write @tool(effect="read") above {ask.tool}. Otherwise pass approve='
    return NeedsApproval(
        f"{ask.tool} may change something and needs a yes, but there is nobody to ask here. {fix}"
        '"auto" or your own function to the agent.'
    )


async def _ask_in_terminal(ask: Ask) -> Answer:
    if not (sys.stdin and sys.stdin.isatty()):
        raise _nobody_here(ask)
    hint = "" if ask.declared else '\n  (To stop this question for a tool that only reads: @tool(effect="read"))'
    what = f"{ask.agent or 'The agent'} wants to run {ask.tool}({_short(ask.arguments)})"
    more = "".join(f"\n  {line}" for line in ask.preview.splitlines())
    question = f"\n{what}{more}{hint}\n  Allow? [y]es, [a]lways in this run, [e]dit, [n]o: "
    async with _terminal:
        answer = (await asyncio.to_thread(input, question)).strip().lower()
        while answer in ("e", "edit"):
            now = json.dumps(ask.arguments, ensure_ascii=False)
            text = await asyncio.to_thread(input, f"  Now: {now}\n  Other arguments as JSON, or empty to go back: ")
            if not text.strip():
                answer = (await asyncio.to_thread(input, question)).strip().lower()
                continue
            try:
                changed = json.loads(text)
            except ValueError as error:
                print(f"  This is not JSON: {error}")
                continue
            if isinstance(changed, dict):
                return changed
            print("  The arguments have to look like the ones above.")
    return "always" if answer in ("a", "always") else answer in ("y", "yes")


# Who answers when approve="ask". The dev server puts itself here.
asker: Callable[[Ask], Awaitable[Answer]] = _ask_in_terminal
