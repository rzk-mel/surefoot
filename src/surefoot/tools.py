"""Turn functions into tools."""

from __future__ import annotations

import asyncio
import contextlib
import contextvars
import functools
import inspect
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from typing import Any, Literal, overload

from .errors import SurefootError
from .schema import fill, parameters, to_text

Effect = Literal["read", "write"]
# Large, because tools mostly wait. Threads are only started when needed.
_threads = ThreadPoolExecutor(max_workers=256, thread_name_prefix="surefoot-tool")


def seconds_of(given: float | str, name: str) -> float:
    """Seconds from a number or a text such as "4h"."""
    if isinstance(given, str):
        with contextlib.suppress(ValueError, KeyError, IndexError):
            given = float(given[:-1]) * {"s": 1, "m": 60, "h": 3600, "d": 86_400}[given[-1]]
    if isinstance(given, bool) or not isinstance(given, int | float) or not 0 < given < 10**9:
        raise SurefootError(f'{name} takes seconds or a text such as "30m", "4h" or "2d", not {given!r}.')
    return float(given)


class Tool:
    """A function that a model may call. It still works as a normal function."""

    preview: Callable[..., Any] | None = None
    undo: Callable[..., Any] | None = None
    undo_within: float | None = None
    quiet = False  # True for changes that nobody has to hear about, such as notes in the memory
    repeat = False  # True if it does no harm to run twice, after a crash in the middle of it
    once_for = 0.0  # if repeat only holds for some seconds, because the service forgets its keys after that
    was_done: Callable[..., Any] | None = None  # looks whether a call that was interrupted was done
    max_cost = 0.0  # dollars that one call can cost at most
    outside = False  # True if others can write what it returns, such as web pages or e-mails
    sends = False  # True if what it is called with goes to others, such as the words of a web search
    private = True  # False if what it returns is no secret, such as the time
    hands_over = False  # True for agents, whose own tools are checked by themselves
    source = ""  # where it comes from, if it is not a function in this program

    @property
    def after_crash(self) -> str:
        """After a crash in the middle of it, a durable run does it "again", "looks", or "waits" for you."""
        if self.effect == "read" or self.repeat or self.hands_over:
            return "again"
        return "looks" if self.was_done else "waits"

    def __init__(
        self,
        function: Callable[..., Any],
        *,
        name: str = "",
        description: str = "",
        effect: Effect | None = None,
        ask: bool | None = None,
        timeout: float | None = None,
        preview: Callable[..., Any] | None = None,
        undo: Callable[..., Any] | None = None,
        undo_within: float | str | None = None,
        max_cost: float = 0,
        outside: bool = False,
        sends: bool | None = None,
        private: bool = True,
        repeat: bool = False,
        was_done: Callable[..., Any] | None = None,
        db: Callable[[], Any] | None = None,
    ) -> None:
        if effect not in (None, "read", "write"):
            raise SurefootError(f"effect must be 'read' or 'write', not {effect!r}.")
        if db is not None:
            from .exact import exactly_once

            function, repeat = exactly_once(function, db, timeout), True
        functools.update_wrapper(self, function)
        self.function = function
        self.name = name or function.__name__
        self.description = description or (inspect.getdoc(function) or "").split("\nArgs:")[0].strip()
        self.effect, self.timeout, self.preview, self.undo = effect, timeout, preview, undo
        self.undo_within = None if undo_within is None else seconds_of(undo_within, "undo_within")
        if isinstance(max_cost, bool) or not 0 <= max_cost < 10**6:
            raise SurefootError(f"max_cost must be in dollars, not {max_cost!r}.")
        self.max_cost, self.outside, self.private = max_cost, outside, private
        self.repeat, self.was_done = repeat, was_done
        if undo and effect == "read":
            raise SurefootError(f"{self.name} only reads, so there is nothing to undo.")
        self.ask = effect != "read" if ask is None else ask
        self.fields, self.schema = parameters(function)
        self.is_async = inspect.iscoroutinefunction(function)
        self.sends = outside and bool(self.fields) if sends is None else sends

    def __call__(self, *args: Any, **kwargs: Any) -> Any:
        return self.function(*args, **kwargs)

    def check(self, user: Any) -> None:
        """Raise before a run starts if this tool cannot work, for example without a key."""

    def valid(self, arguments: dict[str, Any]) -> None:
        """Raise if these arguments do not fit."""
        fill(arguments, self.fields)

    async def show(self, arguments: dict[str, Any]) -> str:
        """What would happen, in words. Empty if the tool has no preview."""
        if self.preview is None:
            return ""
        ready = fill(arguments, self.fields)
        if inspect.iscoroutinefunction(self.preview):
            return to_text(await self.preview(**ready))
        run = functools.partial(contextvars.copy_context().run, self.preview, **ready)
        return to_text(await asyncio.get_running_loop().run_in_executor(_threads, run))

    async def call(self, arguments: dict[str, Any]) -> Any:
        """Check the arguments and run the function."""
        ready = fill(arguments, self.fields)
        if self.is_async:
            work: Any = self.function(**ready)
        else:
            run = functools.partial(contextvars.copy_context().run, self.function, **ready)
            work = asyncio.get_running_loop().run_in_executor(_threads, run)
        if self.timeout is None:
            return await work
        try:
            return await asyncio.wait_for(work, self.timeout)
        except TimeoutError:
            raise TimeoutError(f"no answer within {self.timeout:g} seconds") from None


async def offer(function: Callable[..., Any], offers: dict[str, Any]) -> Any:
    """Call a function with what it asks for by name."""
    takes = inspect.signature(function).parameters
    every = any(p.kind is p.VAR_KEYWORD for p in takes.values())
    ready = offers if every else {name: offers[name] for name in takes if name in offers}
    if inspect.iscoroutinefunction(function):
        return await function(**ready)
    work = functools.partial(contextvars.copy_context().run, function, **ready)
    return await asyncio.get_running_loop().run_in_executor(_threads, work)


@overload
def tool(function: Callable[..., Any], /) -> Tool: ...
@overload
def tool(
    *,
    effect: Effect | None = ...,
    ask: bool | None = ...,
    name: str = ...,
    description: str = ...,
    timeout: float | None = ...,
    preview: Callable[..., Any] | None = ...,
    undo: Callable[..., Any] | None = ...,
    undo_within: float | str | None = ...,
    max_cost: float = ...,
    outside: bool = ...,
    sends: bool | None = ...,
    private: bool = ...,
    repeat: bool = ...,
    was_done: Callable[..., Any] | None = ...,
    db: Callable[[], Any] | None = ...,
) -> Callable[[Callable[..., Any]], Tool]: ...
def tool(function: Callable[..., Any] | None = None, /, **options: Any) -> Any:
    """Make a function available to agents.

    ``effect="read"`` says that it only looks things up. Without it, the
    agent asks before every call. ``ask=False`` allows a tool that changes
    things to run without asking. ``preview`` is a function with the same
    parameters that says what would happen, for the person who decides.
    ``undo`` is a function that takes it back. It gets the arguments that it
    names, and ``result``. ``undo_within="1h"`` says how long that works.
    ``max_cost`` is what one call can cost at most, in dollars, for limits.
    ``outside=True`` says that others can write what it returns, such as
    web pages and e-mails. See ``Agent(outside=...)``. ``sends`` says that
    its arguments go to others, which is so for tools from outside, and
    ``private=False`` that its result is no secret.

    For ``Agent(durable=True)``: ``repeat=True`` says that it may run again if
    the program died in the middle of it. ``was_done`` is a function that
    looks whether it was done. It gets the arguments that it names, and
    ``key``, which is ``call_id()``, and returns the result, or None if not.
    ``db`` is a function that opens a connection to your own database. The tool
    gets it as its first parameter ``db``, and what it writes there is written
    exactly once, also after a crash.
    """
    if function is not None:
        return Tool(function)
    return lambda f: Tool(f, **options)


def as_tools(items: Any) -> dict[str, Tool]:
    """Accept tools, plain functions and agents."""
    made: dict[str, Tool] = {}
    for item in items:
        if hasattr(item, "as_tool"):
            item = item.as_tool()
        elif not isinstance(item, Tool):
            if not callable(item):
                raise SurefootError(f"{item!r} is not a tool. Pass a function, a @tool or an Agent.")
            item = Tool(item)
        if item.name in made:
            raise SurefootError(f"Two tools are called {item.name!r}. Set name= on one of them.")
        made[item.name] = item
    return made
