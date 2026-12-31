"""Tools that come from somewhere else: MCP servers, web APIs, LangChain.

surefoot cannot see what they do, so each one asks first until you name it in
``read=``. What a server says about itself is not trusted.
"""

from __future__ import annotations

import asyncio
import inspect
import json
import os
import re
import warnings
from collections.abc import Awaitable, Callable, Iterable
from dataclasses import dataclass
from typing import Any
from weakref import WeakKeyDictionary

from .errors import SurefootError
from .loop import check_outside, submit
from .settings import project
from .tools import Tool

_WHO = "{} acts for each user, so it must know the user: agent.run(text, user=...)."
LOCK_FILE = "surefoot.lock"
_MOST = 128  # providers accept no more tools in one request


@dataclass(slots=True)
class Offer:
    """One tool as its source describes it."""

    name: str
    description: str
    schema: dict[str, Any]
    call: Callable[[dict[str, Any]], Awaitable[Any]]
    tags: tuple[str, ...] = ()  # other words for only= and read=
    once_for: float = 0  # seconds in which the service itself takes care that a repeated call does nothing twice
    was_done: Callable[..., Any] | None = None


class OutsideTool(Tool):
    """A tool whose function lives elsewhere. Its source checks the arguments."""

    def __init__(self, offer: Offer, name: str, reads: bool, timeout: float | None, source: str,
                 trusted: bool = False, source_of: Source | None = None, repeat: bool = False) -> None:  # fmt: skip
        self.offer, self.name, self.source = offer, name, source
        self.__name__, self.__doc__ = name, offer.description
        self.description, self.schema = offer.description, offer.schema
        self.effect = "read" if reads else None
        self.ask, self.timeout = not reads, timeout
        self.outside = self.sends = not trusted
        self.source_of = source_of
        self.repeat = repeat or bool(offer.once_for)
        self.once_for, self.was_done = 0 if repeat else offer.once_for, offer.was_done
        self.function, self.fields, self.is_async = self.__call__, {}, True

    def check(self, user: Any) -> None:
        if self.source_of is not None and self.source_of.as_user and user is None:
            raise SurefootError(_WHO.format(self.source))

    def valid(self, arguments: dict[str, Any]) -> None:
        """The source checks them itself."""

    def __call__(self, **arguments: Any) -> Any:
        check_outside()
        return submit(self.call(arguments)).result()

    async def call(self, arguments: dict[str, Any]) -> Any:
        if self.timeout is None:  # the source has its own limit
            return await self.offer.call(arguments)
        try:
            return await asyncio.wait_for(self.offer.call(arguments), self.timeout)
        except TimeoutError:
            raise TimeoutError(f"no answer from {self.source} within {self.timeout:g} seconds") from None


class Source:
    """Something that offers tools. They are fetched when an agent first runs."""

    as_user: Callable[[Any], Any] | None = None  # gives the token of the user that the agent works for
    trusted = False  # True if nobody outside can write what its tools return

    def __init__(
        self,
        label: str,
        name: str,
        only: Iterable[str] | None,
        read: Iterable[str],
        timeout: float | None,
        repeat: Iterable[str] = (),
    ) -> None:
        if isinstance(only, str) or isinstance(read, str) or isinstance(repeat, str):
            raise SurefootError("only=, read= and repeat= take a list of tool names.")
        self.label, self.name, self.timeout = name or label, name, timeout
        self.only, self.read = None if only is None else list(only), list(read)
        self.repeat = list(repeat)
        self._tools: list[Tool] | None = None
        self._busy: WeakKeyDictionary[asyncio.AbstractEventLoop, asyncio.Lock] = WeakKeyDictionary()

    async def offers(self) -> list[Offer]:
        """Ask the source what it has."""
        raise NotImplementedError

    async def tools(self) -> list[Tool]:
        """The tools an agent gets. They stay the same until the program ends."""
        async with self._busy.setdefault(asyncio.get_running_loop(), asyncio.Lock()):
            if self._tools is None:
                offers = _unlocked(self.label, self._choose(await self.offers()))
                self._tools = [self._tool(o) for o in offers]
            return self._tools

    def _choose(self, offers: list[Offer]) -> list[Offer]:
        names = {o.name for o in offers} | {t for o in offers for t in o.tags}
        for wanted in [*(self.only or ()), *self.read, *self.repeat]:
            if wanted not in names:
                some = ", ".join(sorted(o.name for o in offers)[:30]) or "none"
                raise SurefootError(f"{self.label} has no tool {wanted!r}. It has: {some}.")
        if self.only is not None:
            offers = [o for o in offers if o.name in self.only or set(o.tags) & set(self.only)]
        if len(offers) > _MOST:
            raise SurefootError(
                f"{self.label} has {len(offers)} tools, more than a model can take ({_MOST}). "
                "Choose some with only=[...]."
            )
        return offers

    def user(self) -> Any:
        """Who the current run works for, if this source needs to know it."""
        if self.as_user is None:
            return None
        from .wallet import current_user

        if (user := current_user()) is None:
            raise SurefootError(_WHO.format(self.label))
        return user

    async def token_of(self, user: Any, refused: str = "") -> str:
        """The token of a user. ``refused`` is one that the service did not accept, if the function wants to know."""
        assert self.as_user is not None  # noqa: S101
        takes = inspect.signature(self.as_user).parameters
        more = {"refused": refused} if refused and "refused" in takes else {}
        if inspect.iscoroutinefunction(self.as_user):
            token = await self.as_user(user, **more)
        else:
            token = await asyncio.to_thread(self.as_user, user, **more)
        if not token or not isinstance(token, str):
            raise SurefootError(f"There is no token of {user} for {self.label}.")
        return token

    def _tool(self, offer: Offer) -> Tool:
        reads, repeat = (bool({offer.name, *offer.tags} & set(names)) for names in (self.read, self.repeat))
        return OutsideTool(offer, plain_name(f"{self.name}_{offer.name}" if self.name else offer.name), reads,
                           self.timeout, self.label, self.trusted, self, repeat)  # fmt: skip

    def __repr__(self) -> str:
        return f"{type(self).__name__}({self.label})"


def plain_name(name: str) -> str:
    """Providers allow letters, digits, _ and -, at most 64 of them."""
    return re.sub(r"[^A-Za-z0-9_-]+", "_", name)[:64]


def secret(value: str) -> str:
    """``$NAME`` stands for an environment variable, so that keys stay out of the code."""

    def look(match: re.Match[str]) -> str:
        found = os.environ.get(match[1])
        if not found:
            raise SurefootError(f"{match[1]} is not set. Set it in your terminal: export {match[1]}=...")
        return found

    return re.sub(r"\$([A-Za-z_][A-Za-z0-9_]*)", look, value)


def headers_with(key: str, headers: dict[str, str] | None) -> dict[str, str]:
    made = {name: secret(value) for name, value in (headers or {}).items()}
    return {"Authorization": f"Bearer {secret(f'${key}')}", **made} if key else made


# -- surefoot.lock ---------------------------------------------------------


def _described(offers: Iterable[Offer]) -> dict[str, Any]:
    return {o.name: {"description": o.description, "parameters": o.schema} for o in offers}


def read_lock() -> dict[str, Any]:
    file = project() / LOCK_FILE
    if not file.is_file():
        return {}
    try:
        return dict(json.loads(file.read_text("utf-8")))
    except ValueError as error:
        raise SurefootError(f"{file} is damaged: {error}. Write it again with `surefoot lock`.") from None


def _unlocked(label: str, offers: list[Offer]) -> list[Offer]:
    """Compare with surefoot.lock: a tool must not change its meaning after somebody has looked at it."""
    known = read_lock().get(label)
    if known is None:
        return offers
    now = _described(offers)
    if changed := [n for n in now if n in known and json.loads(json.dumps(now[n])) != known[n]]:
        raise SurefootError(
            f"{label} has changed its tool {changed[0]!r} since you locked it. Run `surefoot lock <file>` and look at "
            f"the difference in {LOCK_FILE} before you accept it."
        )
    if new := [n for n in now if n not in known]:
        warnings.warn(f"{label} has new tools that are not in {LOCK_FILE}, so they are left out: {', '.join(new)}",
                      stacklevel=2)  # fmt: skip
    return [o for o in offers if o.name in known]


async def lock(sources: Iterable[Source]) -> dict[str, list[str]]:
    """Write what all sources offer now to surefoot.lock. Returns the changes by source."""
    before, after, changes = read_lock(), dict[str, Any](), dict[str, list[str]]()
    for source in dict.fromkeys(sources):
        if source.label in after:
            raise SurefootError(f"Two sources are called {source.label!r}. Set name= on one of them.")
        old = before.get(source.label, {})
        new = json.loads(json.dumps(_described(source._choose(await source.offers()))))
        after[source.label] = new
        changes[source.label] = [
            *(f"+ {n}" for n in new if n not in old),
            *(f"- {n}" for n in old if n not in new),
            *(f"~ {n}" for n in new if n in old and new[n] != old[n]),
        ]
    text = json.dumps(after, indent=2, ensure_ascii=False, sort_keys=True)
    _write(text + "\n")
    return changes


def _write(text: str) -> None:
    (project() / LOCK_FILE).write_text(text, "utf-8")
