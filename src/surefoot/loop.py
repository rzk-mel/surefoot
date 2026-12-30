"""One background event loop for the synchronous API.

Keeping it alive between calls lets connections to the model stay open, which
saves the handshake on every run. It also makes run() work inside notebooks.
"""

from __future__ import annotations

import asyncio
import functools
import os
import threading
from collections.abc import Callable, Coroutine
from concurrent.futures import Future
from typing import Any, ParamSpec, TypeVar

from .errors import SurefootError

P = ParamSpec("P")
T = TypeVar("T")
_lock = threading.Lock()
_loop: asyncio.AbstractEventLoop | None = None
_owner = (0, 0)  # process and thread


def background() -> asyncio.AbstractEventLoop:
    global _loop, _owner
    with _lock:
        if _loop is None or _owner[0] != os.getpid():  # a forked process needs its own
            _loop = asyncio.new_event_loop()
            thread = threading.Thread(target=_loop.run_forever, name="surefoot", daemon=True)
            thread.start()
            _owner = (os.getpid(), thread.ident or 0)
        return _loop


def check_outside(name: str = "run", instead: str = "await agent.arun(...)") -> None:
    """Waiting for the background loop inside of it would never end."""
    if _owner == (os.getpid(), threading.get_ident()):
        raise SurefootError(f"{name}() was called inside an async function. Use `{instead}` there.")


def submit(work: Coroutine[Any, Any, T]) -> Future[T]:
    return asyncio.run_coroutine_threadsafe(work, background())


def wait_for(work: Coroutine[Any, Any, T]) -> T:
    """Run it in the background loop until the end. Ctrl+C stops the work, too, and not only the waiting."""
    future = submit(work)
    try:
        return future.result()
    except BaseException:
        future.cancel()
        raise


def in_thread(work: Callable[P, T]) -> Callable[P, Coroutine[Any, Any, T]]:
    """The async form of a function that reads or writes files, so that other runs go on meanwhile."""

    @functools.wraps(work)
    async def later(*args: P.args, **kwargs: P.kwargs) -> T:
        return await asyncio.to_thread(work, *args, **kwargs)

    name = getattr(work, "__name__", "")
    later.__name__, later.__qualname__ = f"a{name}", getattr(work, "__qualname__", name).replace(name, f"a{name}")
    later.__doc__ = f"{name}() for async code."
    return later
