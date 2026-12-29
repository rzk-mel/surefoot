"""One background event loop for the synchronous API.

Keeping it alive between calls lets connections to the model stay open, which
saves the handshake on every run. It also makes run() work inside notebooks.
"""

from __future__ import annotations

import asyncio
import os
import threading
from collections.abc import Coroutine
from concurrent.futures import Future
from typing import Any, TypeVar

from .errors import SurefootError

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


def check_outside() -> None:
    """Waiting for the background loop inside of it would never end."""
    if _owner == (os.getpid(), threading.get_ident()):
        raise SurefootError("run() was called inside an async function. Use `await agent.arun(...)` there.")


def submit(work: Coroutine[Any, Any, T]) -> Future[T]:
    return asyncio.run_coroutine_threadsafe(work, background())
