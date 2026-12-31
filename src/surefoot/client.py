"""Use the agents behind `surefoot serve` from another Python program."""

from __future__ import annotations

import asyncio
import base64
import json
import queue
import secrets
import time
from collections.abc import AsyncIterator, Callable, Iterable, Iterator
from typing import Any
from urllib.parse import quote

from .errors import SurefootError
from .files import open_file
from .lines import lines_of
from .loop import check_outside, submit, wait_for

_SILENT = 45.0  # seconds; the server says something every 15
_SHORTEST, _LONGEST = 0.3, 5.0  # seconds between two tries
_FALLS = 5  # so often a connection may end in the middle of an answer


class ServerError(SurefootError):
    """The server said no. ``type`` is the reason in one word, such as ``limit`` or ``not_allowed``."""

    def __init__(self, status: int, type: str, message: str) -> None:
        super().__init__(message)
        self.status, self.type = status, type


class _Lost(Exception):
    """No answer, so nobody knows what has happened there."""

    def __init__(self, why: str, wait: float = 0, begun: bool = True, alive: bool = False) -> None:
        super().__init__(why)
        self.wait, self.begun, self.alive = wait, begun, alive


class Client:
    """The agents of a server.

    If an answer gets lost, it is asked for again by itself, with a key that keeps the server from doing it twice.

    Args:
        url: Where the server is: ``https://agents.example.com``.
        key: The key of a person or program, or a function that returns one, if it changes, such as a login token.
        user: For whom it asks, if the key may do that: ``API(services=[...])``.
        patience: Seconds in which it tries again if the server cannot be reached.
    """

    def __init__(
        self, url: str, key: str | Callable[[], str] = "", *, user: str = "", patience: float = 120
    ) -> None:  # fmt: skip
        if not url.startswith(("http://", "https://")):
            raise SurefootError(f"The address of a server begins with https://, not {url!r}.")
        self.url, self.key, self.user, self.patience = url.rstrip("/"), key, user, patience

    # -- running -----------------------------------------------------------

    def run(self, agent: str, input: Any, *, chat: str = "", files: Any = None, key: str = "") -> dict[str, Any]:
        """Ask, and wait for the answer: ``text``, ``output``, ``files``, ``sources``."""
        check_outside("run", "await client.arun(...)")
        return wait_for(self.arun(agent, input, chat=chat, files=files, key=key))

    async def arun(self, agent: str, input: Any, *, chat: str = "", files: Any = None, key: str = "") -> dict[str, Any]:
        """run() for async code."""
        # As a stream, because a silent connection is ended by many proxies after a minute.
        async for event in self.astream(agent, input, chat=chat, files=files, key=key):
            if event["type"] == "done":
                return {k: v for k, v in event.items() if k != "type"}
        raise SurefootError("The server has ended without an answer.")

    def stream(self, agent: str, input: Any, *, chat: str = "", files: Any = None,
               key: str = "") -> Iterator[dict[str, Any]]:  # fmt: skip
        """Events: ``{"type": "text", "text": ...}``, ``tool``, ``step``, ``approval``, and ``done`` at the end.

        ``{"type": "again"}`` means that the connection was lost, and that the answer now comes from its beginning.
        """
        check_outside("stream", "async for event in client.astream(...)")
        events: queue.SimpleQueue[Any] = queue.SimpleQueue()

        async def go() -> None:
            async for event in self.astream(agent, input, chat=chat, files=files, key=key):
                events.put(event)

        work = submit(go())
        work.add_done_callback(lambda _: events.put(None))
        try:
            while (event := events.get()) is not None:
                yield event
        finally:
            work.cancel()
        work.result()

    async def astream(self, agent: str, input: Any, *, chat: str = "", files: Any = None,
                      key: str = "") -> AsyncIterator[dict[str, Any]]:  # fmt: skip
        """stream() for async code."""
        # The key makes it safe to send it again.
        body = self._body(input, files) | {"stream": True, "key": key or secrets.token_hex(16)}
        body |= {"chat": chat} if chat else {}
        path, tries = f"/agents/{quote(agent, safe='')}/runs", _Tries(self.patience, True)
        while True:
            seen = told = False
            try:
                async for event in self._events(path, body):
                    seen, told = True, told or event["type"] == "text"
                    yield event
                    if event["type"] == "done":
                        return
                raise _Lost("The connection ended before the answer.")
            except _Lost as error:
                await tries.wait(error, seen)
            if told:
                yield {"type": "again"}

    # -- jobs --------------------------------------------------------------

    def later(self, agent: str, input: Any, *, delay: float | str | None = None, at: str = "", files: Any = None,
              key: str = "") -> dict[str, Any]:  # fmt: skip
        """Let it be done later, and get the job at once. ``client.job(job["id"])`` tells how it stands."""
        check_outside("later", "await client.alater(...)")
        return wait_for(self.alater(agent, input, delay=delay, at=at, files=files, key=key))

    async def alater(self, agent: str, input: Any, *, delay: float | str | None = None, at: str = "", files: Any = None,
                     key: str = "") -> dict[str, Any]:  # fmt: skip
        """later() for async code."""
        body = self._body(input, files) | {"key": key or secrets.token_hex(16)}
        body |= {k: v for k, v in (("delay", delay), ("at", at)) if v}
        return await self._ask("POST", f"/agents/{quote(agent, safe='')}/jobs", body)

    def job(self, id: str, *, wait: float = 0) -> dict[str, Any]:
        """How a job stands. With ``wait``, the answer comes when it is over, or after so many seconds."""
        check_outside("job", "await client.ajob(...)")
        return wait_for(self.ajob(id, wait=wait))

    async def ajob(self, id: str, *, wait: float = 0) -> dict[str, Any]:
        """job() for async code."""
        until, pause = time.monotonic() + wait, 0.2
        while True:
            job = await self._ask("GET", f"/jobs/{quote(id, safe='')}")
            left = until - time.monotonic()
            if job["status"] in ("done", "failed", "cancelled", "doubt") or left <= 0:
                return job
            await asyncio.sleep(min(pause, left))
            pause = min(pause * 1.5, 5)

    def cancel(self, id: str) -> dict[str, Any]:
        """Do not do a job, or stop it."""
        check_outside("cancel", "await client.acancel(...)")
        return wait_for(self.acancel(id))

    async def acancel(self, id: str) -> dict[str, Any]:
        """cancel() for async code."""
        return await self._ask("DELETE", f"/jobs/{quote(id, safe='')}")

    # -- chats and approvals -----------------------------------------------

    def messages(self, agent: str, chat: str) -> list[dict[str, Any]]:
        """What was said in a chat."""
        check_outside("messages", "await client.amessages(...)")
        return wait_for(self.amessages(agent, chat))

    async def amessages(self, agent: str, chat: str) -> list[dict[str, Any]]:
        """messages() for async code."""
        found = await self._ask("GET", f"/agents/{quote(agent, safe='')}/chats/{quote(chat, safe='')}")
        return list(found["messages"])

    def forget(self, agent: str, chat: str) -> bool:
        """Delete a chat."""
        check_outside("forget", "await client.aforget(...)")
        return wait_for(self.aforget(agent, chat))

    async def aforget(self, agent: str, chat: str) -> bool:
        """forget() for async code."""
        path = f"/agents/{quote(agent, safe='')}/chats/{quote(chat, safe='')}"
        return bool((await self._ask("DELETE", path))["deleted"])

    def waiting(self) -> list[dict[str, Any]]:
        """The requests for approval that wait for the person of this key."""
        check_outside("waiting", "await client.awaiting(...)")
        return wait_for(self.awaiting())

    async def awaiting(self) -> list[dict[str, Any]]:
        """waiting() for async code."""
        return list((await self._ask("GET", "/approvals"))["approvals"])

    def decide(
        self, id: str, yes: bool, *, reason: str = "", arguments: dict[str, Any] | None = None
    ) -> dict[str, Any]:
        """Say yes or no to one of them, or yes with other arguments."""
        check_outside("decide", "await client.adecide(...)")
        return wait_for(self.adecide(id, yes, reason=reason, arguments=arguments))

    async def adecide(self, id: str, yes: bool, *, reason: str = "",
                      arguments: dict[str, Any] | None = None) -> dict[str, Any]:  # fmt: skip
        """decide() for async code."""
        body = {"yes": yes, "reason": reason, "arguments": arguments}
        return await self._ask("POST", f"/approvals/{quote(id, safe='')}", body, again=False)

    def doubts(self) -> list[dict[str, Any]]:
        """What waits because a server has died in the middle of it, for ``API(deciders=[...])``."""
        check_outside("doubts", "await client.adoubts(...)")
        return wait_for(self.adoubts())

    async def adoubts(self) -> list[dict[str, Any]]:
        """doubts() for async code."""
        return list((await self._ask("GET", "/doubts"))["doubts"])

    def answer(self, doubt: dict[str, Any], answer: str, **result: Any) -> dict[str, Any]:
        """Say about one of them that it was "done", to do it "again", or to "stop". ``result=`` is what it returned."""
        check_outside("answer", "await client.aanswer(...)")
        return wait_for(self.aanswer(doubt, answer, **result))

    async def aanswer(self, doubt: dict[str, Any], answer: str, **result: Any) -> dict[str, Any]:
        """answer() for async code."""
        body = {"answer": answer, "key": doubt["key"], **result}
        return await self._ask("POST", f"/doubts/{quote(doubt['id'], safe='')}", body, again=False)

    # -- the connection ----------------------------------------------------

    def _body(self, given: Any, files: Any) -> dict[str, Any]:
        body: dict[str, Any] = {"input": given}
        if self.user:
            body["user"] = self.user
        if files:
            listed = files if isinstance(files, Iterable) and not isinstance(files, str | bytes) else [files]
            opened = map(open_file, listed)
            body["files"] = [{"name": f.name, "data": base64.b64encode(f.data).decode()} for f in opened]
        return body

    async def _headers(self) -> dict[str, str]:
        key = self.key if isinstance(self.key, str) else await asyncio.to_thread(self.key)
        return {"Authorization": f"Bearer {key}"} if key else {}

    async def _ask(
        self, method: str, path: str, body: dict[str, Any] | None = None, again: bool = True
    ) -> dict[str, Any]:
        import httpx

        from .models.base import _client

        tries = _Tries(self.patience, again)
        more: dict[str, Any] = (
            {"json": body} if body is not None else {"params": {"user": self.user} if self.user else {}}
        )
        while True:
            try:
                try:
                    answer = await _client().request(
                        method, self.url + path, headers=await self._headers(), timeout=_SILENT, **more
                    )
                except httpx.TransportError as error:
                    raise _Lost(f"{error!r}", begun=not isinstance(error, httpx.ConnectError)) from None
                if answer.status_code >= 300:
                    raise _wrong(answer.status_code, answer.content, answer.headers.get("retry-after", ""))
                return dict(answer.json())
            except _Lost as error:
                await tries.wait(error)

    async def _events(self, path: str, body: dict[str, Any]) -> AsyncIterator[dict[str, Any]]:
        import httpx

        from .models.base import _client

        limits = httpx.Timeout(_SILENT, connect=10)
        try:
            async with _client().stream(
                "POST", self.url + path, json=body, headers=await self._headers(), timeout=limits
            ) as answer:
                if answer.status_code >= 300:
                    raise _wrong(answer.status_code, await answer.aread(), answer.headers.get("retry-after", ""))
                kind = ""
                async for line in lines_of(answer):
                    if line.startswith("event: "):
                        kind = line[7:]
                    elif line.startswith("data: "):
                        data = json.loads(line[6:])
                        if kind == "error":
                            raise _wrong(_STATUS.get(data["type"], 500), json.dumps({"error": data}).encode(), "")
                        yield {"type": kind, **data}
        except httpx.TransportError as error:
            raise _Lost(f"{error!r}", begun=not isinstance(error, httpx.ConnectError)) from None


_STATUS = {"busy": 503, "restart": 503, "unsure": 409, "limit": 429, "model": 502, "stopped": 503, "file": 400}
_LATER = ("busy", "restart")  # the server itself says that it can be sent again


def _wrong(status: int, content: bytes, wait: str) -> Exception:
    try:
        found = json.loads(content)["error"]
        kind, message = str(found["type"]), str(found["message"])
    except (ValueError, KeyError, TypeError):
        text = content[:200].decode("utf-8", "replace")
        if status in (502, 503, 504):  # from a proxy: the server is away for a moment
            return _Lost(f"{status}: {text}")
        return ServerError(status, "unknown", f"The server answered {status}: {text}")
    if kind in _LATER:  # "busy" is said before anything has begun
        return _Lost(message, float(wait) if wait.isdigit() else 0, begun=kind == "restart", alive=status == 409)
    return ServerError(status, kind, message)


class _Tries:
    """When to try again, and when to give up."""

    def __init__(self, patience: float, safe: bool) -> None:
        self.patience, self.safe = patience, safe
        self.first = self.last = 0.0
        self.pause, self.falls = _SHORTEST, 0

    async def wait(self, error: _Lost, seen: bool = False) -> None:
        """``seen`` if the server had begun with the answer."""
        if not self.safe and error.begun:
            raise SurefootError(
                f"The answer got lost ({error}), and nobody knows what was done. Look before you do it again."
            ) from None
        now = time.monotonic()
        if not self.first or (seen and now - self.last > self.patience):  # all was well for a long time
            self.first, self.pause = now, _SHORTEST
        self.last = now
        self.falls += seen
        # There is more reason to wait while the server is at work on it. But what ends it each time ends it again.
        if now - self.first > self.patience * (10 if error.alive else 1) or self.falls > _FALLS:
            raise SurefootError(f"The server gives no answer: {error}") from None
        await asyncio.sleep(min(max(error.wait, self.pause * (0.7 + secrets.randbelow(60) / 100)), _LONGEST))
        self.pause *= 1.7
