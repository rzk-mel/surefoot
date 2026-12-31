"""Use the tools of an MCP server.

Speaks the protocol without sessions (2026-07-28) and falls back to the older
one with a handshake. Both work with a program on this computer (stdio) and
with an address (Streamable HTTP).
"""

from __future__ import annotations

import asyncio
import atexit
import base64
import contextlib
import contextvars
import itertools
import json
import os
import re
import shlex
import shutil
import time
import warnings
from collections import deque
from collections.abc import AsyncIterator, Awaitable, Callable, Coroutine, Iterable
from functools import partial
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit
from weakref import WeakKeyDictionary

from . import __version__, engine, questions
from .errors import BadValue, SurefootError
from .files import File, Handed
from .lines import lines_of
from .login import challenge, needs_more, token_for
from .models.base import _client
from .outside import Offer, Source, headers_with, secret
from .questions import check, question_from

MODERN = "2026-07-28"
LEGACY = ("2025-11-25", "2025-06-18", "2025-03-26", "2024-11-05")
_META = "io.modelcontextprotocol/"
_ME = {"name": "surefoot", "version": __version__}
_ASK = "elicitation/create"
_USERS = 500  # connections that are kept, one for each user
_ROUNDS = 10  # questions during one call
_OPEN_FIRST = -32042  # how the version of November 2025 asks to open a page
_CAN: dict[str, Any] = {"elicitation": {"form": {}, "url": {}}}
_MODERN_ERRORS = (-32020, -32021, -32022)
_PATIENCE = 5  # seconds until an old handshake is tried too
_LINE = 64 * 1024 * 1024  # the longest message from a program
# A program gets these, to find things and to reach the network, and what you name in env=. Not your other keys.
_SAFE_ENV = [
    "HOME",
    "LOGNAME",
    "PATH",
    "SHELL",
    "TERM",
    "USER",
    "LANG",
    "LC_ALL",
    "TMPDIR",
    "APPDATA",
    "COMSPEC",
    "HOMEDRIVE",
    "HOMEPATH",
    "LOCALAPPDATA",
    "PATHEXT",
    "PROCESSOR_ARCHITECTURE",
    "PROGRAMDATA",
    "PROGRAMFILES",
    "PROGRAMFILES(X86)",
    "PROGRAMW6432",
    "SYSTEMDRIVE",
    "SYSTEMROOT",
    "TEMP",
    "TMP",
    "USERNAME",
    "USERPROFILE",
    "WINDIR",
    "HTTP_PROXY",
    "HTTPS_PROXY",
    "NO_PROXY",
    "http_proxy",
    "https_proxy",
    "no_proxy",
    "SSL_CERT_FILE",
    "SSL_CERT_DIR",
    "NODE_EXTRA_CA_CERTS",
    "REQUESTS_CA_BUNDLE",
]


class Refused(Exception):
    """An error in the protocol, not in a tool."""

    def __init__(self, code: int, message: str, data: Any = None) -> None:
        super().__init__(message)
        self.code, self.data = code, data


class MCP(Source):
    """The tools of an MCP server, for ``Agent(tools=[MCP(...)])``.

    Args:
        target: The address of a server, or the command that starts one, such as ``"npx -y some-server"``.
        name: A short name that goes in front of every tool name. Needed if two servers have tools with equal names.
        key: The name of the environment variable with the key for a server with an address.
        headers: More headers. ``"$NAME"`` inside a value is replaced by that environment variable.
        client_id: For servers that need a login and only accept programs that were registered by hand.
        client_secret: The name of the environment variable with the secret that belongs to ``client_id``.
        env: Environment variables that a started program may see, as names or as name and value.
        only: Use just these tools.
        read: Tools that only look things up. All others ask before they run.
        repeat: Tools that do no harm if they run twice. See ``Agent(durable=True)``.
        timeout: Seconds for one call.
        as_user: Gets the user and returns the token of that user, so that the service sees who it is and allows only
            what this person may do: ``as_user=Wallet().of("crm")``, or a function of your own.
        trusted: Nobody outside can write what it returns. See ``Agent(outside=...)``.
    """

    def __init__(
        self,
        target: str | list[str],
        *,
        name: str = "",
        key: str = "",
        headers: dict[str, str] | None = None,
        client_id: str = "",
        client_secret: str = "",
        env: Iterable[str] | dict[str, str] = (),
        only: Iterable[str] | None = None,
        read: Iterable[str] = (),
        repeat: Iterable[str] = (),
        timeout: float = 60,
        trusted: bool = False,
        as_user: Callable[[Any], Any] | None = None,
    ) -> None:
        self.trusted, self.as_user = trusted, as_user
        self.url = target if isinstance(target, str) and re.match(r"https?://", target) else ""
        self.command = [] if self.url else _split(target)
        if not self.url and not self.command:
            raise SurefootError("MCP needs an address (https://...) or a command.")
        if self.command and (key or headers):
            raise SurefootError("key= and headers= are for servers with an address. Use env= for a command.")
        if as_user and (key or self.command or "authorization" in {h.lower() for h in headers or {}}):
            raise SurefootError("as_user= is for servers with an address, and goes without key= and Authorization.")
        self.key, self.headers, self.env = key, headers, env
        self.client_id, self._client_secret = client_id, client_secret
        self._links: WeakKeyDictionary[asyncio.AbstractEventLoop, dict[str, _Link]] = WeakKeyDictionary()
        self.limit = timeout  # not the timeout of the tool, because that would count the time of a person
        super().__init__(_label(self.url, self.command), name, only, read, None, repeat)

    async def _link(self) -> _Link:
        links = self._links.setdefault(asyncio.get_running_loop(), {})
        user = self.user()
        name = "" if user is None else str(user)  # every user has a connection of their own
        link = links.pop(name, None)
        if link is None or link.closed:
            link = _Http(self, user) if self.url else _Program(self)
        links[name] = link  # the newest is last
        if len(links) > _USERS:
            links.pop(next(iter(links))).close()
        await link.ready()
        return link

    async def offers(self) -> list[Offer]:
        link = await self._link()
        found: list[dict[str, Any]] = []
        cursor: dict[str, Any] = {}
        for _ in range(100):
            page = await self._soon(link.ask("tools/list", cursor))
            found += page.get("tools", [])
            if not page.get("nextCursor"):
                break
            cursor = {"cursor": page["nextCursor"]}
        made = []
        for tool in found:
            try:
                link.mirrored[tool["name"]] = _mirrored(tool.get("inputSchema") or {}) if self.url else {}
            except BadValue as error:
                warnings.warn(f"{self.label}: tool {tool['name']!r} is left out: {error}", stacklevel=2)
                continue
            schema = {k: v for k, v in (tool.get("inputSchema") or {}).items() if k != "$schema"}
            schema = {"type": "object", "properties": {}} | schema
            made.append(Offer(tool["name"], tool.get("description") or tool.get("title") or "", schema,
                              partial(self._call, tool["name"])))  # fmt: skip
        return made

    async def _soon(self, work: Awaitable[Any]) -> Any:
        """For everything but the calls themselves, which have their own limit."""
        limit = self.limit
        try:
            return await asyncio.wait_for(work, limit)
        except TimeoutError:
            raise SurefootError(f"{self.label} did not answer within {limit:g} seconds.") from None
        except Refused as error:
            raise SurefootError(f"{self.label} cannot be used: {error}") from None

    async def _call(self, name: str, arguments: dict[str, Any]) -> Any:
        link = await self._link()
        if name not in link.mirrored and self.url:
            await self.offers()  # a new connection has to learn the headers again
        params = {"name": name, "arguments": arguments}
        more: dict[str, Any] = {}
        for _ in range(_ROUNDS):
            try:
                result = await self._timed(link, link.ask("tools/call", {**params, **more}))
            except Refused as error:
                if error.code != _OPEN_FIRST or not isinstance(error.data, dict):
                    raise BadValue(f"{self.label} refused the call: {error}") from None
                pages = {str(i): {"method": _ASK, "params": {"mode": "url", **p}}
                         for i, p in enumerate(error.data.get("elicitations") or ())}  # fmt: skip
                if any(a["action"] != "accept" for a in (await self._answers(pages)).values()):
                    raise BadValue(
                        f"{self.label} needs a page to be opened first, and the user did not want it"
                    ) from None
                continue
            if result.get("resultType") != "input_required":
                break
            wanted = result.get("inputRequests") or {}
            more = {"inputResponses": await self._answers(wanted)} if wanted else {}
            if "requestState" in result:
                more["requestState"] = result["requestState"]
            if not wanted:
                await asyncio.sleep(0.5)
        else:
            raise BadValue(f"{self.label} keeps asking, so surefoot gave up after {_ROUNDS} rounds")
        text = _text(result)
        if result.get("isError"):
            raise BadValue(text or "the tool failed without a message")
        if pictures := _pictures(result):
            names = ", ".join(p.name for p in pictures)
            return Handed(text or f"The tool returned: {names}", pictures)
        return text

    async def _timed(self, link: _Link, work: Coroutine[Any, Any, Any]) -> Any:
        """The limit for one call. Time that a person needs for an answer does not count."""
        task, used = asyncio.ensure_future(work), 0.0
        try:
            while not task.done():
                started = time.monotonic()
                await asyncio.wait([task], timeout=max(0.05, min(1, self.limit - used)))
                used += 0 if link.asking else time.monotonic() - started
                if used >= self.limit and not task.done():
                    raise TimeoutError(f"no answer from {self.label} within {self.limit:g} seconds")
            return task.result()
        finally:
            task.cancel()

    async def _answers(self, wanted: dict[str, Any]) -> dict[str, Any]:
        return {key: await self._answer(one) for key, one in wanted.items()}

    async def _answer(self, wanted: dict[str, Any]) -> dict[str, Any]:
        """Ask the user what the server wants to know."""
        if wanted.get("method") != _ASK:
            raise BadValue(f"{self.label} wants {wanted.get('method')!r} from surefoot, which it does not do")
        run = engine.current.get()
        question = question_from(self.label, wanted.get("params") or {}, run.id if run else "")
        if run:
            run.tell("question", question.text, self.label, question)
        given = None if engine.alone.get() else await questions.answerer(question)
        action = "cancel" if given is None else "decline" if given is False else "accept"
        if run:
            run.note("question", self.label, {"text": question.text, "url": question.url, "answer": action})
        if action != "accept" or question.url:
            return {"action": action}
        return {"action": action, "content": check(question, given if isinstance(given, dict) else {})}

    def secret(self) -> str:
        return secret(f"${self._client_secret}") if self._client_secret else ""

    async def knock(self) -> dict[str, str] | None:
        """What a server says about its login. None if it needs none."""
        return await _Http(self).knock()

    def close(self) -> None:
        """Stop the program. The next use starts it again."""
        for loop, links in list(self._links.items()):
            for link in list(links.values()):
                loop.call_soon_threadsafe(link.close)


def _split(target: str | list[str]) -> list[str]:
    if not isinstance(target, str):
        return list(target)
    if os.name != "nt":
        return shlex.split(target)
    return [part.strip('"') for part in shlex.split(target, posix=False)]  # keeps the \ in paths


def _label(url: str, command: list[str]) -> str:
    """A readable name without secrets, because it is written to surefoot.lock."""
    if url:
        parts = urlsplit(url)
        return f"{parts.hostname}{f':{parts.port}' if parts.port else ''}{parts.path}"
    starters = ("npx", "uvx", "uv", "run", "node", "python", "python3", "docker", "tool", "bunx", "pipx")
    if "-c" in command:
        return re.split(r"[\\/]", command[0])[-1]  # what follows is a program, not a name
    words = [w for w in command if not w.startswith("-")]
    telling = [w for w in words if re.split(r"[\\/]", w)[-1].removesuffix(".exe") not in starters]
    word = (telling or words or command)[0]
    return re.split(r"[\\/]", word)[-1] if re.match(r"[./\\~]|[A-Za-z]:", word) else word


def _pictures(result: dict[str, Any]) -> list[File]:
    found = [c for c in result.get("content") or () if c.get("type") == "image" and c.get("data")]
    made = [File(base64.b64decode(c["data"]), type=str(c.get("mimeType", ""))) for c in found]
    for i, file in enumerate(made, 1):
        file.name = f"picture-{i}{Path(file.key).suffix}"
    return made


def _text(result: dict[str, Any]) -> str:
    parts = []
    for item in result.get("content") or ():
        kind = item.get("type")
        if kind == "text":
            parts.append(item.get("text", ""))
        elif kind == "resource" and "text" in item.get("resource", {}):
            parts.append(item["resource"]["text"])
        elif kind == "image" and item.get("data"):
            pass  # handed over as a file
        elif kind == "resource_link":
            parts.append(f"[{item.get('name', 'link')}: {item.get('uri')}]")
        else:
            parts.append(f"[{kind} that cannot be shown as text]")
    if not parts and "structuredContent" in result:
        return json.dumps(result["structuredContent"], ensure_ascii=False)
    return "\n".join(parts)


def _mirrored(schema: dict[str, Any]) -> dict[str, tuple[str, ...]]:
    """Header names and the arguments they repeat, from x-mcp-header."""
    found: dict[str, tuple[str, ...]] = {}
    allowed = 0

    def walk(node: Any, path: tuple[str, ...]) -> None:
        nonlocal allowed
        for name, part in (node.get("properties") or {}).items() if isinstance(node, dict) else ():
            if not isinstance(part, dict):
                continue
            if "x-mcp-header" in part:
                allowed += 1
                header = part["x-mcp-header"]
                if not isinstance(header, str) or not re.fullmatch(r"[!#$%&'*+.^_`|~0-9A-Za-z-]+", header):
                    raise BadValue(f"the header name {header!r} is not valid")
                if part.get("type") not in ("string", "integer", "boolean"):
                    raise BadValue(f"the header {header!r} is on a value that cannot be a header")
                if header.lower() in (h.lower() for h in found):
                    raise BadValue(f"two values want the header {header!r}")
                found[header] = (*path, name)
            walk(part, (*path, name))

    walk(schema, ())
    if json.dumps(schema).count('"x-mcp-header":') != allowed:
        raise BadValue("x-mcp-header is used in a place where it is not allowed")
    return found


def _header(value: Any) -> str:
    text = str(value).lower() if isinstance(value, bool) else str(value)
    odd = not re.fullmatch(r"[\x20-\x7e\t]*", text) or text != text.strip() or re.fullmatch(r"=\?base64\?.*\?=", text)
    return f"=?base64?{base64.b64encode(text.encode()).decode()}?=" if odd else text


class _Link:
    """A connection to a server, in one event loop."""

    def __init__(self, source: MCP) -> None:
        self.source, self.closed, self.modern = source, False, True
        self.ids = itertools.count(1)
        self.version = MODERN
        self.mirrored: dict[str, dict[str, tuple[str, ...]]] = {}
        self._starting: asyncio.Task[None] | None = None
        self.asking = 0  # questions that wait for a person
        self.calls: dict[Any, contextvars.Context] = {}  # tool calls on their way, with the run they belong to

    async def ready(self) -> None:
        if self._starting is None:
            self._starting = asyncio.ensure_future(self.start())
        try:
            await asyncio.shield(self._starting)
        except (Refused, OSError) as error:
            self.close()
            raise SurefootError(f"{self.source.label} cannot be used: {error}") from None
        except SurefootError:
            self.close()
            raise

    async def start(self) -> None:
        raise NotImplementedError

    async def send(self, message: dict[str, Any]) -> dict[str, Any]:
        """Send a request and wait for its result."""
        raise NotImplementedError

    async def tell(self, message: dict[str, Any]) -> None:
        raise NotImplementedError

    def close(self) -> None:
        self.closed = True

    async def ask(self, method: str, params: dict[str, Any]) -> dict[str, Any]:
        if self.modern:
            about = {"protocolVersion": MODERN, "clientInfo": _ME, "clientCapabilities": _CAN}
            params = {**params, "_meta": {_META + k: v for k, v in about.items()}}
        id = next(self.ids)
        if method == "tools/call":
            self.calls[id] = contextvars.copy_context()
        try:
            return await self.send({"jsonrpc": "2.0", "id": id, "method": method, "params": params})
        finally:
            self.calls.pop(id, None)

    def asked(self, message: dict[str, Any]) -> asyncio.Task[None]:
        """An old server asks something in the middle of a call. It does not say in which one, so take the newest."""
        context = next(reversed(self.calls.values()), None) or contextvars.copy_context()
        return asyncio.create_task(self._reply(message), context=context)

    async def _reply(self, message: dict[str, Any]) -> None:
        answer: dict[str, Any] = {"jsonrpc": "2.0", "id": message["id"]}
        self.asking += 1
        try:
            if message["method"] == "ping":
                answer["result"] = {}
            elif message["method"] == _ASK and self.calls:
                answer["result"] = await self.source._answer(message)
            else:
                answer["error"] = {"code": -32601, "message": "not supported"}
        except BadValue as error:
            answer["error"] = {"code": -32602, "message": str(error)}
        finally:
            self.asking -= 1
        with contextlib.suppress(Refused, SurefootError):
            await self.tell(answer)

    async def shake_hands(self) -> None:
        """The way in for servers from before July 2026."""
        self.modern, self.version = False, LEGACY[0]
        answer = await self.ask("initialize", {"protocolVersion": LEGACY[0], "capabilities": _CAN, "clientInfo": _ME})
        self.version = answer.get("protocolVersion", "")
        if self.version not in LEGACY:
            raise Refused(0, f"it speaks version {self.version!r} of the protocol, which surefoot does not know")
        await self.tell({"jsonrpc": "2.0", "method": "notifications/initialized"})


def _speaks_modern(error: Refused) -> bool:
    """Is this answer from a new server, so that an old handshake would not help?"""
    if error.code not in _MODERN_ERRORS:
        return False
    supported = error.data.get("supported", []) if isinstance(error.data, dict) else []
    return not set(supported) & set(LEGACY)


def _result(message: dict[str, Any]) -> dict[str, Any]:
    if error := message.get("error"):
        raise Refused(error.get("code", 0), str(error.get("message", "unknown error")), error.get("data"))
    result = message.get("result")
    return result if isinstance(result, dict) else {}


class _Program(_Link):
    """A server that surefoot starts. Messages are lines on its standard streams."""

    process: asyncio.subprocess.Process

    def __init__(self, source: MCP) -> None:
        super().__init__(source)
        self.waiting: dict[Any, asyncio.Future[dict[str, Any]]] = {}
        self.errors: deque[str] = deque(maxlen=15)
        self.jobs: list[asyncio.Task[None]] = []

    async def start(self) -> None:
        command = self.source.command
        program = shutil.which(command[0])
        if not program:
            raise SurefootError(f"The command {command[0]!r} for {self.source.label} is not installed.")
        env = {k: os.environ[k] for k in _SAFE_ENV if k in os.environ}
        wanted = self.source.env
        env |= {k: secret(v) for k, v in wanted.items()} if isinstance(wanted, dict) else {
            k: secret(f"${k}") for k in wanted
        }  # fmt: skip
        pipe = asyncio.subprocess.PIPE
        self.process = await asyncio.create_subprocess_exec(
            program, *command[1:], stdin=pipe, stdout=pipe, stderr=pipe, env=env, limit=_LINE
        )
        _running.add(self.process)
        self.jobs = [asyncio.ensure_future(self._read()), asyncio.ensure_future(self._collect_errors())]
        probe = asyncio.ensure_future(self.ask("server/discover", {}))
        try:
            await asyncio.wait([probe], timeout=_PATIENCE)
            if not probe.done():  # slow to start, or an old server that ignores what it does not know
                await self._race(probe)
                return
            found = probe.result()
            if MODERN not in found.get("supportedVersions", []):
                await self.shake_hands()
        except Refused as error:
            if self.closed or _speaks_modern(error):
                raise
            await self.shake_hands()
        finally:
            probe.cancel()

    async def _race(self, probe: asyncio.Future[dict[str, Any]]) -> None:
        shake = asyncio.ensure_future(self.shake_hands())
        try:
            limit = max(self.source.limit, 60)  # the first start may have to download the program
            both: list[asyncio.Future[Any]] = [probe, shake]
            await asyncio.wait(both, timeout=limit, return_when=asyncio.FIRST_COMPLETED)
            if probe.done() and not probe.exception() and MODERN in probe.result().get("supportedVersions", []):
                self.modern, self.version = True, MODERN
                return
            if not probe.done() and not shake.done():
                raise SurefootError(f"{self.source.label} did not answer within {limit:g} seconds.{self._said()}")
            await asyncio.wait_for(shake, limit)
        finally:
            shake.cancel()
            await asyncio.wait([shake])
            if not shake.cancelled():
                shake.exception()  # seen, so that asyncio does not print it

    async def _read(self) -> None:
        stream = self.process.stdout
        with contextlib.suppress(ValueError, OSError):  # ValueError: a line longer than the limit
            while stream and (line := await stream.readline()):
                try:
                    message = json.loads(line)
                except ValueError:
                    continue  # some programs print other things too
                for one in message if isinstance(message, list) else [message]:
                    if isinstance(one, dict):
                        await self._take(one)
        self.close()

    async def _take(self, message: dict[str, Any]) -> None:
        if "method" not in message:
            future = self.waiting.get(message.get("id"))
            if future and not future.done():
                future.set_result(message)
        elif "id" in message:
            task = self.asked(message)
            self.jobs.append(task)
            task.add_done_callback(self.jobs.remove)

    async def _collect_errors(self) -> None:
        stream = self.process.stderr
        while stream and (piece := await stream.read(4096)):
            self.errors.extend(piece.decode("utf-8", "replace").splitlines())

    def _said(self) -> str:
        text = "\n".join(self.errors).strip()
        return f" It said:\n{text[-1500:]}" if text else ""

    async def tell(self, message: dict[str, Any]) -> None:
        if self.process.stdin is None or self.closed:
            raise Refused(0, "the program has ended." + self._said())
        self.process.stdin.write(json.dumps(message, ensure_ascii=False).encode() + b"\n")
        with contextlib.suppress(ConnectionError):  # _read notices the end
            await self.process.stdin.drain()

    async def send(self, message: dict[str, Any]) -> dict[str, Any]:
        future: asyncio.Future[dict[str, Any]] = asyncio.get_running_loop().create_future()
        self.waiting[message["id"]] = future
        try:
            await self.tell(message)
            return _result(await future)
        except asyncio.CancelledError:
            if not self.closed and message["method"] == "tools/call":
                about = {"requestId": message["id"]}
                with contextlib.suppress(Refused):
                    await self.tell({"jsonrpc": "2.0", "method": "notifications/cancelled", "params": about})
            raise
        finally:
            del self.waiting[message["id"]]

    def close(self) -> None:
        if self.closed:
            return
        super().close()
        asyncio.ensure_future(self._end())  # noqa: RUF006

    async def _end(self) -> None:
        if not hasattr(self, "process"):
            return
        if self.process.stdin:
            self.process.stdin.close()  # asks the program to end
        try:
            await asyncio.wait_for(self.process.wait(), 2)
        except TimeoutError:
            _stop(self.process)
            await self.process.wait()
        with contextlib.suppress(TimeoutError):  # the last words of the program
            await asyncio.wait_for(asyncio.wait(self.jobs[1:2]), 1)
        _running.discard(self.process)
        for future in self.waiting.values():
            if not future.done():
                gone = {"error": {"code": 0, "message": "the program has ended." + self._said()}}
                future.set_result(gone)


_running: set[asyncio.subprocess.Process] = set()


def _stop(process: asyncio.subprocess.Process) -> None:
    with contextlib.suppress(ProcessLookupError, OSError):
        process.kill()


@atexit.register
def _stop_all() -> None:
    for process in list(_running):
        _stop(process)


class _Http(_Link):
    """A server with an address. Every message is one POST request."""

    session = ""

    def __init__(self, source: MCP, user: Any = None) -> None:
        super().__init__(source)
        self.user = user
        self.renewing = asyncio.Lock()
        self.replies: set[asyncio.Task[None]] = set()
        own = {name.lower() for name in source.headers or {}}
        self.logs_in = not source.key and "authorization" not in own

    async def knock(self) -> dict[str, str] | None:
        import httpx

        about = {_META + "protocolVersion": MODERN, _META + "clientInfo": _ME, _META + "clientCapabilities": _CAN}
        message = {"jsonrpc": "2.0", "id": 1, "method": "server/discover", "params": {"_meta": about}}
        try:
            response = await _client().post(
                self.source.url, json=message, headers=self._headers(message), timeout=self.source.limit
            )
        except httpx.HTTPError as error:
            raise SurefootError(f"{self.source.label} cannot be reached: {error!r}") from error
        return challenge(response.headers.get("www-authenticate", "")) if response.status_code == 401 else None

    async def _token(self, refused: str = "") -> str:
        if self.source.as_user:
            return await self.source.token_of(self.user, refused)
        if not self.logs_in:
            return ""
        async with self.renewing:  # two calls must not use up the same right to renew
            return await token_for(self.source.url, refused)

    async def start(self) -> None:
        await self.source._soon(self._meet())

    async def _meet(self) -> None:
        try:
            found = await self.ask("server/discover", {})
            if MODERN in found.get("supportedVersions", []):
                return
        except Refused as error:
            if _speaks_modern(error):
                raise
        await self.shake_hands()

    async def send(self, message: dict[str, Any]) -> dict[str, Any]:
        return _result(await self._post(message))

    async def tell(self, message: dict[str, Any]) -> None:
        await self._post(message)

    def _headers(self, message: dict[str, Any]) -> dict[str, str]:
        made = headers_with(self.source.key, self.source.headers)
        made |= {"Accept": "application/json, text/event-stream"}
        params = message.get("params", {})
        if self.modern:
            made |= {"MCP-Protocol-Version": self.version, "Mcp-Method": message["method"]}
            if message["method"] == "tools/call":
                made["Mcp-Name"] = _header(params["name"])
                for header, path in self.mirrored.get(params["name"], {}).items():
                    value: Any = params["arguments"]
                    for step in path:
                        value = value.get(step) if isinstance(value, dict) else None
                    if value is not None:
                        made[f"Mcp-Param-{header}"] = _header(value)
        elif message.get("method") != "initialize":
            made["MCP-Protocol-Version"] = self.version
            if self.session:
                made["Mcp-Session-Id"] = self.session
        return made

    async def _post(self, message: dict[str, Any]) -> dict[str, Any]:
        token = await self._token()
        answer = await self._try(message, token)
        if answer is None and token:
            old, token = token, await self._token(refused=token)
            # The same one again would only be refused again.
            answer = await self._try(message, token) if token and token != old else None
        if answer is None:
            if self.source.as_user:
                raise SurefootError(f"{self.source.label} does not accept the token of {self.user}.")
            if not self.logs_in and not self.source.key:
                raise SurefootError(f"{self.source.label} does not accept the Authorization header.")
            if self.source.key:
                raise SurefootError(f"{self.source.label} does not accept the key in {self.source.key}.")
            raise SurefootError(
                f"{self.source.label} needs a login. Run `surefoot login {self.source.url}` once, "
                "or pass key='NAME_OF_ENV_VARIABLE' if you have a key."
            )
        return answer

    async def _try(self, message: dict[str, Any], token: str) -> dict[str, Any] | None:
        """One request. None if the server does not let us in."""
        import httpx

        url, label = self.source.url, self.source.label
        headers = self._headers(message) | ({"Authorization": f"Bearer {token}"} if token else {})
        try:
            async with _client().stream("POST", url, json=message, headers=headers) as response:
                status = response.status_code
                self.session = response.headers.get("mcp-session-id", "") or self.session
                if status == 401:
                    return None
                if status == 403:
                    told = challenge(response.headers.get("www-authenticate", ""))
                    if token and told.get("error") == "insufficient_scope":
                        needs_more(url, told.get("scope", ""))
                        raise SurefootError(
                            f"{label} needs more rights for this ({told.get('scope', 'not named')}). "
                            f"Run `surefoot login {url}` again."
                        )
                    raise SurefootError(f"{label} answered 403: not allowed.")
                if 300 <= status < 400:
                    raise SurefootError(f"{label} has moved to {response.headers.get('location')}. Use that address.")
                if status == 404 and self.session and not self.modern:
                    self.close()  # the session is over; the next call starts a new one
                    raise Refused(0, "the session has ended, try again")
                if "id" not in message or "method" not in message:
                    return {}
                if response.headers.get("content-type", "").startswith("text/event-stream"):
                    async for event in _events(lines_of(response)):
                        if "method" in event and "id" in event:
                            self.replies.add(task := self.asked(event))
                            task.add_done_callback(self.replies.discard)
                        elif event.get("id") == message["id"] and "method" not in event:
                            return event
                    raise Refused(0, "the connection ended before the answer")
                await response.aread()
        except httpx.TransportError as error:
            raise SurefootError(f"{label} cannot be reached: {error!r}") from error
        answer: Any = None
        with contextlib.suppress(ValueError):
            answer = response.json()
        if isinstance(answer, dict) and ("result" in answer or "error" in answer):
            return dict(answer)
        raise Refused(0, f"it answered {status}: {response.text[:200]}")


async def _events(lines: AsyncIterator[str]) -> AsyncIterator[dict[str, Any]]:
    data: list[str] = []
    async for line in lines:
        if line.startswith("data:"):
            data.append(line[5:].removeprefix(" "))
        elif not line and data:
            with contextlib.suppress(ValueError):
                made = json.loads("\n".join(data))
                if isinstance(made, dict):
                    yield made
            data = []
