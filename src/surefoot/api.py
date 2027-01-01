"""`surefoot serve`: your agents and flows behind an address, for your app, your website or another program.

``API`` is a plain ASGI app: `surefoot serve` runs it, and it also fits into FastAPI and others with ``app.mount()``.
"""

from __future__ import annotations

import asyncio
import base64
import hashlib
import html
import json
import logging
import re
import secrets
import time
from collections.abc import Awaitable, Callable, Iterable
from pathlib import Path
from typing import TYPE_CHECKING, Any
from urllib.parse import parse_qs, unquote

from . import audit, desk, engine
from .agent import Agent, AsyncStream, Runnable
from .approvals import Approval, Case
from .channels import Closed
from .chats import ChatBusy, Kept, Unsure, changes, shown
from .chats import clean as clean_chats
from .engine import Event
from .errors import BadFile, BadValue, LimitReached, ModelError, SurefootError
from .files import File, pack
from .guard import Tampered
from .identity import Identity, Keys, NotProven, Person
from .journal import _LEASE, Done, InDoubt, NotKept, Paused, Taken, only, pause_all, question_in
from .outside import plain_name
from .schema import plain
from .switch import Stopped
from .tools import seconds_of
from .waiting import Job, inside

if TYPE_CHECKING:
    from .whatsapp import WhatsApp
    from .widget import Widget

log = logging.getLogger("surefoot.api")
Receive = Callable[[], Awaitable[dict[str, Any]]]
Send = Callable[[dict[str, Any]], Awaitable[None]]
_QUIET = 15.0  # seconds after which a stream says that it is still there, because proxies close silent ones
_BODY_TIME = 60.0  # seconds in which a request has to arrive
_AGAIN = 20.0  # seconds between two looks for runs that nobody works on any more
_LOCAL = ("127.0.0.1", "localhost", "::1")


class Wrong(Exception):
    """An answer that is an error. The text goes to the other side."""

    def __init__(self, status: int, kind: str, text: str, wait: int = 0) -> None:
        super().__init__(text)
        self.status, self.kind, self.wait = status, kind, wait


class API:
    """Your agents behind an address.

    Args:
        apps: Agents and flows with names. Without any, `surefoot serve` takes all of the file.
        identity: Who may use it: ``Keys()``, which is the default, or ``CompanyLogin(...)``. A request has the header
            ``Authorization: Bearer <key or token>``, and the agent works for that person.
        public: Let everybody use it without a key. Only for tests, or if something in front of it checks who asks.
        services: Names of keys that may say for whom they ask, such as the server of your shop: ``"user": "ani"``.
        origins: Websites whose pages may ask directly, such as ``"https://shop.example"``.
        hosts: The names under which it can be reached, if it should refuse all others.
        parallel: How many runs at the same time. More get the answer 503, and can try again.
        max_body: Bytes of one request, with its files.
        details: Also tell costs, the arguments of tools, and the texts of errors. Not for people you do not know.
        work: Also do the jobs of ``later()`` and ``every()`` in this program.
        keep_chats: How long a chat is kept after its last message.
        durable: Agents and flows that may change something are written down step by step, as with ``durable=True``, so
            that another server goes on with them after a crash. ``False`` leaves that to each of them.
        deciders: Names of people who may say over HTTP what to do if a server has died in the middle of a tool.
        doubt: As for ``resume()``: what to do if a server has died in the middle of a tool of a durable agent.
        proxies: How many proxies of yours are in front of it, so that ``widget()`` counts the messages of each address.
            It finds out itself if there is one or none.
    """

    def __init__(self, *apps: Runnable, identity: Identity | None = None, public: bool = False,
                 services: Iterable[str] = (), origins: Iterable[str] = (), hosts: Iterable[str] = (),
                 parallel: int = 100, max_body: int = 25_000_000, details: bool = False, work: bool = False,
                 keep_chats: float | str = "90d", doubt: Any = None,
                 deciders: Iterable[str] = (), durable: bool = True,
                 proxies: int | None = None) -> None:  # fmt: skip
        if public and identity:
            raise SurefootError("public=True lets everybody in, so identity= would do nothing.")
        for name, given in (("services", services), ("origins", origins), ("hosts", hosts), ("deciders", deciders)):
            if isinstance(given, str):
                raise SurefootError(f"{name}= takes a list.")
        self.identity = None if public else identity or Keys()
        self.services, self.hosts = {s.casefold() for s in services}, {h.casefold() for h in hosts}
        self.origins = {o.rstrip("/") for o in origins}
        if "*" in self.origins:
            raise SurefootError(
                'origins= takes the addresses of websites, such as "https://shop.example", and not "*".'
            )
        self.parallel, self.max_body, self.details, self.work = parallel, max_body, details, work
        self.keep_chats = seconds_of(keep_chats, "keep_chats")
        self.durable, self.proxies = durable, proxies
        self.doubt, self.deciders = doubt, {d.casefold() for d in deciders}
        self.apps: dict[str, Runnable] = {}
        self.running, self.stopping, self.problem = 0, False, ""
        self._tasks: list[asyncio.Task[Any]] = []
        self._again = dict[asyncio.Task[Any], str]()  # with the run that each one goes on with
        self._ended = False
        if apps:
            self.add(*apps)

    def add(self, *apps: Runnable) -> None:
        """Offer more agents and flows."""
        from .bulk import _refuse_questions

        for app in apps:
            name = plain_name(app.name)
            if not name:
                raise SurefootError("Everything behind an address needs a name: Agent(..., name=...).")
            if name in self.apps:
                raise SurefootError(f"Two things to serve are called {name!r}.")
            for one in inside(app):
                _refuse_questions(one, "The API")
            self.apps[name] = app

    def in_whatsapp(self) -> list[WhatsApp]:
        from .whatsapp import WhatsApp

        agents = {id(a): a for app in self.apps.values() for a in inside(app)}.values()
        return [b for a in agents for b in getattr(a, "bots", ()) if isinstance(b, WhatsApp)]

    def keeps(self, app: Runnable) -> bool:
        """Whether its runs go on after a crash."""
        return app.durable or (self.durable and changes(app))

    # -- ASGI --------------------------------------------------------------

    async def __call__(self, scope: dict[str, Any], receive: Receive, send: Send) -> None:
        if scope["type"] == "lifespan":
            await self._lifespan(receive, send)
        elif scope["type"] == "http":
            await _Request(self, scope, receive, send).answer()
        else:  # a websocket: there is none
            await receive()
            await send({"type": "websocket.close", "code": 1000})

    async def _lifespan(self, receive: Receive, send: Send) -> None:
        await receive()
        try:
            await self.start()
        except Exception as error:
            await send({"type": "lifespan.startup.failed", "message": str(error)})
            return
        await send({"type": "lifespan.startup.complete"})
        await receive()
        await self.stop()
        await send({"type": "lifespan.shutdown.complete"})

    async def start(self) -> None:
        """At the start of the server. If you mount the API, call it in the lifespan of your own app."""
        if not self.apps:
            raise SurefootError("The API has no agents. Give it some: API(assistant).")
        for app in self.apps.values():
            for hook in app.webhooks:
                hook.known()  # better to hear now that a secret is missing
        for bot in self.in_whatsapp():
            bot.check()
        token = engine.alone.set(True)  # for the tasks that begin here
        if self.work:
            from .waiting import awork

            worker = asyncio.create_task(awork(*self.apps.values(), doubt=self.doubt))
            worker.add_done_callback(self._worker_ended)
            self._tasks.append(worker)
        self._tasks += [asyncio.create_task(self._clean()), asyncio.create_task(self._go_on())]
        engine.alone.reset(token)

    async def stop(self, timeout: float = 20) -> None:
        """At its end: tools at work may finish, and the rest goes on in another server."""
        self.stopping = True
        if self._ended:
            return
        self._ended = True
        tasks = [*self._tasks, asyncio.create_task(pause_all(timeout=timeout))]
        for task in self._tasks:
            task.cancel()
        await asyncio.wait(tasks, timeout=timeout + 5)

    def _worker_ended(self, task: asyncio.Task[Any]) -> None:
        if not task.cancelled() and (error := task.exception()):
            self.problem = "the worker has ended"  # so that whoever watches the server starts it again
            log.error("The worker has ended", exc_info=error)

    async def _go_on(self) -> None:
        """Finish the durable runs of servers that have ended in the middle of them."""
        told = set[str]()
        while True:
            for app in self.apps.values():
                before = set(self._again.values())  # what is found about these can be old already
                try:
                    found = await app.ainterrupted() if self.keeps(app) else []
                except Exception:
                    log.exception("Unfinished runs cannot be looked at")
                    continue
                for run in found:
                    if run.id in before or run.id in self._again.values():
                        continue
                    ended = run.status == "paused" or (run.status == "running" and time.time() - run.seen > _LEASE)
                    if ended or (run.status == "doubt" and self.doubt is not None):
                        self.go_on(app, run.id)
                    elif run.status == "doubt" and run.id not in told:
                        told.add(run.id)
                        log.error("The run %s needs somebody: surefoot resume FILE", run.id)
            await asyncio.sleep(_AGAIN)

    def go_on(self, app: Runnable, run: str, doubt: Any = None) -> None:
        task = asyncio.create_task(self._one_again(app, run, doubt))
        self._again[task] = run
        task.add_done_callback(lambda t: self._again.pop(t, None))

    async def _one_again(self, app: Runnable, run: str, doubt: Any = None) -> None:
        try:
            await app.aresume(run, doubt=doubt or self.doubt)
        except (Taken, Paused, Stopped):  # another server was faster, or not now
            pass
        except InDoubt as error:
            log.error("The run %s needs somebody: %s", run, error)
        except Exception:
            log.exception("The run %s was gone on with, and has failed", run)

    async def _clean(self) -> None:
        while True:
            try:
                await asyncio.to_thread(clean_chats, self.keep_chats)
            except Exception:
                log.exception("Old chats could not be deleted")
            await asyncio.sleep(3600)


# -- one request -----------------------------------------------------------


class _Request:
    def __init__(self, api: API, scope: dict[str, Any], receive: Receive, send: Send) -> None:
        self.api, self.scope, self.receive, self.send = api, scope, receive, send
        self.method = scope["method"]
        path, root = scope["path"], scope.get("root_path", "")
        self.path = path[len(root) :] if root and path.startswith(root) else path
        self.headers = {k.decode("latin-1").lower(): v.decode("latin-1") for k, v in scope["headers"]}
        self.query = {k: v[0] for k, v in parse_qs(scope.get("query_string", b"").decode("latin-1")).items()}
        self.person: Person | None = None
        self.token = ""
        self.begun = False
        origin = self.headers.get("origin", "").rstrip("/")
        self.origin = origin if origin in api.origins else ""

    async def answer(self) -> None:
        try:
            await self._route()
        except Exception as error:
            wrong = self._wrong(error)
            data = {"error": {"type": wrong.kind, "message": str(wrong)}}
            if self.begun:  # a stream: the status was sent long ago
                await self._part("error", data["error"])
                await self.send({"type": "http.response.body", "body": b""})
                return
            extra = {"Retry-After": str(wrong.wait)} if wrong.wait else {}
            if wrong.status == 401:
                extra["WWW-Authenticate"] = "Bearer"
            await self._json(wrong.status, data, extra)

    def _wrong(self, error: Exception) -> Wrong:
        """What the other side may know. The rest is in the log of the server."""
        if isinstance(error, Wrong):
            return error
        if isinstance(error, NotProven):
            return Wrong(401, "not_allowed", str(error))
        if isinstance(error, BadFile):
            return Wrong(400, "file", str(error))
        if isinstance(error, ChatBusy):
            return Wrong(409, "busy", str(error), 2)
        if isinstance(error, Closed):
            return Wrong(409, "closed", str(error))
        if isinstance(error, Unsure):
            return Wrong(409, "unsure", str(error))
        if isinstance(error, LimitReached):
            return Wrong(429, "limit", str(error) if self.api.details else "A limit is reached. Try again later.", 60)
        if isinstance(error, Paused):
            return Wrong(
                503,
                "restart",
                "The server ends, and another one goes on with this. Send it again only with the same key.",
                10,
            )
        if isinstance(error, Stopped):
            return Wrong(503, "stopped", "This is switched off at the moment.", 60)
        log.error("%s %s failed", self.method, self.path, exc_info=error)
        text = f"{type(error).__name__}: {error}" if self.api.details else ""
        if isinstance(error, ModelError):
            return Wrong(502, "model", text or "The model did not answer. Try again later.", 5)
        if isinstance(error, Tampered):
            return Wrong(500, "data", text or "The stored data cannot be trusted. Tell the owner.")
        return Wrong(500, "failed", text or "Something went wrong. The owner finds it in the log.")

    # -- in and out --------------------------------------------------------

    async def _head(self, status: int, kind: str, extra: dict[str, str]) -> None:
        headers = {"Content-Type": kind, "Cache-Control": "no-store", "X-Content-Type-Options": "nosniff", **extra}
        if self.origin:
            headers |= {"Access-Control-Allow-Origin": self.origin, "Access-Control-Expose-Headers": "Retry-After"}
        if self.api.origins:
            headers["Vary"] = "Origin"
        pairs = [(k.lower().encode("latin-1"), v.encode("latin-1")) for k, v in headers.items()]
        await self.send({"type": "http.response.start", "status": status, "headers": pairs})

    async def _json(self, status: int, data: Any, extra: dict[str, str] | None = None) -> None:
        body = b"" if data is None else json.dumps(data, ensure_ascii=False, default=plain).encode()
        await self._head(status, "application/json", {"Content-Length": str(len(body)), **(extra or {})})
        await self.send({"type": "http.response.body", "body": body})

    async def _part(self, kind: str, data: Any) -> None:
        text = f"event: {kind}\ndata: {json.dumps(data, ensure_ascii=False, default=plain)}\n\n"
        await self.send({"type": "http.response.body", "body": text.encode(), "more_body": True})

    async def _raw(self, most: int) -> bytes:
        too_large = Wrong(413, "too_large", f"A request can have up to {most:,} bytes.")
        if (given := self.headers.get("content-length", "")).isdigit() and int(given) > most:
            raise too_large
        parts, size = [], 0
        try:
            async with asyncio.timeout(_BODY_TIME):
                while True:
                    message = await self.receive()
                    if message["type"] == "http.disconnect":
                        raise Wrong(400, "wrong", "The request has ended too early.")
                    parts.append(message.get("body", b""))
                    size += len(parts[-1])
                    if size > most:
                        raise too_large
                    if not message.get("more_body"):
                        break
        except TimeoutError:
            raise Wrong(408, "slow", "The request took too long to arrive.") from None
        return b"".join(parts)

    async def _body(self, most: int = 0) -> dict[str, Any]:
        """The JSON of the request. Other websites cannot send this kind without asking first."""
        if self.headers.get("content-type", "").split(";")[0].strip().lower() != "application/json":
            raise Wrong(415, "wrong", "Send JSON, with the header Content-Type: application/json.")
        raw = await self._raw(most or self.api.max_body)
        try:
            found = json.loads(raw or b"{}")
            if b"\\u0000" in raw or b"\\ud" in raw.lower():  # letters that no database takes
                json.dumps(found, ensure_ascii=False).encode()
                if b"\\u0000" in raw:
                    raise ValueError
        except (ValueError, RecursionError):
            raise Wrong(400, "wrong", "This is not JSON, or has letters in it that do not exist.") from None
        if not isinstance(found, dict):
            raise Wrong(400, "wrong", "The JSON has to be an object: {...}.")
        return found

    # -- who asks ----------------------------------------------------------

    def _right_host(self) -> bool:
        host = re.sub(r":\d+$", "", self.headers.get("host", "")).strip("[]").casefold()
        if self.api.hosts:
            return host in self.api.hosts
        server = (self.scope.get("server") or ("",))[0]
        # Without keys, a website could use a server on this computer by pointing its own name to it.
        return self.api.identity is not None or server not in _LOCAL or host in _LOCAL

    async def _prove(self) -> None:
        if self.api.identity is None:
            return
        kind, _, self.token = self.headers.get("authorization", "").partition(" ")
        if kind.lower() != "bearer" or not self.token.strip():
            raise Wrong(401, "not_allowed", "Send your key: Authorization: Bearer <key>.")
        self.person = await self.api.identity.averify(self.token.strip())

    def _user(self, given: Any) -> Any:
        """For whom the agent works. Only a service may say so itself."""
        if given is None or given == "":
            return self.person
        if self.person is None:
            raise Wrong(403, "not_allowed", "Without keys, nobody can say who they are.")
        if self.person.casefold() not in self.api.services:
            raise Wrong(403, "not_allowed", "This key may not ask for somebody else.")
        if not isinstance(given, str) or not given.strip() or len(given) > 200:
            raise Wrong(400, "wrong", '"user" has to be a text.')
        return Person(given.strip(), f"said by {self.person}")

    # -- routes ------------------------------------------------------------

    async def _route(self) -> None:
        parts = [unquote(p) for p in self.path.strip("/").split("/")]
        if any("\0" in text for text in (*parts, *self.query.values())):
            raise Wrong(400, "wrong", "There are letters in it that do not exist.")
        if parts == ["health"]:
            await self._json(200, {"ok": True})
            return
        if parts == ["ready"]:
            await self._ready()
            return
        if self.method == "POST" and len(parts) == 2 and parts[0] == "webhooks":  # they prove themselves in another way
            await self._webhook(parts[1])
            return
        if parts == ["whatsapp"] and self.method in ("GET", "POST"):
            await self._whatsapp()
            return
        if parts[0] in ("widget", "widget.js"):  # for everybody, also without a key
            await self._widget(parts)
            return
        if parts == ["desk"] and self.method == "GET":
            await self._page("desk.html")
            return
        if not self._right_host():
            raise Wrong(421, "wrong", "This server does not have that name.")
        if self.method == "OPTIONS" and self.origin and "access-control-request-method" in self.headers:
            await self._json(204, None, {"Access-Control-Allow-Methods": "GET, POST, DELETE",
                                         "Access-Control-Max-Age": "600",
                                         "Access-Control-Allow-Headers":
                                         "Authorization, Content-Type, Idempotency-Key"})  # fmt: skip
            return
        await self._prove()
        match (self.method, *parts):
            case ("GET", "openapi.json"):
                await self._json(200, describe(self.api))
            case ("GET", "agents"):
                await self._json(200, {"agents": [_about(n, a) for n, a in self.api.apps.items()]})
            case ("POST", "agents", name, "runs"):
                await self._run(name)
            case ("POST", "agents", name, "jobs"):
                await self._later(name)
            case ("GET", "agents", name, "chats", id):
                await self._chat(name, id)
            case ("DELETE", "agents", name, "chats", id):
                done = await asyncio.to_thread(self._kept(name, id, self._user(self.query.get("user"))).delete)
                await self._json(200, {"deleted": done})
            case ("GET", "jobs", id):
                await self._json(200, self._shown(await self._job(id)))
            case ("DELETE", "jobs", id):
                job = await self._job(id)
                await job.acancel(by=str(self.person or ""))
                await self._json(200, self._shown(await job.arefresh()))
            case ("GET", "approvals"):
                await self._approvals()
            case ("POST", "approvals", id):
                await self._decide(id)
            case ("GET", "desk", "chats"):
                await self._json(
                    200, {"chats": await asyncio.to_thread(desk.listed, self._staffed()), "you": self.person}
                )
            case ("GET", "desk", "chats", id):
                await self._json(200, await self._at_desk(id))
            case ("GET", "desk", "chats", id, "files", at, n) if _number(at) and _number(n):
                await self._at_desk(id)
                await self._file(await asyncio.to_thread(desk.file_of, id, int(at), int(n)))
            case ("POST", "desk", "chats", id):
                await self._from_desk(id)
            case ("GET", "doubts"):
                await self._json(200, {"doubts": await self._doubts()})
            case ("POST", "doubts", id):
                await self._answer_doubt(id)
            case _:
                raise Wrong(404, "unknown", "There is nothing at this address.")

    async def _webhook(self, name: str) -> None:
        """An event of another service. It becomes a job, and the service gets its answer at once."""
        from .webhooks import BODY, Incoming, opened

        hooks = [h for app in self.api.apps.values() for h in app.webhooks if h.name == name]
        if not hooks:
            raise Wrong(404, "unknown", "There is nothing at this address.")
        no = Wrong(401, "not_allowed", "The signature is wrong, or it is too old.")
        if all(h.header and h.header not in self.headers for h in hooks):
            raise no
        raw = await self._raw(min(BODY, self.api.max_body))
        proven = [(h, id) for h in hooks if (id := h.proves(self.headers, raw))]
        if not proven:
            log.warning("The webhook %s got an event with a wrong signature", name)
            raise no
        for hook, id in proven:
            await hook.take(Incoming(*opened(hook.kind, self.headers, raw), id, self.headers))
        await self._json(200, {"ok": True})

    async def _whatsapp(self) -> None:
        """One address for all agents in WhatsApp. Meta says for which number each message is."""
        from .waiting import _wake
        from .whatsapp import LARGEST, incoming, welcome

        bots = self.api.in_whatsapp()
        if not bots:
            raise Wrong(404, "unknown", "There is nothing at this address.")
        if self.method == "GET":
            answer = welcome(bots, self.query).encode()
            if not answer:
                raise Wrong(403, "not_allowed", "That is not the word of this server.")
            await self._head(200, "text/plain; charset=utf-8", {"Content-Length": str(len(answer))})
            await self.send({"type": "http.response.body", "body": answer})
            return
        signature = self.headers.get("x-hub-signature-256", "")
        told = await asyncio.to_thread(incoming, bots, signature, await self._raw(LARGEST)) if signature else None
        if told is None:
            log.warning("WhatsApp: something came with a wrong signature, or none")
            raise Wrong(401, "not_allowed", "The signature is wrong.")
        for about in told:
            log.warning("WhatsApp: %s", about)
        _wake.set()
        await self._json(200, {"ok": True})

    async def _ready(self) -> None:
        """For a load balancer: may requests come here?"""
        from .waiting import listed

        problem = "stopping" if self.api.stopping else self.api.problem
        if not problem:
            try:
                await asyncio.wait_for(asyncio.to_thread(listed, limit=1), 5)
            except Exception as error:
                log.error("Not ready", exc_info=error)
                problem = "the stored data cannot be reached"
        await self._json(503 if problem else 200, {"ok": not problem, **({"problem": problem} if problem else {})})

    def _app(self, name: str) -> Runnable:
        if name not in self.api.apps:
            raise Wrong(404, "unknown", f"There is no agent {name[:80]!r}.")
        return self.api.apps[name]

    def _given(self, app: Runnable, body: dict[str, Any], allowed: set[str]) -> tuple[Any, list[File]]:
        """The input and its files. Nothing in here is ever a path on this server."""
        if wrong := body.keys() - allowed:
            raise Wrong(
                400, "wrong", f"Unknown: {', '.join(sorted(wrong))[:200]}. Possible: {', '.join(sorted(allowed))}."
            )
        if "input" not in body:
            raise Wrong(400, "wrong", '"input" is missing.')
        given = body["input"]
        if isinstance(app, Agent) and (not isinstance(given, str) or not given.strip()):
            raise Wrong(400, "wrong", 'The "input" of an agent has to be a text.')
        listed = body.get("files") or []
        if not isinstance(listed, list) or (listed and not isinstance(app, Agent)):
            raise Wrong(400, "wrong", '"files" has to be a list, and is only for agents.')
        return given, _files(listed)

    def _key(self, body: dict[str, Any]) -> str:
        key = body.get("key") or self.headers.get("idempotency-key") or ""
        if not isinstance(key, str) or len(key) > 200:
            raise Wrong(400, "wrong", '"key" has to be a text of up to 200 letters.')
        return key

    def _kept(self, name: str, id: Any, user: Any) -> Kept:
        app = self._app(name)
        if not isinstance(app, Agent):
            raise Wrong(400, "wrong", "Only agents have chats.")
        if not isinstance(id, str) or not 0 < len(id) <= 200:
            raise Wrong(400, "wrong", '"chat" has to be a text of up to 200 letters.')
        if user is None and len(id) < 20:  # whoever knows it can read the chat
            raise Wrong(400, "wrong", 'Without keys, "chat" has to be a long random text of 20 letters or more.')
        return Kept(app, user, id, durable=self.api.keeps(app))

    async def _run(self, name: str) -> None:
        app, body = self._app(name), await self._body()
        given, files = self._given(app, body, {"input", "files", "chat", "key", "stream", "user"})
        user = self._user(body.get("user"))
        kept = self._kept(name, body["chat"], user) if body.get("chat") else None
        key = self._key(body)
        if key and not kept and user is None and len(key) < 20:  # whoever knows it can read the answer
            raise Wrong(400, "wrong", 'Without keys of people, "key" has to be a random text of 20 letters or more.')
        if key:  # the same key with something else is a new message
            key = hashlib.sha256(json.dumps([key, given, [f.key for f in files]], default=str).encode()).hexdigest()
            kept = kept or Kept(app, user, key, once=True, durable=self.api.keeps(app))
        await self._talk(app, given, files, user, kept, key, bool(body.get("stream")))

    async def _talk(self, app: Runnable, given: Any, files: list[File], user: Any, kept: Kept | None, key: str,
                    told: bool) -> None:  # fmt: skip
        """Let the agent answer, and tell it as it comes if it is ``told``."""
        if self.api.stopping or self.api.running >= self.api.parallel:
            raise Wrong(503, "busy", "Too much is going on. Try again in a moment.", 2)
        self.api.running += 1
        try:
            extra: dict[str, Any] = {"files": files} if files else {}
            extra |= {"_durable": True} if self.api.keeps(app) else {}
            if kept and isinstance(app, Agent) and await asyncio.to_thread(desk.hold, app, kept, given, files, key):
                await self._again(desk.HELD, told)  # a person has the conversation, and answers later
                return
            if kept:
                history = await asyncio.to_thread(kept.take, key)
                extra |= {"_chat": kept} | ({"history": history} if history else {})
                if kept.answer:  # to a message that was sent again, because its answer got lost on the way
                    await self._again(kept.answer, told)
                    return
            try:
                engine.alone.set(True)  # for this request and what it starts
                stream = app.astream(given, user=user, **extra)
                result = await self._follow(app, stream, told, bool(key))
            except (Paused, InDoubt, NotKept, ChatBusy):  # somebody goes on with it
                raise
            except Exception as error:
                wrong = self._wrong(error)
                if kept:
                    # What is said before anything has begun is not kept, because it can be otherwise the next time.
                    before = isinstance(error, LimitReached | Stopped | BadFile)
                    said = {"error": {"status": wrong.status, "type": wrong.kind, "message": str(wrong)}}
                    await asyncio.to_thread(kept.fail, None if before or not key else said)
                raise wrong from None
            finally:
                if kept:
                    await asyncio.shield(asyncio.to_thread(kept.let))
        finally:
            self.api.running -= 1
        if self.begun:
            await self._part("done", self._result(result))
            await self.send({"type": "http.response.body", "body": b""})
        else:
            await self._json(200, self._result(result))

    async def _again(self, answer: dict[str, Any], told: bool) -> None:
        if wrong := answer.get("error"):
            raise Wrong(wrong["status"], wrong["type"], wrong["message"])
        if not told:
            await self._json(200, answer)
            return
        await self._stream(answer["id"])
        if answer["text"]:
            await self._part("text", {"text": answer["text"]})
        await self._part("done", answer)
        await self.send({"type": "http.response.body", "body": b""})

    async def _stream(self, id: str) -> None:
        await self._head(200, "text/event-stream; charset=utf-8", {"X-Accel-Buffering": "no"})
        self.begun = True
        await self._part("start", {"id": id})

    async def _follow(self, app: Runnable, stream: AsyncStream, told: bool, back: bool) -> Any:
        """Tell what happens until the end. If the other side leaves, and will not be ``back``, the run stops."""
        gone = asyncio.create_task(self._gone())
        root = stream.active.id
        if told:
            await self._stream(root)
        events = aiter(stream)
        now = asyncio.ensure_future(anext(events, None))
        try:
            while True:
                watched = {now} if gone.done() else {now, gone}
                done, _ = await asyncio.wait(watched, timeout=_QUIET, return_when=asyncio.FIRST_COMPLETED)
                if gone in done and not back:
                    stream.stop()
                if now in done:
                    event = now.result()
                    if event is None:
                        break
                    if told and (said := self._told(event, root, isinstance(app, Agent))):
                        await self._part(*said)
                    now = asyncio.ensure_future(anext(events, None))
                elif told and not done:
                    await self.send({"type": "http.response.body", "body": b": still at work\n\n", "more_body": True})
            return await stream.result()
        finally:
            gone.cancel()
            if not now.done():
                now.cancel()
                stream.stop()

    async def _gone(self) -> None:
        while (await self.receive())["type"] != "http.disconnect":
            pass

    def _told(self, event: Event, root: str, agent: bool) -> tuple[str, dict[str, Any]] | None:
        """What a person in front of an app may see: no arguments and no results of tools."""
        full = self.api.details
        if event.type == "text":
            return ("text", {"text": event.text}) if agent and event.run == root else None
        if event.type == "tool_start":
            return "tool", {"name": event.name, "state": "start", **({"arguments": event.data} if full else {})}
        if event.type == "tool_end":
            return "tool", {"name": event.name, "state": "end", "ok": event.data["ok"]}
        if event.type == "approval":
            return "approval", {"tool": event.name, "waits_for": event.text, "request": event.data["case"].id}
        if event.type in ("step_start", "step_end"):
            return "step", {"name": event.name, "state": event.type[5:]}
        return None

    def _result(self, result: Any) -> dict[str, Any]:
        made = shown(result)
        if self.api.details:
            made |= {"cost": result.cost, "seconds": result.seconds, "reason": result.blocked,
                     "usage": {"input": result.usage.input, "output": result.usage.output}}  # fmt: skip
        return made

    # -- jobs --------------------------------------------------------------

    async def _later(self, name: str) -> None:
        app, body = self._app(name), await self._body()
        given, files = self._given(app, body, {"input", "files", "user", "delay", "at", "key"})
        user = self._user(body.get("user"))
        key = self._key(body)
        if key:  # nobody can find the jobs of others by guessing their keys
            who = "" if user is None else str(user)
            key = "api:" + hashlib.sha256(json.dumps([who, key]).encode()).hexdigest()[:32]
        for wanted in ("delay", "at"):
            if body.get(wanted) is not None and not isinstance(body[wanted], str | int | float):
                raise Wrong(400, "wrong", f'"{wanted}" is not a time.')
        try:
            job = await app.alater(given, user=user, delay=body.get("delay"), at=body.get("at"), key=key,
                                   files=files or None)  # fmt: skip
        except (Tampered, ModelError, LimitReached, Stopped):
            raise
        except (BadValue, SurefootError) as error:  # a time that is none, or an input that cannot be kept
            raise Wrong(400, "wrong", str(error)) from None
        await self._json(202, self._shown(job))

    async def _job(self, id: str) -> Job:
        """Only the job of whoever asks. Others do not even learn that there is one."""
        from .waiting import afind_job

        unknown = Wrong(404, "unknown", "There is no such job.")
        user = self._user(self.query.get("user"))
        if len(id) < 20:  # the beginning is enough elsewhere, but not here
            raise unknown
        try:
            job = await afind_job(id)
        except Tampered:
            raise
        except SurefootError:
            raise unknown from None
        same = (None if job.user is None else str(job.user)) == (None if user is None else str(user))
        if job.id != id or not same or all((a._what, a.name) != (job.kind, job.name) for a in self.api.apps.values()):
            raise unknown
        return job

    def _shown(self, job: Job) -> dict[str, Any]:
        made = {"id": job.id, "agent": plain_name(job.name), "status": job.status, "created": job.made, "due": job.due,
                "ended": job.ended}  # fmt: skip
        if job.status == "done":
            made |= {"text": job.text, "output": job.output, "files": [pack(f) for f in job.files]}
        if job.error:
            simple = {"failed": "It has failed.", "doubt": "It was interrupted, and somebody has to look at it.",
                      "approval": "It waits for an approval.", "cancelled": "It was stopped."}  # fmt: skip
            made["error"] = job.error if self.api.details else simple.get(job.status, "It is tried again.")
        if self.api.details:
            made |= {"tries": job.tries, "cost": job.cost, "run": job.run}
        return made

    async def _chat(self, name: str, id: str) -> None:
        """What was said, without what happened in between."""
        messages = await asyncio.to_thread(self._kept(name, id, self._user(self.query.get("user"))).read)
        await self._json(200, {"messages": desk.said_in(messages)})

    # -- the chat of a website ---------------------------------------------

    async def _page(self, name: str) -> None:
        """A page of surefoot itself. Nothing else may run in it, and nobody may put it into a frame."""
        text = await asyncio.to_thread(_static, name)
        nonce = secrets.token_urlsafe(16)
        rules = (f"default-src 'none'; script-src 'nonce-{nonce}'; style-src 'nonce-{nonce}'; connect-src 'self'; "
                 "img-src data: blob:; base-uri 'none'; form-action 'none'; frame-ancestors 'none'")  # fmt: skip
        raw = text.replace("NONCE", nonce).encode()
        more = {"Referrer-Policy": "no-referrer", "Content-Security-Policy": rules}
        await self._head(200, "text/html; charset=utf-8", {"Content-Length": str(len(raw)), **more})
        await self.send({"type": "http.response.body", "body": raw})

    async def _file(self, found: dict[str, str] | None) -> None:
        """What somebody has sent. Nothing in it may run in a browser."""
        if not found:
            raise Wrong(404, "unknown", "There is no such file.")
        raw, picture = base64.b64decode(found["data"]), found["type"] in desk.PLAIN
        more = {"Content-Length": str(len(raw)), "Content-Security-Policy": "sandbox"}
        if not picture:
            more["Content-Disposition"] = "attachment"
        await self._head(200, found["type"] if picture else "application/octet-stream", more)
        await self.send({"type": "http.response.body", "body": raw})

    async def _widget(self, parts: list[str]) -> None:
        from .widget import LARGEST, MOST, TRY

        if parts == ["widget.js"] and self.method == "GET":
            raw = (await asyncio.to_thread(_static, "widget.js")).encode()
            await self._head(200, "text/javascript; charset=utf-8", {
                "Content-Length": str(len(raw)), "Cache-Control": "public, max-age=300",
                "Cross-Origin-Resource-Policy": "cross-origin"})  # fmt: skip
            await self.send({"type": "http.response.body", "body": raw})
            return
        app = self.api.apps.get(parts[1]) if len(parts) > 1 else None
        if not isinstance(app, Agent) or not app.site:
            raise Wrong(404, "unknown", "There is no chat at this address.")
        site, origin = app.site, self.headers.get("origin", "").rstrip("/").lower()
        own = re.sub("^https?://", "", origin) == self.headers.get("host", "").lower()
        self.origin = origin if origin in site.origins else ""
        if self.method == "OPTIONS" and self.origin:
            await self._json(204, None, {"Access-Control-Allow-Methods": "GET, POST, DELETE",
                                         "Access-Control-Max-Age": "600", "Access-Control-Allow-Headers":
                                         "Authorization, Content-Type, X-Visitor"})  # fmt: skip
            return
        match (self.method, *parts[2:]):
            case ("GET", "try"):
                raw = TRY.replace("NAME", html.escape(parts[1], quote=True)).encode()
                scheme = self.headers.get("x-forwarded-proto") or self.scope.get("scheme", "http")
                raw = raw.replace(b"ADDRESS", html.escape(f"{scheme}://{self.headers.get('host', '')}").encode())
                await self._head(200, "text/html; charset=utf-8", {"Content-Length": str(len(raw))})
                await self.send({"type": "http.response.body", "body": raw})
                return
            case ("GET",):
                await self._json(200, site.shown(), {"Vary": "Origin"})
                return
        if origin and not (self.origin or own):
            raise Wrong(403, "not_allowed", "This website may not show the chat: widget(origins=[...]).")
        kept, user = await self._visitor(app)
        match (self.method, *parts[2:]):
            case ("GET", "messages"):
                await self._visited(app, kept)
            case ("GET", "files", at, n) if _number(at) and _number(n):
                await self._file(desk.file_in(await asyncio.to_thread(kept.read), int(at), int(n)))
            case ("DELETE", "messages"):
                now = await asyncio.to_thread(desk.state, app, kept.id)
                if not now or now.status == "agent":  # otherwise a colleague is still busy with it
                    await asyncio.to_thread(kept.delete)
                await self._json(200, {"ok": True})
            case ("POST", "messages"):
                self._not_too_many(site)
                room = MOST * LARGEST * 4 // 3 if site.files else 0
                body = await self._body(min(self.api.max_body, 100_000 + room))
                text, key = body.get("text"), self._key(body)
                files = self._files_from(site, body.get("files") or [])
                if (
                    not isinstance(text, str)
                    or not (text.strip() or files)
                    or len(text) > site.longest
                    or len(key) < 16
                ):
                    raise Wrong(400, "wrong", f'Send "text" with up to {site.longest} letters, and a "key".')
                key = hashlib.sha256(json.dumps([key, text, [f.key for f in files]]).encode()).hexdigest()
                await self._talk(app, text.strip(), files, user, kept, key, True)
            case ("POST", "person"):
                self._not_too_many(site)
                await self._body()
                if not app.people or not await asyncio.to_thread(kept.read):
                    raise Wrong(409, "wrong", "There is no conversation yet.")
                now = await desk.awaits(app, kept.id, "The visitor has asked for a person.")
                await self._json(200, {"status": now.status})
            case _:
                raise Wrong(404, "unknown", "There is nothing at this address.")

    @staticmethod
    def _files_from(site: Widget, given: Any) -> list[File]:
        """The files of a stranger: few, small, and only of the kinds that the page offers."""
        from .widget import LARGEST, MOST

        if not given:
            return []
        if not (site.files or site.voice) or not isinstance(given, list) or len(given) > MOST:
            raise Wrong(400, "file", f"Up to {MOST if site.files else 0} files are possible.")
        found = _files(given)
        for f in found:
            possible = Path(f.name).suffix.lower() in site.shown()["files"] or (site.voice and f.spoken and f.is_sound)
            if len(f.data) > LARGEST or not possible:
                raise Wrong(400, "file", "This file is too large, or of a kind that is not possible.")
        return found

    def _not_too_many(self, site: Widget) -> None:
        from .widget import address_of

        peer = (self.scope.get("client") or ("",))[0]
        if site.too_many(address_of(peer, self.headers.get("x-forwarded-for", ""), self.api.proxies)):
            raise Wrong(429, "limit", "Too many messages. Try again in a minute.", 60)

    async def _visitor(self, app: Agent) -> tuple[Kept, Any]:
        """Whose conversation it is: of a person who is logged in, or of whoever has the token."""
        from .widget import TOKEN, visitor

        kind, _, token = self.headers.get("authorization", "").partition(" ")
        if token and self.api.identity:
            if kind.lower() != "bearer":
                raise Wrong(401, "not_allowed", "Send the token: Authorization: Bearer <token>.")
            user: Any = await self.api.identity.averify(token.strip())
            if user.casefold() in self.api.services:
                raise Wrong(403, "not_allowed", "The key of a service must never be in a page.")
            return Kept(app, user, "widget", durable=self.api.keeps(app)), user
        given = self.headers.get("x-visitor", "")
        if not TOKEN.fullmatch(given):
            raise Wrong(401, "not_allowed", "X-Visitor has to be a long random text.")
        user, called = visitor(given)
        return Kept(app, user, called, durable=self.api.keeps(app)), user

    async def _visited(self, app: Agent, kept: Kept) -> None:
        """All of it, or with ``after`` only what people have said since then."""
        after, made = self.query.get("after", ""), dict[str, Any]()
        if after:
            if not _number(after):
                raise Wrong(400, "wrong", '"after" is a number.')
            made["messages"] = await asyncio.to_thread(desk.heard, kept.id, int(after))
            made["last"] = made["messages"][-1]["n"] if made["messages"] else int(after)
        else:
            made["last"] = await asyncio.to_thread(desk.last, kept.id)  # first, so that nothing falls in between
            made["messages"] = desk.said_in(await asyncio.to_thread(kept.read), saved=True)
        now = await asyncio.to_thread(desk.state, app, kept.id)
        made |= {"status": now.status if now else "agent", "name": now.who if now else ""}
        await self._json(200, made)

    # -- the desk ----------------------------------------------------------

    def _staffed(self) -> dict[str, Agent]:
        """The agents whose conversations this person may take."""
        who = self.person.casefold() if self.person else ""
        agents = [a for a in self.api.apps.values() if isinstance(a, Agent)]
        found = {a.name: a for a in agents if a.people and who in a.people.people}
        if not found or who in self.api.services:
            raise Wrong(403, "not_allowed", "This key may not take over conversations: agent.handover(people=[...]).")
        return found

    async def _at_desk(self, id: str) -> dict[str, Any]:
        agents = self._staffed()
        one = next((c for c in await asyncio.to_thread(desk.listed, agents, 1, id)), None)
        if one is None:  # also if it belongs to an agent that is not for this person
            raise Wrong(404, "unknown", "There is no such conversation.")
        return one | {"messages": await asyncio.to_thread(desk.read, id)}

    async def _from_desk(self, id: str) -> None:
        from .widget import LARGEST, MOST

        body, who = await self._body(), str(self.person)
        await self._at_desk(id)
        match body.get("do"):
            case "take":
                await asyncio.to_thread(desk.take, id, who)
            case "back":
                await asyncio.to_thread(desk.give_back, id, who)
            case "say" if isinstance(text := body.get("text", ""), str) and len(text) <= 20_000:
                files = _files(given) if isinstance(given := body.get("files") or [], list) else []
                if len(files) > MOST or any(len(f.data) > LARGEST for f in files):
                    raise Wrong(400, "file", f"Up to {MOST} files with {LARGEST // 1_000_000} MB each are possible.")
                if not (text.strip() or files):
                    raise Wrong(400, "wrong", 'Send a "text" or "files".')
                await asyncio.to_thread(desk.say, id, who, text.strip(), self._key(body), files)
            case _:
                raise Wrong(400, "wrong", 'Send {"do": "take"}, "back", or "say" with a "text".')
        await self._json(200, await self._at_desk(id))

    # -- approvals ---------------------------------------------------------

    def _rules(self) -> list[Approval]:
        found: dict[int, Approval] = {}
        for app in self.api.apps.values():
            for agent in inside(app):
                if agent.approval:
                    found[id(agent.approval)] = agent.approval
        return list(found.values())

    async def _decider(self, approval: Approval) -> str:
        if self.person is None or self.person.casefold() in self.api.services:
            raise Wrong(403, "not_allowed", "Only a person with a key of their own can decide.")
        # The rule may want another proof than this server. Then the token has to be good for both.
        return await approval.identity.averify(self.token.strip()) if approval.identity else self.person

    async def _approvals(self) -> None:
        found: dict[str, Case] = {}
        for approval in self._rules():
            for case in await approval.awaiting(by=await self._decider(approval)):
                found.setdefault(case.id, case)
        await self._json(200, {"approvals": [_case(c) for c in found.values()]})

    async def _decide(self, id: str) -> None:
        body = await self._body()
        yes, reason, arguments = body.get("yes"), body.get("reason", ""), body.get("arguments")
        if not isinstance(yes, bool) or not isinstance(reason, str) or not isinstance(arguments, dict | None):
            raise Wrong(400, "wrong", 'Send {"yes": true} or {"yes": false, "reason": "..."}.')
        if arguments is not None and not yes:
            raise Wrong(400, "wrong", '"arguments" only go with "yes": true.')
        for approval in self._rules():
            by = await self._decider(approval)
            # Only what this person can decide now, so that others learn nothing about the rest.
            if any(c.id == id for c in await approval.awaiting(by=by)):
                try:
                    case = await approval.adecide(id, by=by, yes=yes, reason=reason[:2000], arguments=arguments)
                except Tampered:
                    raise
                except SurefootError as error:  # somebody was faster, or the change is not allowed
                    raise Wrong(409, "wrong", str(error)) from None
                await self._json(200, _case(case))
                return
        raise Wrong(404, "unknown", "There is no such request that waits for you.")

    # -- doubts ------------------------------------------------------------

    async def _doubts(self) -> list[dict[str, Any]]:
        """Everything that waits because a program has died in the middle of it."""
        from .waiting import listed

        if self.person is None or self.person.casefold() not in self.api.deciders:
            raise Wrong(403, "not_allowed", "This key may not decide about doubts: API(deciders=[...]).")
        found = []
        for name, app in self.api.apps.items():
            for run in await app.ainterrupted():
                if run.status == "doubt":
                    question, key = question_in(run.error)
                    found.append({"id": run.id, "kind": "run", "agent": name, "question": question, "key": key,
                                  "for": "" if run.user is None else str(run.user), "since": run.started})  # fmt: skip
        names = {(a._what, a.name): n for n, a in self.api.apps.items()}
        for job in await asyncio.to_thread(listed, status="doubt", limit=1000):
            if (job.kind, job.name) in names:
                question, key = question_in(job.error)
                found.append({"id": job.id, "kind": "job", "agent": names[job.kind, job.name], "question": question,
                              "key": key, "for": "" if job.user is None else str(job.user),
                              "since": job.made})  # fmt: skip
        return found

    async def _answer_doubt(self, id: str) -> None:
        body = await self._body()
        answer: Any = body.get("answer")
        if answer not in ("done", "again", "stop") or ("result" in body and answer != "done"):
            raise Wrong(400, "wrong", 'Send {"answer": "done"}, "again" or "stop". "result" goes with "done".')
        if "result" in body:
            answer = Done(body["result"])
        found = next((d for d in await self._doubts() if d["id"] == id), None)
        if found is None:
            raise Wrong(404, "unknown", "There is no such doubt, or somebody has decided it.")
        if body.get("key") not in (None, found["key"]):
            raise Wrong(409, "wrong", "Now it is about another call. Look at it again.")
        if found["kind"] == "job":
            from .waiting import afind_job

            if not await (await afind_job(id)).adecide(answer, by=str(self.person)):
                raise Wrong(409, "wrong", "Somebody else has decided a moment ago.")
        else:
            said = "done" if isinstance(answer, Done) else answer
            await asyncio.to_thread(audit.write, "run decided", str(self.person), run=id, said=said)
            app = self.api.apps[found["agent"]]
            self.api.go_on(app, id, only(found["key"], answer))
        await self._json(202, found | {"answer": body["answer"]})


def _files(given: list[Any]) -> list[File]:
    try:
        return [File(base64.b64decode(f["data"], validate=True), str(f.get("name", ""))[:200],
                     spoken=f.get("spoken") is True) for f in given]  # fmt: skip
    except (KeyError, TypeError, ValueError, AttributeError):
        raise Wrong(400, "wrong", 'A file is {"name": "a.pdf", "data": "<base64>"}.') from None


def _number(text: str) -> bool:
    return text.isascii() and text.isdigit() and len(text) < 10


def _static(name: str) -> str:
    return (Path(__file__).parent / name).read_text("utf-8")


def _case(case: Case) -> dict[str, Any]:
    return {"id": case.id, "agent": case.agent, "tool": case.tool, "arguments": case.arguments, "preview": case.preview,
            "asked_by": case.requester, "status": case.status, "waits_for": case.role, "created": case.created,
            "deadline": case.deadline, "steps": case.given}  # fmt: skip


# -- the description -------------------------------------------------------


def _about(name: str, app: Runnable) -> dict[str, Any]:
    return {"name": name, "kind": app._what, "description": getattr(app, "description", "") or ""}


def describe(api: API) -> dict[str, Any]:
    """The API as OpenAPI, so that tools can make a client for your language."""
    text: dict[str, Any] = {"type": "string"}
    yes_no, number = {"type": "boolean"}, {"type": "number"}

    def thing(needed: Iterable[str] = (), **fields: Any) -> dict[str, Any]:
        return {"type": "object", "properties": fields, **({"required": list(needed)} if needed else {})}

    def many(of: dict[str, Any]) -> dict[str, Any]:
        return {"type": "array", "items": of}

    def content(schema: dict[str, Any], kind: str = "application/json") -> dict[str, Any]:
        return {"content": {kind: {"schema": schema}}}

    file = thing(["data"], name=text, type=text, data={"type": "string", "format": "byte"})
    result = thing(id=text, text=text, output={}, stopped=yes_no, blocked=yes_no, files=many(file), sources=many(text))
    job = thing(id=text, agent=text, status=text, created=number, due=number, ended=number, text=text, output={},
                files=many(file), error=text)  # fmt: skip
    case = thing(id=text, agent=text, tool=text, arguments={"type": "object"}, preview=text, asked_by=text, status=text,
                 waits_for=text, created=number, deadline=number)  # fmt: skip
    wrong = {"description": "An error", **content(thing(error=thing(type=text, message=text)))}
    who = {"name": "user", "in": "query", "schema": text, "description": "Only for keys of services."}

    def does(id: str, summary: str, gives: dict[str, Any], sends: dict[str, Any] | None = None, status: str = "200",
             where: Iterable[str] = (), more: Iterable[dict[str, Any]] = ()) -> dict[str, Any]:  # fmt: skip
        found = {"operationId": id, "summary": summary, "responses": {
            status: {"description": "It worked", **gives}, "default": wrong}}  # fmt: skip
        if sends:
            found["requestBody"] = {"required": True, **content(sends)}
        named = [{"name": n, "in": "path", "required": True, "schema": text} for n in where]
        return found | ({"parameters": [*named, *more]} if named or more else {})

    paths: dict[str, Any] = {}
    for name, app in api.apps.items():
        agent = isinstance(app, Agent)
        about = getattr(app, "description", "") or f"Run {name}"
        sent = {"input": text if agent else {}, "user": text, "key": text} | ({"files": many(file)} if agent else {})
        talk = {"chat": text} if agent else {}
        stream = {"stream": {"type": "boolean", "description": "Get events (text/event-stream) while it happens."}}
        answers = content(result)
        answers["content"]["text/event-stream"] = {"schema": text}
        paths[f"/agents/{name}/runs"] = {
            "post": does(f"run_{name}", about, answers, thing(["input"], **sent, **talk, **stream))
        }
        times = {"delay": text, "at": text}
        paths[f"/agents/{name}/jobs"] = {
            "post": does(
                f"later_{name}",
                f"{about}, later",
                content(job),
                thing(["input"], **sent, **times),
                "202",
                more=[{"name": "Idempotency-Key", "in": "header", "schema": text}],
            )
        }
        if agent:
            said = thing(messages=many(thing(role=text, text=text)))
            paths[f"/agents/{name}/chats/{{id}}"] = {
                "get": does(f"chat_{name}", "What was said in a chat", content(said), None, "200", ["id"], [who]),
                "delete": does(f"forget_chat_{name}", "Delete a chat", content(thing(deleted=yes_no)), None, "200",
                               ["id"], [who]),
            }  # fmt: skip
    paths["/jobs/{id}"] = {
        "get": does("job", "How a job stands", content(job), None, "200", ["id"], [who]),
        "delete": does("cancel_job", "Do not do it, or stop it", content(job), None, "200", ["id"], [who]),
    }
    paths["/approvals"] = {"get": does("approvals", "What waits for you", content(thing(approvals=many(case))))}
    decision = thing(["yes"], yes=yes_no, reason=text, arguments={"type": "object"})
    paths["/approvals/{id}"] = {"post": does("decide", "Say yes or no", content(case), decision, "200", ["id"])}
    doubt = thing(id=text, kind=text, agent=text, question=text, key=text, since=number, **{"for": text})
    paths["/doubts"] = {"get": does("doubts", "What waits after a crash", content(thing(doubts=many(doubt))))}
    said = thing(["answer"], answer={"enum": ["done", "again", "stop"]}, result={}, key=text)
    paths["/doubts/{id}"] = {"post": does("decide_doubt", "Say what to do", content(doubt), said, "202", ["id"])}
    if any(getattr(a, "people", None) for a in api.apps.values()):
        line = thing(role=text, text=text, name=text, files=many(text))
        talk = thing(id=text, agent=text, person=text, status={"enum": ["agent", "waiting", "person"]}, who=text,
                     reason=text, changed=number, unread=number, last=text)  # fmt: skip
        whole = thing(**talk["properties"], messages=many(line))
        does_it = thing(["do"], do={"enum": ["take", "say", "back"]}, text=text, key=text,
                        files=many(thing(["name", "data"], name=text, data=text)))  # fmt: skip
        paths["/desk/chats"] = {"get": does("desk", "Who waits for a person", content(thing(chats=many(talk))))}
        paths["/desk/chats/{id}"] = {
            "get": does("desk_chat", "One conversation", content(whole), None, "200", ["id"]),
            "post": does("desk_do", "Take it over, answer, or give it back", content(whole), does_it, "200", ["id"]),
        }
    from . import __version__

    made: dict[str, Any] = {"openapi": "3.1.0", "info": {"title": "surefoot", "version": __version__}, "paths": paths}
    if api.identity:
        made |= {"components": {"securitySchemes": {"key": {"type": "http", "scheme": "bearer"}}},
                 "security": [{"key": []}]}  # fmt: skip
    return made


def serve(api: API, host: str, port: int) -> None:
    """Run it until somebody stops it."""
    try:
        import uvicorn
    except ImportError:
        raise SurefootError("The server needs one more package: pip install uvicorn") from None

    class Server(uvicorn.Server):
        async def shutdown(self, sockets: Any = None) -> None:
            # Durable runs are put down first, so that nobody waits for them, and another server goes on with them.
            pausing = asyncio.create_task(api.stop())
            await super().shutdown(sockets)
            await pausing

    server = Server(
        uvicorn.Config(api, host=host, port=port, server_header=False, timeout_graceful_shutdown=25, lifespan="on")
    )
    server.run()
    if not server.started:
        raise SurefootError(f"The server could not start at {host}:{port}. The reason is above.")
