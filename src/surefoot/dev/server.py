"""`surefoot dev`: a playground and the record of all runs, in the browser.

Only for your own computer. It listens on 127.0.0.1, and every request needs
a token that other websites cannot read.
"""

from __future__ import annotations

import asyncio
import base64
import contextlib
import json
import os
import secrets
import socket
import socketserver
import threading
import traceback
from concurrent.futures import Future
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from importlib.resources import files
from pathlib import Path
from typing import Any, cast
from urllib.parse import parse_qs, urlsplit

from .. import engine, questions, record
from ..actions import get_action, undo_action
from ..agent import Agent, Runnable, Stream
from ..approvals import Approval
from ..engine import Answer, Ask, Event
from ..errors import SurefootError
from ..files import File, handed, pack, sniff
from ..flow import Flow
from ..load import load
from ..loop import submit
from ..questions import Answer as Reply
from ..questions import Question
from ..schema import plain

_BODY_LIMIT = 2_000_000
_FILES_LIMIT = 40_000_000  # for messages, which can have pictures


class Studio:
    """The state behind the page."""

    def __init__(self, file: Path) -> None:
        self.file, self.token = file, secrets.token_urlsafe(24)
        self.changed, self.apps, self.problem = 0.0, dict[str, Runnable](), ""
        self.chats: dict[str, list[dict[str, Any]]] = {}
        self.live: dict[str, Stream] = {}
        self.questions: dict[str, Future[Any]] = {}
        self.lock = threading.Lock()

    def refresh(self) -> None:
        """Read the file again if it or a file next to it was saved."""
        with self.lock:
            newest = max((f.stat().st_mtime for f in self.file.parent.glob("*.py")), default=0.0)
            if newest == self.changed:
                return
            self.changed = newest
            try:
                self.apps, self.problem = load(self.file), ""
            except Exception:
                self.problem = traceback.format_exc(limit=-3)

    async def ask(self, ask: Ask) -> Answer:
        """Wait for a click in the browser."""
        answer = await self._wait(ask.id)
        return answer if isinstance(answer, str | dict) else bool(answer)

    async def question(self, question: Question) -> Reply:
        """Wait for a form in the browser."""
        answer = await self._wait(question.id)
        return answer if isinstance(answer, dict) or answer is False else None

    async def _wait(self, id: str) -> Any:
        run = engine.current.get()
        if run is None or run.emit is None:  # not started by the page, so nobody sees the question
            return None
        answer = self.questions.setdefault(id, Future())
        try:
            while not answer.done():
                if run.halted:  # the user pressed stop or closed the page
                    return None
                await asyncio.wait([asyncio.wrap_future(answer)], timeout=0.3)
            return answer.result()
        finally:
            self.questions.pop(id, None)

    def describe(self) -> dict[str, Any]:
        self.refresh()
        apps = [_describe(name, app) for name, app in self.apps.items()]
        return {"apps": apps, "problem": self.problem, "file": self.file.name}


def _describe(name: str, app: Runnable) -> dict[str, Any]:
    if isinstance(app, Agent):
        tools: list[dict[str, Any]] = [
            {"name": t.name, "description": t.description, "effect": t.effect, "ask": t.ask} for t in app.tools.values()
        ]
        if not app._loaded:
            about = "Its tools are fetched with the first message."
            tools += [{"name": s.label, "description": about, "effect": None, "ask": True} for s in app.sources]
        text = app.instructions() if callable(app.instructions) else app.instructions
        models = [m.name for m in app.models]
        return {"name": name, "kind": "agent", "models": models, "instructions": text, "tools": tools,
                "rules": _rules(app)}  # fmt: skip
    inside = list(app.steps.values()) if isinstance(app, Flow) else []
    steps = [{"name": s.name, "after": s.after} for s in inside]
    rules = any(isinstance(s.work, Agent) and _rules(s.work) for s in inside)
    return {"name": name, "kind": "flow", "steps": steps, "rules": rules}


def _agents(app: Runnable) -> list[Agent]:
    found = [s.work for s in app.steps.values()] if isinstance(app, Flow) else [app]
    return [a for a in found if isinstance(a, Agent)]


def _approvals(app: Runnable) -> list[Approval]:
    return [a.approve for a in _agents(app) if isinstance(a.approve, Approval)]


def _rules(agent: Agent) -> bool:
    """Whether it has to know the user: for its memory, approvals, limits, or for documents not everybody may see."""
    return (
        isinstance(agent.approve, Approval)
        or bool(agent.limits and agent.limits.about_users)
        or bool(agent.memory and not agent.memory.shared)
        or any(t.knowledge.access for t in agent.tools.values() if hasattr(t, "knowledge"))
    )


def packed(file: File) -> dict[str, str]:
    return pack(file) if file.is_image else {"name": file.name, "type": file.type}


def _event(event: Event) -> dict[str, Any]:
    data = event.data
    if event.type == "question":
        data = {**plain(data), "host": data.host, "choices": {n: list(questions.choices(s).items())
                                                             for n, s in data.fields.items()}}  # fmt: skip
    if event.type == "tool_end":
        got = handed(data["value"])
        data = {"ok": data["ok"], "seconds": data["seconds"], "files": [packed(f) for f in got.files] if got else [],
                "undo": data["action"] if data["action"] and get_action(data["action"]).can_undo else ""}  # fmt: skip
    if event.type == "done":
        data = {"seconds": data.seconds, "cost": data.cost, "stopped": data.stopped, "in": data.usage.input,
                "out": data.usage.output, "sources": [str(s) for s in data.sources]}  # fmt: skip
    return {"type": event.type, "text": event.text, "name": event.name, "run": event.run, "data": data}


class _Handler(BaseHTTPRequestHandler):
    studio: Studio
    server_version, sys_version = "surefoot", ""

    def log_message(self, *_: Any) -> None:
        pass

    # -- checks ------------------------------------------------------------

    def _allowed(self) -> bool:
        port = cast(ThreadingHTTPServer, self.server).server_port
        if self.headers.get("Host") not in (f"127.0.0.1:{port}", f"localhost:{port}"):
            self._send(421, {"error": "wrong host"})  # another domain that points to this computer
            return False
        if self.path.startswith("/api/") and not secrets.compare_digest(
            self.headers.get("X-Surefoot", "").encode(), self.studio.token.encode()
        ):
            self._send(403, {"error": "Reload the page: surefoot dev was restarted."})
            return False
        return True

    def _send(
        self, status: int, data: Any, kind: str = "application/json", extra: dict[str, str] | None = None
    ) -> None:
        body = data if isinstance(data, bytes) else json.dumps(data, ensure_ascii=False, default=plain).encode()
        self.send_response(status)
        self.send_header("Content-Type", f"{kind}; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Cache-Control", "no-store")
        for name, value in (extra or {}).items():
            self.send_header(name, value)
        self.end_headers()
        self.wfile.write(body)

    # -- routes ------------------------------------------------------------

    def do_GET(self) -> None:
        if not self._allowed():
            return
        url = urlsplit(self.path)
        query = {k: v[0] for k, v in parse_qs(url.query).items()}
        if url.path == "/":
            self._page()
        elif url.path == "/api/apps":
            self._send(200, self.studio.describe())
        elif url.path == "/api/runs":
            self._send(200, record.list_runs(50, query.get("before", ""), query.get("q", "")))
        elif url.path.startswith("/api/files/"):
            data = record.stored_file(url.path.removeprefix("/api/files/"))
            kind = sniff(data) if data else ""
            if data and kind:
                self._send(200, data, kind)
            else:
                self._send(404, {"error": "This file is not in the record."})
        elif url.path.startswith("/api/runs/"):
            run = record.get_run(url.path.removeprefix("/api/runs/"))
            self._send(200 if run else 404, run or {"error": "This run is not in the record."})
        else:
            self._send(404, {"error": "not found"})

    def do_POST(self) -> None:
        if not self._allowed():
            return
        length = int(self.headers.get("Content-Length") or 0)
        if length > (_FILES_LIMIT if self.path == "/api/chat" else _BODY_LIMIT):
            self.close_connection = True
            self._send(413, {"error": "too large"})
            return
        try:
            body = json.loads(self.rfile.read(length) or b"{}")
        except ValueError:
            self._send(400, {"error": "not JSON"})
            return
        if self.path == "/api/chat":
            self._chat(body)
        elif self.path == "/api/answer":
            # A quick click can arrive before ask() waits for it.
            waiting = self.studio.questions.setdefault(str(body.get("id")), Future())
            if not waiting.done():
                waiting.set_result(body.get("answer", False))
            self._send(200, {"ok": True})
        elif self.path == "/api/undo":
            self._undo(body)
        elif self.path == "/api/decide":
            self._decide(body)
        elif self.path in ("/api/stop", "/api/say"):
            stream = self.studio.live.get(str(body.get("chat")))
            if stream and self.path == "/api/stop":
                stream.stop()
            elif stream:
                stream.say(str(body.get("text", "")))
            self._send(200, {"ok": bool(stream)})
        else:
            self._send(404, {"error": "not found"})

    def _undo(self, body: dict[str, Any]) -> None:
        app = self.studio.apps.get(str(body.get("app")))
        tools = {n: t for a in _agents(app) for n, t in a.tools.items()} if app else {}
        try:
            submit(undo_action(str(body.get("id")), tools, "surefoot dev")).result()
            self._send(200, {"ok": True})
        except Exception as error:  # also from the tool
            self._send(400, {"error": str(error)})

    def _decide(self, body: dict[str, Any]) -> None:
        """Somebody agrees or not. On this page you can play every person; it is for your own computer."""
        app = self.studio.apps.get(str(body.get("app")))
        found = _approvals(app) if app else []
        id, by, change = str(body.get("id")), str(body.get("by")), body.get("arguments")
        try:
            for approval in found:
                with contextlib.suppress(SurefootError):
                    approval.get(id)
                    break
            else:
                raise SurefootError("This request is not known here.")
            if approval.identity:
                by = approval.identity.verify(str(body.get("proof") or ""))
            case = (
                approval.approve(id, by=by, arguments=change if isinstance(change, dict) else None)
                if body.get("yes")
                else approval.refuse(id, by=by, reason=str(body.get("reason") or ""))
            )
            self._send(200, {"status": case.status})
        except SurefootError as error:
            self._send(400, {"error": str(error)})

    def _page(self) -> None:
        nonce = secrets.token_urlsafe(16)
        page = files("surefoot.dev").joinpath("page.html").read_text("utf-8")
        page = page.replace("__NONCE__", nonce).replace("__TOKEN__", self.studio.token)
        own = f"style-src 'nonce-{nonce}'; script-src 'nonce-{nonce}'"
        policy = f"default-src 'none'; connect-src 'self'; img-src data: blob:; {own}"
        self._send(
            200, page.encode(), "text/html", {"Content-Security-Policy": policy, "Referrer-Policy": "no-referrer"}
        )

    def _chat(self, body: dict[str, Any]) -> None:
        """Run once and send the events as they happen, one JSON object per line."""
        studio, chat = self.studio, str(body.get("chat", ""))
        self.send_response(200)
        self.send_header("Content-Type", "application/x-ndjson; charset=utf-8")
        self.send_header("Cache-Control", "no-store")
        self.send_header("Connection", "close")
        self.end_headers()

        def send(item: dict[str, Any]) -> None:
            self.wfile.write(json.dumps(item, ensure_ascii=False, default=plain).encode() + b"\n")
            self.wfile.flush()

        try:
            studio.refresh()
            if studio.problem:
                raise SurefootError(studio.problem)
            app = studio.apps[body["app"]]
            text, user = str(body["text"]), body.get("user") or None
            if user and (proven := [a.identity for a in _approvals(app) if a.identity]):
                user = proven[0].verify(str(user))
            if isinstance(app, Agent):
                files = [File(base64.b64decode(f["data"]), str(f["name"])) for f in body.get("files", ())]
                changes = {k: body[k] for k in ("instructions", "model") if body.get(k)}
                app = app.copy(**changes) if changes else app
                stream = app.stream(text, history=studio.chats.get(chat, []), user=user, files=files)
            else:
                stream = app.stream(text, user=user)
            studio.live[chat] = stream
            for event in stream:
                send(_event(event))
            if messages := stream.result().messages:
                studio.chats[chat] = messages
        except (BrokenPipeError, ConnectionResetError):
            pass  # the page was closed; leaving the loop stops the run
        except Exception as error:
            text = str(error) if isinstance(error, SurefootError) else f"{type(error).__name__}: {error}"
            with contextlib.suppress(OSError):
                send({"type": "error", "text": text})
        finally:
            studio.live.pop(chat, None)
        self.close_connection = True


class _Server(ThreadingHTTPServer):
    daemon_threads = True
    # On Windows this option would let a second server take a port that is in use, without any error.
    allow_reuse_address = os.name != "nt"

    def server_bind(self) -> None:
        if hasattr(socket, "SO_EXCLUSIVEADDRUSE"):  # only on Windows
            self.socket.setsockopt(socket.SOL_SOCKET, socket.SO_EXCLUSIVEADDRUSE, 1)
        socketserver.TCPServer.server_bind(self)
        # HTTPServer would look up the name of this computer here, which can take seconds.
        self.server_name, self.server_port = self.server_address[:2]  # type: ignore[assignment]


def make_server(file: Path, port: int = 0) -> tuple[_Server, Studio]:
    """A server that is ready to start. Port 0 picks a free one."""
    studio = Studio(file)
    engine.asker, questions.answerer = studio.ask, studio.question
    handler = type("Handler", (_Handler,), {"studio": studio})
    return _Server(("127.0.0.1", port), handler), studio


def serve(file: Path, port: int, open_browser: bool) -> None:
    server, studio = make_server(file, port)
    studio.refresh()
    url = f"http://localhost:{server.server_address[1]}"
    print(f"surefoot dev is running at {url}\nEdit {file.name} and send a new message. Stop with Ctrl+C.")
    if studio.problem:
        print(studio.problem)
    if open_browser:
        import webbrowser

        threading.Timer(0.3, webbrowser.open, [url]).start()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print()
    finally:
        server.server_close()
