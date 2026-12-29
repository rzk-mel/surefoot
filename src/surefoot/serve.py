"""`surefoot serve --mcp`: let other programs use your agents, such as Claude, an editor, or another agent.

Every agent and flow in the file becomes one tool. Speaks the same two
versions of the protocol as the client.
"""

from __future__ import annotations

import base64
import json
import os
import secrets
import sys
import threading
from collections.abc import Callable
from concurrent.futures import Future
from functools import partial
from http.server import BaseHTTPRequestHandler
from typing import Any
from urllib.parse import urlsplit

from . import engine, questions
from .agent import Agent, Runnable
from .dev.server import _Server
from .engine import Ask
from .errors import SurefootError
from .files import File, handed, pack
from .loop import submit
from .mcp import _META, LEGACY, MODERN, Refused
from .outside import plain_name
from .schema import to_text
from .tools import Tool

_LIMIT = 4_000_000  # bytes of one request


async def _refuse(_: Ask) -> bool | str:
    return "Nobody can be asked here. The owner has to allow this tool with approve= or ask=False."


async def _no_answer(_: questions.Question) -> questions.Answer:
    return None


class Server:
    """Answers messages. The two ways to transport them are below."""

    def __init__(self, apps: dict[str, Runnable], tools: list[Tool] | None = None) -> None:
        self.apps: dict[str, Runnable | Tool] = {}
        everything: list[tuple[str, Runnable | Tool]] = [*apps.items(), *((t.name, t) for t in tools or ())]
        for name, app in everything:
            if (plain := plain_name(name)) in self.apps:
                raise SurefootError(f"Two things to serve are called {plain!r}.")
            self.apps[plain] = app
        self.info = {"name": "surefoot", "version": _version()}

    async def answer(self, message: Any) -> dict[str, Any] | None:
        """The response to one message, or None if there is nothing to say."""
        if not isinstance(message, dict) or not isinstance(message.get("method"), str):
            return _error(None, -32600, "not a request")
        if "id" not in message:
            return None
        params = message.get("params")
        params = params if isinstance(params, dict) else {}
        meta = params.get("_meta") if isinstance(params.get("_meta"), dict) else {}
        version = (meta or {}).get(f"{_META}protocolVersion")
        try:
            if version not in (None, MODERN):
                raise Refused(-32022, "Unsupported protocol version",
                              {"supported": [MODERN, *LEGACY], "requested": version})  # fmt: skip
            result = await self._do(message["method"], params)
        except Refused as error:
            return _error(message["id"], error.code, str(error), error.data)
        if version:
            result = {"resultType": "complete", **result, "_meta": {f"{_META}serverInfo": self.info}}
        return {"jsonrpc": "2.0", "id": message["id"], "result": result}

    async def _do(self, method: str, params: dict[str, Any]) -> dict[str, Any]:
        fresh = {"ttlMs": 0, "cacheScope": "private"}
        if method == "server/discover":
            return {"supportedVersions": [MODERN, *LEGACY], "capabilities": {"tools": {}}, **fresh}
        if method == "initialize":
            wanted = params.get("protocolVersion")
            chosen = wanted if wanted in LEGACY else LEGACY[0]
            return {"protocolVersion": chosen, "capabilities": {"tools": {}}, "serverInfo": self.info}
        if method == "ping":
            return {}
        if method == "tools/list":
            return {"tools": [_describe(name, app) for name, app in self.apps.items()], **fresh}
        if method == "tools/call":
            app = self.apps.get(str(params.get("name")))
            if app is None:
                raise Refused(-32602, f"Unknown tool: {params.get('name')}")
            arguments = params.get("arguments") or {}
            try:
                (text, files), failed = await _use(app, arguments), False
            except Exception as error:
                text, files, failed = f"{type(error).__name__}: {error}", [], True
            shown = [{"type": "image", "data": pack(f)["data"], "mimeType": f.type} for f in files if f.is_image]
            return {"content": [{"type": "text", "text": text}, *shown], "isError": failed}
        raise Refused(-32601, f"Method not found: {method}")


def _version() -> str:
    from . import __version__

    return __version__


def _error(id: Any, code: int, message: str, data: Any = None) -> dict[str, Any]:
    return {"jsonrpc": "2.0", "id": id, "error": {"code": code, "message": message} | ({"data": data} if data else {})}


def _describe(name: str, app: Runnable | Tool) -> dict[str, Any]:
    if isinstance(app, Tool):
        about, schema, reads = app.description, app.schema, app.effect == "read"
    else:
        about = getattr(app, "description", "") or f"Hand a task to {name}."
        text = {"type": "string", "description": "The task, with everything needed to do it."}
        schema = {"type": "object", "properties": {"task": text}, "required": ["task"]}
        reads = isinstance(app, Agent) and not app.sources and all(t.effect == "read" for t in app.tools.values())
    return {"name": name, "description": about, "inputSchema": schema, "annotations": {"readOnlyHint": reads}}


async def _use(app: Runnable | Tool, arguments: dict[str, Any]) -> tuple[str, list[File]]:
    if isinstance(app, Tool):
        value = await app.call(arguments)
        got = handed(value)
        return (got.text, got.files) if got else (to_text(value), [])
    task = arguments.get("task")
    if not isinstance(task, str) or not task.strip():
        raise SurefootError("The argument 'task' has to be a text.")
    result = await app.arun(task)
    return result.text if isinstance(result.output, str) else to_text(result.output), result.files


# -- standard streams ------------------------------------------------------


def serve_stdio(server: Server) -> None:
    """One message per line. Everything the agents print goes to stderr, because stdout belongs to the protocol."""
    engine.asker, questions.answerer = _refuse, _no_answer
    source, target = sys.stdin.buffer, os.fdopen(os.dup(sys.stdout.fileno()), "wb")
    sys.stdout.flush()
    os.dup2(sys.stderr.fileno(), sys.stdout.fileno())
    lock = threading.Lock()
    working: dict[Any, Future[Any]] = {}

    def send(answer: dict[str, Any] | None) -> None:
        if answer is not None:
            with lock:
                target.write(json.dumps(answer, ensure_ascii=False).encode() + b"\n")
                target.flush()

    def done(id: Any, future: Future[Any]) -> None:
        working.pop(id, None)
        if not future.cancelled():
            send(future.result())

    for line in source:
        if not line.strip():
            continue
        try:
            message = json.loads(line)
        except ValueError:
            send(_error(None, -32700, "not JSON"))
            continue
        if isinstance(message, dict) and message.get("method") == "notifications/cancelled":
            if job := working.get(message.get("params", {}).get("requestId")):
                job.cancel()
            continue
        id = message.get("id") if isinstance(message, dict) else None
        job = submit(server.answer(message))
        working[id] = job
        job.add_done_callback(partial(done, id))
    for job in list(working.values()):  # the other side has left
        job.cancel()


# -- HTTP ------------------------------------------------------------------


def _plain_header(value: str | None) -> str | None:
    if value and value.startswith("=?base64?") and value.endswith("?="):
        try:
            return base64.b64decode(value[9:-2], validate=True).decode()
        except ValueError:
            return None
    return value


class _Handler(BaseHTTPRequestHandler):
    server_version, sys_version = "surefoot", ""
    protocol_version = "HTTP/1.1"
    timeout = 60
    mcp: Server
    token = ""

    def log_message(self, *_: Any) -> None:
        pass

    def _send(self, status: int, data: dict[str, Any] | None) -> None:
        body = b"" if data is None else json.dumps(data, ensure_ascii=False).encode()
        self.send_response(status)
        if body:
            self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def _refused(self) -> tuple[int, str] | None:
        local = ("127.0.0.1", "localhost")
        host, origin = self.headers.get("Host", ""), self.headers.get("Origin")
        if urlsplit(f"//{host}").hostname not in local:
            return 421, "wrong host"  # another domain that points to this computer
        if origin is not None and urlsplit(origin).hostname not in local:
            return 403, "requests from other websites are not allowed"
        sent = self.headers.get("Authorization", "").encode()
        if self.token and not secrets.compare_digest(sent, f"Bearer {self.token}".encode()):
            return 401, "wrong key"
        if urlsplit(self.path).path != "/mcp":
            return 404, "the address ends with /mcp"
        return None

    def do_GET(self) -> None:
        self._send(405, _error(None, -32600, "send messages with POST"))

    do_DELETE = do_GET

    def do_POST(self) -> None:
        try:
            length = int(self.headers.get("Content-Length") or 0)
        except ValueError:
            length = -1
        if not 0 <= length <= _LIMIT:
            self.close_connection = True
            self._send(413, _error(None, -32600, "too large"))
            return
        raw = self.rfile.read(length)
        if refused := self._refused():
            self._send(refused[0], _error(None, -32600, refused[1]))
            return
        try:
            message = json.loads(raw)
        except ValueError:
            self._send(400, _error(None, -32700, "not JSON"))
            return
        if wrong := self._mismatch(message):
            self._send(400, _error(message.get("id"), -32020, f"Header mismatch: {wrong}"))
            return
        answer = submit(self.mcp.answer(message)).result()
        if answer is None:
            self._send(202, None)
            return
        code = answer.get("error", {}).get("code")
        self._send({-32601: 404, -32022: 400, -32600: 400}.get(code, 200), answer)

    def _mismatch(self, message: Any) -> str:
        """The headers have to say the same as the body, so that nothing in between is fooled."""
        params = message.get("params") if isinstance(message, dict) else None
        meta = params.get("_meta") if isinstance(params, dict) else None
        version = meta.get(f"{_META}protocolVersion") if isinstance(meta, dict) else None
        if version is None:
            return ""  # an old client; its version had no such rule
        expected = {"MCP-Protocol-Version": version, "Mcp-Method": message.get("method")}
        if message.get("method") == "tools/call":
            expected["Mcp-Name"] = message["params"].get("name")
        for name, value in expected.items():
            if _plain_header(self.headers.get(name)) != value:
                return f"{name} does not match the body"
        return ""


def http_server(server: Server, port: int, token: str = "") -> _Server:
    """Only for this computer. ``token`` is needed in every request, if it is given."""
    engine.asker, questions.answerer = _refuse, _no_answer
    handler = type("Handler", (_Handler,), {"mcp": server, "token": token})
    return _Server(("127.0.0.1", port), handler)


def serve_http(server: Server, port: int, token: str, say: Callable[[str], None] = print) -> None:
    running = http_server(server, port, token)
    say(f"Serving {', '.join(server.apps)} at http://localhost:{running.server_port}/mcp\nStop with Ctrl+C.")
    try:
        running.serve_forever()
    except KeyboardInterrupt:
        say("")
    finally:
        running.server_close()
