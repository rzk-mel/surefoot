"""Real programs and real HTTP. The new protocol is checked against the official package."""

import asyncio
import http.client
import json
import sys
import textwrap
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from surefoot import MCP, Agent, Flow, SurefootError, tool
from surefoot.cli import main
from surefoot.errors import BadValue
from surefoot.mcp import _header, _label, _mirrored, _split
from surefoot.serve import Server, http_server
from surefoot.testing import Scripted, call

OFFICIAL = """
from mcp.server.mcpserver import MCPServer
s = MCPServer("shop")

@s.tool()
def stock(product: str) -> int:
    "Items left."
    return 12

@s.tool()
def buy(product: str) -> dict:
    "Order more."
    return {"ordered": product}

s.run()
"""
# The protocol from before July 2026, with some trouble on demand.
OLD = """
import json, os, sys, time
how = sys.argv[1] if len(sys.argv) > 1 else ""
print("starting", file=sys.stderr, flush=True)
if how == "crash":
    sys.exit("no key given")
print("this line is not JSON", flush=True)
def say(id, **more):
    print(json.dumps({"jsonrpc": "2.0", "id": id, **more}), flush=True)
for line in sys.stdin:
    m = json.loads(line)
    if "id" not in m or "method" not in m:
        continue
    id, p = m["id"], m.get("params", {})
    if m["method"] == "initialize":
        say(99, method="ping")
        say(id, result={"protocolVersion": "1999" if how == "ancient" else "2025-06-18", "capabilities": {}})
    elif m["method"] == "tools/list":
        page = p.get("cursor")
        names = ["env", "slow"] if page else ["quit", "bad", "ask.me"]
        tools = [{"name": n, "description": how or "x", "inputSchema": {"type": "object"}} for n in names]
        say(id, result={"tools": tools} | ({} if page else {"nextCursor": "2"}))
    elif m["method"] == "tools/call":
        if p["name"] == "quit":
            sys.exit("bye")
        if p["name"] == "slow":
            time.sleep(1)
        if p["name"] == "ask.me":
            say(id, result={"resultType": "input_required"})
        elif p["name"] == "bad":
            say(id, result={"isError": True, "content": [{"type": "text", "text": "no such shelf"}]})
        else:
            say(id, result={"content": [], "structuredContent": sorted(os.environ)})
    elif how != "mute":
        say(id, error={"code": -32601, "message": "unknown"})
"""


def program(folder, text, *arguments):
    file = folder / "server.py"
    file.write_text(textwrap.dedent(text), "utf-8")
    return [sys.executable, str(file), *arguments]


def use(source, *calls):
    agent = Agent(model=Scripted(*calls, "done"), tools=[source], approve="auto")
    result = agent.run("?")
    return agent, [m["text"] for m in result.messages if m["role"] == "tool"]


def test_the_official_server(project):
    shop = MCP(program(project, OFFICIAL), name="shop", read=["stock"])
    agent, texts = use(shop, call("shop_stock", product="tea"), call("shop_buy", product="tea"), call("shop_stock"))
    assert texts[0] == "12"
    assert json.loads(texts[1]) == {"ordered": "tea"}
    assert texts[2].startswith("Error")
    assert {t.name: t.ask for t in agent.tools.values()} == {"shop_stock": False, "shop_buy": True}
    assert agent.tools["shop_stock"](product="tea") == "12"  # also works as a function
    assert next(iter(shop._links.values()))[""].version == "2026-07-28"
    copied = agent.copy(model=Scripted(call("shop_stock", product="x"), "ok"))
    assert copied.run("?").text == "ok"
    shop.close()


def test_an_old_server_and_its_troubles(project, monkeypatch):
    monkeypatch.setenv("MY_SECRET", "s")
    monkeypatch.setenv("WANTED", "w")
    old = MCP(program(project, OLD), env=["WANTED"], timeout=0.5)
    agent, texts = use(old, call("env"), call("bad"), call("ask_me"), call("slow"), call("quit"))
    assert list(agent.tools) == ["quit", "bad", "ask_me", "env", "slow"]
    seen = json.loads(texts[0])
    assert "WANTED" in seen
    assert "MY_SECRET" not in seen
    assert texts[1] == "Error: no such shelf"
    assert "keeps asking" in texts[2]
    assert "no answer from server.py within 0.5 seconds" in texts[3]
    time.sleep(0.8)
    again = agent.copy(model=Scripted(call("quit"), call("env"), "ok")).run("?")  # starts the program again
    assert "bye" in again.messages[2]["text"]
    assert "WANTED" in again.messages[4]["text"]


def test_a_server_that_ignores_unknown_messages(project):
    _, texts = use(MCP(program(project, OLD, "mute")), call("bad"))
    assert texts == ["Error: no such shelf"]


@pytest.mark.parametrize(
    ("how", "message"), [("crash", "(?s)has ended.*no key given"), ("ancient", "speaks version '1999'")]
)
def test_servers_that_do_not_start(project, how, message):
    with pytest.raises(SurefootError, match=message):
        use(MCP(program(project, OLD, how)))


def test_choosing_tools(project):
    command = program(project, OLD)
    agent, _ = use(MCP(command, only=["bad", "env"], read=["env"]))
    assert {t.name: t.ask for t in agent.tools.values()} == {"bad": True, "env": False}
    with pytest.raises(SurefootError, match=r"has no tool 'nope'\. It has: ask\.me, bad"):
        use(MCP(command, read=["nope"]))
    with pytest.raises(SurefootError, match="list of tool names"):
        MCP(command, only="bad")
    with pytest.raises(SurefootError, match="Two tools are called"):
        Agent(model=Scripted("x"), tools=[MCP(command), MCP(command)]).run("?")


def test_mistakes():
    with pytest.raises(SurefootError, match="not installed"):
        use(MCP("no-such-program-here"))
    with pytest.raises(SurefootError, match="address"):
        MCP("")
    with pytest.raises(SurefootError, match="Use env="):
        MCP("x", key="K")
    with pytest.raises(SurefootError, match="cannot be reached"):
        use(MCP("http://127.0.0.1:1/mcp"))
    with pytest.raises(SurefootError, match="NO_SUCH_KEY is not set"):
        use(MCP("http://127.0.0.1:1/mcp", key="NO_SUCH_KEY"))


def test_the_lock(project, capsys):
    program(project, OLD)
    app = project / "app.py"
    app.write_text(
        "import sys\nfrom surefoot import Agent, MCP\nfrom surefoot.testing import Scripted\n"
        "how = 'one'\n"
        f"command = [sys.executable, {str(project / 'server.py')!r}, how]\n"
        "a = Agent(model=Scripted('ok'), tools=[MCP(command, name='old')])\n"
    )
    assert main(["tools", str(app)]) == 0
    assert "asks first   old_bad" in capsys.readouterr().out
    assert main(["lock", str(app)]) == 0
    assert "+ bad" in capsys.readouterr().out
    assert main(["run", str(app), "?"]) == 0
    app.write_text(app.read_text().replace("'one'", "'two'"))  # the server now describes its tools differently
    assert main(["run", str(app), "?"]) == 1
    assert "has changed its tool" in capsys.readouterr().err
    assert main(["lock", str(app)]) == 0
    assert "~ bad" in capsys.readouterr().out
    lock = project / "surefoot.lock"
    known = json.loads(lock.read_text())
    del known["old"]["bad"]
    lock.write_text(json.dumps(known))
    with pytest.warns(UserWarning, match="new tools that are not in surefoot.lock, so they are left out: bad"):
        assert main(["run", str(app), "?"]) == 0
    lock.write_text("{")
    assert main(["run", str(app), "?"]) == 1
    app.write_text("from surefoot import Agent\na = Agent(model='ollama/x')\n")
    assert main(["lock", str(app)]) == 1


def test_names_without_secrets():
    assert _label("https://u:p@x.example/mcp?key=1", []) == "x.example/mcp"
    assert _label("", ["npx", "-y", "@acme/files", "./docs"]) == "@acme/files"
    assert _label("", ["/usr/bin/python3", "/home/me/server.py"]) == "server.py"
    assert _label("", ["python", "-c", "secret"]) == "python"
    assert _split('run "a b" c') == ["run", "a b", "c"]


def test_values_in_headers():
    assert _header("us-west1") == "us-west1"
    assert _header(True) == "true"
    assert _header(" padded ") == "=?base64?IHBhZGRlZCA=?="
    assert _header("=?base64?literal?=") == "=?base64?PT9iYXNlNjQ/bGl0ZXJhbD89?="
    inner = {"type": "object", "properties": {"b": {"type": "integer", "x-mcp-header": "B"}}}
    assert _mirrored({"properties": {"a": inner}}) == {"B": ("a", "b")}
    text = {"type": "string", "x-mcp-header": "A"}
    for wrong in (
        {"properties": {"a": {"type": "number", "x-mcp-header": "A"}}},
        {"properties": {"a": {"type": "string", "x-mcp-header": "A\r\nB"}}},
        {"properties": {"a": text, "b": {**text, "x-mcp-header": "a"}}},
        {"properties": {"a": {"type": "array", "items": text}}},
    ):
        with pytest.raises(BadValue, match="header"):
            _mirrored(wrong)


def old_http(replies):
    """An HTTP server that answers with prepared responses: status, headers, body or a function of the request."""
    seen = []

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *_):
            pass

        def do_POST(self):
            message = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            seen.append((message, dict(self.headers)))
            status, headers, body = replies(message, self.headers)
            data = (body if isinstance(body, str) else json.dumps(body)).encode()
            self.send_response(status)
            for k, v in {**headers, "Content-Length": len(data)}.items():
                self.send_header(k, str(v))
            self.end_headers()
            self.wfile.write(data)

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    server.daemon_threads = True
    threading.Thread(target=server.serve_forever, args=(0.05,), daemon=True).start()
    return server, seen


def test_an_old_server_with_an_address():
    sessions = []

    def reply(m, headers):
        ok = {"jsonrpc": "2.0", "id": m.get("id")}
        if m["method"] == "initialize":
            sessions.append(f"s{len(sessions)}")
            return 200, {"Mcp-Session-Id": sessions[-1]}, {**ok, "result": {"protocolVersion": "2025-11-25"}}
        if headers.get("Mcp-Session-Id") is None:
            return 400, {}, "Missing session ID"
        if headers["Mcp-Session-Id"] != sessions[-1]:
            return 404, {}, "gone"
        if "id" not in m:
            return 202, {}, ""
        if m["method"] == "tools/list":
            return 200, {}, {**ok, "result": {"tools": [{"name": "hi", "inputSchema": {"type": "object"}}]}}
        note = {"jsonrpc": "2.0", "method": "notifications/progress"}
        if len([1 for s in seen if s[0]["method"] == "tools/call"]) == 1:
            sessions.append("restarted")  # the server forgets its sessions
        items = [{"type": "text", "text": "a"}, {"type": "image", "data": ""}, {"type": "resource_link", "uri": "u"},
                 {"type": "resource", "resource": {"text": "b"}}]  # fmt: skip
        events = f": hello\n\ndata: {json.dumps(note)}\n\ndata: nonsense\n\n"
        events += f"data: {json.dumps({**ok, 'result': {'content': items}})}\n\n"
        return 200, {"Content-Type": "text/event-stream"}, events

    server, seen = old_http(reply)
    _, texts = use(MCP(f"http://127.0.0.1:{server.server_port}/"), call("hi"), call("hi"), call("hi"))
    shown = "a\n[image that cannot be shown as text]\n[link: u]\nb"
    assert texts == [shown, texts[1], shown]
    assert "the session has ended, try again" in texts[1]
    server.shutdown()
    server.server_close()


@pytest.mark.parametrize(
    ("reply", "message"),
    [
        ((302, {"Location": "https://new.example/mcp"}, ""), "has moved to https://new.example/mcp"),
        ((500, {}, "oops"), "it answered 500: oops"),
        ((200, {"Content-Type": "text/event-stream"}, "data: {}\n\n"), "ended before the answer"),
        (
            (400, {}, {"error": {"code": -32022, "message": "Unsupported", "data": {"supported": ["2027-01-01"]}}}),
            "cannot be used: Unsupported",
        ),
    ],
)
def test_addresses_that_do_not_work(reply, message):
    server, _ = old_http(lambda *_: reply)
    with pytest.raises(SurefootError, match=message):
        use(MCP(f"http://127.0.0.1:{server.server_port}/"))
    server.shutdown()
    server.server_close()


def test_an_old_server_with_an_address_asks_in_the_stream(monkeypatch):
    from surefoot import questions

    async def answer(question):
        return {"seats": 3}

    monkeypatch.setattr(questions, "answerer", answer)
    fields = {"properties": {"seats": {"type": "integer"}}}
    ask = {"jsonrpc": "2.0", "id": "q1", "method": "elicitation/create",
           "params": {"message": "How many?", "requestedSchema": fields}}  # fmt: skip
    answers, arrived = [], threading.Event()

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *_):
            pass

        def send(self, status, body=b"", kind="application/json"):
            self.send_response(status)
            self.send_header("Content-Type", kind)
            self.end_headers()
            self.wfile.write(body)
            self.wfile.flush()

        def do_POST(self):
            m = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            ok = {"jsonrpc": "2.0", "id": m.get("id")}
            if m.get("id") == "q1":
                answers.append(m)
                arrived.set()
                self.send(202)
            elif m["method"] == "server/discover":
                self.send(400)
            elif m["method"] == "initialize":
                self.send(200, json.dumps({**ok, "result": {"protocolVersion": "2025-11-25"}}).encode())
            elif m["method"] == "tools/list":
                tools = [{"name": "book", "inputSchema": {"type": "object"}}]
                self.send(200, json.dumps({**ok, "result": {"tools": tools}}).encode())
            elif m["method"] == "tools/call":
                self.send(200, f"data: {json.dumps(ask)}\n\n".encode(), "text/event-stream")
                assert arrived.wait(5)
                text = {"content": [{"type": "text", "text": "booked"}]}
                self.wfile.write(f"data: {json.dumps({**ok, 'result': text})}\n\n".encode())
            else:
                self.send(202)

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    server.daemon_threads = True
    threading.Thread(target=server.serve_forever, args=(0.05,), daemon=True).start()
    _, texts = use(MCP(f"http://127.0.0.1:{server.server_port}/"), call("book"))
    assert texts == ["booked"]
    assert answers[0]["result"] == {"action": "accept", "content": {"seats": 3}}
    server.shutdown()
    server.server_close()


def test_repeated_arguments_in_headers():
    schema = {"type": "object", "properties": {"region": {"type": "string", "x-mcp-header": "Region"}}}
    bad = {"properties": {"n": {"type": "number", "x-mcp-header": "N"}}}

    def reply(m, _):
        result = {
            "server/discover": {"supportedVersions": ["2026-07-28"]},
            "tools/list": {"tools": [{"name": "größe", "inputSchema": schema}, {"name": "b", "inputSchema": bad}]},
            "tools/call": {"content": [{"type": "text", "text": "ok"}]},
        }[m["method"]]
        return 200, {}, {"jsonrpc": "2.0", "id": m["id"], "result": result}

    server, seen = old_http(reply)
    with pytest.warns(UserWarning, match="'b' is left out"):
        agent, texts = use(MCP(f"http://127.0.0.1:{server.server_port}/"), call("gr_e", region="us"), call("gr_e"))
    assert texts == ["ok", "ok"]
    assert list(agent.tools) == ["gr_e"]
    headers = seen[2][1]
    assert (headers["Mcp-Param-Region"], headers["Mcp-Method"]) == ("us", "tools/call")
    assert headers["Mcp-Name"].startswith("=?base64?")
    assert "Mcp-Param-Region" not in seen[3][1]
    server.shutdown()
    server.server_close()


@pytest.mark.parametrize("text", [OLD, OFFICIAL])
def test_a_slow_start(project, monkeypatch, text):
    monkeypatch.setattr("surefoot.mcp._PATIENCE", 0.05)
    source = MCP(program(project, text), timeout=20)
    agent, _ = use(source)
    assert len(agent.tools) == (5 if text is OLD else 2)


# -- serving ---------------------------------------------------------------


@tool
def change(x: int) -> int:
    """Change."""
    return x


@tool(effect="read")
def twice(x: int) -> int:
    """Twice."""
    return 2 * x


@pytest.fixture
def served(monkeypatch):
    from surefoot import engine

    monkeypatch.setattr(engine, "asker", engine.asker)
    helper = Agent(model=Scripted(*[call("change", x=1), "asked"] * 4), tools=[change], description="Helps.")
    flow = Flow().step("up", lambda input: input.upper())
    running = []

    def start(token=""):
        server = http_server(Server({"helper": helper, "up": flow}, [twice]), 0, token)
        threading.Thread(target=server.serve_forever, args=(0.05,), daemon=True).start()
        running.append(server)
        return server.server_port

    yield start
    for server in running:
        server.shutdown()
        server.server_close()


@pytest.mark.parametrize("mode", ["auto", "legacy"])
def test_the_official_client(served, mode):
    from mcp import Client

    async def go():
        async with Client(f"http://127.0.0.1:{served()}/mcp", mode=mode) as client:
            tools = (await client.list_tools()).tools
            assert {t.name: t.annotations.read_only_hint for t in tools} == {
                "helper": False, "up": False, "twice": True,
            }  # fmt: skip
            assert (await client.call_tool("up", {"task": "abc"})).content[0].text == "ABC"
            assert (await client.call_tool("twice", {"x": 4})).content[0].text == "8"
            assert (await client.call_tool("helper", {"task": "go"})).content[0].text == "asked"
            assert (await client.call_tool("up", {})).is_error

    asyncio.run(go())


def test_pictures_travel(monkeypatch):
    from test_files import camera, picture

    server = http_server(
        Server({"see": Agent(model=Scripted(call("camera"), "look"), tools=[camera])}, [camera]), 0, ""
    )
    threading.Thread(target=server.serve_forever, args=(0.05,), daemon=True).start()
    source = MCP(f"http://127.0.0.1:{server.server_port}/mcp", read=["camera", "see"])
    model = Scripted(call("camera"), call("see", task="x"), "ok")
    result = Agent(model=model, tools=[source]).run("?")
    server.shutdown()
    server.server_close()
    assert [f.data for f in result.files] == [picture("blue")] * 2
    assert [m["text"] for m in result.messages if m["role"] == "tool"] == ["[file shot.png]", "look"]
    assert model.requests[1].messages[-1]["files"][0]["type"] == "image/png"


def test_surefoot_to_surefoot(served, monkeypatch):
    monkeypatch.setenv("SHOP_KEY", "open")
    address = f"http://127.0.0.1:{served('open')}/mcp"
    _, texts = use(MCP(address, key="SHOP_KEY"), call("up", task="abc"), call("helper", task="x"))
    assert texts == ["ABC", "asked"]
    with pytest.raises(SurefootError, match="does not accept the Authorization header"):
        use(MCP(address, headers={"Authorization": "Bearer wrong"}))
    with pytest.raises(SurefootError, match="ends with /mcp"):
        use(MCP(address + "x", key="SHOP_KEY"))


def test_a_question_is_refused_when_nobody_is_there(served):
    from surefoot import record

    use(MCP(f"http://127.0.0.1:{served()}/mcp"), call("helper", task="x"))
    record.flush()
    run = next(r for r in record.list_runs() if r["input"] == "x")
    end = next(e for e in record.get_run(run["id"])["events"] if e["kind"] == "tool_end")
    assert "Nobody can be asked here" in end["data"]["result"]


def test_what_the_server_does_not_accept(served):
    port = served()

    def post(body, method="POST", path="/mcp", **headers):
        c = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
        c.request(method, path, body if isinstance(body, str) else json.dumps(body), headers)
        r = c.getresponse()
        text = r.read()
        c.close()
        return r.status, (json.loads(text)["error"]["code"] if text and b"error" in text else None)

    ping = {"jsonrpc": "2.0", "id": 1, "method": "ping"}
    assert post(ping) == (200, None)
    assert post({"jsonrpc": "2.0", "method": "notifications/initialized"}) == (202, None)
    assert post(ping, Host="evil.example")[0] == 421
    assert post(ping, Origin="https://evil.example")[0] == 403
    assert post(ping, Origin="http://localhost:3000")[0] == 200
    assert post(ping, method="GET")[0] == 405
    assert post("{") == (400, -32700)
    assert post([]) == (400, -32600)
    assert post({**ping, "method": "nope"}) == (404, -32601)
    assert post(ping, **{"Content-Length": "99999999"})[0] == 413
    assert post({**ping, "method": "tools/call", "params": {"name": "nope"}}) == (200, -32602)
    new = {**ping, "params": {"_meta": {"io.modelcontextprotocol/protocolVersion": "2026-07-28"}}}
    assert post(new) == (400, -32020)
    future = {**ping, "params": {"_meta": {"io.modelcontextprotocol/protocolVersion": "2099-01-01"}}}
    assert post(future, **{"MCP-Protocol-Version": "2099-01-01", "Mcp-Method": "ping"}) == (400, -32022)


def test_serving_over_standard_streams(project):
    (project / "app.py").write_text(
        "from surefoot import Flow, tool\nprint('noise')\n"
        "def up(input):\n    print('more noise')\n    return input.upper()\n"
        "flow = Flow().step('up', up)\n"
        "@tool\ndef double(x: int) -> int:\n    'Twice.'\n    return 2 * x\n"
    )
    command = [sys.executable, "-m", "surefoot", "serve", "app.py", "--mcp", "--tools"]
    _, texts = use(MCP(command), call("flow", task="abc"), call("double", x=4), call("double"))
    assert texts == ["ABC", "8", "Error: BadValue: missing field x"]
    assert main(["serve", "app.py", "--mcp", "--key", "X"]) == 1


def test_two_things_with_one_name():
    with pytest.raises(SurefootError, match="Two things"):
        Server({"twice": Flow().step("a", lambda input: input)}, [twice])
