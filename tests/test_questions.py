"""Servers that ask the user something while a tool runs."""

import asyncio
import json
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from surefoot import MCP, Agent, mcp, questions, record
from surefoot.errors import BadValue
from surefoot.questions import Question, check, question_from
from surefoot.testing import Scripted, call

ASKING = """
from mcp.server.mcpserver import Context, MCPServer
from pydantic import BaseModel, Field
s = MCPServer("trips")

class Seats(BaseModel):
    seats: int = Field(ge=1, le=5)
    window: bool = False

@s.tool()
async def book(ctx: Context) -> str:
    "Book."
    made = await ctx.elicit("How many seats?", Seats)
    return f"{made.action} {made.data.seats if made.action == 'accept' else ''}".strip()

s.run()
"""


def use(source, *calls):
    result = Agent(model=Scripted(*calls, "done"), tools=[source], approve="auto").run("?")
    return [m["text"] for m in result.messages if m["role"] == "tool"]


@pytest.fixture
def person(monkeypatch):
    """Gives prepared answers and remembers the questions."""
    seen, answers = [], []

    async def answer(question):
        seen.append(question)
        made = answers.pop(0)
        if callable(made):
            made = await made()
        return made

    monkeypatch.setattr(questions, "answerer", answer)
    return seen, answers


@pytest.fixture
def handshake_first(monkeypatch):
    """The official server then speaks the protocol of 2025, where it asks in the middle of a call."""
    ask = mcp._Program.ask

    async def old(self, method, params):
        if method == "server/discover":
            raise mcp.Refused(-32601, "unknown")
        return await ask(self, method, params)

    monkeypatch.setattr(mcp._Program, "ask", old)


def test_an_old_connection(project, person, handshake_first):
    (project / "server.py").write_text(ASKING)
    seen, answers = person

    async def slowly():
        await asyncio.sleep(1.3)  # a person thinks longer than the tool may take
        return {"seats": "2", "window": False}

    answers += [slowly, False, None, {"seats": 9}]
    texts = use(MCP([sys.executable, "server.py"], timeout=1), *[call("book")] * 4)
    assert texts[:3] == ["accept 2", "decline", "cancel"]
    assert texts[3].startswith("Error")
    assert (seen[0].text, seen[0].source, seen[0].required) == ("How many seats?", "server.py", ["seats"])
    record.flush()
    run = record.get_run(record.list_runs()[0]["id"])
    assert [e["data"]["answer"] for e in run["events"] if e["kind"] == "question"] == [
        "accept", "decline", "cancel", "accept",
    ]  # fmt: skip
    assert "'seats': '2'" not in str(run["events"])


@pytest.fixture
def server():
    """Answers tools/call with the given results, one after the other."""
    seen, results = [], []

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *_):
            pass

        def do_POST(self):
            m = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            seen.append(m)
            known = {
                "server/discover": {"supportedVersions": ["2026-07-28"]},
                "tools/list": {"tools": [{"name": "t", "inputSchema": {"type": "object"}}]},
            }
            made = known.get(m["method"]) or results.pop(0)
            body = json.dumps({"jsonrpc": "2.0", "id": m["id"], "result": made} if "error" not in made else
                              {"jsonrpc": "2.0", "id": m["id"], **made}).encode()  # fmt: skip
            self.send_response(200)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

    running = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    running.daemon_threads = True
    threading.Thread(target=running.serve_forever, args=(0.05,), daemon=True).start()
    yield f"http://127.0.0.1:{running.server_port}/mcp", seen, results
    running.shutdown()
    running.server_close()


def ask(**params):
    return {"method": "elicitation/create", "params": params}


OK = {"content": [{"type": "text", "text": "ok"}]}
NAME = {"type": "object", "properties": {"name": {"type": "string"}}, "required": ["name"]}


def test_the_new_way(server, person):
    url, sent, results = server
    seen, answers = person
    results += [
        {"resultType": "input_required", "requestState": "s1", "inputRequests": {
            "who": ask(message="Who?", requestedSchema=NAME),
            "pay": ask(mode="url", message="Pay here", url="https://pay.example/x?y=1"),
        }},
        {"resultType": "input_required", "requestState": "s2"},
        OK,
    ]  # fmt: skip
    answers += [{"name": "Rara", "extra": 1}, {}]
    assert use(MCP(url), call("t", a=1)) == ["ok"]
    calls = [m for m in sent if m["method"] == "tools/call"]
    can = calls[0]["params"]["_meta"]["io.modelcontextprotocol/clientCapabilities"]
    assert can == {"elicitation": {"form": {}, "url": {}}}
    assert calls[1]["params"]["inputResponses"] == {
        "who": {"action": "accept", "content": {"name": "Rara"}}, "pay": {"action": "accept"},
    }  # fmt: skip
    assert [c["params"].get("requestState") for c in calls] == [None, "s1", "s2"]
    assert "inputResponses" not in calls[2]["params"]
    assert all(c["params"]["arguments"] == {"a": 1} for c in calls)
    assert len({c["id"] for c in calls}) == 3
    assert (seen[1].url, seen[1].host) == ("https://pay.example/x?y=1", "pay.example")


def test_what_is_not_answered(server, person, monkeypatch):
    url, _, results = server
    monkeypatch.setattr(mcp, "_ROUNDS", 2)
    again = {"resultType": "input_required", "inputRequests": {"a": {"method": "sampling/createMessage"}}}
    odd = {"resultType": "input_required", "inputRequests": {"a": ask(mode="url", message="", url="file:///etc")}}
    results += [again, odd, *[{"resultType": "input_required", "requestState": "x"}] * 2]
    texts = use(MCP(url), call("t"), call("t"), call("t"))
    assert "wants 'sampling/createMessage' from surefoot" in texts[0]
    assert "which is not a web address" in texts[1]
    assert "keeps asking, so surefoot gave up after 2 rounds" in texts[2]


def test_a_page_that_has_to_be_opened_first(server, person):
    url, _, results = server
    _, answers = person
    pages = {"elicitations": [{"message": "Connect", "url": "https://x.example/c", "elicitationId": "1"}]}
    first = {"error": {"code": -32042, "message": "open", "data": pages}}
    results += [first, OK, first]
    answers += [{}, False]
    texts = use(MCP(url), call("t"), call("t"))
    assert texts[0] == "ok"
    assert "needs a page to be opened first, and the user did not want it" in texts[1]


# -- forms -----------------------------------------------------------------

FIELDS = {
    "name": {"type": "string", "maxLength": 5},
    "mail": {"type": "string", "format": "email"},
    "age": {"type": "integer", "minimum": 18},
    "ok": {"type": "boolean"},
    "color": {"type": "string", "oneOf": [{"const": "#f00", "title": "Red"}]},
    "tags": {"type": "array", "maxItems": 2, "items": {"enum": ["a", "b", "c"]}},
}


def test_answers_fit_the_question():
    q = question_from(
        "s", {"message": "m", "requestedSchema": {"properties": FIELDS, "required": ["name", "gone"]}}, ""
    )
    assert q.required == ["name"]
    given = {"name": "Rara", "mail": "a@b.c", "age": "20", "ok": "yes", "color": "#f00", "tags": "a, b", "more": 1}
    assert check(q, given) == {
        "name": "Rara", "mail": "a@b.c", "age": 20, "ok": True, "color": "#f00", "tags": ["a", "b"],
    }  # fmt: skip
    assert check(q, {"name": "x", "age": "", "tags": []}) == {"name": "x"}


@pytest.mark.parametrize(
    ("given", "message"),
    [
        ({}, "name is needed"),
        ({"name": "too long"}, "wrong length"),
        ({"name": "x", "mail": "x"}, "not an email"),
        ({"name": "x", "age": "17"}, "out of range"),
        ({"name": "x", "age": "1.5"}, "not a number"),
        ({"name": "x", "ok": "maybe"}, "yes or no"),
        ({"name": "x", "color": "Red"}, "not one of #f00"),
        ({"name": "x", "tags": "a,z"}, "'z' is not one of a, b, c"),
        ({"name": "x", "tags": ["a", "b", "c"]}, "wrong number"),
    ],
)
def test_answers_that_do_not_fit(given, message):
    with pytest.raises(BadValue, match=message):
        check(Question("s", "m", FIELDS, ["name"]), given)


def test_the_terminal(monkeypatch, capsys):
    typed = []
    monkeypatch.setattr("builtins.input", lambda text: (print(text), typed.pop(0))[1])
    fields = {"seats": {"type": "integer", "maximum": 5}, "class": {"enum": ["eco", "first"], "default": "eco"}}
    q = Question("trips", "How many?", fields, ["seats"])
    assert asyncio.run(questions.ask_in_terminal(q)) is None  # nobody there
    monkeypatch.setattr("sys.stdin", type("Terminal", (), {"isatty": lambda self: True})())
    typed += ["y", "9", "2", ""]
    assert asyncio.run(questions.ask_in_terminal(q)) == {"seats": 2, "class": "eco"}
    assert "seats: 9 is out of range" in capsys.readouterr().out
    typed += ["n"]
    assert asyncio.run(questions.ask_in_terminal(q)) is False
    opened = []
    monkeypatch.setattr("webbrowser.open", opened.append)
    page = Question("bank", "Pay", url="https://pay.example/x")
    typed += ["n", "y", ""]
    assert asyncio.run(questions.ask_in_terminal(page)) is False
    assert opened == []
    assert asyncio.run(questions.ask_in_terminal(page)) == {}
    assert opened == ["https://pay.example/x"]
    assert "pay.example:\n  https://pay.example/x" in capsys.readouterr().out
