import asyncio
import http.client
import json
import threading
import time

import pytest

from surefoot import Agent, engine, record
from surefoot.cli import main
from surefoot.dev.server import make_server
from surefoot.testing import Scripted, call

APP = """
import time
from surefoot import Agent, Flow, tool
from surefoot.testing import Scripted, call

@tool
def change(x: int) -> int:
    "Change."
    return x

@tool(effect="read")
def slow() -> str:
    "Slow."
    time.sleep(0.3)
    return "ok"

asks = Agent("RULES", model=Scripted(call("change", x=1), "changed", "second"), tools=[change])
talks = Agent(model=Scripted("a b c d e f g h", delay=0.1))
hears = Agent(model=Scripted(call("slow"), "heard"), tools=[slow])
flow = Flow().step("up", lambda input: input.upper())
"""


class Page:
    def __init__(self, port, token):
        self.port, self.token = port, token

    def ask(self, method, path, body=None, **headers):
        c = http.client.HTTPConnection("127.0.0.1", self.port, timeout=10)
        c.request(method, path, json.dumps(body) if body is not None else None, {"X-Surefoot": self.token, **headers})
        return c.getresponse()

    def get(self, path):
        return json.loads(self.ask("GET", path).read())

    def chat(self, app, text, on_event=None, **extra):
        events = []
        for line in self.ask("POST", "/api/chat", {"app": app, "text": text, "chat": "c1", **extra}):
            events.append(json.loads(line))
            if on_event:
                on_event(events[-1])
        return events


@pytest.fixture
def page(project, monkeypatch):
    monkeypatch.setattr(engine, "asker", engine.asker)
    (project / "app.py").write_text(APP)
    server, studio = make_server(project / "app.py")
    threading.Thread(target=server.serve_forever, args=(0.05,), daemon=True).start()
    yield Page(server.server_address[1], studio.token)
    server.shutdown()
    server.server_close()


def test_the_page_describes_the_file(page, project):
    apps = {a["name"]: a for a in page.get("/api/apps")["apps"]}
    assert list(apps) == ["asks", "talks", "hears", "flow"]
    assert apps["asks"]["instructions"] == "RULES"
    assert apps["asks"]["tools"][0]["ask"] is True
    assert apps["flow"]["steps"] == [{"name": "up", "after": []}]
    html = page.ask("GET", "/")
    assert "default-src 'none'" in html.headers["Content-Security-Policy"]
    assert page.token in html.read().decode()
    time.sleep(0.02)
    (project / "app.py").write_text("1/0")
    assert "ZeroDivisionError" in page.get("/api/apps")["problem"]
    assert "ZeroDivisionError" in page.chat("asks", "x")[0]["text"]


def test_outside_tools_are_shown_before_they_are_fetched(page, project):
    time.sleep(0.02)
    (project / "app.py").write_text(
        "from surefoot import MCP, Agent\nfrom surefoot.testing import Scripted\n"
        "a = Agent(model=Scripted('x'), tools=[MCP('no-such-program', name='files')])\n"
    )
    tools = page.get("/api/apps")["apps"][0]["tools"]
    assert [(t["name"], t["ask"]) for t in tools] == [("files", True)]


def test_other_websites_get_nothing(page):
    assert page.ask("GET", "/api/runs", **{"X-Surefoot": "guess"}).status == 403
    assert page.ask("POST", "/api/chat", {}, **{"X-Surefoot": ""}).status == 403
    assert page.ask("GET", "/", Host="evil.example").status == 421
    assert page.ask("POST", "/api/stop", {}, Host="evil.example").status == 421


@pytest.mark.parametrize(("answer", "result"), [(True, "1"), (False, "The user did not allow this.")])
def test_permission_by_click(page, answer, result):
    def click(event):
        if event["type"] == "ask":
            assert event["data"]["arguments"] == {"x": 1}
            page.ask("POST", "/api/answer", {"id": event["data"]["id"], "answer": answer}).read()

    events = page.chat("asks", "go", click)
    assert next(e for e in events if e["type"] == "tool_end")["text"] == result
    assert events[-1]["type"] == "done"
    assert events[-1]["data"]["cost"] == 0
    page.chat("asks", "again", instructions="NEW")
    top = page.get("/api/runs")[0]
    first = page.get(f"/api/runs/{top['id']}")["events"][0]["data"]
    assert first["instructions"] == "NEW"
    assert first["new"][0]["text"] == "again"


def test_a_question_before_the_page_is_ready(page, monkeypatch):
    start = Agent.stream

    def late(*args, **options):
        stream = start(*args, **options)
        time.sleep(0.2)  # the agent asks before the server has noted the run
        return stream

    monkeypatch.setattr(Agent, "stream", late)

    def click(event):
        if event["type"] == "ask":
            page.ask("POST", "/api/answer", {"id": event["data"]["id"], "answer": True}).read()

    assert next(e for e in page.chat("asks", "go", click) if e["type"] == "tool_end")["text"] == "1"


def test_an_answer_that_is_faster_than_the_question(page, monkeypatch):
    ask = engine.asker

    async def late(question):
        await asyncio.sleep(0.2)
        return await ask(question)

    monkeypatch.setattr(engine, "asker", late)

    def click(event):
        if event["type"] == "ask":
            page.ask("POST", "/api/answer", {"id": event["data"]["id"], "answer": True}).read()

    assert next(e for e in page.chat("asks", "go", click) if e["type"] == "tool_end")["text"] == "1"


def test_a_question_that_nobody_can_see(page):
    from surefoot import tool

    @tool
    def change() -> str:
        """Change."""
        return "changed"

    agent = Agent(model=Scripted(call("change"), "done"), tools=[change])
    result = agent.run("?")  # started by the file itself, not by the page
    assert "did not allow" in next(m for m in result.messages if m["role"] == "tool")["text"]


def test_stop_while_talking_and_while_asking(page):
    stop = {"text": 0, "ask": 0}

    def press(event):
        if event["type"] in stop:
            page.ask("POST", "/api/stop", {"chat": "c1"}).read()

    assert page.chat("talks", "x", press)[-1]["data"]["stopped"]
    assert page.chat("asks", "x", press)[-1]["data"]["stopped"]


def test_say_and_flows(page):
    def add(event):
        if event["type"] == "tool_start":
            page.ask("POST", "/api/say", {"chat": "c1", "text": "more"}).read()

    assert "more" in [e["text"] for e in page.chat("hears", "x", add) if e["type"] == "say"]
    assert page.chat("flow", "abc")[-1]["text"] == "ABC"
    record.flush()
    assert page.get("/api/runs?q=abc")[0]["output"] == "ABC"


def test_closing_the_page_stops_the_run(page):
    response = page.ask("POST", "/api/chat", {"app": "talks", "text": "x", "chat": "gone"})
    response.readline()
    response.close()
    time.sleep(0.5)
    assert record.list_runs()[0]["status"] == "stopped"


@pytest.mark.parametrize(
    ("method", "path", "status"), [("GET", "/nope", 404), ("POST", "/nope", 404), ("GET", "/api/runs/zz", 404)]
)
def test_unknown_addresses(page, method, path, status):
    assert page.ask(method, path, {} if method == "POST" else None).status == status


def test_bad_bodies(page):
    c = http.client.HTTPConnection("127.0.0.1", page.port, timeout=5)
    c.request("POST", "/api/chat", "{", {"X-Surefoot": page.token})
    assert c.getresponse().status == 400
    assert page.ask("POST", "/api/say", None, **{"Content-Length": "9999999"}).status == 413
    assert page.ask("POST", "/api/chat", None, **{"Content-Length": "99999999"}).status == 413


def test_a_port_in_use_is_refused(page, project):
    with pytest.raises(OSError):
        make_server(project / "app.py", page.port)


def test_the_demo_command(monkeypatch, capsys, page):
    assert main(["demo", "--port", str(page.port), "--no-browser"]) == 1
    assert "Try --port" in capsys.readouterr().err
    monkeypatch.setattr("surefoot.dev.server._Server.serve_forever", lambda _: (_ for _ in ()).throw(KeyboardInterrupt))
    monkeypatch.setattr("webbrowser.open", lambda _: None)
    assert main(["demo", "--port", "0"]) == 0
    assert "surefoot dev is running" in capsys.readouterr().out


def test_the_demo_agent():
    from surefoot.demo.app import shop

    auto = shop.copy(approve="auto")
    assert "in transit" in auto.run("where is a12?").text
    assert "refunded $42 for B07" in auto.run("refund b07").text
    assert "did not work" in auto.run("where is X99").text
    assert "demo" in auto.run("hello").text


def test_documents_with_rules_ask_for_the_user(page, project):
    (project / "docs").mkdir()
    (project / "docs" / "pay.md").write_text("The director earns 100 coins.")
    (project / "app.py").write_text("""
from surefoot import Agent, Flow, Knowledge
from surefoot.testing import Scripted, call
ask = call("search_documents", question="director")
docs = Knowledge("docs", access=lambda user, path: user == "boss")
helper = Agent(model=Scripted(ask, "one", ask, "two"), tools=[docs])
flow = Flow().step("look", Agent(model=Scripted(ask, "three"), tools=[docs]))
""")
    apps = {a["name"]: a["rules"] for a in page.get("/api/apps")["apps"]}
    assert apps == {"helper": True, "flow": True}
    assert "must know who asks" in page.chat("helper", "?")[-1]["text"]
    results = [e["text"] for e in page.chat("helper", "?", user="ani") if e["type"] == "tool_end"]
    assert results == ["Nothing was found. Try other words."]
    results = [e["text"] for e in page.chat("helper", "?", user="boss") if e["type"] == "tool_end"]
    assert "100 coins" in results[0]
    assert page.chat("flow", "?", user="boss")[-1]["type"] == "done"


def test_playing_the_people_who_approve(page, project):
    (project / "app.py").write_text("""
from surefoot import Agent, Approval, tool
from surefoot.testing import Scripted, call

@tool
def pay(amount: int) -> str:
    "Pay."
    return f"paid {amount}"

rules = Approval(lambda ask: "boss", people={"boss": ["rina"]})
desk = Agent(model=Scripted(call("pay", amount=5), "ok", call("pay", amount=6), "ok"), tools=[pay], approve=rules)
""")
    assert page.get("/api/apps")["apps"][0]["rules"]
    statuses = []

    def decide(event, **more):
        if event["type"] == "approval":
            body = {"app": "desk", "id": event["data"]["case"]["id"], **more}
            wrong = page.ask("POST", "/api/decide", {**body, "by": "ani", "yes": True})
            statuses.append((wrong.status, json.loads(page.ask("POST", "/api/decide", body).read())))

    events = page.chat("desk", "?", lambda e: decide(e, by="rina", yes=True, arguments={"amount": 4}), user="ani")
    assert [e["text"].splitlines()[-1] for e in events if e["type"] == "tool_end"] == ["paid 4"]
    events = page.chat("desk", "?", lambda e: decide(e, by="rina", yes=False, reason="no money"), user="ani")
    assert ["no money" in e["text"] for e in events if e["type"] == "tool_end"] == [True]
    assert statuses == [(400, {"status": "approved"}), (400, {"status": "refused"})]
    assert page.ask("POST", "/api/decide", {"app": "desk", "id": "00", "by": "rina", "yes": True}).status == 400


def test_undo_and_sources_in_the_page(page, project):
    (project / "app.py").write_text("""
from surefoot import Agent, tool
from surefoot.testing import Scripted, call
state = []

def back(x):
    if x == 2:
        raise ValueError("no way back")
    state.append(x)

@tool(ask=False, undo=back)
def change(x: int) -> str:
    "Change."
    return "ok"

a = Agent(model=Scripted([call("change", x=1), call("change", x=2)], "Done [1]."), tools=[change], require_sources=True)
""")
    events = page.chat("a", "?")
    assert events[-1]["data"]["sources"] == ["[1] change(x=1)"]
    first, second = [e["data"]["undo"] for e in events if e["type"] == "tool_end"]
    assert page.ask("POST", "/api/undo", {"app": "a", "id": first}).status == 200
    answer = page.ask("POST", "/api/undo", {"app": "a", "id": second})
    assert (answer.status, json.loads(answer.read())["error"]) == (400, "no way back")
