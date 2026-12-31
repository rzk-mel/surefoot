"""Agents behind an address."""

import asyncio
import base64
import json
import os
import signal
import socket
import subprocess
import sys
import threading
import time
from pathlib import Path

import httpx
import pytest

from surefoot import (
    API,
    Agent,
    Approval,
    ChatBusy,
    Flow,
    Keys,
    Limits,
    SurefootError,
    audit,
    chats,
    engine,
    export,
    find_mentions,
    forget,
    journal,
    switch,
    tool,
    work,
)
from surefoot import api as api_module
from surefoot.cli import main
from surefoot.errors import ModelError, NeedsApproval
from surefoot.testing import Scripted, call

PROGRAM = Path(__file__).with_name("serving.py")
PNG = base64.b64decode(
    "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mNk+M9QDwADhgGAWjR9awAAAABJRU5ErkJggg=="
)
CHAT = "c" * 24


def count(request):
    said = [m["text"] for m in request.messages if m["role"] == "user"]
    return f"{len(said)}: {said[-1]}"


def helper(*answers, **options):
    return Agent(name="helper", model=Scripted(*(answers or [count] * 60)), **options)


def client(api, key="", **options):
    headers = {"Authorization": f"Bearer {key}"} if key else {}
    way = httpx.ASGITransport(app=api, client=("1.2.3.4", 5), raise_app_exceptions=False)
    return httpx.AsyncClient(transport=way, base_url="http://localhost", headers=headers, **options)


def ask(api, method, path, key="", headers=None, **options):
    async def go():
        async with client(api, key) as http:
            return await http.request(method, path, headers=headers, **options)

    return asyncio.run(go())


def post(api, path, body, key="", **options):
    return ask(api, "POST", path, key, json=body, **options)


def error(answer):
    return answer.status_code, answer.json()["error"]["type"]


def events(text):
    found = []
    for block in text.split("\n\n"):
        if block and not block.startswith(":"):
            kind, data = block.split("\n", 1)
            found.append((kind.removeprefix("event: "), json.loads(data.removeprefix("data: "))))
    return found


# -- keys ------------------------------------------------------------------


def test_only_with_a_key():
    api, key = API(helper()), Keys().add("ani")
    for headers in (
        {},
        {"Authorization": "Bearer nonsense"},
        {"Authorization": key},
        {"Authorization": f"Basic {key}"},
    ):
        for method, path in (("GET", "/agents"), ("POST", "/agents/helper/runs"), ("GET", "/openapi.json"),
                             ("GET", "/jobs/x"), ("GET", "/nothing")):  # fmt: skip
            answer = ask(api, method, path, headers=headers)
            assert error(answer) == (401, "not_allowed")
            assert answer.headers["www-authenticate"] == "Bearer"
    answer = post(api, "/agents/helper/runs", {"input": "Hi"}, key)
    assert answer.status_code == 200
    assert answer.json()["text"] == "1: Hi"
    Keys().revoke("ani")
    assert ask(api, "GET", "/agents", key).status_code == 401
    assert ask(api, "GET", "/health").json() == {"ok": True}  # for whoever watches the server


def test_the_agent_works_for_whoever_asks():
    seen = []

    @tool
    def change() -> str:
        """Change."""
        return "done"

    agent = Agent(name="helper", tools=[change], approve=lambda ask: seen.append(ask.user) or True,
                  model=Scripted(call("change"), "ok", call("change"), "ok"))  # fmt: skip
    api = API(agent, services=["shop"])
    ani, shop = Keys().add("ani"), Keys().add("shop")
    assert post(api, "/agents/helper/runs", {"input": "Go"}, ani).status_code == 200
    assert error(post(api, "/agents/helper/runs", {"input": "Go", "user": "budi"}, ani)) == (403, "not_allowed")
    assert post(api, "/agents/helper/runs", {"input": "Go", "user": "budi"}, shop).status_code == 200
    assert seen == ["ani", "budi"]
    assert error(post(API(agent, public=True), "/agents/helper/runs", {"input": "Go", "user": "budi"}))[0] == 403


def test_what_is_wrong_is_said():
    api = API(helper(), public=True, max_body=2000)
    path = "/agents/helper/runs"
    assert error(post(api, "/agents/other/runs", {"input": "Hi"})) == (404, "unknown")
    assert error(ask(api, "GET", path)) == (404, "unknown")
    assert error(ask(api, "POST", path, content=b'{"input": "Hi"}'))[0] == 415  # as another website would send it
    assert error(ask(api, "POST", path, content=b"{", headers={"Content-Type": "application/json"}))[0] == 400
    assert error(ask(api, "POST", path, content=b"[" * 1900, headers={"Content-Type": "application/json"}))[0] == 400
    for body in ({}, {"input": ""}, {"input": 3}, [], {"input": "Hi", "histroy": []}, {"input": "Hi", "files": "a.pdf"},
                 {"input": "Hi", "files": ["/etc/passwd"]}, {"input": "Hi", "files": [{"path": "/etc/passwd"}]},
                 {"input": "Hi", "files": [{"data": "%%"}]}, {"input": "Hi", "chat": "short"},
                 {"input": "Hi", "chat": 5}):  # fmt: skip
        assert error(post(api, path, body)) == (400, "wrong"), body
    for letters in ("\0", "\ud800"):
        body = json.dumps({"input": f"a{letters}", "chat": CHAT})
        answer = ask(api, "POST", path, content=body.encode(), headers={"Content-Type": "application/json"})
        assert error(answer) == (400, "wrong")
    assert post(api, path, {"input": "\U0001f600"}).status_code == 200
    assert error(ask(api, "GET", f"/agents/helper/chats/{CHAT}%00"))[0] == 400
    assert error(post(api, path, {"input": "x" * 3000}))[0] == 413

    async def in_parts():
        async def parts():
            for _ in range(100):
                yield b" " * 100

        async with client(api) as http:
            return await http.post(path, content=parts(), headers={"Content-Type": "application/json"})

    assert error(asyncio.run(in_parts()))[0] == 413


def test_errors_say_nothing_about_the_inside(caplog):
    def broken(request):
        raise ModelError("The key sk-secret is wrong at 10.0.0.5", status=400)

    def bug(request):
        raise RuntimeError("password=hunter2")

    path = "/agents/helper/runs"
    api = API(helper(broken, bug), public=True)
    first, second = post(api, path, {"input": "Hi"}), post(api, path, {"input": "Hi"})
    assert error(first) == (502, "model")
    assert error(second) == (500, "failed")
    assert "secret" not in first.text
    assert "hunter2" not in second.text
    assert "hunter2" in caplog.text  # the owner finds it
    assert "hunter2" in post(API(helper(bug), public=True, details=True), path, {"input": "Hi"}).text


def test_limits_and_the_emergency_stop():
    path = "/agents/helper/runs"
    api, key = API(helper(limits=Limits(runs_per_day=1))), Keys().add("ani")
    assert post(api, path, {"input": "Hi"}, key).status_code == 200
    answer = post(api, path, {"input": "Hi"}, key)
    assert error(answer) == (429, "limit")
    assert int(answer.headers["retry-after"]) > 0
    switch.stop(reason="secret reason")
    answer = post(API(helper(), public=True), path, {"input": "Hi"})
    assert error(answer) == (503, "stopped")
    assert "secret" not in answer.text


def test_names_and_websites():
    api = API(helper(), public=True, origins=["https://shop.example/"])
    path = "/agents/helper/runs"
    ask_first = {"Origin": "https://shop.example", "Access-Control-Request-Method": "POST"}
    answer = ask(api, "OPTIONS", path, headers=ask_first)
    assert answer.status_code == 204
    assert answer.headers["access-control-allow-origin"] == "https://shop.example"
    answer = ask(api, "OPTIONS", path, headers=ask_first | {"Origin": "https://evil.example"})
    assert "access-control-allow-origin" not in answer.headers
    answer = post(api, path, {"input": "Hi"}, headers={"Origin": "https://shop.example"})
    assert answer.headers["access-control-allow-origin"] == "https://shop.example"
    # A website that points its own name to this computer.
    api = API(helper(), public=True)

    async def as_local():
        sent = []

        async def send(message):
            sent.append(message)

        async def receive():
            return {"type": "http.request", "body": b""}

        for host in (b"evil.example", b"localhost:8000", b"127.0.0.1", b"[::1]:8000"):
            await api({"type": "http", "method": "GET", "path": "/agents", "headers": [(b"host", host)],
                       "query_string": b"", "server": ("127.0.0.1", 8000)}, receive, send)  # fmt: skip
        return [m["status"] for m in sent if "status" in m]

    assert asyncio.run(as_local()) == [421, 200, 200, 200]
    api = API(helper(), hosts=["agents.example"])
    assert ask(api, "GET", "/agents", headers={"Host": "other.example"}).status_code == 421
    assert ask(api, "GET", "/agents", headers={"Host": "agents.example:443"}).status_code == 401
    assert ask(api, "GET", "/health", headers={"Host": "10.0.0.5"}).status_code == 200  # as load balancers ask


def test_what_cannot_be_served():
    with pytest.raises(SurefootError, match="needs a name"):
        API(Agent(model=Scripted("x")))
    with pytest.raises(SurefootError, match="Two things"):
        API(helper(), helper())
    with pytest.raises(SurefootError, match="would do nothing"):
        API(helper(), public=True, identity=Keys())
    with pytest.raises(SurefootError, match="takes a list"):
        API(helper(), origins="https://shop.example")
    with pytest.raises(SurefootError, match="and not"):
        API(helper(), origins=["*"])


# -- what comes back -------------------------------------------------------


def test_a_stream():
    @tool(effect="read")
    def price(item: str) -> str:
        """The price."""
        return "secret 5"

    agent = helper(call("price", item="secret tea"), "It costs 5.", tools=[price])
    answer = post(API(agent, public=True), "/agents/helper/runs", {"input": "Tea?", "stream": True})
    assert answer.headers["content-type"].startswith("text/event-stream")
    found = events(answer.text)
    assert [k for k, _ in found if k != "text"] == ["start", "tool", "tool", "done"]
    assert "".join(d["text"] for k, d in found if k == "text") == "It costs 5."
    assert found[-1][1]["text"] == "It costs 5."
    assert found[0][1]["id"] == found[-1][1]["id"]
    assert "secret" not in answer.text
    agent = helper(call("price", item="tea"), "It costs 5.", tools=[price])
    answer = post(API(agent, public=True, details=True), "/agents/helper/runs", {"input": "Tea?", "stream": True})
    assert '"item": "tea"' in answer.text
    assert events(answer.text)[-1][1]["usage"]["input"] >= 0


def test_an_error_in_a_stream():
    def broken(request):
        raise ModelError("secret", status=400)

    answer = post(API(helper(broken), public=True), "/agents/helper/runs", {"input": "Hi", "stream": True})
    assert answer.status_code == 200
    assert [k for k, _ in events(answer.text)] == ["start", "error"]
    assert "secret" not in answer.text


def test_silent_streams_say_that_they_are_there(monkeypatch):
    monkeypatch.setattr(api_module, "_QUIET", 0.02)
    go = threading.Event()

    @tool(effect="read")
    def slow() -> str:
        """Slow."""
        assert go.wait(20)
        return "x"

    api = API(helper(call("slow"), "ok", tools=[slow]), public=True)
    threading.Timer(0.3, go.set).start()
    text = post(api, "/agents/helper/runs", {"input": "Hi", "stream": True}).text
    assert text.count(": still at work") > 2
    assert events(text)[-1][0] == "done"


def test_flows_and_files():
    flow = Flow("double")
    flow.step("two", lambda input: input["n"] * 2)
    api = API(flow, helper(lambda r: str([f["name"] for f in r.messages[0]["files"]]), "never"), public=True)
    assert post(api, "/agents/double/runs", {"input": {"n": 4}}).json()["output"] == 8
    assert error(post(api, "/agents/double/runs", {"input": {"n": 4}, "chat": CHAT}))[0] == 400
    file = {"name": "a.png", "data": base64.b64encode(PNG).decode()}
    assert post(api, "/agents/helper/runs", {"input": "See", "files": [file]}).json()["text"] == "['a.png']"
    for broken in ({"name": "a.png", "data": base64.b64encode(PNG[:20]).decode()}, {"name": "a.xyz", "data": "AAAA"}):
        answer = post(api, "/agents/helper/runs", {"input": "See", "files": [broken]})
        assert error(answer) == (400, "file"), answer.text
    assert [a["kind"] for a in ask(api, "GET", "/agents").json()["agents"]] == ["flow", "agent"]


def test_nobody_is_asked_in_the_terminal():
    @tool
    def change() -> str:
        """Change."""
        raise AssertionError

    before = engine.asker
    agent = helper(call("change"), lambda r: r.messages[-1]["text"])
    api = API(agent, public=True)
    agent.tools["change"] = change  # as one that an MCP server brings later
    assert "Nobody can be asked here" in post(api, "/agents/helper/runs", {"input": "Go"}).json()["text"]
    assert engine.asker is before  # agents beside the API still ask
    with pytest.raises(NeedsApproval, match="The API cannot ask about 'change'"):
        API(helper(tools=[change]))


def test_too_many_at_the_same_time():
    go, begun = threading.Event(), threading.Event()

    @tool(effect="read")
    def slow() -> str:
        """Slow."""
        begun.set()
        assert go.wait(20)
        return "x"

    api = API(helper(call("slow"), "ok", tools=[slow]), public=True, parallel=1)

    async def both():
        async with client(api) as http:
            first = asyncio.create_task(http.post("/agents/helper/runs", json={"input": "1"}))
            await asyncio.to_thread(begun.wait, 20)
            second = await http.post("/agents/helper/runs", json={"input": "2"})
            go.set()
            return (await first).status_code, second

    first, second = asyncio.run(both())
    assert first == 200
    assert error(second) == (503, "busy")
    assert api.running == 0


# -- chats -----------------------------------------------------------------


def test_chats_belong_to_one_person():
    api, ani, budi = API(helper()), Keys().add("ani"), Keys().add("budi")
    say = {"input": "Hi", "chat": "1"}
    assert post(api, "/agents/helper/runs", say, ani).json()["text"] == "1: Hi"
    assert post(API(helper()), "/agents/helper/runs", say, ani).json()["text"] == "2: Hi"  # another server
    assert post(api, "/agents/helper/runs", say, budi).json()["text"] == "1: Hi"
    path = "/agents/helper/chats/1"
    messages = ask(api, "GET", path, ani).json()["messages"]
    assert [m["role"] for m in messages] == ["user", "assistant"] * 2
    assert len(ask(api, "GET", path, budi).json()["messages"]) == 2
    assert ask(api, "DELETE", path, budi).json() == {"deleted": True}
    assert ask(api, "DELETE", path, budi).json() == {"deleted": False}
    assert len(ask(api, "GET", path, ani).json()["messages"]) == 4
    assert ask(api, "GET", path, ani, params={"user": "budi"}).status_code == 403


def test_one_message_at_a_time(monkeypatch):
    kept = chats.Kept(helper(), "ani", "1")
    kept.take()
    with pytest.raises(ChatBusy):
        chats.Kept(helper(), "ani", "1").take()
    api, key = API(helper()), Keys().add("ani")
    assert error(post(api, "/agents/helper/runs", {"input": "Hi", "chat": "1"}, key)) == (409, "busy")
    kept.let()
    assert post(api, "/agents/helper/runs", {"input": "Hi", "chat": "1"}, key).status_code == 200
    # A program that has died does not hold it for ever, and it is too late if it was not dead.
    late, other = chats.Kept(helper(), "ani", "1"), chats.Kept(helper(), "ani", "1")
    late.take()
    monkeypatch.setattr(chats, "_LEASE", 0)
    assert len(other.take()) == 2
    with pytest.raises(ChatBusy, match="too long"):
        helper().run("late", user="ani", _chat=late)
    helper().run("x", user="ani", _chat=other)
    assert [m["text"] for m in kept.read()] == ["x", "1: x"]


def test_a_message_that_is_sent_again():
    asked = []

    def answer(request):
        asked.append(request)
        return f"answer {len(asked)}"

    api, path = API(helper(*[answer] * 9), public=True), "/agents/helper/runs"
    first = post(api, path, {"input": "a", "chat": CHAT, "key": "1"}).json()
    assert post(api, path, {"input": "a", "chat": CHAT, "key": "1"}).json() == first
    assert post(api, path, {"input": "a", "chat": CHAT}, headers={"Idempotency-Key": "1"}).json() == first
    found = events(post(api, path, {"input": "a", "chat": CHAT, "key": "1", "stream": True}).text)
    assert [k for k, _ in found] == ["start", "text", "done"]
    assert found[-1][1] == first
    assert len(asked) == 1
    for new in ({"input": "b", "key": "1"}, {"input": "b", "key": "2"}, {"input": "b"}, {"input": "b"}):
        post(api, path, {"chat": CHAT, **new})
    assert len(asked) == 5
    assert error(post(api, path, {"input": "a", "key": "1"})) == (400, "wrong")  # nobody else may guess it

    def broken(request):
        raise RuntimeError

    api = API(helper(broken, "ok"), public=True)  # it may have changed something before, so it is not done again
    message = {"input": "a", "chat": "d" * 24, "key": "1"}
    assert error(post(api, path, message)) == error(post(api, path, message)) == (500, "failed")
    assert post(api, path, message | {"key": "2"}).json()["text"] == "ok"


def test_a_request_without_a_chat_that_is_sent_again():
    flow = Flow("double", description="Doubles.")
    done = []
    flow.step("two", lambda input: done.append(input) or input * 2)
    api, ani, budi = API(flow, helper(limits=Limits(runs_per_minute=1))), Keys().add("ani"), Keys().add("budi")
    path = "/agents/double/runs"
    first = post(api, path, {"input": 4, "key": "1"}, ani).json()
    assert first["output"] == 8
    assert post(api, path, {"input": 4, "key": "1"}, ani).json() == first
    assert len(done) == 1
    assert post(api, path, {"input": 4, "key": "1"}, budi).json()["id"] != first["id"]
    assert post(api, path, {"input": 5, "key": "1"}, ani).json()["output"] == 10
    kept = export("ani")["chats"]
    assert [c["messages"] for c in kept] == [[], []]
    # A limit is another one a moment later, so that answer is not kept.
    path = "/agents/helper/runs"
    assert post(api, path, {"input": "a"}, ani).status_code == 200
    assert error(post(api, path, {"input": "b", "key": "2"}, ani)) == (429, "limit")
    api.apps["helper"].limits = None
    assert post(api, path, {"input": "b", "key": "2"}, ani).status_code == 200


def test_what_may_change_something_goes_on_after_a_crash():
    @tool(ask=False)
    def change() -> str:
        """Change."""
        return "x"

    @tool(effect="read")
    def look() -> str:
        """Look."""
        return "x"

    flow = Flow("odd").step("a", lambda input: (1, 2))
    worker = Agent(name="worker", description="Works.", tools=[change], model=Scripted("x"))
    api = API(helper(tools=[look]), helper(tools=[change]).copy(name="b"), flow, public=True)
    assert [api.keeps(a) for a in api.apps.values()] == [False, True, True]
    assert API().keeps(helper(tools=[worker]))  # what the agents inside do counts, too
    assert not API(durable=False).keeps(api.apps["b"])
    answer = post(API(flow, public=True, details=True), "/agents/odd/runs", {"input": 1})
    assert "API(durable=False)" in answer.text  # a tuple does not come back as one
    assert post(API(flow, public=True, durable=False), "/agents/odd/runs", {"input": 1}).json()["output"] == [1, 2]


def test_single_answers_are_kept_for_a_day(monkeypatch):
    agent = helper()
    agent.chat(user="ani", id="1").run("a")
    chats.Kept(agent, "ani", "k", once=True).take()
    monkeypatch.setattr(chats, "_ONCE", -100)
    assert chats.clean(86_400) == 1
    assert len(agent.chat(user="ani", id="1").messages) == 2


def test_a_program_that_died_without_durable(monkeypatch):
    """Nobody knows what was done, so it is not done again by itself, unless it only looks."""

    @tool(ask=False)
    def pay() -> str:
        """Pay."""
        return "x"

    @tool(effect="read")
    def look() -> str:
        """Look."""
        return "x"

    monkeypatch.setattr(chats, "_LEASE", 0)
    for number, (tools, answer) in enumerate((([pay], 409), ([look], 200), ([], 200))):
        api, key = API(helper(tools=tools), durable=False), "k" * 24
        api.identity = None
        body = {"input": "Go", "chat": f"{number}" * 24, "key": key}
        seen = []
        monkeypatch.setattr(chats.Kept, "take", lambda *a, real=chats.Kept.take: seen.append(a) or real(*a))
        assert post(api, "/agents/helper/runs", body).status_code == 200
        kept, hashed = seen[0]
        monkeypatch.undo()
        monkeypatch.setattr(chats, "_LEASE", 0)
        with chats.guarded(chats._file(), chats.TABLES, write=True) as db:  # as if it had died in the middle of it
            db.execute("update chats set run = 'dead', owner = 'x' where id = ?", (kept.id,))
        again = post(api, "/agents/helper/runs", body)
        assert again.status_code == answer, again.text
        if answer == 409:
            assert again.json()["error"]["type"] == "unsure"
            assert post(api, "/agents/helper/runs", body | {"key": "n" * 24}).status_code == 200
        assert hashed


def test_the_answer_is_in_the_chat_before_the_run_is_done(monkeypatch):
    """Or a program that dies in between would leave a payment that nobody has heard of."""
    order = []
    real, close = chats.finish, journal.Journal.close
    monkeypatch.setattr(chats, "finish", lambda *a: (order.append("chat"), real(*a)))
    monkeypatch.setattr(journal.Journal, "close", lambda *a: (order.append("run"), close(*a)))
    helper(durable=True).chat(user="ani", id="1").run("Hi")
    assert order == ["chat", "run"]


def test_a_failed_answer_frees_the_chat():
    def broken(request):
        raise RuntimeError("x")

    api = API(helper("one", broken, count), public=True)
    path = "/agents/helper/runs"
    assert post(api, path, {"input": "a", "chat": CHAT}).status_code == 200
    assert post(api, path, {"input": "b", "chat": CHAT}).status_code == 500
    assert post(api, path, {"input": "c", "chat": CHAT}).json()["text"] == "2: c"


def test_chats_in_your_own_code():
    chat = helper().chat(user="ani", id="1")
    assert chat.run("a").text == "1: a"
    again = helper().chat(user="ani", id="1")
    assert len(again.messages) == 2
    assert [e.type for e in again.stream("b")][-1] == "done"
    assert chat.run("c").text == "3: c"  # it has seen what the other one said

    async def more():
        chat = helper().chat(user="ani", id="1")
        assert (await chat.arun("d")).text == "4: d"
        assert (await chat.astream("e").result()).text == "5: e"

    asyncio.run(more())
    with pytest.raises(SurefootError, match="its own messages"):
        helper().chat([{"role": "user", "text": "x"}], id="1")
    with pytest.raises(SurefootError, match="needs a name"):
        Agent(model=Scripted("x")).chat(id="1")


def test_chats_and_the_data_of_a_user(monkeypatch):
    monkeypatch.setenv("SUREFOOT_SECRET", "s" * 40)
    monkeypatch.setenv("SUREFOOT_RECORD", "off")
    helper().chat(user="ani", id="1").run("Hi")
    helper().chat(user="budi", id="1").run("ani was here")
    assert export("ani")["chats"][0]["messages"][0]["text"] == "Hi"
    assert find_mentions("ani")
    assert forget("ani", mentions=["ani"])["chats"] == 1
    assert "chats" not in export("ani") or not export("ani")["chats"]
    text = json.dumps(export("budi")["chats"][0]["messages"])
    assert "ani" not in text
    assert "was here" in text
    assert chats.clean(3600) == 0
    assert chats.clean(-1) == 1
    audit.reseal()


def test_chats_with_a_mask_are_encrypted(monkeypatch, tmp_path):
    monkeypatch.setenv("SUREFOOT_LOGIN_KEY", "a long password for this test")
    helper(mask=True).chat(user="ani", id="1").run("Mail ani@example.com")
    row = chats.guarded(chats._file(), chats.TABLES)
    with row as db:
        assert "ani@" not in db.execute("select messages from chats").fetchone()[0]
    assert "ani@example.com" in str(helper(mask=True).chat(user="ani", id="1").messages)


# -- jobs ------------------------------------------------------------------


def test_jobs():
    agent = helper()
    api, ani, budi = API(agent, services=["shop"]), Keys().add("ani"), Keys().add("budi")
    path = "/agents/helper/jobs"
    first = post(api, path, {"input": "Hi", "key": "order 1"}, ani)
    assert first.status_code == 202
    job = first.json()
    assert job["status"] == "waiting"
    assert post(api, path, {"input": "Hi", "key": "order 1"}, ani).json()["id"] == job["id"]
    assert post(api, path, {"input": "Hi"}, ani, headers={"Idempotency-Key": "order 1"}).json()["id"] == job["id"]
    assert post(api, path, {"input": "Hi", "key": "order 1"}, budi).json()["id"] != job["id"]
    work(agent, once=True)
    where = f"/jobs/{job['id']}"
    done = ask(api, "GET", where, ani).json()
    assert (done["status"], done["text"]) == ("done", "1: Hi")
    assert "cost" not in done
    for path, key in ((where, budi), (where[:-3], ani), ("/jobs/x", ani)):
        assert error(ask(api, "GET", path, key)) == (404, "unknown")
        assert error(ask(api, "DELETE", path, key)) == (404, "unknown")
    assert ask(api, "GET", where, Keys().add("shop"), params={"user": "ani"}).status_code == 200
    # One of an agent that is not offered here.
    other = helper().copy(name="other").later("x", user="ani")
    assert ask(api, "GET", f"/jobs/{other.id}", ani).status_code == 404


def test_jobs_later():
    api, key = API(helper()), Keys().add("ani")
    path = "/agents/helper/jobs"
    job = post(api, path, {"input": "Hi", "delay": "2h"}, key).json()
    assert 7100 < job["due"] - time.time() < 7300
    assert ask(api, "DELETE", f"/jobs/{job['id']}", key).json()["status"] == "cancelled"
    for wrong in ({"delay": "soon"}, {"at": "yesterday"}, {"at": []}, {"key": 5}):
        assert error(post(api, path, {"input": "Hi", **wrong}, key)) == (400, "wrong"), wrong


def test_the_server_can_do_the_jobs():
    async def go():
        api = API(helper(), public=True, work=True)
        await api.start()
        async with client(api) as http:
            job = (await http.post("/agents/helper/jobs", json={"input": "Hi"})).json()
            until = time.monotonic() + 60
            while job["status"] != "done" and time.monotonic() < until:
                await asyncio.sleep(0.05)
                job = (await http.get(f"/jobs/{job['id']}")).json()
            ready = (await http.get("/ready")).status_code
            await api.stop()
            return job["text"], ready, error(await http.post("/agents/helper/runs", json={"input": "x"})), (
                await http.get("/ready")).json()  # fmt: skip

    text, ready, late, after = asyncio.run(go())
    assert (text, ready) == ("1: Hi", 200)
    assert late == (503, "busy")
    assert after == {"ok": False, "problem": "stopping"}


# -- approvals -------------------------------------------------------------


def test_approvals():
    done = []

    @tool
    def pay(amount: int) -> str:
        """Pay."""
        done.append(amount)
        return "paid"

    approval = Approval(lambda ask: "manager", people={"manager": ["budi", "shop"]}, identity=Keys())
    agent = helper(call("pay", amount=5), "ok", call("pay", amount=6), "ok", tools=[pay], approve=approval)
    api = API(agent, services=["shop"])
    ani, budi, shop = (Keys().add(n) for n in ("ani", "budi", "shop"))

    async def go():
        async with client(api) as http:

            async def on(method, path, key, **more):
                return await http.request(method, path, headers={"Authorization": f"Bearer {key}"}, **more)

            async def one(decision):
                task = asyncio.create_task(on("POST", "/agents/helper/runs", ani, json={"input": "Pay"}))
                until = time.monotonic() + 60
                while not (found := (await on("GET", "/approvals", budi)).json()["approvals"]):
                    assert time.monotonic() < until
                    await asyncio.sleep(0.02)
                assert (found[0]["asked_by"], found[0]["tool"]) == ("ani", "pay")
                path = f"/approvals/{found[0]['id']}"
                assert (await on("GET", "/approvals", ani)).json() == {"approvals": []}
                assert error(await on("POST", path, ani, json={"yes": True})) == (404, "unknown")
                assert error(await on("POST", path, shop, json={"yes": True})) == (403, "not_allowed")
                assert error(await on("POST", path, budi, json={"yes": "true"})) == (400, "wrong")
                assert (await on("POST", path, budi, json=decision)).status_code == 200
                assert (await on("POST", path, budi, json=decision)).status_code == 404
                return (await task).status_code

            assert await one({"yes": True}) == 200
            assert await one({"yes": False, "reason": "Too much"}) == 200

    asyncio.run(go())
    assert done == [5]


def test_many_requests_with_one_key():
    api, key = API(helper(*["ok"] * 200)), Keys().add("ani")

    async def go():
        async with client(api, key) as http:
            runs = [http.post("/agents/helper/runs", json={"input": "Hi", "chat": str(n)}) for n in range(40)]
            looks = [http.get("/agents") for _ in range(100)]
            return [a.status_code for a in await asyncio.gather(*runs, *looks)]

    assert set(asyncio.run(go())) == {200}


# -- doubts ----------------------------------------------------------------


def test_doubts_are_decided_over_http(monkeypatch):
    """Two payments were at work when the server died. Each one needs an answer of its own."""
    from test_journal import die

    monkeypatch.setattr(api_module, "_AGAIN", 0.05)
    monkeypatch.setattr(api_module, "_LEASE", 0)
    monkeypatch.setattr(journal, "_QUIET", 0.1)
    done, told, ends = [], [], []

    def make():
        async def y(input):
            await asyncio.sleep(0.5)  # still at work when x has ended, and the server dies
            done.append("y")
            return "paid y"

        flow = Flow("helper", durable=True, on_doubt=told.append)
        flow.step("x", lambda input: done.append("x") or "paid x")
        flow.step("y", y)
        return flow.step("end", lambda x, y: ends.append((x, y)), after=["x", "y"])

    die(make(), moment=1, user="ani")
    done.clear()
    api, budi, ani = API(make(), deciders=["budi"]), Keys().add("budi"), Keys().add("ani")

    async def go():
        async with client(api, budi) as http:
            await api.start()

            async def doubt(but=""):
                end = time.monotonic() + 60
                while not (found := [d for d in (await http.get("/doubts")).json()["doubts"] if d["key"] != but]):
                    assert time.monotonic() < end
                    await asyncio.sleep(0.02)
                return found[0]

            first = await doubt()
            assert (first["kind"], first["agent"], first["for"]) == ("run", "helper", "ani")
            assert first["question"][1:].startswith("(input='Go') was started at")
            path = f"/doubts/{first['id']}"
            for wrong in ({"answer": "yes"}, {"answer": "again", "result": 1}, {}):
                assert error(await http.post(path, json=wrong)) == (400, "wrong")
            assert error(await http.post(path, json={"answer": "done", "key": "old"})) == (409, "wrong")
            assert error(await http.post("/doubts/x", json={"answer": "done"})) == (404, "unknown")
            other = {"Authorization": f"Bearer {ani}"}
            assert error(await http.get("/doubts", headers=other)) == (403, "not_allowed")
            assert error(await http.post(path, json={"answer": "done"}, headers=other)) == (403, "not_allowed")
            assert (await http.post(path, json={"answer": "done", "result": "was paid"})).status_code == 202
            second = await doubt(first["key"])
            assert (await http.post(path, json={"answer": "again", "key": second["key"]})).status_code == 202
            end = time.monotonic() + 60
            while journal.unfinished():
                assert time.monotonic() < end
                await asyncio.sleep(0.02)
            await api.stop()
            return second

    second = asyncio.run(go())
    again = second["question"][0]
    assert done == [again]  # only the one that was to be done again
    assert ends == [("paid x", "was paid") if again == "x" else ("was paid", "paid y")]
    assert {d.tool for d in told} == {"x", "y"}
    said = [e.data["said"] for e in audit.entries(20) if e.what == "run decided"]
    assert sorted(said) == ["again", "done"]
    assert ask(api, "GET", "/doubts", ani).status_code == 403


# -- the description -------------------------------------------------------


def test_the_description_can_be_used():
    from surefoot import from_openapi

    api = API(helper(description="Helps."), public=True)
    spec = ask(api, "GET", "/openapi.json").json()
    assert set(spec["paths"]) == {"/agents/helper/runs", "/agents/helper/jobs", "/agents/helper/chats/{id}",
                                  "/jobs/{id}", "/approvals", "/approvals/{id}", "/doubts", "/doubts/{id}"}  # fmt: skip
    Path("spec.json").write_text(json.dumps(spec), "utf-8")
    tools = from_openapi("spec.json", base_url="http://localhost:1")
    user = Agent(tools=[tools], model=Scripted())
    asyncio.run(user.load())
    assert {"run_helper", "later_helper", "job", "decide"} <= set(user.tools)


def test_inside_of_another_app():
    from contextlib import asynccontextmanager

    from starlette.applications import Starlette
    from starlette.routing import Mount

    api = API(helper(), public=True)

    @asynccontextmanager
    async def lifespan(_):
        await api.start()
        yield
        await api.stop()

    app = Starlette(routes=[Mount("/ai", app=api)], lifespan=lifespan)

    async def go():
        async with app.router.lifespan_context(app), client(app) as http:
            answer = await http.post("/ai/agents/helper/runs", json={"input": "Hi"})
            return answer.json()["text"], (await http.get("/ai/health")).status_code, api.stopping

    assert asyncio.run(go()) == ("1: Hi", 200, False)
    assert api.stopping


# -- a real server ---------------------------------------------------------


def free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


class Program:
    def __init__(self, *command):
        self.port = free_port()
        self.url = f"http://127.0.0.1:{self.port}"
        command = [c.replace("PORT", str(self.port)) for c in command or (str(PROGRAM), "PORT")]
        self.output = open(f"out{self.port}.txt", "wb")  # noqa: SIM115
        env = os.environ | {"PYTHONPATH": str(PROGRAM.parent.parent / "src")}
        self.process = subprocess.Popen([sys.executable, *command], stdout=self.output, stderr=self.output, env=env)

    def __enter__(self):
        until = time.monotonic() + 90
        while time.monotonic() < until:
            assert self.process.poll() is None, self.text()
            try:
                if httpx.get(f"{self.url}/ready").status_code == 200:
                    return self
            except httpx.HTTPError:
                time.sleep(0.05)
        raise AssertionError(self.text())

    def __exit__(self, *_):
        self.process.kill()
        self.process.wait()
        self.output.close()

    def text(self):
        return Path(self.output.name).read_text("utf-8", "replace")


def logged(what):
    file = Path("log.txt")
    return sum(line.startswith(what) for line in file.read_text("utf-8").splitlines()) if file.exists() else 0


def until(test, seconds=90):
    end = time.monotonic() + seconds
    while not test():
        assert time.monotonic() < end
        time.sleep(0.02)


@pytest.mark.parametrize("key", ["", "1"])
def test_who_leaves_stops_the_run(key):
    """Unless the message has a key, because then it is sent again."""
    go, begun = threading.Event(), threading.Event()
    asked = []

    @tool(effect="read")
    def slow() -> str:
        """Slow."""
        begun.set()
        assert go.wait(60)
        return "x"

    def next_step(request):
        asked.append(1)
        return "late"

    import uvicorn

    api = API(helper(call("slow"), next_step, tools=[slow]), public=True)
    server = uvicorn.Server(uvicorn.Config(api, port=free_port(), log_level="warning"))
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()
    until(lambda: server.started)
    url = f"http://127.0.0.1:{server.config.port}/agents/helper/runs"
    message = {"input": "Hi", "chat": CHAT, "key": key}
    with httpx.stream("POST", url, json=message | {"stream": True}) as answer:
        assert answer.status_code == 200
        assert begun.wait(60)
    time.sleep(0.3)  # the server has to hear of it first
    go.set()
    until(lambda: api.running == 0)
    assert len(asked) == len(key)
    if key:
        assert httpx.post(url, json=message).json()["text"] == "late"
        assert len(asked) == 1
    server.should_exit = True
    thread.join(60)


def test_a_server_dies_and_another_one_answers():
    say = {"input": "pay ani", "chat": CHAT}
    path = "/agents/payer/runs"
    with Program() as first:
        thread = threading.Thread(target=lambda: _quiet(first.url + path, say))
        thread.start()
        until(lambda: logged("begin"))
        first.process.kill()
        thread.join(60)
    assert logged("pay") == 0
    Path("go.txt").touch()
    with Program() as second:
        # The payment may have been made, so a person has to say. The chat waits for that.
        until(lambda: "needs somebody" in second.text())
        answer = httpx.post(second.url + path, json=say, timeout=60)
        assert error(answer) == (409, "busy")
        run = journal.unfinished("payer")[0].id
        sys.path.insert(0, str(PROGRAM.parent))
        import serving

        assert serving.payer.resume(run, doubt="again").text == "answer 1"
        assert logged("pay") == 1
        answer = httpx.post(second.url + path, json={"input": "And now?", "chat": CHAT}, timeout=60)
        assert answer.json()["text"] == "answer 2"


def _quiet(url, body):
    try:
        return httpx.post(url, json=body, timeout=120)
    except httpx.HTTPError:
        return None


@pytest.mark.skipif(os.name == "nt", reason="Windows has no SIGTERM")
def test_a_new_version_loses_nothing():
    say, path, answers = {"input": "pay ani", "chat": CHAT}, "/agents/payer/runs", []
    with Program() as first:
        thread = threading.Thread(target=lambda: answers.append(_quiet(first.url + path, say)))
        thread.start()
        until(lambda: logged("begin"))
        first.process.send_signal(signal.SIGTERM)
        time.sleep(0.3)
        Path("go.txt").touch()  # the tool ends while the server is ending
        thread.join(60)
        assert first.process.wait(60) in (0, -signal.SIGTERM), first.text()
        assert error(answers[0]) == (503, "restart")
    with Program() as second:
        until(lambda: len(httpx.get(f"{second.url}/agents/payer/chats/{CHAT}").json()["messages"]) == 2)
    assert logged("pay") == 1


def test_what_waits_after_a_crash_is_said_before(capsys):
    from surefoot.cli import _tell_waiting

    @tool(ask=False)
    def pay() -> str:
        """Pay."""
        return "x"

    @tool(ask=False, was_done=lambda key: None)
    def order() -> str:
        """Order."""
        return "x"

    app = Flow("f").step("a", helper(tools=[pay, order]), prompt="Go")
    _tell_waiting([app])
    said = capsys.readouterr().err
    assert "in the middle of pay, nobody knows" in said


def test_the_command(tmp_path):
    main(["new", "shop"])
    Path("shop/app.py").write_text(
        "from surefoot import Agent\nfrom surefoot.testing import Scripted\n"
        "agent = Agent(name='shop', model=Scripted(*['Hello.'] * 9))\n", "utf-8")  # fmt: skip
    go = "import sys; from surefoot.cli import main; sys.exit(main())"
    key = Keys().add("ani")
    with Program("-c", go, "serve", "shop/app.py", "--port", "PORT") as server:
        assert httpx.post(f"{server.url}/agents/shop/runs", json={"input": "Hi"}).status_code == 401
        answer = httpx.post(f"{server.url}/agents/shop/runs", json={"input": "Hi"}, timeout=60,
                            headers={"Authorization": f"Bearer {key}"})  # fmt: skip
        assert answer.json()["text"] == "Hello."
        # The port is taken.
        code = subprocess.run([sys.executable, "-c", go, "serve", "shop/app.py", "--port", str(server.port)],
                              capture_output=True, timeout=120).returncode  # fmt: skip
        assert code != 0
