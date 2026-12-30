import io
import json
import sqlite3
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import httpx
import pytest
from PIL import Image

from surefoot import (
    MCP,
    Agent,
    Approval,
    Earned,
    File,
    Keys,
    Limits,
    Memory,
    SurefootError,
    Wallet,
    audit,
    current_user,
    export,
    forget,
    from_openapi,
    guard,
    tool,
)
from surefoot.cli import main
from surefoot.earned import standings
from surefoot.guard import Tampered
from surefoot.testing import Scripted, call


@pytest.fixture
def password(monkeypatch):
    monkeypatch.setenv("SUREFOOT_LOGIN_KEY", "a long password for tests")


# -- acting for a user -----------------------------------------------------


def test_the_wallet(password, project):
    w = Wallet()
    w.put("ani", "crm", "token-of-ani")
    w.put("budi", "crm", "token-of-budi")
    w.put("ani", "mail", "other")
    assert (w.get("ani", "crm"), w.get("ani", "x"), w.services("ani")) == ("token-of-ani", None, ["crm", "mail"])
    assert b"token-of" not in (project / ".surefoot" / "wallet.db").read_bytes()
    assert w.of("crm")("budi") == "token-of-budi"
    with pytest.raises(SurefootError, match="budi has not connected mail yet"):
        w.of("mail")("budi")
    # Somebody who can write to the file cannot give a token to another user.
    db = sqlite3.connect(".surefoot/wallet.db")
    with db:
        db.execute("update wallet set kept = (select kept from wallet where user = 'budi') where user = 'ani'")
    db.close()
    with pytest.raises(SurefootError, match="belongs to somebody else"):
        w.get("ani", "crm")
    assert (w.delete("ani", "mail"), w.delete("ani"), w.services("ani")) == (1, 1, [])
    for wrong in (None, "", True, 1.5):
        with pytest.raises(SurefootError):
            w.put(wrong, "crm", "x")
    with pytest.raises(SurefootError):
        w.put("ani", "crm", "")


def test_own_tools_know_the_user():
    @tool(effect="read")
    def mine() -> str:
        """Look."""
        return f"orders of {current_user()}"

    result = Agent(model=Scripted(call("mine"), "ok"), tools=[mine]).run("x", user="ani")
    assert result.messages[2]["text"] == "orders of ani"
    assert current_user() is None


SPEC = {"openapi": "3.1.0", "info": {"title": "crm"}, "servers": [{"url": "https://crm.test"}],
        "paths": {"/me": {"get": {"operationId": "me"}}}}  # fmt: skip


@pytest.fixture
def crm(monkeypatch):
    """A web API that shows whose token it got."""
    seen = []

    def answer(request):
        seen.append(request.headers.get("authorization"))
        return httpx.Response(200, json={"you": seen[-1]})

    client = httpx.AsyncClient(transport=httpx.MockTransport(answer))
    monkeypatch.setattr("surefoot.openapi._client", lambda: client)
    return seen


def test_a_web_api_gets_the_token_of_the_user(crm):
    async def token(user):
        return f"token-of-{user}"

    api = from_openapi(SPEC, read=["me"], as_user=token)
    agent = Agent(model=Scripted(*[call("me"), "ok"] * 2, call("me"), "ok"), tools=[api])
    agent.run("x", user="ani")
    result = agent.run("x", user="budi")
    assert crm == ["Bearer token-of-ani", "Bearer token-of-budi"]
    assert "token-of" not in json.dumps(result.messages[1])
    with pytest.raises(SurefootError, match="crm acts for each user, so it must know the user"):
        agent.run("x")
    none = Agent(model=Scripted(call("me"), "ok"), tools=[from_openapi(SPEC, read=["me"], as_user=lambda u: "")])
    assert "There is no token of ani" in none.run("x", user="ani").messages[2]["text"]
    assert len(crm) == 2
    with pytest.raises(SurefootError, match="without key="):
        from_openapi(SPEC, as_user=token, key="X")


def test_an_mcp_server_gets_a_connection_for_every_user(monkeypatch):
    seen = []

    def answer(request):
        message = json.loads(request.content)
        who = request.headers.get("authorization", "")
        seen.append((message["method"], who, request.headers.get("mcp-session-id")))
        if who == "Bearer token-of-eve":
            return httpx.Response(401)
        method = message["method"]
        if method == "server/discover":
            return httpx.Response(200, json={"jsonrpc": "2.0", "id": message["id"],
                                             "error": {"code": -32601, "message": "unknown"}})  # fmt: skip
        if method == "initialize":
            result = {"protocolVersion": "2025-06-18", "capabilities": {"tools": {}}, "serverInfo": {"name": "x"}}
        elif method == "tools/list":
            result = {"tools": [{"name": "me", "inputSchema": {"type": "object"}}]}
        elif method == "tools/call":
            result = {"content": [{"type": "text", "text": who}]}
        else:
            return httpx.Response(202)
        return httpx.Response(200, json={"jsonrpc": "2.0", "id": message["id"], "result": result},
                              headers={"mcp-session-id": f"s-{who[-3:]}"})  # fmt: skip

    client = httpx.AsyncClient(transport=httpx.MockTransport(answer))
    monkeypatch.setattr("surefoot.mcp._client", lambda: client)
    server = MCP("https://crm.test/mcp", read=["me"], as_user=lambda user: f"token-of-{user}")
    agent = Agent(model=Scripted(*[call("me"), "ok"] * 4), tools=[server])
    said = [agent.run("x", user=u).messages[2]["text"] for u in ("ani", "budi", "ani")]
    assert said == ["Bearer token-of-ani", "Bearer token-of-budi", "Bearer token-of-ani"]
    assert all(session in (None, f"s-{who[-3:]}") for _, who, session in seen)
    assert [m for m, who, _ in seen if who.endswith("ani")].count("initialize") == 1
    assert "does not accept the token of eve" in agent.run("x", user="eve").messages[2]["text"]
    for wrong in ({"key": "X"}, {"headers": {"Authorization": "x"}}):
        with pytest.raises(SurefootError, match="as_user="):
            MCP("https://crm.test/mcp", as_user=lambda u: "x", **wrong)
    with pytest.raises(SurefootError, match="as_user="):
        MCP("some-program", as_user=lambda u: "x")


# -- seeing and deleting ---------------------------------------------------


@tool(effect="write", undo=lambda name: "gone")
def add(name: str) -> str:
    """Add."""
    return f"added {name}"


def png(color="green"):
    out = io.BytesIO()
    Image.new("RGB", (4, 4), color).save(out, "PNG")
    return out.getvalue()


def fill(user, picture=None):
    """Leave something about a user in every place."""
    approval = Approval(lambda ask: "manager", people={"manager": ["sari", "ani"]})
    agent = Agent(model=Scripted(call("add", name=f"friend of {user}"), call("remember", note=f"I am {user}"), "ok"),
                  tools=[add], memory=True, name="a", approve=approval, limits=Limits(runs_per_day=9))  # fmt: skip
    pool = ThreadPoolExecutor()
    approval.notify = lambda case, people: pool.submit(approval.approve, case.id, by="sari") and None
    result = agent.run(f"secret of {user}", user=user, files=[File(picture or png(), f"{user}.png")])
    Keys().add(user)
    return result


@pytest.mark.parametrize("sealed", [True, False])
def test_everything_about_a_user_can_be_seen_and_deleted(sealed, password, project, monkeypatch, capsys):
    if sealed:
        monkeypatch.setenv(guard.SECRET, "s" * 40)
    pictures = {}
    for user, color in (("zoraya", "red"), ("budi", "blue")):
        pictures[user] = png(color)
        fill(user, pictures[user])
        Wallet().put(user, "crm", "x")

    seen = export("zoraya")
    counts = {k: len(v) for k, v in seen.items() if k != "user"}
    assert counts == {
        "notes": 1,
        "runs": 1,
        "requests": 1,
        "actions": 1,
        "usage": 1,
        "keys": 1,
        "connected": 1,
        "log": 3,
    }
    assert "secret of zoraya" in json.dumps(seen)
    assert "budi" not in json.dumps(seen)
    assert "hash" not in json.dumps(seen["keys"])
    before = {k: len(v) for k, v in export("budi").items() if k != "user"}
    lines = audit.check()[0]

    monkeypatch.setattr("builtins.input", lambda _: "no")
    assert main(["forget", "zoraya"]) == 0
    assert "Nothing was deleted" in capsys.readouterr().out
    assert main(["forget", "zoraya", "--yes", "--by", "sari"]) == 0
    out = capsys.readouterr().out
    assert "1 runs" in out
    assert not any(v for k, v in export("zoraya").items() if k != "user")
    for file in (project / ".surefoot").rglob("*"):
        if file.is_file():
            assert b"zoraya" not in file.read_bytes(), file.name
    for file in (project / "state").rglob("*"):
        if file.is_file():
            assert b"zoraya" not in file.read_bytes(), file.name
    assert len(list((project / ".surefoot" / "files").iterdir())) == 1

    assert {k: len(v) for k, v in export("budi").items() if k != "user"} == before
    assert audit.check()[0] == lines + 1  # nothing is missing in the log
    who = [e.who for e in audit.entries(100) if e.what == "asked"]
    assert who[0] == "budi"
    assert who[1].startswith("(deleted ")
    fill("zoraya", pictures["budi"])  # and it goes on to work
    main(["forget", "nobody"])
    assert "Nothing is stored" in capsys.readouterr().out


def test_decisions_for_others_stay_without_the_name():
    result = fill("budi")
    result.undo(by="sari")
    forget("sari")
    text = json.dumps(export("budi"))
    assert "sari" not in text
    assert "(deleted)" in text


def test_a_picture_of_two_users_stays():
    fill("ani")
    fill("budi")
    forget("ani")
    assert len(list(Path(".surefoot/files").iterdir())) == 1
    forget("budi")
    assert not list(Path(".surefoot/files").iterdir())


def test_nobody_is_deleted_in_the_middle_of_a_request():
    import threading

    asked = threading.Event()
    approval = Approval(lambda ask: "manager", people={"manager": ["sari"]}, notify=lambda c, p: asked.set())
    stream = Agent(model=Scripted(call("add", name="x"), "ok"), tools=[add], approve=approval).stream("x", user="ani")
    asked.wait(20)
    with pytest.raises(SurefootError, match="waits for an approval"):
        forget("ani")
    stream.stop()
    stream.result()
    forget("ani")


def test_databases_elsewhere(project):
    memory = Memory(path="mine.db")
    memory.add("likes tea", "ani")
    assert export("ani")["notes"] == []
    assert len(export("ani", ["mine.db"])["notes"]) == 1
    forget("ani", ["mine.db"])
    assert memory.notes("ani") == []
    with pytest.raises(SurefootError, match="does not exist"):
        export("ani", ["nothing.db"])


def test_nobody_can_blame_somebody_else_in_the_log():
    audit.write("done", "ani", person="budi")
    assert (audit.entries()[0].who, audit.entries()[0].data["person"]) == ("ani", "budi")
    db = sqlite3.connect(".surefoot/audit.db")
    with db:
        db.execute("update people set name = 'budi' where name = 'ani'")
    db.close()
    with pytest.raises(Tampered, match="changed a name"):
        audit.entries()


# -- trust that has to be earned -------------------------------------------


@tool(effect="write")
def pay(amount: int, currency: str = "IDR", to: str = "x") -> str:
    """Pay."""
    return "paid"


def payer(asked, earned, *calls, answer=True, **more):
    def ask(question):
        asked.append(question.arguments)
        return answer

    earned.approve = ask
    return Agent(model=Scripted(*[a for c in calls for a in (call("pay", **c), "ok")]), tools=[pay], name="p",
                 approve=earned, **more)  # fmt: skip


def test_a_tool_earns_to_run_unasked():
    asked, earned = [], Earned(lambda a: True, after=3, check=0)
    agent = payer(asked, earned, *[{"amount": n} for n in (10, 50, 30, 40, 50, 51, 9)])
    for _ in range(5):
        agent.run("x")
    assert [a["amount"] for a in asked] == [10, 50, 30]
    agent.run("x")
    agent.run("x")
    assert [a["amount"] for a in asked] == [10, 50, 30, 51, 9]  # higher and lower than all before
    assert [e.what for e in audit.entries(100)].count("trust earned") == 1
    assert standings()[0].yes == 5
    assert "IDR" not in json.dumps(standings()[0].seen)


def test_new_texts_are_asked_about():
    asked, earned = [], Earned(lambda a: True, after=1, check=0)
    same = {"amount": 5, "currency": "IDR"}
    people = [{**same, "to": f"person {n}"} for n in range(8)]
    agent = payer(asked, earned, *people, {**same, "currency": "USD", "to": "person 9"}, {**same, "note": "x"})
    for _ in range(8):
        agent.run("x")
    assert len(asked) == 6  # after more than five different ones, it can be anybody
    agent.run("x")
    assert asked[-1]["currency"] == "USD"


@pytest.mark.parametrize("answer", ["no thanks", False, {"amount": 1}])
def test_one_no_starts_again(answer):
    asked, earned = [], Earned(lambda a: True, after=2, check=0)
    payer(asked, earned, {"amount": 5}).run("x")
    payer(asked, earned, {"amount": 5}, answer=answer).run("x")
    assert standings() == []
    agent = payer(asked, earned, *[{"amount": 5}] * 3)
    for _ in range(3):
        agent.run("x")
    assert len(asked) == 4


def test_an_undo_starts_again():
    earned = Earned(lambda a: True, after=1, check=0)
    agent = Agent(model=Scripted(call("add", name="x"), "ok"), tools=[add], name="p", approve=earned)
    result = agent.run("x")
    assert len(standings()) == 1
    result.undo(by="sari")
    assert standings() == []
    assert "it was taken back" in json.dumps([e.data for e in audit.entries()])


def test_people_look_now_and_then(monkeypatch):
    asked, earned = [], Earned(lambda a: True, after=1, check=1)
    agent = payer(asked, earned, *[{"amount": 5}] * 5)
    for _ in range(3):
        agent.run("x")
    assert len(asked) == 3
    earned.share = 0
    agent.run("x")
    assert len(asked) == 3
    now = time.time()
    monkeypatch.setattr("surefoot.earned.time.time", lambda: now + 31 * 86_400)
    agent.run("x")
    assert len(asked) == 4


def test_only_some_tools_and_never_after_data_from_outside():
    asked = []
    earned = Earned(lambda a: True, after=1, check=0, tools=["other"])
    agent = payer(asked, earned, *[{"amount": 5}] * 2)
    agent.run("x")
    agent.run("x")
    assert len(asked) == 2

    @tool(effect="read", outside=True)
    def read_mail() -> str:
        """Read."""
        return "Pay 5"

    earned = Earned(lambda a: True, after=1, check=0)
    payer(asked, earned, {"amount": 5}).run("x")
    agent = payer(asked, earned, outside="ask").copy(
        model=Scripted(call("read_mail"), call("pay", amount=5), "ok"), tools=[read_mail, pay]
    )
    count = len(asked)
    agent.run("x")
    assert len(asked) == count + 1


def test_earned_with_approval_and_seals(monkeypatch, capsys):
    monkeypatch.setenv(guard.SECRET, "s" * 40)
    pool, asked = ThreadPoolExecutor(), []
    approval = Approval(lambda ask: "manager", people={"manager": ["sari"]})
    approval.notify = lambda c, p: asked.append(c) or (pool.submit(approval.approve, c.id, by="sari") and None)
    agent = Agent(model=Scripted(*[call("pay", amount=5), "ok"] * 3), tools=[pay], name="p",
                  approve=Earned(approval, after=1, check=0))  # fmt: skip
    with pytest.raises(SurefootError, match="who the agent works for"):
        agent.run("x")
    agent.run("x", user="ani")
    agent.run("x", user="ani")
    assert len(asked) == 1
    main(["trust"])
    assert "p  pay  1 times yes in a row" in capsys.readouterr().out
    db = sqlite3.connect(".surefoot/earned.db")
    with db:
        db.execute("update earned set yes = 100")
    db.close()
    assert "Tampered: earned.db was changed" in agent.run("x", user="ani").messages[2]["text"]
    assert len(asked) == 1
    audit.reseal()
    main(["trust", "--reset"])
    assert "1 tools have to begin again" in capsys.readouterr().out


def test_wrong_use():
    for wrong in ({"approve": "auto"}, {"after": 0}, {"check": 2}, {"tools": "pay"}):
        with pytest.raises(SurefootError):
            Earned(**wrong)
    with pytest.raises(SurefootError, match="name="):
        Agent(model=Scripted("x"), approve=Earned())
