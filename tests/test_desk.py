"""People take over a conversation."""

import asyncio
import json

import pytest
from test_api import CHAT, ask, client, error, events, helper, post

from surefoot import API, Keys, SurefootError, audit, chats, desk, export, forget, tool
from surefoot.testing import call


def staffed(*answers, **options):
    agent = helper(*answers)
    agent.handover(["Budi"], **options)
    return agent


def at_desk(api, person, id="", **body):
    path = f"/desk/chats{id and f'/{id}'}"
    return (post(api, path, body, person) if body else ask(api, "GET", path, person)).json()


@pytest.fixture
def keys(project):
    return {n: Keys().add(n) for n in ("ani", "budi", "eka")}


def test_the_agent_hands_over_and_goes_on_afterwards(keys):
    told, seen = [], []

    def last(request):
        seen.extend(request.messages)
        return "I am back"

    agent = staffed(call("ask_a_person", reason="Wants money back"), "Somebody comes.", last, notify=told.append)
    api = API(agent)
    path = "/agents/helper/runs"
    first = post(api, path, {"input": "A person!", "chat": "c"}, keys["ani"]).json()
    assert (first["text"], "person" in first) == ("Somebody comes.", False)
    (one,) = at_desk(api, keys["budi"])["chats"]
    assert (one["status"], one["person"], one["reason"], one["last"]) == (
        "waiting",
        "ani",
        "Wants money back",
        "A person!",
    )
    assert told == [{"id": one["id"], "agent": "helper", "person": "ani", "reason": "Wants money back"}]

    held = {"input": "Hello?", "chat": "c", "key": "k1", "stream": True}
    for _ in range(2):  # it is sent again, because the answer got lost
        assert [k for k, _ in events(post(api, path, held, keys["ani"]).text)] == ["start", "done"]
    now = at_desk(api, keys["budi"], one["id"])
    assert [m["text"] for m in now["messages"]] == ["A person!", "Somebody comes.", "Hello?"]
    assert now["unread"] == 2

    assert at_desk(api, keys["budi"], one["id"], do="take")["status"] == "person"
    for _ in range(2):
        now = at_desk(api, keys["budi"], one["id"], do="say", text="Hi, I am Budi", key="x")
    assert [m.get("name") for m in now["messages"]] == [None, None, None, "budi"]
    assert (now["who"], now["unread"]) == ("budi", 0)
    chat = ask(api, "GET", "/agents/helper/chats/c", keys["ani"]).json()["messages"]
    assert chat[-1] == {"role": "assistant", "text": "Hi, I am Budi", "name": "budi"}

    assert at_desk(api, keys["budi"], one["id"], do="back")["status"] == "agent"
    assert post(api, path, {"input": "And now?", "chat": "c"}, keys["ani"]).json()["text"] == "I am back"
    assert [m["text"] for m in seen if m["role"] != "tool" and m["text"]] == [
        "A person!", "Somebody comes.", "Hello?", "Hi, I am Budi", "And now?"]  # fmt: skip
    assert {"chat taken", "chat given back"} <= {e.what for e in audit.entries(20)}


def test_only_the_people_of_the_agent(keys):
    agent, other = staffed(), helper()
    other.name = "other"
    other.handover(["eka"])
    api = API(agent, other, services=["shop"])
    post(api, "/agents/helper/runs", {"input": "a", "chat": "c"}, keys["ani"])
    (one,) = at_desk(api, keys["budi"])["chats"]
    assert one["status"] == "agent"
    assert error(ask(api, "GET", "/desk/chats", keys["ani"])) == (403, "not_allowed")
    assert ask(api, "GET", "/desk/chats").status_code == 401
    assert at_desk(api, keys["eka"]) == {"chats": [], "you": "eka"}
    path = f"/desk/chats/{one['id']}"
    assert error(ask(api, "GET", path, keys["eka"])) == (404, "unknown")
    assert error(post(api, path, {"do": "say", "text": "x"}, keys["eka"])) == (404, "unknown")
    for wrong in ({"do": "x"}, {"do": "say"}, {"do": "say", "text": " "}, {}):
        assert error(post(api, path, wrong, keys["budi"])) == (400, "wrong")
    assert "/desk/chats/{id}" in ask(api, "GET", "/openapi.json", keys["ani"]).json()["paths"]
    page = ask(api, "GET", "/desk")
    assert page.status_code == 200
    assert "frame-ancestors 'none'" in page.headers["content-security-policy"]
    assert "NONCE" not in page.text


def test_nobody_writes_over_an_answer_that_is_being_made(keys):
    gate = asyncio.Event()

    @tool(effect="read")
    async def slow() -> str:
        """Wait."""
        await gate.wait()
        return "ok"

    agent = helper(call("slow"), "the end", tools=[slow])
    agent.handover(["budi"])
    api = API(agent)

    async def go():
        async with client(api, keys["ani"]) as http, client(api, keys["budi"]) as people:
            run = asyncio.create_task(http.post("/agents/helper/runs", json={"input": "a", "chat": "c"}))
            async with asyncio.timeout(20):
                while not (found := (await people.get("/desk/chats")).json()["chats"]):
                    await asyncio.sleep(0.01)
                path = f"/desk/chats/{found[0]['id']}"
                assert (await people.post(path, json={"do": "take"})).status_code == 200
                assert error(await people.post(path, json={"do": "say", "text": "me"})) == (409, "busy")
                gate.set()
                await run
                now = (await people.post(path, json={"do": "say", "text": "me"})).json()
            return [m["text"] for m in now["messages"]]

    assert asyncio.run(go()) == ["a", "the end", "me"]


def test_if_people_forget_it_the_agent_answers_again(keys, monkeypatch):
    agent = staffed(back="1h")
    api = API(agent)
    post(api, "/agents/helper/runs", {"input": "a", "chat": "c"}, keys["ani"])
    (one,) = at_desk(api, keys["budi"])["chats"]
    at_desk(api, keys["budi"], one["id"], do="take")
    assert post(api, "/agents/helper/runs", {"input": "b", "chat": "c"}, keys["ani"]).json()["person"]
    now = desk.time.time
    monkeypatch.setattr(desk.time, "time", lambda: now() + 3700)
    assert at_desk(api, keys["budi"])["chats"][0]["status"] == "agent"
    assert post(api, "/agents/helper/runs", {"input": "c", "chat": "c"}, keys["ani"]).json()["text"] == "3: c"


def test_what_people_have_said_is_forgotten_with_the_user(keys):
    api = API(staffed())
    post(api, "/agents/helper/runs", {"input": "a", "chat": "c"}, keys["ani"])
    (one,) = at_desk(api, keys["budi"])["chats"]
    at_desk(api, keys["budi"], one["id"], do="say", text="secret")
    assert "secret" in json.dumps(export("ani"), default=str)
    forget("ani")
    with chats.guarded(chats._file(), chats.TABLES) as db:
        for table in ("chats", "desk", "said"):
            assert db.execute(f"select count(*) from {table}").fetchone() == (0,)


def test_without_people_or_a_chat(keys):
    with pytest.raises(SurefootError, match="takes the names"):
        helper().handover("budi")
    with pytest.raises(SurefootError, match="takes the names"):
        helper().handover([])
    agent = staffed(call("ask_a_person", reason="x"), "Sorry")
    result = agent.run("a")  # in no chat
    assert result.text == "Sorry"
    assert "no colleagues" in result.messages[-2]["text"]
    assert ask(API(agent, public=True), "GET", "/desk/chats").status_code == 403
    assert len(CHAT) == 24
