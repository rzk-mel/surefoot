"""The clients for `surefoot serve`, with a server that loses answers."""

import asyncio
import json
import shutil
import socket
import subprocess
import threading
import time
from pathlib import Path

import pytest
import uvicorn

import surefoot.client
from surefoot import API, Agent, Client, Keys, ServerError, SurefootError, work
from surefoot.cli import main
from surefoot.testing import Scripted


class Server:
    """A server whose connection breaks in the middle of the first answer to "lost"."""

    def __init__(self, agent=None, **options):
        self.asked, self.lost, self.refused = [], 1, []
        self.agent = agent or Agent(name="helper", model=Scripted(*[self.answer] * 99))
        self.api = API(self.agent, **options)
        with socket.socket() as s:
            s.bind(("127.0.0.1", 0))
            self.url = f"http://127.0.0.1:{s.getsockname()[1]}"

    def answer(self, request):
        text = request.messages[-1]["text"]
        self.asked.append(text)
        return f"{sum(m['role'] == 'user' for m in request.messages)}: {text}"

    async def __call__(self, scope, receive, send):
        if scope["type"] == "http" and self.refused:
            await send({"type": "http.response.start", "status": self.refused.pop(), "headers": []})
            await send({"type": "http.response.body", "body": b"<html>Bad gateway</html>"})
            return
        body, broken = b"", False

        async def listen():
            nonlocal body
            message = await receive()
            body += message.get("body", b"")
            return message

        async def tell(message):
            nonlocal broken
            if broken or (self.lost and b'"lost"' in body and b"event: done" in message.get("body", b"")):
                self.lost -= not broken
                broken = True
                raise ConnectionError  # after all was done, and before anybody hears of it
            await send(message)

        await self.api(scope, listen, tell)

    def __enter__(self):
        config = uvicorn.Config(self, port=int(self.url.rsplit(":", 1)[1]), log_level="critical", lifespan="on")
        self.server = uvicorn.Server(config)
        self.thread = threading.Thread(target=self.server.run, daemon=True)
        self.thread.start()
        until = time.monotonic() + 60
        while not self.server.started:
            assert time.monotonic() < until
            time.sleep(0.01)
        return self

    def __exit__(self, *_):
        self.server.should_exit = True
        self.thread.join(60)


def test_python():
    key = Keys().add("ani")
    with Server() as server:
        client = Client(server.url + "/", lambda: key)
        assert client.run("helper", "a", chat="1")["text"] == "1: a"
        found = list(client.stream("helper", "lost", chat="1"))
        assert "again" in [e["type"] for e in found]
        assert (found[-1]["type"], found[-1]["text"]) == ("done", "2: lost")
        assert server.asked == ["a", "lost"]  # it was sent twice, and done once
        assert [m["role"] for m in client.messages("helper", "1")] == ["user", "assistant"] * 2
        Path("a.txt").write_text("hi", "utf-8")
        assert "hi" in client.run("helper", "See", files="a.txt")["text"]
        job = client.later("helper", "b")
        work(server.agent, once=True)
        assert client.job(job["id"], wait=60)["text"] == "1: b"
        assert client.cancel(client.later("helper", "c", delay="2h")["id"])["status"] == "cancelled"
        assert client.waiting() == []
        with pytest.raises(ServerError) as error:
            client.decide("x", True)
        assert (error.value.status, error.value.type) == (404, "unknown")
        assert client.forget("helper", "1")
        with pytest.raises(ServerError, match="not valid") as error:
            Client(server.url, "wrong").run("helper", "a")
        assert error.value.type == "not_allowed"


def test_in_async_code():
    with Server(public=True) as server:

        async def go():
            client = Client(server.url)
            chat = "c" * 24
            answers = await asyncio.gather(*(client.arun("helper", str(n), chat=f"{chat}{n}") for n in range(5)))
            job = await client.alater("helper", "x")
            return [a["text"] for a in answers], (await client.ajob(job["id"]))["status"]

        assert asyncio.run(go()) == ([f"1: {n}" for n in range(5)], "waiting")


def test_what_is_sent_again_and_what_is_not(monkeypatch):
    monkeypatch.setattr(surefoot.client, "_SHORTEST", 0.01)
    with Server(public=True) as server:
        client = Client(server.url)
        assert client.run("helper", "lost")["text"] == "1: lost"
        assert server.asked == ["lost"]  # without a chat, too
        server.lost = 99  # something that breaks each time is not tried for ever
        with pytest.raises(SurefootError, match="gives no answer"):
            client.run("helper", "lost", chat="c" * 24)
        assert server.asked == ["lost"] * 2
        server.refused = [502, 503, 504]  # a proxy, while the server is away
        assert client.run("helper", "a", chat="d" * 24)["text"] == "1: a"
        server.refused = [502]
        assert client.run("helper", "a")["text"] == "1: a"
        server.refused = [502]
        with pytest.raises(SurefootError, match="nobody knows what was done"):  # a decision is not sent again
            client.decide("x", True)
    with pytest.raises(SurefootError, match="gives no answer"):
        Client(server.url, patience=0.2).job("x")


def test_each_try_can_take_longer_than_the_patience():
    async def go():
        tries = surefoot.client._Tries(0.1, True)
        for _ in range(3):
            await asyncio.sleep(0.2)  # as Windows needs two seconds to see that nobody is there
            await tries.wait(surefoot.client._Lost("away"))

    with pytest.raises(SurefootError, match="gives no answer"):
        asyncio.run(go())
    with pytest.raises(SurefootError, match="begins with https"):
        Client("agents.example.com")


def test_a_message_waits_while_the_one_before_is_answered():
    go, begun = threading.Event(), threading.Event()

    def slow(request):
        begun.set()
        assert go.wait(60)
        return "first"

    server = Server(public=True)
    server.agent.models[0].answers[0] = slow
    with server:
        client, chat, answers = Client(server.url), "c" * 24, []
        thread = threading.Thread(target=lambda: answers.append(client.run("helper", "a", chat=chat)["text"]))
        thread.start()
        assert begun.wait(60)
        threading.Timer(0.5, go.set).start()
        assert client.run("helper", "b", chat=chat)["text"] == "2: b"
        thread.join(60)
        assert answers == ["first"]


@pytest.mark.skipif(not shutil.which("node"), reason="needs Node")
def test_javascript():
    main(["client"])
    assert main(["client"]) == 1  # there is one already
    Path("surefoot.js").rename("surefoot.mjs")
    talk = Path(__file__).with_name("talk.mjs")
    with Server() as server:
        command = ["node", str(talk), Path("surefoot.mjs").absolute().as_uri(), server.url, Keys().add("ani")]
        made = subprocess.run(command, capture_output=True, text=True, timeout=120, encoding="utf-8")
        assert made.returncode == 0, made.stderr
        said = json.loads(made.stdout)
        assert server.asked[:2] == ["a", "lost"]
    assert (said["first"], said["shown"], said["lost"], said["messages"]) == ("1: a", "1: a", "2: lost", 4)
    assert "é.txt" in said["files"]
    assert said["wrong"] == [True, 401, "not_allowed"]
    assert said["job"] == ["waiting", "waiting", "cancelled"]
    assert said["waiting"] == []
    assert said["forgotten"] is True
    assert "gives no answer" in said["away"]
