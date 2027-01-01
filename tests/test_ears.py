"""Voice messages and recordings."""

import base64
import json
import threading
from email.parser import BytesParser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest
from fake_slack import APP, BOT, Slack
from fake_telegram import TOKEN, Telegram
from test_api import ask, count, helper
from test_telegram import until
from test_widget import browse, in_browser, read, shop, write

from surefoot import (
    API,
    Agent,
    File,
    Keys,
    Mask,
    OpenAICompatible,
    SurefootError,
    desk,
    engine,
    telegram,
    tool,
    waiting,
)
from surefoot.ears import NoEars, Unheard, find_ears, seconds_of
from surefoot.errors import BadFile, ModelError
from surefoot.models import find
from surefoot.testing import Scripted, call

SOUNDS = Path(__file__).parent / "sounds"
OGG = (SOUNDS / "a.ogg").read_bytes()


def voice(data=OGG, name="a.ogg"):
    return File(data, name, spoken=True)


class Listener:
    """An imitation of the two kinds of services that listen."""

    def __init__(self):
        self.asked, self.answers, self.status = [], [], []
        outer = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *_):
                pass

            def do_POST(self):
                raw = self.rfile.read(int(self.headers["content-length"]))
                if self.headers["content-type"].startswith("multipart"):
                    kind = self.headers["content-type"]
                    found = BytesParser().parsebytes(f"Content-Type: {kind}\r\n\r\n".encode() + raw).get_payload()
                    raw = {p.get_param("name", header="content-disposition"): (p.get_filename(), p.get_content_type(),
                           p.get_payload(decode=True)) for p in found}  # fmt: skip
                else:
                    raw = json.loads(raw)
                outer.asked.append((self.path, dict(self.headers.items()), raw))
                status = outer.status.pop(0) if outer.status else 200
                data = json.dumps(outer.answers.pop(0) if status == 200 else {"error": {"message": "no"}}).encode()
                self.send_response(status)
                self.send_header("content-length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.url = f"http://127.0.0.1:{self.server.server_port}"
        threading.Thread(target=self.server.serve_forever, daemon=True).start()


def gemini(text, audio=90):
    return {
        "candidates": [{"content": {"parts": [{"text": "hm", "thought": True}, {"text": text}]}}],
        "usageMetadata": {"promptTokenCount": 150, "candidatesTokenCount": 10,
                          "promptTokensDetails": [{"modality": "TEXT", "tokenCount": 60},
                                                  {"modality": "AUDIO", "tokenCount": audio}]},
    }  # fmt: skip


def test_kinds_and_lengths():
    kinds = {
        "a.ogg": "audio/ogg",
        "a.webm": "audio/webm",
        "a.m4a": "audio/mp4",
        "a.mp3": "audio/mpeg",
        "a.wav": "audio/wav",
    }
    for name, kind in kinds.items():
        file = File((SOUNDS / name).read_bytes(), name)
        assert (file.type, file.is_sound) == (kind, True)
        assert seconds_of(file) == pytest.approx(1 if name == "a.wav" else 3, abs=0.25)
        for cut in (5, 30, 200, 1000):  # broken ones stop nothing
            seconds_of(File(file.data[:cut], name, kind))
    assert File(b"\xff\xfeh\x00i\x00", "a.txt").type == ""
    assert File(b"\x1aE\xdf\xa3", "film.mkv").type == ""
    assert File(b"x", "a", "audio/webm;codecs=opus").type == "audio/webm"


def test_who_listens():
    assert find_ears(None, [find("claude-sonnet-5-6"), find("gemini-3.1-flash-lite")]).model == "gemini-3.1-flash-lite"
    assert find_ears(None, [find("gpt-6-luna")]).name == "gpt-transcribe"
    assert find_ears(None, [find("groq/llama")]).name == "groq/whisper-large-v3-turbo"
    assert find_ears(None, [find("claude-sonnet-5-6"), Scripted("a")]) is None  # no other company gets it by itself
    assert find_ears(False, [find("gpt-6-luna")]) is None
    with pytest.raises(SurefootError, match="cannot listen"):
        Agent(model=Scripted("a"), hear="claude-sonnet-5-6")
    with pytest.raises(NoEars, match="hear="):
        helper().run("", files=[voice()])
    assert helper(hear=len).copy()._hear is len


def test_a_function_listens():
    seen = []

    async def listen(file):
        seen.append(file.name)
        return "" if file.name == "silent.ogg" else " seven "

    agent = helper(count, hear=listen)
    result = agent.run("Which number?", files=[voice(), File(OGG, "meeting.ogg")])
    assert seen == ["a.ogg", "meeting.ogg"]
    inside = "[What is said in this recording:]\nseven"
    said = f'<file name="meeting.ogg">\n{inside}\n</file>\n\nWhich number?\n\n[spoken] seven'
    assert result.messages[0] == {"role": "user", "text": said}
    with pytest.raises(Unheard):
        agent.run("", files=[voice(name="silent.ogg")])
    with pytest.raises(SurefootError, match="must return a text"):
        helper(hear=lambda f: 1).run("", files=[voice()])


def test_gemini_listens(monkeypatch):
    there = Listener()
    monkeypatch.setenv("GEMINI_API_KEY", "secret")
    monkeypatch.setattr(engine, "BACKOFF", 0)
    ear = find("gemini-3.1-flash-lite")
    ear.base_url = f"{there.url}/v1beta/openai"
    there.status, there.answers = [503], [gemini("Where is seven?"), gemini("[nothing]")]
    result = helper(count, hear=ear).run("", files=[voice((SOUNDS / "a.m4a").read_bytes(), "a.m4a")])
    assert result.text == "1: [spoken] Where is seven?"
    assert result.cost == pytest.approx((60 * 0.25 + 90 * 0.5 + 10 * 1.5) / 1e6)
    path, headers, body = there.asked[1]
    assert path == "/v1beta/models/gemini-3.1-flash-lite:generateContent"
    assert (headers["x-goog-api-key"], "authorization" in map(str.lower, headers)) == ("secret", False)
    sound = body["contents"][0]["parts"][0]["inlineData"]
    assert (sound["mimeType"], base64.b64decode(sound["data"])[4:8]) == ("audio/m4a", b"ftyp")
    with pytest.raises(Unheard):
        helper(count, hear=ear).run("", files=[voice()])
    with pytest.raises(BadFile, match="too long"):
        helper(count, hear=ear).run("", files=[voice(OGG + bytes(14_000_000))])
    with pytest.raises(NoEars, match="Mask"):  # what is hidden in texts would be in the sound
        helper(count, hear=ear, mask=Mask(only=["email"])).run("", files=[voice()])


def test_others_listen(monkeypatch):
    there = Listener()
    monkeypatch.setenv("OPENAI_API_KEY", "secret")
    ear = find("gpt-transcribe")
    ear.base_url = there.url
    there.answers = [
        {"text": "Hello", "usage": {"type": "tokens"}},
        {"text": "Hi", "usage": {"type": "duration", "seconds": 60}},
    ]
    agent = helper(hear=ear)
    assert agent.run("", files=[voice()]).cost == pytest.approx(seconds_of(voice()) * 0.0045 / 60)
    assert agent.run("", files=[voice()]).cost == pytest.approx(0.0045)
    _, headers, body = there.asked[0]
    assert headers["Authorization"] == "Bearer secret"
    assert body["model"][2] == b"gpt-transcribe"
    assert body["file"] == ("sound.ogg", "audio/ogg", OGG)
    there.answers = [{"text": "Here"}]
    here = helper(hear=OpenAICompatible("whisper", there.url)).run("", files=[voice()])
    assert (here.text, here.cost) == ("1: [spoken] Here", 0)
    there.status = [400]
    with pytest.raises(ModelError, match="400"):
        agent.run("", files=[voice()])


@pytest.fixture
def bots(project, monkeypatch):
    monkeypatch.setenv("BOT", TOKEN)
    monkeypatch.setenv("SLACK_BOT_TOKEN", BOT)
    monkeypatch.setenv("SLACK_APP_TOKEN", APP)
    monkeypatch.setattr(telegram, "_POLL", 0)
    monkeypatch.setattr(waiting, "BEAT", 0.05)


def hears(file):
    assert file.is_sound
    return "Where is my order?"


def test_in_telegram(bots):
    there = Telegram()
    there.files["v"] = OGG

    @tool(effect="read")
    def speak() -> File:
        """Speak."""
        return File(OGG, "answer.ogg")

    agent = helper(count, call("speak"), "Listen", *[count] * 9, hear=hears, tools=[speak])
    agent.telegram("BOT", api=there.url, groups=True)
    note = {"voice": {"file_id": "v", "mime_type": "audio/ogg", "duration": 3}}
    there.write(**note)
    until(agent, lambda: there.sent)
    there.write(**note)
    until(agent, lambda: len(there.sent) == 3)
    there.write(about={"chat": {"id": -5, "type": "group"}, "reply_to_message": {"from": {"id": 99}}}, **note)
    until(agent, lambda: len(there.sent) == 4)
    assert there.texts() == ["1: [spoken] Where is my order?", "Listen"]
    assert there.texts(-5) == ["1: User7:\n\n[spoken] Where is my order?"]
    assert [s["voice"] for s in there.sent if "voice" in s] == [OGG]
    nobody = helper()
    nobody.telegram("BOT", api=there.url)
    there.write(person=8, **note)
    with pytest.warns(UserWarning, match="nobody can listen"):
        until(nobody, lambda: there.texts(8))
    assert there.texts(8) == ["I cannot read that kind of message. Please write it."]
    deaf = helper(hear=lambda f: "")
    deaf.telegram("BOT", api=there.url)
    there.write(person=9, **note)
    until(deaf, lambda: there.texts(9))
    assert "could not understand" in there.texts(9)[0]


def test_in_slack(bots):
    there = Slack()
    there.files["v"] = (SOUNDS / "a.webm").read_bytes()
    agent = helper(hear=hears)
    agent.slack(api=there.url)
    clip = {"name": "audio_message.webm", "mimetype": "video/webm", "subtype": "slack_audio", "size": 9,
            "url_private_download": f"{there.url}/f/v"}  # fmt: skip
    there.write("", subtype="file_share", files=[clip])
    there.write("<@UBOT>", channel="C1", subtype="file_share", files=[clip])
    until(agent, lambda: len(there.sent) == 2)
    assert there.texts() == ["1: [spoken] Where is my order?"]
    assert there.texts("C1") == ["1: Ani:\n\n[spoken] Where is my order?"]


def test_while_a_person_has_the_conversation(bots):
    there = Telegram()
    there.files["v"] = OGG
    agent = helper(count, lambda r: str([m["text"] for m in r.messages]), hear=hears)
    agent.telegram("BOT", api=there.url)
    agent.handover(["budi"])
    there.write("Hi")
    until(agent, lambda: there.sent)
    (one,) = desk.listed({"helper": agent})
    desk.take(one["id"], "budi")
    there.write(voice={"file_id": "v", "mime_type": "audio/ogg"})
    until(agent, lambda: len(desk.read(one["id"])) == 3)
    api, budi = API(agent), Keys().add("budi")
    last = ask(api, "GET", f"/desk/chats/{one['id']}", budi).json()["messages"][-1]
    assert (last["text"], last["spoken"], last["saved"][0]["type"]) == ("", True, "audio/ogg")
    sound = ask(api, "GET", f"/desk/chats/{one['id']}/files/{last['saved'][0]['at']}", budi)
    assert (sound.content, sound.headers["content-type"]) == (OGG, "audio/ogg")
    desk.give_back(one["id"], "budi")
    there.write("And now?")
    until(agent, lambda: len(there.sent) == 2)
    assert there.texts()[-1] == "['Hi', '1: Hi', '[spoken] Where is my order?', 'And now?']"
    said = desk.read(one["id"])[2]
    assert (said["text"], said["spoken"], len(said["saved"])) == ("Where is my order?", True, 1)


def test_in_the_widget():
    with pytest.raises(SurefootError, match="who listens"):
        shop(voice=True)
    agent = helper(hear=hears)
    agent.widget(["https://shop.example"], voice=True)
    api = API(agent)
    note = {"name": "voice.webm", "data": base64.b64encode((SOUNDS / "a.webm").read_bytes()).decode(), "spoken": True}
    assert "1: [spoken] Where is my order?" in write(api, "", files=[note]).text
    assert read(api)["messages"][0] == {"role": "user", "text": "Where is my order?", "spoken": True}
    for wrong in (note | {"spoken": False}, note | {"name": "a.pdf", "data": base64.b64encode(b"%PDF-1").decode()}):
        assert write(api, "", "z" * 16, files=[wrong]).status_code == 400


@in_browser
def test_speaking_in_a_browser(project):
    from test_client import Server

    heard = []

    def listen(file):
        heard.append((file.type, seconds_of(file)))
        return "" if len(heard) == 2 else "Where is my order?"

    agent = Agent(name="helper", model=Scripted("On its way", "Yes"), hear=listen)
    agent.widget(voice=True)
    with Server(agent) as server:
        server.lost = 0
        made = browse(f"{server.url}/widget/helper/try", """
            const page = await tab(url);
            await page.until(root);
            await press(page, ".open");
            const mic = `${root}.querySelectorAll("form .clip")[1]`, bar = `${root}.querySelector(".record")`;
            await page.until(`!${mic}.hidden && ${mic}.click() === undefined`);
            await page.until(`!${bar}.hidden && ${bar}.querySelector("span").textContent === "0:01"`);
            await page.run(`${bar}.querySelector("button").click()`);  // thrown away
            await page.until(`${bar}.hidden`);
            const none = await page.run(`${said}.length`);
            for (const text of ["On its way", "could not be understood"]) {
              await page.run(`${mic}.click()`);
              await page.until(`!${bar}.hidden && ${bar}.querySelector("span").textContent === "0:02"`);
              await page.run(`${bar}.querySelector(".main").click()`);
              await page.until(`${root}.querySelector(".said").innerText.includes(${JSON.stringify(text)})`);
            }
            const length = await page.run(`${root}.querySelectorAll("audio").length`);
            await page.go(url);
            await page.until(`${root}.querySelectorAll(".one").length === 3`);
            return { none, length, again: await page.run(`${root}.querySelector(".one.user").textContent`),
              icon: await page.run(`!!${root}.querySelector(".one.user svg.spoken")`), problems };
        """)  # fmt: skip
    assert (made["none"], made["length"], made["again"], made["icon"]) == (1, 2, "Where is my order?", True)
    assert made["problems"] == [] or all("400" in p for p in made["problems"])
    assert [kind for kind, _ in heard] == ["audio/webm"] * 2
    assert all(1.5 < seconds < 6 for _, seconds in heard)
