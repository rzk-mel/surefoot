"""Making pictures. The answers of the services have the form of recorded ones."""

import base64
import json

import pytest
from test_files import picture
from test_models import Fake

from surefoot import Agent, SurefootError, engine, image_tool, images
from surefoot.errors import ModelError
from surefoot.testing import Scripted, call

PNG = picture()
B64 = base64.b64encode(PNG).decode()


@pytest.fixture
def fake(monkeypatch):
    for name in ("GEMINI", "OPENAI", "BFL"):
        monkeypatch.setenv(f"{name}_API_KEY", "secret")
    monkeypatch.setattr(engine, "BACKOFF", 0.001)
    made = Fake()
    yield made
    made.server.shutdown()
    made.server.server_close()


def run(fake, model, replies, *calls, **options):
    made = image_tool(model, **options)
    for m in made.models:
        if hasattr(m, "service"):
            m.service.base_url = fake.url
    fake.replies = [r if isinstance(r, tuple) else (200, {}, r) for r in replies]
    calls = calls or (call("make_image", prompt="A red Square!", shape="landscape"),)
    return Agent(model=Scripted(*calls, "done"), tools=[made]).run("?", files=[picture("blue")])


def gemini(*parts, reason="STOP"):
    return {"candidates": [{"content": {"parts": parts, "role": "model"}, "finishReason": reason}]}


def test_gemini(fake, project):
    answer = gemini({"text": "thinking", "thought": True}, {"inlineData": {"data": B64, "mimeType": "image/png"}})
    result = run(fake, "gemini-3.1-flash-image", [answer], size="2k")
    path, headers, body = fake.seen[0]
    assert (path, headers["x-goog-api-key"]) == ("/models/gemini-3.1-flash-image:generateContent", "secret")
    assert body == {
        "contents": [{"role": "user", "parts": [{"text": "A red Square!"}]}],
        "generationConfig": {
            "responseModalities": ["IMAGE"],
            "imageConfig": {"aspectRatio": "3:2", "imageSize": "2K"},
        },
    }
    (file,) = result.files
    assert file.name.startswith("a-red-square-")
    assert (project / "images" / file.name).read_bytes() == PNG
    assert file.name in result.messages[2]["text"]
    assert "files" not in result.messages[2]  # the agent gets the name, not the tokens
    assert result.cost == pytest.approx(0.1008)
    assert result.usage.units == {"2k image": 1}


def test_gemini_changes_a_picture_or_refuses(fake):
    change = call("make_image", prompt="Greener", change="file.png")
    result = run(fake, "gemini-2.5-flash-image", [gemini(reason="IMAGE_SAFETY")], change)
    body = fake.seen[0][2]
    assert base64.b64decode(body["contents"][0]["parts"][0]["inlineData"]["data"]) == picture("blue")
    assert body["generationConfig"]["imageConfig"] == {"aspectRatio": "1:1"}
    assert "made no picture (IMAGE_SAFETY)" in result.messages[2]["text"]
    assert result.files == []


def test_openai(fake):
    usage = {"input_tokens": 340, "input_tokens_details": {"image_tokens": 323, "text_tokens": 17},
             "output_tokens": 1_000_000}  # fmt: skip
    answer = {"data": [{"b64_json": B64}], "usage": usage}
    change = call("make_image", prompt="Greener", change="file.png")
    result = run(fake, "gpt-image-2.6-flare", [answer, answer], call("make_image", prompt="Tea"), change, look=True)
    assert [s[0] for s in fake.seen] == ["/images/generations", "/images/edits"]
    assert fake.seen[0][2] == {
        "model": "gpt-image-2.6-flare",
        "prompt": "Tea",
        "size": "1024x1024",
        "output_format": "png",
        "quality": "medium",
    }
    assert fake.seen[1][2]["images"][0]["image_url"].startswith("data:image/png;base64,")
    assert result.messages[2]["files"]  # look=True
    assert result.cost == pytest.approx(2 * (30 + (323 * 8 + 17 * 5) / 1e6))


def test_flux(fake, monkeypatch):
    monkeypatch.setattr(images._Flux, "_own", staticmethod(lambda address: address))
    gets = {"/poll": [{"status": "Pending"}, {"status": "Ready", "result": {"sample": f"{fake.url}/picture"}}]}
    asked = []

    def do_GET(handler):
        asked.append((handler.path, handler.headers.get("x-key")))
        data = PNG if handler.path == "/picture" else json.dumps(gets[handler.path].pop(0)).encode()
        handler.send_response(200)
        handler.send_header("Content-Length", str(len(data)))
        handler.end_headers()
        handler.wfile.write(data)

    monkeypatch.setattr(fake.server.RequestHandlerClass, "do_GET", do_GET, raising=False)
    started = {"id": "1", "polling_url": f"{fake.url}/poll", "output_mp": 2.0}
    result = run(fake, "flux-2-pro", [started])
    path, headers, body = fake.seen[0]
    assert (path, headers["x-key"]) == ("/flux-2-pro", "secret")
    assert body == {"prompt": "A red Square!", "width": 1248, "height": 832, "output_format": "png"}
    assert asked == [("/poll", "secret"), ("/poll", "secret"), ("/picture", None)]  # the key stays with the service
    assert result.files[0].data == PNG
    assert result.cost == pytest.approx(0.045)


def test_the_key_of_flux_goes_nowhere_else():
    own = images._Flux._own
    assert own("https://api.eu.bfl.ai/v1/get_result?id=1")
    for address in ("https://evil.com/x", "http://api.bfl.ai/x", "https://bfl.ai.evil.com", "https://notbfl.ai/x"):
        with pytest.raises(ModelError, match="not its own"):
            own(address)


def test_own_functions_and_spares(fake, project):
    def broken(prompt):
        raise ModelError("no credit")

    async def draw(prompt, shape, source=None):
        return picture("green" if source else "red")

    first = call("make_image", prompt="a", shape="portrait")
    result = run(fake, [broken, draw], [], first, folder=project / "out", ask=False)
    assert "no credit -> next image model" in result.trace()
    assert result.files[0].data == picture("red")
    assert len(list((project / "out").iterdir())) == 1
    result = run(fake, lambda prompt: b"text", [])
    assert "not a picture" in result.messages[2]["text"]
    result = run(fake, lambda prompt: PNG, [], call("make_image", prompt="a", change="file.png"))
    assert "cannot change pictures" in result.messages[2]["text"]


def test_the_limit_counts_for_all_agents_of_a_run():
    made = image_tool(lambda prompt: PNG, limit=2)
    draw = call("make_image", prompt="x")
    helper = Agent(model=Scripted([draw, draw], "ok"), tools=[made], name="painter", description="Paints.")
    result = Agent(model=Scripted(draw, call("painter", task="x"), "ok"), tools=[made, helper]).run("?")
    assert len(result.files) == 2
    again = Agent(model=Scripted([draw, draw, draw], "ok"), tools=[made]).run("?")
    assert len(again.files) == 2  # a new run starts from zero
    assert "may make 2 pictures" in again.messages[4]["text"]


def test_a_later_turn_can_change_an_earlier_picture(project):
    def draw(prompt, source=None):
        return source.data if source else PNG

    agent = Agent(model=Scripted(call("make_image", prompt="x"), "ok"), tools=[image_tool(draw)])
    name = agent.run("?").files[0].name
    for wanted, right in ((name, True), ("../app.py", False), ("other-12345678.png", False)):
        again = agent.copy(model=Scripted(call("make_image", prompt="y", change=wanted), "ok")).run("?")
        assert (len(again.files) == 1) is right


def test_mistakes_are_explained(monkeypatch):
    monkeypatch.delenv("BFL_API_KEY", raising=False)
    for make, why in (
        (lambda: image_tool("dall-e"), "Unknown image model"),
        (lambda: image_tool("flux-2-pro", limit=0), "at least 1"),
        (lambda: Agent(model=Scripted("x"), tools=[image_tool("flux-2-pro")]).run("?"), "BFL_API_KEY"),
    ):
        with pytest.raises(SurefootError, match=why):
            make()
    asks = image_tool(lambda prompt: PNG, ask=True)
    agent = Agent(model=Scripted(call("make_image", prompt="x"), "ok"), tools=[asks], approve=lambda ask: False)
    assert agent.run("?").files == []
