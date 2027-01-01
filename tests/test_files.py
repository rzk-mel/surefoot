"""Pictures and documents in conversations. The accepted forms were taken from real recorded requests."""

import base64
import io
import json

import pytest
from PIL import Image
from pydantic import TypeAdapter
from test_documents import pdf
from test_recorded import plain, request_types

from surefoot import Agent, File, Knowledge, OpenAICompatible, SurefootError, record, tool
from surefoot.cli import main
from surefoot.errors import BadFile, ModelError
from surefoot.files import attach, open_file, pdf_parts, sniff, unpack
from surefoot.models import Request
from surefoot.models.anthropic import Anthropic
from surefoot.models.openai import OpenAI
from surefoot.testing import Scripted, call


def picture(color="red", size=(8, 8), form="PNG", **more):
    out = io.BytesIO()
    Image.new("RGB", size, color).save(out, form, **more)
    return out.getvalue()


def scan(*colors):
    """A PDF whose pages are only pictures."""
    first, *rest = [Image.new("RGB", (200, 280), c) for c in colors]
    out = io.BytesIO()
    first.save(out, "PDF", save_all=True, append_images=rest)
    return out.getvalue()


def test_kinds():
    for form, kind in (("PNG", "image/png"), ("JPEG", "image/jpeg"), ("GIF", "image/gif"), ("WEBP", "image/webp")):
        assert sniff(picture(form=form)) == kind
    assert sniff(pdf("x")) == "application/pdf"
    assert sniff(b"\0\0\0\x18ftypheic\0") == "image/heic"
    assert sniff(b"hello") == ""
    assert File(picture(), "wrong.gif").type == "image/png"


def test_what_a_message_gets(project):
    (project / "a.png").write_bytes(picture())
    (project / "notes.md").write_text("# Tea\n3 left")
    message = attach("How much?", ["a.png", project / "notes.md", pdf("x")])
    assert [(f["name"], f["type"]) for f in message["files"]] == [
        ("a.png", "image/png"), ("file.pdf", "application/pdf")]  # fmt: skip
    assert message["text"] == '<file name="notes.md">\nTea\n3 left\n</file>\n\nHow much?'
    json.dumps(message)
    assert attach("hi", None) == {"role": "user", "text": "hi"}
    assert len(attach("one", "a.png")["files"]) == 1


def test_large_pictures_are_made_smaller():
    exif = Image.Exif()
    exif[0x0112] = 6  # the camera was turned
    big = picture(size=(3000, 1500), form="JPEG", exif=exif)
    (made,) = attach("", [File(big, "photo.jpg")])["files"]
    assert Image.open(io.BytesIO(unpack(made).data)).size == (1000, 2000)
    clear = Image.new("RGBA", (2500, 10), (0, 0, 0, 0))
    out = io.BytesIO()
    clear.save(out, "PNG")
    (made,) = attach("", [out.getvalue()])["files"]
    assert Image.open(io.BytesIO(unpack(made).data)).getpixel((0, 0)) == (255, 255, 255)


@pytest.mark.parametrize(
    ("given", "why"),
    [
        ("https://example.com/a.png", "not addresses"),
        ("missing.png", "cannot be read"),
        (5, "takes paths"),
        (b"nonsense", "not supported"),
        (b"\0\0\0\x18ftypheic\0", "iPhones"),
        (b"\x89PNG\r\n\x1a\nbroken", "not a picture"),
        (File(b"", "a.md"), "it is empty"),
    ],
)
def test_mistakes_are_explained(project, given, why):
    with pytest.raises(SurefootError, match=why):
        attach("", [given])


@tool(effect="read")
def camera() -> File:
    """Take a picture."""
    return File(picture("blue"), "shot.png")


def bodies(model):
    message = attach("What is this?", [picture(), File(pdf("Tea costs 3"), "price.pdf")])
    calls = [{"id": "c1", "name": "camera", "args": {}}]
    messages = [
        message,
        {"role": "assistant", "text": "", "calls": calls, "raw": None, "by": "x"},
        {"role": "tool", "id": "c1", "name": "camera", "text": "ok", "error": False,
         "files": attach("", [picture("blue")])["files"]},
        attach("", [picture("green")]),
    ]  # fmt: skip
    return model.body(Request("", messages))


@pytest.mark.parametrize("kind", ["claude", "responses", "chat"])
def test_requests(kind):
    model = {"claude": Anthropic("m"), "responses": OpenAI("m"), "chat": OpenAICompatible("m", "http://x")}[kind]
    body = bodies(model)
    assert plain(TypeAdapter(request_types()[kind]).validate_python(body)) == body
    text = json.dumps(body)
    for color in ("red", "blue", "green"):
        assert base64.b64encode(picture(color)).decode() in text


def test_where_files_stand():
    first, _, result = bodies(Anthropic("m"))["messages"]
    assert [b["type"] for b in first["content"]] == ["image", "document", "text"]
    assert [b["type"] for b in result["content"]] == ["tool_result", "image"]  # no empty text
    assert [b["type"] for b in result["content"][0]["content"]] == ["image", "text"]
    sent = bodies(OpenAI("m"))["input"]
    assert [p["type"] for p in sent[0]["content"]] == ["input_text", "input_image", "input_file"]
    assert [p["type"] for p in sent[2]["output"]] == ["input_text", "input_image"]
    sent = bodies(OpenAICompatible("m", "http://x"))["messages"]
    assert [m["role"] for m in sent] == ["user", "assistant", "tool", "user", "user"]
    assert "Tea costs 3" in sent[0]["content"][2]["text"]  # most of these servers cannot read a PDF
    assert sent[2]["content"] == "ok"
    assert sent[3]["content"][0]["text"] == "What camera returned:"
    sent = bodies(OpenAICompatible("m", "https://openrouter.ai/api/v1"))["messages"]
    assert sent[0]["content"][2]["file"]["filename"] == "price.pdf"


def test_scanned_pages_become_pictures():
    text, pages = pdf_parts(base64.b64encode(scan("red", "blue")).decode(), "a.pdf")
    assert text == "[pages of a.pdf]"
    seen = [Image.open(io.BytesIO(unpack(p).data)).convert("RGB").getpixel((50, 50)) for p in pages]
    assert seen[0][0] > 200 > seen[0][2]
    assert seen[1][2] > 200 > seen[1][0]
    with pytest.raises(SurefootError, match="damaged"):
        pdf_parts(base64.b64encode(b"%PDF-nothing").decode(), "a.pdf")


def test_a_run_with_pictures(project):
    (project / "a.png").write_bytes(picture())
    model = Scripted(call("camera"), "a blue square", "still red")
    agent = Agent(model=model, tools=[camera])
    chat = agent.chat()
    result = chat.run("Compare", files=["a.png"])
    assert [f.name for f in result.files] == ["shot.png"]
    assert result.files[0].save(project / "copy.png").read_bytes() == picture("blue")
    assert model.requests[1].messages[2]["files"][0]["name"] == "shot.png"
    chat.run("And before?")
    assert model.requests[2].messages[0]["files"][0]["name"] == "a.png"  # the chat remembers it
    json.dumps(chat.messages)
    record.flush()
    run = record.get_run(result.id)
    text = json.dumps(run)
    assert base64.b64encode(picture()).decode() not in text  # the record has names, and the files beside it
    kept = [f for e in run["events"] if e["kind"] == "model" for m in e["data"]["new"] for f in m.get("files", ())]
    assert record.stored_file(kept[0]["key"]) == picture()
    assert record.stored_file("../runs.db") is None
    record.clear()
    assert record.stored_file(kept[0]["key"]) is None


def test_nothing_is_kept_without_texts(project, monkeypatch):
    from surefoot.settings import settings

    monkeypatch.setenv("SUREFOOT_RECORD", "metadata")
    settings.cache_clear()
    Agent(model=Scripted(call("camera"), "x"), tools=[camera]).run("?", files=[picture()])
    record.flush()
    assert not (project / ".surefoot" / "files").exists()


def test_long_conversations_drop_old_pictures():
    from surefoot.context import _slim, size

    message = {"role": "tool", "name": "x", "text": "ok", "files": attach("", [picture()])["files"]}
    assert size([message]) > 4000
    assert _slim(message) == {"role": "tool", "name": "x", "text": "ok\n[removed to save space: file.png]"}


def test_tools_with_several_things():
    @tool(effect="read")
    def report():
        "Report."
        return ["Sales went up.", {"by": 3}, File(picture(), "chart.png"), File(b"a,b", "data.csv")]

    result = Agent(model=Scripted(call("report"), "ok"), tools=[report]).run("?")
    message = result.messages[2]
    assert message["text"] == 'Sales went up.\n{"by": 3}\n[file chart.png]\n[file data.csv]'
    assert [f["name"] for f in message["files"]] == ["chart.png"]  # models cannot look at the other one
    assert len(result.files) == 2


def test_the_command_takes_files(project, capsys):
    (project / "a.png").write_bytes(picture())
    (project / "app.py").write_text("""
from surefoot import Agent
from surefoot.testing import Scripted
a = Agent(model=Scripted(lambda r: r.messages[0]["files"][0]["name"]))
""")
    assert main(["run", "app.py", "?", "--file", "a.png"]) == 0
    assert capsys.readouterr().out.strip() == "a.png"


def test_documents_that_are_pictures(project, monkeypatch):
    from surefoot import knowledge

    monkeypatch.setattr(knowledge, "_FRESH", 0)
    docs = project / "docs"
    docs.mkdir()
    (docs / "menu.png").write_bytes(picture())
    (docs / "scan.pdf").write_bytes(scan("white", "black"))
    (docs / "text.pdf").write_bytes(pdf("Plain words"))
    seen = []

    def look(request):
        data = unpack(request.messages[0]["files"][0]).data
        seen.append(data)
        red, _, blue = Image.open(io.BytesIO(data)).convert("RGB").getpixel((2, 2))
        if red < 100 and len(seen) < 9:
            return ModelError("limit reached", wait=99)  # the black page does not work at first
        return "Soup of the day" if red > 200 and blue < 50 else "white page" if red > 200 else "black page"

    know = Knowledge(docs, read_images=Scripted(*[look] * 20))
    found = know.search("soup")
    assert [p.title for p in found] == ["menu.png"]
    assert len(seen) == 3
    assert all(p.source != "scan.pdf" for p in know.search("page"))  # half a file is not used
    monkeypatch.setattr(knowledge, "_REST", 0)
    seen += [b""] * 6
    assert {p.title for p in know.search("white black")} == {"scan.pdf, page 1", "scan.pdf, page 2"}
    assert len(seen) == 3 + 6 + 1  # only the page that had failed
    assert [p.title for p in know.search("plain words")] == ["text.pdf, page 1"]
    know.search("x")
    assert len(seen) == 10
    without = Knowledge(docs)
    assert len(without.search("soup")) == 0


def test_open_file_limits(project, monkeypatch):
    from surefoot import files

    monkeypatch.setattr(files, "_LARGEST", 3)
    (project / "a.png").write_bytes(picture())
    with pytest.raises(SurefootError, match="larger than"):
        open_file("a.png")


def test_documents_with_a_type_are_read():
    """Telegram, Slack and WhatsApp say the type of each file."""
    seen = []
    agent = Agent(model=Scripted(*[lambda r: seen.append(r.messages[-1]["text"]) or "ok"] * 3))
    for name, kind in (("a.txt", "text/plain"), ("b.csv", "application/vnd.ms-excel"), ("c.md", "application/x")):
        agent.run("Read", files=[File(b"some words", name, kind)])
    assert all("some words" in text for text in seen)
    with pytest.raises(BadFile, match="not supported"):
        agent.run("Read", files=[File(b"PK", "a.zip", "application/zip")])
