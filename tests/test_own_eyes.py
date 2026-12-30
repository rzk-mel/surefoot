"""Your own functions for pictures and files, in an agent and in Knowledge."""

import asyncio
import io
import json
import threading
import warnings

import pytest
from PIL import Image
from test_drawings import docx, image, link, p, png, t
from test_seeing import flowchart, pdf, photo

from surefoot import Agent, File, Knowledge, Mask, ModelError, SurefootError, tool
from surefoot import knowledge as knowledge_module
from surefoot.testing import Scripted, call


@pytest.fixture
def report(tmp_path):
    body = p(t("First")) + p(image("r1", "the plan")) + p(t("Then")) + p(image("r2")) + p(image("r2"))
    links = link("r1", "media/a.emf") + link("r2", "media/b.png")
    files = {"word/media/a.emf": b"\x01\x00\x00\x00emf", "word/media/b.png": png("blue")}
    return docx(tmp_path / "report.docx", body, files, links)


def scan(*colors):
    out = io.BytesIO()
    pages = [Image.new("RGB", (100, 100), c) for c in colors]
    pages[0].save(out, "PDF", save_all=True, append_images=pages[1:])
    return out.getvalue()


def ask(given, *, answers=("ok",), **settings):
    model = Scripted(*answers)
    Agent(model=model, **settings).run("What is it?", files=given)
    return model.requests[-1].messages[0]


def test_a_function_reads_or_changes_or_leaves_a_picture(report):
    seen = []

    def eyes(file):
        seen.append((file.name, file.type))
        if file.name.endswith(".emf"):
            return "Harvest -> Dry"
        return None

    with warnings.catch_warnings():
        warnings.simplefilter("error")  # the EMF was read, so nobody has to know about it
        message = ask([report, png("green")], read_images=eyes)
    assert sorted(seen) == [("file.png", "image/png"), ("report picture 1.emf", "image/x-emf"),
                            ("report picture 2.png", "image/png")]  # fmt: skip
    assert "[picture 1: the plan]\nHarvest -> Dry\n" in message["text"]
    assert [f.get("label") for f in message["files"]] == ["picture 2 of report.docx", None]

    def turn_red(file):
        return File(png("red"), "x.png") if "picture 1" in file.name else png("yellow")

    message = ask([report, png("green")], read_images=turn_red)
    data = [f["data"] for f in message["files"]]
    from surefoot.files import pack

    assert data == [pack(File(png(c)))["data"] for c in ("red", "yellow", "yellow")]
    assert message["files"][0]["label"] == "picture 1 of report.docx"


def test_functions_and_models_take_turns(report):
    order = []

    async def first(file):
        order.append("first")
        return png("white") if file.name.endswith(".emf") else None

    def look(request):
        order.append("model")
        return json.dumps({"text": "", "boxes": [], "arrows": [], "shows": "a tin"})

    eyes = [first, Scripted(look, look)]
    message = ask(report, read_images=eyes)
    assert "files" not in message
    assert message["text"].count("a tin") == 2  # the second picture stands there twice, and is told once
    assert sorted(order) == ["first", "first", "model", "model"]
    busy = Scripted(ModelError("no", status=400), ModelError("no", status=400))
    with pytest.raises(ModelError, match="no"):
        ask(report, read_images=[first, busy])


def test_emf_is_known_by_its_content():
    assert File(b"\x01\0\0\0" + bytes(36) + b" EMF").type == "image/x-emf"
    assert File(b"\xd7\xcd\xc6\x9a").type == "image/x-wmf"


def test_a_picture_becomes_words():
    message = ask(File(png(), "a.png"), read_images=lambda f: "Gudang A -> Toko Timur")
    assert "files" not in message
    assert message["text"].startswith('<file name="a.png">\n[You get only what was read in this picture')
    assert "Gudang A -> Toko Timur" in message["text"]


@pytest.mark.parametrize("given", [b"\x01\x00\x00\x00", b"BM"])
def test_pictures_that_nobody_can_use(given):
    with pytest.raises(SurefootError, match=r"cannot read|cannot be read"):
        ask(File(given, "a.emf"))
    with pytest.raises(SurefootError, match=r"cannot read|cannot be read"):
        ask(File(given, "a.emf"), read_images=lambda f: None)
    assert "a drawing" in ask(File(given, "a.emf"), read_images=lambda f: "a drawing")["text"]


def test_mistakes_in_your_function():
    with pytest.raises(SurefootError, match="wrong must return a text, a File, bytes or None, not int"):

        def wrong(file):
            return 5

        ask(png(), read_images=wrong)
    with pytest.raises(ZeroDivisionError):
        ask(png(), read_images=lambda f: 1 / 0)
    with pytest.raises(SurefootError, match="Unknown model"):
        Agent(model=Scripted(), read_images="nonsense")


def test_slow_functions_do_not_hold_up_others(report):
    go_on = threading.Event()

    def slow(file):
        assert go_on.wait(20), "the event loop was held up"
        return "x"

    def reader(path):
        assert go_on.wait(20), "the event loop was held up"
        return "y"

    async def go():
        for settings in ({"read_images": slow}, {"readers": {"docx": reader}}):
            go_on.clear()
            asyncio.get_running_loop().call_later(0.01, go_on.set)
            await Agent(model=Scripted("ok"), **settings).arun("?", files=[report])

    asyncio.run(go())


def test_pages_of_a_pdf():
    names = []

    def eyes(file):
        names.append(file.name)
        return "Steam -> Roll"

    message = ask(File(pdf(flowchart), "plan.pdf"), read_images=eyes)
    assert names == ["plan page 1.jpg"]
    assert "files" not in message
    assert "enough words" in message["text"]
    assert "[on a picture of page 1:]\nSteam -> Roll" in message["text"]
    message = ask(File(scan("red", "blue"), "scan.pdf"), read_images=lambda f: "one" if "page 1" in f.name else None)
    assert message["files"][0]["type"] == "application/pdf"  # somebody still has to look at page 2
    assert "[on a picture of page 1:]\none" in message["text"]
    message = ask(File(pdf(photo(200)), "a.pdf"), read_images=lambda f: png("green"))
    assert [f["name"] for f in message["files"]] == ["a.pdf", "a page 1.jpg"]
    assert ask(File(pdf(lambda *_: None), "a.pdf"), read_images=eyes)["files"][0]["name"] == "a.pdf"
    assert len(names) == 1


def test_pictures_of_tools():
    @tool(effect="read")
    def camera() -> list:
        """Look."""
        return ["Two shots", File(png("red"), "a.png"), File(png("blue"), "b.png")]

    model = Scripted(call("camera"), "ok")
    agent = Agent(model=model, tools=[camera], read_images=lambda f: "a door" if f.name == "a.png" else None)
    result = agent.run("?")
    message = model.requests[1].messages[2]
    assert message["text"].startswith("Two shots")
    assert "a door" in message["text"]
    assert [f["name"] for f in message["files"]] == ["b.png"]
    assert len(result.files) == 2  # your program still gets both


def test_masks_hide_what_a_function_has_read():
    message = ask(png(), read_images=lambda f: "Write to ani@example.com", mask=Mask(files=False))
    assert "<EMAIL_" in message["text"]
    assert "ani@example.com" not in message["text"]
    with pytest.raises(SurefootError, match="does not allow"):
        ask(png(), read_images=lambda f: None, mask=Mask(files=False))


def test_settings_travel_along():
    def eyes(file):
        return "seen"

    agent = Agent(model=Scripted("ok"), read_images=eyes, readers={"vsdx": str}).copy(name="b")
    assert (agent.eyes, list(agent.readers)) == ([eyes], [".vsdx"])


# -- readers ---------------------------------------------------------------


async def later(path):
    return "from later"


@pytest.mark.parametrize(
    ("reader", "words", "files"),
    [
        (lambda path: f"it is {path.name}", "it is a.vsdx", []),
        (later, "from later", []),
        (lambda path: ["Before", File(png(), "x.png"), "After"], "Before\n[picture 1]\nAfter", ["a picture 1.png"]),
        (lambda path: File(pdf(flowchart), "a.pdf"), "", ["a.pdf"]),
        (lambda path: pdf(flowchart), "", ["a.pdf"]),
        (lambda path: File(b"# Title\nwords", "a.md"), "words", []),
        (lambda path: File(png(), "a.png"), "", ["a.png"]),
    ],
)
def test_readers_of_an_agent(tmp_path, reader, words, files):
    (tmp_path / "a.vsdx").write_bytes(b"visio")
    with pytest.raises(SurefootError, match="readers= can teach it"):
        ask(str(tmp_path / "a.vsdx"))
    for given in (str(tmp_path / "a.vsdx"), File(b"visio", "a.vsdx")):
        message = ask(given, readers={".VSDX": reader})
        assert words in message["text"]
        assert [f["name"] for f in message.get("files", ())] == files


def test_wrong_readers(tmp_path):
    for reader, why in [(lambda path: [5], "texts and files, not int"), (lambda path: 1 / 0, "could not be read"),
                        (lambda path: "", "empty"), (lambda path: File(b"x", "a.xyz"), "not supported")]:  # fmt: skip
        with pytest.raises(SurefootError, match=why):
            ask(File(b"x", "a.vsdx"), readers={"vsdx": reader})


# -- Knowledge -------------------------------------------------------------


def test_knowledge_with_a_function_alone(report, project):
    def eyes(file):
        return "Harvest then dry" if file.name.endswith(".emf") else None

    know = Knowledge(report, read_images=eyes)
    with pytest.warns(UserWarning, match="Nobody has read the pictures in report"):
        found = know.search("harvest")
    assert "[picture 1: the plan]\nHarvest then dry" in found.passages[0].text
    assert "1 pictures in it were not read" in str(asyncio.run(know.overview()))


def test_knowledge_asks_the_model_for_what_is_left(tmp_path, project, monkeypatch):
    monkeypatch.setattr(knowledge_module, "_FRESH", 0)
    folder = tmp_path / "docs"
    folder.mkdir()
    (folder / "red.png").write_bytes(png("red"))
    (folder / "blue.png").write_bytes(png("blue"))
    (folder / "scan.pdf").write_bytes(scan("white"))
    asked = []

    def eyes(file):
        asked.append(file.name)
        return {"red.png": "strawberry", "scan page 1.jpg": "invoice"}.get(file.name)

    model = Scripted("blueberry", "gooseberry")
    know = Knowledge(folder, read_images=[eyes, model])
    assert [know.search(w).passages[0].source for w in ("strawberry", "blueberry", "invoice")] == [
        "red.png", "blue.png", "scan.pdf"]  # fmt: skip
    assert (sorted(asked), len(model.requests)) == (["blue.png", "red.png", "scan page 1.jpg"], 1)
    Knowledge(folder, read_images=[eyes, model]).search("x")
    assert len(asked) == 3  # it is kept

    def eyes(file):
        return "raspberry"

    assert len(Knowledge(folder, read_images=[eyes, model]).search("raspberry").passages) == 3  # another function


def test_knowledge_when_nobody_can_read(tmp_path, project):
    folder = tmp_path / "docs"
    folder.mkdir()
    (folder / "a.png").write_bytes(png())
    (folder / "scan.pdf").write_bytes(scan("white"))
    know = Knowledge(folder, read_images=lambda f: None)
    with pytest.warns(UserWarning, match="Nobody has read"):
        know.search("x")
    problems = {f["path"]: f["problem"] for f in asyncio.run(know.overview())}
    assert problems == {"a.png": "nobody could read this picture", "scan.pdf": "1 pictures in it were not read"}

    def broken(file):
        raise ValueError("no engine")

    know = Knowledge(folder, read_images=broken)
    know.search("x")
    assert "no engine" in str(asyncio.run(know.overview()))


def test_readers_of_knowledge(tmp_path, project):
    folder = tmp_path / "docs"
    folder.mkdir()
    for name in ("list.aaa", "pdf.bbb", "text.ccc", "word.ddd", "bad.eee"):
        (folder / name).write_bytes(b"x")
    body = docx(
        tmp_path / "w.docx", p(t("mango")) + p(image("r1")), {"word/media/a.png": png()}, link("r1", "media/a.png")
    )
    readers = {
        "aaa": lambda path: ["papaya", File(png(), "a.png")],
        "bbb": lambda path: pdf(flowchart, "guava and more words on this page"),
        "ccc": later,
        "ddd": lambda path: File(body.read_bytes(), "w.docx"),
        "eee": lambda path: File(b"x", "a.xyz"),
    }
    know = Knowledge(folder, readers=readers, read_images=lambda f: f"seen {f.name}")
    found = {w: know.search(w).passages[0].text for w in ("papaya", "guava", "later", "mango")}
    assert "[picture 1]\nseen list picture 1.png" in found["papaya"]
    assert "seen pdf page 1.jpg" in found["guava"]
    assert "seen word picture 1.png" in found["mango"]
    assert "nobody can read that" in str(asyncio.run(know.overview()))
    with pytest.warns(UserWarning, match="Nobody has read"):
        plain = Knowledge(folder, readers=readers).search("guava").passages[0]
    assert "guava" in plain.text
