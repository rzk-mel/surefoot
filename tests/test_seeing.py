"""Pictures inside of documents, and what happens if a model cannot see them."""

import asyncio
import base64
import io
import json
import warnings

import httpx
import pytest
from PIL import Image, ImageDraw
from test_drawings import docx, image, link, p, png, t

from surefoot import Agent, File, Knowledge, Mask, ModelError, OpenAICompatible, SurefootError, find_in_files, tool
from surefoot.files import attach, pdf_parts, pictured_pages
from surefoot.models.anthropic import Anthropic
from surefoot.models.base import Request
from surefoot.models.openai import OpenAI
from surefoot.testing import Scripted, call


@pytest.fixture
def report(tmp_path):
    body = p(t("First")) + p(image("r1", "how it goes")) + p(t("Then")) + p(image("r2"))
    links = link("r1", "media/a.png") + link("r2", "media/b.png")
    files = {"word/media/a.png": png(), "word/media/b.png": png("blue")}
    return docx(tmp_path / "report.docx", body, files, links)


def pdf(draw, words="A page with enough words of its own"):
    """A page with a text layer, and with what ``draw`` puts on it."""
    import pypdfium2
    from pypdfium2 import raw

    document = pypdfium2.PdfDocument.new()
    page = document.new_page(600, 800)
    text = raw.FPDFPageObj_CreateTextObj(document, raw.FPDFText_LoadStandardFont(document, b"Helvetica"), 14)
    raw.FPDFText_SetText(text, (raw.FPDF_WCHAR * (len(words) + 1))(*map(ord, words)))
    raw.FPDFPageObj_Transform(text, 1, 0, 0, 1, 50, 750)
    raw.FPDFPage_InsertObject(page, text)
    draw(document, page, raw)
    page.gen_content()
    out = io.BytesIO()
    document.save(out)
    return out.getvalue()


def line(page, raw, *points):
    path = raw.FPDFPageObj_CreateNewPath(*points[0])
    for point in points[1:]:
        raw.FPDFPath_LineTo(path, *point)
    raw.FPDFPath_SetDrawMode(path, 0, True)
    raw.FPDFPage_InsertObject(page, path)


def flowchart(document, page, raw):
    for y in (600, 450, 300):
        line(page, raw, (200, y), (400, y), (400, y - 60), (200, y - 60), (200, y))
        line(page, raw, (290, y - 80), (300, y - 90), (310, y - 80))


def grid(document, page, raw):
    for y in range(100, 700, 40):
        line(page, raw, (50, y), (550, y))


def photo(size):
    def draw(document, page, raw):
        import pypdfium2

        out = io.BytesIO()
        Image.new("RGB", (80, 80), "red").save(out, "JPEG")
        made = pypdfium2.PdfImage.new(document)
        made.load_jpeg(io.BytesIO(out.getvalue()), inline=True)
        made.set_matrix(pypdfium2.PdfMatrix().scale(size, size).translate(50, 300))
        page.insert_obj(made)

    return draw


def test_a_document_brings_its_pictures(report):
    message = attach("Explain", [report, png("green")])
    assert "First\n\n\n[picture 1: how it goes]" in message["text"]
    assert [f.get("label") for f in message["files"]] == ["picture 1 of report.docx", "picture 2 of report.docx", None]
    assert message["files"][0]["name"] == "report picture 1.png"
    assert base64.b64decode(message["files"][1]["data"]) == png("blue")
    request = Request("", [message])
    for model in (Anthropic("claude-x"), OpenAI("gpt-x"), OpenAICompatible("x", "https://e.com/v1")):
        body = json.dumps(model.body(request))
        at = [body.index(w) for w in ("picture 1 of report.docx:", base64.b64encode(png()).decode(),
                                      "picture 2 of report.docx:", base64.b64encode(png("blue")).decode())]  # fmt: skip
        assert at == sorted(at)  # each name stands before its picture


def test_pictures_that_no_model_can_read(tmp_path):
    links = link("r1", "media/a.emf") + link("r2", "media/b.bmp") + link("r3", "media/c.png")
    out = io.BytesIO()
    Image.new("RGB", (9, 9), "red").save(out, "BMP")
    files = {
        "word/media/a.emf": b"\x01\x00\x00\x00",
        "word/media/b.bmp": out.getvalue(),
        "word/media/c.png": png()[:40],
    }
    path = docx(tmp_path / "a.docx", p(image("r1", "the plan")) + p(image("r2")) + p(image("r3")), files, links)
    with warnings.catch_warnings(record=True) as told:
        warnings.simplefilter("always")
        message = attach("?", [path])
    assert "a.docx, picture 1: it is in a form that models cannot read" in str(told[0].message)
    assert "a.docx, picture 3: it cannot be read" in str(told[1].message)
    assert "[picture 1 (it is in a form that models cannot read, such as EMF" in message["text"]
    assert ": the plan]" in message["text"]
    assert [f["type"] for f in message["files"]] == ["image/jpeg"]


def test_very_many_pictures(tmp_path, monkeypatch, report):
    monkeypatch.setattr("surefoot.files.MOST", 1)
    with pytest.warns(UserWarning, match="a file may bring 1"):
        assert len(attach("?", [report])["files"]) == 1


@pytest.mark.parametrize(
    ("draw", "large", "any"),
    [(flowchart, [1], []), (grid, [], []), (photo(200), [1], [1]), (photo(40), [], [1]), (lambda *_: None, [], [])],
)
def test_pages_with_something_to_see(draw, large, any):
    data = pdf(draw)
    assert pictured_pages(data, large=True) == large
    assert pictured_pages(data) == any


def test_pdfs_for_servers_that_know_no_pdf(monkeypatch):
    data = base64.b64encode(pdf(flowchart)).decode()
    text, pages = pdf_parts(data, "a.pdf")
    assert "enough words" in text
    assert [p["label"] for p in pages] == ["page 1 of a.pdf"]
    pdf_parts.cache_clear()
    monkeypatch.setitem(__import__("sys").modules, "pypdfium2", None)
    text, pages = pdf_parts(data, "a.pdf")
    assert "enough words" in text
    assert "pip install pypdfium2" in text
    assert pages == ()
    pdf_parts.cache_clear()


# -- models that see nothing -----------------------------------------------


class Blind(Scripted):
    takes_pdf = False

    def __init__(self, *answers, why="this model does not support image input", status=400):
        super().__init__(*answers)
        self.why, self.status, self.asked = why, status, 0

    async def stream(self, request):
        self.asked += 1
        if any(not f.get("words") for m in request.messages for f in m.get("files") or ()):
            raise ModelError(self.why, status=self.status)
        async for item in super().stream(request):
            yield item


def test_a_model_without_eyes_gets_the_text(report, project):
    model = Blind("one", "two", "three")
    agent = Agent(model=model)
    with pytest.warns(UserWarning, match="cannot see pictures, so it only got the text"):
        assert agent.run("?", files=[report]).text == "one"
    text = model.requests[0].messages[0]["text"]
    assert "[picture 1: how it goes]" in text
    assert "[You cannot see these pictures: picture 1 of report.docx, picture 2 of report.docx]" in text
    with pytest.warns(UserWarning, match="cannot see"):
        agent.run("?", files=[report])
    assert model.asked == 3  # the second time it is known already
    with pytest.warns(UserWarning, match="cannot see"):
        agent.run("?", files=[File(pdf(photo(200)), "a.pdf")])
    with pytest.raises(ModelError, match=r"cannot use a\.png"):
        agent.run("?", files=[File(png(), "a.png")])


def test_other_errors_stay_errors(report):
    model = Blind("never", why="no such model", status=404)
    with pytest.raises(ModelError, match="no such model"):
        Agent(model=model).run("?", files=[report])
    model = Blind("shorter", "again", why="too long")
    with pytest.warns(UserWarning, match="cannot see"):
        Agent(model=model).run("?", files=[report])
    with pytest.warns(UserWarning, match="cannot see"):
        Agent(model=model).run("?", files=[report])
    assert model.asked == 4  # nobody knows why, so it is tried again
    model = Blind("never", why="no images", status=400)
    with pytest.raises(ModelError, match="no images"):
        Agent(model=model).run("?", files=[png()])


def test_ollama_is_asked_whether_a_model_sees(monkeypatch):
    asked = []

    def answer(request):
        asked.append(str(request.url))
        name = json.loads(request.content)["model"]
        return httpx.Response(200, json={"capabilities": ["completion", *(["vision"] if name == "eyes" else [])]})

    client = httpx.AsyncClient(transport=httpx.MockTransport(answer))
    monkeypatch.setattr("surefoot.models.base._client", lambda: client)

    async def go():
        blind, eyes = (OpenAICompatible(n, "http://h:1/v1", provider="Ollama") for n in ("text", "eyes"))
        assert (await blind.sees(), await eyes.sees(), await blind.sees()) == (False, True, False)
        assert await OpenAICompatible("x", "http://h:1/v1").sees() is None

    asyncio.run(go())
    assert asked == ["http://h:1/api/show"] * 2


def test_masks_and_pictures_of_documents(report):
    model = Scripted("ok", "ok")
    Agent(model=model, mask=Mask(files=False)).run("?", files=[report])  # the text alone is allowed
    assert "files" not in model.requests[0].messages[0]
    assert "You cannot see these files" in model.requests[0].messages[0]["text"]
    with pytest.raises(SurefootError, match="does not allow"):
        Agent(model=model, mask=Mask(files=False)).run("?", files=[png()])


# -- Knowledge -------------------------------------------------------------


def test_knowledge_writes_down_what_pictures_show(report, tmp_path, project):
    (tmp_path / "plan.pdf").write_bytes(pdf(flowchart))
    (tmp_path / "logo.pdf").write_bytes(pdf(photo(200), "A letter with a large logo on it"))
    asked = []

    def look(request):
        file, ask = request.messages[0]["files"][0], request.instructions
        asked.append((file["name"], "known already" in ask))
        assert "one entry for every arrow" in ask
        shown = Image.open(io.BytesIO(base64.b64decode(file["data"]))).convert("RGB")
        if file["name"].startswith("page"):
            steps = (
                [("Harvest", "", "Dry"), ("Dry", "if wet", "Harvest")] if shown.getpixel((150, 900))[1] > 200 else []
            )
            arrows = [{"from": a, "label": label, "to": b} for a, label, b in steps]
            return json.dumps({"text": "", "arrows": arrows, "shows": ""})
        return "Steam -> Roll" if shown.getpixel((2, 2))[0] > 200 else "A blue tin"

    know = Knowledge(tmp_path, read_images=Scripted(*[look] * 9))
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        found = know.search("roll")
    assert found.passages[0].title.startswith("report.docx")
    text = found.passages[0].text
    assert text.index("[picture 1: how it goes]\nSteam -> Roll") < text.index("Then") < text.index("A blue tin")
    plan = know.search("harvest").passages[0]
    assert plan.title == "plan.pdf, page 1"
    assert plan.text.endswith("[on a picture of this page:]\nHarvest -> Dry\nDry -> [if wet] Harvest")
    assert "on a picture" not in know.search("letter").passages[0].text
    assert sorted(known for _, known in asked) == [False, False, True, True]
    know.search("again")
    assert len(asked) == 4


def test_knowledge_says_that_nobody_has_looked(report, project, capsys):
    know = Knowledge(report)
    with pytest.warns(UserWarning, match=r"Nobody has read the pictures in report\.docx.*read_images"):
        found = know.search("first")
    assert "[picture 1: how it goes]" in found.passages[0].text
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        know.search("then")  # once is enough
    assert "2 pictures in it were not read" in str(asyncio.run(know.overview()))


def test_a_name_in_a_picture_of_a_document_is_found(tmp_path, project):
    pytest.importorskip("rapidocr")
    from PIL import ImageFont

    card = Image.new("RGB", (700, 120), "white")
    ImageDraw.Draw(card).text((20, 30), "Zoraya Putri", fill="black", font=ImageFont.load_default(40))
    out = io.BytesIO()
    card.save(out, "PNG")
    path = docx(tmp_path / "a.docx", p(image("r1")), {"word/media/a.png": out.getvalue()}, link("r1", "media/a.png"))
    made = File(path.read_bytes(), "a.docx")

    @tool(effect="read")
    def fetch() -> File:
        """Get it."""
        return made

    Agent(model=Scripted(call("fetch"), "ok"), tools=[fetch], name="a").run("go", user="budi")
    assert [f.names for f in find_in_files("x", ["Zoraya Putri"]).found] == [["a.docx"]]


def test_a_description_without_an_end_is_not_kept():
    from surefoot.files import pack
    from surefoot.knowledge import describe

    good = json.dumps(
        {"text": "Tea", "boxes": [], "arrows": [{"from": "a", "label": "", "to": "b"}] * 2, "shows": "A cup."}
    )
    model = Scripted('{"text": "a a a a', f"```json\n{good}\n```", '{"text": "a', '{"text": "a', "just words")
    model.steady = {"temperature": 0}
    file = pack(File(png(), "a.png"))
    assert asyncio.run(describe(model, file)) == "Tea\n\na -> b\n\nA cup."
    assert [r.options["temperature"] for r in model.requests] == [0, 0.5]
    with pytest.raises(ModelError, match=r"did not finish.*a\.png"):
        asyncio.run(describe(model, file))
    assert asyncio.run(describe(model, file)) == "just words"
