import io
import json
from pathlib import Path

import pytest
from PIL import Image, ImageDraw, ImageFont

from surefoot import Agent, File, Knowledge, SurefootError, export, find_documents, find_in_files, forget, tool
from surefoot.cli import main
from surefoot.seek import Wanted
from surefoot.testing import Scripted, call

NAME = "Zoraya Putri"


@pytest.fixture
def reader():
    pytest.importorskip("rapidocr")


def draw(*lines, size=30):
    image = Image.new("RGB", (900, 80 + 60 * len(lines)), "white")
    for n, line in enumerate(lines):
        ImageDraw.Draw(image).text((20, 20 + n * 60), line, fill="black", font=ImageFont.load_default(size))
    return image


def saved(image, kind="PNG", name="card.png", **more):
    out = io.BytesIO()
    image.save(out, kind, **more)
    return File(out.getvalue(), name)


def look(user, *files):
    Agent(model=Scripted("ok"), name="a").run("look", user=user, files=list(files))


def kept():
    return {f.name for f in Path(".surefoot/files").glob("*")}


@pytest.mark.parametrize(
    ("text", "from_picture", "there"),
    [
        ("Kepada Yth. Zoraya  Putri,", False, True),
        ("ZORAYAPUTRI", False, True),
        ("Nama: Zoraya\nPutri", False, True),
        ("NamaZoraya Putri", False, True),
        ("Zor\u00e1ya Putri", False, True),
        ("Z O R A Y A  P U T R I", False, True),
        ("Zoraya-Putri.pdf", False, True),
        ("Zoraya Putriani", False, False),
        ("Azoraya Putri", False, False),
        ("Zoraya", False, False),
        ("Zoraya Putrl", False, False),
        ("Zoraya Putrl", True, True),
        ("ZQRAYA PUTRI", True, False),
        ("Z0RAYA PUTR1", True, True),
    ],
)
def test_names_are_found_as_pictures_show_them(text, from_picture, there):
    assert Wanted([NAME]).is_in(text, from_picture) == there


def test_short_and_other_texts():
    assert not Wanted(["Ali"]).is_in("that is all", True)  # an l and an i look the same
    assert Wanted(["0812-3456-7890"]).is_in("Tel 0812 34567890")
    assert Wanted(["z.putri@example.com"]).is_in("z.putri@example.com, 3 May")
    assert not Wanted(["Yani Wijaya"]).is_in("Ani Wijaya")
    assert not Wanted(["Ani Wijaya"]).is_in("YANI WIJAYA, Yani Wijaya, yani wijaya")
    with pytest.raises(SurefootError, match="too short"):
        Wanted(["A."])


@pytest.mark.files_only
def test_pictures_of_others_that_show_somebody(reader, project, capsys):
    shows, other = saved(draw("KARTU PELANGGAN", "Nama : ZORAYA PUTRI", "Kota : Solo")), saved(draw("Order 4711"))
    look("budi", shows, other)
    look("zoraya", saved(draw("my own card"), name="own.png"))
    found = find_in_files("zoraya", [NAME])
    assert ([f.path.name for f in found.found], found.unread) == ([shows.key], [])
    assert len(kept()) == 3  # looking changes nothing
    assert main(["forget", "zoraya", "--yes", "--mentions", NAME, "--in-files"]) == 0
    out = capsys.readouterr().out
    assert "shows it: card.png" in out
    assert "1 files" in out
    assert kept() == {other.key}
    runs = export("budi")["runs"]
    assert len(runs) == 1
    text = json.dumps(runs)
    assert text.count('"name": "(deleted)"') >= 1
    assert "card.png" in text  # the name of the other one


def test_every_page_of_a_pdf_is_seen(reader, project):
    pdf = pytest.importorskip("pypdf")
    scan = saved(draw("Page one"), "PDF", "scan.pdf", save_all=True, append_images=[draw("Signed: Zoraya Putri")])
    assert len(pdf.PdfReader(io.BytesIO(scan.data)).pages) == 2
    look("budi", scan)
    assert [f.names for f in find_in_files("x", [NAME]).found] == [["scan.pdf"]]
    assert forget("x", mentions=[NAME], in_files=True) == {"files": 1}
    assert not kept()


def test_a_picture_on_a_page_with_text_is_seen(reader, project):
    raw = pytest.importorskip("pypdfium2.raw")
    import pypdfium2

    document = pypdfium2.PdfDocument.new()
    page = document.new_page(600, 800)
    font = raw.FPDFText_LoadStandardFont(document, b"Helvetica")
    text = raw.FPDFPageObj_CreateTextObj(document, font, 14)
    words = (raw.FPDF_WCHAR * 40)(*map(ord, "This page has a text of its own."))
    raw.FPDFText_SetText(text, words)
    raw.FPDFPageObj_Transform(text, 1, 0, 0, 1, 50, 750)
    raw.FPDFPage_InsertObject(page, text)
    jpeg = io.BytesIO(saved(draw("Zoraya Putri"), "JPEG").data)
    image = pypdfium2.PdfImage.new(document)
    image.load_jpeg(jpeg, inline=True)
    image.set_matrix(pypdfium2.PdfMatrix().scale(500, 80).translate(50, 400))
    page.insert_obj(image)
    page.gen_content()
    out = io.BytesIO()
    document.save(out)
    look("budi", File(out.getvalue(), "mixed.pdf"))
    assert len(find_in_files("x", [NAME]).found) == 1


@pytest.mark.files_only
def test_other_files_names_and_what_cannot_be_read(reader, project, capsys):
    made = [
        File(b"name,city\nZoraya Putri,Solo\n", "list.csv"),
        File(b"name,city\nBudi,Solo\n", "other.csv"),
        File(b"\x00\x01sound", "call.mp3"),
        File(b"\x00\x02sound", "zoraya_putri.mp3"),
        File(b"%PDF-1.7 broken", "broken.pdf"),
    ]

    @tool(effect="read")
    def fetch() -> list:
        """Get files."""
        return made

    Agent(model=Scripted(call("fetch"), "ok"), tools=[fetch], name="a").run("go", user="budi")
    found = find_in_files("x", [NAME])
    assert sorted(n for f in found.found for n in f.names) == ["list.csv", "zoraya_putri.mp3"]
    assert sorted(n for f in found.unread for n in f.names) == ["broken.pdf", "call.mp3"]
    assert all(f.why for f in found.unread)
    main(["forget", "x", "--yes", "--mentions", NAME, "--in-files"])
    assert "look yourself: call.mp3" in capsys.readouterr().out
    assert kept() == {made[1].key, made[2].key, made[4].key}
    assert "zoraya_putri" not in json.dumps(export("budi"))


@pytest.mark.files_only
def test_nothing_is_half_deleted_without_the_reader(project, monkeypatch):
    look("budi", saved(draw("x")))
    look("ani", saved(draw("y")))
    monkeypatch.setattr("surefoot.seek.find_spec", lambda name: None)
    with pytest.raises(SurefootError, match="pip install rapidocr"):
        forget("ani", mentions=[NAME], in_files=True)
    assert len(kept()) == 2
    assert export("ani")["runs"]
    with pytest.raises(SurefootError, match="needs mentions"):
        forget("ani", in_files=True)
    assert main(["forget", "ani", "--in-files", "--yes"]) == 1
    forget("ani", mentions=[NAME])  # without files it needs no reader
    assert len(kept()) == 1


def test_documents_are_named(project, capsys):
    folder = project / "docs"
    folder.mkdir()
    (folder / "team.md").write_text("# Team\nOur lead is Zoraya Putri.\n", "utf-8")
    (folder / "tea.md").write_text("# Tea\nGreen.\n", "utf-8")
    Knowledge(str(folder)).search("lead")
    found = find_documents([NAME])
    assert [Path(f).name for f in found] == ["team.md"]
    main(["forget", "x", "--yes", "--mentions", NAME])
    assert "team.md" in capsys.readouterr().out
    (folder / "team.md").write_text("# Team\nOur lead has left.\n", "utf-8")
    import os

    os.utime(folder / "team.md", (1, 1))
    fresh = Knowledge(str(folder))
    fresh.search("lead")
    assert find_documents([NAME]) == []
