"""Files written by the usual packages, read without them."""

import datetime as dt
import zipfile

import pytest

from surefoot.documents import READERS, Section, Unreadable, cut, read


def sections(path):
    return [(s.place, s.text.strip()) for s in read(path, READERS)]


def pdf(*pages):
    """A small PDF by hand."""
    count = len(pages)
    kids = " ".join(f"{4 + 2 * i} 0 R" for i in range(count))
    parts = [
        "<< /Type /Catalog /Pages 2 0 R >>",
        f"<< /Type /Pages /Kids [{kids}] /Count {count} >>",
        "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>",
    ]
    for i, text in enumerate(pages):
        parts.append(
            f"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 300 300] /Contents {5 + 2 * i} 0 R "
            "/Resources << /Font << /F1 3 0 R >> >> >>"
        )
        stream = f"BT /F1 12 Tf 20 200 Td ({text}) Tj ET"
        parts.append(f"<< /Length {len(stream)} >>\nstream\n{stream}\nendstream")
    out, places = b"%PDF-1.4\n", []
    for i, part in enumerate(parts, 1):
        places.append(len(out))
        out += f"{i} 0 obj\n{part}\nendobj\n".encode()
    table = "".join(f"{p:010} 00000 n \n" for p in places)
    end = f"xref\n0 {len(parts) + 1}\n0000000000 65535 f \n{table}trailer\n<< /Size {len(parts) + 1} /Root 1 0 R >>\n"
    return out + f"{end}startxref\n{len(out)}\n%%EOF".encode()


def test_markdown(project):
    file = project / "a.md"
    file.write_text(
        "intro\n\n# One\ntext\n## Two ##\n```sh\n# not a heading\n```\n### Deep\nx\n## Empty\n# Last\ny", "utf-8"
    )
    assert sections(file) == [
        ("", "intro"),
        ("One", "text"),
        ("One > Two", "```sh\n# not a heading\n```"),
        ("One > Two > Deep", "x"),
        ("Last", "y"),
    ]


def test_html(project):
    file = project / "a.html"
    file.write_text(
        "<head><title>T</title><style>p{}</style></head><body><nav>Menu</nav><h1>Prices &amp; more</h1>"
        "<p>Tea <b>costs</b>\n 3.</p><ul><li>one<li>two</ul><script>evil()</script>"
        "<table><tr><th>a</th><th>b</th></tr><tr><td>1</td><td>2</td></tr></table></body>",
        "utf-8",
    )
    ((place, text),) = sections(file)
    assert place == "Prices & more"
    assert "Tea costs 3." in text
    assert "- one\n- two" in text
    assert "1 | 2" in text
    assert "evil" not in text
    assert "Menu" not in text


def test_word(project):
    from docx import Document

    made = Document()
    made.add_paragraph("Before")
    made.add_heading("Leave", 1)
    made.add_heading("Annual", 2)
    made.add_paragraph("14 days ").add_run("per year")
    table = made.add_table(2, 2)
    for i, text in enumerate(("Level", "Days", "Boss", "20")):
        table.cell(i // 2, i % 2).text = text
    made.save(project / "a.docx")
    before, annual = sections(project / "a.docx")
    assert before == ("", "Before")
    assert annual[0] == "Leave > Annual"
    assert "14 days per year" in annual[1]
    assert "Level | Days\nBoss | 20" in annual[1]


def test_powerpoint(project):
    from pptx import Presentation

    made = Presentation()
    for title in ("First", "Second"):
        slide = made.slides.add_slide(made.slide_layouts[1])
        slide.shapes.title.text = title
        slide.placeholders[1].text = f"about {title}"
    order = made.slides._sldIdLst  # move the second slide to the front, but keep the file names
    order.insert(0, order[1])
    made.save(project / "a.pptx")
    assert sections(project / "a.pptx") == [("slide 1", "Second\nabout Second"), ("slide 2", "First\nabout First")]


def test_excel(project):
    from openpyxl import Workbook

    made = Workbook()
    sheet = made.active
    sheet.title = "Staff"
    sheet.append(["Name", "Start", "", "Share", "Active"])
    sheet.append(["Ani", dt.date(2026, 3, 1), None, 0.1, True])
    sheet.append([])
    sheet.append(["Budi", dt.datetime(2026, 3, 1, 9, 30), None, 1234567, False])
    made.create_sheet("Empty")
    made.save(project / "a.xlsx")
    ((place, text),) = sections(project / "a.xlsx")
    assert place == "Staff, rows 2-4"
    assert text == "Ani | 2026-03-01 |  | 0.1 | TRUE\nBudi | 2026-03-01 09:30:00 |  | 1234567 | FALSE"
    (passage,) = cut(read(project / "a.xlsx", READERS)[0], 1000)
    assert passage.text.startswith("Name | Start |  | Share | Active\nAni")


def test_tables_and_json(project):
    (project / "a.csv").write_text("id;text\n" + "\n".join(f"{i};row {i}" for i in range(30)), "utf-8")
    first, second = read(project / "a.csv", READERS)
    assert (first.place, second.place, second.head) == ("rows 2-21", "rows 22-31", "id | text")
    (project / "b.json").write_text('[{"a": 1, "b": ["x"]}, {"a": 2}]')
    assert sections(project / "b.json") == [("item 1", 'a: 1\nb: ["x"]'), ("item 2", "a: 2")]
    (project / "c.jsonl").write_text('{"a": 1}\n\n5\n')
    assert sections(project / "c.jsonl") == [("item 1", "a: 1"), ("item 2", "value: 5")]
    (project / "d.json").write_text('{"a": {"b": 1}}')
    assert '"b": 1' in sections(project / "d.json")[0][1]
    (project / "e.csv").write_text("only a header")
    assert sections(project / "e.csv") == [("row 1", "only a header")]


def test_pdf(project):
    (project / "a.pdf").write_bytes(pdf("Hello page one", "And page two"))
    assert sections(project / "a.pdf") == [("page 1", "Hello page one"), ("page 2", "And page two")]


def test_other_encodings(project):
    (project / "a.txt").write_bytes("Café".encode("cp1252"))
    (project / "b.txt").write_bytes("Tee für 2 €".encode("utf-16"))
    assert sections(project / "a.txt") == [("", "Café")]
    assert sections(project / "b.txt") == [("", "Tee für 2 €")]


def bomb(path):
    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as archive:
        archive.writestr("word/document.xml", b"0" * 201_000_000)


@pytest.mark.parametrize(
    ("name", "content", "why"),
    [
        ("a.docx", b"no archive", "damaged"),
        ("a.pdf", b"no pdf", "damaged"),
        ("b.pdf", pdf(""), "only pictures"),
        ("a.json", b"{", "not valid JSON"),
        ("a.jsonl", b"{", "not valid JSON"),
        ("a.txt", b"  \n", "empty"),
        ("b.docx", bomb, "when unpacked"),
    ],
)
def test_files_that_cannot_be_used(project, name, content, why):
    file = project / name
    content(file) if callable(content) else file.write_bytes(content)
    with pytest.raises(Unreadable, match=why):
        read(file, READERS)


def test_cutting():
    text = "\n\n".join(f"Paragraph {i}. " + "word " * 30 for i in range(10))
    made = list(cut(Section(text, "p"), 400))
    assert all(len(m.text) <= 400 and m.place == "p" for m in made)
    assert all(any(f"Paragraph {i}." in m.text for m in made) for i in range(10))
    assert len(made) == 5
    # Sentences stay whole, and a short last one is repeated.
    long = " ".join(f"This is sentence number {i}." for i in range(60))
    made = list(cut(Section(long), 300))
    assert all(m.text.endswith(".") and m.text.startswith("This") and len(m.text) <= 300 for m in made)
    assert [m.text for m in cut(Section("x" * 1000), 300)] == ["x" * 300] * 3 + ["x" * 100]
    short = "a" * 280 + "\n\nbridge\n\n" + "b" * 280
    assert [m.text for m in cut(Section(short), 300)] == ["a" * 280 + "\n\nbridge", "bridge\n\n" + "b" * 280]
