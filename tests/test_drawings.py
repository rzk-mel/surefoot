"""Diagrams that are drawn with shapes, SmartArt, charts, and the places of pictures."""

import io
import zipfile

import pytest
from PIL import Image

from surefoot.documents import READERS

W = (
    'xmlns:w="w" xmlns:wp="wp" xmlns:a="a" xmlns:wps="wps" xmlns:wpc="wpc" xmlns:mc="mc" xmlns:pic="pic" '
    'xmlns:r="r" xmlns:wpg="wpg" xmlns:v="v" xmlns:o="o" xmlns:dgm="dgm" xmlns:c="c"'
)
IN = 914_400


def png(color="red", size=(60, 40)):
    out = io.BytesIO()
    Image.new("RGB", size, color).save(out, "PNG")
    return out.getvalue()


def docx(path, body, files=(), links=""):
    with zipfile.ZipFile(path, "w") as z:
        z.writestr("word/document.xml", f"<w:document {W}><w:body>{body}</w:body></w:document>")
        z.writestr("word/_rels/document.xml.rels", f'<Relationships xmlns="x">{links}</Relationships>')
        for name, data in dict(files).items():
            z.writestr(name, data)
    return path


def link(id, target, more=""):
    return f'<Relationship Id="{id}" Target="{target}" {more}/>'


def image(id, about="", cx=2 * IN, cy=IN):
    return (
        f'<w:drawing><wp:inline><wp:extent cx="{cx}" cy="{cy}"/><wp:docPr id="1" name="x" descr="{about}"/><a:graphic>'
        f'<a:graphicData><pic:pic><pic:blipFill><a:blip r:embed="{id}"/></pic:blipFill><pic:spPr><a:xfrm>'
        f'<a:off x="0" y="0"/><a:ext cx="{cx}" cy="{cy}"/></a:xfrm></pic:spPr></pic:pic></a:graphicData></a:graphic>'
        "</wp:inline></w:drawing>"
    )


def p(*inside):
    return f"<w:p><w:r>{''.join(inside)}</w:r></w:p>"


def t(text):
    return f"<w:t>{text}</w:t>"


def box(id, text, x, y, w=2, h=0.5):
    return (
        f'<wps:wsp><wps:cNvPr id="{id}" name="s"/><wps:cNvSpPr/><wps:spPr><a:xfrm><a:off x="{int(x * IN)}" '
        f'y="{int(y * IN)}"/><a:ext cx="{int(w * IN)}" cy="{int(h * IN)}"/></a:xfrm></wps:spPr><wps:txbx>'
        f"<w:txbxContent>{p(t(text))}</w:txbxContent></wps:txbx></wps:wsp>"
    )


def arrow(id, start="", end="", x=0, y=0, w=0, h=0.5, head="tailEnd", flip=""):
    ends = (f'<a:stCxn id="{start}" idx="2"/>' if start else "") + (f'<a:endCxn id="{end}" idx="0"/>' if end else "")
    line = f'<a:ln><a:{head} type="triangle"/></a:ln>' if head else "<a:ln/>"
    return (
        f'<wps:wsp><wps:cNvPr id="{id}" name="c"/><wps:cNvCnPr>{ends}</wps:cNvCnPr><wps:spPr><a:xfrm {flip}>'
        f'<a:off x="{int(x * IN)}" y="{int(y * IN)}"/><a:ext cx="{int(w * IN)}" cy="{int(h * IN)}"/></a:xfrm>{line}'
        "</wps:spPr></wps:wsp>"
    )


def canvas(*inside):
    return (
        "<mc:AlternateContent><mc:Choice><w:drawing><wp:inline><a:graphic><a:graphicData><wpc:wpc>"
        f"{''.join(inside)}</wpc:wpc></a:graphicData></a:graphic></wp:inline></w:drawing></mc:Choice>"
        f"<mc:Fallback><w:pict><v:shape><v:textbox><w:txbxContent>{p(t('old copy'))}</w:txbxContent></v:textbox>"
        "</v:shape></w:pict></mc:Fallback></mc:AlternateContent>"
    )


def read(path):
    return list(READERS[path.suffix](path))


LEAVE = [
    box(1, "Ask for leave", 1, 0),
    box(2, "Boss agrees?", 1, 1),
    box(3, "HR writes it down", 0, 2),
    box(4, "Finished", 3, 2),
]


def test_arrows_of_a_canvas_are_read_exactly(tmp_path):
    drawn = canvas(
        *LEAVE,
        arrow(5, 1, 2, 2, 0.5),
        arrow(6, 2, 3, 1, 1.5, 1, flip='flipH="1"'),
        arrow(7, 2, 4, 2, 1.5, 2),
        box(8, "yes", 0.7, 1.6, 0.4, 0.2),
        box(9, "no", 3.4, 1.6, 0.4, 0.2),
    )
    (made,) = read(docx(tmp_path / "a.docx", p(t("How it goes:")) + p(drawn) + p(t("End."))))
    assert "old copy" not in made.text
    assert made.text.split("\n[diagram, one line for each arrow:]\n")[1].splitlines()[:3] == [
        "Ask for leave -> Boss agrees?",
        "Boss agrees? -> [yes] HR writes it down",
        "Boss agrees? -> [no] Finished",
    ]
    assert made.text.startswith("How it goes:")
    assert made.text.rstrip().endswith("End.")


def test_arrows_that_only_lie_beside_a_shape(tmp_path):
    drawn = canvas(
        *LEAVE,
        arrow(5, "", "", 2, 0.5),
        arrow(6, "", "", 1, 1.5, 1, 0.5, "headEnd"),  # from the upper left, and it points back there
        arrow(7, "", "", 8, 8),
        arrow(8, 3, 4, 2, 2.2, 1, 0, ""),
    )
    (made,) = read(docx(tmp_path / "a.docx", p(drawn)))
    assert "Ask for leave -> Boss agrees?" in made.text
    assert "Boss agrees? -> " not in made.text
    assert "HR writes it down -- Finished" in made.text
    assert "(1 more arrows do not end at a shape)" in made.text
    (made,) = read(docx(tmp_path / "b.docx", p(canvas(box(1, "A", 0, 0), arrow(7, "", "", 8, 8)))))
    assert "a PDF of it would show it" in made.text


def anchor(shape, x, y, frame="column"):
    return (
        f'<mc:AlternateContent><mc:Choice><w:drawing><wp:anchor><wp:positionH relativeFrom="{frame}"><wp:posOffset>'
        f'{int(x * IN)}</wp:posOffset></wp:positionH><wp:positionV relativeFrom="paragraph"><wp:posOffset>{int(y * IN)}'
        f"</wp:posOffset></wp:positionV><a:graphic><a:graphicData>{shape}</a:graphicData></a:graphic></wp:anchor>"
        "</w:drawing></mc:Choice></mc:AlternateContent>"
    )


def test_shapes_that_stand_alone_on_a_page(tmp_path):
    drawn = [
        anchor(box(1, "Start", 0, 0), 1, 0),
        anchor(box(2, "Stop", 0, 0), 1, 1),
        anchor(arrow(3, "", "", 0, 0), 2, 0.5),
    ]
    (made,) = read(docx(tmp_path / "a.docx", p(*drawn)))
    assert "Start -> Stop" in made.text
    assert made.text.count("Start") == 1
    drawn[1] = anchor(box(2, "Stop", 0, 0), 1, 1, "page")  # nobody knows how far these are from each other
    (made,) = read(docx(tmp_path / "a.docx", p(*drawn)))
    assert "->" not in made.text
    assert "PDF" in made.text


def test_pictures_keep_their_place(tmp_path):
    body = (
        p(t("Before"))
        + p(image("r1", "The way of a request"))
        + p(t("Between"))
        + p(image("r1"), image("r2"), image("r3", cx=100_000, cy=100_000), image("r4", "a map"))
        + f"<w:tbl><w:tr><w:tc>{p(t('cell'))}</w:tc><w:tc>{p(image('r2'))}</w:tc></w:tr></w:tbl>"
        + p("<w:object><v:shape><v:imagedata r:id='r5' o:title=''/></v:shape></w:object>")
    )
    links = (
        link("r1", "media/a.png")
        + link("r2", "/word/media/b.png")
        + link("r3", "media/c.png")
        + link("r4", "https://example.com/x.png", 'TargetMode="External"')
        + link("r5", "media/d.emf")
    )
    files = {"word/media/a.png": png(), "word/media/b.png": png("blue"), "word/media/c.png": png("green"),
             "word/media/d.emf": b"\x01\x00\x00\x00emf"}  # fmt: skip
    (made,) = read(docx(tmp_path / "a.docx", body, files, links))
    lines = [line for line in made.text.splitlines() if line.strip()]
    assert lines == [
        "Before", "[picture 1: The way of a request]", "Between", "[picture 1]", "[picture 2]",
        "[picture 3 (a map): it is only a link, so it is not in the file]", "cell | [picture 2]", "[picture 4]",
    ]  # fmt: skip
    assert [f.name for f in made.pictures] == ["picture 1", "picture 2", "picture 4"]
    assert made.pictures[1].data == png("blue")


def test_smart_art(tmp_path):
    drawn = (
        '<w:drawing><wp:inline><a:graphic><a:graphicData><dgm:relIds r:dm="d" r:lo="l"/></a:graphicData></a:graphic>'
        "</wp:inline></w:drawing>"
    )
    points = "".join(
        f'<dgm:pt modelId="{i}"{kind}><dgm:t><a:p><a:r><a:t>{text}</a:t></a:r></a:p></dgm:t></dgm:pt>'
        for i, text, kind in [
            ("0", "", ' type="doc"'), ("1", "Order", ""), ("2", "Pay", ""), ("3", "By card", ""),
            ("9", "", ' type="sibTrans"'),
        ]
    )  # fmt: skip
    ways = "".join(
        f'<dgm:cxn modelId="c{i}" srcId="{a}" destId="{b}" srcOrd="{o}"/>'
        for i, (a, b, o) in enumerate([("0", "2", 1), ("0", "1", 0), ("2", "3", 0)])
    )
    files = {
        "word/diagrams/data1.xml": f'<dgm:dataModel xmlns:dgm="d" xmlns:a="a"><dgm:ptLst>{points}</dgm:ptLst>'
        f"<dgm:cxnLst>{ways}</dgm:cxnLst></dgm:dataModel>",
        "word/diagrams/layout1.xml": '<dgm:layoutDef xmlns:dgm="d" uniqueId="urn:x/layout/process1"/>',
    }
    links = link("d", "diagrams/data1.xml") + link("l", "diagrams/layout1.xml")
    (made,) = read(docx(tmp_path / "a.docx", p(drawn), files, links))
    assert made.text.strip() == "[diagram (process1), in its order:]\n1. Order\n2. Pay\n   1. By card"


def test_slides(tmp_path):
    pptx = pytest.importorskip("pptx")
    from pptx.chart.data import CategoryChartData
    from pptx.enum.chart import XL_CHART_TYPE
    from pptx.enum.shapes import MSO_CONNECTOR, MSO_SHAPE
    from pptx.oxml.ns import qn
    from pptx.util import Inches

    show = pptx.Presentation()
    slide = show.slides.add_slide(show.slide_layouts[5])
    slide.shapes.title.text = "Returns"
    group = slide.shapes.add_group_shape()
    made = []
    for text, x, y in [("Parcel arrives", 1, 2), ("Damaged?", 1, 3.5), ("Refund", 1, 5), ("Back to stock", 5, 3.5)]:
        shape = group.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(x), Inches(y), Inches(2), Inches(0.7))
        shape.text_frame.text = text
        made.append(shape)
    for a, b, out, into in [(0, 1, 2, 0), (1, 2, 2, 0), (1, 3, 3, 1)]:
        line = group.shapes.add_connector(MSO_CONNECTOR.STRAIGHT, 0, 0, 0, 0)
        line.begin_connect(made[a], out)
        line.end_connect(made[b], into)
        ln = line.line._get_or_add_ln()
        ln.append(ln.makeelement(qn("a:tailEnd"), {"type": "triangle"}))
    for text, x, y in [("Yes", 2.1, 4.4), ("No", 3.8, 3.4)]:
        group.shapes.add_textbox(Inches(x), Inches(y), Inches(0.5), Inches(0.3)).text_frame.text = text
    slide.shapes.add_picture(io.BytesIO(png()), Inches(7), Inches(1), Inches(2), Inches(2))
    second = show.slides.add_slide(show.slide_layouts[5])
    second.shapes.title.text = "Sales"
    data = CategoryChartData()
    data.categories = ["May", "June"]
    data.add_series("Tea", (3, 5))
    data.add_series("Coffee", (4, 1.5))
    second.shapes.add_chart(XL_CHART_TYPE.COLUMN_CLUSTERED, 0, 0, Inches(5), Inches(3), data)
    second.shapes.add_table(1, 2, 0, 0, Inches(3), Inches(1)).table.cell(0, 1).text = "in a table"
    second.shapes.add_picture(io.BytesIO(png()), Inches(7), Inches(1), Inches(2), Inches(2))
    show.save(tmp_path / "a.pptx")
    one, two = read(tmp_path / "a.pptx")
    assert one.text.splitlines() == [
        "Returns",
        "[picture 1]",
        "[diagram, one line for each arrow:]",
        "Parcel arrives -> Damaged?",
        "Damaged? -> [Yes] Refund",
        "Damaged? -> [No] Back to stock",
    ]
    assert "[chart (bar)" in two.text
    assert "| Tea | Coffee" in two.text
    assert "June | 5 | 1.5" in two.text or "June | 5.0 | 1.5" in two.text
    assert "in a table" in two.text
    assert [f.name for f in one.pictures] == [f.name for f in two.pictures] == ["picture 1"]


def test_sheets(tmp_path):
    openpyxl = pytest.importorskip("openpyxl")
    from openpyxl.drawing.image import Image as Picture

    book = openpyxl.Workbook()
    sheet = book.active
    sheet.title = "Stock"
    for row in [("tea", "kg"), ("green", 3)]:
        sheet.append(row)
    sheet.add_image(Picture(io.BytesIO(png(size=(300, 200)))), "D2")
    book.save(tmp_path / "a.xlsx")
    table, drawn = read(tmp_path / "a.xlsx")
    assert (table.head, table.pictures) == ("tea | kg", [])
    assert drawn.place == "Stock, drawings"
    assert drawn.text.startswith("[picture 1")
    assert len(drawn.pictures) == 1
