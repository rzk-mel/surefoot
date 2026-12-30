"""Read files and cut them into passages.

Everything except PDF works without another package. A passage keeps the
place it comes from, such as a heading, a page or a row.
"""

from __future__ import annotations

import asyncio
import contextlib
import csv
import datetime as dt
import inspect
import io
import json
import posixpath
import re
import xml.etree.ElementTree as ET
import zipfile
from collections.abc import Awaitable, Callable, Iterable, Iterator, Mapping
from dataclasses import dataclass, field
from html.parser import HTMLParser
from importlib.util import find_spec
from pathlib import Path
from typing import IO, Any

from .drawings import Drawings, Figure
from .errors import SurefootError
from .files import PICTURES as PICTURES
from .files import File, pictured_pages

_LARGEST = 200_000_000  # bytes of an unpacked Office file; a tiny file can unpack to a huge one


class Unreadable(Exception):
    """A file that cannot be used. The message says why."""


class Later(Unreadable):
    """A file that could not be read this time."""


@dataclass(slots=True)
class Section:
    """A part of a document. ``head`` is repeated in every passage, as for the column names of a table."""

    text: str
    place: str = ""
    head: str = ""
    pictures: list[Figure] = field(default_factory=list)  # their names stand in brackets in the text


# A reader may also return a file, such as the document as PDF, or a list with texts and pictures.
Reader = Callable[[Path], Any]


def _text(path: Path) -> str:
    data = path.read_bytes()
    if data.startswith((b"\xff\xfe", b"\xfe\xff")):
        return data.decode("utf-16", "replace")
    try:
        return data.decode("utf-8-sig")
    except UnicodeDecodeError:
        return data.decode("cp1252", "replace")


def _plain(path: Path) -> Iterator[Section]:
    yield Section(_text(path))


def _markdown(path: Path) -> Iterator[Section]:
    yield from by_heading(_text(path))


def by_heading(text: str) -> Iterator[Section]:
    """One section for each Markdown heading. The place has the headings above it, too."""
    heads: list[tuple[int, str]] = []
    lines: list[str] = []
    fence = ""

    def done() -> Iterator[Section]:
        if any(line.strip() for line in lines):
            yield Section("\n".join(lines), " > ".join(title for _, title in heads))

    for line in text.splitlines():
        mark = re.match(r"\s{0,3}(```+|~~~+)", line)
        if mark and (not fence or mark[1].startswith(fence)):
            fence = "" if fence else mark[1]
        found = None if fence else re.match(r"(#{1,6})\s+(.+?)\s*#*$", line)
        if found is None:
            lines.append(line)
            continue
        yield from done()
        level = len(found[1])
        heads[:] = [h for h in heads if h[0] < level] + [(level, found[2])]
        lines = []
    yield from done()


class _Page(HTMLParser):
    """HTML as simple Markdown: headings, lists and paragraphs, without scripts and menus."""

    _skip = frozenset(("script", "style", "noscript", "template", "svg", "nav", "head"))
    _block = frozenset(("p", "div", "section", "article", "table", "ul", "ol", "pre", "blockquote", "main", "header",
                        "footer", "br", "hr", "dl", "dd", "dt"))  # fmt: skip

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.out: list[str] = []
        self.hidden = 0

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if tag in self._skip:
            self.hidden += 1
        elif re.fullmatch(r"h[1-6]", tag):
            self.out.append("\n\n" + "#" * int(tag[1]) + " ")
        elif tag == "li":
            self.out.append("\n- ")
        elif tag == "tr":
            self.out.append("\n")
        elif tag in ("td", "th"):
            self.out.append(" | ")
        elif tag in self._block:
            self.out.append("\n\n")

    def handle_endtag(self, tag: str) -> None:
        if tag in self._skip:
            self.hidden = max(0, self.hidden - 1)
        elif tag in self._block or re.fullmatch(r"h[1-6]", tag):
            self.out.append("\n\n")

    def handle_data(self, data: str) -> None:
        if not self.hidden:
            self.out.append(re.sub(r"\s+", " ", data))


def _html(path: Path) -> Iterator[Section]:
    page = _Page()
    page.feed(_text(path))
    page.close()
    lines = (re.sub(r"[ \t]+", " ", line).strip().removeprefix("| ") for line in "".join(page.out).splitlines())
    yield from by_heading("\n".join(lines))


def _json(path: Path) -> Iterator[Section]:
    text = _text(path)
    try:
        value = json.loads(text)
    except ValueError as error:
        raise Unreadable(f"it is not valid JSON ({error})") from None
    if isinstance(value, list) and value and all(isinstance(v, dict) for v in value):
        yield from _records(value)
    else:
        yield Section(json.dumps(value, ensure_ascii=False, indent=1))


def _jsonl(path: Path) -> Iterator[Section]:
    try:
        rows = [json.loads(line) for line in _text(path).splitlines() if line.strip()]
    except ValueError as error:
        raise Unreadable(f"a line is not valid JSON ({error})") from None
    yield from _records([r if isinstance(r, dict) else {"value": r} for r in rows])


def _records(rows: list[dict[str, Any]]) -> Iterator[Section]:
    for i, row in enumerate(rows, 1):
        yield Section("\n".join(f"{k}: {v if isinstance(v, str) else json.dumps(v, ensure_ascii=False)}"
                                for k, v in row.items()), f"item {i}")  # fmt: skip


def _csv(path: Path) -> Iterator[Section]:
    text = _text(path)
    try:
        dialect: Any = csv.Sniffer().sniff(text[:20_000], ",;\t|")
    except csv.Error:
        dialect = csv.excel_tab if path.suffix.lower() == ".tsv" else csv.excel
    csv.field_size_limit(10_000_000)
    try:
        yield from table(enumerate(csv.reader(io.StringIO(text, newline=""), dialect), 1))
    except csv.Error as error:
        raise Unreadable(f"it is not a valid table ({error})") from None


def table(rows: Iterable[tuple[int, list[str]]], name: str = "") -> Iterator[Section]:
    """Rows of a table, a few in each section. The first row has the column names."""
    head, lines, start, last = "", list[str](), 0, 0

    def done() -> Section:
        place = f"row {start}" if start == last else f"rows {start}-{last}"
        return Section("\n".join(lines), f"{name}, {place}" if name else place, head)

    for number, cells in rows:
        if not any(c.strip() for c in cells):
            continue
        line = " | ".join(" ".join(c.split()) for c in cells)
        if not head:
            head = line
            continue
        if lines and (len(lines) >= 20 or sum(map(len, lines)) + len(line) > 800):
            yield done()
            lines = []
        start = number if not lines else start
        lines.append(line)
        last = number
    if lines:
        yield done()
    elif head:
        lines, head, start, last = [head], "", 1, 1
        yield done()


def pdf_texts(path: Path | IO[bytes]) -> list[str]:
    """The text of every page. Empty for pages that are only pictures."""
    try:
        from pypdf import PdfReader
        from pypdf.errors import PyPdfError
    except ImportError:
        raise Unreadable("PDF files need one more package: pip install pypdf") from None
    try:
        return [page.extract_text() or "" for page in PdfReader(path).pages]
    except (PyPdfError, ValueError, KeyError, TypeError, AttributeError, RecursionError) as error:
        raise Unreadable(f"the PDF is damaged or protected ({error})") from None


def _pdf(path: Path) -> Iterator[Section]:
    texts = pdf_texts(path)
    if not any(t.strip() for t in texts):
        raise Unreadable('the PDF has only pictures. A model can read them: read_images="gemini-3.5-flash-lite"')
    pictured = set[int]()
    if find_spec("pypdfium2"):
        with contextlib.suppress(SurefootError):
            pictured = set(pictured_pages(path.read_bytes(), large=True))
    for i, text in enumerate(texts, 1):
        yield Section(text, f"page {i}", pictures=[Figure(f"page {i}")] if i in pictured else [])


# -- Word, PowerPoint and Excel --------------------------------------------


def _unzip(path: Path) -> zipfile.ZipFile:
    try:
        made = zipfile.ZipFile(path)
    except (zipfile.BadZipFile, OSError):
        raise Unreadable("the file is damaged, protected with a password, or not what its name says") from None
    if sum(i.file_size for i in made.infolist()) > _LARGEST:
        made.close()
        raise Unreadable(f"it is larger than {_LARGEST // 1_000_000} MB when unpacked")
    return made


def _xml(archive: zipfile.ZipFile, name: str) -> ET.Element:
    """Parse a part and take the namespaces off, because there are two sets of them."""
    try:
        root = ET.fromstring(archive.read(name))  # noqa: S314  expat has limits against entity bombs since 2.4
    except (KeyError, ET.ParseError, zipfile.BadZipFile) as error:
        raise Unreadable(f"the file is damaged ({error})") from None
    for item in root.iter():
        if isinstance(item.tag, str):
            item.tag = item.tag.rpartition("}")[2]
        item.attrib = {k.rpartition("}")[2]: v for k, v in item.attrib.items()}
    return root


def _words(item: ET.Element, draw: Callable[[ET.Element], str] | None = None) -> str:
    """The text of a paragraph. ``draw`` reads the drawings in it."""
    out = []

    def walk(part: ET.Element) -> None:
        if draw and part.tag in ("drawing", "pict", "object", "AlternateContent"):
            out.append(f"\n{made}\n" if (made := draw(part)) else "")
        elif part.tag == "t":
            out.append(part.text or "")
        elif part.tag in ("tab", "br", "cr"):
            out.append("\t" if part.tag == "tab" else "\n")
        elif part.tag != "Fallback":
            for child in part:
                walk(child)

    walk(item)
    return "".join(out)


def _shown(sections: Iterable[Section], drawings: Drawings) -> Iterator[Section]:
    """The sections with the pictures that their text names."""
    for section in sections:
        names = re.findall(r"\[(picture \d+)[]:]", section.text)
        section.pictures = [drawings.figures[n] for n in dict.fromkeys(names) if n in drawings.figures]
        yield section


def _docx(path: Path) -> Iterator[Section]:
    with _unzip(path) as archive:
        main = "word/document.xml"
        body, drawings = _xml(archive, main).find("body"), Drawings(archive, _xml)
        levels: dict[str, int] = {}
        if "word/styles.xml" in archive.namelist():
            for style in _xml(archive, "word/styles.xml").iter("style"):  # the ids are translated, the names are not
                name = style.find("name")
                found = re.fullmatch(r"heading (\d)", (name.get("val") or "").lower()) if name is not None else None
                if found:
                    levels[style.get("styleId") or ""] = int(found[1])
        lines: list[str] = []

        together: dict[int, list[ET.Element]] = {}  # shapes and arrows that stand alone, but belong to one paragraph

        def draw(item: ET.Element) -> str:
            top = ET.Element("top")
            top.extend(together.get(id(item), [item]))
            return drawings.read(main, top)

        def walk(items: Iterable[ET.Element]) -> None:
            for item in items:
                if item.tag == "p":
                    style = item.find("pPr/pStyle")
                    level = levels.get(style.get("val") or "", 0) if style is not None else 0
                    alone = [
                        d for d in item.iter("AlternateContent") if d.find("Choice/drawing/anchor//wsp") is not None
                    ]
                    if (
                        len(
                            {tuple(p.get("relativeFrom") for p in d.iterfind("Choice/drawing/anchor/*")) for d in alone}
                        )
                        == 1
                    ):
                        together.update({id(d): [] for d in alone})
                        together[id(alone[0])] = alone
                    text = _words(item, draw)
                    if level and text.strip() and "\n[" not in text:
                        text = "#" * min(level, 6) + " " + " ".join(text.split())
                    lines.extend([text, ""])
                elif item.tag == "tbl":
                    for row in item.iter("tr"):
                        lines.append(" | ".join(" ".join(_words(c, draw).split()) for c in row.findall("tc")))
                    lines.append("")
                elif item.tag in ("sdt", "sdtContent"):  # content controls, as in forms
                    walk(item)

        walk(body if body is not None else ())
        yield from _shown(by_heading("\n".join(lines)), drawings)


def _targets(archive: zipfile.ZipFile, part: str) -> dict[str, str]:
    """Id to file name for everything that a part refers to."""
    folder, _, name = part.rpartition("/")
    found = _xml(archive, f"{folder}/_rels/{name}.rels")
    return {r.get("Id") or "": posixpath.normpath(posixpath.join(folder, r.get("Target") or "")).lstrip("/")
            if not (r.get("Target") or "").startswith("/") else (r.get("Target") or "").lstrip("/")
            for r in found.iter("Relationship")}  # fmt: skip


def _pptx(path: Path) -> Iterator[Section]:
    with _unzip(path) as archive:
        files = _targets(archive, "ppt/presentation.xml")
        drawings = Drawings(archive, _xml)
        order = [s.get("id") or "" for s in _xml(archive, "ppt/presentation.xml").iter("sldId")]
        for number, key in enumerate(order, 1):
            part = files.get(key, "")
            text = drawings.read(part, _xml(archive, part))
            yield from _shown([Section(text, f"slide {number}")], drawings)


def _xlsx(path: Path) -> Iterator[Section]:
    with _unzip(path) as archive:
        names = set(archive.namelist())
        shared: list[str] = []
        if "xl/sharedStrings.xml" in names:
            shared = [_words(item) for item in _xml(archive, "xl/sharedStrings.xml").iter("si")]
        book = _xml(archive, "xl/workbook.xml")
        dates = _date_styles(_xml(archive, "xl/styles.xml")) if "xl/styles.xml" in names else set[int]()
        setup = book.find("workbookPr")
        late = setup is not None and setup.get("date1904") in ("1", "true")
        files, drawings = _targets(archive, "xl/workbook.xml"), Drawings(archive, _xml)
        for sheet in book.iter("sheet"):
            file = files.get(sheet.get("id") or "", "")
            if "worksheets/" in file:
                name, root = sheet.get("name") or "", _xml(archive, file)
                yield from table(_rows(root, shared, dates, late), name)
                for drawing in root.findall("drawing"):
                    if part := drawings.target(file, drawing.get("id") or ""):
                        text = drawings.read(part, _xml(archive, part))
                        yield from _shown([Section(text, f"{name}, drawings")], drawings)


def _date_styles(styles: ET.Element) -> set[int]:
    """Which cell styles show a number as a date."""
    own = {f.get("numFmtId"): re.sub(r'"[^"]*"|\[[^\]]*\]|\\.', "", f.get("formatCode") or "")
           for f in styles.iter("numFmt")}  # fmt: skip
    cells = styles.find("cellXfs")
    made = set()
    for i, style in enumerate(cells if cells is not None else ()):
        kind = style.get("numFmtId") or "0"
        if 14 <= int(kind) <= 22 or re.search(r"[dy]", own.get(kind, ""), re.I):
            made.add(i)
    return made


def _rows(sheet: ET.Element, shared: list[str], dates: set[int], late: bool) -> Iterator[tuple[int, list[str]]]:
    for count, row in enumerate(sheet.iter("row"), 1):
        cells: list[str] = []
        for cell in row.findall("c"):
            letters = re.match(r"[A-Z]+", cell.get("r") or "")
            if letters:  # empty cells are left out of the file, but the columns have to stay in line
                column = 0
                for letter in letters[0]:
                    column = column * 26 + ord(letter) - 64
                cells += [""] * (min(column, 16_384) - 1 - len(cells))
            cells.append(_cell(cell, shared, dates, late))
        yield int(row.get("r") or count), cells


def _cell(cell: ET.Element, shared: list[str], dates: set[int], late: bool) -> str:
    kind, value = cell.get("t"), cell.findtext("v") or ""
    if kind == "inlineStr":
        return _words(cell)
    if kind == "s":
        return shared[int(value)] if value.isdigit() and int(value) < len(shared) else ""
    if kind == "b":
        return "TRUE" if value == "1" else "FALSE"
    if kind in (None, "n") and value:
        number = float(value)
        if int(cell.get("s") or 0) in dates and 0 < number < 2_958_466:
            moment = dt.datetime(1904, 1, 1) if late else dt.datetime(1899, 12, 30)
            moment += dt.timedelta(seconds=round(number * 86_400))
            return str(moment if number % 1 else moment.date())
        return f"{number:.15g}"  # 0.1 is stored as 0.10000000000000001
    return value


READERS: dict[str, Reader] = {
    ".md": _markdown, ".markdown": _markdown, ".txt": _plain, ".rst": _plain, ".yaml": _plain, ".yml": _plain,
    ".html": _html, ".htm": _html, ".csv": _csv, ".tsv": _csv, ".json": _json, ".jsonl": _jsonl,
    ".pdf": _pdf, ".docx": _docx, ".pptx": _pptx, ".xlsx": _xlsx,
}  # fmt: skip


def read(path: Path, readers: Mapping[str, Reader]) -> list[Section]:
    """The sections of a file."""
    found = read_own(readers[path.suffix.lower()], path)
    if isinstance(found, File):
        raise Unreadable("its reader returned a file")
    return found


def read_own(reader: Reader, path: Path) -> list[Section] | File:
    """What a reader makes of a file. An async one gets a loop of its own, because this runs in a thread."""
    try:
        made = reader(path)
        if inspect.isawaitable(made):
            made = asyncio.run(_wait(made))
        if isinstance(made, File):
            return made
        if isinstance(made, bytes):
            return File(made, f"{path.stem}{'.pdf' if made[:5] == b'%PDF-' else ''}")
        found = [Section(made)] if isinstance(made, str) else _sections(made)
    except (OSError, ET.ParseError, RecursionError) as error:
        raise Unreadable(str(error)) from None
    except Unreadable:
        raise
    except SurefootError as error:
        raise Unreadable(str(error)) from None
    except Exception as error:  # one strange file must not keep the others out
        raise Unreadable(f"it could not be read ({type(error).__name__}: {error})") from error
    found = [s for s in found if s.text.strip()]
    if not found:
        raise Unreadable("it is empty")
    return found


async def _wait(work: Awaitable[Any]) -> Any:
    return await work


def _sections(made: Iterable[Any]) -> list[Section]:
    """Texts and pictures in a list become one text, with the pictures at their place."""
    items, lines, pictures = list(made), list[str](), list[Figure]()
    if all(isinstance(i, Section) for i in items):
        return items
    for item in items:
        if isinstance(item, File):
            pictures.append(Figure(f"picture {len(pictures) + 1}", item.data, Path(item.name).suffix.lower()))
            lines.append(f"[{pictures[-1].name}]")
        elif isinstance(item, str):
            lines.append(item)
        else:
            raise SurefootError(f"A reader must return texts and files, not {type(item).__name__}.")
    return [Section("\n".join(lines), pictures=pictures)]


# -- passages --------------------------------------------------------------


def cut(section: Section, size: int) -> Iterator[Section]:
    """Passages of at most ``size`` characters that end between paragraphs, or between sentences.

    A short last paragraph or sentence is repeated in the next passage, so that nothing loses its beginning.
    """
    text = "\n".join(line.rstrip() for line in section.text.replace("\x00", "").splitlines())
    room = max(size - len(section.head) - 1, size // 2) if section.head else size
    parts: list[str] = []
    for block in re.split(r"\n\s*\n", text):
        block = block.strip("\n")
        if not block.strip():
            continue
        parts += [block] if len(block) <= room else _split(block, room)
    kept: list[str] = []
    for part in parts:
        if kept and sum(len(k) + 2 for k in kept) + len(part) > room:
            yield _passage(section, kept)
            tail = kept[-1]
            kept = [tail] if len(kept) > 1 and len(tail) <= room // 5 and len(tail) + len(part) + 2 <= room else []
        kept.append(part)
    if kept:
        yield _passage(section, kept)


def _passage(section: Section, parts: list[str]) -> Section:
    text = "\n\n".join(parts).strip()
    return Section(f"{section.head}\n{text}" if section.head else text, section.place)


def _split(block: str, room: int) -> list[str]:
    """Lines or sentences, put together again as far as they fit."""
    made, now = [], ""
    for piece in re.findall(r"[^\n.!?。！？]*(?:[.!?。！？]+(?=\s|$)|[.!?。！？]|\n|$)\s*", block):
        while len(piece) > room:  # no sentence at all, so cut at a space if there is one
            at = piece.rfind(" ", room // 2, room) + 1 or room
            made += [now, piece[:at]] if now else [piece[:at]]
            now, piece = "", piece[at:]
        if len(now) + len(piece) > room:
            made.append(now)
            now = ""
        now += piece
    made.append(now)
    return [m.strip() for m in made if m.strip()]
