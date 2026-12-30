"""What Word, PowerPoint and Excel files show beside their text: pictures, shapes with arrows, SmartArt and charts.

Arrows between shapes, SmartArt and charts are data in the file, so they are read exactly and no model has to guess.
"""

from __future__ import annotations

import hashlib
import posixpath
import re
import xml.etree.ElementTree as ET
import zipfile
from collections.abc import Callable, Iterator
from dataclasses import dataclass, field

Parse = Callable[[zipfile.ZipFile, str], ET.Element]
_SMALL = 320_000  # EMU, about 9 millimeters: smaller pictures are icons and lines
_NEAR = 230_000  # EMU that an arrow may end beside a shape
MOST = 50  # pictures of one file
_FILE_NAME = re.compile(r"[^\n]{0,80}\.(?:png|jpe?g|gif|bmp|tiff?|webp|emf|wmf|svg)", re.I)


@dataclass(slots=True)
class Figure:
    """A picture of a document. Its ``name`` stands in brackets in the text, where the picture is."""

    name: str
    data: bytes = field(repr=False, default=b"")
    ending: str = ""  # of the file inside of the document, such as .png or .emf


@dataclass(slots=True)
class _Shape:
    id: str
    text: str
    box: tuple[float, float, float, float]  # left, top, right, bottom
    linked: bool = False
    title: bool = False


@dataclass(slots=True)
class _Arrow:
    ends: tuple[str, str]  # ids of shapes, if the file knows them
    points: tuple[tuple[float, float], tuple[float, float]] | None
    box: tuple[float, float, float, float]
    heads: tuple[bool, bool]
    label: str = ""


def text_of(item: ET.Element) -> str:
    """The paragraphs in a shape or table, without what is written twice for old programs."""
    lines = []

    def paragraph(part: ET.Element) -> str:
        if part.tag in ("Fallback", "pPr", "rPr"):
            return ""
        if part.tag == "t":
            return part.text or ""
        if part.tag in ("tab", "br", "cr"):
            return "\t" if part.tag == "tab" else "\n"
        return "".join(map(paragraph, part))

    def walk(part: ET.Element) -> None:
        for child in part:
            if child.tag == "p":
                lines.append(paragraph(child))
            elif child.tag != "Fallback":
                walk(child)

    walk(item)
    return "\n".join(line for line in lines if line.strip())


class Drawings:
    """Turns the drawings of one file into text, and collects its pictures."""

    def __init__(self, archive: zipfile.ZipFile, parse: Parse) -> None:
        self.archive, self.parse = archive, parse
        self.names = set(archive.namelist())
        self.figures: dict[str, Figure] = {}  # by name
        self._known: dict[str, str] = {}  # by content, because a logo can be on every slide
        self._targets: dict[str, dict[str, tuple[str, bool]]] = {}
        self._count = 0

    # -- parts of the file -------------------------------------------------

    def target(self, part: str, key: str) -> str:
        """The file inside of the document that an id means, or nothing if it is not in there."""
        if part not in self._targets:
            folder, _, name = part.rpartition("/")
            links, found = f"{folder}/_rels/{name}.rels", {}
            if links in self.names:
                for r in self.parse(self.archive, links).iter("Relationship"):
                    where = r.get("Target") or ""
                    path = where.lstrip("/") if where.startswith("/") else posixpath.normpath(f"{folder}/{where}")
                    found[r.get("Id") or ""] = (path, r.get("TargetMode") == "External")
            self._targets[part] = found
        path, outside = self._targets[part].get(key, ("", False))
        return path if path in self.names and not outside else ""

    def picture(self, part: str, key: str, about: str = "", size: tuple[float, float] | None = None) -> str:
        """The words that stand in the text for a picture."""
        if size and max(size) and min(size) < _SMALL:
            return ""
        about = "" if _FILE_NAME.fullmatch(about.strip()) else " ".join(about.split())[:200]
        after = f": {about}]" if about else "]"
        path = self.target(part, key)
        data = self.archive.read(path) if path else b""
        mark = hashlib.sha256(data).hexdigest()
        if data and mark in self._known:
            return f"[{self._known[mark]}{after}"
        self._count += 1
        name = f"picture {self._count}"
        if not data:
            return f"[{name}{f' ({about})' if about else ''}: it is only a link, so it is not in the file]"
        self._known[mark] = name
        self.figures[name] = Figure(name, data, posixpath.splitext(path)[1].lower())
        return f"[{name}{after}"

    # -- one drawing, or everything on a slide -----------------------------

    def read(self, part: str, root: ET.Element) -> str:
        """All of it as text: what is written in shapes, how arrows connect them, and the rest."""
        lines: list[str | _Shape] = []
        shapes: dict[str, _Shape] = {}
        arrows: list[_Arrow] = []
        for item, place in _items(root):
            kind = item.tag
            if kind in ("pic", "imagedata"):
                blip = next(item.iter("blip"), None)
                key = (blip.get("embed") or blip.get("link") or "") if blip is not None else item.get("id") or ""
                about = next(item.iter("cNvPr"), None)
                outer = next(root.iter("docPr"), None)
                words = next((w for a in (about, outer) if a is not None and (w := a.get("descr"))), "")
                lines.append(self.picture(part, key, words, _size(place(_box(item)))) if key else "")
            elif kind == "relIds":
                lines.append(self._smart_art(part, item))
            elif kind == "chart" and item.get("id"):
                lines.append(self._chart(self.target(part, item.get("id") or "")))
            elif (link := _link(item)) is not None:
                arrows.append(_arrow(item, link, place))
            elif kind in ("sp", "wsp"):
                about = next(item.iter("cNvPr"), None)
                box = place(_box(item)) or (0, 0, 0, 0)
                shape = _Shape(
                    (about.get("id") if about is not None else "") or f"?{len(shapes)}",
                    text_of(item),
                    box,
                    title=next(item.iter("ph"), None) is not None,
                )
                shapes[shape.id] = shape
                lines.append(shape)
            elif kind == "tbl":
                cells = [[" ".join(text_of(c).split()) for c in row.iter("tc")] for row in item.iter("tr")]
                lines.append("\n".join(map(" | ".join, cells)))
        flow = _flow(list(shapes.values()), arrows)
        said = [line if isinstance(line, str) else "" if line.linked else line.text for line in lines]
        return "\n".join(w for w in [*said, flow] if w.strip())

    def _smart_art(self, part: str, item: ET.Element) -> str:
        path = self.target(part, item.get("dm") or "")
        if not path:
            return ""
        data = self.parse(self.archive, path)
        texts = {p.get("modelId") or "": " ".join(text_of(p).split()) for p in data.iter("pt")
                 if p.get("type", "node") in ("node", "asst")}  # fmt: skip
        below: dict[str, list[tuple[int, str]]] = {}
        for c in data.iter("cxn"):
            if c.get("type", "parOf") == "parOf":
                below.setdefault(c.get("srcId") or "", []).append((int(c.get("srcOrd") or 0), c.get("destId") or ""))
        lines, seen = [], set[str]()

        def walk(key: str, depth: int) -> None:
            for number, (_, child) in enumerate(sorted(below.get(key, ())), 1):
                if child in texts and child not in seen:
                    seen.add(child)
                    lines.append(f"{'   ' * depth}{number}. {texts[child]}")
                    walk(child, depth + 1)

        for top in (p.get("modelId") or "" for p in data.iter("pt") if p.get("type") == "doc"):
            walk(top, 0)
        lines += [text for key, text in texts.items() if key not in seen and text]
        layout = self.target(part, item.get("lo") or "")
        kind = (self.parse(self.archive, layout).get("uniqueId") or "").rpartition("/")[2] if layout else ""
        return "\n".join([f"[diagram{f' ({kind})' if kind else ''}, in its order:]", *lines]) if lines else ""

    def _chart(self, path: str) -> str:
        if not path:
            return ""
        chart = self.parse(self.archive, path)
        title = next((" ".join(text_of(t).split()) for t in chart.iter("title")), "")
        kinds = [k.tag.removesuffix("Chart") for a in chart.iter("plotArea") for k in a if k.tag.endswith("Chart")]
        names, rows = [], dict[str, dict[int, str]]()
        for column, series in enumerate(chart.iter("ser")):
            names.append(" ".join(v.text or "" for t in series.findall("tx") for v in t.iter("v")) or f"{column + 1}")
            about = _points(series, "cat") or _points(series, "xVal")
            for at, value in (_points(series, "val") or _points(series, "yVal")).items():
                rows.setdefault(about.get(at, str(at + 1)), {})[column] = value
        if not rows:
            return ""
        lines = [" | ".join([about, *(r.get(i, "") for i in range(len(names)))]) for about, r in rows.items()]
        more = [f"({len(lines) - 200} more)"] if len(lines) > 200 else []
        head = f"[chart{f' ({kinds[0]})' if kinds else ''}{f': {title}' if title else ''}]"
        return "\n".join([head, " | ".join(["", *names]).strip(), *lines[:200], *more])


def _points(series: ET.Element, name: str) -> dict[int, str]:
    return {int(p.get("idx") or 0): p.findtext("v") or "" for part in series.findall(name) for p in part.iter("pt")}


# -- where things are ------------------------------------------------------

_Box = tuple[float, float, float, float]
_Place = Callable[["_Box | None"], "_Box | None"]


def _items(root: ET.Element, place: _Place = lambda box: box) -> Iterator[tuple[ET.Element, _Place]]:
    """Every drawn thing, with a function for its place: things in a group have a system of their own."""
    for item in root:
        if item.tag == "AlternateContent":
            new, old = item.find("Choice"), item.find("Fallback")
            found = list(_items(new, place)) if new is not None else []
            yield from found or (list(_items(old, place)) if old is not None else [])
        elif item.tag in ("grpSp", "wgp", "wpc"):
            yield from _items(item, _inside(item, place))
        elif item.tag in ("pic", "sp", "wsp", "cxnSp", "imagedata", "relIds", "chart", "tbl"):
            yield item, place
        else:
            yield from _items(item, _moved(item, place) if item.tag == "anchor" else place)


def _moved(anchor: ET.Element, place: _Place) -> _Place:
    """A shape that stands alone in a Word page has its place outside of itself."""
    x, y = (float(anchor.findtext(f"{name}/posOffset") or 0) for name in ("positionH", "positionV"))
    return lambda box: place((box[0] + x, box[1] + y, box[2] + x, box[3] + y)) if box else None


def _inside(group: ET.Element, place: _Place) -> _Place:
    form = group.find("grpSpPr/xfrm")
    parts = [form.find(n) if form is not None else None for n in ("off", "ext", "chOff", "chExt")]
    if any(p is None for p in parts):
        return place
    (x, y), (w, h), (cx, cy), (cw, ch) = (
        (float(p.get("x") or p.get("cx") or 0), float(p.get("y") or p.get("cy") or 0)) for p in parts if p is not None
    )
    sx, sy = w / cw if cw else 1, h / ch if ch else 1

    def there(box: _Box | None) -> _Box | None:
        if box is None:
            return None
        a, b, c, d = box
        return place((x + (a - cx) * sx, y + (b - cy) * sy, x + (c - cx) * sx, y + (d - cy) * sy))

    return there


def _box(item: ET.Element) -> _Box | None:
    form = next((f for f in item.iter("xfrm")), None)
    off, ext = (form.find("off"), form.find("ext")) if form is not None else (None, None)
    if off is None or ext is None:
        return None
    x, y = float(off.get("x") or 0), float(off.get("y") or 0)
    return x, y, x + float(ext.get("cx") or 0), y + float(ext.get("cy") or 0)


def _size(box: _Box | None) -> tuple[float, float] | None:
    return (box[2] - box[0], box[3] - box[1]) if box else None


def _link(item: ET.Element) -> ET.Element | None:
    """What makes a shape an arrow or a line."""
    if item.tag == "cxnSp":
        found = item.find("nvCxnSpPr/cNvCxnSpPr")
        return found if found is not None else item
    return item.find("cNvCnPr") if item.tag == "wsp" else None


def _arrow(item: ET.Element, link: ET.Element, place: _Place) -> _Arrow:
    ends = [link.find(n) for n in ("stCxn", "endCxn")]
    start, end = ((e.get("id") or "") if e is not None else "" for e in ends)
    line, form = item.find("spPr/ln"), item.find("spPr/xfrm")
    heads = [line.find(n) if line is not None else None for n in ("headEnd", "tailEnd")]
    at_start, at_end = (h is not None and h.get("type", "none") != "none" for h in heads)
    box, points = place(_box(item)), None
    if box and form is not None and not int(form.get("rot") or 0):
        left, top, right, bottom = box
        if form.get("flipH") in ("1", "true"):
            left, right = right, left
        if form.get("flipV") in ("1", "true"):
            top, bottom = bottom, top
        points = ((left, top), (right, bottom))
    return _Arrow((start, end), points, box or (0, 0, 0, 0), (at_start, at_end))


def _away(point: tuple[float, float], box: _Box) -> float:
    x, y = point
    return max(box[0] - x, 0, x - box[2]) + max(box[1] - y, 0, y - box[3])


# -- how arrows connect shapes ---------------------------------------------


def _flow(shapes: list[_Shape], arrows: list[_Arrow]) -> str:
    known = {s.id: s for s in shapes}
    links: list[tuple[_Arrow, _Shape, _Shape]] = []
    lost = 0
    for arrow in arrows:
        ends = []
        for i in (0, 1):
            shape = known.get(arrow.ends[i])
            if shape is None and arrow.points:  # drawn by hand, so whatever is beside its end
                near = sorted((_away(arrow.points[i], s.box), n) for n, s in enumerate(shapes) if s.box[2] > s.box[0])
                shape = shapes[near[0][1]] if near and near[0][0] <= _NEAR else None
            ends.append(shape)
        a, b = ends
        if a is not None and b is not None and a is not b:
            links.append((arrow, a, b))
        elif any(arrow.heads):  # a line without a head is mostly a decoration
            lost += 1
    if not links:
        if not lost:
            return ""
        return f"[a diagram with {lost} arrows. The file does not say what they connect, but a PDF of it would show it]"
    for _, a, b in links:
        a.linked = b.linked = True
    # A short text that nothing leads to, beside an arrow, belongs to the arrow: yes, no.
    for shape in shapes:
        if not shape.linked and not shape.title and 0 < len(shape.text) <= 40:
            beside = min(links, key=lambda k: (_gap(shape.box, k[0].box), _off_center(shape.box, k[0].box)))[0]
            if _gap(shape.box, beside.box) <= _NEAR and not beside.label:
                beside.label, shape.linked = " ".join(shape.text.split()), True
    names = _names([s for s in shapes if s.linked])
    lines = []
    for arrow, a, b in links:
        first, second = names.get(a.id, a.text), names.get(b.id, b.text)
        if arrow.heads == (True, False):
            first, second = second, first
        sign = {(True, True): "<->", (False, False): "--"}.get(arrow.heads, "->")
        lines.append(f"{first} {sign}{f' [{arrow.label}]' if arrow.label else ''} {second}")
    if lost:
        lines.append(f"({lost} more arrows do not end at a shape)")
    return "\n".join(["[diagram, one line for each arrow:]", *lines])


def _gap(a: _Box, b: _Box) -> float:
    return max(a[0] - b[2], b[0] - a[2], 0) + max(a[1] - b[3], b[1] - a[3], 0)


def _off_center(a: _Box, b: _Box) -> float:
    return abs(a[0] + a[2] - b[0] - b[2]) + abs(a[1] + a[3] - b[1] - b[3])


def _names(shapes: list[_Shape]) -> dict[str, str]:
    """The text of each shape. Two with the same text get a number."""
    made, used = dict[str, str](), dict[str, int]()
    for shape in shapes:
        text = " ".join(shape.text.split()) or "(shape without text)"
        used[text] = used.get(text, 0) + 1
        made[shape.id] = f"{text} (no. {used[text]})" if used[text] > 1 else text
    return made
