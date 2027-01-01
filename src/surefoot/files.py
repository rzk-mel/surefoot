"""Pictures and documents that go into a conversation or come out of a tool."""

from __future__ import annotations

import base64
import ctypes
import hashlib
import io
import re
import tempfile
import warnings
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
from typing import TYPE_CHECKING, Any, TypeVar

from .drawings import MOST, Figure
from .errors import BadFile, SurefootError

if TYPE_CHECKING:
    from .documents import Reader

IMAGES = {"image/png": ".png", "image/jpeg": ".jpg", "image/gif": ".gif", "image/webp": ".webp"}
PDF = "application/pdf"
PICTURES = (".png", ".jpg", ".jpeg", ".webp", ".gif", ".heic", ".bmp", ".tif", ".tiff", ".emf", ".wmf", ".svg")
_DRAWINGS = {".emf": "image/x-emf", ".wmf": "image/x-wmf", ".svg": "image/svg+xml"}
T = TypeVar("T")
SOUNDS = {".ogg": "audio/ogg", ".oga": "audio/ogg", ".opus": "audio/ogg", ".mp3": "audio/mpeg", ".wav": "audio/wav",
          ".m4a": "audio/mp4", ".aac": "audio/aac", ".flac": "audio/flac", ".webm": "audio/webm"}  # fmt: skip
SPOKEN = "[spoken] "  # before the text of a voice message, because words can be heard wrongly
UNHEARD = "[a voice message]"  # in its place until somebody has listened
_LARGEST = 50_000_000  # bytes of one file
_SIDE, _HEAVY = 2000, 3_500_000  # pixels and bytes; models make larger pictures smaller anyway, or refuse them


def sniff(data: bytes) -> str:
    """The kind of a file from its first bytes. A name can be wrong."""
    if data.startswith(b"\x89PNG\r\n\x1a\n"):
        return "image/png"
    if data.startswith(b"\xff\xd8\xff"):
        return "image/jpeg"
    if data.startswith((b"GIF87a", b"GIF89a")):
        return "image/gif"
    if data[:4] == b"RIFF" and data[8:12] == b"WEBP":
        return "image/webp"
    if data[:1024].lstrip().startswith(b"%PDF-"):
        return PDF
    if data[:4] == b"OggS":
        return "audio/ogg"
    if data[:4] == b"RIFF" and data[8:12] == b"WAVE":
        return "audio/wav"
    if data[:3] == b"ID3" or data[:2] in (b"\xff\xfb", b"\xff\xfa", b"\xff\xf3", b"\xff\xf2"):
        return "audio/mpeg"
    if data[:2] in (b"\xff\xf1", b"\xff\xf9"):
        return "audio/aac"
    if data[:4] == b"fLaC":
        return "audio/flac"
    if data[4:8] == b"ftyp" and data[8:12] in (b"M4A ", b"M4B "):
        return "audio/mp4"
    if data[4:8] == b"ftyp" and data[8:12] in (b"heic", b"heix", b"mif1", b"msf1", b"heim", b"heis"):
        return "image/heic"
    if data[:4] == b"\1\0\0\0" and data[40:44] == b" EMF":
        return "image/x-emf"
    if data[:4] == b"\xd7\xcd\xc6\x9a":
        return "image/x-wmf"
    return ""


@dataclass(slots=True)
class File:
    """The content of a file. A tool may return one, or a list with texts and files."""

    data: bytes = field(repr=False)
    name: str = ""
    type: str = ""
    path: Path | None = field(default=None, repr=False, compare=False)  # where it lies, if surefoot has opened it
    spoken: bool = field(default=False, compare=False)  # a voice message, so that its words are the question

    def __post_init__(self) -> None:
        ending = Path(self.name).suffix.lower()
        self.type = sniff(self.data) or self.type.partition(";")[0] or _DRAWINGS.get(ending, "")
        if not self.type and (self.data[:4] == b"\x1aE\xdf\xa3" or self.data[4:8] == b"ftyp"):
            self.type = SOUNDS.get(ending, "")  # the same form can also have a film in it
        self.name = self.name or f"file{IMAGES.get(self.type, '.pdf' if self.type == PDF else '')}"

    @property
    def is_image(self) -> bool:
        return self.type in IMAGES

    @property
    def is_sound(self) -> bool:
        return self.type.startswith("audio/")

    @property
    def key(self) -> str:
        """The name under which the record keeps it."""
        ending = IMAGES.get(self.type) or (".pdf" if self.type == PDF else ".bin")
        return hashlib.sha256(self.data).hexdigest()[:32] + ending

    def save(self, path: str | Path) -> Path:
        """Write it to a file, or into a folder under its own name."""
        path = Path(path)
        path = path / Path(self.name).name if path.is_dir() else path
        path.write_bytes(self.data)
        return path


@dataclass(slots=True)
class Handed:
    """What a tool gives back: a text for the model, and files. ``look`` shows them to the model, too."""

    text: str
    files: list[File]
    look: bool = True


def open_file(given: Any) -> File:
    """A path, bytes or a File."""
    if isinstance(given, File):
        return given
    if isinstance(given, bytes | bytearray):
        return File(bytes(given))
    if isinstance(given, str) and given.startswith(("http://", "https://")):
        raise SurefootError("files= takes files, not addresses. Download it first and pass the path or the bytes.")
    if not isinstance(given, str | Path):
        raise SurefootError(f"files= takes paths, bytes or File objects, not {type(given).__name__}.")
    path = Path(given)
    try:
        if path.stat().st_size > _LARGEST:
            raise SurefootError(f"{path} is larger than {_LARGEST // 1_000_000} MB.")
        return File(path.read_bytes(), path.name, path=path)
    except OSError as error:
        raise SurefootError(f"{path} cannot be read: {error}") from None


@dataclass(slots=True)
class Part:
    """One thing that was given with a question: a picture or PDF, or the text of a document with its pictures."""

    name: str
    file: File | None = None
    text: str = ""
    pictures: dict[str, File] = field(default_factory=dict)  # by the name in the text


def attach(text: str, given: Any, readers: Mapping[str, Reader] | None = None) -> dict[str, Any]:
    """A user message. Pictures and PDFs stay files, everything else becomes text."""
    return compose(text, open_parts(given, readers))


def open_parts(given: Any, readers: Mapping[str, Reader] | None = None, raw: bool = False) -> list[Part]:
    """Read files. ``readers`` are your own ones, by ending. With ``raw``, pictures stay as they are."""
    if isinstance(given, str | bytes | Path | File):
        given = [given]
    return [_part(open_file(item), readers or {}, raw) for item in given or ()]


def _part(file: File, own: Mapping[str, Reader], raw: bool) -> Part:
    from .documents import READERS, Unreadable, read, read_own

    ending = Path(file.name).suffix.lower()
    try:
        if ending in own:
            made = on_disk(file, lambda path: read_own(own[ending], path))
            if isinstance(made, File):
                return _part(made, {}, raw)
            sections = made
        elif file.is_sound:
            return Part(file.name, file)
        elif file.type == PDF or file.is_image:
            return Part(file.name, file if raw or file.type == PDF else smaller(file))
        elif file.type.startswith("image/") or ending in PICTURES:
            ready = file if raw else usable(file)
            if isinstance(ready, str):
                raise BadFile(f"{file.name}: {ready}.")
            return Part(file.name, ready)
        elif ending in READERS:
            sections = on_disk(file, lambda path: read(path, READERS))
        else:
            raise BadFile(f"{file.name}: this kind of file is not supported. readers= can teach it.")
    except Unreadable as error:
        raise BadFile(f"{file.name}: {error}") from None
    inside = "\n\n".join("\n".join(p for p in (s.place, s.head, s.text) if p) for s in sections)
    figures = {f.name: f for s in sections for f in s.pictures}
    return Part(file.name, None, inside, {n: from_document(f, file.name) for n, f in figures.items()})


def from_document(figure: Figure, document: str) -> File:
    """A picture of a document as a file of its own."""
    ending = IMAGES.get(sniff(figure.data)) or figure.ending
    return File(figure.data, f"{Path(document).stem} {figure.name}{ending}")


def on_disk(file: File, use: Callable[[Path], T]) -> T:
    """Readers take a path, so a file that is only in memory gets one for a moment."""
    if file.path:
        return use(file.path)
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / Path(file.name).name
        path.write_bytes(file.data)
        return use(path)


def compose(text: str, parts: Iterable[Part]) -> dict[str, Any]:
    """The message with these parts."""
    message: dict[str, Any] = {"role": "user", "text": text}
    files: list[dict[str, Any]] = []
    texts = []
    for part in parts:
        if part.file and part.file.is_sound:  # no model gets this. ears.py listens when the agent answers again
            message.setdefault("unheard", []).append(pack(part.file))
            text = f"{text}\n\n{UNHEARD}".strip()
            continue
        if part.file:
            files.append(pack(part.file))
            continue
        shown, inside = _figures(part.pictures, part.text, part.name)
        files += shown
        texts.append(f'<file name="{part.name}">\n{inside}\n</file>')
    if files:
        message["files"] = files
    message["text"] = "\n\n".join([*texts, text])
    return message


def _figures(figures: Mapping[str, File], text: str, document: str) -> tuple[list[dict[str, Any]], str]:
    """The pictures of a document for a message, and its text, which says why some of them are missing."""
    made: list[dict[str, Any]] = []
    for name, figure in figures.items():
        ready = usable(figure) if len(made) < MOST else f"it is not shown, because a file may bring {MOST}"
        if isinstance(ready, str):
            text = re.sub(rf"\[{name}(?=[]:])", lambda m, why=ready: f"{m[0]} ({why})", text)  # type: ignore[misc]
            warnings.warn(f"{document}, {name}: {ready}.", stacklevel=4)
            continue
        ready.name = f"{Path(document).stem} {name}{IMAGES.get(ready.type, '')}"
        # Models that see nothing still get the text, so "part" says that the message is of use without the picture.
        made.append({**pack(ready), "label": f"{name} of {document}", "part": True})
    return made, text


def usable(file: File) -> File | str:
    """A picture in a form that models take, or why there is none."""
    data, kind = file.data, sniff(file.data)
    try:
        if kind in IMAGES:
            return smaller(File(data, file.name))
        if kind == "image/heic":
            return _from_heic(file)
        if data[:2] == b"BM" or data[:4] in (b"II*\0", b"MM\0*"):
            return _jpeg(_pillow("A BMP or TIFF picture").open(io.BytesIO(data)), Path(file.name).stem + ".jpg")
    except (SurefootError, OSError, ValueError) as error:
        return f"it cannot be read: {error}"
    return (
        "it is in a form that models cannot read, such as EMF; a PDF of the document would show it, "
        "or read_images= with your own function"
    )


def pack(file: File) -> dict[str, str]:
    """The form in a message. It can be saved as JSON."""
    return {"name": file.name, "type": file.type, "data": base64.b64encode(file.data).decode()}


def unpack(packed: dict[str, str]) -> File:
    return File(base64.b64decode(packed["data"]), packed["name"], packed["type"])


def light(message: dict[str, Any]) -> dict[str, Any]:
    """A message for the record: files are only named, and kept next to it."""
    if not message.get("files"):
        return message
    files = [{"name": f["name"], "type": f["type"], "key": unpack(f).key} for f in message["files"]]
    return message | {"files": files}


def handed(value: Any) -> Handed | None:
    """Files in what a tool returned, or None if there are none."""
    from .schema import to_text

    if isinstance(value, Handed):
        return value
    if isinstance(value, File):
        value = [value]
    if not isinstance(value, list | tuple) or not any(isinstance(v, File) for v in value):
        return None
    files = [v for v in value if isinstance(v, File)]
    texts = [to_text(v) for v in value if not isinstance(v, File)]
    texts += [f"[file {f.name}]" for f in files]
    return Handed("\n".join(texts), files)


# -- pictures --------------------------------------------------------------


def _pillow(why: str) -> Any:
    try:
        from PIL import Image
    except ImportError:
        raise SurefootError(f"{why} needs one more package: pip install pillow") from None
    return Image


def _from_heic(file: File) -> File:
    try:
        import pillow_heif
    except ImportError:
        raise SurefootError(
            f"{file.name} is a HEIC picture, as iPhones make them. Models do not read those. "
            "Save it as JPEG, or run: pip install pillow-heif"
        ) from None
    pillow_heif.register_heif_opener()
    return _jpeg(_pillow("HEIC").open(io.BytesIO(file.data)), Path(file.name).stem + ".jpg")


def _jpeg(picture: Any, name: str) -> File:
    from PIL import ImageOps

    picture = ImageOps.exif_transpose(picture)
    picture.thumbnail((_SIDE, _SIDE))
    if picture.mode not in ("RGB", "L"):  # transparent parts become white
        picture = picture.convert("RGBA")
        ground = _pillow("").new("RGBA", picture.size, "white")
        ground.alpha_composite(picture)
        picture = ground.convert("RGB")
    out = io.BytesIO()
    picture.save(out, "JPEG", quality=88)
    return File(out.getvalue(), name)


def smaller(file: File) -> File:
    """Large pictures cost more and are refused by some models. Without Pillow they stay as they are."""
    if not file.is_image or file.type == "image/gif":
        return file
    try:
        from PIL import Image
    except ImportError:
        return file
    try:
        with Image.open(io.BytesIO(file.data)) as picture:
            if len(file.data) <= _HEAVY and max(picture.size) <= _SIDE:
                return file
            return _jpeg(picture, Path(file.name).stem + ".jpg")
    except (OSError, ValueError, Image.DecompressionBombError) as error:
        raise BadFile(f"{file.name} is not a picture that can be read: {error}") from None


def pdf_pages(data: bytes, numbers: Iterable[int] | None = None) -> list[File]:
    """Pages of a PDF as pictures, all or those with these numbers, starting at 1."""
    try:
        import pypdfium2
    except ImportError:
        raise SurefootError("Scanned PDFs need two more packages: pip install pypdfium2 pillow") from None
    _pillow("A scanned PDF")
    try:
        document = pypdfium2.PdfDocument(data)
    except pypdfium2.PdfiumError as error:
        raise BadFile(f"the PDF is damaged or protected ({error})") from None
    try:
        made = []
        for number in numbers or range(1, len(document) + 1):
            page = document[number - 1]
            scale = min(2.0, _SIDE / max(*page.get_size(), 1))  # 144 dots per inch, enough for small print
            made.append(_jpeg(page.render(scale=scale).to_pil(), f"page {number}.jpg"))
        return made
    finally:
        document.close()


def pictured_pages(data: bytes, large: bool = False) -> list[int]:
    """The numbers of the pages with a picture on them, or without a text.

    With ``large``, a logo does not count, but a diagram that is drawn with lines does.
    """
    try:
        import pypdfium2
        from pypdfium2 import raw
    except ImportError:
        raise SurefootError("Scanned PDFs need two more packages: pip install pypdfium2 pillow") from None
    try:
        document = pypdfium2.PdfDocument(data)
    except pypdfium2.PdfiumError as error:
        raise BadFile(f"the PDF is damaged or protected ({error})") from None
    try:
        made = []
        for number in range(1, len(document) + 1):
            page = document[number - 1]
            pictures = page.get_objects(filter=[raw.FPDF_PAGEOBJ_IMAGE], max_depth=5)
            seen = _is_large(page) if large else next(iter(pictures), None) is not None
            if seen or len(page.get_textpage().get_text_bounded().strip()) < 10:
                made.append(number)
        return made
    finally:
        document.close()


def _is_large(page: Any) -> bool:
    """Whether there is a picture or a diagram on the page that is more than a logo."""
    from pypdfium2 import raw

    width, height = page.get_size()
    drawn: list[tuple[float, float, float, float]] = []
    for item in page.get_objects(filter=[raw.FPDF_PAGEOBJ_IMAGE, raw.FPDF_PAGEOBJ_PATH], max_depth=5):
        left, bottom, right, top = item.get_bounds()
        if item.type == raw.FPDF_PAGEOBJ_IMAGE:
            if (right - left) * (top - bottom) >= 0.03 * width * height:
                return True
        elif _is_drawn(item, raw):
            drawn.append((left, bottom, right, top))
    if not drawn:
        return False
    # The arrows of a flowchart can stand in one narrow line, so how far they reach counts, and not the area.
    wide = max(d[2] for d in drawn) - min(d[0] for d in drawn)
    high = max(d[3] for d in drawn) - min(d[1] for d in drawn)
    return bool(wide >= 0.12 * width or high >= 0.12 * height)


def _is_drawn(path: Any, raw: Any) -> bool:
    """Tables and frames have only level and upright lines. Heads of arrows, diamonds and curves have others."""
    before: tuple[float, float] | None = None
    for i in range(min(raw.FPDFPath_CountSegments(path), 200)):
        segment = raw.FPDFPath_GetPathSegment(path, i)
        kind = raw.FPDFPathSegment_GetType(segment)
        if kind == raw.FPDF_SEGMENT_BEZIERTO:
            return True
        x, y = ctypes.c_float(), ctypes.c_float()
        raw.FPDFPathSegment_GetPoint(segment, x, y)
        if kind == raw.FPDF_SEGMENT_LINETO and before and min(abs(x.value - before[0]), abs(y.value - before[1])) > 1:
            return True
        before = (x.value, y.value)
    return False


@lru_cache(maxsize=16)
def pdf_parts(data: str, name: str) -> tuple[str, tuple[dict[str, Any], ...]]:
    """A PDF for models that take only text and pictures: its text, and pictures of the pages where that is not all."""
    raw = base64.b64decode(data)
    try:
        from pypdf import PdfReader

        texts = [(page.extract_text() or "").strip() for page in PdfReader(io.BytesIO(raw)).pages]
    except ImportError:
        texts = []  # then all pages are shown as pictures
    except Exception as error:  # pypdf has many ways to fail
        raise BadFile(f"{name}: the PDF is damaged or protected ({error})") from None
    empty = [i for i, t in enumerate(texts, 1) if not t]
    left = ""
    try:
        numbers = sorted({*empty, *pictured_pages(raw, large=True)})
    except SurefootError:
        if empty or not texts:
            raise
        numbers, left = [], "\n[Pictures on these pages are not shown. That needs: pip install pypdfium2 pillow]"
    if len(numbers) > MOST:
        left = f"\n[Of the pages with pictures, only the first {MOST} are shown]"
    pages = [{**pack(p), "label": f"page {n} of {name}"}
             for n, p in zip(numbers, pdf_pages(raw, numbers[:MOST]) if numbers else (), strict=False)]  # fmt: skip
    written = "\n\n".join(f"page {i}\n{t}" for i, t in enumerate(texts, 1) if t)
    if not written:
        return f"[pages of {name}]{left}", tuple(pages)
    return f'<file name="{name}">\n{written}{left}\n</file>', tuple(pages)
