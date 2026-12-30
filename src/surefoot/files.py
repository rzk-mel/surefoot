"""Pictures and documents that go into a conversation or come out of a tool."""

from __future__ import annotations

import base64
import hashlib
import io
from collections.abc import Iterable
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
from typing import Any

from .errors import SurefootError

IMAGES = {"image/png": ".png", "image/jpeg": ".jpg", "image/gif": ".gif", "image/webp": ".webp"}
PDF = "application/pdf"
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
    if data[4:8] == b"ftyp" and data[8:12] in (b"heic", b"heix", b"mif1", b"msf1", b"heim", b"heis"):
        return "image/heic"
    return ""


@dataclass(slots=True)
class File:
    """The content of a file. A tool may return one, or a list with texts and files."""

    data: bytes = field(repr=False)
    name: str = ""
    type: str = ""

    def __post_init__(self) -> None:
        self.type = sniff(self.data) or self.type
        self.name = self.name or f"file{IMAGES.get(self.type, '.pdf' if self.type == PDF else '')}"

    @property
    def is_image(self) -> bool:
        return self.type in IMAGES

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
        return File(path.read_bytes(), path.name)
    except OSError as error:
        raise SurefootError(f"{path} cannot be read: {error}") from None


def attach(text: str, given: Iterable[Any] | None) -> dict[str, Any]:
    """A user message. Pictures and PDFs stay files, everything else becomes text."""
    from .documents import READERS, Unreadable, read

    message: dict[str, Any] = {"role": "user", "text": text}
    if isinstance(given, str | bytes | Path | File):
        given = [given]
    files, texts = [], []
    for item in given or ():
        file = open_file(item)
        if file.is_image or file.type == PDF:
            files.append(pack(smaller(file)))
        elif file.type == "image/heic":
            files.append(pack(_from_heic(file)))
        else:
            ending = Path(file.name).suffix.lower()
            if ending not in READERS:
                raise SurefootError(f"{file.name}: this kind of file is not supported.")
            try:
                parts = read(_on_disk(item, file), READERS)
            except Unreadable as error:
                raise SurefootError(f"{file.name}: {error}") from None
            inside = "\n\n".join("\n".join(p for p in (s.place, s.head, s.text) if p) for s in parts)
            texts.append(f'<file name="{file.name}">\n{inside}\n</file>')
    if files:
        message["files"] = files
    message["text"] = "\n\n".join([*texts, text])
    return message


def _on_disk(given: Any, file: File) -> Path:
    if isinstance(given, str | Path):
        return Path(given)
    raise SurefootError(f"{file.name}: pass the path of this file. Only pictures and PDFs can be bytes.")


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
        raise SurefootError(f"{file.name} is not a picture that can be read: {error}") from None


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
        raise SurefootError(f"the PDF is damaged or protected ({error})") from None
    try:
        made = []
        for number in numbers or range(1, len(document) + 1):
            page = document[number - 1]
            scale = min(2.0, _SIDE / max(*page.get_size(), 1))  # 144 dots per inch, enough for small print
            made.append(_jpeg(page.render(scale=scale).to_pil(), f"page {number}.jpg"))
        return made
    finally:
        document.close()


def pictured_pages(data: bytes) -> list[int]:
    """The numbers of the pages with a picture on them, or without a text."""
    try:
        import pypdfium2
        from pypdfium2 import raw
    except ImportError:
        raise SurefootError("Scanned PDFs need two more packages: pip install pypdfium2 pillow") from None
    try:
        document = pypdfium2.PdfDocument(data)
    except pypdfium2.PdfiumError as error:
        raise SurefootError(f"the PDF is damaged or protected ({error})") from None
    try:
        made = []
        for number in range(1, len(document) + 1):
            page = document[number - 1]
            pictures = page.get_objects(filter=[raw.FPDF_PAGEOBJ_IMAGE], max_depth=5)
            if next(iter(pictures), None) or len(page.get_textpage().get_text_bounded().strip()) < 10:
                made.append(number)
        return made
    finally:
        document.close()


@lru_cache(maxsize=16)
def pdf_parts(data: str, name: str) -> tuple[str, tuple[dict[str, str], ...]]:
    """A PDF for models that take only text and pictures: its text, and pictures of the pages without text."""
    raw = base64.b64decode(data)
    try:
        from pypdf import PdfReader

        texts = [(page.extract_text() or "").strip() for page in PdfReader(io.BytesIO(raw)).pages]
    except ImportError:
        texts = []  # then all pages are shown as pictures
    except Exception as error:  # pypdf has many ways to fail
        raise SurefootError(f"{name}: the PDF is damaged or protected ({error})") from None
    empty = [i for i, t in enumerate(texts, 1) if not t]
    pages = pdf_pages(raw, empty or None) if empty or not texts else []
    written = "\n\n".join(f"page {i}\n{t}" for i, t in enumerate(texts, 1) if t)
    return (f'<file name="{name}">\n{written}\n</file>' if written else f"[pages of {name}]"), tuple(map(pack, pages))
