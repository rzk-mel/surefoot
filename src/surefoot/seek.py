"""Look for a person in pictures, PDFs and other files that were kept for the runs of others."""

from __future__ import annotations

import io
import json
import re
import sqlite3
import tempfile
import unicodedata
from collections.abc import Iterable, Iterator
from contextlib import closing
from dataclasses import dataclass, field
from importlib.util import find_spec
from pathlib import Path
from typing import Any

from .database import files_of, rows_of
from .documents import READERS, Unreadable, pdf_texts, read
from .errors import SurefootError
from .files import IMAGES, PDF, File, pdf_pages, pictured_pages, sniff, usable

_KEY = re.compile(r"[0-9a-f]{32}\.[a-z]{3}")
# What a reader of pictures takes for something else.
_ALIKE = {c: f"[{re.escape(group)}]" for group in ("il1|!", "o0", "s5$", "b8", "z2", "g9") for c in group}


@dataclass(slots=True)
class KeptFile:
    """A copy of a picture or document in .surefoot."""

    path: Any  # or the same in Postgres
    names: list[str] = field(default_factory=list)
    why: str = ""  # it could not be read

    def __str__(self) -> str:
        name = ", ".join(self.names) or "without a name"
        where = self.path if isinstance(self.path, Path) else self.path.name
        return f"{name} ({where})" + (f": {self.why}" if self.why else "")


@dataclass(slots=True)
class FileMentions:
    """Files with a text in them, and files where nobody can say."""

    found: list[KeptFile] = field(default_factory=list)
    unread: list[KeptFile] = field(default_factory=list)


class Wanted:
    """Texts that are looked for, also with other gaps between the letters, and with mistakes of a picture reader."""

    def __init__(self, texts: Iterable[str]) -> None:
        self.exact, self.loose = [], []
        for text in texts:
            letters = [c for c in _plain(text) if not (c.isspace() or c in ".-")]
            if len(letters) < 3:
                raise SurefootError(f"{text!r} is too short to look for. It would hit too much.")
            self.exact.append(_spread(map(re.escape, letters)))
            # In a short word, one other letter is another word: Ali, all.
            long = len(letters) >= 6
            self.loose.append(_spread(_ALIKE.get(c, re.escape(c)) for c in letters) if long else self.exact[-1])

    def is_in(self, text: str, from_picture: bool = False) -> bool:
        plain = unicodedata.normalize("NFKC", _without_marks(text))
        return any(p.search(plain) for p in (self.loose if from_picture else self.exact))


def _without_marks(text: str) -> str:
    return "".join(c for c in unicodedata.normalize("NFKD", text) if not unicodedata.combining(c))


def _plain(text: str) -> str:
    return unicodedata.normalize("NFKC", _without_marks(text)).casefold()


def _spread(letters: Iterable[str]) -> re.Pattern[str]:
    # A word can also begin after a small letter: "NameAni Wijaya" has lost a gap.
    inside = r"[\s.\-]*".join(letters)
    return re.compile(rf"(?:(?<!\w)|(?<=[a-z])(?=[A-Z]))(?i:{inside})(?!\w)")


# -- the files of the runs -------------------------------------------------


def kept_files(databases: Iterable[Path], who: str) -> list[KeptFile]:
    """All copies next to these databases, without those that only runs of this user have."""
    made = []
    for database in databases:
        there = {f.name: KeptFile(f) for f in files_of(database) if _KEY.fullmatch(f.name)}
        others, own = set[str](), set[str]()
        with closing(rows_of(database)) as db:
            query = "select r.user, e.data from events e left join runs r on r.id = e.run"
            for user, data in db.execute(query):
                keys = set(_KEY.findall(data)) & there.keys()
                (own if user == who else others).update(keys)
                for key, name in _names(json.loads(data)) if keys else ():
                    if key in there and name not in there[key].names:
                        there[key].names.append(name)
        made += [f for key, f in there.items() if key in others or key not in own]
    return made


def _names(value: Any) -> Iterator[tuple[str, str]]:
    if isinstance(value, dict):
        if isinstance(value.get("key"), str) and value.get("name"):
            yield value["key"], str(value["name"])
        value = list(value.values())
    if isinstance(value, list):
        for v in value:
            yield from _names(v)


def look_into(files: Iterable[KeptFile], texts: Iterable[str]) -> FileMentions:
    """Read every file on this computer. That takes about a second for each picture."""
    wanted, made, files = Wanted(texts), FileMentions(), list(files)
    if any(f.path.suffix != ".bin" for f in files):
        packages = {"rapidocr": "rapidocr", "onnxruntime": "onnxruntime", "PIL": "pillow", "pypdf": "pypdf",
                    "pypdfium2": "pypdfium2"}  # fmt: skip
        if missing := [name for module, name in packages.items() if not find_spec(module)]:
            raise SurefootError(
                f"This computer cannot read pictures and PDFs yet. Nothing was deleted: pip install {' '.join(missing)}"
            )
    for file in files:
        if any(wanted.is_in(name.replace("_", " ")) for name in file.names):
            made.found.append(file)
            continue
        try:
            if any(wanted.is_in(text, from_picture) for text, from_picture in _words(file)):
                made.found.append(file)
        except FileNotFoundError:
            continue  # deleted a moment ago
        except (SurefootError, Unreadable, OSError) as error:
            file.why = str(error)
            made.unread.append(file)
    return made


def _words(file: KeptFile) -> Iterator[tuple[str, bool]]:
    from .reading import _picture

    data = file.path.read_bytes()
    kind = sniff(data)
    if kind in IMAGES:
        yield _picture(File(data, file.path.name)), True
    elif kind == PDF:
        yield "\n".join(pdf_texts(io.BytesIO(data))), False
        for page in pdf_pages(data, pages) if (pages := pictured_pages(data)) else ():
            yield _picture(page), True
    else:
        endings = [e for name in file.names if (e := Path(name).suffix.lower()) in READERS]
        if not endings:
            raise SurefootError("this kind of file cannot be read")
        with tempfile.TemporaryDirectory() as folder:
            copy = Path(folder) / f"file{endings[0]}"
            copy.write_bytes(data)
            parts = read(copy, READERS)
        yield "\n".join(t for p in parts for t in (p.place, p.head, p.text)), False
        for figure in {f.name: f for p in parts for f in p.pictures}.values():
            if isinstance(picture := usable(File(figure.data)), str):
                raise SurefootError(f"{figure.name} in it: {picture}")
            yield _picture(picture), True


# -- documents of Knowledge ------------------------------------------------


def documents_with(databases: Iterable[Path], texts: Iterable[str]) -> list[str]:
    """The documents behind these search indexes that have one of the texts in them."""
    wanted, found = Wanted(texts), set[str]()
    for database in databases:
        with closing(sqlite3.connect(database, timeout=30)) as db:
            query = "select f.path, p.place, p.text from passages p join files f on f.id = p.file"
            for path, place, text in db.execute(query):
                if path not in found and wanted.is_in(f"{path}\n{place}\n{text}"):
                    found.add(path)
    return sorted(found)
