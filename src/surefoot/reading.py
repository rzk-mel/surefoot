"""Find names and read pictures on this computer, so that nothing has to leave it before it is hidden."""

from __future__ import annotations

import io
import logging
import re
import threading
from collections.abc import Callable, Iterable
from functools import lru_cache
from typing import Any

from .documents import Unreadable, pdf_texts
from .errors import SurefootError
from .files import PDF, File, _jpeg, _pillow, pdf_pages

_WORD = re.compile(r"\w+(?:['\u2019-]\w+)*")
_ENDING = re.compile(r"(?:['\u2019]s|-(?:nya|lah|ku|mu))$")  # Ani's, Ani-nya
_BETWEEN = re.compile(r"[\s.,]{1,3}")
_PIECE, _OVERLAP = 1200, 200  # characters that a finder reads at once
_LABELS = {"person": "NAME", "street address": "ADDRESS"}


class Names:
    """Finds what is on a list in any text, also if the list has a hundred thousand lines."""

    def __init__(self, given: Iterable[str] = (), parts: bool = True) -> None:
        self.parts = parts  # also "Wijaya" if "Ani Wijaya" is known
        self.whole: dict[str, set[tuple[str, ...]]] = {}
        self.single: set[str] = set()
        for name in given:
            self.add(name)

    def add(self, name: str) -> None:
        if not isinstance(name, str):
            raise SurefootError(f"names must be texts, not {type(name).__name__}.")
        words = _WORD.findall(name)
        folded = tuple(w.casefold() for w in words)
        if len(words) > 1:
            for order in (folded, (folded[-1], *folded[:-1])):  # Ani Wijaya, and Wijaya, Ani
                self.whole.setdefault(order[0], set()).add(order)
        if len(words) == 1 or self.parts:
            self.single.update(w.casefold() for w in words if len(w) > 2 and not w.isdigit())

    def sub(self, replace: Callable[[Any], str], text: str) -> str:
        """Like the method of a pattern."""
        words = list(_WORD.finditer(text))
        folded = [_ENDING.sub("", w[0].casefold()) for w in words]
        out, at, i = [], 0, 0
        while i < len(words):
            size = max(
                (len(n) for n in self.whole.get(folded[i], ()) if self._fits(n, folded, words, i, text)), default=0
            )
            # One word alone counts only with a capital letter: Bunga is a name, and bunga is interest or a flower.
            if not size and folded[i] in self.single and words[i][0][0].isupper():
                size = 1
            if size:
                start, end = words[i].start(), words[i + size - 1].end()
                out += [text[at:start], replace((text[start:end],))]
                at = end
            i += size or 1
        return "".join([*out, text[at:]])

    @staticmethod
    def _fits(name: tuple[str, ...], folded: list[str], words: list[re.Match[str]], i: int, text: str) -> bool:
        end = i + len(name)
        return tuple(folded[i:end]) == name and all(
            _BETWEEN.fullmatch(text, a.end(), b.start()) for a, b in zip(words[i:end], words[i + 1 : end], strict=False)
        )


# -- names that are on no list ---------------------------------------------

_one = threading.Lock()  # these models are not made for several threads


@lru_cache(maxsize=2)
def _gliner(name: str) -> Any:
    try:
        from gliner import GLiNER
    except ImportError:
        raise SurefootError(
            f"find={name!r} needs more packages: pip install gliner sentencepiece tiktoken protobuf"
        ) from None
    return GLiNER.from_pretrained(name)


def finder(given: str | Callable[[str], Any]) -> Callable[[str], Any]:
    """A function that returns the names in a text."""
    if callable(given):
        return given
    kind, _, name = given.partition("/")
    if kind != "gliner" or not name:
        raise SurefootError('find must be a function, or a model such as "gliner/urchade/gliner_multi_pii-v1".')

    def find(text: str) -> list[tuple[str, str]]:
        found = []
        with _one:
            model = _gliner(name)
            for start in range(0, max(len(text) - _OVERLAP, 1), _PIECE - _OVERLAP):
                for e in model.predict_entities(text[start : start + _PIECE], list(_LABELS), threshold=0.4):
                    found.append((_LABELS[e["label"]], str(e["text"])))
        return found

    return find


# -- pictures and PDFs -----------------------------------------------------


@lru_cache(maxsize=1)
def _reader() -> Any:
    try:
        from rapidocr import RapidOCR
    except ImportError:
        raise SurefootError(
            "Private data in a picture can only be hidden if this computer reads it first. That needs two more "
            "packages: pip install rapidocr onnxruntime. Or send pictures as they are: Mask(files=True)."
        ) from None
    logging.getLogger("RapidOCR").setLevel(logging.WARNING)
    return RapidOCR()


def _picture(file: File) -> str:
    try:
        with _pillow("Reading a picture").open(io.BytesIO(file.data)) as picture:
            ready = _jpeg(picture, "x.jpg")
    except (OSError, ValueError) as error:
        raise SurefootError(f"{file.name} is not a picture that can be read: {error}") from None
    with _one:
        return "\n".join(_reader()(ready.data).txts or ())


def read_here(file: File) -> list[tuple[str, str, bool]]:
    """The words in a picture or PDF: for each page where it is, its text, and whether it was read from a picture."""
    if file.type != PDF:
        return [("", _picture(file), True)]
    try:
        pages = pdf_texts(io.BytesIO(file.data))
    except Unreadable as error:
        raise SurefootError(f"{file.name}: {error}") from None
    scans = [n for n, text in enumerate(pages, 1) if len(text.strip()) < 10]
    read = dict(zip(scans, map(_picture, pdf_pages(file.data, scans)), strict=True)) if scans else {}
    return [(f"[page {n}]", read.get(n, text).strip(), n in read) for n, text in enumerate(pages, 1)]
