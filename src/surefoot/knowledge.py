"""Your documents as a tool: read, search, rank, and give an agent the best passages.

The index is one SQLite file in .surefoot, and only files that changed are read again. Without any model the search
goes by words (BM25). An embedding model adds search by meaning, and a reranker puts the best passages first.
"""

from __future__ import annotations

import asyncio
import contextlib
import hashlib
import inspect
import io
import json
import os
import re
import secrets
import sqlite3
import threading
import time
import warnings
from array import array
from collections.abc import Callable, Iterable, Iterator
from contextlib import closing
from dataclasses import dataclass, field
from functools import partial
from pathlib import Path
from typing import Any, Literal
from weakref import WeakKeyDictionary

from . import engine
from .database import SharedFile, local_folder, open_file
from .documents import READERS, Later, Reader, Section, Unreadable, cut, pdf_texts, read, read_own
from .drawings import Figure
from .errors import ModelError, SurefootError
from .eyes import ON_A_PAGE, WRITE_DOWN, Eye, find_eyes, look, mark_of, put_in
from .files import PDF, PICTURES, File, from_document, on_disk, pdf_pages, pictured_pages
from .loop import check_outside, submit
from .models import Model
from .rank import Embed, Score, find_embedder, find_reranker, similar
from .settings import settings
from .tools import Tool

_VERSION = 3  # raise it when passages are made in another way
_FUSE = 60  # the usual constant of reciprocal rank fusion
_REST = 60.0  # seconds before a reranker that failed is the first choice again
_FRESH = 2.0  # seconds before the folder is looked at again
_BIGGEST = 100_000_000  # bytes of one file
_TABLES = """
create table if not exists files (id integer primary key, path text unique, stamp text, problem text, count integer);
create table if not exists passages (
  id integer primary key autoincrement, file integer, place text, text text, hash text);
create index if not exists passages_file on passages (file);
create index if not exists passages_hash on passages (hash);
create virtual table if not exists words using fts5 (text, tokenize = "unicode61 remove_diacritics 2");
create table if not exists vectors (hash text primary key, vector blob);
create table if not exists pictures (path text, hash text, text text, turn text, primary key (path, hash));
"""
Access = Callable[[Any, str], bool]
Search = Literal["words", "meaning", "hybrid"]


@dataclass(slots=True)
class Passage:
    """A piece of a document that was found, with its position in every list, starting at 1."""

    text: str
    source: str = ""  # the file
    place: str = ""  # heading, page or row
    words: int | None = None  # position in the search by words
    meaning: int | None = None  # position in the search by meaning
    before: int = 0  # position before the reranker
    after: int | None = None  # position in the end; None if it was left out
    score: float | None = None  # of the reranker

    @property
    def title(self) -> str:
        return ", ".join(p for p in (self.source, self.place) if p)


@dataclass
class Found:
    """Everything that a search looked at. ``passages`` are the ones the agent gets."""

    question: str
    candidates: list[Passage]
    seconds: dict[str, float] = field(default_factory=dict)
    reranker: str = ""  # the one that made the order; empty if none did
    problems: list[str] = field(default_factory=list)  # why rerankers failed

    @property
    def passages(self) -> list[Passage]:
        return sorted((c for c in self.candidates if c.after), key=lambda c: c.after or 0)

    def __iter__(self) -> Iterator[Passage]:
        return iter(self.passages)

    def __len__(self) -> int:
        return len(self.passages)

    def __str__(self) -> str:
        """What the model reads."""
        if not self.passages:
            return "Nothing was found. Try other words."
        return "\n\n".join(f"[{i}] {p.title}\n{p.text}" for i, p in enumerate(self.passages, 1))

    def for_model(self) -> str:
        return str(self)

    def table(self) -> str:
        """The order before and after the reranker."""
        lines = [f"{'after':>5} {'before':>6} {'words':>5} {'meaning':>7} {'score':>7}  passage"]
        ordered = sorted(self.candidates, key=lambda c: (c.after or 10**9, c.before))
        for c in ordered:
            score = "" if c.score is None else f"{c.score:.3f}"
            start = " ".join(c.text.split())[:60]
            lines.append(f"{c.after or '-':>5} {c.before:>6} {c.words or '-':>5} {c.meaning or '-':>7} {score:>7}  "
                         f"{c.title}: {start}")  # fmt: skip
        times = ", ".join(f"{name} {seconds:.2f}s" for name, seconds in self.seconds.items())
        lines += ["", f"{len(self.passages)} of {len(self.candidates)} passages used ({times})"]
        return "\n".join([*lines, *(f"reranker failed: {p}" for p in self.problems)])


class Knowledge:
    """Documents that an agent can search. Put it into ``tools=[...]``.

    Args:
        paths: Files or folders. Or one function that searches somewhere else, such as your vector database: it gets
            the question and how many passages are wanted, and returns texts, dicts with ``text``, ``source`` and
            ``place``, or ``Passage`` objects. If it has a parameter ``user``, it gets the user, too.
        search: ``"words"``, ``"meaning"`` or ``"hybrid"``, which is both. Hybrid if there is an embedding model.
        embed: An embedding model such as ``gemini/gemini-embedding-2``, or a function.
        rerank: What puts the passages in order: ``cohere/...``, ``voyage/...``, ``jina/...``, ``local/...``, any
            language model, or a function that gets the question and the texts and returns a score for each.
        top: How many passages the agent gets.
            A list names spares for when the first one is busy.
        candidates: How many passages the reranker sees.
        access: ``access(user, path)`` says whether a user may see a file. The user comes from
            ``agent.run(text, user=...)``, never from the model.
        read_images: Who reads pictures, scanned PDFs and pictures inside of documents, so that they can be found, too:
            a model that can see, such as ``gemini-3.5-flash-lite``, a function of yours, or a list that is asked in
            its order. A function gets a ``File``. It returns the text to use, or another picture for the next in the
            list, or None if it leaves this one to the next. Every picture is read once.
        size: The longest passage in characters.
        readers: Your own functions for files, by ending: ``{".epub": read_epub}``. They get a path, and return a
            text, a list with texts and pictures (``File``), or another document that is read further, such as a PDF.
        outside: True if others can write the documents. See ``Agent(outside=...)``.
    """

    def __init__(
        self,
        *paths: str | Path | Callable[..., Any],
        search: Search | None = None,
        embed: str | Model | Embed | None = None,
        rerank: str | Model | Score | list[str | Model | Score] | None = None,
        top: int = 5,
        candidates: int | None = None,
        access: Access | None = None,
        read_images: str | Eye | list[str | Eye] | None = None,
        name: str = "search_documents",
        description: str = "",
        size: int = 1200,
        readers: dict[str, Reader] | None = None,
        outside: bool = False,
    ) -> None:
        self.outside = outside
        if not paths:
            raise SurefootError('Knowledge needs a file or a folder, for example Knowledge("docs/").')
        functions = [p for p in paths if callable(p)]
        if functions and (len(paths) > 1 or search or embed):
            raise SurefootError("Knowledge takes one search function alone, without paths, search= and embed=.")
        if search not in (None, "words", "meaning", "hybrid"):
            raise SurefootError(f'search must be "words", "meaning" or "hybrid", not {search!r}.')
        if search in ("meaning", "hybrid") and not embed:
            raise SurefootError(
                f'search="{search}" needs an embedding model, for example embed="gemini/gemini-embedding-2".'
            )
        if search == "words" and embed:
            raise SurefootError('search="words" uses no embedding model. Leave out embed= or search=.')
        if top < 1 or size < 100 or (candidates is not None and candidates < top):
            raise SurefootError("top must be at least 1, size at least 100, and candidates not smaller than top.")
        self.function = functions[0] if functions else None
        self.paths = [Path(p) for p in paths if not callable(p)]
        self.search_by: Search = search or ("hybrid" if embed else "words")
        self.embedder = find_embedder(embed) if embed else None
        self.rerankers = [find_reranker(r) for r in (rerank if isinstance(rerank, list) else [rerank]) if r]
        self._resting: dict[int, float] = {}  # rerankers that failed, and until when the others go first
        self.top, self.access, self.name, self.size = top, access, name, size
        self.candidates = candidates or (max(20, top * 4) if self.rerankers else top)
        own = {f".{k.lower().lstrip('.')}": partial(self._read_own, v) for k, v in (readers or {}).items()}
        self.eyes = find_eyes(read_images)
        self.readers: dict[str, Reader] = dict(READERS)
        if self.eyes:
            self.readers |= dict.fromkeys(PICTURES, self._read_picture) | {".pdf": self._read_pdf}
            self.readers |= dict.fromkeys((".docx", ".pptx", ".xlsx"), self._read_office)
        self.readers |= own
        shown = ", ".join(p.name or str(p) for p in self.paths) or "the knowledge base"
        self.description = description or (
            f"Search in {shown} for passages that help to answer a question. "
            "Search again with other words if they do not fit. Name the sources that you use."
        )
        self._index: _Index | None = None
        self._busy: WeakKeyDictionary[asyncio.AbstractEventLoop, asyncio.Lock] = WeakKeyDictionary()
        self._looked, self._told = 0.0, False
        self._loop: asyncio.AbstractEventLoop | None = None

    def __repr__(self) -> str:
        return f"Knowledge({', '.join(map(str, self.paths)) or 'function'}, search={self.search_by})"

    def as_tool(self) -> Tool:
        return _KnowledgeTool(self)

    def check(self, user: Any = None) -> None:
        """Raise if something is missing: a file, a key, or the user."""
        for path in self.paths:
            if not path.exists():
                raise SurefootError(f"Knowledge: there is no file or folder {str(path)!r} in {Path.cwd()}.")
        for part in (self.embedder, *self.rerankers, *(e for e in self.eyes if isinstance(e, Model))):
            if part:
                part.check()
        if self.access and user is None:
            raise SurefootError(
                f"{self.name} has rules about who may see what, so it must know who asks: agent.run(text, user=...)."
            )

    # -- searching ---------------------------------------------------------

    def search(self, question: str, *, user: Any = None) -> Found:
        """Search without an agent. ``print(found.table())`` shows the order before and after the reranker."""
        check_outside("search", "await knowledge.asearch(...)")
        return submit(self.asearch(question, user=user)).result()

    async def asearch(self, question: str, *, user: Any = None) -> Found:
        """Like search, for async code."""
        self.check(user)
        started = time.perf_counter()
        seconds: dict[str, float] = {}
        if self.function:
            found = await self._elsewhere(question, user)
        else:
            await self.update()
            seconds["index"] = time.perf_counter() - started
            now = time.perf_counter()
            found = await self._inside(question, user)
        seconds["search"] = time.perf_counter() - (started if self.function else now)
        for i, passage in enumerate(found, 1):
            passage.before = i
        order = list(range(len(found)))
        reranker, problems = "", list[str]()
        if self.rerankers and found:
            now = time.perf_counter()
            order, reranker = await self._reorder(question, found, problems)
            seconds["rerank"] = time.perf_counter() - now
        for i, position in enumerate(order[: self.top], 1):
            found[position].after = i
        made = Found(question, found, seconds, reranker, problems)
        if run := engine.current.get():
            shown = [{"source": c.title, "text": c.text[:300], "words": c.words, "meaning": c.meaning,
                      "before": c.before, "after": c.after, "score": c.score} for c in found]  # fmt: skip
            data = {"question": question, "candidates": shown, "seconds": seconds,
                    "reranker": reranker}  # fmt: skip
            took = time.perf_counter() - started
            run.note("search", self.name, data, took, f"           {len(found)} passages found, {len(made)} used")
        return made

    async def _reorder(self, question: str, found: list[Passage], problems: list[str]) -> tuple[list[int], str]:
        """The new order, and the name of the reranker that made it."""
        texts = [f"{p.title}\n{p.text}" for p in found]
        now = time.monotonic()
        turns = sorted(range(len(self.rerankers)), key=lambda i: self._resting.get(i, 0) > now)
        for turn, i in enumerate(turns, 1):
            try:
                ranked = await self.rerankers[i](question, texts)
            except ModelError as error:
                self._resting[i] = time.monotonic() + min(max(error.wait, _REST), 3600)
                # A search in the old order is better than none.
                action = "next reranker" if turn < len(turns) else "kept the order"
                if run := engine.current.get():
                    data = {"error": str(error), "action": action}
                    run.note("retry", self.rerankers[i].name, data, line=f"  {error} -> {action}")
                problems.append(f"{self.rerankers[i].name}: {str(error).partition(chr(10))[0][:200]}")
                if turn == len(turns):
                    why = "; ".join(problems)
                    warnings.warn(f"No reranker worked, so the order stays as it was. {why}", stacklevel=1)
                continue
            for position, score in ranked:
                found[position].score = score
            return [position for position, _ in ranked], self.rerankers[i].name
        return list(range(len(found))), ""

    async def _elsewhere(self, question: str, user: Any) -> list[Passage]:
        assert self.function is not None  # noqa: S101
        extra = {"user": user} if "user" in inspect.signature(self.function).parameters else {}
        if inspect.iscoroutinefunction(self.function):
            got = await self.function(question, self.candidates, **extra)
        else:
            got = await asyncio.to_thread(self.function, question, self.candidates, **extra)
        made = []
        for item in got:
            if isinstance(item, str):
                item = Passage(item)
            elif isinstance(item, dict):
                item = Passage(str(item["text"]), str(item.get("source", "")), str(item.get("place", "")))
            elif not isinstance(item, Passage):
                raise SurefootError("The search function must return texts, dicts with a text, or Passage objects.")
            if self.access is None or await self._allowed(user, item.source):
                made.append(item)
        return made[: self.candidates]

    async def _allowed(self, user: Any, path: str) -> bool:
        assert self.access is not None  # noqa: S101
        answer: Any = self.access(user, path)
        if inspect.isawaitable(answer):
            answer = await answer
        return answer is True  # anything else, such as a forgotten return, means no

    async def _inside(self, question: str, user: Any) -> list[Passage]:
        index = self._open()
        files: list[int] | None = None
        if self.access:  # before the search, so that nothing of other files can be noticed
            files = [i for i, path in await asyncio.to_thread(index.files) if await self._allowed(user, path)]
        deep = max(50, self.candidates)
        vector = (await self.embedder([question], question=True))[0] if self.embedder else None
        by_words, by_meaning = await asyncio.gather(
            asyncio.to_thread(index.by_words, question, deep, files) if self.search_by != "meaning" else _nothing(),
            asyncio.to_thread(index.by_meaning, vector, deep, files) if vector is not None else _nothing(),
        )
        points: dict[int, float] = {}
        for ranked in (by_words, by_meaning):
            for position, passage in enumerate(ranked, 1):
                points[passage] = points.get(passage, 0) + 1 / (_FUSE + position)
        best = sorted(points, key=lambda p: -points[p])
        # Being somewhere in both lists counts more than being first in one. But the first ones must not get lost.
        late = [p for p in dict.fromkeys([*by_words[:1], *by_meaning[:1]]) if p not in best[: self.top]]
        if late and self.top > len(late):
            others = [p for p in best if p not in late]
            best = [*others[: self.top - len(late)], *late, *others[self.top - len(late) :]]
        best = best[: self.candidates]
        found = await asyncio.to_thread(index.passages, best)
        for number, item in found.items():
            item.words = by_words.index(number) + 1 if number in by_words else None
            item.meaning = by_meaning.index(number) + 1 if number in by_meaning else None
        return [found[b] for b in best if b in found]

    # -- the index ---------------------------------------------------------

    def _open(self) -> _Index:
        if self._index is None:
            # Other settings make other passages or vectors, so they get their own file.
            parts = [_VERSION, self.size, bool(self.eyes), self.embedder.name if self.embedder else "",
                     sorted(str(p.resolve()) for p in self.paths), *mark_of(self.eyes)]  # fmt: skip
            key = hashlib.sha256(json.dumps(parts).encode()).hexdigest()[:12]
            self._index = _Index(local_folder() / f"knowledge-{key}.db", bool(settings().database))
        return self._index

    async def update(self) -> dict[str, str]:
        """Read new and changed files. Happens before every search. Returns files that are not used in full."""
        if self.function:
            return {}
        async with self._busy.setdefault(asyncio.get_running_loop(), asyncio.Lock()):
            index, self._loop = self._open(), asyncio.get_running_loop()
            await asyncio.to_thread(index.fetch)
            if time.monotonic() - self._looked > _FRESH or not self._looked:
                await asyncio.to_thread(index.read, self._files(), self.readers, self.size)
                self._looked = time.monotonic()
            if self.embedder:
                while waiting := await asyncio.to_thread(index.without_vector, 1024):
                    made = await self.embedder([text for _, text in waiting])
                    await asyncio.to_thread(index.keep, [key for key, _ in waiting], made)
            await asyncio.to_thread(index.share)
            problems = await asyncio.to_thread(index.problems)
            if not self._told and (names := [n for n, why in problems.items() if why.endswith(_NOT_READ)]):
                self._told = True
                how = "Save them as PNG or JPEG." if self.eyes else 'read_images="gemini-3.5-flash-lite" would do it.'
                more = f" and {len(names) - 3} more files" if len(names) > 3 else ""
                warnings.warn(f"Nobody has read the pictures in {', '.join(names[:3])}{more}. {how}", stacklevel=2)
            return problems

    # These run in a thread, while the loop of the search goes on.

    def _read_picture(self, path: Path) -> list[Section]:
        return self._one_picture(path, File(path.read_bytes(), path.name))

    def _one_picture(self, path: Path, file: File) -> list[Section]:
        (seen,) = self._write_down(path, [(file, WRITE_DOWN)])
        if seen is None:
            raise Unreadable("nobody could read this picture")
        return [Section(seen)]

    def _read_pdf(self, path: Path) -> list[Section]:
        return self._pages(path, path.read_bytes())

    def _pages(self, path: Path, data: bytes) -> list[Section]:
        pages = pdf_texts(io.BytesIO(data))
        empty = {i for i, text in enumerate(pages, 1) if not text.strip()}
        found = {i: Section(text, f"page {i}") for i, text in enumerate(pages, 1) if text.strip()}
        try:
            pictured = pictured_pages(data, large=True)
        except SurefootError as error:
            if empty:
                raise
            pictured = []
            warnings.warn(f"{path.name}: only the text was read, and no pictures. {error}", stacklevel=2)
        if numbers := sorted(empty.union(pictured)):
            asks = [WRITE_DOWN if i in empty else WRITE_DOWN + ON_A_PAGE for i in numbers]
            shown = [(File(p.data, f"{path.stem} page {i}.jpg"), ask)
                     for i, p, ask in zip(numbers, pdf_pages(data, numbers), asks, strict=True)]  # fmt: skip
            for i, seen in zip(numbers, self._write_down(path, shown), strict=True):
                page = found.setdefault(i, Section("", f"page {i}"))
                if seen is None:
                    page.text = page.text or "[a scanned page that nobody could read]"
                    page.pictures = [Figure(f"page {i}")]
                elif i in empty:
                    page.text = seen
                elif seen.strip():
                    page.text += f"\n\n[on a picture of this page:]\n{seen}"
        return [found[i] for i in sorted(found)]

    def _read_office(self, path: Path) -> list[Section]:
        return self._with_pictures(path, read(path, READERS))

    def _with_pictures(self, path: Path, sections: list[Section]) -> list[Section]:
        figures = {f.name: f for s in sections for f in s.pictures if f.data}
        if not self.eyes or not figures:
            return sections
        shown = [(from_document(f, path.name), WRITE_DOWN) for f in figures.values()]
        said = dict(zip(figures, self._write_down(path, shown), strict=True))
        for section in sections:
            for figure in section.pictures:
                if (seen := said.get(figure.name)) is not None:
                    section.text = put_in(section.text, figure.name, seen)
            section.pictures = [f for f in section.pictures if said.get(f.name) is None]
        return sections

    def _read_own(self, reader: Reader, path: Path) -> list[Section]:
        """What your own reader returns is read further: a PDF, a picture, or texts with pictures."""
        made = read_own(reader, path)
        if not isinstance(made, File):
            return self._with_pictures(path, made)
        ending = ".pdf" if made.type == PDF else Path(made.name).suffix.lower()
        if self.eyes and made.type == PDF:
            return self._pages(path, made.data)
        if self.eyes and (made.type or ending in PICTURES):
            return self._one_picture(path, made)
        if ending not in READERS:
            raise Unreadable(f"its reader returned {made.name}, and nobody can read that")
        return self._with_pictures(path, on_disk(File(made.data, f"file{ending}"), lambda p: read(p, READERS)))

    def _write_down(self, path: Path, pictures: list[tuple[File, str]]) -> list[str | None]:
        """What each picture shows, or None if nobody could read it."""
        assert self._loop is not None  # noqa: S101
        turn = secrets.token_hex(8)
        made = asyncio.run_coroutine_threadsafe(self._look(str(path), turn, pictures), self._loop).result()
        self._open().forget_pictures(str(path), turn)  # what an older version of the file had
        return made

    async def _look(self, path: str, now: str, pictures: list[tuple[File, str]]) -> list[str | None]:
        slots = asyncio.Semaphore(4)

        async def one(picture: File, ask: str) -> str | None:
            key = picture.key
            known = await asyncio.to_thread(self._open().written_down, path, key, now)
            if known is not None:  # paid for once, also if a later page of the file did not work
                return known
            async with slots:
                try:
                    seen = await look(picture, self.eyes, ask)
                except ModelError as error:
                    raise Later(str(error).partition("\n")[0][:200]) from None
            if not isinstance(seen, str):
                return None
            await asyncio.to_thread(self._open().write_down, path, key, seen, now)
            return seen

        # Pages that are on their way are finished and kept, also if another one fails.
        made = await asyncio.gather(*(one(p, ask) for p, ask in pictures), return_exceptions=True)
        for result in made:
            if isinstance(result, BaseException):
                raise result
        return [m for m in made if not isinstance(m, BaseException)]

    def _files(self) -> Iterator[tuple[str, Path]]:
        """Name and path of every file. Hidden files and links to other places are left out."""
        for given in self.paths:
            if given.is_file():
                yield given.name, given
                continue
            root = given.resolve()
            for folder, inside, names in os.walk(root):
                inside[:] = sorted(d for d in inside if not d.startswith("."))
                for name in sorted(names):
                    path = Path(folder) / name
                    if not name.startswith((".", "~$")) and path.resolve().is_relative_to(root):
                        front = "" if len(self.paths) == 1 else f"{root.name}/"
                        yield front + path.relative_to(root).as_posix(), path

    async def overview(self) -> list[dict[str, Any]]:
        """Every file with the number of its passages, or the reason why it is not used."""
        await self.update()
        return await asyncio.to_thread(self._open().overview)


def _unseen(sections: list[Section]) -> str:
    """What to know about a file whose text is used, but not all of its pictures."""
    names = {f.name for s in sections for f in s.pictures}
    return f"{len(names)} pictures {_NOT_READ}" if names else ""


_NOT_READ = "in it were not read"


async def _nothing() -> list[int]:
    return []


class _KnowledgeTool(Tool):
    def __init__(self, knowledge: Knowledge) -> None:
        self.knowledge = knowledge

        async def search(question: str) -> Found:
            run = engine.current.get()
            return await knowledge.asearch(question, user=run.user if run else None)

        super().__init__(search, name=knowledge.name, description=knowledge.description, effect="read",
                         outside=knowledge.outside)  # fmt: skip
        self.schema["properties"]["question"]["description"] = "What you want to know, with the words that matter."

    def check(self, user: Any) -> None:
        self.knowledge.check(user)


# Chinese, Japanese, Thai, Lao, Burmese and Khmer put no spaces between words.
_NO_SPACES = re.compile("[\u0e00-\u0eff\u1000-\u109f\u1780-\u17ff\u3040-\u30ff\u3400-\u4dbf\u4e00-\u9fff]+")


def _spaced(text: str) -> str:
    """Pairs of letters stand in for words where a language does not separate them."""

    def pairs(match: re.Match[str]) -> str:
        run = match[0]
        return " " + " ".join(run[i : i + 2] for i in range(max(1, len(run) - 1))) + " "

    return _NO_SPACES.sub(pairs, text)


class _Index:
    """The SQLite file. Every method opens it anew, so that threads and other programs can use it, too."""

    def __init__(self, file: Path, shared: bool = False) -> None:
        self.file, self.lock, self.ready = file, threading.Lock(), False
        self.shared, self.fetched = shared, False
        self.known: tuple[Any, ...] = ()
        self._vectors: tuple[Any, list[int], list[int], list[array[float]]] | None = None

    def _connect(self) -> closing[sqlite3.Connection]:
        if self.ready and self.file.exists():
            return closing(sqlite3.connect(self.file, timeout=30))
        db = open_file(self.file, _TABLES)
        self.ready = True
        return closing(db)

    # A search needs its index close by. With Postgres, a copy is kept there, so that a new server does not have to read
    # all documents and pay for all vectors again.

    def fetch(self) -> None:
        """Begin with the copy of another server."""
        if not self.shared or self.fetched:
            return
        self.fetched = True
        if not self.file.exists():
            with contextlib.suppress(FileNotFoundError):
                new = self.file.with_name(f"{self.file.name}.{secrets.token_hex(4)}.new")
                new.write_bytes(SharedFile(self.file.name).read_bytes())
                new.replace(self.file)
        self.known = self._state()

    def share(self) -> None:
        """Keep a copy for the others, if something has changed."""
        if not self.shared or (now := self._state()) == self.known:
            return
        copy = self.file.with_name(f"{self.file.name}.{secrets.token_hex(4)}.copy")
        try:
            with self._connect() as db, closing(sqlite3.connect(copy)) as other:
                db.backup(other)
            SharedFile(self.file.name).write_bytes(copy.read_bytes())
        finally:
            copy.unlink(missing_ok=True)
        self.known = now

    def _state(self) -> tuple[Any, ...]:
        query = """select (select group_concat(path || stamp) from files), (select max(id) from passages),
                   (select count(*) from vectors), (select count(*) from pictures)"""
        with self._connect() as db:
            return tuple(db.execute(query).fetchone())

    def read(self, files: Iterable[tuple[str, Path]], readers: dict[str, Reader], size: int) -> None:
        with self._connect() as db:
            known = {path: (id, stamp) for id, path, stamp in db.execute("select id, path, stamp from files")}
            gone, changed = dict(known), False
            there = set[str]()
            for name, path in files:
                there.add(str(path))
                try:
                    about = path.stat()
                except OSError:
                    continue  # deleted a moment ago
                gone.pop(name, None)
                stamp = f"{about.st_size}-{about.st_mtime_ns}-{path.suffix.lower() in readers}"
                before = known[name][1] if name in known else ""
                if before == stamp:
                    continue
                if before.startswith("later-") and time.time() - float(before[6:]) < _REST:
                    continue  # the model that reads pictures was busy a moment ago
                made, problem = list[tuple[str, str]](), ""
                try:
                    if path.suffix.lower() not in readers:
                        if path.suffix.lower() in PICTURES:
                            raise Unreadable('pictures need a model: read_images="gemini-3.5-flash-lite"')
                        raise Unreadable(f"files that end in {path.suffix or 'nothing'} are not supported")
                    if about.st_size > _BIGGEST:
                        raise Unreadable(f"it is larger than {_BIGGEST // 1_000_000} MB")
                    sections = read(path, readers)
                    made = [(p.place, p.text) for s in sections for p in cut(s, size)]
                    problem = _unseen(sections)
                except Later as error:
                    problem, stamp = f"{error} It is tried again later.", f"later-{time.time()}"
                except Unreadable as error:
                    problem = str(error)
                with db:  # one file at a time, so that a stop loses nothing
                    db.execute("begin immediate")
                    old = db.execute("select id, stamp from files where path = ?", (name,)).fetchone()
                    if old and old[1] == stamp:
                        continue  # another program was faster
                    changed = True
                    self._forget(db, old[0] if old else None)
                    row = db.execute("insert into files (path, stamp, problem, count) values (?,?,?,?)",
                                     (name, stamp, problem, len(made)))  # fmt: skip
                    for place, text in made:
                        full = "\n".join(p for p in (name, place, text) if p)
                        key = hashlib.sha256(full.encode()).hexdigest()[:32]
                        number = db.execute("insert into passages (file, place, text, hash) values (?,?,?,?)",
                                            (row.lastrowid, place, text, key)).lastrowid  # fmt: skip
                        db.execute("insert into words (rowid, text) values (?,?)", (number, _spaced(full)))
            if gone:
                with db:
                    for number, _ in gone.values():
                        self._forget(db, number)
            if gone or changed:
                with db:
                    db.execute("delete from vectors where hash not in (select hash from passages)")
                    query = "delete from pictures where path not in (select value from json_each(?))"
                    db.execute(query, (json.dumps(sorted(there)),))

    @staticmethod
    def _forget(db: sqlite3.Connection, file: int | None) -> None:
        if file is not None:
            db.execute("delete from words where rowid in (select id from passages where file = ?)", (file,))
            db.execute("delete from passages where file = ?", (file,))
            db.execute("delete from files where id = ?", (file,))

    def files(self) -> list[tuple[int, str]]:
        with self._connect() as db:
            return db.execute("select id, path from files where count > 0").fetchall()

    def problems(self) -> dict[str, str]:
        with self._connect() as db:
            return dict(db.execute("select path, problem from files where problem != '' order by path"))

    def overview(self) -> list[dict[str, Any]]:
        with self._connect() as db:
            rows = db.execute("select path, count, problem from files order by path")
            return [{"path": path, "passages": count, "problem": problem} for path, count, problem in rows]

    def without_vector(self, limit: int) -> list[tuple[str, str]]:
        query = """select distinct p.hash, f.path || char(10) || p.place || char(10) || p.text from passages p
                   join files f on f.id = p.file where p.hash not in (select hash from vectors) limit ?"""
        with self._connect() as db:
            return db.execute(query, (limit,)).fetchall()

    def written_down(self, path: str, key: str, turn: str) -> str | None:
        with self._connect() as db, db:
            db.execute("update pictures set turn = ? where path = ? and hash = ?", (turn, path, key))
            row = db.execute("select text from pictures where path = ? and hash = ?", (path, key)).fetchone()
            return row[0] if row else None

    def write_down(self, path: str, key: str, text: str, turn: str) -> None:
        with self._connect() as db, db:
            db.execute("insert or replace into pictures values (?,?,?,?)", (path, key, text, turn))

    def forget_pictures(self, path: str, turn: str) -> None:
        with self._connect() as db, db:
            db.execute("delete from pictures where path = ? and turn != ?", (path, turn))

    def keep(self, keys: list[str], vectors: list[array[float]]) -> None:
        with self._connect() as db, db:
            rows = [(key, vector.tobytes()) for key, vector in zip(keys, vectors, strict=True)]
            db.executemany("insert or replace into vectors values (?,?)", rows)

    def by_words(self, question: str, limit: int, files: list[int] | None) -> list[int]:
        words = dict.fromkeys(re.findall(r"\w+", _spaced(question).lower()))
        if not words:
            return []
        wanted = " OR ".join(f'"{w}"' for w in words)
        query = "select words.rowid from words join passages p on p.id = words.rowid where words match ?"
        values: list[Any] = [wanted]
        if files is not None:
            query += " and p.file in (select value from json_each(?))"
            values.append(json.dumps(files))
        with self._connect() as db:
            return [r[0] for r in db.execute(f"{query} order by bm25(words), words.rowid limit ?", [*values, limit])]

    def by_meaning(self, question: array[float], limit: int, files: list[int] | None) -> list[int]:
        numbers, owners, vectors = self._load()
        if files is not None:
            allowed = set(files)
            keep = [i for i, owner in enumerate(owners) if owner in allowed]
            numbers, vectors = [numbers[i] for i in keep], [vectors[i] for i in keep]
        if not vectors:
            return []
        if len(vectors[0]) != len(question):
            raise SurefootError(
                f"The embedding model gives vectors of another length now. Delete {self.file} to start anew."
            )
        scores = similar(vectors, question)
        return [numbers[i] for i in sorted(range(len(scores)), key=lambda i: -scores[i])[:limit]]

    def _load(self) -> tuple[list[int], list[int], list[array[float]]]:
        """All vectors, kept in memory until the file changes."""
        with self.lock, self._connect() as db:
            # Numbers are never used twice, so these three change with every change.
            newest = db.execute("select max(id), count(*), (select count(*) from vectors) from passages").fetchone()
            if self._vectors is None or self._vectors[0] != newest:
                rows = db.execute("select p.id, p.file, v.vector from passages p join vectors v on v.hash = p.hash "
                                  "order by p.id").fetchall()  # fmt: skip
                vectors = []
                for row in rows:
                    vector = array("f")
                    vector.frombytes(row[2])
                    vectors.append(vector)
                self._vectors = (newest, [r[0] for r in rows], [r[1] for r in rows], vectors)
            return self._vectors[1:]

    def passages(self, numbers: list[int]) -> dict[int, Passage]:
        query = """select p.id, p.text, f.path, p.place from passages p join files f on f.id = p.file
                   where p.id in (select value from json_each(?))"""
        with self._connect() as db:
            return {r[0]: Passage(r[1], r[2], r[3]) for r in db.execute(query, (json.dumps(numbers),))}
