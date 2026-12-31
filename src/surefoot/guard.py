"""Notice when stored data was changed, deleted, or replaced by an older copy.

With a secret in SUREFOOT_SECRET, each part of a table (the notes of one user, all keys) has a seal over all of its rows
and a version that only grows. The newest version of every part is also noted in a second folder, so that an older copy
of the whole first folder does not fit any more.
"""

from __future__ import annotations

import contextlib
import hashlib
import hmac
import json
import os
import re
import secrets
import sqlite3
import time
import warnings
from collections.abc import Callable, Iterable, Iterator, Sequence
from contextlib import closing, contextmanager
from pathlib import Path
from typing import Any

from .database import begin, name_of_store, open_database, open_marks
from .errors import SurefootError
from .settings import settings

SECRET = "SUREFOOT_SECRET"  # noqa: S105  the name of the variable
MARKS = "SUREFOOT_MARKS"
_HEADS = "create table if not exists heads (part text primary key, version integer, seal text);"
_MARKS = """
create table if not exists marks (file text, part text, version integer, seal text, primary key (file, part));
"""
# The rows of a part, and how to find all parts.
PARTS = {
    "keys": (
        "select id, person, hash, created, expires, revoked from keys order by id",
        "select distinct 'x' from keys",
    ),
    "notes": (
        "select id, space, user, text, changed from notes where space = ? and user = ? order by id",
        "select distinct space, user from notes",
    ),
    "used": (
        "select id, space, user, at, seen, runs, cost, held, until from used where space = ? and user = ? order by id",
        "select distinct space, user from used",
    ),
    "earned": (
        "select agent, tool, yes, seen, asked from earned order by agent, tool",
        "select distinct 'x' from earned",
    ),
    "kept": (
        "select 'run', id, status, owner || above || place || kind || name || user || lock, input, state from kept "
        "where root = ?1 union all select 'message', m.run, cast(m.n as text), '', m.data, '' from kept_messages m "
        "join kept k on k.id = m.run where k.root = ?1 union all select 'call', c.run, c.place, c.status, c.data, '' "
        "from kept_calls c join kept k on k.id = c.run where k.root = ?1 order by 1, 2, 3",
        "select distinct root from kept",
    ),
    "chats": (
        "select id, name, person, called, messages, made, changed, lock, run, key, answer from chats where id = ?",
        "select distinct id from chats",
    ),
    "jobs": (
        "select id, kind, name, user, given, once, first, due, made, status, tries, most, owner, begun, ended, result, "
        "error, wish, lock from jobs where id = ?",
        "select distinct id from jobs",
    ),
    "stops": ("select id, agent, tool, reason, by from stops order by id", "select distinct 'x' from stops"),
}
_FIX = "Look at what has happened. To trust what is there now: `surefoot secret --seal`."
Part = tuple[str, ...]  # the name in PARTS, and the values for its question marks


class Tampered(SurefootError):
    """Something in the folder was changed from outside."""


def secret() -> bytes:
    found = os.environ.get(SECRET, "")
    if found and len(found) < 32:
        raise SurefootError(f"{SECRET} is too short. `surefoot secret` makes a good one.")
    return found.encode()


def mark(kind: str, values: Sequence[Any], key: bytes) -> str:
    """A fingerprint that fits only these values, and that nobody can make without the key."""
    # A number is the same one after SQLite has made a float of it.
    text = json.dumps([kind, *map(_same, values)], ensure_ascii=False, separators=(",", ":"))
    return hmac.new(key or b"surefoot", text.encode(), hashlib.sha256).hexdigest()


def _same(value: Any) -> Any:
    if isinstance(value, list | tuple):
        return [_same(v) for v in value]
    return float(value) if isinstance(value, int | float) else value


# -- versions in the second folder -----------------------------------------


def marks_folder() -> Path:
    """Where the newest versions are noted: SUREFOOT_MARKS, or a folder of the user that is not in the project."""
    if given := os.environ.get(MARKS):
        folder = Path(given).resolve()
        if folder.is_relative_to(Path(settings().path).resolve()):
            raise SurefootError(f"{MARKS} must be outside of {settings().path}, or it is replaced together with it.")
        return folder
    base = os.environ.get("LOCALAPPDATA") if os.name == "nt" else os.environ.get("XDG_STATE_HOME")
    return (Path(base) if base else Path.home() / ".local" / "state") / "surefoot"


def _open_marks(file: str, tables: str) -> Any:
    given = os.environ.get(MARKS, "")
    if re.match(r"postgres(ql)?://", given):
        return open_marks(given, tables)
    return open_database(marks_folder() / file, tables)


def _marks(
    work: Callable[[sqlite3.Connection], Any], wipe: bool = False, file: str = "marks.db", tables: str = _MARKS
) -> Any:
    try:
        with closing(_open_marks(file, tables)) as db:
            if wipe:
                db.execute("pragma secure_delete=on")
            with db:
                made = work(db)
            if wipe:
                db.execute("pragma wal_checkpoint(truncate)")
            return made
    except (OSError, RuntimeError, sqlite3.Error) as error:  # RuntimeError: there is no home folder
        if os.environ.get(MARKS):
            raise SurefootError(f"The folder in {MARKS} cannot be used: {error}") from None
        warnings.warn(
            f"An older copy of {settings().path} cannot be noticed here ({error}). "
            f"Set {MARKS} to a folder outside of it that this program can write to.",
            stacklevel=2,
        )
        return None


def noted(file: Path, part: str) -> int:
    """The newest version that was ever seen. Read this before the data, because others go on writing."""
    name = name_of_store(file)
    row = _marks(
        lambda db: db.execute("select version, seal from marks where file = ? and part = ?", (name, part)).fetchone()
    )
    if row is None:
        return 0
    if not hmac.compare_digest(mark("mark", (name, part, row[0]), secret()), row[1]):
        raise Tampered(f"The notes in {marks_folder()} were changed, or made with another {SECRET}. {_FIX}")
    return int(row[0])


def known(file: Path) -> bool:
    """Whether there was ever something in this file."""
    name = name_of_store(file)
    return bool(_marks(lambda db: db.execute("select 1 from marks where file = ? limit 1", (name,)).fetchone()))


def clean_marks() -> None:
    """Write the file anew, so that nothing deleted is left between its rows."""
    if secret():
        with (
            contextlib.suppress(OSError, RuntimeError, sqlite3.Error),
            closing(_open_marks("marks.db", _MARKS)) as db,
        ):
            db.execute("vacuum")
            db.execute("pragma wal_checkpoint(truncate)")


def note(file: Path, part: str, version: int, back: bool = False) -> None:
    """Remember the newest version. It never goes back, unless a person has said so."""
    name = name_of_store(file)
    values = (name, part, version, mark("mark", (name, part, version), secret()))
    query = (
        "insert into marks values (?,?,?,?) on conflict (file, part) do update set version = excluded.version, "
        "seal = excluded.seal where ? = 1 or excluded.version > marks.version"
    )
    _marks(lambda db: db.execute(query, (*values, int(back))))


def forget_old_marks(file: Path, table: str, before: str) -> None:
    """Versions of parts whose names are ids that sort by time. Other tables have theirs in the same place."""
    if secret():
        low, high = json.dumps([table, ""])[:-2], json.dumps([table, before])[:-2]
        with closing(open_database(file, _HEADS)) as db, db:
            db.execute("delete from heads where part >= ? and part < ?", (low, high))
        _marks(lambda db: db.execute("delete from marks where part >= ? and part < ?", (low, high)))


# -- who was forgotten ------------------------------------------------------

_FORGOTTEN = """
create table if not exists salt (value text);
create table if not exists forgotten (folder text, who text, at real, marks text, primary key (folder, who));
"""


def _forgotten(work: Callable[[sqlite3.Connection, Callable[[str], str]], Any]) -> Any:
    def ready(db: sqlite3.Connection) -> Any:
        begin(db, ("salt",))
        if not (row := db.execute("select value from salt").fetchone()):
            row = (secrets.token_hex(32),)
            db.execute("insert into salt values (?)", row)
        return work(db, lambda name: hmac.new(row[0].encode(), name.encode(), hashlib.sha256).hexdigest())

    return _marks(ready, file="forgotten.db", tables=_FORGOTTEN)


def remember_forgotten(folder: Path, name: str, marks: list[str]) -> None:
    """Keep a fingerprint of the name outside of the folder, so that a backup does not bring this person back."""

    def work(db: sqlite3.Connection, fingerprint: Callable[[str], str]) -> None:
        key = (name_of_store(folder / "forgotten"), fingerprint(name))
        old = db.execute("select marks from forgotten where folder = ? and who = ?", key).fetchone()
        every = sorted({*marks, *(json.loads(old[0]) if old else ())})
        db.execute("insert or replace into forgotten values (?,?,?,?)", (*key, time.time(), json.dumps(every)))

    _forgotten(work)


def when_forgotten(folder: Path, names: Iterable[str]) -> dict[str, tuple[float, list[str]]]:
    """Those of the names that were forgotten, with the time and their marks in the log."""

    def work(db: sqlite3.Connection, fingerprint: Callable[[str], str]) -> dict[str, tuple[float, list[str]]]:
        query = "select who, at, marks from forgotten where folder = ?"
        known = {who: (at, json.loads(m)) for who, at, m in db.execute(query, (name_of_store(folder / "forgotten"),))}
        return {n: known[fingerprint(n)] for n in names if fingerprint(n) in known}

    return _forgotten(work) or {}


# -- parts of a table ------------------------------------------------------


@contextmanager
def guarded(
    file: Path,
    tables: str,
    *parts: Part,
    write: bool = False,
    wipe: bool = False,
    sure: bool = False,
    locks: Iterable[Part] = (),
) -> Iterator[sqlite3.Connection]:
    """Open a database, make sure that these parts are as they were left, and seal them again after a change.

    ``locks`` are other names that only one program can have at a time. With ``sure``, a change is on the disk before
    this ends, so that it is there after a power failure, too.
    """
    key = secret()
    names = [json.dumps(p, ensure_ascii=False) for p in parts]
    newest = [noted(file, n) for n in names] if key else []
    changed: list[tuple[str, int]] = []
    with closing(open_database(file, tables + _HEADS)) as db:
        if wipe:
            db.execute("pragma secure_delete=on")  # overwrite the texts, too
        if sure or (key and write):  # the version is noted outside, and must never be newer than what is here
            db.execute("pragma synchronous=full")
        with db:
            if write:
                begin(db, *parts, *locks)
            else:
                db.execute("begin")  # one moment for the rows and their seal
            old = [_check(db, file, p, n, v, key) for p, n, v in zip(parts, names, newest, strict=True)] if key else []
            yield db
            if key and write:
                for part, name, version in zip(parts, names, old, strict=True):
                    _seal(db, part, name, version + 1, key)
                    changed.append((name, version + 1))
        if wipe:
            db.execute("pragma wal_checkpoint(truncate)")
    for name, version in changed:
        note(file, name, version)


def drop_part(file: Path, part: Part) -> None:
    """Forget a part that has no rows any more, because its name can be the name of a person."""
    name, path = json.dumps(part, ensure_ascii=False), name_of_store(file)
    with closing(open_database(file, _HEADS)) as db:
        db.execute("pragma secure_delete=on")
        with db:
            db.execute("delete from heads where part = ?", (name,))
        db.execute("pragma wal_checkpoint(truncate)")
    if secret():
        _marks(lambda db: db.execute("delete from marks where file = ? and part = ?", (path, name)), wipe=True)


def _rows(db: sqlite3.Connection, part: Part) -> list[Any]:
    query = PARTS[part[0]][0]
    return db.execute(query, part[1:] if "?" in query else ()).fetchall()


def _check(db: sqlite3.Connection, file: Path, part: Part, name: str, newest: int, key: bytes) -> int:
    head = db.execute("select version, seal from heads where part = ?", (name,)).fetchone()
    rows = _rows(db, part)
    if head is None:
        if rows:
            raise Tampered(f"{file.name} has data without a seal ({part[0]}). {_FIX}")
        head = (0, "")
    elif not hmac.compare_digest(mark(name, (head[0], rows), key), head[1] or ""):
        raise Tampered(f"{file.name} was changed from outside ({part[0]}). {_FIX}")
    if head[0] < newest:
        raise Tampered(f"{file.name} was deleted or replaced by an older copy ({part[0]}). {_FIX}")
    return int(head[0])


def _seal(db: sqlite3.Connection, part: Part, name: str, version: int, key: bytes) -> None:
    made = mark(name, (version, _rows(db, part)), key)
    db.execute("insert or replace into heads values (?,?,?)", (name, version, made))


def reseal(file: Path, table: str, tables: str) -> int:
    """Trust all parts of a table as they are now. Returns the number of rows."""
    key, count = secret(), 0
    path = name_of_store(file)
    known = _marks(lambda db: db.execute("select part, version from marks where file = ?", (path,)).fetchall()) or []
    done = []
    with closing(open_database(file, tables + _HEADS)) as db, db:
        begin(db)
        versions = dict(db.execute("select part, version from heads").fetchall())
        for name, version in known:
            versions[name] = max(version, versions.get(name, 0))
        single = "?" not in PARTS[table][0]
        for row in db.execute(PARTS[table][1]).fetchall():
            versions.setdefault(json.dumps([table] if single else [table, *row], ensure_ascii=False), 0)
        for name, version in versions.items():
            part = tuple(json.loads(name))
            if part[0] == table:
                _seal(db, part, name, version + 1, key)
                done.append((name, version + 1))
                count += len(_rows(db, part))
    for name, version in done:
        note(file, name, version, back=True)
    return count
