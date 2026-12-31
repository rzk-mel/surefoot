"""A log of who did what, in which every change is visible, and seals for what must not be changed.

With a secret in SUREFOOT_SECRET, nobody who can only write to the folder can forge a line, a key or an approval.
"""

from __future__ import annotations

import hashlib
import hmac
import json
import re
import secrets
import sqlite3
import time
import warnings
from collections.abc import Iterable, Sequence
from contextlib import closing
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .database import begin, exists, open_database, tables_of
from .errors import SurefootError
from .guard import _FIX, PARTS, SECRET, Tampered, known, mark, note, noted, secret
from .guard import reseal as reseal_parts
from .settings import settings

_TABLES = """
create table if not exists log (n integer primary key, at real, what text, who text, data text, before text, hash text);
create table if not exists people (id text primary key, salt text, name text);
create index if not exists people_name on people (name);
"""

_NAMES = ("person",)  # data that is the name of somebody


def seal(kind: str, values: Sequence[Any]) -> str:
    """A mark that fits only these values. Empty without a secret."""
    key = secret()
    return mark(kind, values, key) if key else ""


def check_seal(kind: str, values: Sequence[Any], given: str | None, what: str) -> None:
    """Raise if the values are not those that were sealed."""
    key = secret()
    if key and not hmac.compare_digest(mark(kind, values, key), given or ""):
        raise Tampered(f"{what} was changed from outside, or was made before {SECRET} was set, so it is not used.")


@dataclass(slots=True)
class Entry:
    """One line of the log."""

    n: int
    at: float
    what: str
    who: str
    data: dict[str, Any]
    before: str
    hash: str


def _file() -> Path:
    return Path(settings().path) / "audit.db"


def _open() -> closing[sqlite3.Connection]:
    return closing(open_database(_file(), _TABLES))


def write(what: str, who: str = "", **data: Any) -> str:
    """Add a line. Each one contains the mark of the line before."""
    key = secret()
    newest = noted(_file(), "log") if key else 0
    with _open() as db:
        if key:  # the number of lines is noted outside, and must never be higher than what is here
            db.execute("pragma synchronous=full")
        with db:
            made, line = _add_line(db, newest, key, what, who, data)
    if key:
        note(_file(), "log", line)
    return made


def _add_line(db: sqlite3.Connection, newest: int, key: bytes, what: str, who: str, data: Any) -> tuple[str, int]:
    begin(db, ("log",))
    last = _last(db, newest, key)
    # The log has only a mark for each person, so that a name can be deleted later without a hole in the log.
    data |= {k: _mark_of(db, str(v)) for k, v in data.items() if k in _NAMES and v}
    text, who = json.dumps(data, ensure_ascii=False, default=str), _mark_of(db, who) if who else ""
    line = (last[0] + 1, time.time(), what, who, text, last[1])
    made = mark("log", line, key)
    db.execute("insert into log values (?,?,?,?,?,?,?)", (*line, made))
    return made, line[0]


def _mark_of(db: sqlite3.Connection, name: str) -> str:
    row = db.execute("select id from people where name = ?", (name,)).fetchone()
    if row:
        return str(row[0])
    salt = secrets.token_hex(16)
    made = _person(salt, name)
    db.execute("insert into people values (?,?,?)", (made, salt, name))
    return made


def _person(salt: str, name: str) -> str:
    return "p-" + hashlib.sha256(f"{salt}{name}".encode()).hexdigest()[:32]


def _name_of(people: dict[str, tuple[str, str]], mark: str) -> str:
    """The name behind a mark. The mark is made from the name, so nobody can put another one there."""
    if not re.fullmatch(r"p-[0-9a-f]{32}", mark):
        return mark
    salt, name = people.get(mark, ("", ""))
    if not name:
        return f"(deleted {mark[2:8]})"
    if _person(salt, name) != mark:
        raise Tampered(f"Somebody has changed a name in the log ({mark[2:8]}).")
    return name


def forget_name(name: str, only: Iterable[str] | None = None) -> tuple[int, list[str]]:
    """Take a name out of the log. The lines stay, and nobody can find out any more whose they were.

    Returns how many lines there are, and the marks in the place of the name. ``only`` are the marks to clear.
    """
    with _open() as db:
        db.execute("pragma secure_delete=on")
        with db:
            begin(db, ("log",))
            marks = [r[0] for r in db.execute("select id from people where name = ?", (name,))]
            marks = [m for m in marks if only is None or m in only]
            query = "select count(*) from log where who = ? or instr(data, ?)"
            count = sum(db.execute(query, (m, m)).fetchone()[0] for m in marks)
            db.executemany("delete from people where id = ?", [(m,) for m in marks])
            old = db.execute("select count(*) from log where who = ?", (name,)).fetchone()[0]
        db.execute("pragma wal_checkpoint(truncate)")
    if old and only is None:
        warnings.warn(f"{old} lines of the log are from an older version and still have the name.", stacklevel=3)
    return count, marks


def _last(db: sqlite3.Connection, newest: int, key: bytes) -> tuple[int, str]:
    """The number and the mark of the last line, if it is the one that has to be there."""
    row = db.execute("select * from log order by n desc limit 1").fetchone()
    if key and (row[0] if row else 0) < newest:
        raise Tampered("Lines at the end of the log were taken away, or it is an older copy. " + _FIX)
    if key and row and not hmac.compare_digest(mark("log", row[:6], key), row[6] or ""):
        raise Tampered(f"The last line of the log was changed, or made with another {SECRET}. {_FIX}")
    return (row[0], row[6]) if row else (0, "")


def check_end() -> None:
    """A quick look whether the log still has its last line."""
    if key := secret():
        newest = noted(_file(), "log")
        with _open() as db:
            _last(db, newest, key)


def entries(limit: int = 50) -> list[Entry]:
    """The newest lines, newest first."""
    with _open() as db:
        rows = db.execute("select * from log order by n desc limit ?", (limit,)).fetchall()
        people = {r[0]: (r[1], r[2]) for r in db.execute("select id, salt, name from people")}
    made = []
    for r in rows:
        data = {k: _name_of(people, str(v)) if k in _NAMES else v for k, v in json.loads(r[4]).items()}
        made.append(Entry(r[0], r[1], r[2], _name_of(people, r[3]), data, r[5], r[6]))
    return made


def check(expect: str = "") -> tuple[int, str]:
    """Go through the whole log. Returns the number of lines and the last mark.

    ``expect`` is a mark that you noted down somewhere else. It shows whether lines at the end were taken away.
    """
    key, before, count, seen = secret(), "", 0, not expect
    newest = noted(_file(), "log") if key else 0
    with _open() as db:
        for row in db.execute("select * from log order by n"):
            count += 1
            if row[0] != count:
                raise Tampered(f"The log is damaged: line {count} is missing.")
            if row[5] != before or not hmac.compare_digest(mark("log", row[:6], key), row[6]):
                raise Tampered(f"The log is damaged: line {count} was changed, or made with another {SECRET}.")
            before = row[6]
            seen = seen or before.startswith(expect)
    if not seen or count < newest:
        raise Tampered("The log does not have every line that it should have. Lines at its end were taken away.")
    return count, before


def reseal(files: Iterable[str | Path] = ()) -> dict[str, int]:
    """Trust everything that is stored now, after the secret was set for the first time or changed, or after damage.

    ``files`` are databases outside of .surefoot, if you use ``path=``.
    """
    if not secret():
        raise SurefootError(f"Set {SECRET} first. `surefoot secret` makes a good one.")
    from . import actions, approvals, chats, earned, identity, journal, limits, memory, switch, waiting

    kinds = {
        "keys": ("keys.db", identity.TABLES),
        "notes": ("memory.db", memory.TABLES),
        "used": ("limits.db", limits.TABLES),
        "earned": ("earned.db", earned.TABLES),
        "stops": ("stop.db", switch.TABLES),
        "cases": ("approvals.db", approvals.TABLES),
        "actions": ("actions.db", actions.TABLES),
        "kept": ("journal.db", journal.TABLES),
        "jobs": ("queue.db", waiting.TABLES),
        "chats": ("chats.db", chats.TABLES),
    }
    folder, counts = Path(settings().path), dict[str, int]()
    places = [(folder / name, table) for table, (name, _) in kinds.items()]
    for given in map(Path, files):
        if not given.is_file():
            raise SurefootError(f"{given} does not exist.")
        places += [(given, table) for table, files in tables_of([given]).items() if table in kinds and given in files]
    for file, table in places:
        tables = kinds[table][1]
        if table in PARTS:
            if exists(file) or known(file):
                counts[table] = counts.get(table, 0) + reseal_parts(file, table, tables)
        elif exists(file):
            counts[table] = counts.get(table, 0) + _reseal_rows(file, table, tables)
    with _open() as db, db:
        begin(db, ("log",))
        before = ""
        lines = db.execute("select * from log order by n").fetchall()
        db.execute("delete from log")
        for n, row in enumerate(lines, 1):  # numbered anew, because some may be missing
            line = (n, *row[1:5], before)
            before = mark("log", line, secret())
            db.execute("insert into log values (?,?,?,?,?,?,?)", (*line, before))
        counts["log"] = len(lines)
    note(_file(), "log", len(lines), back=True)
    switch._seen = (0, "", [])
    write("sealed again", "", **{k: str(v) for k, v in counts.items()})
    return counts


def _reseal_rows(file: Path, table: str, tables: str) -> int:
    leave = {"seal", "seen"}
    with closing(open_database(file, tables, {table: {"seal": "text"}})) as db, db:
        db.execute("begin immediate")
        found = db.execute(f"select * from {table}")  # noqa: S608
        names = [c[0] for c in found.description]
        rows = found.fetchall()
        for row in rows:
            values = [v for n, v in zip(names, row, strict=True) if n not in leave]
            db.execute(f"update {table} set seal = ? where id = ?", (seal(table, values), row[0]))  # noqa: S608
    return len(rows)
