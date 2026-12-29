"""A log of who did what, in which every change is visible, and seals for what must not be changed.

With a secret in SUREFOOT_SECRET, nobody who can only write to the folder can forge a line, a key or an approval.
"""

from __future__ import annotations

import hmac
import json
import sqlite3
import time
from collections.abc import Iterable, Sequence
from contextlib import closing
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .database import open_database
from .errors import SurefootError
from .guard import _FIX, PARTS, SECRET, Tampered, known, mark, note, noted, secret
from .guard import reseal as reseal_parts
from .settings import settings

_TABLES = """
create table if not exists log (n integer primary key, at real, what text, who text, data text, before text, hash text);
"""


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
    text = json.dumps(data, ensure_ascii=False, default=str)
    key = secret()
    newest = noted(_file(), "log") if key else 0
    with _open() as db, db:
        db.execute("begin immediate")
        last = _last(db, newest, key)
        line = (last[0] + 1, time.time(), what, who, text, last[1])
        made = mark("log", line, key)
        db.execute("insert into log values (?,?,?,?,?,?,?)", (*line, made))
    if key:
        note(_file(), "log", line[0])
    return made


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
    return [Entry(r[0], r[1], r[2], r[3], json.loads(r[4]), r[5], r[6]) for r in rows]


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
    from . import actions, approvals, identity, limits, memory, switch

    kinds = {
        "keys": ("keys.db", identity.TABLES),
        "notes": ("memory.db", memory.TABLES),
        "used": ("limits.db", limits.TABLES),
        "stops": ("stop.db", switch.TABLES),
        "cases": ("approvals.db", approvals.TABLES),
        "actions": ("actions.db", actions.TABLES),
    }
    folder, counts = Path(settings().path), dict[str, int]()
    places = [(folder / name, table) for table, (name, _) in kinds.items()]
    for given in map(Path, files):
        if not given.is_file():
            raise SurefootError(f"{given} does not exist.")
        with closing(open_database(given, "")) as db:
            have = {r[0] for r in db.execute("select name from sqlite_master where type = 'table'")}
        places += [(given, table) for table in kinds if table in have]
    for file, table in places:
        tables = kinds[table][1]
        if table in PARTS:
            if file.exists() or known(file):
                counts[table] = counts.get(table, 0) + reseal_parts(file, table, tables)
        elif file.exists():
            counts[table] = counts.get(table, 0) + _reseal_rows(file, table, tables)
    with _open() as db, db:
        db.execute("begin immediate")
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
