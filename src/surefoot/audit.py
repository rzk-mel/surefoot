"""A log of who did what, in which every change is visible, and seals for what must not be changed.

With a secret in SUREFOOT_SECRET, nobody who can only write to the folder can forge a line, a key or an approval.
"""

from __future__ import annotations

import hashlib
import hmac
import json
import os
import sqlite3
import time
from collections.abc import Sequence
from contextlib import closing
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .database import open_database
from .errors import SurefootError
from .settings import settings

SECRET = "SUREFOOT_SECRET"  # noqa: S105  the name of the variable
_TABLES = """
create table if not exists log (n integer primary key, at real, what text, who text, data text, before text, hash text);
"""


class Tampered(SurefootError):
    """Something in the folder was changed from outside."""


def _secret() -> bytes:
    found = os.environ.get(SECRET, "")
    if found and len(found) < 32:
        raise SurefootError(f"{SECRET} is too short. `surefoot secret` makes a good one.")
    return found.encode()


def _mark(kind: str, values: Sequence[Any], secret: bytes) -> str:
    # A number is the same one after SQLite has made a float of it.
    same = [float(v) if isinstance(v, int | float) else v for v in values]
    text = json.dumps([kind, *same], ensure_ascii=False, separators=(",", ":"))
    return hmac.new(secret or b"surefoot", text.encode(), hashlib.sha256).hexdigest()


def seal(kind: str, values: Sequence[Any]) -> str:
    """A mark that fits only these values. Empty without a secret."""
    secret = _secret()
    return _mark(kind, values, secret) if secret else ""


def check_seal(kind: str, values: Sequence[Any], given: str | None, what: str) -> None:
    """Raise if the values are not those that were sealed."""
    secret = _secret()
    if secret and not hmac.compare_digest(_mark(kind, values, secret), given or ""):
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


def _open() -> closing[sqlite3.Connection]:
    return closing(open_database(Path(settings().path) / "audit.db", _TABLES))


def write(what: str, who: str = "", **data: Any) -> str:
    """Add a line. Each one contains the mark of the line before."""
    text = json.dumps(data, ensure_ascii=False, default=str)
    with _open() as db, db:
        db.execute("begin immediate")
        last = db.execute("select n, hash from log order by n desc limit 1").fetchone() or (0, "")
        line = (last[0] + 1, time.time(), what, who, text, last[1])
        mark = _mark("log", line, _secret())
        db.execute("insert into log values (?,?,?,?,?,?,?)", (*line, mark))
        return mark


def entries(limit: int = 50) -> list[Entry]:
    """The newest lines, newest first."""
    with _open() as db:
        rows = db.execute("select * from log order by n desc limit ?", (limit,)).fetchall()
    return [Entry(r[0], r[1], r[2], r[3], json.loads(r[4]), r[5], r[6]) for r in rows]


def check(expect: str = "") -> tuple[int, str]:
    """Go through the whole log. Returns the number of lines and the last mark.

    ``expect`` is a mark that you noted down somewhere else. It shows whether lines at the end were taken away.
    """
    secret, before, count, seen = _secret(), "", 0, not expect
    with _open() as db:
        for row in db.execute("select * from log order by n"):
            count += 1
            if row[0] != count:
                raise Tampered(f"The log is damaged: line {count} is missing.")
            if row[5] != before or not hmac.compare_digest(_mark("log", row[:6], secret), row[6]):
                raise Tampered(f"The log is damaged: line {count} was changed, or made with another {SECRET}.")
            before = row[6]
            seen = seen or before.startswith(expect)
    if not seen:
        raise Tampered("The log does not have the line that you expect. Lines at its end were taken away.")
    return count, before


def reseal() -> dict[str, int]:
    """Trust everything that is in the folder now, after the secret was set for the first time or changed."""
    if not _secret():
        raise SurefootError(f"Set {SECRET} first. `surefoot secret` makes a good one.")
    from .actions import TABLES as ACTIONS
    from .approvals import TABLES as CASES
    from .identity import TABLES as KEYS

    counts = {}
    folder = Path(settings().path)
    for file, table, tables, leave in (
        ("keys.db", "keys", KEYS, ("used",)),
        ("approvals.db", "cases", CASES, ("seen",)),
        ("actions.db", "actions", ACTIONS, ()),
    ):
        if not (folder / file).exists():
            continue
        with closing(open_database(folder / file, tables, {table: {"seal": "text"}})) as db, db:
            db.execute("begin immediate")
            found = db.execute(f"select * from {table}")  # noqa: S608
            names = [c[0] for c in found.description]
            rows = found.fetchall()
            for row in rows:
                values = [v for n, v in zip(names, row, strict=True) if n not in ("seal", *leave)]
                db.execute(f"update {table} set seal = ? where id = ?", (seal(table, values), row[0]))  # noqa: S608
            counts[table] = len(rows)
    with _open() as db, db:
        db.execute("begin immediate")
        before = ""
        lines = db.execute("select * from log order by n").fetchall()
        for row in lines:
            line = (*row[:5], before)
            before = _mark("log", line, _secret())
            db.execute("update log set before = ?, hash = ? where n = ?", (line[5], before, row[0]))
        counts["log"] = len(lines)
    write("sealed again", "", **{k: str(v) for k, v in counts.items()})
    return counts
