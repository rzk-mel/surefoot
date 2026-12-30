"""Show or delete everything that is stored about one user."""

from __future__ import annotations

import json
import re
import sqlite3
import time
from collections.abc import Iterable
from contextlib import closing
from pathlib import Path
from typing import Any

from . import actions, approvals, audit, identity, limits, memory, wallet
from .database import open_database
from .errors import SurefootError
from .guard import clean_marks, drop_part, guarded
from .record import flush
from .settings import settings
from .wallet import name_of

GONE = "(deleted)"
_KEY = re.compile(r"[0-9a-f]{32}\.[a-z]{3}")


def _files(more: Iterable[str | Path]) -> dict[str, list[Path]]:
    """Every database by the tables that it has."""
    folder = Path(settings().path)
    found: dict[str, list[Path]] = {}
    extra = [Path(m) for m in more]
    for file in extra:
        if not file.is_file():
            raise SurefootError(f"{file} does not exist.")
    for file in [*sorted(folder.glob("*.db")), *extra]:
        with closing(sqlite3.connect(file, timeout=30)) as db:
            for (table,) in db.execute("select name from sqlite_master where type = 'table'"):
                found.setdefault(table, []).append(file)
    return found


def _rows(file: Path, query: str, values: tuple[Any, ...]) -> list[dict[str, Any]]:
    with closing(sqlite3.connect(file, timeout=30)) as db:
        db.row_factory = sqlite3.Row
        return [{k: v for k, v in dict(r).items() if k != "seal"} for r in db.execute(query, values)]


def export(user: Any, files: Iterable[str | Path] = ()) -> dict[str, Any]:
    """Everything that is stored about a user, for a request to see it. Tokens and keys themselves are left out.

    ``files`` are databases outside of .surefoot, if you use ``path=``.
    """
    who = name_of(user)
    flush()
    have = _files(files)
    made: dict[str, Any] = {"user": who}

    def every(table: str, query: str, *values: Any) -> list[dict[str, Any]]:
        return [row for file in have.get(table, ()) for row in _rows(file, query, values)]

    made["notes"] = every("notes", "select id, space, text, changed from notes where user = ?", f"u:{who}")
    runs = every("runs", "select * from runs where user = ? order by id", who) if "runs" in have else []
    for run in runs:
        events = every("events", "select at, kind, name, data from events where run = ? order by id", run["id"])
        run["events"] = [{**e, "data": json.loads(e["data"])} for e in events]
    made["runs"] = runs
    made["requests"] = every("cases", "select * from cases where requester = ? order by id", who)
    made["actions"] = every("actions", "select * from actions where person = ? order by id", who)
    made["usage"] = every("used", "select space, at, runs, cost from used where user = ? order by at", f"u:{who}")
    made["keys"] = every("keys", "select id, created, expires, used, revoked from keys where person = ?", who)
    made["connected"] = [r["service"] for r in every("wallet", "select service from wallet where user = ?", who)]
    made["log"] = [{"at": e.at, "what": e.what, "data": e.data} for e in audit.entries(1_000_000)
                   if who in (e.who, e.data.get("person"))]  # fmt: skip
    return made


def forget(user: Any, files: Iterable[str | Path] = (), *, by: str = "") -> dict[str, int]:
    """Delete everything about a user. In the log, only the name is taken away, so that it stays complete.

    Texts of other users that mention this one, your own databases, backups, and what a model provider has kept are not
    reached from here.
    """
    who = name_of(user)
    flush()
    have, counts = _files(files), dict[str, int]()
    query = "select id from cases where requester = ? and status = 'waiting' and seen > ?"
    if any(_rows(f, query, (who, time.time() - 30)) for f in have.get("cases", ())):
        raise SurefootError(f"An agent of {who} waits for an approval right now. Stop it first, or wait for its end.")
    for file in have.get("notes", ()):
        counts["notes"] = counts.get("notes", 0) + _drop(file, "notes", memory.TABLES, f"u:{who}")
    for file in have.get("used", ()):
        counts["usage"] = counts.get("usage", 0) + _drop(file, "used", limits.TABLES, f"u:{who}")
    for file in have.get("runs", ()):
        counts["runs"] = counts.get("runs", 0) + _drop_runs(file, who)
    for file in have.get("cases", ()):
        counts["requests"] = counts.get("requests", 0) + _drop_cases(file, who)
    for file in have.get("actions", ()):
        counts["actions"] = counts.get("actions", 0) + _drop_actions(file, who)
    for file in have.get("keys", ()):
        with guarded(file, identity.TABLES, ("keys",), write=True, wipe=True) as db:
            counts["keys"] = counts.get("keys", 0) + db.execute("delete from keys where person = ?", (who,)).rowcount
    for file in have.get("wallet", ()):
        counts["connected"] = counts.get("connected", 0) + wallet.Wallet(file).delete(who)
    counts["log"] = audit.forget_name(who)
    audit.write("forgotten", by)
    for file in {f for files_of in _files(files).values() for f in files_of}:
        with closing(open_database(file, "")) as db:
            db.execute("vacuum")  # old versions of a row can still lie between the others
            db.execute("pragma wal_checkpoint(truncate)")
    clean_marks()
    return {k: v for k, v in counts.items() if v}


def _drop(file: Path, table: str, tables: str, who: str) -> int:
    """Take a user out of a sealed table, together with the seal, which has the name in it."""
    spaces = _rows(file, f"select distinct space from {table} where user = ?", (who,))  # noqa: S608
    count = 0
    for space in spaces:
        part = (table, space["space"], who)
        with guarded(file, tables, part, write=True, wipe=True) as db:
            query = f"delete from {table} where space = ? and user = ?"  # noqa: S608
            count += db.execute(query, part[1:]).rowcount
        drop_part(file, part)
    return count


def _wiped(file: Path, tables: str) -> closing[sqlite3.Connection]:
    db = open_database(file, tables)
    db.execute("pragma secure_delete=on")
    return closing(db)


def _drop_runs(file: Path, who: str) -> int:
    with _wiped(file, "") as db:
        mine = "select id from runs where user = ?"
        used = {k for (data,) in db.execute(f"select data from events where run in ({mine})", (who,))  # noqa: S608
                for k in _KEY.findall(data)}  # fmt: skip
        with db:
            db.execute(f"delete from events where run in ({mine})", (who,))  # noqa: S608
            count = db.execute("delete from runs where user = ?", (who,)).rowcount
            # Who was asked and has decided for others is also in their runs.
            name = json.dumps(who, ensure_ascii=False)
            db.execute("update events set data = replace(data, ?, ?) where kind in ('approval', 'waiting', 'answer') "
                       "and instr(data, ?)", (name, json.dumps(GONE), name))  # fmt: skip
        for key in used:  # the same picture can belong to somebody else, too
            if not db.execute("select 1 from events where instr(data, ?) limit 1", (key,)).fetchone():
                (file.parent / "files" / key).unlink(missing_ok=True)
        db.execute("pragma wal_checkpoint(truncate)")
    return count


def _drop_cases(file: Path, who: str) -> int:
    with _wiped(file, approvals.TABLES) as db:
        with db:
            db.execute("begin immediate")
            count = db.execute("delete from cases where requester = ?", (who,)).rowcount
            # What this person has decided for others stays, without the name.
            name = json.dumps(who, ensure_ascii=False)
            for (id,) in db.execute("select id from cases where instr(given, ?)", (name,)).fetchall():
                case = approvals._read(db, id)
                for step in case.given:
                    step["by"] = GONE if step.get("by") == who else step.get("by")
                approvals._put(db, case)
        db.execute("pragma wal_checkpoint(truncate)")
    return count


def _drop_actions(file: Path, who: str) -> int:
    with _wiped(file, actions.TABLES) as db:
        with db:
            db.execute("begin immediate")
            count = db.execute("delete from actions where person = ?", (who,)).rowcount
            for row in db.execute("select * from actions where by = ?", (who,)).fetchall():
                actions._read(row)  # raises if it was changed from outside
                actions._put(db, (*row[:13], GONE))
        db.execute("pragma wal_checkpoint(truncate)")
    return count
