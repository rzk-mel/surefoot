"""`surefoot database`: look at the Postgres behind SUREFOOT_DATABASE, make its tables, and bring data from files."""

from __future__ import annotations

import re
import sqlite3
import statistics
import time
from contextlib import closing
from pathlib import Path
from typing import Any

from . import (
    actions,
    approvals,
    audit,
    chats,
    earned,
    guard,
    identity,
    journal,
    limits,
    memory,
    record,
    switch,
    waiting,
    wallet,
)
from .database import SharedFile, changing, open_database, open_file, thing
from .errors import SurefootError
from .postgres import _known, where
from .settings import settings

_HEADS = guard._HEADS
STORES: dict[str, tuple[str, dict[str, dict[str, str]]]] = {
    "runs": (record._TABLES, {"runs": record._LATER}),
    "approvals": (approvals.TABLES, {}),
    "actions": (actions.TABLES, {}),
    "audit": (audit._TABLES, {}),
    "memory": (memory.TABLES + _HEADS, {}),
    "limits": (limits.TABLES + _HEADS, {}),
    "keys": (identity.TABLES + _HEADS, {}),
    "earned": (earned.TABLES + _HEADS, {}),
    "stop": (switch.TABLES + _HEADS, {}),
    "journal": (journal.TABLES + _HEADS, {}),
    "wallet": (wallet.TABLES, {}),
    "chats": (chats.TABLES + _HEADS, {}),
    "queue": (waiting.TABLES + _HEADS, {}),
}


def _open(store: str) -> Any:
    script, later = STORES[store]
    return open_database(Path(settings().path) / f"{store}.db", script, later)


def _needed() -> str:
    if not settings().database:
        raise SurefootError("SUREFOOT_DATABASE is not set. Example: postgresql://user:password@host:5432/name")
    return settings().database


def prepare() -> str:
    """Make all tables, and say what is there."""
    url = _needed()
    for store in STORES:
        _open(store).close()
    SharedFile("x").is_file()
    thing("x")
    took = []
    with closing(_open("runs")) as db:
        version = db.db.execute("show server_version").fetchone()[0]
        for _ in range(20):
            start = time.perf_counter()
            db.db.execute("select 1")
            took.append((time.perf_counter() - start) * 1000)
        safe = db.db.info.pgconn.ssl_in_use
    return (
        f"Postgres {version}, {where(url)}, schema {settings().schema}: ready.\n"
        f"One question takes {statistics.median(took):.2f} ms, {'encrypted' if safe else 'not encrypted'}. "
        f"This program uses {settings().connections} connections at most."
    )


def copy() -> dict[str, int]:
    """Bring everything from the files in .surefoot to Postgres. The files stay as they are."""
    _needed()
    folder, counts = Path(settings().path), dict[str, int]()
    files = {s: folder / f"{s}.db" for s in STORES if (folder / f"{s}.db").is_file()}
    if not files:
        raise SurefootError(f"There is no data in {folder}.")
    for store in STORES:
        with closing(_open(store)) as db:
            for table in _tables(store):
                if table != "heads" and db.execute(f"select 1 from {table} limit 1").fetchone():  # noqa: S608
                    raise SurefootError(f"There is data in Postgres already ({table}). Take an empty schema.")
    for store, file in files.items():
        script, later = STORES[store]
        open_file(file, script, later).close()  # an older version may lack a column
        with closing(sqlite3.connect(file, timeout=30)) as old, closing(_open(store)) as new, new:
            for table in _tables(store):
                about = _known[table]
                names = [c for c, _ in about.columns]
                listed = ", ".join(names)
                marks = ",".join("?" * len(names))
                # Seals are the same in both, because they are made of the values.
                add = f"insert into {table} ({listed}) values ({marks}) on conflict do nothing"  # noqa: S608
                for number, row in enumerate(old.execute(f"select {listed} from {table}"), 1):  # noqa: S608
                    new.execute(add, row)
                    if number % 500 == 0:
                        new.send()
                    if table != "heads":
                        counts[table] = counts.get(table, 0) + 1
                if about.counted:
                    new.send()
                    where_ = f"{settings().schema}.{table}"
                    new.db.execute(f"select setval(pg_get_serial_sequence('{where_}', '{about.counted}'), "  # noqa: S608
                                   f"greatest((select max({about.counted}) from {where_}), 1))")  # fmt: skip
    for path in sorted((folder / "files").glob("*")):
        if re.fullmatch(r"[0-9a-f]{32}\.[a-z]{3}", path.name):
            SharedFile(path.name).write_bytes(path.read_bytes())
            counts["files"] = counts.get("files", 0) + 1
    if (key := folder / "mask.key").is_file():
        with changing("mask.key") as now:
            now[0] = key.read_bytes().hex()
    for rule in switch._files():
        query = "insert into stops values (?,?,?,?,?) on conflict do nothing"
        switch._change(query, tuple(rule[k] for k in ("file", "agent", "tool", "reason", "by")))
    return counts


def _tables(store: str) -> list[str]:
    return re.findall(r"create table if not exists (\w+)", STORES[store][0])
