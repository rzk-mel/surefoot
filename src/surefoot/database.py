"""Open an SQLite file that several threads and programs use at the same time."""

from __future__ import annotations

import os
import sqlite3
import time
from pathlib import Path

_WAIT = 30.0  # seconds


def open_database(
    file: Path, tables: str, columns: dict[str, dict[str, str]] | None = None, shared: bool = False
) -> sqlite3.Connection:
    """Open the file, and make it with its tables if it is new. ``columns`` were added to a table later.

    A ``shared`` one can be closed by another thread.
    """
    file.parent.mkdir(parents=True, exist_ok=True)
    ignore = file.parent / ".gitignore"
    if not ignore.exists():
        ignore.write_text("*\n", "utf-8")  # prompts, answers and documents do not belong in a repository
    db = sqlite3.connect(file, timeout=_WAIT, check_same_thread=not shared)
    try:
        if os.name != "nt":
            file.chmod(0o600)
        until = time.monotonic() + _WAIT
        while True:
            try:
                _prepare(db, tables, columns or {})
                return db
            except sqlite3.OperationalError as error:
                # SQLite does not wait by itself while another program changes the mode of the file.
                if "locked" not in str(error) or time.monotonic() > until:
                    raise
                if db.in_transaction:
                    db.rollback()
                time.sleep(0.02)
    except BaseException:
        db.close()
        raise


def _prepare(db: sqlite3.Connection, tables: str, columns: dict[str, dict[str, str]]) -> None:
    db.execute("pragma synchronous=normal")
    if db.execute("pragma journal_mode").fetchone()[0] != "wal":
        db.execute("pragma journal_mode=wal")
    db.executescript(f"begin immediate; {tables} commit;")
    for table, wanted in columns.items():
        have = {row[1] for row in db.execute(f"pragma table_info({table})")}
        for name, kind in wanted.items():
            if name not in have:
                try:
                    db.execute(f"alter table {table} add column {name} {kind}")
                except sqlite3.OperationalError as error:
                    if "duplicate" not in str(error):  # another program was faster
                        raise
