"""Where everything is stored: in SQLite files, or in Postgres if SUREFOOT_DATABASE is set."""

from __future__ import annotations

import atexit
import contextlib
import os
import sqlite3
import tempfile
import threading
import time
from collections.abc import Iterable, Iterator
from contextlib import closing, contextmanager
from pathlib import Path
from typing import Any

from .errors import SurefootError
from .settings import settings

_WAIT = 30.0  # seconds
_PIECE = 16_000_000  # bytes of a file in one row
_FILES = "create table if not exists files (name text, n integer, used real, data blob, primary key (name, n));"
_THINGS = "create table if not exists things (name text primary key, value text);"


def shared(file: Path) -> bool:
    """Whether this store is in Postgres. Files with a path= of their own stay files."""
    return bool(settings().database) and file.parent == Path(settings().path)


def exists(file: Path) -> bool:
    return shared(file) or file.exists()


def name_of_store(file: Path) -> str:
    """The same on every computer that uses it."""
    if not shared(file):
        return str(file.resolve())
    from .postgres import where

    return f"{where(settings().database)}, {settings().schema}, {file.name}"


def open_database(file: Path, tables: str, columns: dict[str, dict[str, str]] | None = None) -> sqlite3.Connection:
    """Open the store, and make it with its tables if it is new. ``columns`` were added to a table later."""
    if shared(file):
        db: sqlite3.Connection = _postgres(file.stem, tables, columns)  # it behaves the same
        return db
    return open_file(file, tables, columns)


def open_file(file: Path, tables: str, columns: dict[str, dict[str, str]] | None = None) -> sqlite3.Connection:
    """Always SQLite."""
    ready = _anchored(file, tables)
    if not ready:
        _prepare_folder(file.parent)
    db = sqlite3.connect(file, timeout=_WAIT)
    try:
        if ready:
            db.execute("pragma synchronous=normal")
            return db
        _make(db, file, tables, columns or {})
        _anchor(file, tables)
        return db
    except BaseException:
        db.close()
        raise


def _prepare_folder(folder: Path) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    ignore = folder / ".gitignore"
    if not ignore.exists():
        ignore.write_text("*\n", "utf-8")  # prompts, answers and documents do not belong in a repository


def _make(db: sqlite3.Connection, file: Path, tables: str, columns: dict[str, dict[str, str]]) -> None:
    if os.name != "nt":
        file.chmod(0o600)
    until = time.monotonic() + _WAIT
    while True:
        try:
            _prepare(db, tables, columns)
            return
        except sqlite3.OperationalError as error:
            # SQLite does not wait by itself while another program changes the mode of the file.
            if "locked" not in str(error) or time.monotonic() > until:
                raise
            if db.in_transaction:
                db.rollback()
            time.sleep(0.02)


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


def begin(db: sqlite3.Connection, *parts: tuple[str, ...]) -> None:
    """Start to write. Nobody else writes to the same parts meanwhile; with a file, nobody writes at all."""
    if parts and not isinstance(db, sqlite3.Connection):
        db.begin(*parts)  # the one for Postgres
    else:
        db.execute("begin immediate")


def _postgres(store: str, tables: str, columns: dict[str, dict[str, str]] | None = None) -> Any:
    from .postgres import open_postgres

    s = settings()
    return open_postgres(s.database, s.schema, s.connections, store, tables, columns)


def open_marks(address: str, tables: str) -> Any:
    """A second Postgres for what has to be outside of the first one."""
    from .postgres import open_postgres

    return open_postgres(address, "surefoot_marks", 4, "marks", tables)


# -- files stay open while something runs ----------------------------------
#
# SQLite tidies up whenever the last connection to a file is closed, and that takes longer than all the rest.

_open_ones: dict[Path, tuple[sqlite3.Connection, set[str]]] = {}
_running, _pid = 0, 0
_lock = threading.Lock()


@contextmanager
def at_work() -> Iterator[None]:
    """Around every run."""
    global _running, _pid
    with _lock:
        if _pid != os.getpid():  # a fork must not use, and not close, what belongs to the program before it
            _pid, _running = os.getpid(), 0
            _left_alone.append(dict(_open_ones))
            _open_ones.clear()
        _running += 1
    try:
        yield
    finally:
        with _lock:
            _running -= 1
            if not _running and _open_ones:
                # Another run may begin in a moment, and closing takes some milliseconds.
                timer = threading.Timer(_LINGER, let_go)
                timer.daemon = True
                timer.start()


_LINGER = 1.0  # seconds
_left_alone: list[Any] = []


def let_go() -> None:
    """Close the files now, if nothing runs."""
    with _lock:
        if not _running and _pid == os.getpid():
            for db, _ in _open_ones.values():
                db.close()
            _open_ones.clear()


atexit.register(let_go)


def _anchored(file: Path, tables: str) -> bool:
    with _lock:
        if not _running or _pid != os.getpid() or file not in _open_ones:
            return False
        if file.exists():
            return tables in _open_ones[file][1]
        _open_ones.pop(file)[0].close()  # somebody has deleted it
        return False


def _anchor(file: Path, tables: str) -> None:
    with _lock:
        if not _running or _pid != os.getpid():
            return
        if file not in _open_ones:
            db = sqlite3.connect(file, timeout=_WAIT, check_same_thread=False)
            db.execute("select 1 from sqlite_master").fetchone()  # only now is the file open
            _open_ones[file] = db, set()
        _open_ones[file][1].add(tables)


# -- which tables are where ------------------------------------------------


def tables_of(more: Iterable[Path] = ()) -> dict[str, list[Path]]:
    """Every store by the tables that it has."""
    folder, found = Path(settings().path), dict[str, list[Path]]()
    files = [*sorted(folder.glob("*.db")), *more]
    if settings().database:
        from .postgres import tables_in

        s = settings()
        for table in tables_in(s.database, s.schema, s.connections):
            found[table] = [folder / f"{_HOMES.get(table, table)}.db"]
        files = [*sorted(local_folder().glob("knowledge-*.db")), *more]
    for file in files:
        with closing(sqlite3.connect(file, timeout=_WAIT)) as db:
            for (table,) in db.execute("select name from sqlite_master where type = 'table'"):
                found.setdefault(table, []).append(file)
    return found


_HOMES = {
    "cases": "approvals", "events": "runs", "notes": "memory", "used": "limits", "stops": "stop", "log": "audit",
    "people": "audit", "kept": "journal", "kept_calls": "journal", "kept_messages": "journal", "renewing": "wallet",
    "jobs": "queue", "schedules": "queue", "letters": "queue", "questions": "batches",
    "desk": "chats", "said": "chats", "bots": "channels", "inbox": "channels", "outbox": "channels",
    "seen": "channels", "joined": "channels",
}  # fmt: skip


def rows_of(file: Path) -> sqlite3.Connection:
    """For reading rows by name, without making anything."""
    db: sqlite3.Connection
    if shared(file):
        db = _postgres(file.stem, "")
    else:
        db = sqlite3.connect(f"{file.absolute().as_uri()}?mode=ro", uri=True, timeout=_WAIT)
    db.row_factory = sqlite3.Row
    return db


# -- whole files -----------------------------------------------------------


def local_folder() -> Path:
    """A folder on this computer for what can be made again. In the cloud, the program may not be allowed to write."""
    folder = Path(settings().path)
    try:
        _prepare_folder(folder)
        if os.access(folder, os.W_OK):
            return folder
    except OSError:
        pass
    folder = Path(tempfile.gettempdir()) / f"surefoot-{os.getuid() if hasattr(os, 'getuid') else 'user'}"
    folder.mkdir(mode=0o700, exist_ok=True)
    if hasattr(os, "getuid") and folder.stat().st_uid != os.getuid():
        raise SurefootError(f"{folder} belongs to somebody else.")
    return folder


class SharedFile:
    """A file in Postgres that can be used like a path, as far as it is needed."""

    def __init__(self, name: str) -> None:
        self.name, self.suffix = name, Path(name).suffix

    def read_bytes(self) -> bytes:
        with closing(_postgres("files", _FILES)) as db:
            rows = db.execute("select data from files where name = ? order by n", (self.name,)).fetchall()
        if not rows:
            raise FileNotFoundError(self.name)
        return b"".join(bytes(r[0]) for r in rows)

    def write_bytes(self, data: bytes) -> None:
        with closing(_postgres("files", _FILES)) as db, db:
            begin(db, ("files", self.name))
            db.execute("delete from files where name = ?", (self.name,))
            for n in range(0, max(1, len(data)), _PIECE):
                db.execute("insert into files values (?,?,?,?)", (self.name, n, time.time(), data[n : n + _PIECE]))

    def touch(self) -> bool:
        """False if it is not there."""
        with closing(_postgres("files", _FILES)) as db, db:
            return bool(db.execute("update files set used = ? where name = ?", (time.time(), self.name)).rowcount)

    def is_file(self) -> bool:
        with closing(_postgres("files", _FILES)) as db:
            return db.execute("select 1 from files where name = ? limit 1", (self.name,)).fetchone() is not None

    def unlink(self, missing_ok: bool = True) -> None:
        with closing(_postgres("files", _FILES)) as db, db:
            db.execute("delete from files where name = ?", (self.name,))


def file_of(database: Path, name: str) -> Any:
    """A picture or document that belongs to the runs in this store."""
    return SharedFile(name) if shared(database) else database.parent / "files" / name


def files_of(database: Path) -> list[Any]:
    if not shared(database):
        return sorted((database.parent / "files").glob("*"))
    with closing(_postgres("files", _FILES)) as db:
        return [SharedFile(r[0]) for r in db.execute("select distinct name from files order by name")]


def drop_old_files(database: Path, limit: float) -> None:
    """Delete those that nobody has used since then."""
    if shared(database):
        with closing(_postgres("files", _FILES)) as db, db:
            db.execute("delete from files where used <= ? and name not like 'knowledge-%'", (limit,))
        return
    for file in files_of(database):
        with contextlib.suppress(FileNotFoundError):
            if file.stat().st_mtime <= limit:
                file.unlink()


# -- small things that all programs need to share --------------------------


def thing(name: str) -> str | None:
    with closing(_postgres("things", _THINGS)) as db:
        row = db.execute("select value from things where name = ?", (name,)).fetchone()
    return None if row is None else str(row[0])


@contextmanager
def changing(name: str) -> Iterator[list[str | None]]:
    """Read it, and write what is in the list at the end. Nobody else changes it meanwhile."""
    with closing(_postgres("things", _THINGS)) as db, db:
        begin(db, ("things", name))
        row = db.execute("select value from things where name = ?", (name,)).fetchone()
        now = [None if row is None else str(row[0])]
        before = list(now)
        yield now
        if now != before:
            db.execute("insert or replace into things values (?,?)", (name, now[0]))
