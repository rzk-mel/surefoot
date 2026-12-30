"""The record of everything that agents do.

Runs append events to a queue, and one thread writes them to SQLite. A run
never waits for the disk. Logs, traces, costs and the dev page all read this.
"""

from __future__ import annotations

import atexit
import json
import os
import queue
import re
import secrets
import sqlite3
import threading
import time
import warnings
from collections.abc import Callable, Iterable
from pathlib import Path
from typing import Any

from .database import drop_old_files, exists, file_of, open_database, rows_of, shared
from .schema import plain
from .settings import environment, settings

_TABLES = """
create table if not exists runs (
  id text primary key, parent text, kind text, name text, env text, model text, status text, started real, ended real,
  input text, output text, tokens_in integer, tokens_out integer, tokens_cached integer, cost real, error text,
  tokens_written integer, saved real, units text, user text);
create table if not exists events (
  id integer primary key, run text, at real, seconds real, kind text, name text, data text);
create index if not exists events_run on events (run);
create index if not exists runs_parent on runs (parent, started);
"""
Item = tuple[str, tuple[Any, ...]]
_RUN_COLUMNS = 20
_LATER = {"tokens_written": "integer", "saved": "real", "units": "text", "user": "text"}
_INSERT_RUN = f"insert or replace into runs values ({','.join('?' * _RUN_COLUMNS)})"  # noqa: S608
_INSERT_EVENT = "insert into events (run, at, seconds, kind, name, data) values (?,?,?,?,?,?)"
_listeners: list[Callable[[dict[str, Any]], None]] = []


_last = (0, 0)  # the millisecond of the newest id, and how many ids it has had before
_ids = threading.Lock()


def new_id() -> str:
    """Sorts by time, and by order within one millisecond."""
    global _last
    with _ids:
        now = max(time.time_ns() // 1_000_000, _last[0])  # a clock can be set back
        _last = (now, _last[1] + 1 if now == _last[0] else 0)
        return f"{now:011x}{_last[1]:03x}{secrets.token_hex(4)}"


def on_event(listener: Callable[[dict[str, Any]], None]) -> Callable[[dict[str, Any]], None]:
    """Call a function with every event, for example to forward it to another system. Runs in the writer thread."""
    _listeners.append(listener)
    return listener


def _dump(value: Any) -> str:
    return value if isinstance(value, str) else json.dumps(value, ensure_ascii=False, default=plain)


class Recorder:
    """Writes events in the background."""

    def __init__(self, folder: Path) -> None:
        self.folder, self.queue = folder, queue.SimpleQueue[Any]()
        self.failed, self.shared = False, shared(folder / "runs.db")
        self.thread = threading.Thread(target=self._work, name="surefoot-record", daemon=True)
        self.thread.start()

    def _open(self) -> sqlite3.Connection:
        return open_database(self.folder / "runs.db", _TABLES, {"runs": _LATER})

    def _work(self) -> None:
        db: sqlite3.Connection | None = None
        while True:
            batch = [self.queue.get()]
            if not isinstance(batch[0], threading.Event):
                time.sleep(0.02)  # let more events arrive, so that they share one commit
            while not self.queue.empty():
                batch.append(self.queue.get())
            waiting = [b for b in batch if isinstance(b, threading.Event)]
            items = [b for b in batch if not isinstance(b, threading.Event)]
            try:
                if items and not self.failed:
                    db = db or self._open()
                    self._write(db, items)
                    if self.shared:  # others need the connection, too
                        db.close()
                        db = None
            except Exception as error:  # whatever it is, this thread must live, because others wait for it
                if self.shared and db:
                    db.close()
                    db = None
                self.failed = not self.shared  # a server comes back, a full disk does not
                what = "lost some lines of its record" if self.shared else "stopped recording"
                warnings.warn(f"surefoot {what}: {error}", stacklevel=1)
            for event in waiting:
                event.set()

    def _write(self, db: sqlite3.Connection, items: Iterable[Item]) -> None:
        with db:
            for kind, row in items:
                if kind == "run":
                    values = [*row[:9], *(None if v is None else _dump(v) for v in row[9:11]), *row[11:]]
                    db.execute(_INSERT_RUN, values)
                elif kind == "file":
                    self._store(*row)
                else:
                    run, at, seconds, name, title, data = row
                    text = _dump(data)
                    db.execute(_INSERT_EVENT, (run, at, seconds, name, title, text))
                    for listener in _listeners:
                        try:
                            listener(
                                {
                                    "run": run,
                                    "at": at,
                                    "seconds": seconds,
                                    "kind": name,
                                    "name": title,
                                    "data": data,
                                }
                            )
                        except Exception as error:
                            warnings.warn(f"an on_event listener failed: {error!r}", stacklevel=1)

    def _store(self, key: str, data: bytes) -> None:
        file = file_of(self.folder / "runs.db", key)
        if self.shared:
            if not file.touch():
                file.write_bytes(data)
            return
        file.parent.mkdir(exist_ok=True)
        if file.exists():
            file.touch()  # clear() goes by the time of the last use
            return
        file.write_bytes(data)
        if os.name != "nt":
            file.chmod(0o600)


def stored_file(key: str) -> bytes | None:
    """A picture or document that a run used."""
    flush()
    if not re.fullmatch(r"[0-9a-f]{32}\.[a-z]{3}", key):
        return None
    file = file_of(Path(settings().path) / "runs.db", key)
    return file.read_bytes() if file.is_file() else None


_recorders: dict[tuple[int, str], Recorder] = {}
_lock = threading.Lock()


def recorder() -> Recorder | None:
    if settings().record == "off":
        return None
    key = (os.getpid(), f"{settings().path} {settings().database} {settings().schema}")
    if key not in _recorders:
        with _lock:
            if key not in _recorders:
                _recorders[key] = Recorder(Path(settings().path))
    return _recorders[key]


def flush(timeout: float = 5) -> None:
    """Wait until everything so far is on disk."""
    marks = []
    for (pid, _), r in list(_recorders.items()):
        if pid == os.getpid():
            mark = threading.Event()
            r.queue.put(mark)
            marks.append(mark)
    for mark in marks:
        mark.wait(timeout)


atexit.register(flush)


def connect() -> sqlite3.Connection | None:
    """The record for reading, or None if there is none yet."""
    flush()
    file = Path(settings().path) / "runs.db"
    if not exists(file):
        return None
    if shared(file):
        open_database(file, _TABLES, {"runs": _LATER}).close()  # it may be the first time
    return rows_of(file)


def _run(row: sqlite3.Row) -> dict[str, Any]:
    made = dict(row)
    made["units"] = json.loads(made.get("units") or "{}")
    return made


def list_runs(limit: int = 50, before: str = "", search: str = "", parent: str = "") -> list[dict[str, Any]]:
    """Newest first. Only top-level runs, unless a parent is given."""
    db = connect()
    if db is None:
        return []
    query = "select * from runs where parent = ? and (? = '' or id < ?)"
    values: list[Any] = [parent, before, before]
    if search:
        query += " and (instr(lower(input), ?) or instr(lower(output), ?) or instr(lower(name), ?))"
        values += [search.lower()] * 3
    try:
        return [_run(r) for r in db.execute(f"{query} order by id desc limit ?", [*values, limit])]
    finally:
        db.close()


def get_run(run_id: str) -> dict[str, Any] | None:
    """One run with its events and the runs inside it. A unique start of the id is enough."""
    db = connect()
    if db is None:
        return None
    try:
        rows = db.execute("select * from runs where substr(id, 1, ?) = ? limit 2", (len(run_id), run_id)).fetchall()
        return _tree(db, _run(rows[0])) if len(rows) == 1 else None
    finally:
        db.close()


def _tree(db: sqlite3.Connection, run: dict[str, Any]) -> dict[str, Any]:
    events = db.execute("select * from events where run = ? order by id", (run["id"],))
    run["events"] = [{**dict(e), "data": json.loads(e["data"])} for e in events]
    children = db.execute("select * from runs where parent = ? order by id", (run["id"],)).fetchall()
    run["runs"] = [_tree(db, _run(c)) for c in children]
    return run


def clear(older_than_days: float = 0) -> int:
    """Delete recorded runs. Returns how many."""
    db = connect()
    if db is None:
        return 0
    db.close()
    file = Path(settings().path) / "runs.db"
    db = open_database(file, _TABLES, {"runs": _LATER})
    try:
        with db:
            limit = time.time() - older_than_days * 86400
            db.execute("delete from events where run in (select id from runs where started <= ?)", (limit,))
            count = db.execute("delete from runs where started <= ?", (limit,)).rowcount
        db.execute("vacuum")
        drop_old_files(file, limit)
        return count
    finally:
        db.close()


def run_row(run: Any) -> Item:
    """The summary row of a run."""
    keep = settings().record == "full"
    u = run.usage
    return "run", (
        run.id, run.parent, run.kind, run.name, environment(), run.model_name, run.status, run.started, run.ended,
        run.input if keep else None, run.shown_output if keep else None, u.input, u.output, u.cached,
        run.cost, run.error, u.cache_write + u.cache_write_long, run.saved, json.dumps(u.units) if u.units else None,
        str(run.user) if keep and isinstance(run.user, str | int) else None,
    )  # fmt: skip
