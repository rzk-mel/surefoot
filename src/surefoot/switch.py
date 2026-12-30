"""The emergency stop: one command ends all runs of all programs that share the folder, and lets no new ones begin."""

from __future__ import annotations

import asyncio
import json
import os
import sqlite3
import time
from pathlib import Path
from typing import Any

from . import audit
from .errors import SurefootError
from .guard import guarded, secret
from .record import new_id
from .settings import settings

TABLES = "create table if not exists stops (id text primary key, agent text, tool text, reason text, by text);"
_BLIND = 30.0  # seconds without an answer of the database after which everything stops
LOOK = 1.0  # seconds between two looks while a run is waiting for something


class Stopped(SurefootError):
    """Somebody has pressed the emergency stop."""


def rules() -> list[dict[str, Any]]:
    """What is stopped now, oldest first."""
    found = {r["file"]: r for r in [*_kept(), *_files()]}
    return [found[name] for name in sorted(found)]


_seen: tuple[float, str, list[dict[str, Any]]] = (0, "", [])


def _kept() -> list[dict[str, Any]]:
    """With a secret, stops are also in a sealed list, so that it is not enough to delete their files.

    It is looked at once per second at most, because every tool asks.
    """
    global _seen
    if not secret() and not settings().database:
        return []
    at, path, found = _seen
    if path == settings().path and time.monotonic() - at < LOOK:
        return found
    try:
        audit.check_end()
        with guarded(_list(), TABLES, ("stops",)) as db:
            rows = db.execute("select id, agent, tool, reason, by from stops order by id").fetchall()
        found = [dict(zip(("file", "agent", "tool", "reason", "by"), row, strict=True)) for row in rows]
    except (SurefootError, OSError, sqlite3.Error) as error:
        if isinstance(error, sqlite3.Error) and at and time.monotonic() - at < _BLIND:
            return found  # the server of the database is away for a moment
        # Then nobody can know whether there was a stop.
        found = [{"agent": "", "tool": "", "reason": str(error), "by": "", "file": "STOP"}]
    _seen = (time.monotonic(), settings().path, found)
    return found


def _list() -> Path:
    return Path(settings().path) / "stop.db"


def _files() -> list[dict[str, Any]]:
    found = []
    try:
        names = sorted(n for n in os.listdir(settings().path) if n == "STOP" or n.startswith("STOP-"))
    except (FileNotFoundError, NotADirectoryError):
        return []
    except OSError as error:  # nobody can know whether there is a stop
        why = f"{settings().path} cannot be read ({error})"
        return [{"agent": "", "tool": "", "reason": why, "by": "", "file": "STOP"}]
    for name in names:
        rule = {"agent": "", "tool": "", "reason": "", "by": "", "file": name}
        try:
            given = json.loads((Path(settings().path) / name).read_text("utf-8"))
            rule |= {k: str(given[k]) for k in ("agent", "tool", "reason", "by")}
        except FileNotFoundError:
            continue  # taken away a moment ago
        except (OSError, ValueError, KeyError, TypeError):
            pass  # somebody has made an empty file in a hurry, and that has to stop everything
        found.append(rule)
    return found


def _change(query: str, values: tuple[str, ...]) -> None:
    global _seen
    if secret() or settings().database:
        with guarded(_list(), TABLES, ("stops",), write=True) as db:
            db.execute(query, values)
        _seen = (0, "", [])


def stopped(agent: str = "", tool: str = "") -> str:
    """Why this agent, or this tool of it, must not run now. Empty if it may."""
    for r in rules():
        if r["agent"] in ("", agent) and r["tool"] in ("", tool):
            what = f"{r['tool']} was" if r["tool"] else f"{r['agent']} was" if r["agent"] else "everything was"
            by, why = f" by {r['by']}" if r["by"] else "", f": {r['reason']}" if r["reason"] else ""
            return f"{what} stopped{by}{why}"
    return ""


async def astopped(agent: str = "", tool: str = "") -> str:
    """stopped() that does not hold up other runs while it asks a server."""
    if settings().database:
        return await asyncio.to_thread(stopped, agent, tool)
    return stopped(agent, tool)


def stop(*, agent: str = "", tool: str = "", reason: str = "", by: str = "") -> None:
    """Stop everything, one agent, or one tool, at once and until ``resume()``."""
    name = f"STOP-{new_id()}"
    if not settings().database:
        folder = Path(settings().path)
        folder.mkdir(parents=True, exist_ok=True)
        new = folder / f"new-{name}"
        rule = {"agent": agent, "tool": tool, "reason": reason, "by": by}
        new.write_text(json.dumps(rule, ensure_ascii=False), "utf-8")
        new.replace(folder / name)
    _change("insert into stops values (?,?,?,?,?)", (name, agent, tool, reason, by))
    audit.write("stop", by, agent=agent, tool=tool, reason=reason)


def resume(*, by: str = "") -> int:
    """Let everything run again. Returns how many stops were taken away."""
    found = rules()
    for r in found:
        (Path(settings().path) / r["file"]).unlink(missing_ok=True)
    if found:
        _change("delete from stops", ())
        audit.write("resume", by)
    return len(found)
