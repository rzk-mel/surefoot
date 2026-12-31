"""Tools that write into your own database exactly once: `@tool(db=connect)`.

What the tool writes and the note that it was done are kept in the same moment, or not at all. So after a crash nobody
has to ask whether it was done.
"""

from __future__ import annotations

import asyncio
import functools
import hashlib
import inspect
import sys
import time
from collections.abc import Callable
from typing import Any

from .errors import SurefootError

TABLE = "create table if not exists surefoot_done (id varchar(64) primary key, result text, made float)"
_FIND = "select result from surefoot_done where id = {0}"
_BEGIN = "insert into surefoot_done (id, result, made) values ({0}, {1}, {2})"
_END = "update surefoot_done set result = {0} where id = {1}"
_OLD = "delete from surefoot_done where made < {0}"
_KEEP = 90 * 86_400  # seconds; unfinished runs are deleted after 30 days
_TRIES = (0.0, 0.5, 2.0)  # seconds before each look whether it was written, if the connection has died
_cleaned: dict[int, float] = {}


async def _get(value: Any) -> Any:
    return await value if inspect.isawaitable(value) else value


class _Yours:
    """The connection as the tool gets it. surefoot itself says when everything is written."""

    def __init__(self, db: Any) -> None:
        self.__dict__["_db"] = db

    def __getattr__(self, name: str) -> Any:
        if name in ("commit", "rollback", "close", "begin", "__enter__", "__aenter__"):
            raise SurefootError(f"A tool with db= does not call {name}() itself. surefoot writes all of it at the end.")
        return getattr(self._db, name)

    def __setattr__(self, name: str, value: Any) -> None:
        setattr(self._db, name, value)


class _Database:
    """One connection of sqlite3, psycopg, MySQL drivers and others like them, or a Session of SQLAlchemy."""

    def __init__(self, connect: Callable[[], Any]) -> None:
        self.connect = connect
        self.db: Any = None
        self.around: Any = None

    async def open(self) -> None:
        got = await _get(self.connect())
        if not hasattr(got, "commit"):  # a pool gives a connection for a while
            for enter in ("__aenter__", "__enter__"):
                if hasattr(got, enter):
                    self.around, got = got, await _get(getattr(got, enter)())
                    break
        if not hasattr(got, "commit") or not hasattr(got, "rollback"):
            raise SurefootError(
                "db= takes a function that returns a connection with commit() and rollback(), such as sqlite3, "
                "psycopg, aiosqlite or PyMySQL, or a Session of SQLAlchemy."
            )
        if getattr(got, "autocommit", None) is True:
            raise SurefootError("db= needs a connection without autocommit, so that all is written in the same moment.")
        homes = [c.__module__.partition(".")[0] for c in type(got).__mro__]  # it may be a class of your own on top
        known = ("sqlalchemy", *(h for h in homes if hasattr(sys.modules.get(h), "paramstyle")))
        self.db, self.kind = got, next((h for h in homes if h in known), homes[0])
        if self.kind in ("sqlite3", "aiosqlite") and not got.in_transaction:  # or it begins with the first change
            await _get(got.execute("begin immediate"))

    async def ask(self, query: str, *values: Any) -> Any:
        """Run one query, and return the first value of its first row if it has any."""
        if self.kind == "sqlalchemy":
            from sqlalchemy import text  # type: ignore[import-not-found, unused-ignore]

            names = [f"v{n}" for n in range(len(values))]
            query = query.format(*(f":{n}" for n in names))
            answer = await _get(self.db.execute(text(query), dict(zip(names, values, strict=True))))
            row = answer.first() if answer.returns_rows else None
            return row[0] if row else None
        style = getattr(sys.modules.get(self.kind), "paramstyle", "qmark")
        marks = [{"qmark": "?", "numeric": f":{n + 1}", "named": f":v{n}"}.get(style, "%s") for n in range(len(values))]
        given: Any = {f"v{n}": v for n, v in enumerate(values)} if style == "named" else values
        cursor = await _get(self.db.cursor())
        try:
            await _get(cursor.execute(query.format(*marks), given))
            row = await _get(cursor.fetchone()) if cursor.description else None
            return next(iter(row.values())) if isinstance(row, dict) else row[0] if row else None
        finally:
            await _get(cursor.close())

    async def end(self, what: str) -> None:
        await _get(getattr(self.db, what)())

    async def close(self) -> None:
        try:
            if self.around is not None:
                leave = "__aexit__" if hasattr(self.around, "__aexit__") else "__exit__"
                await _get(getattr(self.around, leave)(None, None, None))
            elif self.db is not None and hasattr(self.db, "close"):
                await _get(self.db.close())
        except Exception as error:  # all is written or taken back already
            del error


async def _find(database: _Database, key: str) -> Any:
    """What the call has returned if it was done. Makes the table if there is none."""
    try:
        return await database.ask(_FIND, key)
    except Exception as first:
        await database.end("rollback")
        try:
            await database.ask(TABLE)
            await database.end("commit")
        except Exception:
            raise SurefootError(f"db= needs a table, and it cannot be made here. Make it once: {TABLE}") from first
        await database.close()
        await database.open()
        return await database.ask(_FIND, key)


async def _once(function: Callable[..., Any], connect: Callable[[], Any], timeout: float | None, key: str,
                given: tuple[Any, ...], named: dict[str, Any]) -> Any:  # fmt: skip
    from .journal import dumps, loads

    until = time.monotonic() + timeout if timeout else None
    database = _Database(connect)
    try:
        await database.open()
        if key:
            if (kept := await _find(database, key)) is not None:
                await database.end("rollback")
                return loads(kept)
            try:  # first, so that another program with the same call waits here
                await database.ask(_BEGIN, key, "null", time.time())
            except Exception:
                await database.end("rollback")
                if (kept := await _find(database, key)) is not None:
                    return loads(kept)
                raise
        try:
            value = await _get(function(_Yours(database.db), *given, **named))
            if key:
                await database.ask(_END, dumps(value), key)
            if until and time.monotonic() > until:  # the agent has given up on it, so it must not be done
                raise TimeoutError(f"no answer within {timeout:g} seconds")
        except BaseException:
            await database.end("rollback")
            raise
        try:
            await database.end("commit")
        except Exception as error:
            if not key:
                raise
            await database.close()
            if await _was_written(connect, key):
                return value
            raise error from None
    finally:
        await database.close()
    if key and time.monotonic() - _cleaned.get(id(connect), float("-inf")) > 86_400:
        _cleaned[id(connect)] = time.monotonic()
        await _clean(connect)
    return value


async def _was_written(connect: Callable[[], Any], key: str) -> bool:
    """The connection has died in the very moment of writing. The database knows whether it was written."""
    from .journal import NotKept

    for wait in _TRIES:
        # Sync tools are in a thread of their own, and there is no loop in which it could sleep.
        await asyncio.sleep(wait) if _in_loop() else time.sleep(wait)  # noqa: ASYNC251
        database = _Database(connect)
        try:
            await database.open()
            return await database.ask(_FIND, key) is not None
        except Exception as error:
            last = error
        finally:
            await database.close()
    raise NotKept(f"The database of a tool has gone away while it was writing: {last}")


async def _clean(connect: Callable[[], Any]) -> None:
    database = _Database(connect)
    try:
        await database.open()
        await database.ask(_OLD, time.time() - _KEEP)
        await database.end("commit")
    except Exception as error:  # the next one may work, and nothing depends on it
        del error
    finally:
        await database.close()


def _in_loop() -> bool:
    try:
        asyncio.get_running_loop()
    except RuntimeError:
        return False
    return True


def exactly_once(function: Callable[..., Any], connect: Callable[[], Any], timeout: float | None = None,
                 what: str = "tool") -> Callable[..., Any]:  # fmt: skip
    """The function without its first parameter ``db``, which comes from ``connect``."""
    if not callable(connect) or type(connect).__name__ == "Connection":  # one of sqlite3 can be called, too
        raise SurefootError('db= takes a function that opens a connection, such as lambda: sqlite3.connect("shop.db").')
    signature = inspect.signature(function)
    if next(iter(signature.parameters), "") != "db":
        raise SurefootError(f"With db=, the first parameter of the {what} has to be called db.")

    def key() -> str:
        from .journal import call_id

        try:
            return hashlib.sha256(call_id().encode()).hexdigest()
        except SurefootError:  # called from normal code
            return ""

    if inspect.iscoroutinefunction(function):

        @functools.wraps(function)
        async def work(*given: Any, **named: Any) -> Any:
            return await _once(function, connect, timeout, key(), given, named)
    else:

        @functools.wraps(function)
        def work(*given: Any, **named: Any) -> Any:
            # Nothing in it has to wait, because the connection is a normal one, so it runs through in this thread.
            going = _once(function, connect, timeout, key(), given, named)
            try:
                going.send(None)
            except StopIteration as over:
                return over.value
            except RuntimeError as error:
                if "event loop" not in str(error):
                    raise
            going.close()
            raise SurefootError(f"The connection in db= is an async one, so the {what} has to be `async def`, too.")

    work.__signature__ = signature.replace(parameters=list(signature.parameters.values())[1:])  # type: ignore[attr-defined]
    work.__annotations__ = {k: v for k, v in function.__annotations__.items() if k != "db"}
    return work
