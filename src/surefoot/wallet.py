"""Keep a key or token of every user, so that tools act with the rights of that user, not with those of your program."""

from __future__ import annotations

import json
import sqlite3
import time
from collections.abc import Callable
from contextlib import closing
from pathlib import Path
from typing import Any

from . import engine
from .database import open_database
from .errors import SurefootError
from .settings import settings
from .vault import seal, unseal

TABLES = """
create table if not exists wallet (user text, service text, kept text, changed real, primary key (user, service));
"""


def current_user() -> Any:
    """Who the agent works for, inside of a tool. It comes from ``agent.run(..., user=...)``, never from the model."""
    run = engine.current.get()
    return run.user if run else None


def name_of(user: Any) -> str:
    if user is None or isinstance(user, bool) or not isinstance(user, str | int) or not str(user).strip():
        raise SurefootError(f"A user must be a text or a number, not {user!r}.")
    return str(user)


class Wallet:
    """Keys and tokens of your users, encrypted like your own logins.

    ``wallet.put("ani", "crm", token)`` keeps one, and ``MCP(url, as_user=wallet.of("crm"))`` uses it.
    """

    def __init__(self, path: str | Path | None = None) -> None:
        self.path = path

    def _open(self) -> closing[sqlite3.Connection]:
        file = Path(self.path) if self.path else Path(settings().path) / "wallet.db"
        return closing(open_database(file, TABLES))

    def put(self, user: Any, service: str, token: str) -> None:
        if not token or not isinstance(token, str):
            raise SurefootError("A token must be a text.")
        who = name_of(user)
        # The names are inside, too, so that nobody can move a token to another user.
        kept = seal(json.dumps([who, service, token]))
        with self._open() as db, db:
            db.execute("insert or replace into wallet values (?,?,?,?)", (who, service, kept, time.time()))

    def get(self, user: Any, service: str) -> str | None:
        who = name_of(user)
        with self._open() as db:
            row = db.execute("select kept from wallet where user = ? and service = ?", (who, service)).fetchone()
        if row is None:
            return None
        found = json.loads(unseal(json.loads(row[0])))
        if found[:2] != [who, service]:
            raise SurefootError(f"The token of {who} for {service} belongs to somebody else. It is not used.")
        return str(found[2])

    def services(self, user: Any) -> list[str]:
        """For what there is a token of this user."""
        with self._open() as db:
            query = "select service from wallet where user = ? order by service"
            return [r[0] for r in db.execute(query, (name_of(user),))]

    def delete(self, user: Any, service: str = "") -> int:
        """Delete one token, or all of a user."""
        with self._open() as db:
            db.execute("pragma secure_delete=on")
            with db:
                query = "delete from wallet where user = ? and ? in ('', service)"
                count = db.execute(query, (name_of(user), service)).rowcount
            db.execute("pragma wal_checkpoint(truncate)")
            return count

    def of(self, service: str) -> Callable[[Any], str]:
        """For ``as_user=``: gets the user and returns the token."""

        def token(user: Any) -> str:
            found = self.get(user, service)
            if not found:
                raise SurefootError(f"{user} has not connected {service} yet.")
            return found

        return token
