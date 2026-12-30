"""Keep a key or token of every user, so that tools act with the rights of that user, not with those of your program."""

from __future__ import annotations

import asyncio
import json
import sqlite3
import time
from collections.abc import Awaitable, Callable
from contextlib import closing
from pathlib import Path
from typing import Any

from . import engine
from .database import begin, open_database
from .errors import SurefootError
from .loop import in_thread
from .record import new_id
from .settings import settings
from .vault import seal, unseal

TABLES = """
create table if not exists wallet (user text, service text, kept text, changed real, primary key (user, service));
create table if not exists renewing (user text, service text, id text, until real, primary key (user, service));
"""
_EARLY = 60  # seconds before the end at which a token is renewed
_PATIENCE = 45  # seconds that a renewal can take, before somebody else tries it
Renew = Callable[[str], dict[str, Any] | Awaitable[dict[str, Any]]]


def current_user() -> Any:
    """Who the agent works for, inside of a tool. It comes from ``agent.run(..., user=...)``, never from the model."""
    run = engine.current.get()
    return run.user if run else None


def name_of(user: Any) -> str:
    if user is None or isinstance(user, bool) or not isinstance(user, str | int) or not str(user).strip():
        raise SurefootError(f"A user must be a text or a number, not {user!r}.")
    return str(user)


class OAuth:
    """How the tokens of a service are renewed: ``wallet.of("crm", renew=OAuth(address, client_id="..."))``.

    Args:
        address: The token endpoint of the service, such as ``https://crm.example.com/oauth/token``.
        client_id: The name of your app there.
        client_secret: The name of the environment variable with its secret, if it has one.
        in_body: Send the secret in the form, for services that do not take it as a header.
    """

    def __init__(self, address: str, *, client_id: str, client_secret: str = "", in_body: bool = False) -> None:
        from .login import _safe

        self.address, self.client_id, self.in_body = _safe(address, address), client_id, in_body
        self._secret = client_secret

    async def __call__(self, refresh: str) -> dict[str, Any]:
        from .login import _NotAllowed, _token
        from .outside import secret

        client = {"client_id": self.client_id, "token_endpoint": self.address}
        if self._secret:
            client["client_secret"] = secret(f"${self._secret}")
        if self.in_body:
            client["auth_method"] = "client_secret_post"
        try:
            return await _token(client, {"grant_type": "refresh_token", "refresh_token": refresh})
        except _NotAllowed as error:
            raise Ended(str(error)) from None


class Ended(SurefootError):
    """The service does not renew this token any more, so the user has to connect it again."""


class Wallet:
    """Keys and tokens of your users, encrypted like your own logins.

    ``wallet.put("ani", "crm", token)`` keeps one, and ``MCP(url, as_user=wallet.of("crm"))`` uses it.
    """

    def __init__(self, path: str | Path | None = None) -> None:
        self.path = path

    def _open(self) -> closing[sqlite3.Connection]:
        file = Path(self.path) if self.path else Path(settings().path) / "wallet.db"
        return closing(open_database(file, TABLES))

    # -- keeping -----------------------------------------------------------

    def put(self, user: Any, service: str, token: str | dict[str, Any], *, refresh: str = "",
            expires_in: float | None = None) -> None:  # fmt: skip
        """Keep a token. It can also be the whole answer of the service, with ``access_token`` and the rest.

        ``refresh`` is the refresh token, and ``expires_in`` says after how many seconds the token ends.
        """
        kept: dict[str, Any] = _answer(token) if isinstance(token, dict) else {"token": token, "refresh": refresh}
        if not isinstance(token, dict) and expires_in is not None:
            kept["ends"] = time.time() + float(expires_in)
        if not kept["token"] or not isinstance(kept["token"], str):
            raise SurefootError("A token must be a text.")
        self._put(name_of(user), service, kept)

    def _put(self, who: str, service: str, kept: dict[str, Any], only_if_there: bool = False) -> bool:
        # The names are inside, too, so that nobody can move a token to another user.
        text = seal(json.dumps([who, service, kept]))
        with self._open() as db, db:
            if only_if_there:
                query = "update wallet set kept = ?, changed = ? where user = ? and service = ?"
                return db.execute(query, (text, time.time(), who, service)).rowcount == 1
            db.execute("insert or replace into wallet values (?,?,?,?)", (who, service, text, time.time()))
            return True

    def _look(self, who: str, service: str) -> dict[str, Any] | None:
        with self._open() as db:
            row = db.execute("select kept from wallet where user = ? and service = ?", (who, service)).fetchone()
        if row is None:
            return None
        found = json.loads(unseal(json.loads(row[0])))
        if found[:2] != [who, service]:
            raise SurefootError(f"The token of {who} for {service} belongs to somebody else. It is not used.")
        return found[2] if isinstance(found[2], dict) else {"token": found[2]}  # from before tokens were renewed

    def get(self, user: Any, service: str) -> str | None:
        """The token as it was kept, also if it has ended."""
        found = self._look(name_of(user), service)
        return str(found["token"]) if found else None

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
                db.execute("delete from renewing where user = ? and ? in ('', service)", (name_of(user), service))
            db.execute("pragma wal_checkpoint(truncate)")
            return count

    aput, aget = in_thread(put), in_thread(get)
    aservices, adelete = in_thread(services), in_thread(delete)

    # -- using -------------------------------------------------------------

    def of(self, service: str, *, renew: Renew | None = None) -> Callable[..., Awaitable[str]]:
        """For ``as_user=``: gets the user and returns the token.

        ``renew`` gets a new one shortly before the old one ends, and once if the service refuses it: ``OAuth(...)``, or
        a function that gets the refresh token and returns the answer of the service.
        """

        async def token(user: Any, refused: str = "") -> str:
            who = name_of(user)
            again = f"{who} has to connect {service} again"
            found = await asyncio.to_thread(self._look, who, service)
            if not found:
                raise SurefootError(f"{who} has not connected {service} yet.")
            ended = found.get("ends", float("inf")) < time.time() + _EARLY
            if not ended and found["token"] != refused:
                return str(found["token"])
            if renew is None or not found.get("refresh"):
                if found.get("ends", float("inf")) > time.time() and found["token"] != refused:
                    return str(found["token"])  # it still works for some seconds
                raise SurefootError(f"The token of {who} for {service} has ended, so {again}.")
            try:
                return await self._renew(who, service, str(found["token"]), renew)
            except Ended as error:
                raise SurefootError(
                    f"The token of {who} for {service} cannot be renewed ({error}), so {again}."
                ) from None

        return token

    async def _renew(self, who: str, service: str, old: str, renew: Renew) -> str:
        """Get a new token. Only one program at a time, because most services accept a refresh token only once."""
        mine = new_id()
        until = time.monotonic() + 2 * _PATIENCE
        while not await asyncio.to_thread(self._claim, who, service, mine):
            if time.monotonic() > until:
                raise SurefootError(f"The token of {who} for {service} is being renewed, and that does not end.")
            await asyncio.sleep(0.1)
        try:
            found = await asyncio.to_thread(self._look, who, service)
            if not found:
                raise SurefootError(f"{who} has not connected {service} yet.")
            if found["token"] != old:
                return str(found["token"])  # somebody else was faster
            answer: Any = renew(str(found["refresh"]))
            if not isinstance(answer, dict):
                answer = await asyncio.wait_for(answer, _PATIENCE - 5)
            new = {**found, **{k: v for k, v in _answer(answer).items() if v}}
            if "ends" not in _answer(answer):
                new.pop("ends", None)
            # The old refresh token may be used up already, so nothing may stop this.
            if not await asyncio.shield(asyncio.to_thread(self._put, who, service, new, True)):
                raise SurefootError(f"{who} has disconnected {service} a moment ago.")
            return str(new["token"])
        finally:
            await asyncio.shield(asyncio.to_thread(self._release, who, service, mine))

    def _claim(self, who: str, service: str, mine: str) -> bool:
        now = time.time()
        with self._open() as db, db:
            begin(db, ("renewing", who, service))
            row = db.execute("select until from renewing where user = ? and service = ?", (who, service)).fetchone()
            if row and row[0] > now:
                return False
            db.execute("insert or replace into renewing values (?,?,?,?)", (who, service, mine, now + _PATIENCE))
            return True

    def _release(self, who: str, service: str, mine: str) -> None:
        with self._open() as db, db:
            db.execute("delete from renewing where user = ? and service = ? and id = ?", (who, service, mine))


def _answer(given: dict[str, Any]) -> dict[str, Any]:
    """The answer of a token endpoint in the form that is kept."""
    token = given.get("access_token")
    if not token or not isinstance(token, str) or str(given.get("token_type", "bearer")).lower() != "bearer":
        raise SurefootError("The service gave no access_token that can be used.")
    made: dict[str, Any] = {"token": token, "refresh": str(given.get("refresh_token") or "")}
    if given.get("expires_in"):
        made["ends"] = time.time() + float(given["expires_in"])
    return made
