"""Prove who somebody is: with a personal key, or with the login of a company (Google, Microsoft, Okta and others)."""

from __future__ import annotations

import asyncio
import base64
import hashlib
import hmac
import json
import re
import secrets
import sqlite3
import time
from collections.abc import Callable, Iterable
from contextlib import AbstractContextManager
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

from . import audit
from .errors import SurefootError
from .guard import guarded
from .loop import in_thread
from .settings import settings

TABLES = """
create table if not exists keys (
  id text primary key, person text, hash text, created real, expires real, used real, revoked real);
create index if not exists keys_person on keys (person);
"""
_LATE = 60  # seconds that two clocks may differ


class NotProven(SurefootError):
    """A key or a token does not show who somebody is."""


class Person(str):
    """A name that was proven. It works like a text, and ``how`` says what the proof was.

    Only ``verify()`` of ``Keys`` and ``CompanyLogin`` should make one.
    """

    __slots__ = ("how",)
    how: str

    def __new__(cls, name: str, how: str) -> Person:
        made = super().__new__(cls, name)
        made.how = how
        return made


class Identity:
    """Something that can tell who a proof belongs to."""

    def verify(self, proof: str) -> Person:
        """The person, or an error if the proof is not good."""
        from .loop import check_outside, submit

        check_outside("verify", "await identity.averify(...)")
        return submit(self.averify(proof)).result()

    async def averify(self, proof: str) -> Person:
        """verify() for async code."""
        raise NotImplementedError


class Keys(Identity):
    """Personal keys. ``surefoot key add budi`` makes one and shows it once; only its fingerprint is stored."""

    def __init__(self, path: str | Path | None = None) -> None:
        self.path = path

    def _open(self, write: bool = False) -> AbstractContextManager[sqlite3.Connection]:
        file = Path(self.path) if self.path else Path(settings().path) / "keys.db"
        return guarded(file, TABLES, ("keys",), write=write)

    def add(self, person: str, *, days: float | None = 365) -> str:
        """A new key for somebody. Give it to them safely, because it cannot be shown again."""
        person = person.strip()
        if not person:
            raise SurefootError("A key needs a name.")
        if days is not None and days <= 0:
            raise SurefootError("days must be more than 0, or None for a key without an end.")
        id, now = secrets.token_hex(6), time.time()
        key = f"sf_{id}_{secrets.token_urlsafe(32)}"
        ends = None if days is None else now + days * 86_400
        with self._open(write=True) as db:
            query = "insert into keys (id, person, hash, created, expires) values (?,?,?,?,?)"
            db.execute(query, (id, person, _print(key), now, ends))
        audit.write("key added", key=id, person=person, until=ends)
        return key

    async def averify(self, proof: str) -> Person:
        return await asyncio.to_thread(self._check, proof)

    def _check(self, proof: str) -> Person:
        found = re.fullmatch(r"sf_([0-9a-f]{12})_[\w-]{43}", str(proof).strip())
        wrong = NotProven("This key is not valid.")  # the same words in every case, so that nobody can learn from them
        if not found:
            raise wrong
        with self._open() as db:
            row = db.execute(
                "select person, hash, expires, revoked, used from keys where id = ?", (found[1],)
            ).fetchone()
            if row is None or not hmac.compare_digest(row[1], _print(found[0])):
                raise wrong
            if row[3] is not None or (row[2] is not None and time.time() >= row[2]):
                raise wrong
        if time.time() - (row[4] or 0) > 60:
            # Apart from reading, or two requests at the same moment get into each other's way.
            with self._open(write=True) as db:
                db.execute("update keys set used = ? where id = ?", (time.time(), found[1]))
        return Person(row[0], "key")

    def list(self) -> list[dict[str, Any]]:
        """All keys, without the secret part."""
        with self._open() as db:
            rows = db.execute("select id, person, created, expires, used, revoked from keys order by created")
            names = ("id", "person", "created", "expires", "used", "revoked")
            return [dict(zip(names, row, strict=True)) for row in rows]

    def revoke(self, who: str) -> int:
        """End a key by its id, or all keys of a person. Returns how many."""
        now = time.time()
        with self._open(write=True) as db:
            query = (
                "select id, person, hash, created, expires from keys where (id = ? or person = ?) and revoked is null"
            )
            ended = db.execute(query, (who, who)).fetchall()
            for row in ended:
                db.execute("update keys set revoked = ? where id = ?", (now, row[0]))
        for row in ended:
            audit.write("key revoked", key=row[0], person=row[1])
        return len(ended)

    aadd, alist, arevoke = in_thread(add), in_thread(list), in_thread(revoke)


def _print(key: str) -> str:
    # The secret part has 256 random bits, so a slow hash as for passwords would add nothing.
    return hashlib.sha256(key.encode()).hexdigest()


class CompanyLogin(Identity):
    """Checks the ID tokens that your app gets when somebody logs in with Google, Microsoft, Okta and others (OIDC).

    Args:
        issuer: The address of the login service: ``https://accounts.google.com``, or for Microsoft
            ``https://login.microsoftonline.com/<tenant id>/v2.0``.
        audience: The client id of your app there. A token for another app is refused.
        claim: Which part of the token is the name. ``email`` counts only if the service has confirmed it. For Microsoft
            use ``oid``, because people there can put any address into their e-mail field.
        allow: Decide yourself with all parts of the token, for example by the domain. It returns True or False.
    """

    def __init__(
        self,
        issuer: str,
        audience: str | Iterable[str],
        *,
        claim: str = "email",
        allow: Callable[[dict[str, Any]], bool] | None = None,
    ) -> None:
        self.issuer, self.claim, self.allow = issuer.rstrip("/"), claim, allow
        self.audience = {audience} if isinstance(audience, str) else set(audience)
        if not self.audience or "" in self.audience:
            raise SurefootError("CompanyLogin needs an audience: the client id of your app.")
        _secure(self.issuer)
        self._keys: dict[str, dict[str, Any]] = {}
        self._asked = 0.0

    async def averify(self, proof: str) -> Person:
        try:
            head, body, signature = str(proof).strip().split(".")
            header, claims = json.loads(_b64(head)), json.loads(_b64(body))
            sealed = _b64(signature)
            if not isinstance(header, dict) or not isinstance(claims, dict):
                raise ValueError
        except ValueError:
            raise NotProven("This is not a login token.") from None
        key = await self._key(header)
        await asyncio.to_thread(_check_signature, key, str(header.get("alg")), f"{head}.{body}".encode(), sealed)
        if str(claims.get("iss", "")).rstrip("/") != self.issuer:
            raise NotProven("This token comes from another login service.")
        given = claims.get("aud")
        audience = set(given) if isinstance(given, list) else {given}
        if not audience & self.audience or (len(audience) > 1 and claims.get("azp") not in self.audience):
            raise NotProven("This token was made for another app.")
        now, ends, starts = time.time(), claims.get("exp"), claims.get("nbf", 0)
        if not isinstance(ends, int | float) or now > ends + _LATE:
            raise NotProven("This login is over. Log in again.")
        if not isinstance(starts, int | float) or now < starts - _LATE:
            raise NotProven("This token is not valid yet.")
        name = claims.get(self.claim)
        if not isinstance(name, str) or not name.strip():
            raise NotProven(f"This token has no {self.claim}.")
        if self.claim == "email" and claims.get("email_verified") not in (True, "true"):
            raise NotProven("The login service has not confirmed this e-mail address. For Microsoft, use claim='oid'.")
        if self.allow and self.allow(claims) is not True:
            raise NotProven(f"{name} may not log in here.")
        return Person(name.strip(), self.issuer)

    async def _key(self, header: dict[str, Any]) -> dict[str, Any]:
        """The public key for a token. Services change them, so an unknown one is looked up, but not all the time."""
        id = str(header.get("kid", ""))
        old = time.monotonic() - self._asked
        if not self._asked or old > 3600 or (id not in self._keys and old > 30):
            about = await self._get(f"{self.issuer}/.well-known/openid-configuration")
            if str(about.get("issuer", "")).rstrip("/") != self.issuer:
                raise SurefootError(f"The login service calls itself {about.get('issuer')!r}, not {self.issuer!r}.")
            found = await self._get(_secure(str(about.get("jwks_uri", ""))))
            self._keys = {str(k.get("kid", "")): k for k in found.get("keys", ()) if k.get("use", "sig") == "sig"}
            self._asked = time.monotonic()
        if id not in self._keys:
            raise NotProven("The login service does not know the key of this token.")
        return self._keys[id]

    @staticmethod
    async def _get(address: str) -> dict[str, Any]:
        import httpx

        from .models.base import _client

        try:
            answer = await _client().get(address, timeout=15)
            answer.raise_for_status()
            return dict(answer.json())
        except (httpx.HTTPError, ValueError, TypeError) as error:
            raise SurefootError(f"The login service cannot be reached: {error!r}") from None


def _secure(address: str) -> str:
    parts = urlsplit(address)
    if parts.scheme != "https" and parts.hostname not in ("localhost", "127.0.0.1"):
        raise SurefootError(f"A login service must have an https address, not {address!r}.")
    return address


def _b64(text: str) -> bytes:
    return base64.b64decode(text + "=" * (-len(text) % 4), altchars=b"-_", validate=True)


def _check_signature(key: dict[str, Any], algorithm: str, data: bytes, signature: bytes) -> None:
    """Only signatures with a public key. The kind of the key decides, not only what the token says."""
    try:
        from cryptography.exceptions import InvalidSignature
        from cryptography.hazmat.primitives.asymmetric import ec, padding, rsa
        from cryptography.hazmat.primitives.asymmetric.utils import encode_dss_signature
        from cryptography.hazmat.primitives.hashes import SHA256
    except ImportError:
        raise SurefootError("Login tokens need one more package: pip install cryptography") from None

    def number(name: str) -> int:
        return int.from_bytes(_b64(str(key[name])), "big")

    try:
        if algorithm == "RS256" and key.get("kty") == "RSA":
            if (size := number("n")).bit_length() < 2048:
                raise NotProven("The key of the login service is too short.")
            rsa.RSAPublicNumbers(number("e"), size).public_key().verify(signature, data, padding.PKCS1v15(), SHA256())
        elif algorithm == "ES256" and key.get("kty") == "EC" and key.get("crv") == "P-256" and len(signature) == 64:
            pair = encode_dss_signature(int.from_bytes(signature[:32], "big"), int.from_bytes(signature[32:], "big"))
            ec.EllipticCurvePublicNumbers(number("x"), number("y"), ec.SECP256R1()).public_key().verify(
                pair, data, ec.ECDSA(SHA256())
            )
        else:
            raise NotProven(f"Tokens signed with {algorithm!r} are not accepted.")
    except (InvalidSignature, KeyError, ValueError):
        raise NotProven("The signature of this token is wrong.") from None
