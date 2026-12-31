"""Other services say that something has happened, and an agent does something about it: ``agent.on("stripe", ...)``.

Each service proves with a secret that it is the one. What it sends becomes a job, so nothing is lost if the server
dies, and the same event twice makes only one job.
"""

from __future__ import annotations

import asyncio
import base64
import binascii
import hashlib
import hmac
import inspect
import json
import os
import time
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass, field
from fnmatch import fnmatchcase
from typing import TYPE_CHECKING, Any
from urllib.parse import parse_qsl

from .errors import SurefootError
from .outside import plain_name

if TYPE_CHECKING:
    from .agent import Runnable

_LATE = 300  # seconds between the time in a signature and now, more is a copy of an old one
BODY = 5_000_000  # bytes of an event


class Forged(SurefootError):
    """The event does not come from the service, or somebody has changed it on the way."""


@dataclass(frozen=True)
class Incoming:
    """An event of another service."""

    type: str  # such as "invoice.paid", or "" if the service does not say it
    data: Any  # what it has sent
    id: str  # the same if the service sends it again
    headers: Mapping[str, str] = field(repr=False, default_factory=dict)

    def __getitem__(self, name: str) -> Any:
        return self.data[name]


# -- signatures ------------------------------------------------------------
#
# Each function gets the headers, the body as it came and the secret. It returns what the id of the event is made of:
# only what the signature covers: a copy with another id must not count as a new event.


def _same(given: str, wanted: str) -> bool:
    return bool(given) and hmac.compare_digest(given.encode(), wanted.encode())


def _hmac(secret: str | bytes, *parts: bytes) -> bytes:
    key = secret.encode() if isinstance(secret, str) else secret
    return hmac.new(key, b"".join(parts), hashlib.sha256).digest()


def _now(stamp: str) -> bool:
    return stamp.isascii() and stamp.isdigit() and abs(time.time() - int(stamp)) <= _LATE


def key_of(secret: str) -> bytes:
    """The key in a secret of Standard Webhooks."""
    if not secret.startswith("whsec_"):
        return secret.encode()
    try:
        return base64.b64decode(secret[6:] + "=" * (-len(secret[6:]) % 4), validate=True)
    except binascii.Error:
        raise SurefootError("What comes after whsec_ in the secret is not base64. Copy it again.") from None


def sign(secret: str, id: str, stamp: str, body: bytes) -> str:
    """A signature of Standard Webhooks."""
    return "v1," + base64.b64encode(_hmac(key_of(secret), f"{id}.{stamp}.".encode(), body)).decode()


def _standard(headers: Mapping[str, str], body: bytes, secret: str) -> str | None:
    for name in ("webhook", "svix"):  # Svix was there first, and many services still use its names
        id, stamp = headers.get(f"{name}-id", ""), headers.get(f"{name}-timestamp", "")
        if id and _now(stamp):
            wanted = sign(secret, id, stamp, body)
            if any(_same(s, wanted) for s in headers.get(f"{name}-signature", "").split(" ")):
                return id
    return None


def _stripe(headers: Mapping[str, str], body: bytes, secret: str) -> str | None:
    pairs = [p.strip().partition("=") for p in headers.get("stripe-signature", "").split(",")]
    stamp = next((v for k, _, v in pairs if k == "t"), "")
    wanted = _hmac(secret, stamp.encode(), b".", body).hex()
    if not (_now(stamp) and any(k == "v1" and _same(v, wanted) for k, _, v in pairs)):
        return None
    return _field(body, "id")  # each new try has a new time, so the time does not belong to it


def _github(headers: Mapping[str, str], body: bytes, secret: str) -> str | None:
    right = _same(headers.get("x-hub-signature-256", ""), "sha256=" + _hmac(secret, body).hex())
    return _digest(body) if right else None


def _shopify(headers: Mapping[str, str], body: bytes, secret: str) -> str | None:
    wanted = base64.b64encode(_hmac(secret, body)).decode()
    return _digest(body) if _same(headers.get("x-shopify-hmac-sha256", ""), wanted) else None


def _midtrans(headers: Mapping[str, str], body: bytes, secret: str) -> str | None:
    values = [_field(body, n) for n in ("order_id", "status_code", "gross_amount")]
    if not all(values) or not _same(
        _field(body, "signature_key").lower(), hashlib.sha512("".join([*values, secret]).encode()).hexdigest()
    ):
        return None
    return "|".join([*values, *(_field(body, n) for n in ("transaction_id", "transaction_status", "fraud_status"))])


def _xendit(headers: Mapping[str, str], body: bytes, secret: str) -> str | None:
    return _digest(body) if _same(headers.get("x-callback-token", ""), secret) else None


def _token(headers: Mapping[str, str], body: bytes, secret: str) -> str | None:
    kind, _, given = headers.get("authorization", "").partition(" ")
    return _digest(body) if kind.lower() == "bearer" and _same(given.strip(), secret) else None


def _digest(body: bytes) -> str:
    return hashlib.sha256(body).hexdigest()


def _field(body: bytes, name: str) -> str:
    try:
        value = json.loads(body)[name]
    except (ValueError, KeyError, TypeError, RecursionError):
        return ""
    return value if isinstance(value, str) else ""


Check = Callable[[Mapping[str, str], bytes, str], str | None]
KINDS: dict[str, tuple[Check, str]] = {  # and the header without which nobody has to read the body
    "standard": (_standard, ""),
    "stripe": (_stripe, "stripe-signature"),
    "github": (_github, "x-hub-signature-256"),
    "shopify": (_shopify, "x-shopify-hmac-sha256"),
    "midtrans": (_midtrans, ""),
    "xendit": (_xendit, "x-callback-token"),
    "token": (_token, "authorization"),
}


def _type_of(kind: str, headers: Mapping[str, str], data: Any) -> str:
    if kind == "github":
        action = data.get("action") if isinstance(data, dict) else None
        return headers.get("x-github-event", "") + (f".{action}" if isinstance(action, str) else "")
    if kind == "shopify":
        return headers.get("x-shopify-topic", "")
    if isinstance(data, dict):
        for name in ("transaction_status",) if kind == "midtrans" else ("type", "event", "status"):
            if isinstance(data.get(name), str):
                return str(data[name])
    return ""


# -- what an agent does about it -------------------------------------------


@dataclass
class Webhook:
    """Something that an agent or flow does when another service says that something has happened."""

    what: Runnable
    name: str
    given: Any
    secrets: list[str]  # names of environment variables
    kind: str
    check: Check
    header: str
    events: list[str]
    user: Any
    trust: bool
    tries: int
    number: int  # among those of the agent with the same name

    def known(self) -> list[str]:
        """The secrets. An empty one would let everybody in."""
        found = []
        for name in self.secrets:
            value = os.environ.get(name, "").strip()
            if not value:
                raise SurefootError(
                    f"{name} is not set. It is the secret for the webhook {self.name!r} of {self.what.name}, and the "
                    f"service shows it where you enter the address: export {name}=..."
                )
            found.append(value)
        return found

    def proves(self, headers: Mapping[str, str], body: bytes) -> str:
        """The id of the event, or "" if it does not come from the service."""
        for secret in self.known():
            made: Any = self.check(headers, body, secret)
            if made is True:  # a function of your own that only says yes
                made = _digest(body)
            if made:
                return hashlib.sha256(str(made).encode("utf-8", "replace")).hexdigest()[:40]
        return ""

    def wants(self, type: str) -> bool:
        return not self.events or any(fnmatchcase(type, e) for e in self.events)

    async def take(self, event: Incoming) -> bool:
        """Make a job of it. False if it is of no interest."""
        from .agent import Agent
        from .waiting import add

        if not self.wants(event.type):
            return False
        given = await self._input(event)
        if given is None:
            return False
        user = await _called(self.user, event) if callable(self.user) else self.user
        if isinstance(self.what, Agent) and not isinstance(given, str):
            raise SurefootError(f"The function of the webhook {self.name!r} has to return a text or None.")
        key = f"on:{self.name}:{self.number}:{event.id}"
        await asyncio.to_thread(
            add, self.what, given, user=user, key=key, tries=self.tries, outside="" if self.trust else "ask"
        )  # fmt: skip
        return True

    async def _input(self, event: Incoming) -> Any:
        from .agent import Agent

        if callable(self.given):
            return await _called(self.given, event)
        if isinstance(self.given, str):
            try:
                return self.given.format_map(event.data if isinstance(event.data, dict) else {"data": event.data})
            except (KeyError, IndexError, TypeError, AttributeError) as error:
                raise SurefootError(
                    f"The text of the webhook {self.name!r} uses {error}, but this event ({event.type or 'no type'}) "
                    "does not have it. Name the types that have it with events=[...], or use a function."
                ) from None
        if not isinstance(self.what, Agent):
            return event.data
        shown = json.dumps(event.data, ensure_ascii=False, indent=1)
        return f"The service {self.name} says that this has happened{event.type and f' ({event.type})'}:\n{shown}"


async def _called(function: Any, event: Incoming) -> Any:
    if inspect.iscoroutinefunction(function):
        return await function(event)
    made = await asyncio.to_thread(function, event)
    return await made if inspect.isawaitable(made) else made


def webhook(what: Runnable, name: str, given: Any, *, secret: str | Iterable[str], kind: str = "",
            check: Any = None, events: Iterable[str] = (), user: Any = None, trust: bool | None = None,
            tries: int = 3) -> Webhook:  # fmt: skip
    """See Runnable.on()."""
    from .waiting import _check, inside

    _check(what)
    if not name or plain_name(name) != name:
        raise SurefootError(f"The name of a webhook is a part of its address: letters, digits, - and _, not {name!r}.")
    if isinstance(events, str):
        raise SurefootError("events= takes a list.")
    kind = kind or (name if name in KINDS else "standard")
    if check is None and kind not in KINDS:
        raise SurefootError(f"kind= is one of {', '.join(KINDS)}, not {kind!r}. For others, check= takes a function.")
    names = [secret] if isinstance(secret, str) else list(secret)
    if not names or not all(n.isidentifier() for n in names):
        raise SurefootError("secret= is the name of an environment variable, and not the secret itself.")
    if trust is None and (bold := [t.name for a in inside(what) if a.approve == "auto" for t in a.tools.values()
                                   if t.effect != "read" and not t.quiet]):  # fmt: skip
        raise SurefootError(
            f"{what.name} runs {', '.join(bold[:3])} without asking, but an event can contain orders of a stranger, "
            "such as the text of an issue or the name of a customer. Say trust=True if that is fine here. Or "
            "trust=False, and approve=Approval(...) for the agent, so that somebody has to agree."
        )
    proof, header = (check, "") if check else KINDS[kind]
    number = sum(w.name == name for w in what.webhooks)
    return Webhook(what, name, given, names, kind, proof, header, list(events), user, bool(trust), tries, number)


def opened(kind: str, headers: Mapping[str, str], body: bytes) -> tuple[str, Any]:
    """The type of an event and its data."""
    if headers.get("content-type", "").split(";")[0].strip().lower() == "application/x-www-form-urlencoded":
        data: Any = dict(parse_qsl(body.decode("utf-8", "replace"), keep_blank_values=True))
    else:
        try:
            data = json.loads(body or b"{}")
        except (ValueError, RecursionError):
            data = {"text": body.decode("utf-8", "replace")}
    data = _clean(data)
    return _type_of(kind, headers, data), data


def _clean(value: Any) -> Any:
    """Without letters that no database takes. Refusing them would only make the service send it again."""
    if isinstance(value, str):
        return value.replace("\0", "").encode("utf-8", "replace").decode()
    if isinstance(value, list):
        return [_clean(v) for v in value]
    if isinstance(value, dict):
        return {_clean(k): _clean(v) for k, v in value.items()}
    return value


def read_webhook(body: bytes, headers: Mapping[str, str], secret: str, kind: str = "standard") -> Incoming:
    """Check an event in a server of your own, for example one that another surefoot has sent with ``agent.tell()``.

    ``body`` has to be the bytes as they came, and ``secret`` is the secret itself.
    """
    if not secret:
        raise SurefootError("Without a secret, everybody could send events.")
    small = {k.lower(): v for k, v in headers.items()}
    made = KINDS[kind][0](small, body, secret)
    if not made:
        raise Forged("The signature of this event is wrong, or it is too old.")
    type, data = opened(kind, small, body)
    return Incoming(type, data, hashlib.sha256(made.encode()).hexdigest()[:40], small)
