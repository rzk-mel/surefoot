"""An agent in WhatsApp: ``agent.whatsapp()``. `surefoot serve app.py --work` gets the messages and answers them.

It uses the Cloud API of Meta, which brings each message to an address of yours. So it needs a server with HTTPS.
Built from the documents of Meta and tried with an imitation of their servers, and not yet with the real ones.
"""

from __future__ import annotations

import asyncio
import contextlib
import hashlib
import hmac
import json
import mimetypes
import os
import re
import time
import warnings
from collections.abc import Iterable
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, ClassVar
from urllib.parse import quote

from .channels import Arrived, Bot, Post, Read, Refused, settle
from .errors import BadFile, SurefootError

if TYPE_CHECKING:
    from .agent import Agent
    from .files import File

LARGEST = 4_000_000  # bytes of one delivery. Meta says 3 MB
_LARGEST_FILE = 20_000_000
_PATIENCE = 0.3  # seconds before it shows that it writes, because somebody else may have the conversation
_SILENT = ("reaction", "system", "edit", "revoke", "request_welcome")  # nobody expects an answer to these
# Meta sends most errors with the status 400, and only the number in it says whether trying again can help.
_LOGIN = {0, 3, 10, 190, *range(200, 300)}
_BUSY = {4, 80007, 130429, 131048, 131056}
_BROKEN = {1, 2, 131000, 131016, 133004}


@dataclass
class WhatsApp(Bot):
    """A number of an agent."""

    token: str  # these three are names of environment variables, and number can also be the id itself
    secret: str
    number: str
    api: str

    kind: ClassVar[str] = "whatsapp"  # it allows 4096 letters

    def _value(self, name: str) -> str:
        value = os.environ.get(name, "").strip()
        if not value:
            raise SurefootError(f"{name} is not set. `surefoot whatsapp app.py` says where to find it.")
        return value

    @property
    def id(self) -> str:
        """The id of the number, which is not the number itself."""
        value = self.number if self.number.isdigit() else self._value(self.number)
        if not re.fullmatch(r"\d{5,30}", value):
            raise SurefootError(f'{self.number} has to be the "Phone number ID" of Meta, which has only digits.')
        return value

    def check(self) -> str:
        self._value(self.token), self._value(self.secret)
        return f"whatsapp {self.id}"

    def proof(self) -> str:
        """What Meta has to say when it asks for the address the first time. It follows from the secret."""
        return hmac.new(self._value(self.secret).encode(), b"surefoot whatsapp", hashlib.sha256).hexdigest()[:32]

    def signed(self, signature: str, raw: bytes) -> bool:
        right = hmac.new(self._value(self.secret).encode(), raw, hashlib.sha256).hexdigest()
        return hmac.compare_digest(f"sha256={right}".encode(), signature.encode())

    # -- talking to Meta ---------------------------------------------------

    async def call(self, method: str, path: str, time: float = 30, /, **more: Any) -> Any:
        import httpx

        from .models.base import _client

        headers = {"Authorization": f"Bearer {self._value(self.token)}"}
        try:
            answer = await _client().request(method, f"{self.api}/{path}", headers=headers, timeout=time, **more)
            made = answer.json()
        except (httpx.HTTPError, ValueError) as error:
            raise Refused(0, f"WhatsApp cannot be reached ({type(error).__name__})") from None
        if answer.status_code == 200 and isinstance(made, dict) and "error" not in made:
            return made
        wrong = made.get("error") if isinstance(made, dict) else None
        wrong = wrong if isinstance(wrong, dict) else {}
        code = wrong.get("code") if isinstance(wrong.get("code"), int) else -1
        about = f"{reason(wrong)} (error {code})"
        if code in _LOGIN:
            about = f"WhatsApp does not accept the token in {self.token}: {about}"
            warnings.warn(about, stacklevel=2)
            raise Refused(401, about)
        if code in _BUSY:
            raise Refused(429, about, 6)
        raise Refused(500 if code in _BROKEN or answer.status_code == 200 else answer.status_code, about)

    async def listen(self, post: Post) -> None:
        """Nothing to do: the messages come to the server, and ``incoming`` writes them down."""
        await asyncio.Event().wait()

    async def read(self, message: dict[str, Any], chat: str, known: bool) -> Read:
        kind = str(message.get("type"))
        part: dict[str, Any] = found if isinstance(found := message.get(kind), dict) else {}
        text = _text(kind, part)
        command = text.split(" ")[0].lower() if text.startswith("/") else ""
        names = {str(n).lstrip("@").casefold() for n in (chat, message.get("from"), message.get("from_user_id"),
                                                       message.get("username")) if n}  # fmt: skip
        made = Read(text, names, chat, "id" if re.match(r"62\d|ID\.", chat) else "en",
                    command={"/start": "hello", "/new": "new"}.get(command, ""))  # fmt: skip
        if kind in ("image", "document", "audio") and (not self.only or names & self.only):
            try:
                made.files = [await self._file(part)]
            except BadFile as error:
                error.read = made  # type: ignore[attr-defined]
                raise
        return made

    async def _file(self, part: dict[str, Any]) -> File:
        import httpx

        from .files import File
        from .models.base import _client

        # The address is good for five minutes, so it is asked for again each time.
        about = await self.call("GET", quote(str(part.get("id", "")), safe=""), params={"phone_number_id": self.id})
        if int(about.get("file_size") or 0) > _LARGEST_FILE:
            raise BadFile("too large")
        address = str(about.get("url", ""))
        if not address.startswith(("https://", f"{self.api}/")):  # the token goes with it
            raise Refused(500, "a file has no address")
        try:
            answer = await _client().get(
                address, headers={"Authorization": f"Bearer {self._value(self.token)}"}, timeout=60
            )
        except httpx.HTTPError as error:
            raise Refused(0, f"a file could not be loaded ({type(error).__name__})") from None
        if answer.status_code != 200:
            raise Refused(500, "a file could not be loaded")
        type_ = str(part.get("mime_type") or about.get("mime_type") or "").split(";")[0].strip()
        ending = {"image/jpeg": "jpg", "image/png": "png", "image/webp": "webp", "audio/ogg": "ogg",
                  "audio/mpeg": "mp3", "audio/mp4": "m4a", "audio/aac": "aac", "audio/amr": "amr"}  # fmt: skip
        known = f".{ending[type_]}" if type_ in ending else mimetypes.guess_extension(type_) or ""
        name = str(part.get("filename") or f"file{known}")
        return File(answer.content, name, type_, spoken=bool(part.get("voice")))

    async def busy(self, message: dict[str, Any], chat: str) -> None:
        await asyncio.sleep(_PATIENCE)
        shown = {"messaging_product": "whatsapp", "status": "read", "message_id": message["id"],
                 "typing_indicator": {"type": "text"}}  # fmt: skip
        while True:
            with contextlib.suppress(Refused):
                await self.call("POST", f"{self.id}/messages", json=shown)
            await asyncio.sleep(22)  # it ends after 25

    async def send(self, chat: str, data: dict[str, Any]) -> None:
        from .files import unpack

        about: dict[str, Any] = {"messaging_product": "whatsapp", "recipient_type": "individual"}
        about |= {"to": chat} if chat.isdigit() else {"recipient": chat}  # whoever hides the number has an id
        if "file" in data:
            file = unpack(data["file"])
            kind, type_ = _sort(file)
            form = {"messaging_product": "whatsapp", "type": type_}
            sent = await self.call(
                "POST", f"{self.id}/media", 60, data=form, files={"file": (file.name, file.data, type_)}
            )
            about |= {"type": kind, kind: {"id": sent["id"]} | ({"filename": file.name} if kind == "document" else {})}
        else:
            about |= {"type": "text", "text": {"body": as_whatsapp(data["text"]), "preview_url": False}}
        await self.call("POST", f"{self.id}/messages", json=about)


def whatsapp(agent: Agent, token: str, secret: str, number: str, hello: str, only: Iterable[int | str],
             per_minute: int, api: str) -> WhatsApp:  # fmt: skip
    """See Agent.whatsapp()."""
    only = [only] if isinstance(only, str) else [re.sub(r"(?<=\d)[ -]|^\+", "", str(o)) for o in only]
    names = [token, secret, *([] if number.isdigit() else [number])]
    return WhatsApp(agent, hello, settle(agent, names, only), per_minute, token, secret, number, api.rstrip("/"))


def reason(error: dict[str, Any]) -> str:
    details = (error.get("error_data") or {}).get("details") if isinstance(error.get("error_data"), dict) else ""
    return str(details or error.get("message") or error.get("title") or "no reason was given")[:300]


def _text(kind: str, part: dict[str, Any]) -> str:
    """What somebody has written or chosen."""
    if kind == "interactive":
        part = next((part[k] for k in ("button_reply", "list_reply") if isinstance(part.get(k), dict)), {})
    if kind == "location":
        where = ", ".join(str(part[k]) for k in ("name", "address", "latitude", "longitude") if part.get(k))
        return f"[Location: {where}]"
    found = next((part[k] for k in ("body", "caption", "title", "text") if isinstance(part.get(k), str)), "")
    return found.replace("\0", "").encode("utf-8", "replace").decode().strip()


def _sort(file: File) -> tuple[str, str]:
    """As what it is shown, and the type that Meta takes."""
    size = len(file.data)
    if file.type in ("image/jpeg", "image/png") and size <= 5_000_000:
        return "image", file.type
    if file.type in ("audio/ogg", "audio/mpeg", "audio/mp4", "audio/aac", "audio/amr") and size <= 16_000_000:
        return "audio", file.type
    if file.type in ("video/mp4", "video/3gpp") and size <= 16_000_000:
        return "video", file.type
    return "document", "text/plain" if file.type.startswith("text/") or file.type == "application/json" else file.type


# -- what Meta brings ------------------------------------------------------


def welcome(bots: Iterable[WhatsApp], query: dict[str, str]) -> str:
    """The answer when Meta looks whether the address is ours. Nothing if it has the wrong word."""
    given = query.get("hub.verify_token", "").encode()
    right = [b for b in bots if hmac.compare_digest(b.proof().encode(), given)]
    return query.get("hub.challenge", "")[:500] if right and query.get("hub.mode") == "subscribe" else ""


def incoming(bots: Iterable[WhatsApp], signature: str, raw: bytes) -> list[str] | None:
    """Write down what has arrived. Returns what the owner should know, or None if it does not come from Meta."""
    proven = {b.id: b for b in bots if b.signed(signature, raw)}
    if not proven:
        return None
    try:
        brought = json.loads(raw)
        values = [c["value"] for e in brought["entry"] for c in e["changes"] if c.get("field") == "messages"]
    except (ValueError, KeyError, TypeError, AttributeError, RecursionError):
        return ["It is not in the form that Meta describes."]  # a second time would not be better
    told, now = list[str](), time.time()
    for value in values:
        id = str((value.get("metadata") or {}).get("phone_number_id"))
        if id not in proven:
            told.append(f"No agent has the number with the id {id}.")
            continue
        for status in value.get("statuses") or []:
            if status.get("status") == "failed":
                why = "; ".join(f"{reason(e)} (error {e.get('code')})" for e in status.get("errors") or [{}])
                told.append(f"A message of {proven[id].agent.name} did not arrive: {why}")
        arrived = [m for i, one in enumerate(value.get("messages") or []) if (m := _arrived(one, value, now, i))]
        if arrived:
            Post((), "").keep(proven[id], arrived)
    return told


def _arrived(message: dict[str, Any], value: dict[str, Any], now: float, at: int) -> Arrived | None:
    number, hidden = str(message.get("from") or ""), str(message.get("from_user_id") or "")
    chat = number or hidden
    if not chat or not message.get("id") or message.get("group_id") or message.get("type") in _SILENT:
        return None
    known = [c for c in value.get("contacts") or [] if (number and c.get("wa_id") == number)
             or (hidden and c.get("user_id") == hidden)]  # fmt: skip
    name = ((known or [{}])[0].get("profile") or {}).get("username")
    # Meta tells only the second, so those of the same second stay in the order in which they have come.
    when = float(message["timestamp"]) if str(message.get("timestamp", "")).isdigit() else now
    late = max(0.0, now - when) + at / 1000
    return Arrived(
        str(message["id"]), f"whatsapp-{chat}", chat, when + late / (late + 1), message | {"username": name}, joins=True
    )


# -- texts -----------------------------------------------------------------

_CODE = re.compile(r"```[^\n]*\n(.*?)(?:\n```|\Z)|`[^`\n]+`", re.S)


def as_whatsapp(text: str) -> str:
    """The few forms that models like to use, as WhatsApp writes them."""
    made, end = [], 0
    for found in _CODE.finditer(text):
        made += [_plain(text[end : found.start()]), f"```{found[1]}```" if found[1] is not None else found[0]]
        end = found.end()
    return "".join([*made, _plain(text[end:])])


def _plain(text: str) -> str:
    text = re.sub(r"^(\s*)\* +", r"\1- ", text, flags=re.M)
    text = re.sub(r"(?<![\w*])\*(?=[^\s*])([^*\n]+)(?<=\S)\*(?![\w*])", r"_\1_", text)
    text = re.sub(r"^#{1,6} +(.+?) *#*$", lambda f: f"*{f[1].replace('**', '')}*", text, flags=re.M)
    text = re.sub(r"\*\*(?=\S)([^*\n]+?)(?<=\S)\*\*", r"*\1*", text)
    text = re.sub(r"~~(?=\S)([^~\n]+?)(?<=\S)~~", r"~\1~", text)
    return re.sub(r"\[([^\]\n]+)\]\((https?://[^\s()]+)\)",
                  lambda f: f[2] if f[1] == f[2] else f"{f[1]}: {f[2]}", text)  # fmt: skip


async def look(one: WhatsApp) -> str:
    """Try the token. Returns whose number it is."""
    try:
        about = await one.call("GET", one.id, params={"fields": "verified_name,display_phone_number"})
    except Refused as error:
        raise SurefootError(str(error)) from None
    return f"{about.get('verified_name', '')} {about.get('display_phone_number', '')}".strip()
