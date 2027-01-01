"""An agent as a bot in Telegram: ``agent.telegram("TELEGRAM_TOKEN")``, and `surefoot work app.py` runs it.

It asks Telegram for new messages, so it needs no address of its own and also runs on a laptop. One worker asks, and any
of them answers.
"""

from __future__ import annotations

import asyncio
import contextlib
import html
import json
import os
import re
from collections.abc import Iterable
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, ClassVar

from .channels import LEASE, Arrived, Bot, Read, Refused, settle
from .errors import BadFile, SurefootError

if TYPE_CHECKING:
    from .agent import Agent
    from .channels import Post
    from .files import File

_POLL = 10  # seconds that Telegram waits for something new
_LARGEST = 20_000_000  # bytes of a file that a bot can get


@dataclass
class Telegram(Bot):
    """A bot of an agent."""

    token: str  # the name of an environment variable
    api: str
    groups: bool
    me: dict[str, Any] = field(default_factory=dict, repr=False)  # what Telegram says about the bot

    kind: ClassVar[str] = "telegram"  # it allows 4096 letters, and counts some twice

    def check(self) -> str:
        value = os.environ.get(self.token, "").strip()
        if not re.fullmatch(r"\d+:[\w-]{20,}", value):
            raise SurefootError(
                f"{self.token} is not set, or is no token of a bot. Write to @BotFather in Telegram: /newbot. Then set "
                f"the token that you get: export {self.token}=..."
            )
        return value

    async def call(self, method: str, time: float = 30, files: Any = None, /, **data: Any) -> Any:
        import httpx

        from .models.base import _client

        address = f"{self.api}/bot{self.check()}/{method}"
        more: dict[str, Any] = {"data": data, "files": files} if files else {"json": data}
        try:
            answer = await _client().post(address, timeout=time, **more)
            made = answer.json()
        except (httpx.HTTPError, ValueError) as error:  # its text can have the address in it, and that has the token
            raise Refused(0, f"Telegram cannot be reached ({type(error).__name__})") from None
        if not made.get("ok"):
            wait = (made.get("parameters") or {}).get("retry_after") or 0
            raise Refused(int(made.get("error_code") or 500), str(made.get("description", ""))[:300], float(wait))
        return made["result"]

    async def listen(self, post: Post) -> None:
        """As long as no other worker does it."""
        cleared = False
        while True:
            offset = await asyncio.to_thread(post.hold, self.name)
            if offset is None:
                await asyncio.sleep(LEASE / 6)
                continue
            try:
                if self.groups and not self.me:
                    self.me = await self.call("getMe")
                found = await self.call("getUpdates", _POLL + 15, offset=offset, timeout=_POLL,
                                        allowed_updates=["message"])  # fmt: skip
            except Refused as error:
                if error.status == 409 and "webhook" in str(error) and not cleared:
                    cleared = True
                    with contextlib.suppress(Refused):
                        await self.call("deleteWebhook")
                    continue
                if error.status == 401:
                    raise Refused(
                        401, f"Telegram does not know the token in {self.token}. Get it again: @BotFather, /token."
                    ) from None
                if error.status == 409:
                    raise Refused(409, f"another program uses it, too, and only one can. {error}") from None
                raise
            if found:
                await asyncio.to_thread(self.keep, post, found)

    def keep(self, post: Post, updates: list[dict[str, Any]]) -> None:
        """Only the next question tells Telegram that they are here."""
        arrived = []
        for update in updates:
            message = update.get("message") or {}
            chat, sender = message.get("chat") or {}, message.get("from") or {}
            alone = chat.get("type") == "private"
            if not sender or sender.get("is_bot") or not (alone or (self.groups and is_for(message, self.me))):
                continue
            person = f"telegram-{sender['id']}" if alone else f"telegram-group{chat['id']}"
            # Each topic of a group is a conversation of its own.
            topic = f"/{message['message_thread_id']}" if message.get("is_topic_message") else ""
            id = update["update_id"]
            arrived.append(Arrived(str(id), person, f"{chat['id']}{topic}", id, message))
        post.keep(self, arrived, max(u["update_id"] for u in updates) + 1)

    async def read(self, message: dict[str, Any], chat: str, known: bool) -> Read:
        sender, group = message["from"], message["chat"]["type"] != "private"
        text = (message.get("text") or message.get("caption") or "").strip()
        command = text.split("@")[0].split(" ")[0] if text.startswith("/") else ""
        names = {str(sender["id"]), str(sender.get("username", "")).casefold(), str(message["chat"]["id"])}
        made = Read(
            in_group(message, text, self.me) if group else text, names, str(sender["id"]),
            str(sender.get("language_code", "")), group, {"/start": "hello", "/new": "new"}.get(command, ""),
            message["message_id"] if group else None,  # so that everybody sees to whom it belongs
        )  # fmt: skip
        if not self.only or names & self.only:
            try:
                made.files = await self._files(message)
                if group and not made.text and any(f.spoken for f in made.files):
                    made.text = f"{_name(message)}:"
            except BadFile as error:
                error.read = made  # type: ignore[attr-defined]
                raise
        return made

    async def _files(self, message: dict[str, Any]) -> list[File]:
        import httpx

        from .files import File
        from .models.base import _client

        wanted = [message["photo"][-1] | {"file_name": "photo.jpg"}] if message.get("photo") else []
        wanted += [message[k] for k in ("document", "audio") if message.get(k)]
        wanted += [message["voice"] | {"spoken": True}] if message.get("voice") else []
        found = []
        for f in wanted:
            if (f.get("file_size") or 0) > _LARGEST:
                raise BadFile("too large")
            path = (await self.call("getFile", file_id=f["file_id"]))["file_path"]
            try:
                answer = await _client().get(f"{self.api}/file/bot{self.check()}/{path}", timeout=60)
            except httpx.HTTPError as error:
                raise Refused(0, f"a file could not be loaded ({type(error).__name__})") from None
            if answer.status_code != 200:
                raise Refused(answer.status_code, "a file could not be loaded")
            name = f.get("file_name") or path.split("/")[-1]
            found.append(File(answer.content, name, str(f.get("mime_type") or ""), spoken=bool(f.get("spoken"))))
        return found

    async def busy(self, message: dict[str, Any], chat: str) -> None:
        while True:
            with contextlib.suppress(Refused):
                await self.call("sendChatAction", action="typing", **_where(chat))
            await asyncio.sleep(4.5)

    async def send(self, chat: str, data: dict[str, Any]) -> None:
        from .files import unpack

        where = _where(chat)
        if data.get("to"):
            where["reply_parameters"] = {"message_id": data["to"], "allow_sending_without_reply": True}
        if "file" in data:
            file = unpack(data["file"])
            picture = file.type in ("image/png", "image/jpeg", "image/webp") and len(file.data) < 9_000_000
            sound = {"audio/ogg": "voice", "audio/mpeg": "audio", "audio/mp4": "audio"}.get(file.type, "document")
            kind = "photo" if picture else sound
            sent = {k: json.dumps(v) if isinstance(v, dict) else v for k, v in where.items()}
            await self.call(f"send{kind.title()}", 60, {kind: (file.name, file.data, file.type)}, **sent)
            return
        about = where | {"link_preview_options": {"is_disabled": True}}
        try:
            await self.call("sendMessage", text=as_html(data["text"]), parse_mode="HTML", **about)
        except Refused as error:
            if error.status != 400 or "parse" not in str(error):
                raise
            await self.call("sendMessage", text=data["text"], **about)


def _where(chat: str) -> dict[str, Any]:
    id, _, topic = chat.partition("/")
    return {"chat_id": id} | ({"message_thread_id": int(topic)} if topic else {})


def bot(agent: Agent, token: str, hello: str, only: Iterable[int | str], per_minute: int, api: str,
        groups: bool) -> Telegram:  # fmt: skip
    """See Agent.telegram()."""
    return Telegram(agent, hello, settle(agent, [token], only), per_minute, token, api.rstrip("/"), groups)


def is_for(message: dict[str, Any], me: dict[str, Any]) -> bool:
    """Whether somebody in a group talks to the bot: with its name, a command, or an answer to what it has said."""
    text = message.get("text") or message.get("caption") or ""
    name = f"@{me.get('username', '')}".casefold()
    if text.startswith("/"):
        command = text.split()[0].casefold()
        return "@" not in command or command.endswith(name)
    if (message.get("reply_to_message") or {}).get("from", {}).get("id") == me.get("id"):
        return True
    return bool(re.search(re.escape(name) + r"(?!\w)", text.casefold()))


def in_group(message: dict[str, Any], text: str, me: dict[str, Any]) -> str:
    """What the agent reads: who says it, and what it is about."""
    text = re.sub(rf"@{re.escape(me.get('username', ''))}(?!\w)", "", text, flags=re.I)
    before = message.get("reply_to_message") or {}
    about = before.get("text") or before.get("caption") or ""
    if about and before.get("from", {}).get("id") != me.get("id"):  # what the bot has said itself, it knows
        about = f"[In answer to {_name(before)}: {about[:2000]}]\n"
    else:
        about = ""
    return f"{about}{_name(message)}: {text.strip()}" if text.strip() or about else ""


def _name(message: dict[str, Any]) -> str:
    sender = message.get("from") or {}
    return " ".join(str(sender.get("first_name") or sender.get("username") or "Somebody").split())[:64]


# -- texts -----------------------------------------------------------------

_CODE = re.compile(r"```[^\n]*\n(.*?)(?:\n```|\Z)|`([^`\n]+)`", re.S)


def as_html(text: str) -> str:
    """The few forms that models like to use, as Telegram wants them. Everything else stays as it is."""
    made, end = [], 0
    for found in _CODE.finditer(text):
        made.append(_plain(text[end : found.start()]))
        block = found[1] is not None
        inner = html.escape(found[1] if block else found[2], quote=False)
        made.append(f"<pre>{inner}</pre>" if block else f"<code>{inner}</code>")
        end = found.end()
    return "".join([*made, _plain(text[end:])])


def _plain(text: str) -> str:
    text = html.escape(text, quote=False)
    text = re.sub(r"^#{1,6} +(.+?) *#*$", r"<b>\1</b>", text, flags=re.M)
    text = re.sub(r"^(\s*)[*-] +", r"\1• ", text, flags=re.M)
    text = re.sub(r"\*\*(?=\S)([^*\n<>]+?)(?<=\S)\*\*", r"<b>\1</b>", text)

    def link(found: re.Match[str]) -> str:
        return f'<a href="{found[2].replace(chr(34), "%22")}">{found[1]}</a>'

    return re.sub(r"\[([^\]\n<>]+)\]\((https?://[^\s()<>]+)\)", link, text)
