"""An agent as an app in Slack: ``agent.slack()``, and `surefoot work app.py` runs it.

It opens the connection to Slack itself (Socket Mode), so it needs no address of its own. Every worker has a connection,
and Slack gives each message to one of them.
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
from functools import partial
from typing import TYPE_CHECKING, Any, ClassVar
from urllib.parse import quote, urlsplit

from .channels import Arrived, Bot, Read, Refused, settle
from .errors import BadFile, SurefootError

if TYPE_CHECKING:
    from .agent import Agent
    from .channels import Post
    from .files import File

_LARGEST = 20_000_000  # bytes of a file
_BEFORE = 50  # messages of a thread that the agent reads if somebody calls it into one
_SCOPES = ["app_mentions:read", "channels:history", "chat:write", "files:read", "files:write", "groups:history",
           "im:history", "reactions:write", "users:read"]  # fmt: skip
_WRONG = ("invalid_auth", "not_authed", "account_inactive", "token_revoked", "token_expired", "not_allowed_token_type")


@dataclass
class Slack(Bot):
    """An app of an agent."""

    bot_token: str  # names of environment variables
    app_token: str
    follow: bool
    api: str
    me: dict[str, Any] = field(default_factory=dict, repr=False)
    people: dict[str, dict[str, Any]] = field(default_factory=dict, repr=False)

    kind: ClassVar[str] = "slack"
    longest: ClassVar[int] = 11_000

    def check(self) -> str:
        try:
            import websockets  # noqa: F401
        except ImportError:
            raise SurefootError("Slack needs one more package: pip install websockets") from None
        for name, begin in ((self.bot_token, "xoxb-"), (self.app_token, "xapp-")):
            if not os.environ.get(name, "").strip().startswith(begin):
                raise SurefootError(
                    f"{name} is not set, or does not begin with {begin}. `surefoot slack` with your file says how to "
                    "get it."
                )
        return self._secret(self.app_token)

    def _secret(self, name: str) -> str:
        return os.environ.get(name, "").strip()

    async def call(self, method: str, token: str = "", **data: Any) -> dict[str, Any]:
        """Ask Slack. Fields without a value are left out."""
        import httpx

        from .models.base import _client

        headers = {"Authorization": f"Bearer {self._secret(token or self.bot_token)}"}
        fields = {k: v if isinstance(v, str) else json.dumps(v) for k, v in data.items() if v is not None}
        try:
            answer = await _client().post(f"{self.api}/{method}", headers=headers, data=fields, timeout=30)
            if answer.status_code == 429:
                raise Refused(429, "too much at once", float(answer.headers.get("retry-after") or 5))
            made = answer.json()
        except (httpx.HTTPError, ValueError) as error:
            raise Refused(0, f"Slack cannot be reached ({type(error).__name__})") from None
        if not made.get("ok"):
            why = str(made.get("error", "unknown error"))
            if why in ("ratelimited", "internal_error", "fatal_error", "service_unavailable", "request_timeout"):
                raise Refused(503, why, 5)
            if why in _WRONG:
                why += f". Look at the token in {token or self.bot_token}"
            elif why == "missing_scope":
                why += f": {made.get('needed')}. Add it to the app, and install it again"
            raise Refused(400, why)
        return dict(made)

    # -- getting messages --------------------------------------------------

    async def listen(self, post: Post) -> None:
        import websockets

        if not self.me:
            self.me = await self.call("auth.test")
        address = (await self.call("apps.connections.open", self.app_token))["url"]
        try:
            async with websockets.connect(address, max_size=20_000_000, open_timeout=20) as socket:
                async for raw in socket:
                    message = json.loads(raw)
                    if message.get("type") == "disconnect":  # every few hours: a new connection takes over
                        if message.get("reason") == "link_disabled":
                            raise Refused(400, "Socket Mode is switched off in the settings of the app")
                        return
                    event = (message.get("payload") or {}).get("event") or {}
                    if message.get("type") == "events_api" and (found := self.arrived(event)):
                        await asyncio.to_thread(post.keep, self, [found])
                    if id := message.get("envelope_id"):  # only now, because Slack forgets it then
                        await socket.send(json.dumps({"envelope_id": id}))
        except (OSError, ValueError, websockets.WebSocketException) as error:
            raise Refused(0, type(error).__name__) from None

    def arrived(self, event: dict[str, Any]) -> Arrived | None:
        """A direct message, or somebody has called the app in a channel."""
        alone = event.get("type") == "message" and event.get("channel_type") == "im"
        user, channel, ts = event.get("user"), event.get("channel"), event.get("ts")
        called = event.get("type") == "app_mention" and not str(channel).startswith("D")
        # Slack sends a message that mentions the app twice, in both forms. The second one is known by its time.
        said = (
            event.get("type") == "message"
            and event.get("channel_type") in ("channel", "group")
            and event.get("thread_ts")
        )
        others = set(re.findall(r"<@(\w+)", event.get("text") or ""))
        called = called or bool(said and self.me.get("user_id") in others)
        follows = bool(self.follow and said and not called and not others)
        if not (alone or called or follows) or not (user and channel and ts):
            return None
        if (
            event.get("bot_id")
            or user == self.me.get("user_id")
            or event.get("subtype") not in (None, "file_share", "thread_broadcast")
        ):
            return None
        thread = event.get("thread_ts") or ("" if alone else ts)
        chat = f"{channel}/{thread}" if thread else channel
        person = f"slack-{user if alone else f'group-{channel}'}"
        kept = {k: event[k] for k in ("user", "channel", "ts", "thread_ts", "text", "files") if k in event}
        return Arrived(f"{channel}:{ts}", person, chat, float(ts), kept | {"alone": alone}, called, follows)

    # -- understanding them ------------------------------------------------

    async def _who(self, id: str) -> dict[str, Any]:
        if id not in self.people:
            try:
                found = (await self.call("users.info", user=id, include_locale=True))["user"]
            except Refused as error:
                if error.status != 400:
                    raise
                return {}
            self.people[id] = {"name": _name(found), "locale": found.get("locale") or "", "login": found.get("name")}
        return self.people[id]

    async def _plain(self, text: str) -> str:
        """Without the codes of Slack for people, channels and links."""
        me = self.me.get("user_id")
        for id in dict.fromkeys(re.findall(r"<@(\w+)(?:\|[^>]*)?>", text)):
            name = "" if id == me else f"@{(await self._who(id)).get('name') or id}"
            text = re.sub(rf"<@{id}(?:\|[^>]*)?>", partial(_put, name), text)
        text = re.sub(r"<#\w+\|([^>]*)>", r"#\1", text)
        text = re.sub(r"<!(\w+)(?:\|[^>]*)?>", r"@\1", text)
        text = re.sub(r"<((?:https?|mailto):[^|>]+)\|([^>]*)>", _link, text)
        text = re.sub(r"<((?:https?|mailto):[^>]+)>", r"\1", text)
        return html.unescape(text).strip()

    async def read(self, message: dict[str, Any], chat: str, known: bool) -> Read:
        user, group = message["user"], not message["alone"]
        who = await self._who(user)
        text = await self._plain(message.get("text") or "")
        command = {"!new": "new", "!hello": "hello"}.get(text.casefold(), "")
        names = {user.casefold(), message["channel"].casefold(), str(who.get("name", "")).casefold(),
                 str(who.get("login") or "").casefold()} - {""}  # fmt: skip
        made = Read(text, names, user, str(who.get("locale", "")), group, command)
        if self.only and not names & self.only:
            return made
        if group and text:
            made.text = f"{who.get('name') or user}: {text}"
            if not known and message.get("thread_ts") not in (None, message["ts"]):
                made.text = await self._before(message) + made.text
        try:
            made.files = [await self._load(f) for f in message.get("files") or ()]
            if group and not made.text and any(f.spoken for f in made.files):
                made.text = f"{who.get('name') or user}:"
        except BadFile as error:
            error.read = made  # type: ignore[attr-defined]
            raise
        return made

    async def _before(self, message: dict[str, Any]) -> str:
        """What was said in a thread before somebody has called the app into it."""
        try:
            found = await self.call("conversations.replies", channel=message["channel"], ts=message["thread_ts"],
                                    latest=message["ts"], limit=200)  # fmt: skip
        except Refused as error:
            if error.status != 400:
                raise
            return ""  # an app from before this scope was asked for
        lines = []
        for m in found.get("messages") or ():
            if m.get("text") and m.get("user") and float(m["ts"]) < float(message["ts"]):
                name = (await self._who(m["user"])).get("name") or m["user"]
                lines.append(f"{name}: {(await self._plain(m['text']))[:2000]}")
        return "[Said in this thread before:\n" + "\n".join(lines[-_BEFORE:]) + "]\n" if lines else ""

    async def _load(self, f: dict[str, Any]) -> File:
        import httpx

        from .files import File
        from .models.base import _client

        address, own = f.get("url_private_download") or f.get("url_private") or "", urlsplit(self.api)
        host = urlsplit(address).hostname or ""
        right = host == "files.slack.com" or host == own.hostname  # the token must not get anywhere else
        if not right or (f.get("size") or 0) > _LARGEST:
            raise BadFile("too large, or not in Slack")
        headers = {"Authorization": f"Bearer {self._secret(self.bot_token)}"}
        try:
            answer = await _client().get(address, headers=headers, timeout=60)
        except httpx.HTTPError as error:
            raise Refused(0, f"a file could not be loaded ({type(error).__name__})") from None
        page = answer.headers.get("content-type", "").startswith("text/html") and f.get("filetype") != "html"
        if answer.status_code != 200 or page:  # Slack shows its login if the app may not read files
            if answer.status_code >= 500:
                raise Refused(503, "a file cannot be loaded")
            raise BadFile("not allowed")
        clip = f.get("subtype") == "slack_audio"
        kind = str(f.get("mimetype") or "")
        kind = f"audio/{kind.partition('/')[2]}" if clip else kind if kind.startswith("audio/") else ""
        return File(answer.content, str(f.get("name") or "file"), kind, spoken=clip)

    # -- answering ---------------------------------------------------------

    async def busy(self, message: dict[str, Any], chat: str) -> None:
        """Eyes on the message as long as an answer is being made."""
        where = {"channel": message["channel"], "timestamp": message["ts"], "name": "eyes"}
        try:
            with contextlib.suppress(Refused):
                await self.call("reactions.add", **where)
            await asyncio.Event().wait()
        finally:
            with contextlib.suppress(Refused, asyncio.CancelledError):
                await self.call("reactions.remove", **where)

    async def send(self, chat: str, data: dict[str, Any]) -> None:
        channel, _, thread = chat.partition("/")
        where: dict[str, Any] = {"channel": channel, "thread_ts": thread or None}
        if "file" in data:
            await self._send_file(channel, thread, data["file"])
            return
        text = data["text"]
        plain = html.escape(text, quote=False)
        try:  # the first one is for notifications and old programs, the second one has the forms
            await self.call("chat.postMessage", text=plain[:3000], blocks=[{"type": "markdown", "text": text}],
                            unfurl_links=False, unfurl_media=False, **where)  # fmt: skip
        except Refused as error:
            if "blocks" not in str(error) and "msg_too_long" not in str(error):
                raise
            await self.call("chat.postMessage", text=plain[:39_000], unfurl_links=False, **where)

    async def _send_file(self, channel: str, thread: str, packed: dict[str, str]) -> None:
        import httpx

        from .files import unpack
        from .models.base import _client

        file = unpack(packed)
        place = await self.call("files.getUploadURLExternal", filename=file.name or "file", length=len(file.data))
        try:
            answer = await _client().post(place["upload_url"], content=file.data, timeout=120)
        except httpx.HTTPError as error:
            raise Refused(0, f"a file could not be sent ({type(error).__name__})") from None
        if answer.status_code != 200:
            raise Refused(503, "a file could not be sent")
        files = [{"id": place["file_id"], "title": file.name}]
        await self.call("files.completeUploadExternal", files=files, channel_id=channel, thread_ts=thread or None)


def _put(name: str, _: re.Match[str]) -> str:
    return name


def _link(found: re.Match[str]) -> str:
    return found[1] if found[2] in found[1] else f"{found[2]} ({found[1]})"


def _name(user: dict[str, Any]) -> str:
    profile = user.get("profile") or {}
    name = profile.get("display_name") or profile.get("real_name") or user.get("real_name") or user.get("name") or ""
    return " ".join(str(name).split())[:64]


def slack(agent: Agent, bot_token: str, app_token: str, hello: str, only: Iterable[str], per_minute: int, follow: bool,
          api: str) -> Slack:  # fmt: skip
    """See Agent.slack()."""
    names = settle(agent, [bot_token, app_token], only)
    return Slack(agent, hello, names, per_minute, bot_token, app_token, follow, api.rstrip("/"))


async def look(one: Slack) -> str:
    """Try both tokens. Returns who the app is."""
    try:
        me = await one.call("auth.test")
        await one.call("apps.connections.open", one.app_token)
    except Refused as error:
        raise SurefootError(f"Slack says: {error}.") from None
    return f"it is @{me.get('user')} in the workspace {me.get('team')}, and both tokens work."


def make_app(name: str, about: str) -> str:
    """The address of a page of Slack that makes the app with all its settings."""
    title = re.sub(r"[-_]+", " ", name).strip().title()[:35]
    manifest = {
        "display_information": {"name": title} | ({"description": about[:140]} if about else {}),
        "features": {
            "app_home": {
                "home_tab_enabled": False, "messages_tab_enabled": True, "messages_tab_read_only_enabled": False,
            },
            "bot_user": {"display_name": title, "always_online": True},
        },
        "oauth_config": {"scopes": {"bot": _SCOPES}},
        "settings": {
            "event_subscriptions": {"bot_events": ["app_mention", "message.channels", "message.groups", "message.im"]},
            "socket_mode_enabled": True, "org_deploy_enabled": False, "token_rotation_enabled": False,
        },
    }  # fmt: skip
    return f"https://api.slack.com/apps?new_app=1&manifest_json={quote(json.dumps(manifest), safe='')}"
