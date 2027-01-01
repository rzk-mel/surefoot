"""A chat for a website: ``agent.widget(origins=["https://shop.example"])``, and one line in the page:

<script src="https://agents.example.com/widget.js" data-agent="shop" async></script>
"""

from __future__ import annotations

import hashlib
import ipaddress
import re
import time
from collections import OrderedDict, deque
from collections.abc import Iterable
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any
from urllib.parse import urlsplit

from .errors import SurefootError
from .files import SOUNDS

if TYPE_CHECKING:
    from .agent import Agent

KINDS = (".png", ".jpg", ".jpeg", ".webp", ".gif", ".pdf", ".txt", ".md", ".csv", ".docx", ".xlsx", ".pptx")
MOST, LARGEST = 3, 5_000_000  # files of one message, and bytes of each
_KNOWN = 50_000  # addresses that are remembered to count their messages
TOKEN = re.compile(r"[A-Za-z0-9_-]{32,100}")
TEXTS = ("title", "hello", "placeholder", "send", "open", "close", "new", "person", "waiting", "taken", "failed",
         "limit", "note", "again", "attach", "large", "kind", "remove", "speak", "stop", "discard", "microphone",
         "unheard")  # fmt: skip


@dataclass
class Widget:
    """How the chat of an agent looks on a website, and who may use it."""

    agent: Agent
    origins: set[str]
    color: str
    texts: dict[str, str]
    per_minute: int
    longest: int
    files: bool
    voice: bool
    said: OrderedDict[str, deque[float]] = field(default_factory=OrderedDict, repr=False)

    def too_many(self, address: str) -> bool:
        """Whether somebody writes more than a person would. It is counted in this server only."""
        now = time.monotonic()
        said = self.said.setdefault(address, deque())
        self.said.move_to_end(address)
        while len(self.said) > _KNOWN:
            self.said.popitem(last=False)
        while said and now - said[0] > 60:
            said.popleft()
        if len(said) >= self.per_minute:
            return True
        said.append(now)
        return False

    def shown(self) -> dict[str, Any]:
        """What the page needs. Everybody can read it."""
        heard = SOUNDS if self.agent.ears else ()
        return {"color": self.color, "texts": self.texts, "people": bool(self.agent.people), "longest": self.longest,
                "voice": self.voice,
                "files": sorted({*KINDS, *self.agent.readers, *heard}) if self.files else []}  # fmt: skip


def widget(agent: Agent, origins: Iterable[str], color: str, texts: dict[str, str], per_minute: int,
           longest: int, files: bool, voice: bool) -> Widget:  # fmt: skip
    """See Agent.widget()."""
    if not agent.name:
        raise SurefootError("An agent needs a name for this: Agent(..., name=...).")
    if isinstance(origins, str):
        raise SurefootError("origins= takes a list.")
    clean = set()
    for origin in origins:
        parts = urlsplit(origin)
        if parts.scheme not in ("http", "https") or not parts.netloc or parts.path.strip("/"):
            raise SurefootError(
                f'origins= takes addresses of websites, such as "https://shop.example", not {origin!r}.'
            )
        clean.add(f"{parts.scheme}://{parts.netloc}".lower())
    if voice and agent.ears is None:
        raise SurefootError('voice=True needs somebody who listens: Agent(hear="gpt-transcribe"), or another model.')
    if not re.fullmatch(r"#[0-9a-fA-F]{6}", color):
        raise SurefootError(f'color= is like "#1f6feb", not {color!r}.')
    if wrong := texts.keys() - set(TEXTS):
        raise SurefootError(f"texts= does not know {min(wrong)!r}. Possible: {', '.join(TEXTS)}.")
    return Widget(agent, clean, color, texts, per_minute, longest, files, voice)


def visitor(token: str) -> tuple[str, str]:
    """The user and the chat of somebody without an account. Only whoever has the token can get there."""
    made = hashlib.sha256(token.encode()).hexdigest()
    return f"visitor-{made[:20]}", f"widget {made[20:60]}"


def address_of(peer: str, forwarded: str, proxies: int | None) -> str:
    """The address of whoever asks. What it says about itself counts only if a proxy of yours has added it."""
    said = [a.strip() for a in forwarded.split(",") if a.strip()]
    if proxies is None:
        proxies = 1 if said and _inside(peer) else 0
    found = said[-proxies] if 0 < proxies <= len(said) else peer
    try:
        ip = ipaddress.ip_address(found.strip("[]"))
    except ValueError:
        return peer
    if isinstance(ip, ipaddress.IPv6Address):  # one person has a whole /64
        return str(ipaddress.ip_network((ip, 64), strict=False))
    return str(ip)


def _inside(peer: str) -> bool:
    try:
        return ipaddress.ip_address(peer).is_private
    except ValueError:
        return False


TRY = """<!doctype html>
<html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Try the chat</title><link rel="icon" href="data:,">
<body style="font: 16px/1.5 system-ui; max-width: 40em; margin: 4em auto; padding: 0 1em">
<h1>Try the chat</h1>
<p>The button is at the bottom right. This is the line for your own page:</p>
<pre style="background: #8882; padding: 1em; overflow: auto">
&lt;script src="ADDRESS/widget.js" data-agent="NAME" async&gt;&lt;/script&gt;</pre>
<script src="../../widget.js" data-agent="NAME" async></script>
"""
