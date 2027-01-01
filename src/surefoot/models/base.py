"""What the engine needs from a model, and the shared HTTP part."""

from __future__ import annotations

import asyncio
import json
import os
from collections.abc import AsyncIterator, Mapping
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any
from weakref import WeakKeyDictionary

from ..errors import ModelError, SurefootError
from ..lines import lines_of
from ..schema import strict

if TYPE_CHECKING:
    import httpx

    from ..tools import Tool
    from .places import Place

# Messages are plain dicts:
#   {"role": "user", "text": ...}
#   {"role": "assistant", "text": ..., "calls": [{"id", "name", "args"}], "raw": ..., "by": model}
#   {"role": "tool", "id": ..., "name": ..., "text": ..., "error": bool}
# Those of the user and of tools can have "files": [{"name", "type", "data": base64}], pictures and PDFs.
Message = dict[str, Any]


@dataclass(slots=True)
class Usage:
    """Mostly tokens. ``input`` includes tokens read from the cache and written to it."""

    input: int = 0
    output: int = 0
    cached: int = 0
    cache_write: int = 0
    cache_write_long: int = 0  # written for the longer, more expensive time
    units: dict[str, float] = field(default_factory=dict)  # everything else, such as {"image": 2}; see used()

    def add(self, other: Usage) -> None:
        self.input += other.input
        self.output += other.output
        self.cached += other.cached
        self.cache_write += other.cache_write
        self.cache_write_long += other.cache_write_long
        for unit, quantity in other.units.items():
            self.units[unit] = self.units.get(unit, 0) + quantity


@dataclass(slots=True)
class Request:
    instructions: str
    messages: list[Message]
    tools: list[Tool] = field(default_factory=list)
    schema: dict[str, Any] | None = None
    options: dict[str, Any] = field(default_factory=dict)
    most: int = 0  # tokens that the answer may have, if there is not enough money for more


@dataclass(slots=True)
class Reply:
    """The complete answer to one request."""

    text: str = ""
    calls: list[dict[str, Any]] = field(default_factory=list)
    usage: Usage = field(default_factory=Usage)
    raw: Any = None  # the provider's own form, sent back unchanged on the next turn
    cut: bool = False  # the answer hit the output limit
    batch: bool = False  # it came out of a batch, for half the price


class Model:
    """Base class. ``stream`` yields pieces of text and finally one Reply."""

    name = "model"
    steady: Mapping[str, Any] = {}  # options with which the same question gets the same answer, if there are any
    options: Mapping[str, Any] = {}  # of Use(): only for this model, and they come before those of the agent

    def stream(self, request: Request) -> AsyncIterator[str | Reply]:
        raise NotImplementedError

    takes_pdf = True  # as a file; otherwise it gets the text and pictures of the pages

    async def sees(self) -> bool | None:
        """Whether it can see pictures. None if nobody knows before a try."""
        return None

    def check(self) -> None:
        """Raise early if the model cannot be used, for example without a key."""

    def batches(self) -> Place | None:
        """Where this model answers many questions together, later and cheaper. None if nowhere."""
        return None


_clients: WeakKeyDictionary[asyncio.AbstractEventLoop, httpx.AsyncClient] = WeakKeyDictionary()


def _client() -> httpx.AsyncClient:
    """One client per event loop, so that connections are reused."""
    loop = asyncio.get_running_loop()
    if loop not in _clients:
        import httpx  # here, because it takes most of the import time

        _clients[loop] = httpx.AsyncClient(
            # Reasoning models can stay silent for minutes.
            timeout=httpx.Timeout(600, connect=10),
            limits=httpx.Limits(max_connections=256, max_keepalive_connections=64, keepalive_expiry=60),
        )
    return _clients[loop]


DONE = "surefoot.done"  # the server said that nothing more comes


def within(body: dict[str, Any], most: int, *names: str) -> dict[str, Any]:
    """Limit the length of the answer. The first name is used if the body has none of them yet."""
    if most:
        name = next((n for n in names if body.get(n)), names[0])
        body[name] = min(body.get(name) or most, most)
    return body


def put_together(body: dict[str, Any], options: Mapping[str, Any]) -> dict[str, Any]:
    """Options come first, but they take away neither the tools of the agent nor the form of the answer."""
    made = {**body, **options}
    if body.get("tools") and options.get("tools"):
        made["tools"] = [*body["tools"], *options["tools"]]
    if isinstance(options.get("text"), dict) and "text" in body:
        made["text"] = options["text"] | body["text"]
    return made


class HttpModel(Model):
    """A model behind an HTTP API that streams server-sent events."""

    provider = "The provider"
    key_name = ""
    more_headers: Mapping[str, str] = {}  # of Use()

    def __init__(self, name: str, base_url: str, key_name: str = "") -> None:
        self.model, self.base_url = name, base_url.rstrip("/")
        self.key_name = key_name or self.key_name

    def key(self) -> str:
        return os.environ.get(self.key_name, "") if self.key_name else ""

    def proof(self) -> str:
        """What to look at if the provider does not let us in."""
        return self.key_name or "the key"

    def check(self) -> None:
        if self.key_name and not self.key():
            raise SurefootError(
                f"{self.name} needs a key. Set it in your terminal: export {self.key_name}=... "
                "To try surefoot without a key, run `surefoot demo`."
            )

    def headers(self) -> dict[str, str]:
        return {"Authorization": f"Bearer {self.key()}"} if self.key() else {}

    async def dress(self, method: str, address: str, raw: bytes, headers: dict[str, str]) -> dict[str, str]:
        """Prove who asks, where that is more than a key. ``raw`` is exactly what will be sent."""
        return headers

    async def _post(self, address: str, body: dict[str, Any]) -> dict[str, Any]:
        """What httpx needs to send this."""
        raw = json.dumps(body, ensure_ascii=False, allow_nan=False, separators=(",", ":")).encode("utf-8", "replace")
        headers = self.headers() | {"Content-Type": "application/json"}
        return {"content": raw, "headers": {**await self.dress("POST", address, raw, headers), **self.more_headers}}

    async def events(self, path: str, body: dict[str, Any]) -> AsyncIterator[dict[str, Any]]:
        """Send a request and yield the decoded events."""
        import httpx

        made = await self._post(self.base_url + path, body)
        try:
            async with _client().stream("POST", self.base_url + path, **made) as response:
                if response.status_code != 200:
                    await response.aread()
                    raise self._refused(response)
                async for line in lines_of(response):
                    if line.startswith("data:"):
                        data = line[5:].strip()
                        if data == "[DONE]":
                            yield {DONE: True}
                            return
                        yield json.loads(data)
        except httpx.TransportError as error:
            raise self._unreachable(error) from error

    async def post(self, path: str, body: dict[str, Any], base: str = "") -> dict[str, Any]:
        """Send a request that has one JSON answer."""
        import httpx

        address = (base or self.base_url) + path
        made = await self._post(address, body)
        try:
            response = await _client().post(address, **made)
        except httpx.TransportError as error:
            raise self._unreachable(error) from error
        if response.status_code != 200:
            raise self._refused(response)
        try:
            return dict(response.json())
        except ValueError:
            raise ModelError(f"{self.provider} gave no valid answer.", retry=True) from None

    async def fetch(self, address: str, with_key: bool) -> httpx.Response:
        """Get something from a full address."""
        import httpx

        try:
            response = await _client().get(address, headers=self.headers() if with_key else {})
        except httpx.TransportError as error:
            raise self._unreachable(error) from error
        if response.status_code != 200:
            raise self._refused(response)
        return response

    async def send(
        self, method: str, address: str, headers: dict[str, str] | None = None, **more: Any
    ) -> httpx.Response:
        """Any other request to a full address, such as the upload of a file. Empty headers are left out."""
        import httpx

        own = {k: v for k, v in (await self.dress(method, address, b"", self.headers())).items() if v}
        own = {k: v for k, v in {**own, **(headers or {}), **self.more_headers}.items() if v}
        try:
            response = await _client().request(method, address, headers=own, **more)
        except httpx.TransportError as error:
            raise self._unreachable(error) from error
        if response.status_code >= 300:
            raise self._refused(response)
        return response

    def _unreachable(self, error: Exception) -> ModelError:
        local = "localhost" in self.base_url or "127.0.0.1" in self.base_url
        hint = " Is the local model server running?" if local else ""
        # A server on this computer that is not running will not appear by waiting.
        return ModelError(f"{self.provider} cannot be reached: {error!r}.{hint}", retry=not local)

    def _refused(self, response: httpx.Response) -> ModelError:
        status = response.status_code
        asked: Any = response.headers.get("retry-after", 0)
        detail: Any = None
        try:
            detail = response.json()
            detail = detail[0] if isinstance(detail, list) else detail
            message = detail["error"]["message"] if isinstance(detail["error"], dict) else detail["error"]
            slip = isinstance(detail["error"], dict) and detail["error"].get("code") == "tool_use_failed"
        except (ValueError, KeyError, TypeError, IndexError):
            message, slip = response.text[:300], False
            if isinstance(detail, dict):  # Cohere and Voyage
                message = str(detail.get("message") or detail.get("detail") or message)[:300]
        else:
            if isinstance(detail["error"], dict) and isinstance(more := detail["error"].get("details"), list):
                # Google puts the time to wait here, for example "7.3s".
                delays = [d["retryDelay"] for d in more if isinstance(d, dict) and "retryDelay" in d]
                asked = str(delays[0]).removesuffix("s") if delays else asked
        hint = {
            401: f" Check {self.proof()}.",
            403: f" Check {self.proof()}." if self.key_name.startswith(("AWS", "AZURE")) else "",
            404: f" Check the model name {self.model!r}.",
        }.get(status, "")
        try:
            wait = float(asked)
        except ValueError:
            wait = 0
        # Groq checks the calls of the model and refuses wrong ones, but the next try is often right.
        retry = status in (408, 409, 429) or status >= 500 or slip
        return ModelError(f"{self.provider} answered {status}: {message}{hint}", status=status, retry=retry, wait=wait)


def answer_schema(schema: dict[str, Any]) -> dict[str, Any]:
    made: dict[str, Any] = strict(schema)
    return made


def arguments(text: str) -> dict[str, Any]:
    """Decode the arguments of a call. Broken JSON becomes an entry that the engine reports back to the model."""
    try:
        made = json.loads(text or "{}")
    except ValueError:
        made = None
    return made if isinstance(made, dict) else {"__broken__": text}
