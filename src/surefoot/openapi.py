"""Turn the operations of a web API into tools, from its OpenAPI description."""

from __future__ import annotations

import asyncio
import contextlib
import hashlib
import json
import re
import secrets
import uuid
import warnings
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass
from functools import partial
from pathlib import Path
from typing import Any
from urllib.parse import quote, urlencode, urljoin, urlsplit

from .errors import BadValue, SurefootError
from .journal import call_id
from .models.base import _client
from .outside import Offer, Source, headers_with, plain_name
from .tools import seconds_of

_METHODS = ("get", "put", "post", "delete", "patch")
_KEYS = ("idempotency-key", "x-idempotency-key", "paypal-request-id", "cko-idempotency-key", "x-payout-idempotency")
_USUAL = "1h"  # how long a service that we do not know surely remembers its keys

# Services that take a key with every request of a kind, but do not say so in their description. From their own
# documentation: the address, the operations, the header, and for how long a key counts.
_SERVICES = [
    (r"api\.stripe\.com", r"POST /v\d/.*", "Idempotency-Key", "24h"),
    (r"api\.mollie\.com", r"POST .*", "Idempotency-Key", "1h"),
    (r"api\.resend\.com", r"POST /emails(/batch)?", "Idempotency-Key", "24h"),
    (r"([\w-]+\.)+adyen(payments)?\.com", r"POST .*", "idempotency-key", "7d"),
    (r"api(\.sandbox)?\.midtrans\.com", r"POST (?!.*/(token|account)\b).*", "Idempotency-Key", "5m"),
]
_CUT = 1500  # characters of an error that the model gets to read


@dataclass(frozen=True)
class Look:
    """How surefoot sees by itself whether an operation was done: ``look={"createPayment": Look("findPayments", ...)}``.

    Args:
        find: The operation that finds what was made, such as a search or a list.
        by: The parameter of it that gets the reference.
        put: Where the reference goes when it is made: ``"body.reference"``, or the name of a parameter. surefoot fills
            it in, and the model does not see it.
        length: The most letters that the service takes there.
    """

    find: str
    by: str
    put: str
    length: int = 32


class _Answered(BadValue):
    def __init__(self, status: int, text: str) -> None:
        super().__init__(f"the API answered {status}: {text}")
        self.status = status


def from_openapi(
    spec: str | Path | dict[str, Any],
    *,
    name: str = "",
    base_url: str = "",
    key: str = "",
    headers: dict[str, str] | None = None,
    only: Iterable[str] | None = None,
    read: Iterable[str] = (),
    repeat: Iterable[str] = (),
    timeout: float = 30,
    trusted: bool = False,
    as_user: Callable[[Any], Any] | None = None,
    once: str = "",
    once_for: float | str = "",
    look: Mapping[str, Look] | None = None,
) -> Source:
    """The operations of a web API, for ``Agent(tools=[from_openapi(...)])``.

    Args:
        spec: A file, an address, or the description as a dict. OpenAPI 3, as JSON or YAML.
        name: A short name that goes in front of every tool name.
        base_url: Where the API is, if the description does not say it.
        key: The name of the environment variable with the key. It is sent as ``Authorization: Bearer``.
        headers: Other headers. ``"$NAME"`` inside a value is replaced by that environment variable.
        only: Use just these operations, by operationId, or by tag.
        read: Operations that only look things up. All others ask before they run. ``["GET"]``
            stands for all GET requests.
        repeat: Operations that do no harm if they run twice, such as ``["PUT", "DELETE"]`` if your API keeps to the
            rules of HTTP. See ``Agent(durable=True)``.
        timeout: Seconds for one request.
        as_user: Gets the user and returns the token of that user, so that the service sees who it is and allows only
            what this person may do: ``as_user=Wallet().of("crm")``, or a function of your own.
        once: The name of the header in which the service takes a key for each request, so that it does nothing twice,
            such as ``"Idempotency-Key"``. surefoot sends the same key again after a crash. If the description
            lists this header, it happens by itself, and for services such as Stripe, Adyen, Mollie and Resend, too.
        once_for: For how long the service remembers its keys. After that, a person has to say whether it was done.
        look: How to see whether an operation was done, for services without such keys. See ``Look``.
        trusted: Nobody outside can write what it returns. See ``Agent(outside=...)``.
    """
    made = OpenAPI(spec, name, base_url, key, headers, only, read, timeout, repeat)
    if as_user and (key or "authorization" in {h.lower() for h in headers or {}}):
        raise SurefootError("as_user= goes without key= and Authorization.")
    if once and not re.fullmatch(r"[\w-]+", once):
        raise SurefootError(f"once= is the name of a header, not {once!r}.")
    made.trusted, made.as_user, made.once, made.look = trusted, as_user, once, dict(look or {})
    made.once_for = seconds_of(once_for, "once_for") if once_for else 0
    return made


class OpenAPI(Source):
    once = ""
    once_for: float = 0
    look: Mapping[str, Look] = {}

    def __init__(
        self,
        spec: str | Path | dict[str, Any],
        name: str,
        base_url: str,
        key: str,
        headers: dict[str, str] | None,
        only: Iterable[str] | None,
        read: Iterable[str],
        timeout: float,
        repeat: Iterable[str] = (),
    ) -> None:
        self.spec, self.base_url, self.key, self.headers = spec, base_url, key, headers
        if isinstance(spec, dict):
            label = str(spec.get("info", {}).get("title", "API"))
        elif _is_url(spec):
            label = f"{urlsplit(str(spec)).hostname}{urlsplit(str(spec)).path}"
        else:
            label = Path(spec).name
        super().__init__(label, name, only, read, timeout, repeat)

    async def offers(self) -> list[Offer]:
        spec = await self._load()
        if not str(spec.get("openapi", "")).startswith("3."):
            raise SurefootError(f"{self.label} is not an OpenAPI 3 description.")
        base = self._base(spec)
        made: dict[str, Offer] = {}
        for path, item in (spec.get("paths") or {}).items():
            item = _follow(spec, item)
            for method in (m for m in _METHODS if m in item):
                work = item[method]
                called = plain_name(work.get("operationId") or "_".join([method, *re.findall(r"[\w-]+", path)]))
                if called in made:
                    raise SurefootError(f"{self.label} has two operations called {called!r}.")
                listed = [*item.get("parameters", []), *work.get("parameters", [])]
                try:
                    schema, places = _arguments(spec, listed, work)
                except BadValue as error:
                    warnings.warn(f"{self.label}: {called!r} is left out: {error}", stacklevel=2)
                    continue
                about = work.get("description") or work.get("summary") or f"{method.upper()} {path}"
                once, seconds = self._key_for(method.upper(), base + path, schema, places)
                call = partial(self._call, method.upper(), base, path, places, once)
                tags = (method.upper(), *work.get("tags", ()))
                made[called] = Offer(called, about.strip(), schema, call, tags, once_for=seconds if once else 0)
        for name, look in self.look.items():
            self._add_look(made, name, look)
        return list(made.values())

    def _key_for(self, method: str, url: str, schema: dict[str, Any], places: dict[str, str]) -> tuple[str, float]:
        """The header for a key that keeps the service from doing it twice, and how long that holds."""
        parts = urlsplit(url)
        listed = _take_out(schema, places)
        for host, what, header, seconds in _SERVICES:
            if re.fullmatch(host, parts.hostname or "") and re.fullmatch(what, f"{method} {parts.path}"):
                return listed or self.once or header, self.once_for or seconds_of(seconds, "once_for")
        return listed or (self.once if method != "GET" else ""), self.once_for or seconds_of(_USUAL, "once_for")

    def _add_look(self, made: dict[str, Offer], name: str, look: Look) -> None:
        for wanted in (name, look.find):
            if wanted not in made:
                raise SurefootError(f"look=: {self.label} has no operation {wanted!r}.")
        offer, find = made[name], made[look.find].call
        if look.by not in made[look.find].schema["properties"]:
            raise SurefootError(f"look=: {look.find!r} has no parameter {look.by!r}.")
        way = look.put.split(".")
        if not _hide(offer.schema, way):
            raise SurefootError(f"look=: {name!r} has no place {look.put!r}.")
        make = offer.call

        async def call(arguments: dict[str, Any]) -> Any:
            return await make(_put(arguments, way, _reference(_call_or_none(), look.length)))

        async def was_done(key: str) -> Any:
            reference = _reference(key, look.length)
            try:
                text = await find({look.by: reference})
            except _Answered as error:
                if error.status == 404:
                    return None
                raise
            return _with(text, way[-1], reference)

        offer.call, offer.was_done = call, was_done

    async def _load(self) -> dict[str, Any]:
        if isinstance(self.spec, dict):
            return self.spec
        if _is_url(self.spec):
            response = await self._send("GET", str(self.spec), {}, {})
            if response.status_code != 200:
                raise SurefootError(f"{self.label} answered {response.status_code}.")
            text = response.text
        else:
            try:
                text = await asyncio.to_thread(Path(self.spec).read_text, "utf-8")
            except OSError as error:
                raise SurefootError(f"{self.spec} cannot be read: {error}") from None
        return _decode(text, self.label)

    def _base(self, spec: dict[str, Any]) -> str:
        if self.base_url:
            return self.base_url.rstrip("/")
        server = (spec.get("servers") or [{"url": ""}])[0]
        url: str = server.get("url", "")
        for variable, about in (server.get("variables") or {}).items():
            url = url.replace(f"{{{variable}}}", str(about.get("default", "")))
        if not _is_url(url) and _is_url(self.spec):
            url = urljoin(str(self.spec), url)
        if not _is_url(url):
            raise SurefootError(f"{self.label} does not say where the API is. Pass base_url='https://...'.")
        return url.rstrip("/")

    async def _send(self, method: str, url: str, query: Any, headers: dict[str, str], body: Any = None,
                    token: str = "") -> Any:  # fmt: skip
        import httpx

        all_headers = {**headers, **headers_with(self.key, self.headers)}
        if token:
            all_headers = {k: v for k, v in all_headers.items() if k.lower() != "authorization"}
            all_headers["Authorization"] = f"Bearer {token}"
        try:
            return await _client().request(
                method,
                url,
                params=query or None,
                headers=all_headers,
                timeout=self.timeout,
                **({"content": body.text} if isinstance(body, _Form) else {"json": body}),
            )
        except httpx.TimeoutException:
            raise SurefootError(f"{self.label} did not answer within {self.timeout:g} seconds.") from None
        except httpx.TransportError as error:
            raise SurefootError(f"{self.label} cannot be reached: {error!r}") from error

    async def _call(self, method: str, base: str, path: str, places: dict[str, str], once: str,
                    arguments: dict[str, Any]) -> Any:  # fmt: skip
        if unknown := [a for a in arguments if a not in places]:
            raise BadValue(f"unknown field {unknown[0]}; allowed: {', '.join(places) or 'none'}")
        query: list[tuple[str, str]] = []
        headers: dict[str, str] = {once: _reference(_call_or_none())} if once else {}
        for name, value in arguments.items():
            if value is None or places[name].startswith("body"):
                continue
            if places[name] == "path":
                text = _plain(value)
                if text in ("", ".", ".."):  # would point to another operation
                    raise BadValue(f"{name}: {text!r} is not possible here")
                path = path.replace(f"{{{name}}}", quote(text, safe=""))
            elif places[name] == "header":
                headers[name] = _plain(value)
            else:
                query += [(name, _plain(v)) for v in (value if isinstance(value, list) else [value])]
        if missing := re.search(r"\{([^}]+)\}", path):
            raise BadValue(f"missing field {missing[1]}")
        token = await self.token_of(self.user()) if self.as_user else ""
        body = arguments.get("body")
        if places.get("body", "").startswith("body form"):
            headers["Content-Type"] = "application/x-www-form-urlencoded"
            body = _Form(body or {}, places["body"].split()[2:])
        response = await self._send(method, base + path, query, headers, body, token)
        if response.status_code == 401 and token:  # nothing has happened there, so once more with a new one is safe
            new = await self.token_of(self.user(), refused=token)
            if new != token:
                response = await self._send(method, base + path, query, headers, body, new)
        text = response.text
        if response.status_code >= 300:
            where = response.headers.get("location")
            raise _Answered(response.status_code, text[:_CUT] or where or "no details")
        return text or f"done ({response.status_code})"


class _Form:
    """A body as forms of websites have it. Some services want what is inside of something as ``a[b]=c``."""

    def __init__(self, body: dict[str, Any], deep: list[str]) -> None:
        pairs: list[tuple[str, str]] = []

        def add(name: str, value: Any) -> None:
            if isinstance(value, dict):
                for key, inside in value.items():
                    add(f"{name}[{key}]", inside)
            elif isinstance(value, list):
                for number, inside in enumerate(value):
                    add(f"{name}[{number}]", inside)
            elif value is not None:
                pairs.append((name, _plain(value)))

        for name, value in body.items():
            if name in deep:
                add(name, value)
            elif value is not None:
                every = value if isinstance(value, list) else [value]
                pairs += [(name, json.dumps(v) if isinstance(v, dict) else _plain(v)) for v in every]
        self.text = urlencode(pairs)


def _call_or_none() -> str:
    try:
        return call_id()
    except SurefootError:  # the tool was called from normal code
        return ""


def _reference(call: str, length: int = 36) -> str:
    """The same for the same call, also after a crash, and different for every other one. As a UUID if there is room."""
    made = uuid.UUID(bytes=hashlib.sha256(call.encode()).digest()[:16] if call else secrets.token_bytes(16), version=4)
    return str(made) if length >= 36 else made.hex[:length]


def _put(arguments: dict[str, Any], way: list[str], value: str) -> dict[str, Any]:
    first, *rest = way
    inside = _put(arguments.get(first) or {}, rest, value) if rest else value
    return {**arguments, first: inside}


def _hide(schema: dict[str, Any], way: list[str]) -> bool:
    """Take a place out of what the model sees."""
    first, *rest = way
    if first not in schema.get("properties", {}):
        return False
    if rest:
        return _hide(schema["properties"][first], rest)
    del schema["properties"][first]
    schema["required"] = [r for r in schema.get("required", []) if r != first]
    return True


def _with(text: str, name: str, reference: str) -> str | None:
    """The answer if it is about this reference, and None if there is nothing of it."""
    if reference not in text:
        return None

    def has(value: Any) -> bool:
        if isinstance(value, dict):
            return value.get(name) == reference or any(map(has, value.values()))
        return isinstance(value, list) and any(map(has, value))

    with contextlib.suppress(ValueError):
        if has(json.loads(text)):
            return text
    raise SurefootError(f"the answer has the reference, but not as {name!r}, so it can also be only what was asked for")


def _take_out(schema: dict[str, Any], places: dict[str, str]) -> str:
    """The header for such a key, if the operation has one. The model has nothing to do with it."""
    for name, place in places.items():
        if place == "header" and name.lower() in _KEYS:
            del places[name]
            del schema["properties"][name]
            schema["required"] = [r for r in schema["required"] if r != name]
            return name
    return ""


def _is_url(value: Any) -> bool:
    return isinstance(value, str) and bool(re.match(r"https?://", value))


def _plain(value: Any) -> str:
    if isinstance(value, bool):
        return "true" if value else "false"
    return ",".join(map(_plain, value)) if isinstance(value, list) else str(value)


def _decode(text: str, label: str) -> dict[str, Any]:
    try:
        made = json.loads(text)
    except ValueError:
        try:
            import yaml  # type: ignore[import-untyped]
        except ImportError:
            raise SurefootError(f"{label} is YAML. Install the reader for it: pip install pyyaml") from None
        try:
            made = yaml.safe_load(text)
        except yaml.YAMLError as error:
            raise SurefootError(f"{label} is neither JSON nor YAML: {error}") from None
    if not isinstance(made, dict):
        raise SurefootError(f"{label} is not an OpenAPI description.")
    return made


def _follow(spec: dict[str, Any], node: Any) -> Any:
    """The target of a reference inside the same description."""
    for _ in range(20):
        if not isinstance(node, dict) or "$ref" not in node:
            return node
        ref = node["$ref"]
        if not ref.startswith("#/"):
            raise SurefootError(f"The description points to another file ({ref}), which surefoot does not follow.")
        node = spec
        for step in ref[2:].split("/"):
            step = step.replace("~1", "/").replace("~0", "~")
            if not isinstance(node, dict) or step not in node:
                raise SurefootError(f"The description points to {ref}, which does not exist.")
            node = node[step]
    raise SurefootError("The description has references that go in a circle.")


def _whole(spec: dict[str, Any], node: Any, inside: tuple[str, ...] = ()) -> Any:
    """A schema without references. A type that contains itself ends where it repeats."""
    if isinstance(node, list):
        return [_whole(spec, n, inside) for n in node]
    if not isinstance(node, dict):
        return node
    if isinstance(ref := node.get("$ref"), str):
        if ref in inside:
            return {}
        rest = {k: v for k, v in node.items() if k != "$ref"}
        return {**_whole(spec, _follow(spec, node), (*inside, ref)), **rest}
    unused = ("xml", "externalDocs", "discriminator", "example", "examples", "deprecated")
    made: dict[str, Any] = {}
    for name, value in node.items():
        if name == "properties" and isinstance(value, dict):
            made[name] = {k: _whole(spec, v, inside) for k, v in value.items()
                          if not (isinstance(v, dict) and v.get("readOnly"))}  # fmt: skip
        elif name not in unused and not name.startswith("x-"):
            made[name] = _whole(spec, value, inside)
    if made.pop("nullable", False) and isinstance(made.get("type"), str):  # how OpenAPI 3.0 says it
        made["type"] = [made["type"], "null"]
    if "properties" in made and "required" in made:
        made["required"] = [r for r in made["required"] if r in made["properties"]]
    return made


def _arguments(spec: dict[str, Any], listed: list[Any], work: dict[str, Any]) -> tuple[dict[str, Any], dict[str, str]]:
    """The schema for the model, and where each value goes."""
    properties: dict[str, Any] = {}
    places: dict[str, str] = {}
    required: list[str] = []
    for item in listed:
        one = _follow(spec, item)
        name, place = one["name"], one["in"]
        if place == "cookie" or (place == "header" and name.lower() in ("accept", "content-type", "authorization")):
            continue
        content: Any = next(iter((one.get("content") or {}).values()), {})
        properties[name] = _whole(spec, one.get("schema") or content.get("schema") or {"type": "string"})
        if one.get("description"):
            properties[name] = {**properties[name], "description": one["description"].strip()}
        places[name] = place
        if (one.get("required") or place == "path") and name not in required:
            required.append(name)
    body = _follow(spec, work.get("requestBody") or {})
    kinds = body.get("content") or {}
    if kinds:
        kind = next((k for k in kinds if re.match(r"application/(.+\+)?json", k)), None)
        if kind and "body" not in properties:
            properties["body"] = _whole(spec, kinds[kind].get("schema") or {})
            places["body"] = "body"
            if body.get("required"):
                required.append("body")
        elif (form := "application/x-www-form-urlencoded") in kinds and "body" not in properties:
            properties["body"] = _whole(spec, kinds[form].get("schema") or {})
            deep = [n for n, e in (kinds[form].get("encoding") or {}).items() if e.get("style") == "deepObject"]
            places["body"] = " ".join(["body form", *deep])
            if properties["body"].get("required"):
                required.append("body")
        elif body.get("required"):
            raise BadValue("it needs a body that is not JSON or a form")
    schema = {"type": "object", "properties": properties, "required": required, "additionalProperties": False}
    return schema, places
