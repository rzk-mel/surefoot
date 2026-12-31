"""Turn the operations of a web API into tools, from its OpenAPI description."""

from __future__ import annotations

import asyncio
import hashlib
import json
import re
import secrets
import warnings
from collections.abc import Callable, Iterable
from functools import partial
from pathlib import Path
from typing import Any
from urllib.parse import quote, urljoin, urlsplit

from .errors import BadValue, SurefootError
from .journal import call_id
from .models.base import _client
from .outside import Offer, Source, headers_with, plain_name

_METHODS = ("get", "put", "post", "delete", "patch")
_CUT = 1500  # characters of an error that the model gets to read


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
            lists this header, it happens by itself.
        trusted: Nobody outside can write what it returns. See ``Agent(outside=...)``.
    """
    made = OpenAPI(spec, name, base_url, key, headers, only, read, timeout, repeat)
    if as_user and (key or "authorization" in {h.lower() for h in headers or {}}):
        raise SurefootError("as_user= goes without key= and Authorization.")
    if once and not re.fullmatch(r"[\w-]+", once):
        raise SurefootError(f"once= is the name of a header, not {once!r}.")
    made.trusted, made.as_user, made.once = trusted, as_user, once
    return made


class OpenAPI(Source):
    once = ""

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
                once = _take_out(schema, places) or (self.once if method != "get" else "")
                call = partial(self._call, method.upper(), base, path, places, once)
                tags = (method.upper(), *work.get("tags", ()))
                made[called] = Offer(called, about.strip(), schema, call, tags, once=bool(once))
        return list(made.values())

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
                method, url, params=query or None, headers=all_headers, json=body, timeout=self.timeout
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
        headers: dict[str, str] = {once: _once()} if once else {}
        for name, value in arguments.items():
            if value is None or places[name] == "body":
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
        response = await self._send(method, base + path, query, headers, arguments.get("body"), token)
        if response.status_code == 401 and token:  # nothing has happened there, so once more with a new one is safe
            new = await self.token_of(self.user(), refused=token)
            if new != token:
                response = await self._send(method, base + path, query, headers, arguments.get("body"), new)
        text = response.text
        if response.status_code >= 300:
            where = response.headers.get("location")
            raise BadValue(f"the API answered {response.status_code}: {text[:_CUT] or where or 'no details'}")
        return text or f"done ({response.status_code})"


def _once() -> str:
    """The same for the same call, also after a crash, and different for every other one."""
    try:
        return hashlib.sha256(call_id().encode()).hexdigest()[:48]
    except SurefootError:  # the tool was called from normal code
        return secrets.token_hex(24)


def _take_out(schema: dict[str, Any], places: dict[str, str]) -> str:
    """The header for such a key, if the operation has one. The model has nothing to do with it."""
    for name, place in places.items():
        if place == "header" and name.lower() in ("idempotency-key", "x-idempotency-key"):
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
        elif body.get("required"):
            raise BadValue("it needs a body that is not JSON")
    schema = {"type": "object", "properties": properties, "required": required, "additionalProperties": False}
    return schema, places
