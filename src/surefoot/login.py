"""Log in to MCP servers in the browser (OAuth 2.1), with `surefoot login`.

A run never opens a browser by itself. It uses what the command has stored, and
renews it when it runs out.
"""

from __future__ import annotations

import asyncio
import base64
import contextlib
import hashlib
import html
import json
import os
import re
import secrets
import time
import webbrowser
from collections.abc import Callable
from http.server import BaseHTTPRequestHandler
from pathlib import Path
from typing import TYPE_CHECKING, Any
from urllib.parse import parse_qs, quote_plus, urlencode, urlsplit

from .database import changing, thing
from .errors import SurefootError
from .models.base import _client
from .settings import settings
from .vault import seal, unseal

if TYPE_CHECKING:
    from .mcp import MCP

# What surefoot says about itself to login servers that want to read it. The file is docs/client.json.
CLIENT = "https://rzk-mel.github.io/surefoot/client.json"
PORTS = (4199, 4198, 4197)  # where the browser comes back to, if the login server has to know it before
_WAIT = 300  # seconds for the person in the browser
_local = ("127.0.0.1", "localhost", "::1")


# -- the store -------------------------------------------------------------


def _file() -> Path:
    return Path(os.environ.get("SUREFOOT_HOME") or Path.home() / ".surefoot") / "logins.json"


def _read() -> dict[str, dict[str, Any]]:
    try:
        text = thing("logins") or "{}" if settings().database else _file().read_text("utf-8")
        return _opened(text)
    except FileNotFoundError:
        return {}


def _opened(text: str) -> dict[str, dict[str, Any]]:
    try:
        kept = dict(json.loads(text))
        if "by" in kept:
            return dict(json.loads(unseal(kept)))
    except (ValueError, KeyError):
        where = "The stored login" if settings().database else _file()
        raise SurefootError(f"{where} is damaged. Delete it and log in again.") from None
    if kept and not settings().database:
        _write(kept)  # from the first version, which did not encrypt
    return kept


def _write(logins: dict[str, dict[str, Any]]) -> None:
    text = seal(json.dumps(logins))
    file = _file()
    file.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    new = file.with_name(f"{file.name}.{secrets.token_hex(4)}")
    # Only for this user from the first moment, and never half written.
    with os.fdopen(os.open(new, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600), "w", encoding="utf-8") as out:
        out.write(text)
    new.replace(file)


def _keep(url: str, login: dict[str, Any] | None) -> None:
    if settings().database:
        with changing("logins") as now:
            now[0] = seal(json.dumps(_changed(_opened(now[0] or "{}"), url, login)))
    else:
        _write(_changed(_read(), url, login))


def _changed(logins: dict[str, Any], url: str, login: dict[str, Any] | None) -> dict[str, Any]:
    return {u: kept for u, kept in logins.items() if u != url} | ({url: login} if login else {})


def forget(url: str) -> bool:
    known = url in _read()
    if known:
        _keep(url, None)
    return known


async def token_for(url: str, refused: str = "") -> str:
    """The token for a server, renewed if it is old or if it is the one that was refused. Empty without a login."""
    if not settings().database and not _file().exists():
        return ""
    login = (await asyncio.to_thread(_read)).get(url)  # the keychain may ask the user something
    if not login or not login.get("access_token"):
        return ""
    if login["access_token"] == refused or login.get("expires", float("inf")) < time.time() + 30:
        if not login.get("refresh_token"):
            return ""
        form = {"grant_type": "refresh_token", "refresh_token": login["refresh_token"], "resource": login["resource"]}
        try:
            answer = await _token(login, form)
        except _NotAllowed:
            newer = _read().get(url, {})  # another program may have renewed it at the same moment
            same = newer.get("access_token") == login["access_token"]
            return "" if same else str(newer.get("access_token", ""))
        login = _with(login, answer)
        _keep(url, login)
    return str(login["access_token"])


def needs_more(url: str, scope: str) -> None:
    """Remember rights that a server asked for, so that the next login includes them."""
    if login := _read().get(url):
        _keep(url, {**login, "scope": _union(login.get("scope", ""), scope)})


def _union(*scopes: str) -> str:
    return " ".join(dict.fromkeys(" ".join(scopes).split()))


def _with(login: dict[str, Any], answer: dict[str, Any]) -> dict[str, Any]:
    if str(answer.get("token_type", "bearer")).lower() != "bearer" or not answer.get("access_token"):
        raise SurefootError("The login server gave no token that can be used.")
    made = {**login, "access_token": answer["access_token"]}
    made.pop("expires", None)
    if answer.get("expires_in"):
        made["expires"] = time.time() + float(answer["expires_in"])
    if answer.get("refresh_token"):
        made["refresh_token"] = answer["refresh_token"]
    return made


# -- finding the way -------------------------------------------------------


def challenge(header: str) -> dict[str, str]:
    """The values in a WWW-Authenticate header."""
    found = re.findall(r'([A-Za-z_]+)\s*=\s*(?:"((?:[^"\\]|\\.)*)"|([^\s,"]+))', header)
    return {name.lower(): quoted or bare for name, quoted, bare in found}


def _safe(url: Any, near: str) -> str:
    """Only https, except for servers on this computer. Also keeps file: and the like out of the browser."""
    parts = urlsplit(str(url))
    both_local = parts.hostname in _local and urlsplit(near).hostname in _local
    if not (parts.scheme == "https" or (parts.scheme == "http" and both_local)) or not parts.hostname:
        raise SurefootError(f"The login uses {url!r}, which is not a safe address.")
    return str(url)


async def _get(url: str) -> dict[str, Any] | None:
    import httpx

    try:
        response = await _client().get(url, headers={"Accept": "application/json"}, timeout=20)
        made = response.json() if response.status_code == 200 else None
    except (httpx.HTTPError, ValueError):
        return None
    return made if isinstance(made, dict) else None


def _well_known(url: str, kind: str, append: bool = False) -> str:
    parts = urlsplit(url)
    path, origin = parts.path.rstrip("/"), f"{parts.scheme}://{parts.netloc}"
    return f"{origin}{path}/.well-known/{kind}" if append else f"{origin}/.well-known/{kind}{path}"


async def _resource(url: str, told: dict[str, str]) -> tuple[str, str, str]:
    """The name of the server for its login server, the login server, and the rights to ask for."""
    _safe(url, url)
    ours = urlsplit(url)
    origin = f"{ours.scheme}://{ours.netloc}"
    places = [_well_known(url, "oauth-protected-resource"), _well_known(origin, "oauth-protected-resource")]
    if told.get("resource_metadata"):
        places = [_safe(told["resource_metadata"], url)]
    for place in dict.fromkeys(places):
        if about := await _get(place):
            name = str(about.get("resource", ""))
            theirs = urlsplit(name)
            inside = f"{ours.path.rstrip('/')}/".startswith(f"{theirs.path.rstrip('/')}/")
            if (ours.scheme, ours.netloc.lower()) != (theirs.scheme, theirs.netloc.lower()) or not inside:
                raise SurefootError(f"{url} says that it is {name!r}. That does not fit, so the login stops here.")
            servers = about.get("authorization_servers") or [origin]
            scope = told.get("scope") or " ".join(about.get("scopes_supported") or ())
            return name, _safe(servers[0], url), scope
    return url, origin, told.get("scope", "")  # servers from before June 2025 are their own login server


async def _login_server(issuer: str) -> dict[str, Any]:
    kinds = ("oauth-authorization-server", "openid-configuration")
    places = [_well_known(issuer, k) for k in kinds] + [_well_known(issuer, kinds[1], append=True)]
    for place in dict.fromkeys(places):
        about = await _get(place)
        if about is None:
            continue
        if str(about.get("issuer")).rstrip("/") != issuer.rstrip("/"):
            raise SurefootError(f"The login server {issuer} calls itself {about.get('issuer')!r}. That is not safe.")
        if "S256" not in (about.get("code_challenge_methods_supported") or ()):
            raise SurefootError(f"The login server {issuer} does not protect the login (PKCE), so surefoot refuses it.")
        for need in ("authorization_endpoint", "token_endpoint"):
            _safe(about.get(need), issuer)
        return about
    raise SurefootError(f"{issuer} does not say how to log in.")


# -- the login -------------------------------------------------------------


class _NotAllowed(Exception):
    pass


async def _post(url: str, **what: Any) -> Any:
    import httpx

    try:
        return await _client().post(url, timeout=30, **what)
    except httpx.HTTPError as error:
        raise SurefootError(f"The login server cannot be reached: {error!r}") from error


async def _token(client: dict[str, Any], form: dict[str, str]) -> dict[str, Any]:
    headers = {"Accept": "application/json"}
    form = {**form, "client_id": client["client_id"]}
    if secret := client.get("client_secret"):
        if client.get("auth_method") == "client_secret_post":
            form["client_secret"] = secret
        else:
            pair = f"{quote_plus(client['client_id'])}:{quote_plus(secret)}"
            headers["Authorization"] = "Basic " + base64.b64encode(pair.encode()).decode()
    response = await _post(client["token_endpoint"], data=form, headers=headers)
    try:
        answer = response.json()
    except ValueError:
        answer = {}
    if response.status_code != 200 or not isinstance(answer, dict):
        why = answer.get("error_description") or answer.get("error") if isinstance(answer, dict) else ""
        raise _NotAllowed(f"the login server answered {response.status_code}{f': {why}' if why else ''}")
    return answer


async def _register(about: dict[str, Any], redirect: str) -> dict[str, Any]:
    wanted = {
        "client_name": "surefoot",
        "client_uri": "https://github.com/rzk-mel/surefoot",
        "redirect_uris": [redirect],
        "application_type": "native",
        "grant_types": ["authorization_code", "refresh_token"],
        "response_types": ["code"],
        "token_endpoint_auth_method": "none",
    }
    response = await _post(_safe(about["registration_endpoint"], about["issuer"]), json=wanted)
    with contextlib.suppress(ValueError):
        made = response.json()
        if response.status_code in (200, 201) and made.get("client_id"):
            return {
                "client_id": made["client_id"],
                "client_secret": made.get("client_secret", ""),
                "auth_method": made.get("token_endpoint_auth_method", "client_secret_basic"),
            }
    raise SurefootError(f"The login server does not accept surefoot: {response.status_code} {response.text[:300]}")


async def _who(source: MCP, about: dict[str, Any]) -> tuple[dict[str, Any], tuple[int, ...]]:
    """As whom to log in, and where the browser may come back to. Empty if surefoot has to register first."""
    if source.client_id:
        return {"client_id": source.client_id, "client_secret": source.secret()}, PORTS[:1]
    reads = about.get("client_id_metadata_document_supported") is True
    if reads and ((await _get(CLIENT)) or {}).get("client_id") == CLIENT:
        return {"client_id": CLIENT}, PORTS
    if about.get("registration_endpoint"):
        return {}, (0,)
    why = f"wants to read {CLIENT}, which cannot be reached" if reads else "only lets in programs it knows"
    raise SurefootError(
        f"{about['issuer']} {why}. Register a program there by hand with the address "
        f"http://127.0.0.1:{PORTS[0]}/callback, and pass its id: MCP(..., client_id='...')."
    )


async def login(source: MCP, say: Callable[[str], None] = print, show: Callable[[str], Any] | None = None) -> bool:
    """Log in to one server. False if it needs no login."""
    url = source.url
    told = await source.knock()
    if told is None:
        return False
    old = _read().get(url, {})
    resource, issuer, scope = await _resource(url, told)
    about = await _login_server(issuer)
    await asyncio.to_thread(seal, "")  # better now than after the person has logged in
    client, ports = await _who(source, about)
    if old.get("issuer") == issuer:
        scope = _union(old.get("scope", ""), scope)
    with _Callback(ports) as callback:
        client = client or await _register(about, callback.address)
        client |= {"token_endpoint": about["token_endpoint"], "issuer": issuer, "resource": resource, "scope": scope}
        verifier, state = secrets.token_urlsafe(48), secrets.token_urlsafe(24)
        proof = base64.urlsafe_b64encode(hashlib.sha256(verifier.encode()).digest()).decode().rstrip("=")
        ask = {
            "response_type": "code", "client_id": client["client_id"], "redirect_uri": callback.address,
            "code_challenge": proof, "code_challenge_method": "S256", "state": state, "resource": resource,
        } | ({"scope": scope} if scope else {})  # fmt: skip
        start = about["authorization_endpoint"]
        address = f"{start}{'&' if '?' in start else '?'}{urlencode(ask)}"
        say(f"Log in to {source.label} in your browser. If it does not open, use this address:\n{address}")
        await asyncio.to_thread(show or webbrowser.open, address)
        code = _checked(await callback.wait(), state, about)
        form = {
            "grant_type": "authorization_code", "code": code, "redirect_uri": callback.address,
            "code_verifier": verifier, "resource": resource,
        }  # fmt: skip
        try:
            _keep(url, _with(client, await _token(client, form)))
        except _NotAllowed as error:
            raise SurefootError(f"The login did not work: {error}.") from None
    return True


def _checked(answer: dict[str, str], state: str, about: dict[str, Any]) -> str:
    """The code from the answer, if the answer really belongs to this login."""
    if not secrets.compare_digest(answer.get("state", "").encode(), state.encode()):
        raise SurefootError("The answer from the browser belongs to another login. Try again.")
    sure = about.get("authorization_response_iss_parameter_supported") is True
    if ("iss" in answer or sure) and answer.get("iss") != about["issuer"]:
        raise SurefootError("The answer from the browser came from another login server. The login stops here.")
    if "code" not in answer:
        why = answer.get("error_description") or answer.get("error") or "no reason given"
        raise SurefootError(f"The login was not allowed: {why}.")
    return answer["code"]


class _Callback:
    """Listens on this computer until the browser comes back."""

    def __init__(self, ports: tuple[int, ...]) -> None:
        self.ports = ports

    def __enter__(self) -> _Callback:
        import threading

        from .dev.server import _Server

        loop = asyncio.get_running_loop()
        self._answer: asyncio.Future[dict[str, str]] = loop.create_future()

        def arrived(answer: dict[str, str]) -> None:
            if not self._answer.done():
                self._answer.set_result(answer)

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *_: Any) -> None:
                pass

            def do_GET(self) -> None:
                parts = urlsplit(self.path)
                ours = parts.path == "/callback"
                answer = {k: v[0] for k, v in parse_qs(parts.query).items()}
                text = "This is not part of a login." if not ours else "You can close this window."
                if ours and "error" in answer:
                    text = "The login was not allowed. You can close this window."
                body = f"<!doctype html><meta charset=utf-8><title>surefoot</title><p>{html.escape(text)}".encode()
                self.send_response(200 if ours else 404)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(body)))
                self.send_header("Content-Security-Policy", "default-src 'none'")
                self.send_header("Referrer-Policy", "no-referrer")
                self.end_headers()
                self.wfile.write(body)
                if ours:
                    loop.call_soon_threadsafe(arrived, answer)

        for port in self.ports:
            with contextlib.suppress(OSError):
                self._server = _Server(("127.0.0.1", port), Handler)
                break
        else:
            raise SurefootError(f"The login needs port {' or '.join(map(str, self.ports))}, but none of them is free.")
        threading.Thread(target=self._server.serve_forever, args=(0.1,), daemon=True).start()
        self.address = f"http://127.0.0.1:{self._server.server_port}/callback"
        return self

    def __exit__(self, *_: Any) -> None:
        self._server.shutdown()
        self._server.server_close()

    async def wait(self) -> dict[str, str]:
        try:
            return await asyncio.wait_for(self._answer, _WAIT)
        except TimeoutError:
            raise SurefootError("Nobody logged in within 5 minutes.") from None
