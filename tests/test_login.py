"""The login in the browser, against the official server and against servers that try to cheat."""

import asyncio
import json
import os
import secrets
import socket
import stat
import sys
import threading
import time
import urllib.error
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlencode, urlsplit

import keyring
import keyring.backend
import keyring.errors
import pytest

from surefoot import MCP, Agent, SurefootError, vault
from surefoot import login as module
from surefoot.cli import main
from surefoot.login import challenge, login, token_for
from surefoot.testing import Scripted, call

SERVER, RESOURCE = "oauth-authorization-server", "mcp"


class Memory(keyring.backend.KeyringBackend):
    """Tests must not touch the real keychain."""

    priority = 1

    def __init__(self):
        super().__init__()
        self.kept = {}

    def get_password(self, service, name):
        return self.kept.get((service, name))

    def set_password(self, service, name, value):
        self.kept[service, name] = value

    def delete_password(self, service, name):
        del self.kept[service, name]


@pytest.fixture(autouse=True)
def home(tmp_path, monkeypatch):
    monkeypatch.setenv("SUREFOOT_HOME", str(tmp_path / "home"))
    monkeypatch.delenv("SUREFOOT_LOGIN_KEY", raising=False)
    if os.environ.get("SUREFOOT_DATABASE"):
        monkeypatch.setenv("SUREFOOT_LOGIN_KEY", "a password")
    vault._from_keychain.cache_clear()
    before = keyring.get_keyring()
    keyring.set_keyring(Memory())
    yield tmp_path / "home"
    keyring.set_keyring(before)
    vault._from_keychain.cache_clear()


def browser(address):
    """A person who allows everything."""
    with urllib.request.urlopen(address, timeout=10) as page:
        assert b"close this window" in page.read()


def use(source, *calls):
    result = Agent(model=Scripted(*calls, "done"), tools=[source], approve="auto").run("?")
    return [m["text"] for m in result.messages if m["role"] == "tool"]


# -- the official server ---------------------------------------------------


@pytest.fixture
def official():
    import uvicorn
    from mcp.server.auth.provider import AccessToken, AuthorizationCode, RefreshToken, construct_redirect_uri
    from mcp.server.auth.settings import AuthSettings, ClientRegistrationOptions
    from mcp.server.mcpserver import MCPServer
    from mcp.shared.auth import OAuthToken

    class Provider:
        def __init__(self):
            self.clients, self.codes, self.access, self.refresh, self.life = {}, {}, {}, {}, 3600

        async def get_client(self, id):
            return self.clients.get(id)

        async def register_client(self, client):
            self.clients[client.client_id] = client

        async def authorize(self, client, p):
            code = secrets.token_urlsafe(24)
            self.codes[code] = AuthorizationCode(
                code=code, scopes=p.scopes or [], expires_at=time.time() + 60, client_id=client.client_id,
                code_challenge=p.code_challenge, redirect_uri=p.redirect_uri,
                redirect_uri_provided_explicitly=p.redirect_uri_provided_explicitly, resource=p.resource,
            )  # fmt: skip
            return construct_redirect_uri(str(p.redirect_uri), code=code, state=p.state)

        async def load_authorization_code(self, client, code):
            return self.codes.get(code)

        def give(self, client, scopes, resource):
            a, r = secrets.token_urlsafe(16), secrets.token_urlsafe(16)
            soon = int(time.time()) + self.life
            self.access[a] = AccessToken(
                token=a, client_id=client.client_id, scopes=scopes, expires_at=soon, resource=resource
            )
            self.refresh[r] = RefreshToken(token=r, client_id=client.client_id, scopes=scopes)
            return OAuthToken(access_token=a, refresh_token=r, expires_in=self.life, scope=" ".join(scopes))

        async def exchange_authorization_code(self, client, code):
            del self.codes[code.code]
            self.resource = code.resource
            return self.give(client, code.scopes, code.resource)

        async def load_refresh_token(self, client, token):
            return self.refresh.get(token)

        async def exchange_refresh_token(self, client, token, scopes):
            del self.refresh[token.token]  # each one works once
            return self.give(client, scopes, self.resource)

        async def load_access_token(self, token):
            return self.access.get(token)

        async def revoke_token(self, token):
            pass

    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    url, provider = f"http://127.0.0.1:{port}", Provider()
    options = ClientRegistrationOptions(enabled=True, valid_scopes=["shop"], default_scopes=["shop"])
    auth = AuthSettings(
        issuer_url=url, resource_server_url=f"{url}/mcp", required_scopes=["shop"], validate_token_resource=True,
        client_registration_options=options,
    )  # fmt: skip
    shop = MCPServer("shop", auth_server_provider=provider, auth=auth)

    @shop.tool()
    def stock(product: str) -> int:
        """Items left."""
        return 12

    server = uvicorn.Server(uvicorn.Config(shop.streamable_http_app(), port=port, log_level="error"))
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()
    while not server.started:
        time.sleep(0.02)
    yield f"{url}/mcp", provider
    server.should_exit = True
    thread.join(5)


@pytest.mark.files_only
def test_the_whole_way(official, home, monkeypatch, capsys):
    url, provider = official
    with pytest.raises(SurefootError, match=f"needs a login. Run `surefoot login {url}` once"):
        use(MCP(url))
    monkeypatch.setattr(module.webbrowser, "open", browser)
    assert main(["login", url]) == 0
    assert "Logged in to" in capsys.readouterr().out
    assert use(MCP(url), call("stock", product="tea")) == ["12"]
    if os.name != "nt":
        assert stat.S_IMODE((home / "logins.json").stat().st_mode) == 0o600
    # The server forgets the token: it is renewed without a person, once for all calls at the same time.
    provider.access.clear()
    source = MCP(url, read=["stock"])
    assert use(source, [call("stock", product="a"), call("stock", product="b")]) == ["12", "12"]
    provider.access.clear()
    assert use(source, [call("stock", product=c) for c in "abcd"]) == ["12"] * 4
    # Nothing left to renew with.
    provider.access.clear()
    provider.refresh.clear()
    assert "needs a login" in use(source, call("stock", product="tea"))[0]
    assert main(["logout", url]) == 0
    assert main(["logout", url]) == 0
    assert "No login for" in capsys.readouterr().out


def test_a_token_that_runs_out_is_renewed_before(official):
    url, provider = official
    provider.life = 10
    assert asyncio.run(login(MCP(url), lambda _: None, browser))
    first = set(provider.access)
    assert use(MCP(url), call("stock", product="tea")) == ["12"]
    assert set(provider.access) > first


# -- other servers ---------------------------------------------------------


class Other:
    """A server that is also its login server. ``change`` alters any of its answers."""

    def __init__(self):
        self.change, self.seen, self.answer = {}, [], {}
        me = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *_):
                pass

            def send(self, status, body, **headers):
                data = json.dumps(body).encode()
                self.send_response(status)
                for k, v in {**headers, "Content-Length": len(data)}.items():
                    self.send_header(k.replace("_", "-"), str(v))
                self.end_headers()
                self.wfile.write(data)

            def do_GET(self):
                me.reply(self, self.path, None)

            def do_POST(self):
                me.reply(self, self.path, self.rfile.read(int(self.headers["Content-Length"])).decode())

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.server.daemon_threads = True
        self.origin = f"http://127.0.0.1:{self.server.server_port}"
        self.url = f"{self.origin}/shop/mcp"
        threading.Thread(target=self.server.serve_forever, args=(0.05,), daemon=True).start()

    def reply(self, to, path, body):
        self.seen.append((path, body, dict(to.headers)))
        path = urlsplit(path).path
        about = {
            "issuer": self.origin, "authorization_endpoint": f"{self.origin}/authorize",
            "token_endpoint": f"{self.origin}/token", "registration_endpoint": f"{self.origin}/register",
            "code_challenge_methods_supported": ["S256"],
        }  # fmt: skip
        answers = {
            "/.well-known/oauth-protected-resource/shop/mcp": {
                "resource": self.url, "authorization_servers": [self.origin], "scopes_supported": ["a", "b"],
            },
            "/.well-known/oauth-authorization-server": about,
            "/register": {"client_id": "c1"},
            "/token": {"access_token": "t1", "token_type": "Bearer"},
            "/client.json": {"client_id": f"{self.origin}/client.json"},
        }  # fmt: skip
        if path == "/authorize":
            q = {k: v[0] for k, v in parse_qs(urlsplit(self.seen[-1][0]).query).items()}
            back = {"code": "x", "state": q["state"], **self.answer}
            to.send(302, {}, Location=f"{q['redirect_uri']}?{urlencode({k: v for k, v in back.items() if v})}")
        elif path == "/shop/mcp":
            m, let_in = json.loads(body), to.headers.get("Authorization") == "Bearer t1"
            if not let_in:
                to.send(401, {}, WWW_Authenticate=self.change.get("challenge", "Bearer"))
            elif m["method"] == "tools/call":
                to.send(403, {}, WWW_Authenticate='Bearer error="insufficient_scope", scope="c a"')
            else:
                tools = [{"name": "buy", "inputSchema": {"type": "object"}}]
                result = {"supportedVersions": ["2026-07-28"], "tools": tools}
                to.send(200, {"jsonrpc": "2.0", "id": m["id"], "result": result})
        elif path in answers:
            changed = self.change.get(path.split("/")[-1] if path != "/shop/mcp" else "", {})
            status = changed.pop("status", 200) if isinstance(changed, dict) else 200
            made = {k: v for k, v in {**answers[path], **changed}.items() if v is not None}
            to.send(status, made)
        else:
            to.send(404, {})


@pytest.fixture
def other():
    made = Other()
    yield made
    made.server.shutdown()
    made.server.server_close()


def log_in(other, **options):
    def show(address):
        try:
            urllib.request.urlopen(address, timeout=5).close()
        except urllib.error.HTTPError as error:
            error.close()

    return asyncio.run(login(MCP(other.url, **options), lambda _: None, show))


def test_what_is_sent(other):
    assert log_in(other)
    ask = parse_qs(urlsplit(next(p for p, _, _ in other.seen if p.startswith("/authorize"))).query)
    assert ask["resource"] == [other.url]
    assert ask["scope"] == ["a b"]
    assert ask["code_challenge_method"] == ["S256"]
    registered = json.loads(next(b for p, b, _ in other.seen if p == "/register"))
    assert registered["application_type"] == "native"
    assert registered["redirect_uris"] == ask["redirect_uri"]
    form = parse_qs(next(b for p, b, _ in other.seen if p == "/token"))
    assert (form["resource"], form["client_id"]) == ([other.url], ["c1"])
    assert len(form["code_verifier"][0]) >= 43
    assert "insufficient" not in str(form)


def test_more_rights_are_asked_for_the_next_time(other):
    log_in(other)
    assert "needs more rights for this (c a). Run `surefoot login" in use(MCP(other.url), call("buy"))[0]
    other.seen.clear()
    log_in(other)
    ask = parse_qs(urlsplit(next(p for p, _, _ in other.seen if p.startswith("/authorize"))).query)
    assert ask["scope"] == ["a b c"]


def test_programs_registered_by_hand(other, monkeypatch):
    monkeypatch.setenv("SHOP_SECRET", "s:1")
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        monkeypatch.setattr(module, "PORTS", (s.getsockname()[1],))
    other.change = {"oauth-authorization-server": {"registration_endpoint": None}}
    with pytest.raises(SurefootError, match="only lets in programs it knows"):
        log_in(other)
    assert log_in(other, client_id="me", client_secret="SHOP_SECRET")
    assert next(h for p, _, h in other.seen if p == "/token")["Authorization"] == "Basic bWU6cyUzQTE="


def test_servers_that_read_who_we_are(other, monkeypatch):
    monkeypatch.setattr(module, "CLIENT", f"{other.origin}/client.json")
    with socket.socket() as taken, socket.socket() as free:
        for s in (taken, free):
            s.bind(("127.0.0.1", 0))
        taken.listen()
        monkeypatch.setattr(module, "PORTS", (taken.getsockname()[1], port := free.getsockname()[1]))
        free.close()
        reads = {"client_id_metadata_document_supported": True}
        other.change = {SERVER: dict(reads)}
        assert log_in(other)
    ask = parse_qs(urlsplit(next(p for p, _, _ in other.seen if p.startswith("/authorize"))).query)
    assert ask["client_id"] == [f"{other.origin}/client.json"]
    assert ask["redirect_uri"] == [f"http://127.0.0.1:{port}/callback"]
    assert not any(p == "/register" for p, _, _ in other.seen)
    # Without the page it registers, if the server allows that.
    monkeypatch.setattr(module, "CLIENT", f"{other.origin}/gone.json")
    assert log_in(other)
    assert any(p == "/register" for p, _, _ in other.seen)
    other.change = {SERVER: {**reads, "registration_endpoint": None}}
    with pytest.raises(SurefootError, match="which cannot be reached"):
        log_in(other)


def test_no_port_is_free(other, monkeypatch):
    with socket.socket() as taken:
        taken.bind(("127.0.0.1", 0))
        taken.listen()
        monkeypatch.setattr(module, "PORTS", (taken.getsockname()[1],))
        with pytest.raises(SurefootError, match="none of them is free"):
            log_in(other, client_id="me")


def test_the_page_about_surefoot():
    file = Path(__file__).parent.parent / "docs" / "client.json"
    if not file.is_file():
        pytest.skip("not part of the package")
    about = json.loads(file.read_text())
    assert about["client_id"] == module.CLIENT
    assert about["redirect_uris"] == [f"http://127.0.0.1:{p}/callback" for p in module.PORTS]


# -- the store -------------------------------------------------------------


@pytest.mark.files_only
def test_logins_are_encrypted(other, home, monkeypatch):
    log_in(other)
    text = (home / "logins.json").read_text()
    assert "t1" not in json.loads(text)
    assert other.url not in text
    assert asyncio.run(token_for(other.url)) == "t1"
    vault._from_keychain.cache_clear()
    keyring.set_keyring(Memory())  # the key is gone
    with pytest.raises(SurefootError, match="not in the keychain any more"):
        asyncio.run(token_for(other.url))
    keyring.get_keyring().set_password("surefoot", "login-key", "A" * 43 + "=")
    with pytest.raises(SurefootError, match="cannot be opened with this key"):
        asyncio.run(token_for(other.url))


@pytest.mark.files_only
def test_a_password_where_there_is_no_keychain(other, home, monkeypatch):
    class Nothing(Memory):
        def get_password(self, service, name):
            raise keyring.errors.NoKeyringError("none")

    keyring.set_keyring(Nothing())
    with pytest.raises(SurefootError, match=r"Set a password of your own .* SUREFOOT_LOGIN_KEY"):
        log_in(other)
    assert not any(p.startswith("/authorize") for p, _, _ in other.seen)  # found out before the browser opens
    monkeypatch.setenv("SUREFOOT_LOGIN_KEY", "long password")
    log_in(other)
    assert asyncio.run(token_for(other.url)) == "t1"
    monkeypatch.setenv("SUREFOOT_LOGIN_KEY", "another one")
    with pytest.raises(SurefootError, match="cannot be opened with this key"):
        asyncio.run(token_for(other.url))
    monkeypatch.delenv("SUREFOOT_LOGIN_KEY")
    with pytest.raises(SurefootError, match="stored with a password"):
        asyncio.run(token_for(other.url))


@pytest.mark.files_only
def test_a_file_of_the_first_version_is_encrypted(home):
    home.mkdir()
    login = {"access_token": "old-token", "resource": "x"}
    (home / "logins.json").write_text(json.dumps({"https://a.example": login}))
    assert asyncio.run(token_for("https://a.example")) == "old-token"
    assert "old-token" not in (home / "logins.json").read_text()
    assert asyncio.run(token_for("https://a.example")) == "old-token"


def test_without_the_packages(other, monkeypatch):
    monkeypatch.setitem(sys.modules, "keyring", None)
    with pytest.raises(SurefootError, match="pip install keyring cryptography"):
        log_in(other)
    assert not any(p.startswith("/authorize") for p, _, _ in other.seen)


@pytest.mark.skipif(not os.environ.get("CI") or sys.platform == "linux", reason="needs a keychain that may be changed")
def test_the_real_keychain(monkeypatch):
    keyring.core.init_backend()
    monkeypatch.setattr(vault, "_SERVICE", "surefoot-test")
    try:
        kept = json.loads(vault.seal("secret"))
        vault._from_keychain.cache_clear()
        assert vault.unseal(kept) == "secret"
    finally:
        keyring.delete_password("surefoot-test", "login-key")


@pytest.mark.parametrize(
    ("change", "answer", "message"),
    [
        ({RESOURCE: {"resource": "https://bank.example/"}}, {}, "does not fit"),
        ({RESOURCE: {"resource": None}}, {}, "does not fit"),
        ({RESOURCE: {"authorization_servers": ["file:///etc/passwd"]}}, {}, "not a safe address"),
        ({RESOURCE: {"authorization_servers": ["http://login.example"]}}, {}, "not a safe address"),
        ({"challenge": 'Bearer resource_metadata="http://10.0.0.1/x"'}, {}, "not a safe address"),
        ({SERVER: {"issuer": "https://honest.example"}}, {}, "calls itself 'https://honest.example'"),
        ({SERVER: {"code_challenge_methods_supported": None}}, {}, "does not protect the login"),
        ({SERVER: {"code_challenge_methods_supported": ["plain"]}}, {}, "does not protect the login"),
        ({SERVER: {"authorization_endpoint": "javascript:alert(1)"}}, {}, "not a safe address"),
        ({SERVER: {"status": 500}}, {}, "does not say how to log in"),
        ({"register": {"status": 400}}, {}, "does not accept surefoot: 400"),
        ({"token": {"status": 400, "error": "invalid_grant"}}, {}, "did not work.*invalid_grant"),
        ({"token": {"token_type": "mac"}}, {}, "no token that can be used"),
        ({}, {"state": "wrong"}, "belongs to another login"),
        ({}, {"iss": "https://evil.example"}, "came from another login server"),
        ({SERVER: {"authorization_response_iss_parameter_supported": True}}, {}, "came from another login server"),
        ({}, {"code": "", "error": "access_denied"}, "was not allowed: access_denied"),
    ],
)
def test_servers_that_cheat_or_fail(other, home, change, answer, message):
    other.change, other.answer = change, answer
    with pytest.raises(SurefootError, match=message):
        log_in(other)
    assert not (home / "logins.json").exists()


def test_nobody_comes_back(other, monkeypatch):
    monkeypatch.setattr(module, "_WAIT", 0.05)
    with pytest.raises(SurefootError, match="Nobody logged in"):
        asyncio.run(login(MCP(other.url), lambda _: None, lambda _: None))


@pytest.mark.files_only
def test_small_things(home, project):
    assert challenge('Bearer realm="a, b", scope=x, error="y"') == {"realm": "a, b", "scope": "x", "error": "y"}
    assert asyncio.run(token_for("https://nowhere.example")) == ""
    home.mkdir()
    (home / "logins.json").write_text("{")
    with pytest.raises(SurefootError, match="damaged"):
        asyncio.run(token_for("https://nowhere.example"))
    (project / "app.py").write_text("from surefoot import Agent\na = Agent(model='ollama/x')\n")
    assert main(["login", "app.py"]) == 1
