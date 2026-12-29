"""The script for a login with a real account, against an imitation of the login service."""

import base64
import hashlib
import importlib.util
import json
import threading
import urllib.parse
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import jwt
import pytest
from cryptography.hazmat.primitives.asymmetric import rsa

from surefoot import CompanyLogin

FILE = Path(__file__).parent.parent / "scripts" / "company_login.py"


@pytest.fixture
def script():
    spec = importlib.util.spec_from_file_location("company_login", FILE)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def service():
    key = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    public = json.loads(jwt.algorithms.RSAAlgorithm.to_jwk(key.public_key())) | {"kid": "1", "use": "sig"}
    asked = {}

    class Service(BaseHTTPRequestHandler):
        def log_message(self, *_):
            pass

        def answer(self, data):
            body = json.dumps(data).encode()
            self.send_response(200)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            if self.path == "/keys":
                return self.answer({"keys": [public]})
            here = asked["issuer"]
            self.answer({"issuer": here, "jwks_uri": f"{here}/keys", "authorization_endpoint": f"{here}/login",
                         "token_endpoint": f"{here}/token"})  # fmt: skip

        def do_POST(self):
            form = dict(urllib.parse.parse_qsl(self.rfile.read(int(self.headers["Content-Length"])).decode()))
            made = base64.urlsafe_b64encode(hashlib.sha256(form["code_verifier"].encode()).digest()).decode()
            assert made.rstrip("=") == asked["code_challenge"]
            assert form["client_secret"] == "shh"
            claims = {"iss": asked["issuer"], "aud": form["client_id"], "exp": 4e9, "email": "ani@example.com",
                      "email_verified": True}  # fmt: skip
            self.answer({"id_token": jwt.encode(claims, key, "RS256", headers={"kid": "1"})})

    server = ThreadingHTTPServer(("127.0.0.1", 0), Service)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    asked["issuer"] = f"http://127.0.0.1:{server.server_port}"
    yield asked
    server.shutdown()
    server.server_close()


def person(asked, **changes):
    """Somebody who logs in: the browser goes back to the program."""

    def open_browser(address):
        query = dict(urllib.parse.parse_qsl(urllib.parse.urlsplit(address).query))
        asked["code_challenge"] = query["code_challenge"]
        back = {"code": "c", "state": query["state"]} | changes
        go = lambda: urllib.request.urlopen(f"{query['redirect_uri']}/?{urllib.parse.urlencode(back)}").read()  # noqa: E731
        threading.Thread(target=go, daemon=True).start()

    return open_browser


def test_a_login(script, service, monkeypatch):
    monkeypatch.setattr(script.webbrowser, "open", person(service))
    token = script.log_in(service["issuer"], "my-app", "shh")
    assert CompanyLogin(service["issuer"], "my-app").verify(token) == "ani@example.com"


@pytest.mark.parametrize(
    ("changes", "message"), [({"state": "x"}, "does not belong"), ({"error": "access_denied"}, "access_denied")]
)
def test_a_login_that_fails(script, service, monkeypatch, changes, message):
    monkeypatch.setattr(script.webbrowser, "open", person(service, **changes))
    with pytest.raises(SystemExit, match=message):
        script.log_in(service["issuer"], "my-app", "shh")


def test_wrong_use(script, project):
    with pytest.raises(SystemExit, match="Desktop app"):
        script.main([])
    (project / "web.json").write_text('{"web": {}}')
    with pytest.raises(SystemExit, match="not the file"):
        script.main(["google", "web.json"])
