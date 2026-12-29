"""Try CompanyLogin with your own account at Google or Microsoft. Your browser opens, and nothing is stored.

Google, once: console.cloud.google.com > Google Auth Platform > Clients > Create client > Desktop app > Download JSON
    python scripts/company_login.py google client_secret_....json

Microsoft, once: entra.microsoft.com > App registrations > New registration, with the redirect address
"Mobile and desktop applications", http://localhost
    python scripts/company_login.py microsoft TENANT_ID CLIENT_ID
"""

import base64
import hashlib
import json
import secrets
import sys
import urllib.error
import urllib.parse
import urllib.request
import webbrowser
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from typing import Any

from surefoot import CompanyLogin, SurefootError
from surefoot.identity import NotProven, _secure


def fetch(address: str, form: dict[str, str] | None = None) -> dict[str, Any]:
    data = urllib.parse.urlencode(form).encode() if form else None
    try:
        with urllib.request.urlopen(_secure(address), data, timeout=30) as answer:
            return dict(json.load(answer))
    except urllib.error.HTTPError as error:
        said = json.loads(error.read() or b"{}")
        raise SystemExit(f"The login service said no: {said.get('error_description') or said.get('error')}") from None


class Waiting(BaseHTTPRequestHandler):
    """Gets the browser back after the login."""

    got: dict[str, str] | None = None

    def log_message(self, *_: Any) -> None:
        pass

    def do_GET(self) -> None:
        query = dict(urllib.parse.parse_qsl(urllib.parse.urlsplit(self.path).query))
        known = "state" in query and ("code" in query or "error" in query)
        body = b"You can close this page and go back to the terminal." if known else b""
        self.send_response(200 if known else 404)
        self.send_header("Content-Type", "text/plain")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)
        if known:
            Waiting.got = query


def log_in(issuer: str, client: str, secret: str) -> str:
    """Authorization code with PKCE, as for every program on a computer."""
    about = fetch(f"{issuer}/.well-known/openid-configuration")
    server = HTTPServer(("127.0.0.1", 0), Waiting)
    server.timeout = 1
    host = "localhost" if "microsoft" in issuer else "127.0.0.1"  # each of them accepts only one of the two
    back = f"http://{host}:{server.server_port}"
    proof, state, nonce = secrets.token_urlsafe(48), secrets.token_urlsafe(16), secrets.token_urlsafe(16)
    challenge = base64.urlsafe_b64encode(hashlib.sha256(proof.encode()).digest()).decode().rstrip("=")
    wanted = {"client_id": client, "redirect_uri": back, "response_type": "code", "scope": "openid email profile",
              "state": state, "nonce": nonce, "code_challenge": challenge, "code_challenge_method": "S256"}  # fmt: skip
    address = f"{about['authorization_endpoint']}?{urllib.parse.urlencode(wanted)}"
    print(f"Log in in your browser. If it does not open:\n{address}\n", flush=True)
    webbrowser.open(address)
    for _ in range(300):
        server.handle_request()
        if Waiting.got:
            break
    server.server_close()
    got = Waiting.got
    if got is None:
        raise SystemExit("Nobody has logged in within five minutes.")
    if not secrets.compare_digest(got["state"], state):
        raise SystemExit("The answer does not belong to this login.")
    if "error" in got:
        raise SystemExit(f"The login did not work: {got.get('error_description') or got['error']}")
    form = {"grant_type": "authorization_code", "code": got["code"], "redirect_uri": back, "client_id": client,
            "code_verifier": proof}  # fmt: skip
    return str(fetch(about["token_endpoint"], form | ({"client_secret": secret} if secret else {}))["id_token"])


def main(args: list[str]) -> None:
    if len(args) == 2 and args[0] == "google":
        given = json.loads(Path(args[1]).read_text("utf-8"))
        if "installed" not in given:
            raise SystemExit("This is not the file of a client of the type Desktop app.")
        issuer, client, secret = "https://accounts.google.com", given["installed"]["client_id"], ""
        secret = given["installed"].get("client_secret", "")
        claim = "email"
    elif len(args) == 3 and args[0] == "microsoft":
        issuer, client, secret, claim = f"https://login.microsoftonline.com/{args[1]}/v2.0", args[2], "", "oid"
    else:
        raise SystemExit(__doc__)
    token = log_in(issuer, client, secret)
    person = CompanyLogin(issuer, client, claim=claim).verify(token)
    print(f"ok    logged in as {person}, proven by {person.how}")
    head, body, signature = token.split(".")
    first = "A" if signature[0] != "A" else "B"
    for name, login, proof in (
        ("a token for another app", CompanyLogin(issuer, "another-app", claim=claim), token),
        ("a changed signature", CompanyLogin(issuer, client, claim=claim), f"{head}.{body}.{first}{signature[1:]}"),
    ):
        try:
            login.verify(proof)
        except NotProven as error:
            print(f"ok    {name} is refused: {error}")
        else:
            raise SystemExit(f"FAIL  {name} was accepted")
    print("Everything works.")


if __name__ == "__main__":
    try:
        main(sys.argv[1:])
    except SurefootError as error:
        raise SystemExit(f"FAIL  {error}") from None
