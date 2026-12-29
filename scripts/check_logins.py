"""Check CompanyLogin against real login services on the internet. Runs on GitHub, which gives every job a real login.

GitHub signs a token (OIDC) for the job. It is made and checked like those of Google and Microsoft when people log in.
Nobody can log in to Google or Microsoft from here, so of those only their addresses and public keys are checked.
"""

import asyncio
import base64
import contextlib
import json
import os
import sys
import urllib.parse
import urllib.request
from collections.abc import Callable

from surefoot import CompanyLogin, SurefootError
from surefoot.identity import NotProven, _b64, _check_signature

GITHUB = "https://token.actions.githubusercontent.com"
# The second one is the tenant of Microsoft for personal accounts, which everybody can look up.
OTHERS = {
    "Google": "https://accounts.google.com",
    "Microsoft": "https://login.microsoftonline.com/9188040d-6c67-4c5b-b112-36a304b66dad/v2.0",
}
failed = []


def check(name: str, work: Callable[[], str]) -> None:
    try:
        print(f"ok    {name}: {work()}")
    except (SurefootError, AssertionError, KeyError, ValueError) as error:
        failed.append(name)
        print(f"FAIL  {name}: {type(error).__name__}: {error}")


def token(audience: str) -> str:
    address = f"{os.environ['ACTIONS_ID_TOKEN_REQUEST_URL']}&audience={urllib.parse.quote(audience)}"
    bearer = {"Authorization": f"Bearer {os.environ['ACTIONS_ID_TOKEN_REQUEST_TOKEN']}"}
    with urllib.request.urlopen(urllib.request.Request(address, headers=bearer), timeout=30) as answer:
        return str(json.load(answer)["value"])


def refused(login: CompanyLogin, proof: str, why: str) -> str:
    try:
        login.verify(proof)
    except NotProven as error:
        if why in str(error):
            return f"refused, {error}"
        raise
    raise AssertionError("this was accepted")


def keys_of(name: str) -> str:
    """Loads the real keys, and uses each of them. A made-up signature has to fail as wrong, and not as unreadable."""
    login = CompanyLogin(OTHERS[name], "x")
    with contextlib.suppress(NotProven):  # there is no such key, but now all of them are loaded
        asyncio.run(login._key({"kid": "none"}))
    kinds = []
    for key in login._keys.values():
        size = len(_b64(key["n"])) if key["kty"] == "RSA" else 64
        try:
            _check_signature(key, "RS256" if key["kty"] == "RSA" else "ES256", b"x", b"\1" * size)
        except NotProven as error:
            if "signature" not in str(error):
                raise
        kinds.append(f"{key['kty']} {size * 8}")
    assert kinds, "no keys"
    return f"{len(kinds)} public keys, {', '.join(sorted(set(kinds)))}"


def main() -> None:
    mine, repository = "surefoot-check", os.environ["GITHUB_REPOSITORY"]
    real = token(mine)
    login = CompanyLogin(GITHUB, mine, claim="repository")

    def accepted() -> str:
        name = login.verify(real)
        assert name == repository
        return f"{name}, proven by {name.how}"

    head, body, signature = real.split(".")
    claims = json.loads(_b64(body)) | {"repository": "somebody/else"}
    other = base64.urlsafe_b64encode(json.dumps(claims).encode()).decode().rstrip("=")
    check("a real login", accepted)
    check("a real login for another app", lambda: refused(login, token("another-app"), "another app"))
    check("a changed signature", lambda: refused(login, f"{head}.{body}.{signature[:-8]}AAAAAAAA", "signature"))
    check("a changed content", lambda: refused(login, f"{head}.{other}.{signature}", "signature"))
    strict = CompanyLogin(GITHUB, mine, claim="repository", allow=lambda c: c["repository_owner"] == "somebody-else")
    check("a real login that allow= refuses", lambda: refused(strict, real, "may not log in"))
    for name in OTHERS:
        check(f"the keys of {name}", lambda name=name: keys_of(name))  # type: ignore[misc]


main()
sys.exit(bool(failed))
