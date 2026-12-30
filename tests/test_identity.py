import json
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import jwt
import pytest
from cryptography.hazmat.primitives.asymmetric import ec, rsa

from surefoot import Agent, Approval, CompanyLogin, Keys, SurefootError, approvals, tool
from surefoot.cli import main
from surefoot.identity import NotProven, Person
from surefoot.testing import Scripted, call

RSA = rsa.generate_private_key(65537, 2048)
EC = ec.generate_private_key(ec.SECP256R1())


def test_keys():
    keys = Keys()
    key = keys.add("budi")
    person = keys.verify(f" {key}\n")
    assert (person, person.how, isinstance(person, str)) == ("budi", "key", True)
    other = keys.add("sari", days=None)
    for wrong in ("", "budi", key[:-1] + ("a" if key[-1] != "a" else "b"), key.replace(key[3:15], other[3:15]), "sf_x"):
        with pytest.raises(NotProven, match="not valid"):
            keys.verify(wrong)
    shown = keys.list()
    assert [k["person"] for k in shown] == ["budi", "sari"]
    assert key[16:] not in json.dumps(shown)
    assert keys.revoke("budi") == 1
    with pytest.raises(NotProven):
        keys.verify(key)
    assert keys.verify(other) == "sari"
    with pytest.raises(SurefootError, match="needs a name"):
        keys.add(" ")


@pytest.mark.files_only
def test_only_the_fingerprint_is_stored(project):
    key = Keys().add("budi")
    data = b"".join(f.read_bytes() for f in (project / ".surefoot").glob("keys.db*"))
    assert b"budi" in data
    assert key[16:].encode() not in data


def test_keys_end(monkeypatch):
    from surefoot import identity

    keys = Keys()
    key = keys.add("budi", days=1)
    now = time.time()
    monkeypatch.setattr(identity.time, "time", lambda: now + 86_401)
    with pytest.raises(NotProven):
        keys.verify(key)


@pytest.fixture
def service():
    """A login service with real signatures."""

    class Service:
        asked = 0
        named = ""
        shown = {"r1": RSA, "e1": EC}  # noqa: RUF012

        def token(self, key=RSA, kid="r1", algorithm="RS256", **claims):
            now = int(time.time())
            body = {"iss": self.url, "aud": "app", "sub": "7", "email": "budi@x.com", "email_verified": True,
                    "iat": now, "exp": now + 600, **claims}  # fmt: skip
            body = {k: v for k, v in body.items() if v is not None}
            return jwt.encode(body, key, algorithm, headers={"kid": kid})

    made = Service()

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *_):
            pass

        def do_GET(self):
            if self.path == "/.well-known/openid-configuration":
                body = {"issuer": made.named or made.url, "jwks_uri": f"{made.url}/keys"}
            else:
                made.asked += 1
                body = {"keys": [
                    json.loads((jwt.algorithms.RSAAlgorithm if k is not EC else jwt.algorithms.ECAlgorithm)
                               .to_jwk(k.public_key())) | {"kid": n} for n, k in made.shown.items()]}  # fmt: skip
            data = json.dumps(body).encode()
            self.send_response(200)
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    server.daemon_threads = True
    made.url = f"http://127.0.0.1:{server.server_address[1]}"
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield made
    server.shutdown()
    server.server_close()


def test_a_company_login(service):
    login = CompanyLogin(service.url, "app")
    person = login.verify(service.token())
    assert (person, person.how) == ("budi@x.com", service.url)
    assert login.verify(service.token(EC, "e1", "ES256")) == "budi@x.com"
    assert login.verify(service.token(aud=["app", "other"], azp="app")) == "budi@x.com"
    assert service.asked == 1
    by_id = CompanyLogin(service.url + "/", ["other", "app"], claim="sub")
    assert by_id.verify(service.token(email=None)) == "7"


def test_tokens_that_do_not_count(service):
    login = CompanyLogin(service.url, "app", allow=lambda claims: claims["email"].endswith("@x.com"))
    past = int(time.time()) - 3600
    good = service.token()
    head, _, signature = good.split(".")
    public = json.dumps(jwt.algorithms.RSAAlgorithm.to_jwk(RSA.public_key()))
    stranger = rsa.generate_private_key(65537, 2048)
    for token, why in (
        ("nonsense", "not a login token"),
        ("a.b.c", "not a login token"),
        (service.token(stranger), "signature"),
        (f"{head}.{service.token(email='boss@x.com').split('.')[1]}.{signature}", "signature"),
        (service.token(stranger, "new"), "does not know the key"),
        (jwt.encode({"iss": service.url}, None, "none", headers={"kid": "r1"}), "not accepted"),
        (jwt.encode({"iss": service.url}, public, "HS256", headers={"kid": "r1"}), "not accepted"),
        (service.token(EC, "r1", "ES256"), "not accepted"),
        (service.token(iss="https://evil.com"), "another login service"),
        (service.token(aud="other"), "another app"),
        (service.token(aud=["app", "other"]), "another app"),
        (service.token(aud=None), "another app"),
        (service.token(exp=past), "is over"),
        (service.token(exp=None), "is over"),
        (service.token(nbf=int(time.time()) + 3600), "not valid yet"),
        (service.token(email=None), "no email"),
        (service.token(email_verified=False), "not confirmed"),
        (service.token(email_verified=None), "not confirmed"),
        (service.token(email="a@evil.com"), "may not log in"),
    ):
        with pytest.raises(NotProven, match=why):
            login.verify(token)
    assert login.verify(good) == "budi@x.com"


def test_a_service_that_is_not_what_it_says(service):
    service.named = "https://accounts.google.com"
    with pytest.raises(SurefootError, match="calls itself"):
        CompanyLogin(service.url, "app").verify(service.token())
    for make, why in (
        (lambda: CompanyLogin("http://example.com", "app"), "https"),
        (lambda: CompanyLogin("https://example.com", ""), "audience"),
    ):
        with pytest.raises(SurefootError, match=why):
            make()


def test_new_keys_of_the_service_are_found(service, monkeypatch):
    login = CompanyLogin(service.url, "app")
    login.verify(service.token())
    new = rsa.generate_private_key(65537, 2048)
    service.shown = {"r2": new}
    with pytest.raises(NotProven, match="does not know"):  # not asked again within half a minute
        login.verify(service.token(new, "r2"))
    login._asked -= 31
    assert login.verify(service.token(new, "r2")) == "budi@x.com"


@tool(effect="write")
def pay(amount: int) -> str:
    """Pay."""
    return "paid"


def test_approval_only_by_proven_people(project, monkeypatch, capsys):
    monkeypatch.setattr(approvals, "_LOOK", 0.01)
    keys = Keys()
    ani, budi = keys.add("ani"), keys.add("budi")
    approval = Approval(lambda ask: "boss", people={"boss": ["budi", "ani"]}, identity=keys)
    agent = Agent(model=Scripted(*[call("pay", amount=5), "ok"] * 2), tools=[pay], approve=approval)
    with pytest.raises(SurefootError, match="has to be proven"):
        agent.run("?", user="ani")
    stream = agent.stream("?", user=keys.verify(ani))
    while not (waiting := approval.waiting()):
        time.sleep(0.01)
    with pytest.raises(SurefootError, match="a name alone is not enough"):
        approval.approve(waiting[0].id, by="budi")
    with pytest.raises(SurefootError, match="somebody else has to decide"):
        approval.approve(waiting[0].id, by=keys.verify(ani))
    done = approval.approve(waiting[0].id, by=keys.verify(budi))
    assert (done.status, done.given[0]["proof"]) == ("approved", "key")
    assert stream.result().text == "ok"

    (project / "app.py").write_text("""
from surefoot import Agent, Approval, Keys
from surefoot.testing import Scripted
rules = Approval(lambda ask: "boss", people={"boss": ["budi"]}, identity=Keys())
a = Agent(model=Scripted("x"), approve=rules)
""")
    stream = agent.stream("?", user=keys.verify(ani))
    while not (waiting := approval.waiting()):
        time.sleep(0.01)
    monkeypatch.setenv("SUREFOOT_KEY", "sf_wrong")
    assert main(["approvals", "app.py", "--as", "budi", "--yes", waiting[0].id]) == 1
    assert "not valid" in capsys.readouterr().err
    monkeypatch.setenv("SUREFOOT_KEY", budi)
    assert main(["approvals", "app.py", "--yes", waiting[0].id]) == 0
    assert stream.result().text == "ok"
    assert main(["run", "app.py", "?"]) == 0


def test_a_person_is_a_text():
    person = Person("budi", "key")
    assert person == "budi"
    assert json.dumps(person) == '"budi"'


def test_command(capsys):
    assert main(["key", "add", "budi", "--days", "2"]) == 0
    key = capsys.readouterr().out.strip()
    assert Keys().verify(key) == "budi"
    assert main(["key", "list"]) == 0
    assert "used" in capsys.readouterr().out
    assert main(["key", "revoke", "budi"]) == 0
    assert "Revoked 1" in capsys.readouterr().out
    assert main(["key", "add"]) == 1
