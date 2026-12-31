import asyncio
import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qsl

import pytest

from surefoot import Agent, Look, SurefootError, from_langchain, from_openapi, journal
from surefoot.testing import Scripted, call

SPEC = {
    "openapi": "3.0.3",
    "info": {"title": "Shop"},
    "servers": [{"url": "{where}/v1", "variables": {"where": {"default": "http://127.0.0.1:1"}}}],
    "paths": {
        "/items/{id}": {
            "parameters": [{"$ref": "#/components/parameters/id"}],
            "get": {"operationId": "getItem", "summary": "One item.", "tags": ["items"]},
            "delete": {"summary": "Remove.", "responses": {}},
        },
        "/items": {
            "get": {
                "operationId": "items.search",
                "tags": ["items"],
                "parameters": [
                    {"name": "tag", "in": "query", "schema": {"type": "array", "items": {"type": "string"}}},
                    {"name": "new", "in": "query", "schema": {"type": "boolean"}, "description": "Only new ones."},
                    {"name": "X-Lang", "in": "header", "schema": {"type": "string"}},
                    {"name": "Authorization", "in": "header", "schema": {"type": "string"}},
                    {"name": "track", "in": "cookie", "schema": {"type": "string"}},
                ],
            },
            "post": {
                "operationId": "addItem",
                "requestBody": {
                    "required": True,
                    "content": {"application/json": {"schema": {"$ref": "#/components/schemas/Item"}}},
                },
            },
        },
        "/photos": {
            "post": {"operationId": "photo", "requestBody": {"required": True, "content": {"image/png": {}}}},
        },
    },
    "components": {
        "parameters": {"id": {"name": "id", "in": "path", "required": True, "schema": {"type": "string"}}},
        "schemas": {
            "Item": {
                "type": "object",
                "required": ["id", "title"],
                "properties": {
                    "id": {"type": "integer", "readOnly": True},
                    "title": {"type": "string", "example": "x"},
                    "note": {"type": "string", "nullable": True},
                    "parts": {"type": "array", "items": {"$ref": "#/components/schemas/Item"}},
                },
            }
        },
    },
}
pytestmark = pytest.mark.filterwarnings("ignore:.*needs a body that is not JSON")


@pytest.fixture
def api():
    seen = []

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *_):
            pass

        def answer(self):
            body = self.rfile.read(int(self.headers.get("Content-Length") or 0)).decode()
            seen.append((self.command, self.path, dict(self.headers), body))
            if self.path == "/spec.json":
                status, text = 200, json.dumps(SPEC | {"servers": [{"url": "/v1"}]})
            elif "missing" in self.path:
                status, text = 404, "no such item"
            elif "moved" in self.path:
                status, text = 302, ""
            else:
                status, text = (204, "") if self.command == "DELETE" else (200, '{"ok": true}')
            self.send_response(status)
            self.send_header("Content-Length", str(len(text)))
            if status == 302:
                self.send_header("Location", "https://evil.example/")
            self.end_headers()
            self.wfile.write(text.encode())

        do_GET = do_POST = do_DELETE = answer

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    server.daemon_threads = True
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{server.server_port}", seen
    server.shutdown()
    server.server_close()


def use(source, *calls):
    agent = Agent(model=Scripted(*calls, "done"), tools=[source], approve="auto")
    result = agent.run("?")
    return agent, [m["text"] for m in result.messages if m["role"] == "tool"]


def test_requests(api, monkeypatch):
    url, seen = api
    monkeypatch.setenv("SHOP_KEY", "k1")
    monkeypatch.setenv("TEAM", "t1")
    source = from_openapi(SPEC, base_url=f"{url}/v1/", key="SHOP_KEY", headers={"X-Team": "$TEAM"}, read=["GET"])
    agent, texts = use(
        source,
        call("getItem", id="a/../b?c"),
        call("items_search", tag=["x", "y"], new=True, **{"X-Lang": "id"}),
        call("addItem", body={"title": "Kopi"}),
        call("delete_items_id", id="7"),
    )
    assert texts == ['{"ok": true}'] * 3 + ["done (204)"]
    assert [(m, p) for m, p, _, _ in seen] == [
        ("GET", "/v1/items/a%2F..%2Fb%3Fc"), ("GET", "/v1/items?tag=x&tag=y&new=true"), ("POST", "/v1/items"),
        ("DELETE", "/v1/items/7"),
    ]  # fmt: skip
    assert seen[1][2]["X-Lang"] == "id"
    assert (seen[2][2]["Authorization"], seen[2][2]["X-Team"], seen[2][3]) == ("Bearer k1", "t1", '{"title":"Kopi"}')
    asks = {t.name: t.ask for t in agent.tools.values()}
    assert asks == {"getItem": False, "delete_items_id": True, "items_search": False, "addItem": True}


def test_schemas():
    agent, _ = use(from_openapi(SPEC, only=["items"], name="shop"))
    assert list(agent.tools) == ["shop_getItem", "shop_items_search"]
    search = agent.tools["shop_items_search"].schema["properties"]
    assert list(search) == ["tag", "new", "X-Lang"]
    assert search["new"] == {"type": "boolean", "description": "Only new ones."}
    agent, _ = use(from_openapi(SPEC, only=["addItem"]))
    schema = agent.tools["addItem"].schema
    assert schema["required"] == ["body"]
    assert schema["properties"]["body"] == {
        "type": "object",
        "required": ["title"],
        "properties": {
            "title": {"type": "string"},
            "note": {"type": ["string", "null"]},
            "parts": {"type": "array", "items": {}},  # an item inside an item ends here
        },
    }


def test_what_goes_wrong(api):
    url, seen = api
    source = from_openapi(SPEC, base_url=url)
    _, texts = use(
        source,
        call("getItem", id="missing"), call("getItem", id="moved"), call("getItem", id=".."), call("getItem"),
        call("getItem", id="1", more=2),
    )  # fmt: skip
    assert texts == [
        "Error: the API answered 404: no such item",
        "Error: the API answered 302: https://evil.example/",
        "Error: id: '..' is not possible here",
        "Error: missing field id",
        "Error: unknown field more; allowed: id",
    ]
    assert len(seen) == 2
    _, texts = use(from_openapi(SPEC), call("getItem", id="1"))
    assert "cannot be reached" in texts[0]


def test_where_the_description_comes_from(api, project):
    url, seen = api
    _, texts = use(from_openapi(f"{url}/spec.json"), call("getItem", id="1"))
    assert texts == ['{"ok": true}']
    assert seen[-1][1] == "/v1/items/1"
    (project / "a.yaml").write_text(f"openapi: 3.1.0\nservers: [{{url: '{url}'}}]\npaths: {{/x: {{get: {{}}}}}}\n")
    _, texts = use(from_openapi("a.yaml"), call("get_x"))
    assert texts == ['{"ok": true}']


@pytest.mark.parametrize(
    ("spec", "message"),
    [
        ({"swagger": "2.0"}, "not an OpenAPI 3"),
        ({"openapi": "3.1.0", "paths": {}}, "Pass base_url"),
        ("nowhere.json", "cannot be read"),
        ({**SPEC, "paths": {"/a": {"$ref": "other.yaml#/x"}}}, "another file"),
        ({**SPEC, "paths": {"/a": {"$ref": "#/nope"}}}, "does not exist"),
        ({**SPEC, "paths": {f"/{i}": {"get": {}} for i in range(200)}}, "has 200 tools, more than"),
        ({**SPEC, "paths": {"/a-b": {"get": {}}, "/a/b": {"get": {"operationId": "get_a-b"}}}}, "two operations"),
    ],
)
def test_descriptions_that_do_not_work(project, spec, message):
    with pytest.raises(SurefootError, match=message):
        use(from_openapi(spec))


def test_operations_without_json_are_left_out():
    with pytest.warns(UserWarning, match="'photo' is left out: it needs a body that is not JSON"):
        agent, _ = use(from_openapi(SPEC))
    assert "photo" not in agent.tools


def test_langchain_tools():
    from langchain_core.tools import tool as langchain_tool

    @langchain_tool
    def twice(x: int) -> int:
        """Twice."""
        return 2 * x

    @langchain_tool
    async def hello(name: str) -> dict:
        """Greet."""
        return {"hello": name}

    agent, texts = use(
        from_langchain(twice, [hello], read=["twice"]), call("twice", x=4), call("hello", name="Rara"), call("twice")
    )
    assert texts[:2] == ["8", '{"hello": "Rara"}']
    assert texts[2].startswith("Error")
    assert agent.tools["twice"].schema["properties"]["x"]["type"] == "integer"
    assert [t.ask for t in agent.tools.values()] == [False, True]
    with pytest.raises(SurefootError, match="not a LangChain tool"):
        from_langchain(print)


def key_of(seen):
    return {k.lower(): v for k, v in seen[2].items()}.get("idempotency-key")


@pytest.mark.parametrize("listed", [True, False])
def test_a_request_is_repeated_with_the_same_key(api, listed):
    """The service can then see that it is the same payment, also if the program has died."""
    from test_journal import die

    url, seen = api
    post = {"operationId": "pay", "requestBody": {"content": {"application/json": {"schema": {"type": "object"}}}}}
    if listed:
        header = {"name": "Idempotency-Key", "in": "header", "required": True, "schema": {"type": "string"}}
        post["parameters"] = [header]
    spec = {"openapi": "3.1.0", "paths": {"/pay": {"post": post, "get": {"operationId": "look"}}}}

    def agent():
        source = from_openapi(spec, base_url=url, once="" if listed else "Idempotency-Key")
        model = Scripted(lambda r: "done" if r.messages[-1]["role"] == "tool" else call("pay", body={"to": "ani"}))
        model.answers *= 9
        return Agent(name="payer", model=model, tools=[source], approve="auto", durable=True)

    keys, twice = set(), 0
    for moment in range(1, 5):
        seen.clear()
        try:
            run = die(agent(), moment=moment)
        except BaseException:  # it has never begun, or was over before
            continue
        agent().resume(run)
        sent = [key_of(s) for s in seen]
        assert len(set(sent)) == 1
        assert len(sent[0]) == 36
        twice += len(sent) == 2
        keys |= set(sent)
    assert twice
    assert len(keys) > 1  # every payment has its own

    made = agent()
    asyncio.run(made.load())
    assert "Idempotency-Key" not in str(made.tools["pay"].schema)
    assert made.tools["pay"].after_crash == "again"
    assert made.tools["look"].after_crash == "waits"  # not named in read=
    seen.clear()
    made.tools["pay"](body={})
    assert key_of(seen[0])
    with pytest.raises(SurefootError, match="name of a header"):
        from_openapi(spec, once="a: b")


SHOP = {
    "openapi": "3.1.0",
    "paths": {
        "/pay": {
            "post": {
                "operationId": "pay",
                "requestBody": {
                    "required": True,
                    "content": {
                        "application/json": {
                            "schema": {
                                "type": "object",
                                "required": ["to", "reference"],
                                "properties": {"to": {"type": "string"}, "reference": {"type": "string"}},
                            }
                        }
                    },
                },
            },
            "get": {"operationId": "find", "parameters": [{"name": "ref", "in": "query"}]},
        }
    },
}


def payer(source, **options):
    model = Scripted(*[lambda r: r.messages[-1]["text"] if r.messages[-1]["role"] == "tool"
                       else call("pay", body={"to": "ani"})] * 20)  # fmt: skip
    return Agent(name="payer", model=model, tools=[source], approve="auto", durable=True, **options)


@pytest.fixture
def shop():
    """A service without keys. It keeps payments with their reference, and can lose the answer of the first one."""
    paid, how = [], {"find": "normal"}

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *_):
            pass

        def do_POST(self):
            paid.append(json.loads(self.rfile.read(int(self.headers["Content-Length"]))))
            self.answer({"id": len(paid), **paid[-1]})

        def do_GET(self):
            wanted = self.path.partition("ref=")[2]
            found = [p for p in paid if p["reference"] == wanted]
            if how["find"] == "broken":
                return self.answer({}, 500)
            if how["find"] == "echo":
                return self.answer({"asked_for": wanted, "data": []})
            return self.answer({"data": found}, 404 if how["find"] == "404" and not found else 200)

        def answer(self, data, status=200):
            text = json.dumps(data).encode()
            self.send_response(status)
            self.send_header("Content-Length", str(len(text)))
            self.end_headers()
            self.wfile.write(text)

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    server.daemon_threads = True
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{server.server_port}", paid, how
    server.shutdown()
    server.server_close()


def test_it_looks_whether_it_was_done(shop, monkeypatch):
    from test_journal import die

    monkeypatch.setattr(journal, "_QUIET", 0.1)
    url, paid, how = shop

    def agent(**options):
        look = {"pay": Look("find", by="ref", put="body.reference")}
        return payer(from_openapi(SHOP, base_url=url, only=["pay"], look=look), **options)

    seen = set()
    for how["find"] in ("normal", "404"):
        for moment in range(1, 5):
            paid.clear()
            try:
                run = die(agent(), moment=moment)
            except BaseException:
                continue
            seen.add(len(paid))
            assert "ani" in agent().resume(run).text
            assert len(paid) == 1
            assert len(paid[0]["reference"]) == 32
    assert seen == {0, 1}  # it has died before the payment, and after it

    # An answer from which nobody can tell is no answer.
    for how["find"], why in (("broken", "answered 500"), ("echo", "only what was asked for")):
        run = next(_died(agent, paid, die))
        with pytest.raises(SurefootError, match=why):
            agent().resume(run)
        assert len(paid) == 1

    made = agent()
    asyncio.run(made.load())
    assert list(made.tools["pay"].schema["properties"]["body"]["properties"]) == ["to"]
    assert made.tools["pay"].after_crash == "looks"
    for wrong, why in (
        (Look("no", "ref", "body.reference"), "no operation"),
        (Look("find", "x", "body.a"), "parameter"),
        (Look("find", "ref", "body.a"), "no place"),
    ):
        with pytest.raises(SurefootError, match=why):
            asyncio.run(payer(from_openapi(SHOP, base_url=url, look={"pay": wrong})).load())


def _died(agent, paid, die):
    """Runs that have died after the payment."""
    for moment in range(1, 5):
        paid.clear()
        [journal.delete(run.id) for run in journal.unfinished()]
        try:
            run = die(agent(), moment=moment)
        except BaseException:
            continue
        if paid:
            yield run


def test_a_service_forgets_its_keys(api, monkeypatch):
    """After that, the same request would be a new payment."""
    from test_journal import die

    monkeypatch.setattr(journal, "_QUIET", 0.1)
    url, seen = api
    spec = {"openapi": "3.1.0", "paths": {"/pay": {"post": SHOP["paths"]["/pay"]["post"]}}}

    def agent(once_for):
        return payer(from_openapi(spec, base_url=url, once="Idempotency-Key", once_for=once_for))

    run = next(_died(lambda: agent("1h"), seen, die))
    agent("1h").resume(run)
    assert len(seen) == 2
    assert key_of(seen[0]) == key_of(seen[1])
    run = next(_died(lambda: agent(0.001), seen, die))
    with pytest.raises(SurefootError, match="Look whether it was done"):
        agent(0.001).resume(run)
    assert len(seen) == 1


@pytest.mark.parametrize(
    ("url", "method", "header", "seconds"),
    [
        ("https://api.stripe.com/v1/payment_intents", "POST", "Idempotency-Key", 86_400),
        ("https://api.stripe.com/v1/customers/x", "DELETE", "", 0),
        ("https://api.stripe.com.evil.example/v1/x", "POST", "", 0),
        ("https://api.resend.com/emails", "POST", "Idempotency-Key", 86_400),
        ("https://api.resend.com/domains", "POST", "", 0),
        ("https://checkout-test.adyen.com/v72/payments", "POST", "idempotency-key", 604_800),
        ("https://api.sandbox.midtrans.com/v2/charge", "POST", "Idempotency-Key", 300),
        ("https://api.midtrans.com/v2/token", "POST", "", 0),
        ("https://api.mollie.com/v2/payments", "POST", "Idempotency-Key", 3600),
    ],
)
def test_services_that_are_known(url, method, header, seconds):
    from urllib.parse import urlsplit

    parts = urlsplit(url)
    spec = {"openapi": "3.1.0", "paths": {parts.path: {method.lower(): {"operationId": "do"}}}}
    [offer] = asyncio.run(from_openapi(spec, base_url=f"https://{parts.netloc}").offers())
    assert offer.call.args[4] == header
    assert offer.once_for == seconds


def test_forms(api):
    url, seen = api
    schema = {
        "type": "object",
        "required": ["amount"],
        "properties": {"amount": {"type": "integer"}, "metadata": {"type": "object"}, "items": {"type": "array"},
                       "tags": {"type": "array"}, "plain": {"type": "object"}},
    }  # fmt: skip
    deep = {"style": "deepObject", "explode": True}
    form = {"application/x-www-form-urlencoded": {"schema": schema, "encoding": {"metadata": deep, "items": deep}}}
    spec = {
        "openapi": "3.0.0",
        "paths": {"/v1/pay": {"post": {"operationId": "pay", "requestBody": {"content": form}}}},
    }
    body = {"amount": 5, "metadata": {"order": "a b"}, "items": [{"price": "x"}, {"price": "y"}], "tags": ["1", "2"],
            "plain": {"a": True}, "gone": None}  # fmt: skip
    use(from_openapi(spec, base_url=url), call("pay", body=body))
    assert parse_qsl(seen[0][3]) == [
        ("amount", "5"), ("metadata[order]", "a b"), ("items[0][price]", "x"), ("items[1][price]", "y"),
        ("tags", "1"), ("tags", "2"), ("plain", '{"a": true}'),
    ]  # fmt: skip
    assert seen[0][2]["Content-Type"] == "application/x-www-form-urlencoded"
