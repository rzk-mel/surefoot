"""The chat for a website, over HTTP and in a real browser."""

import asyncio
import base64
import json
import os
import shutil
import subprocess
from pathlib import Path

import pytest
from test_api import PNG, ask, client, error, events, helper
from test_client import Server

from surefoot import API, Agent, File, Keys, Limits, SurefootError, tool
from surefoot.testing import Scripted, call
from surefoot.widget import address_of

SHOP = "https://shop.example"
ME = {"X-Visitor": "a" * 40, "Origin": SHOP}


def shop(*answers, people=False, **options):
    agent = helper(*answers)
    agent.widget([SHOP], **options)
    if people:
        agent.handover(["budi"])
    return agent


def write(api, text="Hi", key="k" * 16, headers=ME, **body):
    return ask(api, "POST", "/widget/helper/messages", headers=headers, json={"text": text, "key": key, **body})


def read(api, rest="", headers=ME):
    return ask(api, "GET", f"/widget/helper/messages{rest}", headers=headers).json()


def test_everybody_has_a_conversation_of_their_own():
    api = API(shop())
    first = write(api)
    assert [k for k, _ in events(first.text)] == ["start", "text", "text", "done"]
    assert first.headers["access-control-allow-origin"] == SHOP
    assert events(write(api).text)[-1][1]["text"] == "1: Hi"  # the same key: it is not asked again
    assert "2: And?" in write(api, "And?").text
    assert [m["text"] for m in read(api)["messages"]] == ["Hi", "1: Hi", "And?", "2: And?"]
    other = ME | {"X-Visitor": "b" * 40}
    assert read(api, headers=other)["messages"] == []
    assert "1: Hi" in write(api, headers=other).text
    assert ask(api, "DELETE", "/widget/helper/messages", headers=ME).json() == {"ok": True}
    assert read(api)["messages"] == []
    assert len(read(api, headers=other)["messages"]) == 2


def test_only_the_websites_that_may():
    api = API(shop())
    way = {"Access-Control-Request-Method": "POST"}
    asked = ask(api, "OPTIONS", "/widget/helper/messages", headers=way | {"Origin": SHOP})
    assert (asked.status_code, asked.headers["access-control-allow-origin"]) == (204, SHOP)
    assert "X-Visitor" in asked.headers["access-control-allow-headers"]
    evil = ask(api, "OPTIONS", "/widget/helper/messages", headers=way | {"Origin": "https://evil.example"})
    assert "access-control-allow-origin" not in evil.headers
    assert error(write(api, headers=ME | {"Origin": "https://evil.example"})) == (403, "not_allowed")
    assert write(api, headers=ME | {"Origin": "http://localhost"}).status_code == 200  # its own page
    assert error(write(api, headers={"Origin": SHOP})) == (401, "not_allowed")
    assert error(write(api, headers=ME | {"X-Visitor": "short"})) == (401, "not_allowed")
    assert ask(API(helper()), "GET", "/widget/helper").status_code == 404
    assert ask(api, "GET", "/widget/other").status_code == 404
    assert ask(api, "POST", "/agents/helper/runs", headers=ME, json={"input": "x"}).status_code == 401


def test_limits_and_wrong_messages():
    for wrong in ({"text": ""}, {"text": "x" * 11}, {"text": 5}, {"key": "short"}):
        assert error(write(API(shop(longest=10)), **({"text": "a"} | wrong))) == (400, "wrong")
    api = API(shop(per_minute=2))
    assert [write(api, str(n)).status_code for n in range(3)] == [200, 200, 429]
    assert write(api, "a", headers=ME | {"X-Forwarded-For": "8.8.8.8"}).status_code == 429  # nobody of ours said it
    agent = shop()
    agent.limits = Limits(runs_per_day=1)
    api = API(agent)
    assert write(api, "a").status_code == 200
    assert write(api, "b", key="l" * 16).status_code in (200, 429)


@pytest.mark.parametrize(
    ("peer", "said", "proxies", "found"),
    [
        ("1.2.3.4", "", None, "1.2.3.4"),
        ("1.2.3.4", "5.6.7.8", None, "1.2.3.4"),
        ("172.18.0.3", "6.6.6.6, 5.6.7.8", None, "5.6.7.8"),
        ("172.18.0.3", "", None, "172.18.0.3"),
        ("1.2.3.4", "6.6.6.6, 5.6.7.8, 9.9.9.9", 2, "5.6.7.8"),
        ("1.2.3.4", "5.6.7.8", 0, "1.2.3.4"),
        ("127.0.0.1", "nonsense", None, "127.0.0.1"),
        ("2001:db8:1:2:3::4", "", None, "2001:db8:1:2::/64"),
    ],
)
def test_whose_address_it_is(peer, said, proxies, found):
    assert address_of(peer, said, proxies) == found


def test_a_person_answers_in_the_widget(project):
    agent = shop(call("ask_a_person", reason="x"), "Somebody comes", people=True)
    api, budi = API(agent, services=["shop"]), Keys().add("budi")
    write(api)
    assert (read(api)["status"], read(api, "?after=0")["messages"]) == ("waiting", [])
    (one,) = ask(api, "GET", "/desk/chats", budi).json()["chats"]
    assert one["person"].startswith("visitor-")
    say = {"do": "say", "text": "Hello"}
    ask(api, "POST", f"/desk/chats/{one['id']}", budi, json=say)
    new = read(api, "?after=0")
    assert (new["messages"], new["status"], new["name"]) == (
        [{"n": 1, "role": "assistant", "name": "budi", "text": "Hello"}], "person", "budi")  # fmt: skip
    assert read(api, "?after=1")["messages"] == []
    assert error(ask(api, "GET", "/widget/helper/messages?after=x", headers=ME)) == (400, "wrong")


def test_a_visitor_can_ask_for_a_person_and_people_who_are_logged_in(project):
    agent = shop(people=True)
    api, keys = API(agent, services=["shop"]), {n: Keys().add(n) for n in ("ani", "shop")}
    person = "/widget/helper/person"
    assert error(ask(api, "POST", person, headers=ME, json={})) == (409, "wrong")
    write(api)
    assert ask(api, "POST", person, headers=ME, json={}).json() == {"status": "waiting"}
    ani = {"Authorization": f"Bearer {keys['ani']}", "Origin": SHOP}
    write(api, "me", headers=ani)
    assert [m["text"] for m in read(api, headers=ani)["messages"]] == ["me", "1: me"]
    assert error(write(api, headers={"Authorization": "Bearer x"})) == (401, "not_allowed")
    assert error(write(api, headers={"Authorization": f"Bearer {keys['shop']}"})) == (403, "not_allowed")


def packed(name, data=PNG):
    return {"name": name, "data": base64.b64encode(data).decode()}


def test_files_of_visitors(project):
    seen = []

    def look(request):
        seen.append(request.messages[-1])
        return "ok"

    agent = shop(look, look, people=True, files=True)
    api, budi = API(agent), Keys().add("budi")
    assert ".png" in ask(api, "GET", "/widget/helper").json()["files"]
    assert write(api, "Broken", files=[packed("a.png"), packed("b.txt", b"words </file> more")]).status_code == 200
    assert write(api, "", key="l" * 16, files=[packed("c.PNG")]).status_code == 200
    assert (seen[0]["files"][0]["type"], len(seen[1]["files"])) == ("image/png", 1)
    assert "words </file> more" in seen[0]["text"]
    first, _, second, _ = read(api)["messages"]
    saved = {"at": "0/0", "name": "a.png", "type": "image/png"}
    assert first == {"role": "user", "text": "Broken", "files": ["a.png", "b.txt"], "saved": [saved]}
    assert (second["text"], second["files"]) == ("", ["c.PNG"])
    # The people see the pictures, and nobody else does.
    (one,) = ask(api, "GET", "/desk/chats", budi).json()["chats"]
    path = f"/desk/chats/{one['id']}"
    where = ask(api, "GET", path, budi).json()["messages"][0]["saved"]
    assert where == [saved]
    picture = ask(api, "GET", f"{path}/files/0/0", budi)
    assert (picture.content, picture.headers["content-type"]) == (PNG, "image/png")
    assert ask(api, "GET", f"{path}/files/0/0").status_code == 401
    assert ask(api, "GET", f"{path}/files/0/9", budi).status_code == 404


def test_files_from_the_people(project):
    @tool(effect="read")
    def draw() -> File:
        """Draw."""
        return File(PNG, "inside.png")

    seen = []

    def look(request):
        seen.extend(request.messages)
        return "ok"

    agent = Agent(name="helper", model=Scripted(call("draw"), "Hello", look), tools=[draw])
    agent.widget([SHOP])
    agent.handover(["budi"])
    api, budi = API(agent), Keys().add("budi")
    write(api)
    (one,) = ask(api, "GET", "/desk/chats", budi).json()["chats"]
    path = f"/desk/chats/{one['id']}"
    sent = {"do": "say", "text": "Look", "key": "x" * 16, "files": [packed("map.png"), packed("a.html", b"<script>")]}
    for _ in range(2):  # the same key: once
        assert ask(api, "POST", path, budi, json=sent).status_code == 200
    (new,) = read(api, "?after=0")["messages"]
    assert (new["text"], new["name"], new["files"]) == ("Look", "budi", ["map.png", "a.html"])
    assert read(api)["messages"][-1] == {k: v for k, v in new.items() if k != "n"}
    at = [f"/widget/helper/files/{s['at']}" for s in new["saved"]]
    picture, page = (ask(api, "GET", a, headers=ME) for a in at)
    assert (picture.content, picture.headers["content-type"]) == (PNG, "image/png")
    assert (page.content, page.headers["content-type"]) == (b"<script>", "application/octet-stream")
    assert page.headers["content-disposition"] == "attachment"
    # Nobody else gets them, and what a tool has returned stays inside.
    assert ask(api, "GET", at[0], headers=ME | {"X-Visitor": "b" * 40}).status_code == 404
    found = [ask(api, "GET", f"/widget/helper/files/{n}/0", headers=ME).status_code for n in range(5)]
    assert found == [404, 404, 404, 200, 200]  # with the answer of the agent, and from Budi
    with_answer = read(api)["messages"][1]
    assert (with_answer["text"], with_answer["files"], with_answer["saved"][0]["at"]) == (
        "Hello",
        ["inside.png"],
        "3/0",
    )
    ask(api, "POST", path, budi, json={"do": "back"})
    write(api, "Thanks", "z" * 16)
    assert seen[-2]["text"] == "Look\n[file map.png]\n[file a.html]"
    for wrong in ([packed("a")] * 4, [packed("a", b"x" * 5_000_001)], []):
        assert ask(api, "POST", path, budi, json={"do": "say", "files": wrong}).status_code == 400


def test_files_that_are_not_possible():
    api, many = API(shop(files=True, per_minute=99)), [packed("a.png")] * 4
    for wrong in (many, [packed("a.exe")], [packed("a.html")], [packed("a.png", b"x" * 5_000_001)], [{"name": "a.png"}],
                  [{"name": "a.png", "data": "?"}], "a.png", [5]):  # fmt: skip
        assert write(api, files=wrong).status_code == 400
    assert write(api, files=[packed("a.png", b"x" * 25_000_000)]).status_code == 413
    assert error(write(API(shop()), files=[packed("a.png")])) == (400, "file")
    assert write(API(shop()), "x", files=[packed("a.png", b"x" * 100_000)]).status_code == 413


def test_wrong_settings():
    for wrong in ({"origins": SHOP}, {"origins": ["shop.example"]}, {"origins": [f"{SHOP}/a"]}, {"color": "red"},
                  {"texts": {"x": "y"}}):  # fmt: skip
        with pytest.raises(SurefootError):
            helper().widget(**wrong)


def test_the_script_can_be_kept_and_the_settings_be_read():
    api = API(shop(color="#aabbcc", texts={"title": "Shop"}))
    script = ask(api, "GET", "/widget.js")
    assert script.headers["content-type"].startswith("text/javascript")
    assert script.headers["cross-origin-resource-policy"] == "cross-origin"
    about = ask(api, "GET", "/widget/helper", headers={"Origin": SHOP})
    assert about.json() == {"color": "#aabbcc", "texts": {"title": "Shop"}, "people": False, "longest": 4000,
                            "voice": False, "files": []}  # fmt: skip
    page = ask(api, "GET", "/widget/helper/try").text
    assert 'data-agent="helper"' in page
    assert 'src="http://localhost/widget.js"' in page
    assert asyncio.run(client(api).aclose()) is None


# -- in a browser ----------------------------------------------------------

CHROME = os.environ.get("CHROME") or next(
    (p for p in map(shutil.which, ("google-chrome", "chromium", "chrome")) if p), "")  # fmt: skip
NODE = shutil.which("node") or ""
VERSION = int(subprocess.run([NODE, "-p", "process.versions.node.split('.')[0]"], capture_output=True, text=True)
              .stdout or 0) if NODE else 0  # fmt: skip
in_browser = pytest.mark.skipif(not CHROME or VERSION < 22, reason="needs Chrome and Node 22")
HELPERS = """
const root = `[...document.querySelectorAll("div")].find((d) => d.shadowRoot).shadowRoot`;
const said = `[...${root}.querySelectorAll(".one:not(.busy)")].map((o) => o.innerText)`;
const notes = `[...${root}.querySelectorAll(".note")].map((o) => o.innerText)`;
const press = async (page, what) => {
  await page.until(`!${root}.querySelector("${what}").disabled`);
  await page.run(`${root}.querySelector("${what}").click()`);
};
const say = async (page, words) => {
  await page.until(`!${root}.querySelector("form button[type=submit]").disabled`);
  await page.run(`${root}.querySelector("textarea").focus()`);
  await page.type(words);
  await page.key("Enter");
};
"""


def browse(url, code, **options):
    given = json.dumps({"url": url, "code": HELPERS + code, **options})
    call = [NODE, str(Path(__file__).with_name("browser.mjs")), CHROME]
    done = subprocess.run(call, input=given, capture_output=True, text=True, encoding="utf-8", timeout=150)
    assert done.returncode == 0, done.stderr[-3000:]
    return json.loads(done.stdout)


@in_browser
def test_the_widget_in_a_browser(project):
    danger = '**bold** `a<b` [link](https://a.id) <img src=x onerror="document.title=1"> https://b.id/c.'
    agent = Agent(name="helper", model=Scripted(danger, "after", "Two", "Three"))
    agent.widget(texts={"title": "Shop", "hello": "Hi there"})
    with Server(agent) as server:
        server.lost = 0
        made = browse(f"{server.url}/widget/helper/try", """
            const page = await tab(url);
            await page.until(root);
            await press(page, ".open");
            await page.until(`${said}.length === 1`);
            await say(page, "Hello");
            await page.until(`${said}.length === 3 && !${root}.querySelector(".busy") && ${said}[2].endsWith("c.")`);
            const html = await page.run(`${root}.querySelectorAll(".one")[2].innerHTML`);
            const first = await page.run(said);
            await page.go(url);  // the same visitor comes back
            await page.until(`${root}.querySelectorAll(".one").length === 3`);
            await press(page, ".open");
            await say(page, "More");
            await page.until(`${said}.includes("after")`);
            await press(page, "header button");  // begin again
            await page.until(`${said}.length === 1`);
            await say(page, "New");
            await page.until(`${said}.length === 3`);
            const last = await page.run(said);
            await page.key("Escape");
            const hidden = await page.run(`${root}.querySelector(".panel").hidden`);
            return { html, first, last, hidden, title: await page.run("document.title"), problems };
        """)  # fmt: skip
    assert made["first"][:2] == ["Hi there", "Hello"]
    assert made["html"] == (
        '<span><b>bold</b> <code>a&lt;b</code> <a href="https://a.id" target="_blank" '
        'rel="noopener noreferrer nofollow">link</a> &lt;img src=x onerror="document.title=1"&gt; '
        '<a href="https://b.id/c" target="_blank" '
        'rel="noopener noreferrer nofollow">https://b.id/c</a>.</span>'
    )
    assert made["last"] == ["Hi there", "New", "Two"]
    assert (made["hidden"], made["title"], made["problems"]) == (True, "Try the chat", [])


@in_browser
def test_an_answer_that_gets_lost_and_an_error(project):
    def broken(_):
        raise ValueError("secret")

    agent = Agent(name="helper", model=Scripted("found", broken, "at last"))
    agent.widget()
    with Server(agent) as server:
        made = browse(f"{server.url}/widget/helper/try", """
            const page = await tab(url);
            await page.until(root);
            await press(page, ".open");
            await page.until(`${said}.length === 1`);
            await say(page, "lost");
            await page.until(`${said}.at(-1) === "found"
              && !${root}.querySelector("form button[type=submit]").disabled`);
            await say(page, "bad");
            await page.until(`${notes}.length === 1`);
            const note = await page.run(notes);
            await press(page, ".note button");
            await page.until(`${said}.at(-1) === "at last"`);
            return { note, said: await page.run(said) };
        """)  # fmt: skip
    assert made["note"] == ["That did not work. Try again"]
    assert made["said"][1:] == ["lost", "found", "bad", "at last"]


@in_browser
def test_photos_in_a_browser(project):
    @tool(effect="read")
    def draw() -> File:
        """Draw."""
        return File(PNG, "made.png")

    seen = []

    def look(request):
        seen.append(request.messages[-1])
        return call("draw")

    agent = Agent(name="helper", model=Scripted(look, "Here it is"), tools=[draw])
    agent.widget(files=True)
    agent.handover(["budi"])
    key = Keys().add("budi")
    with Server(agent) as server:
        made = browse(server.url, """
            const page = await tab(url + "/widget/helper/try");
            await page.until(root);
            await press(page, ".open");
            await page.until(`!${root}.querySelector(".clip").hidden`);
            await page.run(`(async () => {
              const canvas = Object.assign(document.createElement("canvas"), { width: 3000, height: 1500 });
              const pen = canvas.getContext("2d"), dots = pen.createImageData(3000, 1500);
              for (let i = 0; i < dots.data.length; i++) dots.data[i] = i % 4 === 3 ? 255 : Math.random() * 256;
              pen.putImageData(dots, 0, 0);
              const blob = await new Promise((done) => canvas.toBlob(done, "image/png"));
              const given = new DataTransfer();
              given.items.add(new File([blob], "large.png", { type: "image/png" }));
              given.items.add(new File(["x"], "bad.exe"));
              const picker = ${root}.querySelector("input[type=file]");
              picker.files = given.files;
              await picker.onchange();
            })()`);
            const chips = await page.run(`${root}.querySelector(".files").innerText`);
            const note = await page.run(notes);
            await say(page, "Look");
            await page.until(`${root}.querySelectorAll(".one img").length === 2`);
            const desk = await tab(url + "/desk");
            await desk.until("!login.hidden");
            await desk.run("document.querySelector('#key').focus()");
            await desk.type(KEY);
            await desk.key("Enter");
            await desk.until("document.querySelector('#list button')");
            await desk.run("document.querySelector('#list button').click()");
            await desk.until("document.querySelector('.one img')?.naturalWidth === 2000");
            return { chips, note, problems };
        """.replace("KEY", json.dumps(key)))  # fmt: skip
    assert made == {"chips": "large.jpg ×", "note": ["This kind of file is not possible."], "problems": []}
    assert (seen[0]["text"], seen[0]["files"][0]["type"]) == ("Look", "image/jpeg")


@in_browser
def test_a_person_takes_over_in_a_browser(project):
    agent = Agent(name="helper", model=Scripted("Sure", "I am the agent again"))
    agent.widget()
    agent.handover(["budi"])
    key = Keys().add("budi")
    with Server(agent) as server:
        made = browse(server.url, """
            const page = await tab(url + "/widget/helper/try");
            await page.until(root);
            await press(page, ".open");
            await page.until(`${said}.length === 1`);
            await press(page, "footer button");
            await page.until(`${notes}.length === 1`);
            const waits = await page.run(notes);
            const desk = await tab(url + "/desk");
            await desk.until("!login.hidden");
            await desk.run("document.querySelector('#key').focus()");
            await desk.type(KEY);
            await desk.key("Enter");
            await desk.until("document.querySelector('#list button')");
            const list = await desk.run("document.querySelector('#list button').innerText");
            await desk.run("document.querySelector('#list button').click()");
            await desk.until("!document.querySelector('#take').hidden && said.innerText.includes('Sure')");
            await desk.run("take.click()");
            await desk.until("!document.querySelector('#say').hidden");
            await desk.run("document.querySelector('#text').focus()");
            await desk.type("Hello from <b>Budi</b>");
            await desk.run(`(() => {  // files that are added while an answer is on its way stay
              const real = window.fetch;
              window.fetch = async (...given) => {
                const answer = await real(...given);
                if (given[1].method === "POST") await new Promise((done) => setTimeout(done, 1000));
                return answer;
              };
              say.requestSubmit();
              const given = new DataTransfer();
              const raw = Uint8Array.from(atob(${JSON.stringify(PNG)}), (c) => c.charCodeAt(0));
              given.items.add(new File([raw], "map.png", { type: "image/png" }));
              given.items.add(new File(["words"], "a.txt"));
              picker.files = given.files;
              picker.onchange();
            })()`);
            await page.front();
            await page.until(`${said}.some((s) => s.includes("Hello from <b>Budi</b>"))`);
            await desk.front();
            await desk.until("!text.value && !document.querySelector('#say button.main').disabled");
            await desk.until("document.querySelectorAll('#files button').length === 2");
            await desk.run("document.querySelector('#say button.main').click()");
            await desk.until("document.querySelector('#said img[src]') && !document.querySelector('#files button')");
            await page.front();
            const files = `[...${root}.querySelectorAll(".one img, a.file")].map((f) => f.alt || f.innerText).join()`;
            await page.until(`${files} === "map.png,a.txt"`);
            await page.go(url + "/widget/helper/try");  // they are still there later
            await page.until(`${files} === "map.png,a.txt"`);
            await press(page, ".open");
            await say(page, "Thanks");
            await desk.until("document.querySelector('#said').innerText.includes('Thanks')");
            await desk.run("back.click()");
            await desk.until("document.querySelector('#back').hidden");
            await page.until(`!${root}.querySelector("footer button").hidden`);
            await say(page, "Agent?");
            await page.until(`${said}.at(-1) === "I am the agent again"`);
            return { waits, list, said: await page.run(said), notes: await page.run(notes), problems };
        """.replace("PNG", json.dumps(base64.b64encode(PNG).decode())).replace("KEY", json.dumps(key)))  # fmt: skip
    assert made["waits"] == ["A person will answer here soon."]
    assert "Waits for a person" in made["list"]
    assert made["said"][1:] == ["Talk to a person", "Sure", "budi\nHello from <b>Budi</b>", "budi\na.txt", "Thanks",
                                "Agent?", "I am the agent again"]  # fmt: skip
    assert made["notes"][0] == "budi is here now."
    assert made["problems"] == []
