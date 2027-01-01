"""An agent in WhatsApp, with an imitation of the servers of Meta."""

import time
from pathlib import Path

import pytest
from fake_whatsapp import NUMBER, SECRET, TOKEN, WhatsApp, delivery, signature
from test_api import PNG, ask, helper, post
from test_telegram import until

from surefoot import API, File, SurefootError, channels, desk, forget, tool, waiting, whatsapp
from surefoot.cli import main
from surefoot.errors import ModelError
from surefoot.testing import call
from surefoot.whatsapp import as_whatsapp


@pytest.fixture
def there(project, monkeypatch):
    monkeypatch.setenv("WHATSAPP_TOKEN", TOKEN)
    monkeypatch.setenv("WHATSAPP_APP_SECRET", SECRET)
    monkeypatch.setenv("WHATSAPP_NUMBER_ID", NUMBER)
    monkeypatch.setattr(waiting, "BEAT", 0.05)
    monkeypatch.setattr(whatsapp, "_PATIENCE", 0)
    return WhatsApp()


def bot(there, *answers, _agent=None, **options):
    agent = _agent or helper(*answers)
    agent.whatsapp(api=there.url, **options)
    return agent


def bring(agent, raw, sign=None):
    """Meta brings something to the server."""
    headers = {"Content-Type": "application/json", "X-Hub-Signature-256": signature(raw) if sign is None else sign}
    return ask(API(agent), "POST", "/whatsapp", headers=headers, content=raw)


def test_a_conversation(there):
    agent = bot(there, hello="Hi from the shop")
    for text in ("/start", "one", "two"):
        assert bring(agent, delivery(there.message(text))).json() == {"ok": True}
    bring(agent, delivery(there.message("other", person="ID.99")))
    until(agent, lambda: len(there.sent) == 4)
    assert there.texts() == ["Hi from the shop", "1: one", "2: two"]
    assert there.texts("ID.99") == ["1: other"]
    assert there.sent[0]["recipient_type"] == "individual"
    bring(agent, delivery(there.message("/new"), there.message("three")))  # both at once
    until(agent, lambda: len(there.sent) == 6)
    assert there.texts()[-2:] == ["Kita mulai dari awal. Ada yang bisa dibantu?", "1: three"]
    forget("whatsapp-6281")
    bring(agent, delivery(there.message("again")))
    until(agent, lambda: len(there.sent) == 7)
    assert there.texts()[-1] == "1: again"


def test_the_order_is_the_one_of_the_people(there):
    agent, now = bot(there), int(time.time())
    first, second, third = (there.message(t, at=now - a) for t, a in (("a", 60), ("b", 50), ("c", 50)))
    for message in (second, first, third):  # two of them have the same second
        bring(agent, delivery(message))
    until(agent, lambda: len(there.sent) == 3)
    assert there.texts() == ["1: a", "2: b", "3: c"]


def test_it_shows_that_it_writes(there):
    def slow(request):
        time.sleep(0.5)
        return "Done"

    agent = bot(there, slow)
    bring(agent, delivery(there.message("a")))
    until(agent, lambda: there.sent)
    assert there.calls[0] == {"messaging_product": "whatsapp", "status": "read", "message_id": "wamid.in1",
                              "typing_indicator": {"type": "text"}}  # fmt: skip


def test_only_meta_can_bring_something(there, caplog):
    agent, raw = bot(there), delivery(there.message("a"))
    for sign in ("", "sha256=", "sha256=" + "0" * 64, signature(raw, "other"), signature(raw + b" ")):
        assert bring(agent, raw, sign).status_code == 401
    assert ask(API(agent), "POST", "/whatsapp", content=raw).status_code == 401
    assert ask(API(helper()), "POST", "/whatsapp", content=raw).status_code == 404
    assert bring(agent, raw).status_code == 200
    assert bring(agent, raw).status_code == 200  # a second time does nothing
    until(agent, lambda: there.sent)
    until(agent, lambda: True)
    assert there.texts() == ["1: a"]
    for odd in (b"no", b"[]", b'{"entry": 1}', b'{"entry": [{"changes": [1]}]}'):
        assert bring(agent, odd).status_code == 200  # it would not get better if Meta sent it again
    assert "not in the form" in caplog.text
    bring(agent, delivery(there.message("a"), number="1"))
    assert "No agent has the number with the id 1" in caplog.text


def test_meta_looks_whether_the_address_is_ours(there):
    agent = bot(there)
    query = {"hub.mode": "subscribe", "hub.challenge": "1158201444", "hub.verify_token": agent.bots[0].proof()}
    answer = ask(API(agent), "GET", "/whatsapp", params=query)
    assert (answer.status_code, answer.text) == (200, "1158201444")
    assert answer.headers["content-type"].startswith("text/plain")
    for wrong in ({"hub.verify_token": "é"}, {"hub.verify_token": ""}, {"hub.mode": "other"}):
        assert ask(API(agent), "GET", "/whatsapp", params=query | wrong).status_code == 403


def test_two_agents_with_a_number_each(there, monkeypatch):
    sales, help_ = helper(), helper(lambda r: "help")
    sales.name, help_.name = "sales", "help"
    sales.whatsapp(api=there.url)
    help_.whatsapp(number="22222", api=there.url)
    api = API(sales, help_)
    raw = delivery(there.message("a"), number="22222")
    headers = {"Content-Type": "application/json", "X-Hub-Signature-256": signature(raw)}
    assert ask(api, "POST", "/whatsapp", headers=headers, content=raw).status_code == 200
    with channels.guarded(channels._file(), channels.TABLES) as db:
        assert db.execute("select bot from inbox").fetchall()[0][0] == "whatsapp help"
    help_.whatsapp(api=there.url)
    with pytest.raises(SurefootError, match="same bot"):
        channels.Post([sales, help_], "a")


def test_pictures_files_and_other_kinds(there):
    @tool(effect="read")
    def draw() -> list[File]:
        """Draw."""
        return [File(PNG, "a.png"), File(b"a,b", "a.csv")]

    seen = []

    def look(request):
        seen.append(request.messages[-1])
        return call("draw")

    agent = helper(look, "Here", lambda r: seen.append(r.messages[-1]) or "Read",
                   lambda r: seen.append(r.messages[-1]) or "Where", tools=[draw])  # fmt: skip
    bot(there, _agent=agent)
    there.files = {"p": PNG, "d": b"some words", "large": b"x"}
    english = {"person": "1555"}
    for one in (
        there.message(type="image", image={"id": "p", "mime_type": "image/png", "caption": "What is it?"}, **english),
        there.message(type="document", document={"id": "d", "filename": "a.txt", "mime_type": "text/plain"}, **english),
        there.message(type="location", location={"latitude": -6.2, "longitude": 106.8, "name": "Monas"}, **english),
        there.message(type="sticker", sticker={"id": "s"}, **english),
        there.message(type="reaction", reaction={"emoji": "x", "message_id": "1"}, **english),
        there.message(type="document", document={"id": "large", "mime_type": "text/plain"}, **english),
    ):
        bring(agent, delivery(one))
    until(agent, lambda: len(there.sent) == 7)
    assert (seen[0]["text"], seen[0]["files"][0]["type"]) == ("What is it?", "image/png")
    assert "some words" in seen[1]["text"]
    assert seen[2]["text"] == "[Location: Monas, -6.2, 106.8]"
    assert [s["type"] for s in there.sent[:3]] == ["text", "image", "document"]
    assert there.sent[2]["document"] == {"id": "2", "filename": "a.csv"}
    assert there.uploads == {"1": ("image/png", PNG), "2": ("text/plain", b"a,b")}
    texts = there.texts("1555")
    assert "cannot read that kind" in texts[-2]
    assert "cannot be read" in texts[-1]


def test_voice_and_buttons(there):
    heard = []
    agent = helper(hear=lambda file: heard.append((file.type, file.data)) or "where is it")
    bot(there, _agent=agent)
    there.files = {"v": b"OggS"}
    voice = {"id": "v", "mime_type": "audio/ogg; codecs=opus", "voice": True}
    bring(agent, delivery(there.message(type="audio", audio=voice)))
    choice = {"type": "button_reply", "button_reply": {"id": "1", "title": "No"}}
    for one in (
        there.message(type="button", button={"payload": "p", "text": "Yes"}),
        there.message(type="interactive", interactive=choice),
        there.message("a\0\ud83d"),
    ):
        bring(agent, delivery(one))
    until(agent, lambda: len(there.sent) == 4)
    assert heard == [("audio/ogg", b"OggS")]
    assert "where is it" in there.texts()[0]
    assert there.texts()[1:] == ["2: Yes", "3: No", "4: a?"]


def test_who_may_use_it_and_how_much(there):
    agent = bot(there, only=["+1 555-7", "@Ani"], per_minute=2)
    for person in ("15557", "15558", "US.9", "15557", "15557"):
        bring(agent, delivery(there.message("a", person=person)))
    until(agent, lambda: len(there.sent) == 5)
    assert there.texts("15557") == ["1: a", "2: a", "That was a lot at once. Please try again later."]
    assert there.texts("15558") == ["This bot is not for everybody. Your number is 15558."]
    assert there.texts("US.9") == ["1: a"]  # known by the name, without a number


def test_when_meta_says_no(there, monkeypatch, caplog):
    monkeypatch.setattr(channels.random, "uniform", lambda a, b: 0)
    agent = bot(there)
    about = {"message": "(#x) no", "error_data": {"details": "Too fast"}}
    there.wrong = [(400, about | {"code": 130429}), (500, about | {"code": 131000}), (400, about | {"code": 131056})]
    monkeypatch.setattr(whatsapp, "_BUSY", set())
    monkeypatch.setattr(whatsapp, "_BROKEN", {130429, 131000, 131056})
    bring(agent, delivery(there.message("a")))
    until(agent, lambda: there.sent)  # all three can be tried again, whatever the status says
    there.wrong = [(400, about | {"code": 131026})]
    bring(agent, delivery(there.message("b")))
    with pytest.warns(UserWarning, match="Too fast"):
        until(agent, lambda: not there.wrong)
    why = {"code": 131047, "title": "Re-engagement message", "error_data": {"details": "More than 24 hours"}}
    failed = {"id": "wamid.out1", "status": "failed", "recipient_id": "6281", "errors": [why]}
    bring(agent, delivery({"statuses": [failed, {"id": "1", "status": "read"}]}))
    assert "did not arrive: More than 24 hours (error 131047)" in caplog.text


@pytest.mark.parametrize(
    ("code", "status", "made"), [(190, 401, 401), (131056, 400, 429), (2, 400, 500), (100, 400, 400)]
)
def test_what_an_error_means(there, monkeypatch, recwarn, code, status, made):
    import asyncio

    agent = bot(there)
    there.wrong = [(status, {"message": "no", "code": code})]
    with pytest.raises(channels.Refused) as error:
        asyncio.run(agent.bots[0].send("1", {"text": "a"}))
    assert error.value.status == made
    assert TOKEN not in str(error.value)
    assert [w for w in recwarn if "WHATSAPP_TOKEN" in str(w.message)] if code == 190 else True


def test_people_answer_within_a_day(there, monkeypatch):
    agent = bot(there)
    agent.handover(["budi"])
    bring(agent, delivery(there.message("a")))
    until(agent, lambda: there.sent)
    (found,) = desk.listed({agent.name: agent})
    desk.take(found["id"], "budi")
    desk.say(found["id"], "budi", "I am **here**", files=[File(PNG, "a.png")])
    until(agent, lambda: len(there.sent) == 3)
    assert there.texts() == ["1: a", "I am *here*"]
    monkeypatch.setattr(channels, "_WHATSAPP", -1)
    with pytest.raises(channels.Closed, match="24 hours"):
        desk.say(found["id"], "budi", "too late")
    until(agent, lambda: True)
    assert len(there.sent) == 3


def test_the_desk_says_that_it_is_too_late(there, monkeypatch):
    from surefoot.identity import Keys

    key = Keys().add("budi")
    agent = bot(there)
    agent.handover(["budi"])
    bring(agent, delivery(there.message("a")))
    until(agent, lambda: there.sent)
    (found,) = desk.listed({agent.name: agent})
    monkeypatch.setattr(channels, "_WHATSAPP", -1)
    answer = post(API(agent), f"/desk/chats/{found['id']}", {"do": "say", "text": "Hi"}, key)
    assert (answer.status_code, answer.json()["error"]["type"]) == (409, "closed")


def test_a_busy_model_is_asked_again(there, monkeypatch):
    monkeypatch.setattr(channels, "_AGAIN", 0)
    agent = bot(there, ModelError("busy", retry=True), ModelError("busy", retry=True), ModelError("busy", retry=True),
                ModelError("busy", retry=True), "Here")  # fmt: skip
    bring(agent, delivery(there.message("a")))
    until(agent, lambda: there.sent)
    assert len(there.sent) == 1


def test_the_forms_of_whatsapp():
    assert as_whatsapp("# The **title**\n* one\n- **two** and *three*\n~~no~~") == (
        "*The title*\n- one\n- *two* and _three_\n~no~"
    )
    assert as_whatsapp("[Shop](https://a.b/c) 2 * 3 * 4, a*b*c") == "Shop: https://a.b/c 2 * 3 * 4, a*b*c"
    assert as_whatsapp("```python\na = **b**\n```\nand `**c**`") == "```a = **b**```\nand `**c**`"


def test_what_is_missing(there, monkeypatch, capsys):
    Path("app.py").write_text(
        "from surefoot import Agent\nfrom surefoot.testing import Scripted\n"
        f"shop = Agent(model=Scripted('a'), name='shop')\nshop.whatsapp(api={there.url!r})\n"
    )
    assert main(["whatsapp", "app.py"]) == 0
    said = capsys.readouterr().out
    assert "Shop +62 811" in said
    assert bot(there).bots[0].proof() in said
    monkeypatch.setenv("WHATSAPP_TOKEN", "old")
    with pytest.warns(UserWarning, match="WHATSAPP_TOKEN"):
        assert main(["whatsapp", "app.py"]) == 1
    assert "does not accept the token" in capsys.readouterr().err
    monkeypatch.delenv("WHATSAPP_APP_SECRET")
    with pytest.raises(SystemExit):
        main(["whatsapp", "app.py"])
    assert "App secret" in capsys.readouterr().out
    with pytest.raises(SurefootError, match="in the code"):
        helper().whatsapp(token="EAA-x")
    with pytest.raises(SurefootError, match="only digits"):
        monkeypatch.setenv("WHATSAPP_APP_SECRET", SECRET)
        monkeypatch.setenv("WHATSAPP_NUMBER_ID", "+62 811")
        bot(there).bots[0].check()
