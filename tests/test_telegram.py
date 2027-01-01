"""An agent as a bot in Telegram."""

import re
import time

import pytest
from fake_telegram import TOKEN, Telegram
from test_api import PNG, count, helper

from surefoot import File, Limits, SurefootError, channels, desk, engine, forget, telegram, tool, waiting
from surefoot.channels import split
from surefoot.errors import ModelError
from surefoot.telegram import as_html
from surefoot.testing import call
from surefoot.waiting import Worker


@pytest.fixture
def there(project, monkeypatch):
    monkeypatch.setenv("BOT", TOKEN)
    monkeypatch.setattr(telegram, "_POLL", 0)
    monkeypatch.setattr(waiting, "BEAT", 0.05)
    return Telegram()


def bot(there, *answers, _agent=None, **options):
    agent = _agent or helper(*answers)
    agent.telegram("BOT", api=there.url, **options)
    return agent


def until(agent, what):
    """Let a worker work until something has happened."""
    import asyncio

    async def go():
        worker = Worker([agent], look=0.01)
        task = asyncio.create_task(worker.go())
        try:
            async with asyncio.timeout(30):
                while not what():
                    await asyncio.sleep(0.01)
        finally:
            worker.stopping = True
            await task

    asyncio.run(go())


def test_a_conversation(there):
    agent = bot(there, hello="Hi from the shop")
    for text in ("/start", "one", "two"):
        there.write(text)
    there.write("other", person=8)
    until(agent, lambda: len(there.sent) == 4)
    assert there.texts() == ["Hi from the shop", "1: one", "2: two"]
    assert there.texts(8) == ["1: other"]
    assert "sendChatAction" in there.calls
    there.write("/new@my_bot")
    there.write("three")
    until(agent, lambda: len(there.sent) == 6)
    assert there.texts()[-1] == "1: three"
    # Nothing is left, and nobody gets an answer twice.
    until(agent, lambda: True)
    assert len(there.sent) == 6
    forget("telegram-7")
    there.write("again")
    until(agent, lambda: len(there.sent) == 7)
    assert there.texts()[-1] == "1: again"


def test_pictures_files_and_other_kinds(there):
    @tool(effect="read")
    def draw() -> File:
        """Draw."""
        return File(PNG, "a.png")

    seen = []

    def look(request):
        seen.append(request.messages[-1])
        return call("draw")

    agent = helper(look, "Here", look, "Read", tools=[draw])
    bot(there, _agent=agent)
    there.files = {"p2": PNG, "d": b"some words"}
    there.write(photo=[{"file_id": "p1"}, {"file_id": "p2"}], caption="What is it?")
    there.write(document={"file_id": "d", "file_name": "a.txt", "mime_type": "text/plain"})
    there.write(sticker={"file_id": "v"})
    there.write(document={"file_id": "x", "file_name": "a.zip", "file_size": 30_000_000})
    until(agent, lambda: len(there.sent) == 6)
    assert (seen[0]["text"], seen[0]["files"][0]["type"]) == ("What is it?", "image/png")
    assert "some words" in seen[1]["text"]
    assert there.sent[1]["photo"] == PNG
    assert "cannot read that kind" in there.texts()[-2]
    assert "cannot be read" in there.texts()[-1]


def test_who_may_use_it_and_how_much(there):
    agent = bot(there, only=[7, "@user9"], per_minute=2)
    for person in (7, 8, 9, 7, 7):
        there.write("a", person=person)
    until(agent, lambda: len(there.sent) == 5)
    assert there.texts() == ["1: a", "2: a", "That was a lot at once. Please try again later."]
    assert there.texts(8) == ["This bot is not for everybody. Your number is 8."]
    assert there.texts(9) == ["1: a"]


def test_in_groups_it_answers_whoever_talks_to_it(there):
    group = {"chat": {"id": -5, "type": "supergroup"}}
    ani, bot_ = {"id": 7, "first_name": "Ani\nx", "is_bot": False}, {"id": 99, "is_bot": True}
    mine, seen, before = group | {"from": ani}, [], {"from": ani, "text": "a photo"}

    def look(request):
        seen.append(request.messages[-1]["text"])
        return f"answer {len(seen)}"

    agent = bot(there, *[look] * 9, groups=True)
    there.write("Hello everybody", about=group)
    there.write("@shop_botanist hi", about=group)
    there.write("/new@other_bot", about=group)
    there.write("@Shop_bot  what is this?", about=mine, reply_to_message=before)
    there.write("and why?", about=mine, reply_to_message={"from": bot_, "text": "answer 1"})
    there.write("@shop_bot in a topic", about=mine, is_topic_message=True, message_thread_id=3)
    there.write("alone", person=7)
    there.write("@shop_bot", about=group)
    until(agent, lambda: len(there.sent) == 5)
    assert sorted(seen) == [
        "Ani x: and why?", "Ani x: in a topic",
        "[In answer to Ani x: a photo]\nAni x: what is this?", "alone"]  # fmt: skip
    said = [s for s in there.sent if s["chat_id"] == "-5"]
    assert {s["reply_parameters"]["message_id"] for s in said} == {4, 5, 6, 8}
    assert [s.get("message_thread_id") for s in said].count(3) == 1
    assert "reply_parameters" not in next(s for s in there.sent if s["chat_id"] == "7")
    assert agent.bots[0].me["id"] == 99
    # A group is one user, and does not see what the agent knows about its members.
    assert desk.listed({"helper": agent}) == []
    agent.handover(["budi"])
    people = [c["person"] for c in desk.listed({"helper": agent})]
    assert sorted(people) == ["telegram-7", "telegram-group-5", "telegram-group-5"]


def test_only_some_groups(there):
    agent = bot(there, groups=True, only=[-5])
    for chat in (-5, -6):
        there.write("@shop_bot hi", about={"chat": {"id": chat, "type": "group"}})
    there.write("x", person=8)
    until(agent, lambda: len(there.sent) == 2)
    assert sorted(s["chat_id"] for s in there.sent) == ["-5", "8"]


def test_groups_and_bots_are_left_alone(there):
    agent = bot(there)
    there.write("a", **{"from": {"id": 7, "is_bot": True}})
    there.updates[-1]["message"]["chat"] = {"id": -5, "type": "group"}
    there.write("b")
    until(agent, lambda: there.sent)
    assert [s["text"] for s in there.sent] == ["1: b"]


@pytest.mark.filterwarnings("ignore:A message to helper has failed")
def test_errors_of_the_model_and_limits(there, monkeypatch):
    def busy(_):
        raise ModelError("busy", retry=True)

    def broken(_):
        raise ValueError("secret")

    for where, name, value in ((engine, "RETRIES", 1), (engine, "BACKOFF", 0.01), (channels, "_AGAIN", 0.01)):
        monkeypatch.setattr(where, name, value)
    agent = bot(there, *[busy] * 4, "now", broken, count)
    there.write("a")
    there.write("b")
    until(agent, lambda: len(there.sent) == 2)
    assert there.texts() == ["now", "Sorry, that did not work. Please try again."]
    agent.limits = Limits(runs_per_day=1)
    there.write("c")
    there.write("d")
    until(agent, lambda: len(there.sent) == 4)
    assert there.texts()[2:] == ["2: c", "That was a lot at once. Please try again later."]


def test_telegram_refuses(there):
    agent = bot(there)
    there.wrong = [(429, {"description": "Too Many Requests", "parameters": {"retry_after": 1}}),
                   (400, {"description": "Bad Request: can't parse entities"})]  # fmt: skip
    there.write("**a**")
    until(agent, lambda: there.sent)
    assert there.texts() == ["1: **a**"]
    assert "parse_mode" not in there.sent[0]
    there.wrong = [(403, {"description": "Forbidden: bot was blocked by the user"})]
    there.write("b")
    with pytest.warns(UserWarning, match="blocked"):
        until(agent, lambda: not there.wrong)
    there.write("c")
    until(agent, lambda: len(there.sent) == 2)
    assert there.texts()[-1] == "3: c"


def test_a_person_takes_over(there):
    agent = bot(there, call("ask_a_person", reason="help"), "One moment", count)
    agent.handover(["budi"])
    there.write("a person please")
    until(agent, lambda: there.sent)
    (one,) = desk.listed({"helper": agent})
    assert (one["status"], one["person"]) == ("waiting", "telegram-7")
    there.write("hello?")
    until(agent, lambda: desk.listed({"helper": agent})[0]["unread"] == 2)
    desk.say(one["id"], "budi", "I am here", "k")
    desk.say(one["id"], "budi", "I am here", "k")
    until(agent, lambda: len(there.sent) == 2)
    assert there.texts() == ["One moment", "I am here"]
    desk.give_back(one["id"], "budi")
    there.write("bye")
    until(agent, lambda: len(there.sent) == 3)
    assert there.texts()[-1] == "3: bye"


def test_only_one_worker_asks(there, monkeypatch):
    first, second, third = (channels.Post([bot(there)], o) for o in ("a", "b", "c"))
    assert (first.hold("telegram helper"), second.hold("telegram helper")) == (0, None)
    first.leave()
    assert second.hold("telegram helper") == 0
    now = time.time
    monkeypatch.setattr(channels.time, "time", lambda: now() + 40)
    assert third.hold("telegram helper") == 0  # the other one is gone


def test_what_comes_too_late_changes_nothing(there):
    agent = bot(there)
    first, second = (channels.Post([agent], o) for o in ("a", "b"))
    there.write("one")
    assert first.hold("telegram helper") == 0
    first.leave()
    assert first.hold("telegram helper") is None  # a thread that was still at it
    assert second.hold("telegram helper") == 0
    agent.bots[0].keep(first, there.updates)
    assert second.take("inbox") == []
    for _ in range(2):
        agent.bots[0].keep(second, there.updates)
    (row,) = second.take("inbox")
    second.done("inbox", row)
    agent.bots[0].keep(second, there.updates)  # Telegram gives it again
    assert second.take("inbox") == []


def test_wrong_settings(there, monkeypatch):
    with pytest.raises(SurefootError, match="is a secret"):
        helper().telegram(TOKEN)
    with pytest.raises(SurefootError, match="takes a list"):
        helper().telegram("BOT", only="ani")
    monkeypatch.setenv("BOT", "x")
    with pytest.raises(SurefootError, match="@BotFather"):
        Worker([bot(there)])


@pytest.mark.parametrize(
    ("text", "made"),
    [
        ("a **b** <i> & c", "a <b>b</b> &lt;i&gt; &amp; c"),
        ("# Title\n- one\n* two", "<b>Title</b>\n• one\n• two"),
        ("`a<b` and ```py\nx = 1 ** 2\n``` end", "<code>a&lt;b</code> and <pre>x = 1 ** 2</pre> end"),
        ("[Shop](https://a.id/?a=1&b=2)", '<a href="https://a.id/?a=1&amp;b=2">Shop</a>'),
        ("[x](javascript:alert(1)) 2 ** 3 ** 4", "[x](javascript:alert(1)) 2 ** 3 ** 4"),
        ("**[a](https://b.id)**", '<b><a href="https://b.id">a</a></b>'),
    ],
)
def test_forms(text, made):
    assert as_html(text) == made


def test_long_answers():
    text = "\n\n".join(f"paragraph {n} " + "word " * 100 for n in range(30))
    parts = split(text)
    assert all(len(p) <= 3600 for p in parts)
    assert re.sub(r"\s+", " ", " ".join(parts)).strip() == re.sub(r"\s+", " ", text).strip()
    code = split("Look:\n```py\n" + "x = 1\n" * 1500 + "```\nend")
    assert len(code) > 2
    assert all(p.count("```") == 2 for p in code[:-1])
    assert as_html(code[1]).startswith("<pre>x = 1")
    assert split("x" * 8000) == ["x" * 3500, "x" * 3500, "x" * 1000]
    assert split("  ") == []
