"""An agent as an app in Slack."""

import json
from urllib.parse import parse_qs, urlsplit

import pytest
from fake_slack import APP, BOT, Slack
from test_api import PNG, count, helper
from test_telegram import until

from surefoot import File, SurefootError, channels, cli, desk, tool, waiting
from surefoot.slack import make_app
from surefoot.testing import call
from surefoot.waiting import Worker


@pytest.fixture
def there(project, monkeypatch):
    monkeypatch.setenv("SLACK_BOT_TOKEN", BOT)
    monkeypatch.setenv("SLACK_APP_TOKEN", APP)
    monkeypatch.setattr(waiting, "BEAT", 0.05)
    return Slack()


def app(there, *answers, _agent=None, **options):
    agent = _agent or helper(*answers)
    agent.slack(api=there.url, **options)
    return agent


def test_a_conversation(there):
    agent = app(there, hello="Hi from the shop")
    there.write("!hello")
    there.write("one", twice=True)  # Slack may send the same message again
    there.write("two &amp; <https://a.id|a.id> <https://b.id/x|here>")
    there.write("satu", user="U8", channel="D8")
    there.write("edited", subtype="message_changed")
    there.write("from a bot", bot_id="B1")
    until(agent, lambda: len(there.sent) == 4 and not there.waiting)
    assert there.texts() == ["Hi from the shop", "1: one", "2: two & https://a.id here (https://b.id/x)"]
    assert there.texts("D8") == ["1: satu"]
    done = [m for m, _ in there.calls]
    assert done.count("reactions.add") == done.count("reactions.remove") == 3
    assert all("thread_ts" not in s for s in there.sent)
    there.write("!new")
    there.write("three")
    until(agent, lambda: len(there.sent) == 6)
    assert there.texts()[-1] == "1: three"


def test_in_channels_it_answers_in_a_thread(there):
    seen = []

    def look(request):
        seen.append(request.messages[-1]["text"])
        return f"answer {len(seen)}"

    agent = app(there, *[look] * 3)
    ts = there.write("<@UBOT> hi <@U8>, <@U99> in <#C1|shop>", channel="C1")
    until(agent, lambda: there.sent)
    there.write("<@UBOT> and why?", user="U8", channel="C1", thread_ts=ts)
    until(agent, lambda: len(there.sent) == 2)
    there.thread = [{"user": "U7", "ts": "900.1", "text": "It is broken"}, {"user": "U8", "ts": "901.1", "text": "Oh"},
                    {"user": "U7", "ts": "9999.1", "text": "later"}]  # fmt: skip
    there.write("<@UBOT> what do you think?", channel="C1", thread_ts="900.1")
    until(agent, lambda: len(there.sent) == 3)
    assert seen == [
        "Ani: hi @Budi S, @U99 in #shop",
        "Budi S: and why?",
        "[Said in this thread before:\nAni: It is broken\nBudi S: Oh]\nAni: what do you think?",
    ]
    assert [s["thread_ts"] for s in there.sent] == [ts, ts, "900.1"]
    agent.handover(["budi"])
    assert {c["person"] for c in desk.listed({"helper": agent})} == {"slack-group-C1"}


def test_it_follows_a_thread(there):
    agent = app(there)
    other = {"type": "message", "channel_type": "channel"}
    there.write("before", channel="C1", thread_ts="900.1", **other)  # nobody has mentioned it here
    ts = there.write("<@UBOT> one", channel="C1")
    until(agent, lambda: there.sent and not there.waiting)
    there.write("two", user="U8", channel="C1", thread_ts=ts, **other)
    there.write("<@U8> what do you think?", channel="C1", thread_ts=ts, **other)  # not for the app
    there.write("in the channel", channel="C1", **other)
    both = there.write("<@UBOT> three", channel="C1", thread_ts=ts)
    with there.lock:  # Slack sends this one in both forms
        first = next(w for w in there.waiting.values() if w["envelope"]["payload"]["event"]["ts"] == both)
        event = first["envelope"]["payload"]["event"] | other
        there.waiting["x"] = {
            "again": 0,
            "envelope": {"type": "events_api", "envelope_id": "x", "payload": {"event": event}},
        }
    until(agent, lambda: len(there.sent) == 3 and not there.waiting)
    until(agent, lambda: True)
    assert there.texts("C1") == ["1: Ani: one", "2: Budi S: two", "3: Ani: three"]
    agent.slack(api=there.url, follow=False)
    there.write("four", channel="C1", thread_ts=ts, **other)
    there.write("<@UBOT> five", channel="C1", thread_ts=ts)
    until(agent, lambda: len(there.sent) == 4 and not there.waiting)
    assert there.texts("C1")[-1] == "4: Ani: five"


def test_files(there):
    @tool(effect="read")
    def draw() -> File:
        """Draw."""
        return File(PNG, "a.png")

    seen = []

    def look(request):
        seen.append(request.messages[-1])
        return call("draw")

    agent = app(there, _agent=helper(look, "Here", tools=[draw]))
    there.files = {"p": PNG}
    file = {"name": "p.png", "url_private_download": f"{there.url}/f/p", "size": 9}
    there.write("What is it?", subtype="file_share", files=[file])
    there.write("", subtype="file_share", files=[file | {"url_private_download": "https://evil.example/f/p"}])
    until(agent, lambda: len(there.sent) == 3)
    assert (seen[0]["text"], seen[0]["files"][0]["type"]) == ("What is it?", "image/png")
    assert (there.uploads["F0"]["data"], there.uploads["F0"]["filename"]) == (PNG, "a.png")
    assert (there.sent[1]["channel_id"], json.loads(there.sent[1]["files"])[0]["id"]) == ("D7", "F0")
    assert "cannot be read" in there.texts()[-1]


def test_who_may_use_it(there):
    agent = app(there, only=["@ani", "C1"])
    for user, channel in (("U7", "D7"), ("U8", "D8"), ("U8", "C1"), ("U8", "C2")):
        there.write("a", user=user, channel=channel)
    until(agent, lambda: len(there.sent) == 3 and not there.waiting)
    assert there.texts() == ["1: a"]
    assert there.texts("D8") == ["Bot ini tidak untuk umum. Nomor Anda U8."]
    assert there.texts("C1") == ["1: Budi S: a"]


def test_slack_refuses(there):
    agent = app(there)
    there.wrong = [(429, {})] + [{"ok": False, "error": e} for e in ("internal_error", "invalid_blocks")]
    there.write("**a** <b>".replace("<", "&lt;").replace(">", "&gt;"))
    with pytest.MonkeyPatch.context() as m:
        m.setattr(channels.Post, "set", _soon(channels.Post.set))
        until(agent, lambda: there.sent)
    assert there.texts() == ["1: **a** &lt;b&gt;"]
    there.wrong = [{"ok": False, "error": "channel_not_found"}]
    there.write("b")
    with pytest.warns(UserWarning, match="channel_not_found"):
        until(agent, lambda: not there.wrong)
    there.write("c")
    until(agent, lambda: len(there.sent) == 2)
    assert there.texts()[-1] == "3: c"


def _soon(before):
    return lambda self, table, id, wait: before(self, table, id, 0 if wait < 20 else wait)


def test_a_connection_is_renewed(there):
    there.close_after = 2
    agent = app(there)
    for n in range(5):
        there.write(f"m{n}")
    until(agent, lambda: len(there.sent) == 5)
    assert there.texts() == [f"{n + 1}: m{n}" for n in range(5)]
    assert there.connections > 1


def test_a_person_takes_over_and_sends_a_file(there):
    agent = app(there, call("ask_a_person", reason="help"), "One moment", count)
    agent.handover(["budi"])
    there.write("a person please")
    until(agent, lambda: there.sent)
    (one,) = desk.listed({"helper": agent})
    for _ in range(2):
        desk.say(one["id"], "budi", "Here", "k", [File(PNG, "map.png")])
    until(agent, lambda: len(there.sent) == 3)
    assert there.texts() == ["One moment", "Here"]
    assert there.uploads["F0"]["data"] == PNG
    until(agent, lambda: True)
    assert len(there.sent) == 3


def test_the_settings(there, monkeypatch, capsys, tmp_path):
    with pytest.raises(SurefootError, match="is a secret"):
        helper().slack(BOT)
    address = make_app("my-shop", "Answers questions")
    made = json.loads(parse_qs(urlsplit(address).query)["manifest_json"][0])
    assert (made["display_information"]["name"], made["settings"]["socket_mode_enabled"]) == ("My Shop", True)
    file = tmp_path / "a.py"
    file.write_text("from surefoot import Agent\nfrom surefoot.testing import Scripted\n"
                    "shop = Agent(model=Scripted('a'), name='shop')\n"
                    f"shop.slack(api={there.url!r})\n")  # fmt: skip
    cli.main(["slack", str(file)])
    assert "@shop in the workspace Toko" in capsys.readouterr().out
    monkeypatch.setenv("SLACK_APP_TOKEN", "xapp-other")
    assert cli.main(["slack", str(file)]) == 1
    assert "SLACK_APP_TOKEN" in capsys.readouterr().err
    monkeypatch.delenv("SLACK_APP_TOKEN")
    with pytest.raises(SystemExit):
        cli.main(["slack", str(file)])
    assert "https://api.slack.com/apps?new_app=1" in capsys.readouterr().out
    with pytest.raises(SurefootError, match="SLACK_APP_TOKEN is not set"):
        Worker([app(there)])


def test_an_agent_in_telegram_and_in_slack(there):
    agent = app(there)
    agent.telegram("BOT")
    agent.slack(api=there.url)
    assert [b.name for b in agent.bots] == ["telegram helper", "slack helper"]
