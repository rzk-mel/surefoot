import asyncio
import threading
import time
from concurrent.futures import ThreadPoolExecutor

import pytest

from surefoot import Agent, Flow, Limits, SurefootError, audit, switch, tool, used
from surefoot import limits as module
from surefoot.cli import main
from surefoot.errors import LimitReached
from surefoot.switch import Stopped
from surefoot.testing import Scripted, call


@tool(effect="read")
def spend(dollars: float) -> str:
    """Use something that costs money."""
    used("service", 1, "call", price=dollars)
    return "ok"


def spender(*amounts, **more):
    answers = [a for d in amounts for a in (call("spend", dollars=d), "done")]
    return Agent(model=Scripted(*answers), tools=[spend], name="a", **more)


def test_runs_of_each_user():
    agent = Agent(model=Scripted(*["ok"] * 9), limits=Limits(runs_per_minute=2))
    for user in ("budi", "sari"):
        agent.run("x", user=user)
        agent.run("x", user=user)
        with pytest.raises(LimitReached, match=f"{user} may start 2 runs per minute. Try again in"):
            agent.run("x", user=user)


def test_places_come_back(monkeypatch):
    agent = Agent(model=Scripted(*["ok"] * 9), limits=Limits(runs_per_hour=1))
    agent.run("x", user="budi")
    now = time.time()
    monkeypatch.setattr(module.time, "time", lambda: now + 3000)
    with pytest.raises(LimitReached, match=r"1[01] minutes"):
        agent.run("x", user="budi")
    monkeypatch.setattr(module.time, "time", lambda: now + 3700)
    agent.run("x", user="budi")


def test_costs_of_each_user():
    agent = spender(0.6, 0.6, 0.1, limits=Limits(cost_per_day=1))
    agent.run("x", user="budi")
    with pytest.raises(LimitReached, match=r"budi has used \$1.20 of \$1.00"):
        agent.run("x", user="budi")  # in the middle, after the tool
    with pytest.raises(LimitReached):
        agent.run("x", user="budi")  # before it begins
    assert len(agent.models[0].requests) == 3
    assert agent.limits.usage("budi", "a")["cost_day"] == pytest.approx(1.2)


def test_the_total_says_nothing_about_others():
    agent = spender(2, 1, limits=Limits(total_per_month=1))
    with pytest.raises(LimitReached):
        agent.run("x")
    with pytest.raises(LimitReached) as error:
        agent.run("x")
    assert "$" not in str(error.value)


def test_a_last_answer_is_delivered_and_counted():
    agent = Agent(model=Scripted("x"), limits=Limits(cost_per_day=1), name="a")
    result = agent.run("x", user=1)
    assert result.text == "x"
    assert agent.limits.usage(1, "a")["runs_day"] == 1


def test_agents_inside_count_for_the_outer_one():
    inner = spender(0.7, 0.7).copy(name="inner", description="x", limits=None)
    limits = Limits(cost_per_day=1)
    model = Scripted(call("inner", task="x"), call("inner", task="x"), "never")
    with pytest.raises(LimitReached):
        Agent(model=model, tools=[inner], limits=limits, name="outer").run("x", user="budi")
    assert limits.usage("budi", "outer")["cost_day"] == pytest.approx(1.4)


def test_shared_limits_are_not_counted_twice():
    limits = Limits(cost_per_day=5, name="team")
    inner = spender(0.7).copy(name="inner", description="x", limits=limits)
    Agent(model=Scripted(call("inner", task="x"), "ok"), tools=[inner], limits=limits).run("x", user="budi")
    assert limits.usage("budi") == {"runs_day": 1, "cost_day": pytest.approx(0.7), "runs_month": 1,
                                    "cost_month": pytest.approx(0.7)}  # fmt: skip


def test_only_as_many_runs_as_there_are_places():
    agent = Agent(model=Scripted(*["ok"] * 40), limits=Limits(runs_per_day=5))

    def one(_):
        try:
            return agent.run("x", user="budi").text
        except LimitReached:
            return ""

    with ThreadPoolExecutor(20) as pool:
        assert sorted(pool.map(one, range(40)))[-6:] == ["", *["ok"] * 5]


# -- money is set aside before a step --------------------------------------


class Paid(Scripted):
    """One dollar for a thousand tokens of the answer, and nothing to read."""

    name = "paid"


@pytest.fixture
def paid(project):
    from surefoot.settings import settings

    (project / "surefoot.toml").write_text("[prices.paid]\ninput = 0\noutput = 1000\n")
    settings.cache_clear()
    return lambda *answers, **more: Agent(model=Paid(*answers, **more), name="p")


def test_an_answer_can_only_be_as_long_as_there_is_money(paid):
    agent = paid("ok", "ok").copy(limits=Limits(cost_per_day=1))
    agent.run("x", user="ani")
    assert agent.models[0].requests[0].most == 1000
    agent = paid("ok").copy(max_cost=0.5)
    agent.run("x")
    assert agent.models[0].requests[0].most == 500
    agent = paid("ok").copy(limits=Limits(cost_per_day=1000))
    agent.run("x", user="ani")
    assert agent.models[0].requests[0].most == 32_000
    agent = paid("ok")
    agent.run("x")
    assert agent.models[0].requests[0].most == 0  # nobody has set a limit


def test_a_step_that_could_be_too_expensive_is_not_made(paid):
    agent = paid("never").copy(limits=Limits(cost_per_day=0.1))
    with pytest.raises(LimitReached, match=r"could cost more than what is left\. ani has used"):
        agent.run("x", user="ani")
    with pytest.raises(LimitReached, match="left of max_cost"):
        paid("never").copy(max_cost=0.1).run("x")
    assert agent.models[0].requests == []


def test_an_answer_that_was_cut_is_not_given_out(paid):
    from surefoot.models import Reply, Usage

    agent = paid().copy(limits=Limits(cost_per_day=1))

    async def stream(request):
        yield Reply("half an ans", [], Usage(5, request.most), None, True)

    agent.models[0].stream = stream
    with pytest.raises(LimitReached, match="cut off"):
        agent.run("x", user="ani")
    assert agent.limits.usage("ani", "p")["cost_day"] == pytest.approx(1)


def test_runs_at_the_same_time_cannot_spend_more_together(paid):
    from surefoot.models import Reply, Usage

    agent = paid().copy(limits=Limits(total_per_day=10))
    spent = []

    async def stream(request):
        await asyncio.sleep(0.05)
        count = min(request.most, 900)
        spent.append(count / 1000)
        yield Reply("ok", [], Usage(5, count))

    agent.models[0].stream = stream

    def one(_):
        try:
            return agent.run("x").text
        except LimitReached:
            return ""

    with ThreadPoolExecutor(12) as pool:
        answers = list(pool.map(one, range(30)))
    assert 10 <= answers.count("ok") <= 12
    assert sum(spent) <= 10


def test_money_comes_back_after_a_failure_or_a_kill(paid, monkeypatch):
    from surefoot.errors import ModelError

    limits = Limits(cost_per_day=1)
    failing = paid(ModelError("no"), "ok").copy(limits=limits)
    with pytest.raises(ModelError):
        failing.run("x", user="ani")
    assert limits.hold("a", "ani", "p", 1, 0.2)[0] == 1  # and then this program is killed
    monkeypatch.setattr("surefoot.engine.WAIT_FOR_MONEY", 0.2)
    with pytest.raises(LimitReached):
        failing.run("x", user="ani")
    now = time.time()
    monkeypatch.setattr(module.time, "time", lambda: now + 1000)
    assert failing.run("x", user="ani").text == "ok"


def test_agents_inside_set_money_aside_too(paid):
    inner = paid("ok").copy(name="inner", description="x")
    limits = Limits(cost_per_day=2)
    Agent(model=Scripted(call("inner", task="x"), "ok"), tools=[inner], limits=limits, name="o").run("x", user="ani")
    assert inner.models[0].requests[0].most == 2000


def test_a_tool_says_what_it_costs_at_most():
    ran = []

    @tool(effect="read", max_cost=0.6)
    def expensive() -> str:
        """Use something expensive."""
        ran.append(1)
        used("service", 1, "call", price=0.5)
        return "ok"

    limits = Limits(cost_per_day=1)
    model = Scripted(call("expensive"), call("expensive"), "never")
    with pytest.raises(LimitReached, match=r"could cost more than what is left\. ani has used"):
        Agent(model=model, tools=[expensive], limits=limits, name="t").run("x", user="ani")
    assert (len(ran), limits.usage("ani", "t")["cost_day"]) == (1, 0.5)
    with pytest.raises(LimitReached, match="left of max_cost"):
        Agent(model=Scripted(call("expensive"), "never"), tools=[expensive], max_cost=0.55).run("x")
    assert len(ran) == 1
    # Several at once share what there is.
    both = Scripted([call("expensive"), call("expensive")], "ok")
    with pytest.raises(LimitReached):
        Agent(model=both, tools=[expensive], max_cost=1).run("x")
    assert len(ran) == 2

    # One of them ends the run while the other is still at work. It is counted all the same.
    @tool(effect="read", max_cost=0.6)
    def slow() -> str:
        """Use something slow."""
        time.sleep(0.3)
        used("service", 1, "call", price=0.5)
        return "ok"

    limits = Limits(cost_per_day=1)
    both = Scripted([call("slow"), call("slow")], "ok")
    with pytest.raises(LimitReached):
        Agent(model=both, tools=[slow], max_cost=1, limits=limits, name="s").run("x", user="ani")
    assert limits.usage("ani", "s")["cost_day"] == 0.5
    with pytest.raises(SurefootError, match="max_cost"):
        tool(max_cost=-1)(lambda: 1)


def test_questions_beside_the_conversation_set_money_aside(paid):
    from surefoot import Rules

    judge = Paid(*[{"what_the_text_does": "x", "breaks_a_rule": False}] * 2)
    agent = Agent(model=Scripted("ok", "ok"), guards=[Rules("x", model=judge)], limits=Limits(cost_per_day=2), name="g")
    agent.run("x", user="ani")
    assert judge.requests[0].most == 2000
    with pytest.raises(LimitReached):
        agent.copy(limits=Limits(cost_per_day=0.1, name="other")).run("x", user="ani")
    assert len(judge.requests) == 1


def test_known_prices_are_set_aside_for_pictures_and_embeddings():
    from surefoot.images import find_image_model
    from surefoot.units import cost_of

    assert cost_of("nobody-knows", 1, "image") == 0
    for name in ("gemini-3.1-flash-image", "flux-2-pro"):
        assert 0 < find_image_model(name).highest("a cat", "", None) < 1


def test_every_provider_gets_the_limit():
    from surefoot.models import Request
    from surefoot.models.anthropic import Anthropic
    from surefoot.models.openai import OpenAI, OpenAICompatible

    hello = [{"role": "user", "text": "x"}]
    other = OpenAICompatible("m", "http://localhost:1/v1", key="")
    for model, name, normal in (
        (Anthropic("claude-x"), "max_tokens", 32_000),
        (OpenAI("gpt-x"), "max_output_tokens", None),
        (other, "max_tokens", None),
    ):
        assert model.body(Request("", hello)).get(name) == normal
        assert model.body(Request("", hello, most=500))[name] == 500
        assert model.body(Request("", hello, options={name: 100}, most=500))[name] == 100
        assert model.body(Request("", hello, options={name: 900}, most=500))[name] == 500
    body = other.body(Request("", hello, options={"max_completion_tokens": 900}, most=500))
    assert (body["max_completion_tokens"], "max_tokens" in body) == (500, False)


def test_old_rows_become_one_for_each_hour(monkeypatch):
    limits = Limits(runs_per_day=1000, total_per_month=100)
    now = 1_800_000_000.0
    for n in range(30):
        monkeypatch.setattr(module.time, "time", lambda n=n: now + n * 60)
        limits.begin(f"r{n}", "ani", "a")
        limits.spend(f"r{n}", "ani", 0.1, "a")
    monkeypatch.setattr(module.time, "time", lambda: now + 3 * 86_400)
    limits.begin("new", "ani", "a")
    assert limits.usage("ani", "a") == {"runs_day": 1, "cost_day": 0, "runs_month": 31, "cost_month": pytest.approx(3)}
    with limits._open("a") as db:
        assert db.execute("select count(*) from used").fetchone()[0] == 4  # an old and a new one, for ani and for all


def test_wrong_use():
    for wrong in ({}, {"cost_per_day": 0}, {"runs_per_day": True}):
        with pytest.raises(SurefootError):
            Limits(**wrong)
    with pytest.raises(SurefootError, match="user="):
        Agent(model=Scripted("x"), limits=Limits(runs_per_day=1)).run("x")
    with pytest.raises(SurefootError, match="must be Limits"):
        Agent(model=Scripted("x"), limits=5)
    with pytest.raises(SurefootError, match="Limits needs the price"):
        Agent(model="openrouter/nobody-knows-this", limits=Limits(cost_per_day=1))


def test_an_unknown_cost_ends_the_run():
    @tool(effect="read")
    def strange() -> str:
        """Use something without a price."""
        used("nobody-knows-this", 1, "call")
        return "ok"

    agent = Agent(model=Scripted(call("strange"), "x"), tools=[strange], limits=Limits(cost_per_day=1))
    with pytest.raises(LimitReached, match="every price"):
        agent.run("x", user="budi")


def test_usage_command(project, capsys):
    (project / "app.py").write_text(
        "from surefoot import Agent, Limits\nfrom surefoot.testing import Scripted\n"
        "a = Agent(model=Scripted('ok'), name='a', limits=Limits(runs_per_day=3))\n"
    )
    assert main(["run", "app.py", "x", "--user", "budi"]) == 0
    assert main(["usage", "--user", "budi"]) == 0
    assert "1 runs" in capsys.readouterr().out


# -- the emergency stop ----------------------------------------------------


def test_stop_and_start(capsys):
    agent = Agent(model=Scripted("ok"), name="a")
    assert main(["stop", "--reason", "it writes nonsense", "--by", "sari"]) == 0
    with pytest.raises(Stopped, match="stopped by sari: it writes nonsense"):
        agent.run("x")
    flow = Flow("f")
    flow.step("s", lambda input: input)
    with pytest.raises(Stopped):
        flow.run("x")
    assert main(["start", "--by", "sari"]) == 0
    assert agent.run("x").text == "ok"
    assert [e.what for e in audit.entries()] == ["resume", "stop"]
    main(["start"])
    assert "Nothing was stopped" in capsys.readouterr().out


def test_only_one_agent_or_tool():
    switch.stop(agent="a")
    with pytest.raises(Stopped):
        Agent(model=Scripted("ok"), name="a").run("x")
    assert Agent(model=Scripted("ok"), name="b").run("x").text == "ok"
    switch.resume()
    switch.stop(tool="spend", reason="broken")
    result = spender(1).run("x")
    assert "must not run now, because spend was stopped: broken" in result.messages[2]["text"]
    assert result.cost == 0


def test_a_run_that_waits_ends_soon(monkeypatch):
    monkeypatch.setattr("surefoot.engine.LOOK", 0.05)
    agent = Agent(model=Scripted(" ".join(["word"] * 1000), delay=0.05))
    threading.Timer(0.3, switch.stop).start()
    started = time.perf_counter()
    result = agent.run("x")
    assert result.stopped
    assert time.perf_counter() - started < 5
    assert "everything was stopped" in result.trace()


def test_an_empty_file_made_in_a_hurry_stops_everything(project):
    (project / ".surefoot").mkdir()
    (project / ".surefoot" / "STOP").touch()
    with pytest.raises(Stopped):
        Agent(model=Scripted("ok")).run("x")
    assert switch.resume() == 1


def test_stops_at_the_same_time_are_all_kept():
    with ThreadPoolExecutor(8) as pool:
        list(pool.map(lambda i: switch.stop(tool=f"t{i}"), range(20)))
    assert len(switch.rules()) == 20
