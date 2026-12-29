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
