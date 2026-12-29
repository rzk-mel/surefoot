import datetime as dt

import pytest

from surefoot import Agent, Flow, SurefootError, record, tool, used
from surefoot.cli import main
from surefoot.errors import LimitReached
from surefoot.testing import Scripted, call
from surefoot.unit_prices import UNIT_CHANGES, UNIT_PRICES, list_prices

PRICES = "[prices.voice]\nminute = 0.6\n[prices.art]\nimages = 0.03\n[prices.search]\nsearch = 0.01\n[prices.tavily]\nsearch = 0.02\n"


def spend(*args, **options):
    @tool(effect="read")
    def work() -> str:
        """Work."""
        used(*args, **options)
        return "ok"

    return work


def run(*tools, **options):
    calls = [call(t.name) for t in tools]
    return Agent(model=Scripted(*calls, "done"), tools=list(tools), **options).run("?")


@pytest.mark.parametrize(
    ("args", "units", "cost"),
    [
        (("voice", 90, "second"), {"second": 90}, 0.9),
        (("voice", 1.5, "Minutes"), {"second": 90}, 0.9),
        (("voice", 0.5, "hour"), {"second": 1800}, 18),
        (("art", 2, "image"), {"image": 2}, 0.06),
        (("search", 3, "searches"), {"search": 3}, 0.03),
        (("tts", 1000, "character", 15 / 1e6), {"character": 1000}, 0.015),
        (("voice", 2, "minute", 1), {"second": 120}, 2),  # the price here wins, and is for the unit given
        (("local", 5, "image", 0), {"image": 5}, 0),
        (("gpt-transcribe", 90, "seconds"), {"second": 90}, 0.00675),  # list prices
        (("eleven_v3", 500, "characters"), {"character": 500}, 0.04),
        (("gemini-3-pro-image", 2, "4K images"), {"4k image": 2}, 0.48),
        (("flux-2-pro", 1, "megapixel"), {"megapixel": 1}, 0.03),
        (("flux-2-pro", 2.1, "megapixels"), {"megapixel": 2.1}, 0.06),
        (("flux-2-pro", 0, "megapixel"), {"megapixel": 0}, 0),
        (("tavily", 1, "search"), {"search": 1}, 0.02),  # the project has its own price
        (("tavily", 1, "advanced search"), {"advanced search": 1}, 0.016),
        (("art", 2, "megapixel"), {"megapixel": 2}, None),
        (("nobody", 1, "image"), {"image": 1}, None),
    ],
)
def test_units_have_prices(project, args, units, cost):
    (project / "surefoot.toml").write_text(PRICES)
    result = run(spend(*args))
    assert result.usage.units == units
    assert result.cost == (None if cost is None else pytest.approx(cost))
    assert f"used {args[0]}" in result.trace()


def test_list_prices_change_and_are_shown(capsys):
    flash = "gemini-3.8-flash-tts"
    assert list_prices(flash, dt.date(2026, 12, 31))["second"] * 10 == pytest.approx(0.00225)
    assert list_prices(flash, dt.date(2027, 1, 1))["second"] * 10 == pytest.approx(0.0045)
    for prices in (*UNIT_PRICES.values(), *(new for _, new in UNIT_CHANGES.values())):
        for unit, rate in prices.items():
            assert unit == unit.lower()
            assert all(0 < r < 1 for r in (rate if isinstance(rate, tuple) else (rate,)))
    assert "it has prices for: 1k image, 2k image, 4k image" in run(spend("gemini-3-pro-image", 1, "image")).trace()
    assert main(["prices", "flux-2-pro"]) == 0
    assert "$0.03 per megapixel, $0.015 for each more" in capsys.readouterr().out
    assert main(["prices"]) == 0
    out = capsys.readouterr().out
    assert "claude-sonnet-5-6" in out
    assert "$80 per million characters" in out


def test_many_threads_flows_and_inner_agents_add_up():
    @tool(effect="read")
    def paint() -> str:
        """Paint."""
        for _ in range(200):
            used("art", 1, "image", 0.01)
        return "ok"

    inner = Agent(model=Scripted([call("paint")] * 8, "painted"), tools=[paint], name="painter", description="Paints.")
    outer = Agent(model=Scripted(call("painter", task="go"), "done"), tools=[inner], approve="auto")

    def listen(input):
        used("voice", 3, "second", 0.5)
        return input

    result = Flow("both").step("listen", listen).step("paint", outer, after="listen").run("x")
    assert result.usage.units == {"second": 3, "image": 1600}
    assert result.cost == pytest.approx(17.5)


def test_a_budget_counts_units_and_needs_their_price():
    with pytest.raises(LimitReached, match=r"\$3\.0000"):
        run(spend("art", 3, "image", 1), max_cost=2)
    with pytest.raises(LimitReached, match="without one"):
        run(spend("art", 3, "image"), max_cost=2)


def test_units_are_recorded(project, monkeypatch, capsys):
    result = run(spend("art", 2, "image", 0.5))
    record.flush()
    kept = record.get_run(result.id)
    assert kept["units"] == {"image": 2}
    use = next(e for e in kept["events"] if e["kind"] == "use")
    assert (use["name"], use["data"]) == ("art", {"unit": "image", "quantity": 2, "cost": 1})
    assert main(["show", result.id]) == 0
    assert "2 x image, $1.0000" in capsys.readouterr().out
    assert run().usage.units == {}
    assert record.list_runs()[0]["units"] == {}


def test_outside_of_a_run_and_mistakes():
    used("art", 1, "image")  # the function still works on its own
    for args in (("a", -1, "image"), ("a", float("nan"), "image"), ("a", 1, " "), ("a", 1, "image", -1)):
        with pytest.raises(SurefootError):
            used(*args)
