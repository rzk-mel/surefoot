import asyncio
import json

import pytest

from surefoot import Agent, Flow, SurefootError, bulk, engine, tool
from surefoot.errors import NeedsApproval
from surefoot.testing import Scripted, call


def echo(request):
    text = request.messages[-1]["text"]
    if "bad" in text:
        raise ValueError(text)
    return f"<{text}>"


def many(n=100, delay=0.0):
    return Agent(model=Scripted(*[echo] * n, delay=delay))


def test_order_is_kept_and_failures_stay_alone():
    result = many().bulk(["a", "bad", "c"])
    assert result.outputs == ["<a>", None, "<c>"]
    assert [i.input for i in result.failed] == ["bad"]
    assert "ValueError: bad" in result.failed[0].error
    assert (len(result), result.cost, repr(result)) == (3, 0.0, "BulkResult(2 done, 1 failed)")


def test_it_runs_in_parallel():
    together = asyncio.Barrier(40)  # nobody goes on before all are there

    @tool(effect="read")
    async def wait() -> str:
        """Wait for the others."""
        async with asyncio.timeout(20):
            await together.wait()
        return "ok"

    def answer(request):
        return request.messages[-1]["text"] if request.messages[-1]["role"] == "tool" else call("wait")

    agent = Agent(model=Scripted(*[answer] * 80), tools=[wait])
    assert agent.bulk([str(i) for i in range(40)], parallel=40).outputs == ["ok"] * 40


def test_files_prompts_and_continuing(project):
    (project / "in.csv").write_text("name,city\nAna,Solo\nbad,X\n", "utf-8")
    first = many()
    result = first.bulk("in.csv", prompt="{name} in {city}", save="out.jsonl")
    assert [i.ok for i in result] == [True, False]
    with (project / "out.jsonl").open("a") as f:
        f.write('{"key": "cut off')
    second = many()
    again = second.bulk("in.csv", prompt="{name} in {city}", save="out.jsonl")
    assert again.outputs[0] == "<Ana in Solo>"
    assert again.items[0].reused
    assert len(second.models[0].requests) == 1  # only the failed one
    (project / "in.jsonl").write_text('"x"\n\n"y"\n')
    assert many().bulk(project / "in.jsonl").outputs == ["<x>", "<y>"]


def test_a_budget_for_everything(monkeypatch):
    monkeypatch.setattr(engine, "bill", lambda *_, **__: (0.5, 0))
    result = many().bulk(["a", "b", "c", "d"], parallel=1, max_cost=1)
    assert [i.ok for i in result] == [True, True, False, False]
    assert "max_cost" in result.failed[0].error
    monkeypatch.setattr(engine, "bill", lambda *_, **__: (None, None))
    with pytest.raises(SurefootError, match="known price"):
        many().bulk(["a"], max_cost=1)
    assert many().bulk(["a"]).cost is None


def test_flows_and_progress(capsys):
    flow = Flow().step("double", lambda input: input * 2)
    assert flow.bulk([1, 2], progress=True).outputs == [2, 4]
    assert "2/2" in capsys.readouterr().err


def test_mistakes_are_found_before_spending_money():
    @tool
    def change() -> None:
        """Change."""

    agent = Agent(model=Scripted(), tools=[change])
    for work in (agent, Flow().step("a", agent)):
        with pytest.raises(NeedsApproval, match="bulk cannot ask"):
            work.bulk(["a"])
    for work, message in (
        (lambda: many().bulk("x.pdf"), "csv or .jsonl"),
        (lambda: many().bulk([{"a": 1}], prompt="{b}"), "a row has: a"),
        (lambda: many().bulk(["a"], parallel=0), "at least 1"),
    ):
        with pytest.raises(SurefootError, match=message):
            work()
    assert bulk.bulk(many(), []).outputs == []


def test_saved_lines_are_readable(project):
    many().bulk(["a"], save="o.jsonl")
    line = json.loads((project / "o.jsonl").read_text())
    assert (line["input"], line["output"], line["error"]) == ("a", "<a>", "")
