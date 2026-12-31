import json
import os
import subprocess
import sys
import time
from pathlib import Path

import pytest
from provider import MODELS, Provider, model_at, text_of

from surefoot import Agent, Flow, OpenAICompatible, SurefootError, batches, bulk, engine, tool
from surefoot.testing import Scripted

KINDS = list(MODELS)


@pytest.fixture(autouse=True)
def quick(monkeypatch, project):
    for key in ("ANTHROPIC", "OPENAI", "GEMINI", "MISTRAL"):
        monkeypatch.setenv(f"{key}_API_KEY", "k")
    monkeypatch.setattr(batches, "_LOOK", (0.02, 0.05))
    monkeypatch.setattr(batches, "_LOST", 0.1)
    monkeypatch.setattr(batches, "_CALM", 0.15)
    monkeypatch.setattr(engine, "BACKOFF", 0.01)

    async def soon(attempt, least=0):
        await batches.asyncio.sleep(0.02)

    monkeypatch.setattr(batches, "_wait", soon)


@tool(effect="read")
def look(what: str) -> str:
    """Look something up."""
    return f"found {what}"


def with_tool(body):
    who, text = text_of(body)
    return f"<{text}>" if who == "tool" else {"name": "look", "args": {"what": text}}


@pytest.mark.parametrize("kind", KINDS)
def test_all_questions_go_together_for_half_the_price(kind):
    there = Provider(with_tool)
    agent = Agent(model=model_at(there, kind), tools=[look])
    inputs = [f"q{n} \u2028 é" for n in range(30)]
    result = agent.bulk(inputs, batch=True, save="out.jsonl")
    assert result.outputs == [f"<found {i}>" for i in inputs], result.failed[:1]
    assert [len(b["lines"]) for b in there.batches.values()] == [30, 30]  # the questions, and then the results
    price = {"claude": 2 * (1 + 0.5), "gpt": 2 * (0.005 + 0.025), "gemini": 2 * (0.125 + 0.075)}.get(kind)
    assert result.items[0].cost == (None if price is None else pytest.approx(price))
    assert there.deleted  # nothing of it stays there
    # A second time, everything is in the file.
    assert all(i.reused for i in agent.bulk(inputs, batch=True, save="out.jsonl"))
    assert len(there.asked) == 60
    # And without the file, it is new.
    Path("out.jsonl").unlink()
    agent.bulk(inputs[:1], batch=True, save="out.jsonl")
    assert len(there.asked) == 62


@pytest.mark.parametrize("kind", KINDS)
def test_errors_belong_to_their_question(kind):
    there = Provider()
    there.problems = {"a": ["expired"], "b": ["no such thing"], "c": ["expired", "expired"]}
    result = Agent(model=model_at(there, kind)).bulk(["a", "b", "c", "d"], batch=True, save="out.jsonl")
    assert result.outputs == ["<a>", None, "<c>", "<d>"]
    assert "no such thing" in result.items[1].error
    assert sorted(there.asked) == ["a", "a", "b", "c", "c", "c", "d"]


@pytest.mark.parametrize("kind", KINDS)
def test_a_lost_answer_does_not_begin_it_twice(kind):
    there = Provider()
    there.lose = 1
    result = Agent(model=model_at(there, kind)).bulk(["a", "b"], batch=True, save="out.jsonl")
    assert result.outputs == ["<a>", "<b>"], result.failed
    assert sorted(there.asked) == ["a", "b"]


def test_a_key_without_billing():
    there = Provider()
    there.no_billing = True
    result = Agent(model=model_at(there, "gemini")).bulk(["a"], batch=True, save="out.jsonl")
    assert "keys without billing" in result.items[0].error


def test_no_room_and_wrong_batches():
    there = Provider()
    there.refuse["next"] = lambda lines: "token_limit_exceeded" if len(lines) > 2 else ""
    agent = Agent(model=model_at(there, "gpt"))
    assert agent.bulk(["a", "b", "c", "d"], batch=True, save="out.jsonl").outputs == ["<a>", "<b>", "<c>", "<d>"]
    assert sorted(there.asked) == ["a", "b", "c", "d"]
    there.refuse["next"] = lambda lines: "invalid_file"
    result = agent.bulk(["x", "y"], batch=True, save="other.jsonl")
    assert all("about invalid_file" in i.error for i in result)
    assert agent.bulk(["x", "y"], batch=True, save="other.jsonl").outputs == ["<x>", "<y>"]


def test_many_batches_if_there_is_too_much_for_one(monkeypatch):
    there = Provider()
    model = model_at(there, "claude")
    place = model.batches()
    place.most = 4
    model.batches = lambda: place
    assert len(Agent(model=model).bulk(list("abcdefghij"), batch=True, save="out.jsonl").outputs) == 10
    assert sorted(len(b["lines"]) for b in there.batches.values()) == [2, 4, 4]
    place.most, place.size = 100, 5000
    Agent(model=model).bulk([c * 1500 for c in "abcdef"], batch=True, save="more.jsonl")
    assert sorted(len(b["lines"]) for b in there.batches.values()) == [2, 2, 2, 2, 4, 4]


def test_a_budget_begins_with_a_few(monkeypatch):
    monkeypatch.setattr(bulk, "_FIRST", 3, raising=False)
    monkeypatch.setattr(sys.modules["surefoot.bulk"], "_FIRST", 3)
    there = Provider()
    agent = Agent(model=model_at(there, "claude"))  # each one costs 1.50
    result = agent.bulk([f"q{n}" for n in range(20)], batch=True, save="out.jsonl", max_cost=12)
    done = sum(i.ok for i in result)
    assert (done, result.cost <= 12) == (len(there.asked), True)
    assert 6 <= done <= 8
    assert "max_cost" in result.failed[-1].error


def test_json_in_another_way_if_the_server_wants_it():
    there = Provider(lambda body: '{"value": 3}')
    there.problems = {"a": ["no response_format here"], "b": ["no json_schema here"]}
    model = OpenAICompatible("m", there.base("gpt"), batches=True)
    assert Agent(model=model, output=int).bulk(["a", "b"], batch=True, save="out.jsonl").outputs == [3, 3]
    assert model._form == "object"


def test_flows_tools_that_ask_and_other_models():
    there = Provider(with_tool)
    helper = Agent(model=model_at(there, "gpt"), tools=[look], name="helper")

    @tool(effect="read")
    def ask_helper(question: str) -> str:
        """Ask."""
        return helper.run(question).text

    flow = Flow(name="f")
    flow.step("one", helper)
    flow.step("two", Agent(model=[model_at(there, "claude")], name="second"), after="one", prompt="{one}")
    result = flow.bulk(["a", "b"], batch=True, save="out.jsonl")
    assert all(i.ok for i in result), result.failed

    def outer(body):
        who, text = text_of(body)
        if who == "tool":
            return text
        return {"name": "ask_helper", "args": {"question": text}}

    boss = Agent(model=model_at(Provider(outer), "claude"), tools=[ask_helper])
    assert boss.bulk(["a", "b"], batch=True, save="boss.jsonl").outputs == ["<found a>", "<found b>"]


def test_what_cannot_work_is_said_at_once():
    with pytest.raises(SurefootError, match="has no batches"):
        Agent(model=Scripted("a")).bulk(["a"], batch=True, save="out.jsonl")
    with pytest.raises(SurefootError, match="save="):
        Agent(model=MODELS["claude"]).bulk(["a"], batch=True)


def start(there, kind, count, when="", durable=False):
    env = {**os.environ, "DURABLE": str(int(durable)), "NO_PROXY": "127.0.0.1"}
    call = [sys.executable, str(Path(__file__).with_name("batching.py")), kind, there.url, str(count), when]
    return subprocess.Popen(call, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)


WHEN = ["_write", "_write+", "_begun", "_begun+", "_drop_mine"]


@pytest.mark.parametrize("durable", [False, True])
@pytest.mark.parametrize("kind", KINDS)
def test_a_program_that_dies_pays_nothing_twice(kind, durable):
    there = Provider(with_tool)
    for when in [*WHEN, ""]:
        program = start(there, kind, 5, when, durable)
        said = program.communicate(timeout=100)[0]
        assert program.returncode == (9 if when else 0), (when, said)
    found = [f"found q{n}" for n in range(5)]
    assert sorted(there.asked) == sorted([*found, *(f"q{n}" for n in range(5))])


def test_a_program_that_is_killed_while_it_waits():
    there = Provider(with_tool, slow=2.5)
    for _ in range(3):
        program = start(there, "claude", 40)
        time.sleep(2)
        program.kill()
        program.communicate()
    program = start(there, "claude", 40)
    said = program.communicate(timeout=100)[0]
    assert program.returncode == 0, said
    assert len(there.asked) == 80
    assert len(Path("out.jsonl").read_text("utf-8").splitlines()) == 40
    assert all(json.loads(line)["output"] for line in Path("out.jsonl").read_text("utf-8").splitlines())
