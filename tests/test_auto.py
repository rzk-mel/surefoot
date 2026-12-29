import pytest

from surefoot import Agent, Auto, SurefootError, tool
from surefoot.errors import ModelError
from surefoot.testing import Scripted, call


def named(name, *answers):
    model = Scripted(*answers)
    model.name = name
    return model


@tool(effect="read")
def stock(product: str) -> int:
    """Items left."""
    return 12


def test_easy_questions_stay_with_the_cheap_model():
    easy, hard = named("easy", call("stock", product="tea"), "12"), named("hard")
    result = Agent(model=Auto(easy, hard), tools=[stock]).run("How much tea?")
    assert result.text == "12"
    assert hard.requests == []
    assert [t.name for t in easy.requests[0].tools] == ["stock", "use_stronger_model"]


def test_the_cheap_model_hands_over():
    easy = named("easy", call("use_stronger_model", reason="long proof"))
    hard = named("hard", call("stock", product="tea"), "Done.")
    stream = Agent(model=Auto(easy, hard), tools=[stock]).stream("Prove it")
    switched = [(e.text, e.name) for e in stream if e.type == "switch"]
    result = stream.result()
    assert result.text == "Done."
    assert switched == [("long proof", "hard")]
    assert "long proof -> hard" in result.trace()
    first = hard.requests[0]
    assert first.messages[-1]["text"].startswith("You are the stronger model")
    assert [t.name for t in first.tools] == ["stock"]
    assert [m["by"] for m in result.messages if m["role"] == "assistant"] == ["easy", "hard", "hard"]


def test_mistakes_bring_the_strong_model():
    result = Agent(model=Auto(named("easy", "five"), named("hard", {"value": 5})), output=int).run("?")
    assert result.output == 5
    wrong = call("stock", item="tea")
    easy, hard = named("easy", wrong, wrong), named("hard", "ok")
    assert Agent(model=Auto(easy, hard), tools=[stock]).run("?").text == "ok"


def test_spares():
    easy, hard = named("easy", ModelError("gone")), named("hard", "ok")
    assert Agent(model=Auto(easy, hard)).run("?").text == "ok"
    # If the strong one is not there, the cheap one goes on, and is not asked to hand over again.
    easy = named("easy", call("use_stronger_model", reason="x"), "I tried.")
    result = Agent(model=Auto(easy, named("hard", ModelError("gone")))).run("?")
    assert result.text == "I tried."
    assert easy.requests[1].tools == []


def test_deciding_before_the_first_word():
    easy, hard = named("easy", "e"), named("hard", "h")
    agent = Agent(model=Auto(easy, hard, choose=lambda text: "hard" if len(text) > 5 else "easy"))
    assert agent.run("long question").text == "h"
    assert agent.run("short").text == "e"
    asked = named("easy", {"hard": True}, {"hard": False}, "e", "no json", "e")
    agent = Agent(model=Auto(asked, named("hard", "h"), choose="ask"))
    assert [agent.run("?").text for _ in range(3)] == ["h", "e", "e"]
    with pytest.raises(SurefootError, match='must return "easy" or "hard"'):
        Agent(model=Auto(named("a", "x"), named("b", "x"), choose=lambda text: 5)).run("?")


def test_making_one():
    for make, why in (
        (lambda: Auto([], "gpt-x"), "an easy and a hard"),
        (lambda: Auto("gpt-a", "gpt-b", choose="x"), "choose"),
    ):
        with pytest.raises(SurefootError, match=why):
            make()
    agent = Agent(model=Auto("gemini-3.5-flash-lite", ["gemini-3.8-flash", "gpt-x"]))
    assert [m.name for m in agent.copy(name="b").models] == [m.name for m in agent.models]
    assert agent.copy(name="b").auto is agent.auto
    assert repr(agent.auto) == "Auto(gemini/gemini-3.5-flash-lite, gemini/gemini-3.8-flash)"
