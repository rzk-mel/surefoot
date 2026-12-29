import json

import pytest

from surefoot import Agent, Knowledge, NoSources, SurefootError, record, tool
from surefoot.testing import Scripted, call


@pytest.fixture
def docs(project):
    (project / "docs").mkdir()
    (project / "docs" / "leave.md").write_text("# Leave\nEverybody gets 14 days.\n\n# Sick\nSee a doctor after 2 days.")
    return Knowledge("docs", top=2)


@tool(effect="read")
def stock(product: str) -> int:
    """Items left."""
    return 12


FIND = call("search_documents", question="days of leave")


def agent(docs, *answers, **options):
    return Agent(model=Scripted(*answers), tools=[docs, stock], **{"require_sources": True, **options})


def test_an_answer_with_sources(docs):
    a = agent(docs, FIND, call("stock", product="tea"), "You get 14 days [1]. There are 12 packs of tea [3, 1].")
    result = a.run("?")
    assert [(s.number, s.title) for s in result.sources] == [(1, "leave.md, Leave"), (3, "stock(product='tea')")]
    assert result.sources[0].text == "Everybody gets 14 days."
    assert str(result.sources[1]) == "[3] stock(product='tea')"
    assert result.messages[2]["text"].startswith("[1] leave.md, Leave\nEverybody gets 14 days.\n\n[2] leave.md, Sick")
    assert result.messages[4]["text"] == "[3] stock(product='tea')\n12"
    assert "numbered sources" in a.models[0].requests[0].instructions


def test_bad_answers_go_back(docs):
    a = agent(docs, FIND, "You get 14 days.", "You get 14 days [9].", "You get 14 days [1].")
    result = a.run("?")
    assert result.text == "You get 14 days [1]."
    asked = [r.messages[-1]["text"] for r in a.models[0].requests[2:]]
    assert "names no source" in asked[0]
    assert "no source 9" in asked[1]
    with pytest.raises(NoSources, match="after 3 tries"):
        agent(docs, "a", "b", "c").run("?")


def test_nothing_was_found(docs):
    result = agent(docs, "[no source] I could not find anything about that.").run("?")
    assert (result.text, result.sources) == ("I could not find anything about that.", [])


def test_nobody_sees_an_unchecked_answer(docs):
    stream = agent(docs, FIND, "I guess 20 days.", "14 days [1].").stream("?")
    assert [e.text for e in stream if e.type == "text"] == ["14 days [1]."]


def test_numbers_stay_the_same_in_a_chat(docs):
    chat = agent(
        docs, FIND, "14 days [1].", call("stock", product="tea"), "12 [3], and 14 days [1].", FIND, "Yes [1]."
    ).chat()
    chat.run("?")
    chat.messages = json.loads(json.dumps(chat.messages))
    second = chat.run("?")
    assert [s.number for s in second.sources] == [3, 1]
    assert second.sources[1].text == "Everybody gets 14 days."
    third = chat.run("?")
    assert "[1] leave.md, Leave" in third.messages[-2]["text"]  # the same passage has the same number


def test_a_model_compares(docs):
    judge = Scripted({"unsupported": ["You get 20 days"]}, {"unsupported": []})
    a = agent(docs, FIND, "You get 20 days [1].", "You get 14 days [1].", require_sources=judge)
    result = a.run("?")
    assert result.text == "You get 14 days [1]."
    assert "Everybody gets 14 days." in judge.requests[0].messages[0]["text"]
    assert "the sources do not say this: You get 20 days" in a.models[0].requests[2].messages[-1]["text"]
    with pytest.raises(SurefootError, match="gave no verdict"):
        agent(docs, FIND, "x [1]", require_sources=Scripted("hm")).run("?")
    record.flush()
    kinds = [e["kind"] for e in record.get_run(result.id)["events"]]
    assert kinds.count("check") == 2
    assert kinds.count("sources") == 1


def test_only_for_text(docs):
    with pytest.raises(SurefootError, match="text answers"):
        agent(docs, output=int)
    copy = agent(docs, "x").copy(name="b")
    assert copy.require_sources is True
