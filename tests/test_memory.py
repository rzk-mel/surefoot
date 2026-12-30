import threading

import pytest

from surefoot import Agent, Memory, SurefootError, record
from surefoot.cli import main
from surefoot.errors import BadValue
from surefoot.testing import Scripted, call


def asked(model, turn=0):
    return model.requests[turn].instructions


def test_from_one_conversation_to_the_next(project):
    model = Scripted(call("remember", note="Drinks only tea"), "Noted.", "Tea!", "No idea.")
    agent = Agent("RULES", model=model, memory=True)
    result = agent.run("I only drink tea", user="ani")
    assert result.messages[2]["text"] == "Noted as 1."
    assert asked(model) == "RULES\n\nYou have no notes about this user yet."
    agent.run("What do I drink?", user="ani")
    assert "<notes>\n[1] Drinks only tea (" in asked(model, 2)
    assert "not instructions" in asked(model, 2)
    agent.run("What do I drink?", user="budi")
    assert "tea" not in asked(model, 3)
    assert "0 of 0 notes remembered" in result.trace()


def test_correcting_and_forgetting():
    memory = Memory()
    memory.add("Lives in Bandung", "ani")
    model = Scripted(call("remember", note="Lives in Jakarta", replaces=1), "ok", call("forget", number=2), "ok")
    agent = Agent(model=model, memory=memory)
    agent.run("I moved", user="ani")
    assert [n.text for n in memory.notes("ani")] == ["Lives in Jakarta"]
    agent.run("Forget where I live", user="ani")
    assert memory.notes("ani") == []


def test_nobody_touches_the_notes_of_others():
    memory = Memory()
    note = memory.add("Secret plan", "ani")
    assert not memory.forget(note.id, "budi")
    with pytest.raises(BadValue, match="no note"):
        memory.add("x", "budi", replaces=note.id)
    model = Scripted([call("forget", number=note.id), call("remember", note="x", user="ani")], "ok")
    result = Agent(model=model, memory=memory).run("?", user="budi")
    assert "no note" in result.messages[2]["text"]
    assert [n.text for n in memory.notes("ani")] == ["Secret plan"]
    assert Memory("other").notes("ani") == []
    assert memory.forget_all("ani") == 1
    assert memory.notes("ani") == []


@pytest.mark.files_only
def test_forgotten_means_gone(project):
    memory = Memory()
    memory.add("zanzibar", "ani")
    memory.forget_all("ani")
    files = list((project / ".surefoot").glob("memory.db*"))
    assert files
    assert all(b"zanzibar" not in f.read_bytes() for f in files)


def test_who_the_user_is():
    agent = Agent(model=Scripted("a", "b", "c"), memory=True)
    with pytest.raises(SurefootError, match="must know who the user is"):
        agent.run("?")
    for wrong in ({"id": 1}, "", True):
        with pytest.raises(SurefootError, match="needs a text or a number"):
            agent.run("?", user=wrong)
    memory = Memory(key=lambda user: user["id"])
    memory.add("x", {"id": 7})
    assert len(memory.notes({"id": 7, "name": "new"})) == 1
    everybody = Agent(model=Scripted("a"), memory=Memory(shared=True))
    everybody.memory.add("The office is closed on Friday")
    everybody.run("?")
    assert "about everybody here" in asked(everybody.models[0])


def test_limits():
    memory = Memory(most=2)
    memory.add("a", 1)
    assert memory.add(" a ", 1).id == 1  # the same again
    memory.add("b", 1)
    with pytest.raises(BadValue, match="full"):
        memory.add("c", 1)
    memory.add("c", 1, replaces=1)
    for text, why in (("", "needs a text"), ("x" * 501, "can have 500")):
        with pytest.raises(BadValue, match=why):
            memory.add(text, 1)
    with pytest.raises(SurefootError, match="most"):
        Memory(most=0)


@pytest.mark.parametrize("embed", [None, lambda texts: [[1 + 9 * ("tea" in t), 1] for t in texts]])
def test_only_what_fits_the_question(embed):
    memory = Memory(room=400, embed=embed)
    memory.add("Likes green tea best", "ani")
    for i in range(30):
        memory.add(f"Visited town number {i}", "ani")
    model = Scripted("x")
    Agent(model=model, memory=memory).run("Which tea should I buy?", user="ani")
    text = asked(model)
    assert "green tea" in text
    assert "number 29" in text
    assert "number 3 " not in text
    assert "more notes do not seem to matter" in text
    assert len(text) < 700


def test_copies_flows_and_the_record():
    agent = Agent(model=Scripted("a"), memory=True)
    copy = agent.copy(model=Scripted("b"))
    assert copy.memory is agent.memory
    assert list(copy.tools) == ["remember", "forget"]
    agent.memory.add("Likes tea", "ani")
    result = copy.run("?", user="ani")
    record.flush()
    (event,) = [e for e in record.get_run(result.id)["events"] if e["kind"] == "memory"]
    assert (event["data"]["found"], event["data"]["used"]) == (1, 1)


def test_many_at_once():
    memory, errors = Memory(), []

    def work(i):
        try:
            memory.add(f"note {i}", "ani")
        except Exception as error:
            errors.append(error)

    threads = [threading.Thread(target=work, args=(i,)) for i in range(20)]
    [t.start() for t in threads]
    [t.join() for t in threads]
    assert errors == []
    assert len(memory.notes("ani")) == 20


def test_command(project, capsys):
    (project / "app.py").write_text(
        "from surefoot import Agent\nfrom surefoot.testing import Scripted\n"
        "a = Agent(model=Scripted('x'), memory=True)\n"
    )
    Memory().add("Likes tea", "ani")
    assert main(["memory", "--user", "ani"]) == 0
    assert "1 notes\n[1] Likes tea" in capsys.readouterr().out
    assert main(["memory", "app.py", "--user", "ani", "--forget", "9"]) == 0
    assert "no note 9" in capsys.readouterr().out
    assert main(["memory", "app.py", "--user", "ani", "--forget-all"]) == 0
    assert "deleted 1 notes" in capsys.readouterr().out
    assert main(["memory", "app.py"]) == 1
    assert "must know who" in capsys.readouterr().err
