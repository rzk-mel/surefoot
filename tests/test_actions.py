import sqlite3
import threading

import pytest

from surefoot import Agent, SurefootError, actions, engine, tool
from surefoot.cli import main
from surefoot.testing import Scripted, call

log = []


def cancel(order, result):
    if order == "broken":
        raise OSError("bank is closed")
    log.append(("cancel", order, result["id"]))
    return "cancelled"


@tool(effect="write", ask=False, undo=cancel, undo_within="1h")
def refund(order: str, amount: int = 5) -> dict:
    """Pay money back."""
    log.append(("refund", order))
    return {"id": f"r-{order}"}


@tool(effect="write", ask=False)
def mail(to: str) -> str:
    """Send a mail."""
    return "sent"


@tool(effect="read")
def look() -> str:
    """Look."""
    return "x"


@pytest.fixture(autouse=True)
def empty():
    log.clear()


def do(*calls, tools=(refund, mail, look), **options):
    return Agent(name="desk", model=Scripted(*calls, "done"), tools=list(tools), **options).run("?", user="ani")


def test_taking_everything_back():
    result = do([call("look"), call("refund", order="a"), call("mail", to="x"), call("refund", order="b")])
    assert [(a.tool, a.status) for a in result.actions] == [("refund", "done"), ("mail", "final"), ("refund", "done")]
    assert result.actions[0].user == "ani"
    assert result.actions[1].arguments == {}  # no text is kept that is not needed
    done = result.undo(by="budi")
    assert log == [("refund", "a"), ("refund", "b"), ("cancel", "b", "r-b"), ("cancel", "a", "r-a")]
    assert [a.status for a in done] == ["undone", "final", "undone"]
    assert "undone by budi" in str(done[0])
    assert "cannot be undone" in str(done[1])
    assert [a.status for a in result.undo()] == ["undone", "final", "undone"]
    assert len(log) == 4  # not twice


def test_a_failure_does_not_stop_the_others_and_can_be_tried_again(monkeypatch):
    result = do([call("refund", order="a"), call("refund", order="broken")])
    failed, fine = result.undo()
    assert (failed.status, fine.status) == ("failed", "undone")
    assert "bank is closed" in str(failed)
    assert failed.can_undo
    assert result.undo()[0].status == "failed"


def test_agents_inside_and_later_programs():
    helper = Agent(
        model=Scripted(call("refund", order="in"), "ok"), tools=[refund], name="helper", description="Helps."
    )
    result = do(call("helper", task="x"), call("refund", order="out"), tools=[helper, refund])
    assert [a.agent for a in result.actions] == ["desk", "helper"]
    other = Agent(model=Scripted("x"), tools=[refund])
    assert [a.status for a in other.undo(result.id)] == ["undone", "undone"]
    result = do(call("helper", task="x"), tools=[helper.copy(model=Scripted(call("refund", order="in"), "ok"))])
    assert [a.status for a in result.undo()] == ["undone"]  # the outer agent does not have the tool itself


def test_the_time_is_over(monkeypatch):
    result = do(call("refund", order="a"))
    now = actions.time.time()
    monkeypatch.setattr(actions.time, "time", lambda: now + 3601)
    (action,) = result.undo()
    assert action.status == "done"
    assert "too late" in str(action)
    assert ("cancel", "a", "r-a") not in log


def test_only_once_at_the_same_moment():
    result = do(call("refund", order="a"))
    errors = []

    def back():
        try:
            engine.submit(actions.undo_action(result.actions[0].id, {"refund": refund})).result()
        except SurefootError as error:
            errors.append(str(error))

    threads = [threading.Thread(target=back) for _ in range(8)]
    [t.start() for t in threads]
    [t.join() for t in threads]
    assert log.count(("cancel", "a", "r-a")) == 1
    assert len(errors) == 7


def test_a_change_that_cannot_be_written_down_still_happened(monkeypatch):
    def full(*_):
        raise sqlite3.OperationalError("disk is full")

    monkeypatch.setattr(engine, "write_down", full)
    result = do(call("refund", order="a"))
    assert result.messages[2]["text"] == '{"id": "r-a"}'
    assert not result.messages[2]["error"]


def test_mistakes_are_explained():
    with pytest.raises(SurefootError, match="only reads"):
        tool(effect="read", undo=cancel)(lambda: 1)
    with pytest.raises(SurefootError, match="undo_within takes"):
        tool(undo=cancel, undo_within="later")(lambda: 1)
    with pytest.raises(SurefootError, match="No single action"):
        actions.get_action("zz")
    result = do(call("refund", order="a"))
    with pytest.raises(SurefootError, match="no such tool"):
        engine.submit(actions.undo_action(result.actions[0].id, {})).result()


APP = """
from surefoot import Agent, tool
from surefoot.testing import Scripted, call

def back(x):
    print("back", x)

@tool(ask=False, undo=back)
def change(x: int) -> str:
    "Change."
    return "ok"

a = Agent(model=Scripted(call("change", x=1), "ok"), tools=[change])
"""


def test_command(project, capsys):
    (project / "app.py").write_text(APP)
    assert main(["run", "app.py", "?"]) == 0
    capsys.readouterr()
    assert main(["undo"]) == 0
    out = capsys.readouterr().out
    assert "change(x=1)  can be undone" in out
    (action,) = actions.list_actions()
    assert main(["undo", "app.py", action.id, "--by", "budi"]) == 0
    assert "back 1" in (out := capsys.readouterr().out)
    assert "undone by budi" in out
    assert main(["undo", "app.py", action.root]) == 0
    assert main(["undo", "app.py", action.id]) == 1
    assert "cannot be undone" in capsys.readouterr().err
