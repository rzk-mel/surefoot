import threading
import time

import pytest

from surefoot import Agent, Approval, SurefootError, approvals, record, tool
from surefoot.cli import main
from surefoot.testing import Scripted, call

PEOPLE = {"manager": ["Budi", "sari"], "director": ["rina"]}
paid = []


def show(order, amount):
    return f"Pays {amount} back for {order}."


@tool(effect="write", preview=show)
def refund(order: str, amount: int) -> str:
    """Pay money back."""
    paid.append((order, amount))
    return "paid"


def rule(ask):
    amount = ask.arguments["amount"]
    if amount > 5000:
        return "Never more than 5000."
    return True if amount < 50 else "manager" if amount < 1000 else ["manager", "director"]


@pytest.fixture(autouse=True)
def quick(monkeypatch):
    monkeypatch.setattr(approvals, "_LOOK", 0.01)
    paid.clear()


def start(approval, amount, user="ani", **more):
    model = Scripted(call("refund", order="A1", amount=amount, **more), "done")
    stream = Agent(name="desk", model=model, tools=[refund], approve=approval).stream("?", user=user)
    return stream


def wait_for(approval, role=None, steps=0):
    until = time.monotonic() + 20
    while time.monotonic() < until:
        for case in approval.waiting():
            if (role is None or case.role == role) and len(case.given) >= steps:
                return case
        time.sleep(0.01)
    raise AssertionError("no request came")


def said(stream):
    return stream.result().messages[2]["text"]


def test_the_amount_decides():
    approval = Approval(rule, people=PEOPLE)
    assert said(start(approval, 20)) == "paid"
    assert "Never more than 5000." in said(start(approval, 9000))
    assert paid == [("A1", 20)]


def test_two_steps():
    told = []
    approval = Approval(rule, people=PEOPLE, notify=lambda case, people: told.append((case.role, people)))
    stream = start(approval, 2000)
    case = wait_for(approval)
    assert (case.requester, case.tool, case.preview) == ("ani", "refund", "Pays 2000 back for A1.")
    assert "waits for manager" in str(case)
    assert approval.waiting(by="rina") == []
    assert [c.id for c in approval.waiting(by="budi")] == [case.id]
    with pytest.raises(SurefootError, match="rina is not manager"):
        approval.approve(case.id, by="rina")
    assert approval.approve(case.id[:14], by="budi").status == "waiting"
    with pytest.raises(SurefootError, match="budi is not director"):
        approval.approve(case.id, by="budi")
    while len(told) < 2:
        time.sleep(0.01)
    assert approval.approve(case.id, by="rina").status == "approved"
    assert said(stream) == "paid"
    assert told == [("manager", ["Budi", "sari"]), ("director", ["rina"])]
    with pytest.raises(SurefootError, match="already approved"):
        approval.approve(case.id, by="sari")
    trace = stream.result().trace()
    assert "refund waits for director: rina" in trace
    assert "manager: budi yes; director: rina yes" in trace
    record.flush()
    kinds = [e["kind"] for e in record.get_run(stream.result().id)["events"]]
    assert kinds.count("waiting") == 2
    assert "approval" in kinds


def test_a_no_with_a_reason():
    approval = Approval(rule, people=PEOPLE)
    stream = start(approval, 100)
    approval.refuse(wait_for(approval).id, by="sari", reason="wrong order")
    assert said(stream) == "The user did not allow this. Reason: sari said no: wrong order"
    assert paid == []


def test_nobody_decides_for_themselves():
    approval = Approval(rule, people=PEOPLE)
    stream = start(approval, 100, user=" BUDI ")
    case = wait_for(approval)
    for name in ("Budi", "budi"):
        with pytest.raises(SurefootError, match="somebody else has to decide"):
            approval.approve(case.id, by=name)
    assert approval.waiting(by="budi") == []
    approval.approve(case.id, by="sari")
    assert said(stream) == "paid"
    # The only director asks: nobody is left, so the answer is no.
    assert "Nobody decided in time (director: nobody else is director)" in said(
        start(Approval(lambda ask: "director", people=PEOPLE), 100, user="rina")
    )


def test_one_person_cannot_give_two_yes():
    approval = Approval(lambda ask: ["a", "b"], people={"a": ["budi"], "b": ["budi", "sari"]})
    stream = start(approval, 100)
    case = wait_for(approval)
    approval.approve(case.id, by="budi")
    with pytest.raises(SurefootError, match="budi has agreed already"):
        approval.approve(case.id, by="budi")
    approval.approve(case.id, by="sari")
    assert said(stream) == "paid"


def test_changing_the_arguments():
    approval = Approval(rule, people=PEOPLE)
    stream = start(approval, 100)
    case = approval.approve(wait_for(approval).id, by="budi", arguments={"order": "A1", "amount": 60})
    assert (case.status, case.given[0]["what"]) == ("approved", "changed")
    assert said(stream) == 'The user changed the arguments to {"order": "A1", "amount": 60}.\npaid'
    assert paid == [("A1", 60)]


def test_a_change_is_judged_by_the_rule_again():
    approval = Approval(rule, people=PEOPLE)
    stream = start(approval, 100)
    case = wait_for(approval)
    with pytest.raises(SurefootError, match="Never more than 5000"):
        approval.approve(case.id, by="budi", arguments={"order": "A1", "amount": 6000})
    case = approval.approve(case.id, by="budi", arguments={"order": "A1", "amount": 4000})
    assert (case.status, case.needed) == ("waiting", ["director"])
    while not (case := approval.get(case.id)).preview:
        time.sleep(0.01)
    assert case.preview == "Pays 4000 back for A1."  # not the old amount
    # The director changes it, too. Now a manager has to look at the new amount, and may be the same one.
    case = approval.approve(case.id, by="rina", arguments={"order": "A1", "amount": 3000})
    assert case.needed == ["manager"]
    approval.approve(case.id, by="budi")
    said(stream)
    assert paid == [("A1", 3000)]


def test_deadlines_and_escalation(monkeypatch):
    approval = Approval(rule, people=PEOPLE, deadline=1.5, escalate={"manager": "director"})
    stream = start(approval, 100)
    case = wait_for(approval, "director")
    assert "manager did not decide in time" in case.given[0]["what"]
    approval.approve(case.id, by="rina")
    assert said(stream) == "paid"
    text = said(start(approval, 100))
    assert "Nobody decided in time (manager: manager did not decide in time; director: director did not" in text


def test_stopping_a_run_that_waits():
    approval = Approval(rule, people=PEOPLE)
    stream = start(approval, 100)
    case = wait_for(approval)
    stream.stop()
    assert stream.result().stopped
    assert approval.get(case.id).status == "cancelled"
    with pytest.raises(SurefootError, match="already cancelled"):
        approval.approve(case.id, by="budi")


def test_a_run_that_is_gone(monkeypatch):
    approval = Approval(rule, people=PEOPLE)
    stream = start(approval, 100)
    case = wait_for(approval)
    monkeypatch.setattr(approvals, "_ALIVE", -1)
    assert approval.waiting() == []
    with pytest.raises(SurefootError, match="not there any more"):
        approval.approve(case.id, by="budi")
    stream.stop()
    stream.result()


def test_only_one_answer_counts():
    approval = Approval(rule, people=PEOPLE)
    stream = start(approval, 100)
    case, results = wait_for(approval), []

    def decide(by):
        try:
            results.append(Approval(rule, people=PEOPLE).approve(case.id, by=by).status)
        except SurefootError:
            results.append("late")

    threads = [threading.Thread(target=decide, args=(by,)) for by in ("budi", "sari") * 4]
    [t.start() for t in threads]
    [t.join() for t in threads]
    assert sorted(results) == ["approved"] + ["late"] * 7
    said(stream)
    assert len(paid) == 1


def test_bad_calls_do_not_reach_people():
    approval = Approval(rule, people=PEOPLE)
    assert "Error" in said(start(approval, "much"))
    assert approval.waiting() == []


def test_a_broken_notification_does_not_stop_the_run():
    def broken(case, people):
        raise OSError("no mail today")

    approval = Approval(rule, people=PEOPLE, notify=broken)
    stream = start(approval, 100)
    approval.approve(wait_for(approval).id, by="budi")
    assert said(stream) == "paid"


def test_functions_for_people():
    async def people(role, ask):
        return ["sari"] if ask.arguments["order"] == "A1" else []

    approval = Approval(lambda ask: "owner", people=people)
    stream = start(approval, 100)
    approval.approve(wait_for(approval).id, by="sari")
    assert said(stream) == "paid"


@pytest.mark.parametrize(
    ("make", "why"),
    [
        (lambda: Approval(rule, people={"a": "budi"}), "list of names"),
        (lambda: Approval(rule, people=PEOPLE, escalate={"manager": "king"}), "no such role"),
        (lambda: Approval(rule, people=PEOPLE, deadline="soon"), "deadline takes"),
        (lambda: start(Approval(rule, people=PEOPLE), 5, user=None), "must know who"),
        (lambda: start(Approval(rule, people=PEOPLE), 5, user={"a": 1}), "needs a text or a number"),
        (lambda: Approval(rule, people=PEOPLE).get("zz"), "not the id"),
        (lambda: Approval(rule, people=PEOPLE).get("00"), "No single request"),
    ],
)
def test_mistakes_are_explained(make, why):
    with pytest.raises(SurefootError, match=why):
        make()


def test_a_wrong_rule_is_not_a_yes():
    for wrong in (None, 1, [], ["king"]):
        text = said(start(Approval(lambda ask, w=wrong: w, people=PEOPLE), 100))
        assert "Error" in text
    assert paid == []


def test_plain_functions_can_change_arguments_and_see_the_preview():
    seen = []

    def approve(ask):
        seen.append((ask.preview, ask.user))
        return {"order": "A1", "amount": 1}

    assert "changed the arguments" in said(start(approve, 100))
    assert paid == [("A1", 1)]
    assert seen == [("Pays 100 back for A1.", "ani")]


APP = """
from surefoot import Agent, Approval, tool
from surefoot.testing import Scripted
approval = Approval(lambda ask: "manager", people={"manager": ["budi"]})
a = Agent(model=Scripted("x"), approve=approval)
"""


def test_command(project, capsys):
    (project / "app.py").write_text(APP)
    approval = Approval(rule, people=PEOPLE)
    stream = start(approval, 100)
    case = wait_for(approval)
    assert main(["approvals", "app.py", "--as", "budi"]) == 0
    out = capsys.readouterr().out
    assert "desk for ani: refund(order='A1', amount=100)" in out
    assert "    Pays 100 back for A1.\n1 waiting" in out
    assert main(["approvals", "app.py", "--yes", case.id]) == 1
    assert "Say who you are" in capsys.readouterr().err
    assert (
        main(["approvals", "app.py", "--as", "budi", "--yes", case.id, "--change", '{"order": "A1", "amount": 70}'])
        == 0
    )
    assert "approved" in capsys.readouterr().out
    said(stream)
    assert paid == [("A1", 70)]
    assert main(["approvals", "app.py"]) == 0
    assert "0 waiting" in capsys.readouterr().out


def test_editing_in_the_terminal(monkeypatch):
    from surefoot import engine

    answers = iter(["e", "no json", "[1]", '{"order": "A1", "amount": 2}', "e", "", "n"])
    monkeypatch.setattr("builtins.input", lambda question: next(answers))
    monkeypatch.setattr(engine.sys, "stdin", type("In", (), {"isatty": lambda self: True})())
    assert "changed" in said(start("ask", 100))
    assert "did not allow" in said(start("ask", 100))
    assert paid == [("A1", 2)]
