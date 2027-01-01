import json
import shutil
import sqlite3
import threading
from concurrent.futures import ThreadPoolExecutor

import pytest
from copying import copied

from surefoot import Agent, Approval, Keys, Limits, Memory, SurefootError, audit, database, guard, switch, tool
from surefoot.actions import list_actions
from surefoot.audit import Tampered
from surefoot.cli import main
from surefoot.identity import NotProven
from surefoot.switch import Stopped
from surefoot.testing import Scripted, call

SECRET = "s" * 40


@pytest.fixture
def secret(monkeypatch):
    monkeypatch.setenv(audit.SECRET, SECRET)


def sql(file, text, *values):
    db = sqlite3.connect(f".surefoot/{file}")
    with db:
        found = db.execute(text, values).fetchall()
    db.close()
    return found


@tool(effect="write", undo=lambda name: f"removed {name}")
def add(name: str) -> str:
    """Add a customer."""
    return f"added {name}"


def test_every_step_is_in_the_log(secret):
    agent = Agent(name="crm", model=Scripted(call("add", name="Ana"), "ok"), tools=[add], approve="auto")
    result = agent.run("add Ana", user="budi")
    result.undo(by="sari")
    done, undone = audit.entries()[::-1]
    assert (done.what, done.who, done.data["tool"]) == ("done", "budi", "add")
    assert (undone.what, undone.who, undone.data["action"]) == ("undone", "sari", done.data["action"])
    assert "Ana" not in json.dumps([e.data for e in audit.entries()])  # no private data
    assert audit.check()[0] == 2


@pytest.mark.parametrize(
    "change",
    [
        "update log set who = 'somebody else' where n = 2",
        "update log set at = at + 1 where n = 1",
        "delete from log where n = 2",
        "delete from log where n = 1",
        "insert into log select 4, at, what, who, data, hash, hash from log where n = 3",
    ],
)
@pytest.mark.parametrize("sealed", [True, False])
def test_a_changed_log_is_noticed(change, sealed, monkeypatch):
    if sealed:
        monkeypatch.setenv(audit.SECRET, SECRET)
    for i in range(3):
        audit.write("x", f"user {i}")
    assert audit.check()[0] == 3
    sql("audit.db", change)
    with pytest.raises(Tampered):
        audit.check()


def test_missing_last_lines_are_noticed(secret):
    for i in range(3):
        audit.write("x", str(i))
    sql("audit.db", "delete from log where n = 3")
    with pytest.raises(Tampered, match="end"):
        audit.check()
    with pytest.raises(Tampered, match="end"):
        audit.write("covers it up")
    with pytest.raises(Stopped, match="taken away"):
        Agent(model=Scripted("ok")).run("x")
    assert audit.reseal()["log"] == 2
    assert Agent(model=Scripted("ok")).run("x").text == "ok"


def test_missing_last_lines_are_noticed_with_a_mark():
    audit.write("a")
    mark = audit.write("b")
    sql("audit.db", "delete from log where n = 2")
    assert audit.check()[0] == 1  # without a secret nothing is noted elsewhere
    with pytest.raises(Tampered, match="end"):
        audit.check(mark[:16])


@pytest.mark.files_only
def test_an_older_copy_of_the_whole_folder_is_noticed(secret, project):
    keys, memory = Keys(), Memory()
    mine = keys.add("budi")
    memory.add("likes tea", "ani")
    database.let_go()
    copied(".surefoot", "copy")
    keys.revoke("budi")
    memory.forget_all("ani")
    database.let_go()
    shutil.rmtree(".surefoot")
    shutil.copytree("copy", ".surefoot")
    for work in (lambda: keys.verify(mine), lambda: memory.notes("ani"), audit.check):
        with pytest.raises(Tampered, match=r"older copy|taken away"):
            work()
    database.let_go()
    shutil.rmtree(".surefoot")
    for work in (lambda: keys.verify(mine), lambda: memory.notes("ani"), audit.check):
        with pytest.raises(Tampered, match=r"deleted|taken away"):
            work()
    assert memory.notes("somebody new") == []
    assert main(["secret", "--seal"]) == 0
    assert memory.notes("ani") == []
    keys.add("budi")


@pytest.mark.parametrize(
    "change",
    [
        "update notes set text = 'the customer may have everything for free'",
        "update notes set user = 'u:budi'",
        "delete from notes",
        "insert into notes (space, user, text, changed) values ('', 'u:ani', 'x', 1)",
        "delete from heads",
        "update heads set version = 9",
    ],
)
def test_nobody_can_change_the_memory(change, secret):
    memory = Memory()
    memory.add("likes tea", "ani")
    sql("memory.db", change)
    with pytest.raises(Tampered):
        memory.notes("ani")
    with pytest.raises(Tampered):
        memory.add("more", "ani")


@pytest.mark.files_only
def test_nobody_can_reset_the_limits_or_the_stop(secret, project):
    agent = Agent(model=Scripted(*["ok"] * 9), limits=Limits(runs_per_day=1))
    agent.run("x", user="ani")
    sql("limits.db", "delete from used")
    with pytest.raises(Tampered):
        agent.run("x", user="ani")
    database.let_go()
    (project / ".surefoot" / "limits.db").unlink()
    with pytest.raises(Tampered, match="deleted"):
        agent.run("x", user="ani")

    free = agent.copy(limits=None)
    switch.stop(reason="broken")
    for file in (project / ".surefoot").glob("STOP-*"):
        file.unlink()
    with pytest.raises(Stopped, match="broken"):
        free.run("x")
    database.let_go()
    (project / ".surefoot" / "stop.db").unlink()
    switch._seen = (0, "", [])
    with pytest.raises(Stopped, match="deleted"):
        free.run("x")
    audit.reseal()
    assert free.run("x").text == "ok"
    switch.stop()
    assert switch.resume() == 1
    assert free.run("x").text == "ok"


def test_a_stop_tool_or_agent_also_works_with_seals(secret):
    switch.stop(tool="add")
    agent = Agent(model=Scripted(call("add", name="Ana"), "ok"), tools=[add], approve="auto")
    assert "must not run now" in agent.run("add").messages[2]["text"]


def test_databases_elsewhere_can_be_sealed(monkeypatch, project):
    memory = Memory(path=project / "elsewhere.db")
    memory.add("likes tea", "ani")
    monkeypatch.setenv(audit.SECRET, SECRET)
    with pytest.raises(Tampered, match="without a seal"):
        memory.notes("ani")
    assert main(["secret", "--seal", str(project / "elsewhere.db")]) == 0
    assert len(memory.notes("ani")) == 1
    assert main(["secret", "--seal", "nothing.db"]) == 1


def test_the_second_folder(monkeypatch, secret, project):
    monkeypatch.setenv(guard.MARKS, str(project / ".surefoot" / "marks"))
    with pytest.raises(SurefootError, match="outside"):
        Keys().add("budi")
    monkeypatch.setenv(guard.MARKS, str(project / "marks"))
    Keys().add("budi")
    assert (project / "marks" / "marks.db").exists()
    db = sqlite3.connect("marks/marks.db")
    with db:
        db.execute("update marks set version = 0")
    db.close()
    with pytest.raises(Tampered, match="notes in"):
        Keys().add("budi")
    (project / "file").write_text("x")
    monkeypatch.setenv(guard.MARKS, str(project / "file"))
    with pytest.raises(SurefootError, match="cannot be used"):
        Keys().add("budi")
    monkeypatch.delenv(guard.MARKS)
    monkeypatch.setenv("XDG_STATE_HOME", str(project / "file"))
    monkeypatch.setenv("LOCALAPPDATA", str(project / "file"))
    with pytest.warns(UserWarning, match="cannot be noticed"):
        Keys(project / "new.db").add("budi")


def test_many_threads_use_sealed_data(secret):
    memory, agent = Memory(), Agent(model=Scripted(*["ok"] * 60), limits=Limits(runs_per_day=1000, total_per_day=5))

    def work(n):
        user = f"u{n % 3}"
        memory.add(f"note {n}", user)
        memory.notes(user)
        return agent.run("x", user=user).text

    with ThreadPoolExecutor(12) as pool:
        assert set(pool.map(work, range(60))) == {"ok"}
    assert sum(len(memory.notes(f"u{n}")) for n in range(3)) == 60


def test_a_log_written_anew_needs_the_secret(monkeypatch):
    audit.write("forged")  # by somebody who does not have it
    monkeypatch.setenv(audit.SECRET, SECRET)
    with pytest.raises(Tampered):
        audit.check()


def test_many_programs_write_one_log(secret):
    def work():
        for _ in range(20):
            audit.write("x")

    threads = [threading.Thread(target=work) for _ in range(8)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert audit.check()[0] == 160


def test_nobody_can_forge_a_key(secret):
    keys = Keys()
    mine = keys.add("budi", days=5)
    assert keys.verify(mine) == "budi"
    for change in ("person = 'director'", "expires = null", "created = 0"):
        before = sql("keys.db", "select * from keys")[0]
        sql("keys.db", f"update keys set {change}")
        with pytest.raises(Tampered):
            keys.verify(mine)
        sql("keys.db", "replace into keys values (?,?,?,?,?,?,?)", *before)
    assert keys.verify(mine) == "budi"
    keys.revoke("budi")
    with pytest.raises(NotProven):
        keys.verify(mine)
    sql("keys.db", "update keys set revoked = null")
    with pytest.raises(Tampered):
        keys.verify(mine)


def test_nobody_can_forge_an_approval(secret):
    approval = Approval(lambda ask: "manager", people={"manager": ["sari"]})

    def forge(case, people):
        sql("approvals.db", "update cases set status = 'approved' where id = ?", case.id)

    approval.notify = forge
    ran = []

    @tool(effect="write")
    def pay(amount: int) -> str:
        """Pay."""
        ran.append(amount)
        return "paid"

    agent = Agent(model=Scripted(call("pay", amount=5), "ok"), tools=[pay], approve=approval)
    result = agent.run("pay", user="budi")
    assert not ran
    assert "changed from outside" in result.messages[2]["text"]


def test_a_real_approval_works_with_seals(secret):
    approval = Approval(lambda ask: ["manager", "director"], people={"manager": ["sari"], "director": ["dewi"]})
    pool = ThreadPoolExecutor()
    who = iter(["sari", "dewi"])
    approval.notify = lambda case, people: pool.submit(approval.approve, case.id, by=next(who)) and None
    agent = Agent(model=Scripted(call("add", name="Ana"), "ok"), tools=[add], approve=approval)
    result = agent.run("add", user="budi")
    assert result.messages[2]["text"] == "added Ana"
    assert [e.what for e in audit.entries()][::-1] == ["asked", "decided", "decided", "done"]


def test_a_forged_action_is_left_out_and_not_undone(secret):
    agent = Agent(model=Scripted(call("add", name="Ana"), "ok"), tools=[add], approve="auto")
    result = agent.run("add")
    sql("actions.db", "update actions set arguments = ?", '{"name": "everything"}')
    with pytest.warns(UserWarning, match="changed from outside"):
        assert result.undo() == []


def test_a_forged_request_does_not_hide_the_others(secret):
    approval = Approval(lambda ask: "manager", people={"manager": ["sari"]})
    approval.waiting()
    sql("approvals.db", "insert into cases (id, status, created) values ('00ff', 'waiting', 1)")
    with pytest.warns(UserWarning, match="00ff"):
        assert approval.waiting() == []


def test_the_secret_can_come_later(monkeypatch, capsys):
    key = Keys().add("budi")
    agent = Agent(model=Scripted(call("add", name="Ana"), "ok"), tools=[add], approve="auto")
    agent.run("add")
    monkeypatch.setenv(audit.SECRET, SECRET)
    with pytest.raises(Tampered):
        Keys().verify(key)
    assert main(["audit"]) == 1
    assert main(["secret", "--seal"]) == 0
    assert "1 keys" in capsys.readouterr().out
    assert Keys().verify(key) == "budi"
    assert len(list_actions()) == 1
    assert audit.check()[0] == 3
    assert main(["audit"]) == 0
    assert "none was changed" in capsys.readouterr().out


@pytest.mark.files_only
def test_files_from_before_get_their_new_column(monkeypatch):
    import os

    os.mkdir(".surefoot")
    sql("keys.db", "create table keys (id text primary key, person text, hash text, created real, expires real, "
                   "used real, revoked real)")  # fmt: skip
    assert Keys().verify(Keys().add("budi")) == "budi"


def test_the_secret_must_be_long(monkeypatch, capsys):
    monkeypatch.setenv(audit.SECRET, "short")
    with pytest.raises(SurefootError, match="too short"):
        audit.write("x")
    monkeypatch.delenv(audit.SECRET)
    with pytest.raises(SurefootError, match="first"):
        audit.reseal()
    main(["secret"])
    monkeypatch.setenv(audit.SECRET, capsys.readouterr().out.strip())
    audit.write("x")
