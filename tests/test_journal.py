"""Runs that go on after their program has died."""

import asyncio
import json
import os
import shutil
import sqlite3
import subprocess
import sys
import threading
import time
from contextlib import closing
from dataclasses import dataclass
from pathlib import Path

import pytest

from surefoot import (
    MCP,
    Agent,
    Approval,
    Done,
    File,
    Flow,
    InDoubt,
    Limits,
    SurefootError,
    call_id,
    database,
    export,
    forget,
    from_openapi,
    guard,
    journal,
    pause_all,
    persons,
    tool,
)
from surefoot.cli import main
from surefoot.database import open_database
from surefoot.record import flush, list_runs
from surefoot.settings import settings
from surefoot.testing import Scripted, call

PROGRAM = Path(__file__).with_name("crashing.py")
SECRET = "s" * 40


@pytest.fixture(autouse=True)
def quick(monkeypatch):
    """Nobody else works on these runs, so there is nothing to wait for."""
    monkeypatch.setattr(journal, "_QUIET", 0)
    monkeypatch.setattr(journal, "_LEASE", 0)


class Died(BaseException):
    """Stands for the end of the program."""


def die(app, given="Go", moment=0, **extra):
    """Run it and stop at some moment, as if the program had been killed: nothing is tidied up."""
    real, count = journal.Journal.change, 0

    def change(self):
        nonlocal count
        count += 1
        if count >= moment:
            raise Died
        return real(self)

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(journal.Journal, "change", change)
        # A heart that never beats, or its last beat for the "dead" run can still be on its way when somebody looks.
        patch.setattr(journal, "BEAT", 3600)
        patch.setattr(journal, "_heart", journal._Heart())
        with pytest.raises(BaseException):  # noqa: B017
            app.run(given, **extra)
    [left] = app.interrupted()
    assert left.status == "running"
    return left.id


def acting(done, **options):
    """A tool that dies in the middle of its first call, after it has done its work."""

    @tool(ask=False, **options)
    def pay(to: str) -> str:
        """Pay."""
        done.append((to, call_id()))
        if len(done) == 1:
            raise Died
        return f"paid {to}"

    return pay


def killed_inside(done, **options):
    agent = Agent(name="payer", durable=True, tools=[acting(done, **options)],
                  model=Scripted(call("pay", to="ani"), "First.", "Second."))  # fmt: skip
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(journal.Kept, "end", lambda *_: asyncio.sleep(0))
        with pytest.raises(Died):
            agent.run("Pay", user="ani")
    journal._heart.journals.clear()
    return agent


# -- real programs that are killed -----------------------------------------


@pytest.mark.parametrize("what", ["agent", "flow"])
@pytest.mark.parametrize("how", ["plain", "sealed", "masked"])
def test_it_can_die_at_every_moment(what, how, project):
    if how == "masked" and not hasattr(os, "fork"):
        pytest.skip("starting Python for every moment takes a minute, and this is the same as elsewhere")
    env = os.environ | {"PYTHONWARNINGS": "ignore"}
    if how == "sealed":
        env["SUREFOOT_SECRET"] = SECRET
    if how == "masked":
        pytest.importorskip("cryptography")
        env |= {"MASKED": "1", "SUREFOOT_LOGIN_KEY": "a password"}
    command = [sys.executable, PROGRAM, what, "sweep"]
    done = subprocess.run(command, capture_output=True, text=True, env=env, check=False)
    assert done.returncode == 0, done.stderr
    assert int(done.stdout) >= 28


@pytest.mark.files_only
@pytest.mark.skipif(sys.platform != "linux" or not shutil.which("cc"), reason="needs Linux and a compiler")
@pytest.mark.parametrize("what", ["agent", "flow"])
@pytest.mark.parametrize("how", ["plain", "sealed"])
def test_the_power_can_fail_at_every_moment(what, how, project):
    """The next program finds only what was sure to be on the disk."""
    subprocess.run(["cc", "-shared", "-fPIC", "-o", "power.so", PROGRAM.with_name("power.c"), "-ldl"], check=True)
    (project / "disk").mkdir()
    (project / "at").mkdir()
    env = os.environ | {"PYTHONWARNINGS": "ignore", "LD_PRELOAD": str(project / "power.so"),
                        "POWER_FROM": str(project / "at"), "POWER_TO": str(project / "disk")}  # fmt: skip
    if how == "sealed":
        env["SUREFOOT_SECRET"] = SECRET
    command = [sys.executable, PROGRAM, what, "sweep"]
    done = subprocess.run(command, capture_output=True, text=True, env=env, cwd=project / "at", check=False)
    assert done.returncode == 0, done.stderr
    assert int(done.stdout) >= 28


@pytest.mark.parametrize("what", ["agent", "flow"])
def test_another_program_goes_on(what, project):
    """The same on every system, at a few moments."""
    for moment, after in ((2, "after"), (6, "before"), (9, "after")):
        for name in ("log.txt", "out.txt"):
            Path(name).unlink(missing_ok=True)
        begun = subprocess.run([sys.executable, PROGRAM, what, "run", str(moment), after], check=False)
        assert begun.returncode == 9
        assert not Path("out.txt").exists()
        subprocess.run([sys.executable, PROGRAM, what, "resume"], check=True)
        lines = [line for line in Path("log.txt").read_text().splitlines() if line != "doubt"]
        assert len(lines) == len(set(lines))
        assert sum(line.startswith("pay") for line in lines) == 3
        assert Path("out.txt").read_text().endswith("paid y" if what == "agent" else "21")


# -- in doubt --------------------------------------------------------------


def test_in_doubt_it_asks_instead_of_guessing(project):
    done = []
    agent = killed_inside(done)
    [left] = agent.interrupted()
    assert left.status == "running"
    with pytest.raises(InDoubt, match=r"pay\(to='ani'\) was started at .* Look whether it was done") as caught:
        agent.resume(left.id)
    doubt = caught.value.doubt
    assert (doubt.tool, doubt.arguments, doubt.agent, doubt.key) == ("pay", {"to": "ani"}, "payer", done[0][1])
    [left] = agent.interrupted()
    assert left.status == "doubt"
    [item] = agent.resume_all().failed
    assert "InDoubt" in item.error
    assert len(done) == 1
    result = agent.resume(left.id, doubt=Done("paid 5 dollars"))
    assert result.text == "First."
    assert result.messages[-2]["text"] == "paid 5 dollars"
    assert len(done) == 1
    assert agent.interrupted() == []


@pytest.mark.parametrize(("answer", "times", "told"), [
    ("again", 2, "paid ani"),
    ("done", 1, "This was done, but what it returned is not known"),
    (lambda doubt: "again" if doubt.tool == "pay" else None, 2, "paid ani"),
])  # fmt: skip
def test_answers_to_a_doubt(answer, times, told, project):
    done = []
    agent = killed_inside(done)
    [item] = agent.resume_all(doubt=answer)
    assert item.output == "First."
    assert len(done) == times
    assert len({key for _, key in done}) == 1  # a service that knows the key does it once
    assert told in agent.models[0].requests[-1].messages[-1]["text"]


def test_the_answer_can_stop_the_run(project):
    done = []
    agent = killed_inside(done)
    result = agent.resume(agent.interrupted()[0].id, doubt="stop")
    assert result.stopped
    assert len(done) == 1
    assert agent.interrupted() == []


def test_a_wrong_answer_keeps_the_run(project):
    agent = killed_inside([])
    id = agent.interrupted()[0].id

    def broken(doubt):
        raise ValueError("no network")

    # The model must not read any of this as a failure of the tool, or it would pay again.
    for wrong, why in (("yes", "The answer must be"), (broken, "ValueError: no network")):
        with pytest.raises(InDoubt, match=why):
            agent.resume(id, doubt=wrong)
        assert agent.interrupted()[0].status == "doubt"
    assert len(agent.models[0].requests) == 1


def test_a_look_that_fails_leaves_the_doubt(project):
    def look(to):
        raise ConnectionError("no network")

    done = []
    agent = killed_inside(done, was_done=look)
    with pytest.raises(InDoubt, match="was_done failed: ConnectionError"):
        agent.resume(agent.interrupted()[0].id)
    assert len(done) == 1
    assert agent.interrupted()[0].status == "doubt"


@pytest.mark.parametrize(("found", "times"), [(None, 2), (False, 2), (True, 1), ("receipt 7", 1)])
def test_a_tool_can_look_by_itself(found, times, project):
    done, asked = [], []

    def look(to, key):
        asked.append((to, key))
        return found

    agent = killed_inside(done, was_done=look)
    [item] = agent.resume_all()
    assert item.output == "First."
    assert len(done) == times
    assert asked == [done[0]]
    if isinstance(found, str):
        assert agent.models[0].requests[-1].messages[-1]["text"] == found


def test_a_tool_that_may_run_twice_is_not_asked_about(project):
    done = []
    agent = killed_inside(done, repeat=True)
    [item] = agent.resume_all()
    assert item.output == "First."
    assert len(done) == 2


def test_the_tool_is_gone(project):
    agent = killed_inside([])
    with pytest.raises(InDoubt):
        agent.copy(tools=[]).resume(agent.interrupted()[0].id, doubt="again")


# -- what comes back -------------------------------------------------------


def test_the_conversation_goes_on_without_asking_the_model_again(project):
    looks = []

    @tool(effect="read")
    def look(what: str) -> str:
        """Look."""
        looks.append(what)
        return "5"

    model = Scripted(call("look", what="a"), "It is 5.")
    agent = Agent(name="a", durable=True, tools=[look], model=model, limits=Limits(runs_per_day=1))
    id = die(agent, moment=2, user="ani")
    assert (looks, len(model.requests)) == (["a"], 1)
    result = agent.resume(id)
    assert (result.text, result.id) == ("It is 5.", id)
    assert len(model.requests) == 2  # it is the second question, and the limit has counted one run
    assert result.usage.output == 2  # also what the first program has used
    flush()
    assert [(r["id"], r["status"]) for r in list_runs()] == [(id, "done")]


@pytest.mark.files_only
def test_only_durable_runs_are_written_down(project):
    Agent(name="a", model=Scripted("Hi")).run("Hello")
    assert not journal._file().exists()
    with pytest.raises(SurefootError, match="no unfinished run"):
        Agent(name="a", model=Scripted("Hi")).resume("x")
    Agent(name="a", model=Scripted("Hi"), durable=True).run("Hello")
    with closing(open_database(journal._file(), "")) as db:
        for table in ("kept", "kept_messages", "kept_calls"):
            assert db.execute(f"select count(*) from {table}").fetchone() == (0,)


def test_it_needs_a_name(project):
    with pytest.raises(SurefootError, match="needs a name"):
        Agent(durable=True, model=Scripted("Hi"))
    flow = Flow(durable=True)
    flow.step("a", lambda input: input)
    with pytest.raises(SurefootError, match="needs a name"):
        flow.run(1)


def test_a_failed_run_can_be_tried_again(project):
    model = Scripted(call("look"), ValueError("the network is gone"), "Good.")
    looks = []

    @tool(effect="read")
    def look() -> int:
        """Look."""
        looks.append(1)
        return 5

    agent = Agent(name="a", durable=True, tools=[look], model=model)
    with pytest.raises(ValueError, match="network"):
        agent.run("Go")
    [left] = agent.interrupted()
    assert (left.status, left.error) == ("failed", "ValueError: the network is gone")
    assert "failed: ValueError" in str(left)
    assert list(agent.resume_all()) == []  # that is for runs which were interrupted
    [item] = agent.resume_all(failed=True)
    assert item.output == "Good."
    assert looks == [1]


def test_files_and_dataclasses_come_back(project):
    @dataclass
    class Order:
        number: int
        photo: bytes

    def first(input) -> Order:
        return Order(input["n"], b"\x00\x01")

    def second(first) -> File:
        return File(first.photo, "a.bin", "application/octet-stream")

    flow = Flow("f", durable=True).step("first", first).step("second", second, after="first", repeat=True)
    id = die(flow, {"n": 7}, moment=2)
    result = flow.resume(id, doubt="again")
    assert result.state["first"] == Order(7, b"\x00\x01")
    assert result.output.data == b"\x00\x01"


def test_what_cannot_be_written_down_is_said_at_once(project):
    flow = Flow("f", durable=True).step("first", lambda input: object())
    with pytest.raises(SurefootError, match="Step 'first' returned something of the type object"):
        flow.run(1)
    with pytest.raises(SurefootError, match="The input of the flow is something"):
        flow.run(object())
    with pytest.raises(SurefootError, match="a text or a number as its user"):
        flow.run(1, user=1.5)


def test_a_step_that_was_changed_meanwhile(project):
    flow = Flow("f", durable=True).step("a", lambda input: 1).step("b", lambda a: 2, after="a")
    id = die(flow, moment=1)
    other = Flow("f", durable=True).step("c", lambda input: 1)
    with pytest.raises(SurefootError, match="waits for step 'a', which is not there now"):
        other.resume(id, doubt="again")
    with pytest.raises(SurefootError, match="belongs to flow 'f'"):
        Flow("g", durable=True).step("c", lambda input: 1).resume(id)
    assert flow.resume(id, doubt="again").output == 2


def test_done_alone_is_not_enough_for_a_step(project):
    flow = Flow("f", durable=True).step("a", lambda input: 1).step("b", lambda a: a + 1, after="a")
    id = die(flow, moment=1)
    with pytest.raises(InDoubt, match=r"doubt=Done\(result\)"):
        flow.resume(id, doubt="done")
    assert flow.resume(id, doubt=Done(5)).output == 6


def test_the_ways_through_a_loop_are_kept(project):
    counts = []

    def count(state):
        counts.append(1)
        return state.get("count", 0) + 1

    flow = Flow("f", durable=True).step("count", count, repeat=True)
    flow.branch("count", lambda count: count < 4, {True: "count", False: "END"})
    id = die(flow, moment=3)
    assert flow.resume(id).output == 4
    assert len(counts) in (4, 5)


# -- approvals -------------------------------------------------------------


def test_somebody_can_agree_while_the_program_is_dead(project):
    done = []

    @tool
    def pay(to: str) -> str:
        """Pay."""
        done.append(to)
        return "paid"

    approval = Approval(lambda ask: "boss", people={"boss": ["dewi"]})
    agent = Agent(name="a", durable=True, tools=[pay], approve=approval, model=Scripted(call("pay", to="x"), "Good."))

    async def begin():
        task = asyncio.ensure_future(agent.arun("Go", user="ani"))
        while not (waiting := await approval.awaiting()):
            await asyncio.sleep(0.01)
        assert await pause_all() == 1
        with pytest.raises(journal.Paused):
            await task
        return waiting[0].id

    id = asyncio.run(begin())
    [left] = agent.interrupted()
    assert left.status == "paused"
    approval.approve(id, by="dewi")
    [item] = agent.resume_all()
    assert item.output == "Good."
    assert done == ["x"]
    assert len(approval.waiting()) == 0


# -- several programs ------------------------------------------------------


def test_a_run_that_is_at_work_is_left_alone(project, monkeypatch):
    go = threading.Event()

    @tool(effect="read")
    def wait() -> str:
        """Wait."""
        began.set()
        go.wait(20)
        return "ok"

    agent = Agent(name="a", durable=True, tools=[wait], model=Scripted(call("wait"), "Good."))
    texts, began = [], threading.Event()
    thread = threading.Thread(target=lambda: texts.append(agent.run("Go").text))
    thread.start()
    assert began.wait(20)
    [left] = agent.interrupted()
    assert list(agent.resume_all()) == []
    with pytest.raises(journal.Taken, match="right now"):
        agent.resume(left.id)
    go.set()
    thread.join()
    assert texts == ["Good."]


def test_signs_of_life_from_another_program(project, monkeypatch):
    agent = Agent(name="a", durable=True, model=Scripted("Hi", "Hi"))
    id = die(agent, moment=1)
    monkeypatch.setattr(journal, "_LEASE", 5)
    with closing(open_database(journal._file(), "")) as db, db:
        db.execute("update kept set owner = 'elsewhere|1|x|y'")
    alive = True

    def beat():
        while alive:
            with closing(open_database(journal._file(), "")) as db, db:
                db.execute("update kept set seen = ?", (time.time() - 10_000,))  # its clock may be wrong
            time.sleep(0.05)

    thread = threading.Thread(target=beat)
    thread.start()
    try:
        with pytest.raises(journal.Taken, match="Another program"):
            agent.resume(id)
    finally:
        alive = False
        thread.join()
    monkeypatch.setattr(journal, "_LEASE", 0.2)
    assert agent.resume(id).text == "Hi"


def test_two_programs_want_the_same_run(project, monkeypatch):
    monkeypatch.setattr(journal, "_QUIET", 0.3)
    monkeypatch.setattr(journal, "BEAT", 3600)
    for _ in range(5):
        # Its own heart, or the last beat for the run that has "died" can still be on its way.
        monkeypatch.setattr(journal, "_heart", journal._Heart())
        agent = Agent(name="a", durable=True, model=Scripted("Hi", "Hi", "Hi"))
        id = die(agent, moment=1)
        ends = []

        def one(agent=agent, id=id, ends=ends):
            try:
                ends.append(agent.resume(id).text)
            except SurefootError as error:
                ends.append(f"not: {error}")

        threads = [threading.Thread(target=one) for _ in range(4)]
        [t.start() for t in threads]
        [t.join() for t in threads]
        assert sorted(e.startswith("not") for e in ends) == [False, True, True, True], ends


def test_the_last_words_of_a_dead_program_count(project, monkeypatch):
    """A server can still be writing them down when the next program begins to look."""
    done = []
    flow = Flow("f", durable=True).step("a", lambda input: done.append("a") or 1)
    flow.step("b", lambda a: done.append("b") or 2, after="a")
    id = die(flow, moment=2)  # b has begun
    late = {}
    with closing(sqlite3.connect(journal._file())) as db:
        late["state"] = db.execute("select state from kept").fetchone()[0]
        late["calls"] = db.execute("select * from kept_calls").fetchall()
    with closing(sqlite3.connect(journal._file())) as db, db:  # as if this had not arrived yet
        old = json.loads(late["state"]) | {"running": ["a#1"], "last": "", "visits": {"a": 1}, "count": 1}
        db.execute("update kept set state = ?", (json.dumps(old),))
        db.execute("delete from kept_calls where place = 'b#1'")
        db.execute("update kept_calls set status = 'started', data = '{}' where place = 'a#1'")
    look = journal._wait_until_gone

    def and_then_it_arrives(run):
        row = look(run)
        with closing(sqlite3.connect(journal._file())) as db, db:
            db.execute("update kept set state = ?", (late["state"],))
            db.execute("delete from kept_calls")
            db.executemany("insert into kept_calls values (?,?,?,?,?)", late["calls"])
        return row

    monkeypatch.setattr(journal, "_wait_until_gone", and_then_it_arrives)
    assert flow.resume(id, doubt=Done(2)).output == 2
    assert done.count("a") == 1


def test_the_old_program_stops_when_another_one_has_its_run(project):
    done = []

    @tool(ask=False)
    def pay() -> str:
        """Pay."""
        done.append(1)
        return "paid"

    def taken(request):
        with closing(open_database(journal._file(), "")) as db, db:
            db.execute("update kept set owner = 'another'")
        return call("pay")

    agent = Agent(name="a", durable=True, tools=[pay], model=Scripted(taken))
    with pytest.raises(journal.Taken, match="taken over"):
        agent.run("Go")
    assert done == []
    assert len(agent.interrupted()) == 1


@pytest.mark.parametrize("what", ["agent", "flow"])
def test_a_program_can_put_its_runs_down(what, project):
    done = []

    @tool(ask=False)
    async def pay(n: int) -> str:
        """Pay."""
        done.append(n)
        await asyncio.sleep(0.05)
        return "paid"

    agent = Agent(name="a", durable=True, tools=[pay],
                  model=Scripted([call("pay", n=1), call("pay", n=2)], "Good."))  # fmt: skip
    if what == "flow":
        app = Flow("f", durable=True).step("agent", agent).step("after", lambda agent: f"{agent}!", after="agent")
    else:
        app = agent

    async def begin():
        task = asyncio.ensure_future(app.arun("Go"))
        while not done:
            await asyncio.sleep(0.005)
        assert await pause_all() == 1
        with pytest.raises(journal.Paused):
            await task

    asyncio.run(begin())
    assert done == [1]  # what had begun has ended, and nothing new has begun
    assert app.interrupted()[0].status == "paused"
    [item] = app.resume_all()
    assert item.output == ("Good.!" if what == "flow" else "Good.")
    assert done == [1, 2]


class Quit(BaseException):
    """Ends bulk() at once."""


@pytest.mark.parametrize("kind", ["agent", "flow"])
def test_bulk_goes_on_in_the_middle_of_an_input(kind, project):
    done, dying = [], [True]

    @tool(ask=False)
    def pay(to: str) -> str:
        """Pay."""
        done.append(to)
        return f"paid {to}"

    def second(request):
        if dying and request.messages[0]["text"] == "b":
            raise Quit
        return "ok " + request.messages[-1]["text"]

    class Two(Scripted):
        async def stream(self, request):
            answers = [lambda r: call("pay", to=r.messages[0]["text"]), second]
            self.answers = [answers[sum(m["role"] == "assistant" for m in request.messages)]]
            self.requests = []
            async for x in super().stream(request):
                yield x

    agent = Agent(name="a", durable=True, tools=[pay], model=Two())
    app = agent if kind == "agent" else Flow("f", durable=True).step("only", agent)
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(journal.Kept, "end", lambda self, *_: self.flush())
        with pytest.raises(BaseException):  # noqa: B017
            app.bulk(["a", "b"], save="out.jsonl", parallel=1)
    journal._heart.journals.clear()
    dying.clear()
    result = app.bulk(["a", "b"], save="out.jsonl", parallel=1)
    assert result.outputs == ["ok paid a", "ok paid b"]
    assert done == ["a", "b"]
    assert journal.jobs(app.name, app._what) == {}


def test_a_result_that_was_not_saved_is_not_made_again(project, monkeypatch):
    model = Scripted("one", "two")
    agent = Agent(name="a", durable=True, model=model)
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(journal, "delete", lambda id: None)  # it died between the two
        agent.bulk(["x"], save="out.jsonl")
    Path("out.jsonl").write_text("")
    assert agent.interrupted() == []
    assert agent.bulk(["x"], save="out.jsonl").outputs == ["one"]
    assert len(model.requests) == 1
    assert agent.bulk(["x"], save="other.jsonl").outputs == ["two"]


# -- the stored data -------------------------------------------------------


def test_a_changed_run_is_refused(project, monkeypatch):
    monkeypatch.setenv(guard.SECRET, SECRET)
    agent = killed_inside([])
    id = agent.interrupted()[0].id
    with closing(open_database(journal._file(), "")) as db, db:
        text = db.execute("select data from kept_calls").fetchone()[0].replace("ani", "eve")
        db.execute("update kept_calls set data = ?", (text,))
    with pytest.raises(guard.Tampered):
        agent.resume(id, doubt="again")


@pytest.mark.files_only
def test_an_older_copy_is_refused(project, monkeypatch):
    monkeypatch.setenv(guard.SECRET, SECRET)
    done = []
    agent = killed_inside(done)
    id = agent.interrupted()[0].id
    database.let_go()
    old = journal._file().read_bytes()
    agent.resume(id, doubt="again")
    database.let_go()
    for file in journal._file().parent.glob("journal.db*"):
        file.unlink()
    journal._file().write_bytes(old)
    with pytest.raises(guard.Tampered):
        agent.resume(id, doubt="again")
    assert len(done) == 2


def test_a_mask_keeps_the_journal_unreadable(project, monkeypatch):
    pytest.importorskip("cryptography")
    monkeypatch.setenv("SUREFOOT_LOGIN_KEY", "a password")
    paid = []

    @tool(ask=False, repeat=True)
    def pay(to: str) -> str:
        """Pay."""
        paid.append(to)
        return f"paid {to}"

    def paying(request):
        return call("pay", to=request.messages[-1]["text"].split()[-1])

    agent = Agent(name="a", durable=True, mask=True, tools=[pay], model=Scripted(paying, "Good."))
    id = die(agent, "Pay ani@example.com", moment=2)
    data = b"".join(f.read_bytes() for f in journal._file().parent.glob("journal.db*"))
    assert b"example.com" not in data
    result = agent.resume(id)
    assert result.text == "Good."
    assert set(paid) == {"ani@example.com"}


@pytest.mark.files_only
def test_a_user_can_see_and_delete_unfinished_runs(project):
    agent = Agent(name="a", durable=True, model=Scripted("Hi", "Hi", "Hi"))
    id = die(agent, "Ask budi@example.com", moment=1, user="ani")
    assert [r["id"] for r in export("ani")["unfinished"]] == [id]
    with pytest.warns(UserWarning, match="an unfinished run"):
        forget("budi", mentions=["budi@example.com"])
    assert forget("ani")["unfinished"] == 1
    assert agent.interrupted() == []
    assert b"budi@example" not in journal._file().read_bytes()


@pytest.mark.files_only
def test_a_backup_does_not_bring_unfinished_runs_back(project):
    agent = Agent(name="a", durable=True, model=Scripted("Hi"))
    die(agent, moment=1, user="ani")
    database.let_go()
    old = journal._file().read_bytes()
    forget("ani")
    database.let_go()
    for file in journal._file().parent.glob("journal.db*"):
        file.unlink()
    journal._file().write_bytes(old)
    assert persons.forget_again()["unfinished"] == 1
    assert agent.interrupted() == []


def test_nobody_waits_forever(project, monkeypatch):
    agent = Agent(name="a", durable=True, model=Scripted("Hi", "Hi"))
    id = die(agent, moment=1)
    with closing(open_database(journal._file(), "")) as db, db:
        db.execute("update kept set started = 1, seen = 1")
    monkeypatch.setattr(journal, "_cleaned", 0.0)
    agent.run("Again")
    assert agent.interrupted() == []
    with pytest.raises(SurefootError, match="No single unfinished run"):
        agent.resume(id)


# -- around it -------------------------------------------------------------


def test_call_id_needs_a_tool(project):
    with pytest.raises(SurefootError, match="only works inside"):
        call_id()


def test_outside_tools_that_may_run_twice(project):
    spec = {"openapi": "3.0.0", "info": {"title": "T"}, "servers": [{"url": "http://127.0.0.1:1"}], "paths": {
        "/a": {"put": {"operationId": "set"}, "post": {"operationId": "add"}}}}  # fmt: skip
    tools = asyncio.run(from_openapi(spec, repeat=["PUT"]).tools())
    assert {t.name: t.repeat for t in tools} == {"set": True, "add": False}
    assert MCP("https://example.com", repeat=["set"]).repeat == ["set"]
    with pytest.raises(SurefootError, match="list of tool names"):
        MCP("https://example.com", repeat="set")


APP = """
import os
from surefoot import Agent, journal, tool
from surefoot.testing import Scripted, call
journal._QUIET = 0

@tool(ask=False)
def pay(to: str) -> str:
    "Pay."
    if not os.path.exists("resumed"):
        os._exit(9)
    return "paid"

second = os.path.exists("resumed")
payer = Agent(name="payer", tools=[pay], durable=True,
              model=Scripted("Good.") if second else Scripted(call("pay", to="ani")))
"""


def test_the_command(project, monkeypatch, capsys):
    Path("app.py").write_text(APP)
    begun = subprocess.run([sys.executable, "-c", "import app; app.payer.run('Go')"], check=False)
    assert begun.returncode == 9
    Path("resumed").touch()
    assert main(["resume", "app.py", "--list"]) == 0
    out = capsys.readouterr().out
    assert "payer  running" in out
    assert "1 unfinished" in out
    monkeypatch.setattr(sys.stdin, "isatty", lambda: False, raising=False)
    assert main(["resume"]) == 1  # nobody is there to answer
    assert "InDoubt" in capsys.readouterr().out
    monkeypatch.setattr(sys.stdin, "isatty", lambda: True, raising=False)
    answers = iter(["what", "a"])
    monkeypatch.setattr("builtins.input", lambda _: next(answers))
    assert main(["resume", "app.py", out[:12]]) == 0
    assert "Good." in capsys.readouterr().out
    assert main(["resume", "app.py", "zzz"]) == 1
    assert main(["resume"]) == 0


@pytest.mark.files_only
def test_the_journal_says_when_it_cannot_write(project):
    settings.cache_clear()
    Path(".surefoot").write_text("a file, not a folder")
    agent = Agent(name="a", durable=True, model=Scripted("Hi"))
    with pytest.raises(SurefootError):
        agent.run("Go")


def test_the_model_does_not_go_on_when_nothing_can_be_written(project, monkeypatch):
    done = []

    @tool(ask=False)
    def pay() -> str:
        """Pay."""
        done.append(1)
        return "paid"

    def breaks(request):
        monkeypatch.setattr(journal.Journal, "change", broken)
        return call("pay")

    def broken(self):
        raise sqlite3.OperationalError("the disk is full")

    change = journal.Journal.change
    model = Scripted(breaks, "I could not pay.", "Paid.")
    agent = Agent(name="a", durable=True, tools=[pay], model=model)
    with pytest.raises(journal.NotKept, match="the disk is full"), pytest.warns(UserWarning, match="disk is full"):
        agent.run("Go")
    assert (done, len(model.requests)) == ([], 1)
    monkeypatch.setattr(journal.Journal, "change", change)
    assert len(agent.interrupted()) == 1


def test_values():
    value = {"a": [b"x", File(b"y", "n", "text/plain")], "$b": 1}
    again = journal.loads(journal.dumps(value))
    assert again["a"][0] == b"x"
    assert again["a"][1].data == b"y"
    assert json.loads(journal.dumps("ä")) == "ä"
