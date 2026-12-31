"""The queue, the schedules and the workers."""

import asyncio
import os
import platform
import signal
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
    Agent,
    Approval,
    Done,
    Flow,
    Limits,
    SurefootError,
    approvals,
    audit,
    awork,
    export,
    find_job,
    find_mentions,
    forget,
    guard,
    journal,
    record,
    switch,
    tool,
    waiting,
    work,
)
from surefoot.cli import main
from surefoot.errors import NeedsApproval
from surefoot.testing import Scripted, call
from surefoot.waiting import listed

PROGRAM = Path(__file__).with_name("crashing.py")
SECRET = "s" * 40
SUREFOOT = [sys.executable, "-c", "import sys; from surefoot.cli import main; sys.exit(main())"]


@pytest.fixture(autouse=True)
def quick(monkeypatch):
    monkeypatch.setattr(waiting, "_AGAIN", (0.01,))


def echo(request):
    return f"<{request.messages[0]['text']}>"


def helper(*answers, **options):
    return Agent(name="helper", model=Scripted(*(answers or [echo] * 50)), **options)


def do(*apps, **options):
    return work(*apps, once=True, look=0.01, **options)


# -- jobs ------------------------------------------------------------------


def test_a_job_is_done_later(project):
    agent = helper()
    job = agent.later("one", user="ani")
    assert (job.status, job.input, job.user, job.over) == ("waiting", "one", "ani", False)
    assert do(agent) == (1, 0)
    assert job.result() == "<one>"
    assert (job.status, job.text, job.tries, job.user) == ("done", "<one>", 1, "ani")
    assert record.get_run(job.run)["output"] == "<one>"
    assert find_job(job.id[:14]).output == "<one>"
    assert journal.jobs("helper", "agent") == {}
    assert do(agent) == (0, 0)


def test_the_order(project):
    seen = []

    def note(request):
        seen.append(request.messages[0]["text"])
        return "ok"

    agent = helper(*[note] * 9)
    for text, first in (("a", 0), ("b", 0), ("urgent", 5), ("c", 0), ("later", -1)):
        agent.later(text, first=first)
    do(agent, parallel=1)
    assert seen == ["urgent", "a", "b", "c", "later"]


def test_not_before_its_time(project):
    agent = helper()
    job = agent.later("x", delay=0.6)
    far = agent.later("y", at="2999-01-01 08:00+07:00")
    assert do(agent) == (0, 0)
    time.sleep(0.7)
    assert do(agent) == (1, 0)
    assert job.refresh().status == "done"
    assert far.refresh().status == "waiting"
    with pytest.raises(SurefootError, match="not both"):
        agent.later("x", delay=1, at="2999-01-01 08:00+07:00")


def test_the_same_key_makes_one_job(project):
    agent, other = helper(), Agent(name="other", model=Scripted(echo))
    ids = set()
    threads = [threading.Thread(target=lambda: ids.add(agent.later("x", key="order 7").id)) for _ in range(8)]
    [t.start() for t in threads]
    [t.join() for t in threads]
    assert len(ids) == 1
    assert other.later("x", key="order 7").id not in ids
    do(agent)
    assert agent.later("x", key="order 7").status == "done"
    assert agent.later("x").status == "waiting"


def test_files_are_read_now(project):
    Path("a.txt").write_text("before")
    agent = helper(lambda r: r.messages[0]["text"])
    job = agent.later(
        "Read", files=["a.txt"], history=[{"role": "user", "text": "Hi"}, {"role": "assistant", "text": "H"}]
    )
    Path("a.txt").write_text("after")
    agent.models[0].answers = [lambda r: f"{len(r.messages)} {r.messages[-1]['text']}"]
    do(agent)
    assert "before" in job.result()
    assert job.output.startswith("3 ")


def test_outputs_have_their_type(project):
    @dataclass
    class Order:
        number: int

    agent = Agent(name="a", output=Order, model=Scripted(Order(7)))
    flow = Flow("f").step("a", lambda input: {"n": input["n"] + 1}).step("b", lambda a: [a["n"]], after="a")
    job, other = agent.later("x"), flow.later({"n": 1}, user=5)
    assert do(agent, flow) == (2, 0)
    assert job.result() == Order(7)
    assert (other.result(), other.user) == ([2], 5)


def test_what_cannot_be_done_later_is_said_now(project):
    @tool
    def pay() -> str:
        """Pay."""
        return ""

    with pytest.raises(SurefootError, match="needs a name"):
        Agent(model=Scripted("x")).later("x")
    with pytest.raises(NeedsApproval, match="A worker cannot ask about 'pay'"):
        helper(tools=[pay]).later("x")
    helper(tools=[pay], approve=Approval(lambda ask: "boss", people={"boss": ["dewi"]})).later("x", user="ani")
    with pytest.raises(SurefootError, match="takes text"):
        helper().later(5)
    flow = Flow("f").step("a", lambda input: 1)
    for wrong in (object(), {1: 2}, (1, 2)):
        with pytest.raises(SurefootError, match="input of a job"):
            flow.later(wrong)
    with pytest.raises(SurefootError, match="for agents"):
        flow.later(1, files=["x"])
    with pytest.raises(SurefootError, match="tries"):
        helper().later("x", tries=0)
    with pytest.raises(SurefootError, match="No single job"):
        find_job("abc")
    with pytest.raises(SurefootError, match="at least one"):
        work()


# -- when something goes wrong ---------------------------------------------


def paying(done, **options):
    @tool(ask=False, **options)
    def pay(to: str) -> str:
        """Pay."""
        done.append(to)
        return f"paid {to}"

    return pay


def test_it_is_tried_again_where_it_has_failed(project):
    done = []
    agent = helper(
        call("pay", to="ani"), ValueError("no network"), ValueError("no network"), "Good.", tools=[paying(done)]
    )
    job = agent.later("x")
    waiting_until = time.monotonic() + 10
    while job.refresh().status != "done" and time.monotonic() < waiting_until:
        do(agent)
    assert (job.output, job.tries, done) == ("Good.", 3, ["ani"])


def test_it_fails_in_the_end_and_can_be_tried_again(project):
    done = []
    agent = helper(call("pay", to="ani"), ValueError("no network"), "Good.", tools=[paying(done)])
    job = agent.later("x", tries=1)
    assert do(agent) == (0, 1)
    assert (job.refresh().status, job.error) == ("failed", "ValueError: no network")
    with pytest.raises(SurefootError, match="was failed: ValueError"):
        job.result()
    assert not agent.resume_all(failed=True).items  # it belongs to the queue
    assert job.again(by="budi")
    assert not job.again()
    do(agent)
    assert (job.result(), done) == ("Good.", ["ani"])


def test_a_worker_that_dies_inside_of_a_tool(project, monkeypatch):
    """Nobody knows whether it was done, so the job waits for somebody."""
    monkeypatch.setattr(waiting, "_QUIET", 0)
    done, dying = [], [True]

    @tool(ask=False)
    def pay(to: str) -> str:
        """Pay."""
        done.append(to)
        if dying:
            raise KeyboardInterrupt
        return "paid"

    def die():
        dying[:] = [1]
        agent = helper(call("pay", to="x"), "Good.", "Good.", tools=[pay])
        job = agent.later("x")
        with pytest.MonkeyPatch.context() as patch:
            patch.setattr(waiting.Worker, "_finish", lambda *_: None)
            patch.setattr(journal.Kept, "end", lambda *_: asyncio.sleep(0))
            with pytest.raises(KeyboardInterrupt):
                do(agent)
        journal._heart.journals.clear()
        dying.clear()
        return agent, job

    agent, job = die()
    assert job.refresh().status == "running"
    assert do(agent) == (0, 1)
    assert job.refresh().status == "doubt"
    assert "pay(to='x') was started" in job.error
    with pytest.raises(SurefootError, match="waits for somebody"):
        job.result()
    with pytest.raises(SurefootError, match="It must be"):
        job.decide("yes")
    assert job.decide(Done("paid 5"))
    assert not job.decide("done")
    assert do(agent) == (1, 0)
    assert job.result() == "Good."
    assert done == ["x"]
    agent, job = die()
    assert do(agent, doubt="again") == (1, 0)
    assert done == ["x"] * 3

    from surefoot import Client, Keys

    agent, job = die()
    agent.on_doubt = lambda doubt: told.append(doubt.arguments)
    told = []
    assert do(agent) == (0, 1)
    assert told == [{"to": "x"}]
    from test_client import Server

    with Server(agent, deciders=["budi"]) as server:
        client = Client(server.url, Keys().add("budi"))
        [doubt] = client.doubts()
        assert (doubt["id"], doubt["kind"], doubt["question"][:10]) == (job.id, "job", "pay(to='x'")
        client.answer(doubt, "done", result="paid 7")
        assert client.doubts() == []
    assert do(agent) == (1, 0)
    assert done == ["x"] * 4


def test_a_job_that_kills_every_worker_ends(project, monkeypatch):
    monkeypatch.setattr(waiting, "_QUIET", 0)
    agent = helper()
    job = agent.later("x", tries=2)
    for _ in range(9):
        with closing(sqlite3.connect(waiting._file())) as db, db:
            query = "update jobs set status = 'running', owner = ?, tries = tries + 1 where status = 'waiting'"
            db.execute(query, (f"{platform.node()}|999999999|x",))
        waiting.Worker([agent])._take_over()
    assert job.refresh().status == "failed"
    assert "workers have died" in job.error


@pytest.mark.parametrize("how", ["plain", "sealed", "masked"])
def test_a_worker_can_die_at_every_moment(how, project):
    env = os.environ | {"PYTHONWARNINGS": "ignore"}
    if how == "sealed":
        env["SUREFOOT_SECRET"] = SECRET
    if how == "masked":
        if not hasattr(os, "fork"):
            pytest.skip("starting Python for every moment takes a minute, and this is the same as elsewhere")
        env |= {"MASKED": "1", "SUREFOOT_LOGIN_KEY": "a password"}
    done = subprocess.run(
        [sys.executable, PROGRAM, "job", "sweep"], capture_output=True, text=True, env=env, check=False
    )
    assert done.returncode == 0, done.stderr
    assert int(done.stdout) >= 40


# -- several workers -------------------------------------------------------

APP = """
import os, time
from surefoot import Agent, tool, waiting, journal
from surefoot.models.base import Model, Reply, Usage
waiting.BEAT = 0.1; waiting._QUIET = 0.5; journal._QUIET = 0.5

class Plan(Model):
    name = "scripted"
    async def stream(self, request):
        n = sum(m["role"] == "assistant" for m in request.messages)
        what = request.messages[0]["text"]
        yield Reply("", [{"id": f"c{n}", "name": "note", "args": {"what": f"{what}.{n}"}}], Usage(1, 1)) if n < 4 else (
            Reply(f"done {what}", [], Usage(1, 1)))

@tool(repeat=True, ask=False)
def note(what: str) -> str:
    "Note."
    time.sleep(0.02)
    with open("log.txt", "a") as file:
        file.write(what + "\\n")
    return "ok"

helper = Agent(name="helper", model=Plan(), tools=[note])
"""


def test_many_workers_do_every_job_once(project):
    # A file for each call: on Windows, two programs that append at the same moment overwrite each other's lines.
    Path("log").mkdir()
    old = """    with open("log.txt", "a") as file:
        file.write(what + "\\n")
"""
    assert old in APP
    Path("app.py").write_text(APP.replace(old, "    __import__('tempfile').mkstemp(prefix=f'{what}_', dir='log')\n"))
    from surefoot.load import load

    agent = load(Path("app.py"))["helper"]
    jobs = [agent.later(str(n)) for n in range(40)]
    command = [*SUREFOOT, "work", "app.py", "--once", "--parallel", "4"]
    running = [subprocess.Popen(command, stdout=subprocess.PIPE, text=True) for _ in range(4)]
    said = [p.communicate(timeout=60)[0].splitlines()[-1] for p in running]
    assert sum(int(s.split()[0]) for s in said) == 40, said
    assert [j.refresh().output for j in jobs] == [f"done {n}" for n in range(40)]
    lines = [f.name.partition("_")[0] for f in Path("log").iterdir()]
    assert len(lines) == len(set(lines)) == 160


@pytest.mark.skipif(os.name == "nt", reason="Windows has no signal that a program can end in good order with")
def test_a_worker_that_is_ended_puts_its_work_down(project):
    Path("app.py").write_text(APP.replace("0.02", "0.2"))
    from surefoot.load import load

    agent = load(Path("app.py"))["helper"]
    jobs = [agent.later(str(n), tries=1) for n in range(3)]
    command = [*SUREFOOT, "work", "app.py"]
    first = subprocess.Popen(command, stdout=subprocess.PIPE, text=True)
    until = time.monotonic() + 30
    while not Path("log.txt").exists() and time.monotonic() < until:
        time.sleep(0.02)
    first.send_signal(signal.SIGTERM)
    out = first.communicate(timeout=30)[0]
    assert first.returncode == 0, out
    assert {j.refresh().status for j in jobs} == {"waiting"}
    assert {j.tries for j in jobs} == {0}  # that was not its fault
    assert subprocess.run([*command, "--once"], check=False).returncode == 0
    assert [j.refresh().output for j in jobs] == ["done 0", "done 1", "done 2"]
    lines = Path("log.txt").read_text().split()
    assert len(lines) == len(set(lines)) == 12


def test_another_worker_takes_over(project):
    Path("app.py").write_text(APP.replace("0.02", "0.2"))
    from surefoot.load import load

    agent = load(Path("app.py"))["helper"]
    job = agent.later("x")
    command = [*SUREFOOT, "work", "app.py"]
    first = subprocess.Popen(command, stdout=subprocess.DEVNULL)
    until = time.monotonic() + 30
    while not Path("log.txt").exists() and time.monotonic() < until:
        time.sleep(0.02)
    second = subprocess.Popen(command, stdout=subprocess.DEVNULL)
    first.kill()
    first.wait()
    try:
        assert job.result(timeout=45) == "done x"
    finally:
        second.kill()
        second.wait()
    assert job.tries == 2


def test_a_worker_inside_of_a_web_server(project):
    agent = helper()

    async def server():
        worker = asyncio.create_task(awork(agent, look=0.05))
        job = await agent.alater("x")
        found = await job.aresult(timeout=10)
        worker.cancel()
        with pytest.raises(asyncio.CancelledError):
            await worker
        return found

    assert asyncio.run(server()) == "<x>"


def test_a_worker_goes_on_with_durable_runs(project, monkeypatch):
    monkeypatch.setattr(journal, "_QUIET", 0)
    agent = helper(ValueError("x"), "Good.", durable=True)
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(journal.Kept, "end", lambda *_: asyncio.sleep(0))
        with pytest.raises(ValueError, match="x"):
            agent.run("Go")
    journal._heart.journals.clear()
    assert len(agent.interrupted()) == 1
    do(agent)
    assert agent.interrupted() == []
    assert record.list_runs()[0]["output"] == "Good."


# -- stopping --------------------------------------------------------------


def test_a_job_can_be_cancelled(project):
    agent = helper()
    job = agent.later("x")
    assert job.cancel(by="budi")
    assert not job.cancel()
    assert do(agent) == (0, 0)
    with pytest.raises(SurefootError, match="was cancelled"):
        job.result()
    assert audit.entries(1)[0].what == "job cancelled"


def test_a_job_that_is_at_work_can_be_cancelled(project, monkeypatch):
    monkeypatch.setattr(waiting, "BEAT", 0.02)
    done = []

    @tool(ask=False)
    async def slow(n: int) -> str:
        """Slow."""
        done.append(n)
        await asyncio.sleep(0.3)
        return "ok"

    agent = helper(*[call("slow", n=n) for n in range(20)], tools=[slow])
    job = agent.later("x")

    async def go():
        worker = asyncio.create_task(awork(agent, look=0.01))
        while not done:
            await asyncio.sleep(0.01)
        assert await job.acancel()
        until = time.monotonic() + 10
        while not (await job.arefresh()).over and time.monotonic() < until:
            await asyncio.sleep(0.05)
        worker.cancel()
        await asyncio.wait([worker])

    asyncio.run(go())
    assert job.status == "cancelled"
    assert len(done) < 5
    assert journal.jobs("helper", "agent") == {}


def test_an_emergency_stop_holds_jobs(project, monkeypatch):
    monkeypatch.setattr(waiting, "_HELD", 0.05)
    agent = helper()
    job = agent.later("x", tries=1)
    switch.stop(reason="fire")
    waiting.Worker([agent])  # begins, and finds out when it wants to run something

    async def a_moment():
        worker = asyncio.create_task(awork(agent, look=0.01))
        await asyncio.sleep(0.5)
        assert (await job.arefresh()).status in ("waiting", "running")
        switch.resume()
        switch._seen = (0, "", [])
        assert await job.aresult(timeout=10) == "<x>"
        worker.cancel()
        await asyncio.wait([worker])

    asyncio.run(a_moment())
    assert job.tries == 1


# -- jobs that wait for people ---------------------------------------------


@pytest.fixture
def clock(monkeypatch):
    """A clock that a test can set."""
    now = [1_800_000_000.0]
    monkeypatch.setattr(waiting.time, "time", lambda: now[0])
    return now


@pytest.fixture
def soon(monkeypatch):
    monkeypatch.setattr(approvals, "_SOON", 0)


def asking(done, **options):
    @tool
    def pay(to: str) -> str:
        """Pay."""
        done.append(to)
        return f"paid {to}"

    def answer(request):
        last = request.messages[-1]
        return f"<{last['text']}>" if last["role"] == "tool" else call("pay", to=request.messages[0]["text"])

    told = []
    rule = Approval(lambda ask: ["lead", "boss"], people={"lead": ["sari"], "boss": ["dewi"]},
                    notify=lambda case, people: told.append((case.tool, people)), **options)  # fmt: skip
    agent = Agent(name="payer", tools=[pay], approve=rule, model=Scripted(*[answer] * 200))
    return agent, rule, told


def test_jobs_that_wait_for_people_make_room(soon, project):
    """There is one place, and five of them wait."""
    done = []
    agent, rule, told = asking(done)
    jobs = [agent.later(str(n), user="ani") for n in range(5)]
    free = helper()
    other = free.later("x")
    assert do(agent, free, parallel=1) == (1, 0)
    assert other.refresh().status == "done"
    assert {j.refresh().status for j in jobs} == {"approval"}
    assert "pay waits for lead" in jobs[0].error
    assert not jobs[0].over
    assert do(agent) == (0, 0)  # nothing has happened, so nobody is asked again
    assert len(told) == 5
    assert len(agent.models[0].requests) == 5
    first, second, *_ = rule.waiting("sari")
    rule.approve(first.id, by="sari")
    rule.refuse(second.id, by="sari", reason="too much")
    assert do(agent) == (1, 0)
    assert "sari said no: too much" in jobs[1].refresh().output
    assert jobs[0].refresh().status == "approval"
    assert told[-1] == ("pay", ["dewi"])  # it is her turn, and she was told
    rule.approve(first.id, by="dewi", arguments={"to": "somebody else"})
    assert do(agent) == (0, 0)  # sari has agreed to something else, so she is asked again
    assert jobs[0].refresh().status == "approval"
    rule.approve(first.id, by="sari")
    assert do(agent) == (1, 0)
    assert "paid somebody else" in jobs[0].refresh().output
    assert done == ["somebody else"]
    assert jobs[0].tries == 1
    assert {j.refresh().status for j in jobs[2:]} == {"approval"}


def test_nobody_decides_in_time(soon, project, clock):
    done = []
    agent, _, _ = asking(done, deadline="1h")
    job = agent.later("x", user="ani")
    do(agent)
    assert job.refresh().status == "approval"
    clock[0] += 3601
    do(agent)
    assert "Nobody decided in time" in job.refresh().output
    assert done == []


def test_a_job_that_waits_can_be_cancelled(soon, project):
    done = []
    agent, rule, _ = asking(done)
    job = agent.later("x", user="ani")
    do(agent)
    assert job.cancel()
    [case] = rule.waiting() or [None]
    if case:
        with closing(sqlite3.connect(Path(waiting._file()).with_name("approvals.db"))) as db, db:
            db.execute("update cases set seen = 0")
        with pytest.raises(SurefootError, match="not there any more"):
            rule.approve(case.id, by="sari")
    assert do(agent) == (0, 0)
    assert done == []


def test_the_other_steps_of_a_flow_go_on(soon, project):
    done, steps = [], []
    agent, rule, _ = asking(done)
    flow = Flow("f").step("start", lambda input: steps.append("start") or input)
    flow.step("ask", agent, after="start", prompt="{start}").step(
        "side", lambda start: steps.append("side") or 1, after="start"
    )
    flow.step("more", lambda side: steps.append("more") or 2, after="side")
    flow.step("end", lambda ask, more: f"{ask} {more}", after=["ask", "more"])
    job = flow.later("x", user="ani")
    do(flow)
    assert (job.refresh().status, steps) == ("approval", ["start", "side", "more"])
    for by in ("sari", "dewi"):
        rule.approve(rule.waiting(by)[0].id, by=by)
        do(flow)
    assert job.refresh().output == "<paid x> 2"
    assert (done, steps) == (["x"], ["start", "side", "more"])


@pytest.mark.parametrize("own", [False, True])
def test_an_agent_inside_of_another_one(own, soon, project):
    """Your own code around it is not left in the middle, because nobody could say later how far it was."""
    done, begun = [], []
    inner, rule, _ = asking(done)
    inner.description = "Pays."

    @tool(ask=False)
    async def helping(task: str) -> str:
        """Help."""
        begun.append(task)
        return (await inner.arun(task, user="ani")).text

    name = "helping" if own else "payer"
    outer = helper(call(name, task="x"), lambda r: r.messages[-1]["text"], tools=[helping if own else inner])
    job = outer.later("Go", user="ani")

    async def go():
        worker = asyncio.create_task(awork(outer, look=0.01))
        for by in ("sari", "dewi"):
            while not (cases := await rule.awaiting(by)):
                await asyncio.sleep(0.01)
            await asyncio.sleep(0.8)
            assert (await job.arefresh()).status == ("running" if own else "approval")
            await rule.aapprove(cases[0].id, by=by)
        assert await job.aresult(timeout=20) == "<paid x>"
        worker.cancel()
        await asyncio.wait([worker])

    asyncio.run(go())
    assert done == ["x"]
    assert len(begun) == own


# -- schedules -------------------------------------------------------------


def test_a_schedule_makes_one_job_each_time(project, clock):
    agent = helper()
    one = agent.every("15m", "Look", user="ani")
    assert one.fire(clock[0]) is None  # new, so it begins with the next time
    clock[0] += 60
    assert one.fire(clock[0]) is None
    clock[0] += 900
    made = []
    threads = [threading.Thread(target=lambda: made.append(one.fire(clock[0]))) for _ in range(6)]
    [t.start() for t in threads]
    [t.join() for t in threads]
    assert len({m.id for m in made if m}) == 1
    assert [(j.input, j.user) for j in listed()] == [("Look", "ani")]
    assert one.fire(clock[0]) is None


def test_missed_times_are_done_once_if_it_is_not_too_late(project, clock):
    agent = helper()
    one = agent.every("08:00", lambda day: f"Report for {day:%d %B}", zone="Asia/Jakarta", late="2h")
    one.fire(clock[0])
    eight = one.next
    clock[0] = eight + 5 * 86_400 + 3600  # nobody was there for five days
    assert one.fire(clock[0]).input == "Report for 21 January"
    assert len(listed()) == 1
    clock[0] = eight + 7 * 86_400 + 3 * 3600
    assert one.fire(clock[0]) is None
    assert one.fire(clock[0]) is None


def test_one_that_is_not_over_yet(project, clock):
    agent = helper()
    slow, again = agent.every("10m", "a", name="a"), agent.every("10m", "b", name="b", overlap=True)
    for one in (slow, again):
        one.fire(clock[0])
    for _ in range(3):
        clock[0] += 600
        slow.fire(clock[0])
        again.fire(clock[0])
    assert sorted(j.input for j in listed()) == ["a", "b", "b", "b"]


def test_a_function_can_skip_a_time_or_fail(project, clock):
    agent = helper()
    skip = agent.every("10m", lambda when: None, name="skip")
    wrong = agent.every("10m", lambda when: 1 / 0, name="wrong")
    good = agent.every("10m", "x", name="good")
    for one in (skip, wrong, good):
        one.fire(clock[0])
    clock[0] += 600
    worker = waiting.Worker([agent])

    async def once():
        with pytest.warns(UserWarning, match="schedule wrong of helper failed: division"):
            await worker._round()
        await asyncio.gather(*worker.at_work.values())

    asyncio.run(once())
    assert [j.input for j in listed()] == ["x"]


def test_schedules_need_different_names(project):
    agent = helper()
    agent.every("1h", "x")
    with pytest.raises(SurefootError, match="already"):
        agent.every("1h", "x")
    agent.every("2h", "x")
    assert len(agent.schedules) == 2
    assert agent.copy().schedules == []
    assert "helper" in str(agent.schedules[0])


# -- the stored data -------------------------------------------------------


def test_nobody_can_put_work_into_the_queue_from_outside(project, monkeypatch):
    monkeypatch.setenv(guard.SECRET, SECRET)
    agent = helper()
    job, good = agent.later("Pay 1 dollar", user="ani", first=1), agent.later("x")
    with closing(sqlite3.connect(waiting._file())) as db, db:
        db.execute("update jobs set user = '\"boss\"' where id = ?", (job.id,))
    with pytest.warns(UserWarning, match="left alone"):
        assert do(agent) == (1, 0)
    assert good.refresh().status == "done"
    with pytest.raises(guard.Tampered):
        job.refresh()
    with closing(sqlite3.connect(waiting._file())) as db, db:  # a job that was done, once more
        db.execute("update jobs set status = 'waiting', due = 0 where id = ?", (good.id,))
    with pytest.warns(UserWarning, match="left alone"):
        assert do(agent) == (0, 0)


def test_limits_count_a_job_once(project):
    agent = helper(ValueError("x"), "Good.", "More.", limits=Limits(runs_per_day=1))
    job = agent.later("x", user="ani")
    until = time.monotonic() + 10
    while not job.refresh().over and time.monotonic() < until:
        do(agent)
    assert job.output == "Good."
    other = agent.later("y", user="ani", tries=1)
    do(agent)
    assert "may start 1 runs per day" in other.refresh().error


def test_what_a_mask_hides_does_not_lie_in_the_queue(project, monkeypatch):
    pytest.importorskip("cryptography")
    monkeypatch.setenv("SUREFOOT_LOGIN_KEY", "a password")
    agent = helper(lambda r: f"Hello {r.messages[0]['text'].split()[-1]}", mask=True)
    job = agent.later("Write to ani@example.com")
    with closing(sqlite3.connect(waiting._file())) as db:
        assert "example.com" not in str(db.execute("select * from jobs").fetchall())
    do(agent)
    assert job.result() == "Hello ani@example.com"
    with closing(sqlite3.connect(waiting._file())) as db:
        assert "example.com" not in str(db.execute("select * from jobs").fetchall())


@pytest.mark.parametrize("sealed", [True, False])
def test_the_jobs_of_a_user(sealed, project, monkeypatch):
    if sealed:
        monkeypatch.setenv(guard.SECRET, SECRET)
    agent = helper()
    done, open_ = agent.later("I am zoraya", user="zoraya"), agent.later("x", user="zoraya", delay="1h")
    other, wait = agent.later("Ask zoraya", user="budi"), agent.later("Call zoraya", user="budi", delay="1h")
    do(agent)
    assert [j["input"] for j in export("zoraya")["jobs"]] == ["I am zoraya", "x"]
    assert find_mentions("zoraya") >= 1
    with pytest.warns(UserWarning, match="a job"):
        counts = forget("zoraya", mentions=["zoraya"])
    assert counts["jobs"] == 2
    for gone in (done, open_, other):
        with pytest.raises(SurefootError, match="No single job"):
            gone.refresh()
    assert wait.refresh().status == "waiting"


@pytest.mark.parametrize("sealed", [True, False])
def test_old_jobs_are_deleted(sealed, project, monkeypatch):
    if sealed:
        monkeypatch.setenv(guard.SECRET, SECRET)
    agent = helper(ValueError("x"), echo)
    agent.later("a", tries=1)
    do(agent)
    agent.later("b")
    do(agent)
    wait = agent.later("c", delay="1h")
    assert waiting.clean(3600) == 0
    assert waiting.clean(-1) == 2
    assert [j.id for j in listed()] == [wait.id]
    assert journal.jobs("helper", "agent") == {}
    assert wait.refresh().cancel()


# -- commands --------------------------------------------------------------


def test_the_commands(project, monkeypatch, capsys):
    Path("app.py").write_text(APP + 'helper.every("08:00", "Report", zone="Asia/Jakarta")\n')
    from surefoot.load import load

    agent = load(Path("app.py"))["helper"]
    job, other = agent.later("one"), agent.later("two", delay="1h")
    assert main(["jobs"]) == 0
    assert "2 jobs" in capsys.readouterr().out
    assert main(["work", "--once"]) == 0
    assert "1 done, 0 failed" in capsys.readouterr().out
    assert main(["jobs", job.id]) == 0
    assert "done one" in capsys.readouterr().out
    assert main(["jobs", "--cancel", other.id]) == 0
    assert "cancelled" in capsys.readouterr().out
    assert main(["jobs", "--again", other.id]) == 1
    assert main(["jobs", "--status", "cancelled"]) == 0
    assert "1 jobs" in capsys.readouterr().out
    assert main(["schedule"]) == 0
    assert "08:00:00 WIB" in capsys.readouterr().out
