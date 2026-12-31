"""Everything that waits has an async form with the same arguments, and it never holds up the event loop."""

import asyncio
import contextlib
import inspect
import json
import threading

import pytest

from surefoot import (
    Agent,
    Approval,
    Client,
    Flow,
    Job,
    Keys,
    Knowledge,
    Limits,
    Memory,
    Sandbox,
    SurefootError,
    Wallet,
    aexport,
    aforget,
    persons,
    tool,
)
from surefoot.agent import Chat
from surefoot.bulk import abulk, bulk
from surefoot.engine import Result
from surefoot.errors import BadValue, NeedsApproval
from surefoot.loop import background, submit, wait_for
from surefoot.testing import Scripted, call

PAIRS = {
    Agent: ["run", "bulk", "undo", "resume", "resume_all", "interrupted", "later"],
    Job: ["refresh", "result", "cancel", "again", "decide"],
    Flow: ["run", "bulk", "resume", "resume_all", "interrupted"],
    Chat: ["run"],
    Client: ["run", "later", "job", "cancel", "messages", "forget", "waiting", "decide", "doubts", "answer"],
    Result: ["undo"],
    Knowledge: ["search"],
    Sandbox: ["run"],
    Memory: ["notes", "add", "forget", "forget_all"],
    Approval: ["waiting", "get", "approve", "refuse"],
    Keys: ["verify", "add", "list", "revoke"],
    Wallet: ["put", "get", "services", "delete"],
    Limits: ["usage"],
    persons: ["export", "forget", "forget_again", "find_mentions", "find_in_files", "find_documents", "sent_to"],
}


def echo(request):
    return f"<{request.messages[-1]['text']}>"


def many(n=20):
    return Agent(model=Scripted(*[echo] * n))


@pytest.mark.parametrize(("home", "name"), [(h, n) for h, names in PAIRS.items() for n in names])
def test_both_forms_take_the_same(home, name):
    sync, later = getattr(home, name), getattr(home, f"a{name}")
    assert inspect.iscoroutinefunction(later)
    assert not inspect.iscoroutinefunction(sync)
    assert list(inspect.signature(sync).parameters) == list(inspect.signature(later).parameters)
    assert later.__name__ == f"a{name}"


def test_bulk_takes_the_same():
    assert list(inspect.signature(bulk).parameters) == list(inspect.signature(abulk).parameters)


def test_abulk(project):
    (project / "in.csv").write_text("name\nAna\nBudi\n", "utf-8")

    async def rows():
        for n in (1, 2, 3):
            yield {"n": n}

    async def go():
        first = await many().abulk("in.csv", prompt="{name}", save="out.jsonl")
        again = await many(0).abulk("in.csv", prompt="{name}", save="out.jsonl")
        assert first.outputs == again.outputs == ["<Ana>", "<Budi>"]
        assert all(i.reused for i in again)
        assert (await many().abulk(rows(), prompt="no {n}")).outputs == ["<no 1>", "<no 2>", "<no 3>"]
        assert (await Flow().step("double", lambda input: input * 2).abulk([1, 2])).outputs == [2, 4]
        with pytest.raises(SurefootError, match="at least 1"):
            await many().abulk(["a"], parallel=0)

        @tool
        def pay() -> str:
            """Pay."""
            return "paid"

        with pytest.raises(NeedsApproval):
            await Agent(model=Scripted("x"), tools=[pay]).abulk(["a"])

    asyncio.run(go())


def test_a_cancelled_abulk_stops_and_keeps_what_was_done(project):
    async def go():
        second, never = asyncio.Event(), asyncio.Event()
        stopped = []

        @tool(effect="read")
        async def wait() -> str:
            """Wait."""
            second.set()
            try:
                await never.wait()
            except asyncio.CancelledError:
                stopped.append(True)
                raise
            return ""

        agent = Agent(model=Scripted("done", call("wait")), tools=[wait])
        work = asyncio.create_task(agent.abulk(["a", "b", "c"], parallel=1, save="out.jsonl"))
        await second.wait()
        work.cancel()
        with contextlib.suppress(asyncio.CancelledError):
            await work
        assert work.cancelled()
        assert stopped == [True]
        assert len(agent.models[0].requests) == 2  # "c" was never started

    asyncio.run(go())
    lines = [json.loads(line) for line in (project / "out.jsonl").read_text("utf-8").splitlines()]
    assert [line["input"] for line in lines] == ["a"]


def test_ctrl_c_stops_the_work_too(monkeypatch):
    stopped = threading.Event()

    async def work():
        try:
            await asyncio.Event().wait()
        finally:
            stopped.set()

    class Interrupted:
        def __init__(self, future):
            self.future = future

        def result(self):
            raise KeyboardInterrupt

        def cancel(self):
            self.future.cancel()

    started = threading.Event()

    async def begin():
        started.set()
        await work()

    def interrupted(work):
        future = Interrupted(submit(work))
        assert started.wait(20)
        return future

    monkeypatch.setattr("surefoot.loop.submit", interrupted)
    with pytest.raises(KeyboardInterrupt):
        wait_for(begin())
    assert stopped.wait(20)


def test_the_loop_goes_on_while_files_are_slow(project, monkeypatch):
    """The work can only end if the event loop is free, because the loop has to let it go on."""

    async def go():
        for thing, name, arguments in [
            (Memory(), "notes", ("ani",)),
            (Wallet(), "get", ("ani", "crm")),
            (Keys(), "list", ()),
            (Limits(runs_per_day=3), "usage", ("ani",)),
        ]:
            go_on, real = threading.Event(), type(thing)._open

            def slow(self, *a, go_on=go_on, real=real, **k):
                assert go_on.wait(20), "the event loop was held up"
                return real(self, *a, **k)

            monkeypatch.setattr(type(thing), "_open", slow)
            asyncio.get_running_loop().call_later(0.01, go_on.set)
            await getattr(thing, f"a{name}")(*arguments)

    asyncio.run(go())


def test_users_in_async_code(project, monkeypatch):
    monkeypatch.setenv("SUREFOOT_LOGIN_KEY", "a password for the tests")

    async def go():
        memory, wallet, keys = Memory(), Wallet(), Keys()
        note = await memory.aadd("likes tea", "ani")
        await memory.aadd("likes golf", "ani")
        with pytest.raises(BadValue):
            await memory.aadd("", "ani")
        assert await memory.aforget(note.id, "ani")
        assert [n.text for n in await memory.anotes("ani")] == ["likes golf"]
        await wallet.aput("ani", "crm", "t0ken", expires_in=900)
        assert (await wallet.aget("ani", "crm"), await wallet.aservices("ani")) == ("t0ken", ["crm"])
        key = await keys.aadd("ani", days=1)
        assert await keys.averify(key) == "ani"
        assert [k["person"] for k in await keys.alist()] == ["ani"]
        await many().arun("hello", user="ani")
        found = await aexport("ani")
        assert (len(found["notes"]), len(found["runs"]), found["connected"]) == (1, 1, ["crm"])
        gone = await aforget("ani")
        assert (gone["notes"], gone["runs"], gone["connected"], gone["keys"]) == (1, 1, 1, 1)
        assert await memory.aforget_all("ani") == await wallet.adelete("ani") == await keys.arevoke("ani") == 0

    asyncio.run(go())


def test_approvals_and_undo_in_async_code(project):
    paid = []

    @tool(undo=lambda amount: paid.remove(amount))
    def pay(amount: int) -> str:
        """Pay."""
        paid.append(amount)
        return "paid"

    async def people(role, ask):
        return ["budi", "ani"]

    approval = Approval(lambda ask: "manager", people=people)
    agent = Agent(
        model=Scripted(call("pay", amount=5), "ok", call("pay", amount=7), "no"), tools=[pay], approve=approval
    )

    async def waiting():
        async with asyncio.timeout(30):
            while not (found := await approval.awaiting("budi")):
                await asyncio.sleep(0.02)
        assert await approval.awaiting("ani") == []  # it is her own request
        assert [c.id for c in await approval.awaiting()] == [found[0].id]
        return found[0].id

    async def go():
        run = asyncio.create_task(agent.arun("pay", user="ani"))
        id = await waiting()
        assert (await approval.aapprove(id, by="budi", arguments={"amount": 6})).status == "approved"
        done = await run
        assert paid == [6]
        assert (await approval.aget(id)).status == "approved"
        assert [a.status for a in await agent.aundo(done.id, by="budi")] == ["undone"]
        run = asyncio.create_task(agent.arun("pay", user="ani"))
        assert (await approval.arefuse(await waiting(), by="budi", reason="no")).status == "refused"
        await run
        assert paid == []

    asyncio.run(go())


def test_sync_calls_in_the_background_loop_say_what_to_use(project):
    """Without this they would wait for themselves forever."""
    agent, approval = many(), Approval(lambda ask: True, people={"boss": ["budi"]})
    calls = {
        "agent.abulk": lambda: agent.bulk(["a"]),
        "agent.aundo": lambda: agent.undo("x"),
        "agent.arun": lambda: agent.run("a"),
        "approval.awaiting": lambda: approval.waiting("budi"),
        "approval.aapprove": lambda: approval.approve("x", by="budi"),
        "approval.arefuse": lambda: approval.refuse("x", by="budi"),
        "identity.averify": lambda: Keys().verify("x"),
        "sandbox.arun": lambda: Sandbox().run("1"),
    }

    async def inside():
        for instead, work in calls.items():
            with pytest.raises(SurefootError, match=instead):
                work()

    asyncio.run_coroutine_threadsafe(inside(), background()).result(30)
