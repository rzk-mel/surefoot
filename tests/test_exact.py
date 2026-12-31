"""Tools that write into your own database exactly once."""

import asyncio
import json
import os
import sqlite3
import subprocess
import sys
import threading
import time
from contextlib import closing
from functools import partial
from pathlib import Path

import pytest

from surefoot import Agent, Flow, SurefootError, exact, tool
from surefoot.testing import Scripted, call

PROGRAM = Path(__file__).with_name("exact.py")


def shop(**options):
    db = sqlite3.connect("shop.db", **options)
    db.execute("create table if not exists orders (item text)")
    db.commit()
    return db


def orders():
    with closing(sqlite3.connect("shop.db")) as db:
        return [r[0] for r in db.execute("select item from orders")]


def buyer(made, *calls, **options):
    def answer(request):
        done = [m for m in request.messages if m["role"] == "tool"]
        return calls[len(done)] if len(done) < len(calls) else done[-1]["text"]

    return Agent(name="buyer", tools=[made], model=Scripted(*[answer] * 30), **options)


@pytest.mark.parametrize("moment", ["before", "after"])
def test_a_program_that_dies_while_it_writes(moment):
    from test_journal import journal

    env = os.environ | {"PYTHONPATH": str(PROGRAM.parent.parent / "src")}
    assert subprocess.run([sys.executable, str(PROGRAM), moment], env=env, check=False).returncode == 9
    assert len(orders()) == (moment == "after")
    code = "import exact as e; e.MOMENT = ''; [r] = e.agent.resume_all(); print(r.output or r.error)"
    env["PYTHONPATH"] += os.pathsep + str(PROGRAM.parent)
    made = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True, check=True)
    assert json.loads(made.stdout.replace("'", '"')) == {"number": 1}  # also what it had returned
    assert orders() == ["tea"]
    assert not journal.unfinished()


def test_every_moment_in_between(monkeypatch):
    from test_journal import die, journal

    monkeypatch.setattr(journal, "_QUIET", 0.1)

    @tool(ask=False, db=shop)
    def order(db, item: str) -> str:
        """Order."""
        db.execute("insert into orders values (?)", (item,))
        return f"ordered {item}"

    died = 0
    for moment in range(1, 8):
        item = f"tea {moment}"
        agent = buyer(order, call("order", item=item), call("order", item=item), durable=True)
        try:
            run = die(agent, moment=moment)
        except BaseException:
            continue
        died += 1
        assert agent.resume(run).text == f"ordered {item}"
        assert orders().count(item) == 2  # it was asked for twice, by the model
    assert died >= 3


def test_an_error_takes_everything_back():
    @tool(ask=False, db=shop)
    def order(db, item: str) -> str:
        """Order."""
        db.execute("insert into orders values (?)", (item,))
        if item == "bad":
            raise ValueError("there is no bad")
        return "ok"

    result = buyer(order, call("order", item="bad"), call("order", item="tea")).run("Go")
    assert orders() == ["tea"]
    assert "there is no bad" in str(result.messages)
    assert order(item="more") == "ok"  # from normal code
    assert orders() == ["tea", "more"]
    assert order.after_crash == "again"
    assert list(order.schema["properties"]) == ["item"]


def test_too_late_is_not_done():
    @tool(ask=False, db=shop, timeout=0.1)
    def order(db, item: str) -> str:
        """Order."""
        db.execute("insert into orders values (?)", (item,))
        time.sleep(0.4)
        return "ok"

    agent = buyer(order, call("order", item="tea"))
    assert "no answer within" in agent.run("Go").text
    time.sleep(0.8)
    assert orders() == []


def test_async_tools_and_steps():
    import aiosqlite

    shop().close()
    connect = partial(aiosqlite.connect, "shop.db")

    async def book(db, input) -> int:
        await db.execute("insert into orders values (?)", (input,))
        return 5

    flow = Flow("f", durable=True).step("book", book, db=connect)
    flow.step("more", lambda book: book + 1, after="book")
    assert asyncio.run(flow.arun("tea")).output == 6
    assert orders() == ["tea"]

    @tool(ask=False, db=connect)
    def order(db) -> str:
        """Order."""
        return "x"

    with pytest.raises(SurefootError, match="has to be `async def`"):
        order()
    with pytest.raises(SurefootError, match="db= goes with a function"):
        Flow("g").step("a", flow, db=connect)


def test_two_programs_with_the_same_call():
    """The second one waits for the first one, and gets its answer."""
    begun, results = threading.Event(), []

    def work(db):
        begun.set()
        time.sleep(0.3)
        db.execute("insert into orders values ('tea')")
        return "first"

    def one():
        results.append(_run(exact._once(work, shop, None, "k" * 64, (), {})))

    threads = [threading.Thread(target=one) for _ in range(4)]
    [t.start() for t in threads]
    [t.join() for t in threads]
    assert results == ["first"] * 4
    assert orders() == ["tea"]


def _run(going):
    with pytest.raises(StopIteration) as over:
        going.send(None)
    return over.value.value


def test_a_connection_that_breaks_while_it_writes(monkeypatch):
    monkeypatch.setattr(exact, "_TRIES", (0, 0))
    broken = {"written": True, "away": False}

    class Breaking(sqlite3.Connection):
        def commit(self):
            if "tea" in [r[0] for r in self.execute("select item from orders")] and not broken.get("over"):
                broken["over"] = True
                if broken["written"]:
                    super().commit()
                raise sqlite3.OperationalError("the connection is gone")
            super().commit()

    def connect():
        if broken["away"] and broken.get("over"):
            raise sqlite3.OperationalError("away")
        return shop(factory=Breaking)

    @tool(ask=False, db=connect)
    def order(db) -> str:
        """Order."""
        db.execute("insert into orders values ('tea')")
        return "ok"

    assert buyer(order, call("order")).run("Go").text == "ok"  # it was written, whatever the connection said
    assert orders() == ["tea"]
    Path("shop.db").unlink()
    broken = {"written": False, "away": False}
    assert "the connection is gone" in buyer(order, call("order")).run("Go").text
    assert orders() == []
    broken = {"written": True, "away": True}
    agent = buyer(order, call("order"), durable=True)
    with pytest.raises(SurefootError, match="gone away while it was writing"):
        agent.run("Go")  # the model must not hear that it has failed
    broken["away"] = False
    [again] = agent.resume_all(failed=True)
    assert again.output == "ok"
    assert orders() == ["tea"]


def test_wrong_use():
    for wrong in ("commit", "rollback", "close"):

        @tool(ask=False, db=shop)
        def order(db, how: str) -> str:
            """Order."""
            getattr(db, how)()
            return "x"

        with pytest.raises(SurefootError, match="does not call"):
            order(how=wrong)
    with pytest.raises(SurefootError, match="has to be called db"):
        tool(db=shop)(lambda item: item)
    with pytest.raises(SurefootError, match="takes a function"):
        tool(db=shop())(lambda db: db)

    @tool(ask=False, db=lambda: 5)
    def nothing(db) -> str:
        """Nothing."""
        return "x"

    with pytest.raises(SurefootError, match="returns a connection"):
        nothing()


def test_sqlalchemy():
    import sqlalchemy
    from sqlalchemy.orm import sessionmaker

    shop().close()
    engine = sqlalchemy.create_engine("sqlite:///shop.db")
    for connect in (sessionmaker(engine), engine.connect):

        @tool(ask=False, db=connect)
        def order(db, item: str) -> str:
            """Order."""
            db.execute(sqlalchemy.text("insert into orders values (:item)"), {"item": item})
            return "ok"

        assert buyer(order, call("order", item="tea")).run("Go").text == "ok"
    assert orders() == ["tea", "tea"]
    engine.dispose()


@pytest.mark.skipif(not os.environ.get("TEST_POSTGRES"), reason="needs TEST_POSTGRES=postgresql://...")
@pytest.mark.parametrize("row", ["tuple_row", "dict_row"])
def test_postgres(row):
    import psycopg

    address, table = os.environ["TEST_POSTGRES"], f"orders_{row}"

    def connect():
        return psycopg.connect(address, row_factory=getattr(psycopg.rows, row), prepare_threshold=None)

    with psycopg.connect(address) as db:
        db.execute(f"drop table if exists {table}")
        db.execute("drop table if exists surefoot_done")
        db.execute(f"create table {table} (item text)")

    def work(db):
        time.sleep(0.2)
        db.execute(f"insert into {table} values (%s)", ("tea",))
        return {"a": 1}

    results = []
    first = _run(exact._once(work, connect, None, "j" * 64, (), {}))
    threads = [threading.Thread(target=lambda: results.append(_run(exact._once(work, connect, None, "k" * 64, (), {}))))
               for _ in range(4)]  # fmt: skip
    [t.start() for t in threads]
    [t.join() for t in threads]
    assert [first, *results] == [{"a": 1}] * 5
    with psycopg.connect(address) as db:
        assert db.execute(f"select count(*) from {table}").fetchone()[0] == 2
