"""A program for test_journal.py that dies at the n-th moment at which something is written down.

Usage: python crashing.py <agent|flow|job> <run|resume> [moment] [before|after]
       python crashing.py <agent|flow> sweep
It writes what its tools and steps really do to log.txt.
"""

import os
import shutil
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager, nullcontext
from pathlib import Path

from surefoot import Agent, Done, Flow, call_id, database, journal, tool, waiting, work
from surefoot.models.base import Model, Reply, Usage

waiting._QUIET, waiting._LEASE, journal._QUIET, journal._LEASE = 0, 0, 0, 0  # nobody else is there in these tests
LOG = Path("log.txt")
POWER = os.environ.get("POWER_TO", "")


def log(text):
    with LOG.open("a") as file:
        file.write(text + "\n")


def logged(text):
    return LOG.exists() and text in LOG.read_text()


class Plan(Model):
    """Like a real model, it only knows the conversation, and not how often it was asked."""

    name = "scripted"

    def __init__(self, plan):
        self.plan = plan

    async def stream(self, request):
        turn = sum(m["role"] == "assistant" for m in request.messages)
        step = self.plan(turn, [m["text"] for m in request.messages if m["role"] == "tool"])
        if isinstance(step, str):
            yield Reply(step, [], Usage(10, 1))
            return
        calls = [{"id": f"c{turn}{i}", "name": n, "args": a} for i, (n, a) in enumerate(step)]
        yield Reply("", calls, Usage(10, 1))


@tool(effect="read")
def look(what: str) -> str:
    """Look something up."""
    return f"{what} is 5"


@tool(ask=False)
def pay(to: str) -> str:
    """Pay somebody."""
    log(f"pay {to} {call_id()}")
    return f"paid {to}"


def helping(turn, results):
    return f"helper: {results}" if turn else [("pay", {"to": "inner"})]


def leading(turn, results):
    plans = [
        [("look", {"what": "a"}), ("look", {"what": "b"}), ("pay", {"to": "x"})],
        [("helper", {"task": "go"}), ("pay", {"to": "y"})],
    ]
    return plans[turn] if turn < 2 else "|".join(results)


helper = Agent(name="helper", description="Helps.", tools=[pay], model=Plan(helping))
boss = Agent(name="boss", model=Plan(leading), tools=[look, pay, helper], durable=True, mask=bool(os.getenv("MASKED")))


def step(name, make):
    def work(state):
        log(f"step {name}")
        return make(state)

    return work


VALUES = {"first": {"n": 3}, "left": 4, "right": 5, "both": 20, "fix": 21}
flow = Flow("work", durable=True)
flow.step("first", step("first", lambda s: {"n": s["input"]}))
flow.step("left", step("left", lambda s: s["first"]["n"] + 1), after="first")
flow.step("right", step("right", lambda s: s["first"]["n"] + 2), after="first")
flow.step("ask", boss.copy(name="inside", durable=False), after="first", prompt="Go: {first}")
flow.step("both", step("both", lambda s: s["left"] * s["right"]), after=["left", "right", "ask"])
flow.step("fix", step("fix", lambda s: s["both"] + 1), after="both")


def die_at(moment, after):
    real, count = journal._change, 0

    @contextmanager
    def change(root):
        nonlocal count
        count += 1
        now = count
        if now == moment and not after:
            os._exit(9)
        with real(root) if root else nullcontext() as db:
            yield db
        if now == moment:
            os._exit(9)

    @contextmanager
    def guarded(*parts, **options):
        with change("") if options.get("write") else nullcontext(), secured(*parts, **options) as db:
            yield db

    secured = waiting.guarded
    waiting.guarded = guarded
    journal._change = change
    return lambda: count


def look_it_up(doubt):
    """What a person would do: look whether it was done."""
    log("doubt")
    if doubt.tool == "pay":
        return Done(f"paid {doubt.arguments['to']}") if logged(doubt.key) else "again"
    return Done(VALUES[doubt.tool]) if logged(f"step {doubt.tool}") else "again"


def main(what, how, moment="0", after="before"):
    if what == "job":
        count = die_at(int(moment), after == "after") if how == "run" else None
        made = boss.later(
            "Do it", user="ani", key=Path.cwd().name
        )  # it may have died before this was written, or after
        done = work(boss, once=True, look=0.01, doubt=look_it_up)
        assert how == "resume" or done == (1, 0), done
        if count:
            Path("count.txt").write_text(str(count()))
        Path("out.txt").write_text(made.result(timeout=0))
        return
    app, given = (boss, "Do it") if what == "agent" else (flow, 3)
    if how == "run":
        count = die_at(int(moment), after == "after")
        made = app.run(given, user="ani")
        Path("count.txt").write_text(str(count()))
        Path("out.txt").write_text(made.text)
        return
    for item in app.resume_all(doubt=look_it_up):
        assert not item.error, item.error
        Path("out.txt").write_text(str(item.output))
    assert app.interrupted() == []


FORK = hasattr(os, "fork") and not os.environ.get("NO_FORK")


def crash(what, moment, after):
    """In a child, because starting Python for every moment takes long. Windows cannot do that."""
    if not FORK:
        more = ["resume"] if moment is None else ["run", str(moment), after]
        return subprocess.run([sys.executable, __file__, what, *more], check=False).returncode
    pid = os.fork()
    if pid == 0:
        code = 1
        try:
            main(what, "resume") if moment is None else main(what, "run", str(moment), after)
            code = 0
        finally:
            os._exit(code)
    return os.waitstatus_to_exitcode(os.waitpid(pid, 0)[1])


def one_moment(what, moment, after):
    """Die at this moment, and let another program go on. False if the run had ended before it."""
    place = Path.cwd() / f"{what}-{moment}-{after}"
    place.mkdir()
    os.chdir(place)
    os.environ["XDG_STATE_HOME"] = os.environ["LOCALAPPDATA"] = str(place / "state")
    journal.settings.cache_clear()
    code = crash(what, moment, after)
    if code == 0:
        return False
    assert code == 9, (moment, after, code)
    if POWER:  # only what has reached the disk is left
        shutil.rmtree(place / ".surefoot", ignore_errors=True)
        shutil.rmtree(place / "state", ignore_errors=True)
        shutil.copytree(f"{POWER}/{place.name}", place, dirs_exist_ok=True)
    known = what == "job" or (database.exists(journal._file()) and bool(journal.unfinished()))
    if not known:  # then nothing has happened yet, or everything
        assert not LOG.exists() or logged(LAST[what]), (moment, after, LOG.read_text())
    assert crash(what, None, after) == 0, (moment, after)
    lines = LOG.read_text().splitlines() if LOG.exists() else []
    did = [line for line in lines if line != "doubt"]
    assert len(did) == len(set(did)), (moment, after, did)
    if known:
        assert sum(line.startswith("pay") for line in did) == 3, (moment, after, did)
        assert Path("out.txt").read_text() == WANTED[what], (moment, after)
    return True


def sweep(what):
    """Die at every moment, and let another program go on each time."""
    home, crashes = Path.cwd(), 0
    if FORK:
        for after in ("before", "after"):
            for moment in range(1, 100):
                os.chdir(home)
                if not one_moment(what, moment, after):
                    break
                crashes += 1
    else:

        def separate(job):
            done = subprocess.run([sys.executable, __file__, what, "moment", *job], capture_output=True, text=True,
                                  check=False)  # fmt: skip
            assert done.returncode in (0, 3), done.stderr
            return done.returncode == 0

        whole = home / "whole"
        whole.mkdir()
        subprocess.run([sys.executable, __file__, what, "run"], cwd=whole, check=True)
        last = int((whole / "count.txt").read_text())
        jobs = [(str(m), after) for after in ("before", "after") for m in range(1, last + 1)]
        with ThreadPoolExecutor(os.cpu_count()) as pool:
            crashes = sum(pool.map(separate, jobs))
    os.chdir(home)
    print(crashes)


LAST = {"job": "", "agent": "pay y", "flow": "step fix"}
WANTED = {
    "job": "a is 5|b is 5|paid x|helper: ['paid inner']|paid y",
    "agent": "a is 5|b is 5|paid x|helper: ['paid inner']|paid y",
    "flow": "21",
}

if __name__ == "__main__":
    if sys.argv[2:] == ["sweep"]:
        sweep(sys.argv[1])
    elif sys.argv[2] == "moment":
        sys.exit(0 if one_moment(sys.argv[1], int(sys.argv[3]), sys.argv[4]) else 3)
    else:
        main(*sys.argv[1:])
