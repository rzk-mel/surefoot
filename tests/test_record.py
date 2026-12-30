import json
import os
import sqlite3
import subprocess
import sys
import threading
import time

import pytest

from surefoot import Agent, SurefootError, record, tool
from surefoot.cli import main
from surefoot.settings import settings
from surefoot.testing import Scripted, call


@tool(effect="read")
def look(x: str) -> str:
    """Look."""
    if x == "bad":
        raise ValueError("broken")
    return "secret result"


def run(text="secret question", x="a"):
    return Agent("secret rules", model=Scripted(call("look", x=x), "secret answer"), tools=[look], name="a").run(text)


@pytest.mark.files_only
def test_everything_is_recorded_once(project):
    result = run()
    kept = record.get_run(result.id[:14])
    assert (kept["status"], kept["input"], kept["output"]) == ("done", "secret question", "secret answer")
    kinds = [e["kind"] for e in kept["events"]]
    assert kinds == ["model", "tool_start", "tool_end", "model"]
    first, last = kept["events"][0]["data"], kept["events"][-1]["data"]
    assert first["instructions"] == "secret rules"
    assert [m["role"] for m in last["new"]] == ["tool"]  # nothing is stored twice
    assert (project / ".surefoot" / ".gitignore").read_text() == "*\n"
    if os.name != "nt":
        assert (project / ".surefoot" / "runs.db").stat().st_mode & 0o077 == 0


def test_metadata_keeps_no_texts(project, monkeypatch):
    monkeypatch.setenv("SUREFOOT_RECORD", "metadata")
    run()
    record.flush()
    db = sqlite3.connect(project / ".surefoot" / "runs.db")
    everything = str(db.execute("select * from runs").fetchall()) + str(db.execute("select * from events").fetchall())
    db.close()
    assert "secret" not in everything
    assert "tokens_in" in everything


def test_off_writes_nothing(project, monkeypatch):
    monkeypatch.setenv("SUREFOOT_RECORD", "off")
    run()
    assert not (project / ".surefoot").exists()
    assert (record.list_runs(), record.get_run("x"), record.clear()) == ([], None, 0)


@pytest.mark.files_only
def test_a_broken_disk_does_not_stop_agents(project):
    (project / ".surefoot").write_text("a file, not a folder")
    with pytest.warns(UserWarning, match="stopped recording"):
        _run_and_flush()


def test_ids_keep_their_order():
    ids = [record.new_id() for _ in range(3000)]
    assert ids == sorted(set(ids))


def test_failures_and_their_place():
    with pytest.raises(AssertionError):
        Agent(model=Scripted(), name="empty").run("?")
    run(x="bad")
    bad, empty = record.list_runs()
    assert (empty["status"], "AssertionError" in empty["error"]) == ("failed", True)
    error = next(e for e in record.get_run(bad["id"])["events"] if e["kind"] == "error")
    assert "raise ValueError" in error["data"]["trace"]


def _run_and_flush():
    run()
    record.flush()


def test_listeners_get_every_event(monkeypatch):
    seen = []
    monkeypatch.setattr(record, "_listeners", [])
    record.on_event(seen.append)
    record.on_event(lambda _: 1 / 0)
    with pytest.warns(UserWarning, match="listener failed"):
        _run_and_flush()
    assert [e["kind"] for e in seen] == ["model", "tool_start", "tool_end", "model"]


def test_search_pages_and_clearing(monkeypatch):
    for i in range(4):
        run(f"question {i}")
        time.sleep(0.002)
    newest = record.list_runs(limit=2)
    assert [r["input"] for r in newest] == ["question 3", "question 2"]
    assert [r["input"] for r in record.list_runs(before=newest[-1]["id"])] == ["question 1", "question 0"]
    assert [r["input"] for r in record.list_runs(search="QUESTION 1")] == ["question 1"]
    assert record.clear(older_than_days=1) == 0
    assert record.clear() == 4
    assert record.list_runs() == []


# -- settings --------------------------------------------------------------


def test_environments(project, monkeypatch):
    (project / "surefoot.toml").write_text(
        '[default]\nmodel = "ollama/a"\nmax_steps = 5\n[production]\nmodel = "claude-b"\nrecord = "metadata"\n'
        '[prices."claude-b"]\ninput = 1\noutput = 2\n'
    )
    assert (Agent().models[0].name, Agent().max_steps) == ("ollama/a", 5)
    monkeypatch.setenv("SUREFOOT_ENV", "production")
    settings.cache_clear()
    (project / "sub").mkdir()
    monkeypatch.chdir(project / "sub")  # found from a folder below, and the record stays at the top
    agent = Agent(max_cost=1)
    assert (agent.models[0].name, agent.max_steps, settings().record) == ("claude-b", 5, "metadata")
    monkeypatch.setenv("SUREFOOT_MODEL", "gpt-c")
    settings.cache_clear()
    assert Agent().models[0].name == "gpt-c"


@pytest.mark.parametrize(
    ("text", "message"),
    [
        ("[default]\nmodle = 1", "unknown setting 'modle'"), ("[default", "surefoot.toml"),
        ('[default]\napi_key = "x"', "environment variable"), ('[default]\nrecord = "some"', "record must be"),
    ],
)  # fmt: skip
def test_wrong_settings(project, text, message):
    (project / "surefoot.toml").write_text(text)
    with pytest.raises(SurefootError, match=message):
        settings()


def test_an_unknown_environment(monkeypatch):
    monkeypatch.setenv("SUREFOOT_ENV", "staging")
    with pytest.raises(SurefootError, match=r"no \[staging\]"):
        settings()


# -- command line ----------------------------------------------------------


def test_a_new_project_works(project, monkeypatch, capsys):
    assert main(["new", "shop"]) == 0
    assert main(["new", "shop"]) == 1
    assert "already exists" in capsys.readouterr().err
    done = subprocess.run([sys.executable, "-m", "pytest", "-q"], cwd=project / "shop", capture_output=True, text=True)
    assert done.returncode == 0, done.stdout


def test_run_and_look_at_it(project, capsys):
    (project / "helper.py").write_text("WORD = 'hello'\n")
    (project / "app.py").write_text(
        "from helper import WORD\nfrom surefoot import Agent, Flow, tool\nfrom surefoot.testing import Scripted, call\n"
        "@tool(effect='read')\ndef one() -> int:\n    'One.'\n    return 1\n"
        "bot = Agent(model=Scripted(call('one'), WORD), tools=[one])\n"
        "flow = Flow().step('a', lambda input: input + '!')\n"
    )
    assert main(["run", "app.py", "hi"]) == 1
    assert "--name: bot, flow" in capsys.readouterr().err
    assert main(["run", "app.py", "hi", "--name", "bot"]) == 0
    assert capsys.readouterr() == ("hello\n", "[one]\n")
    assert main(["run", "app.py", "hi", "--name", "flow"]) == 0
    assert capsys.readouterr().out == "hi!\n"
    assert main(["runs"]) == 0
    assert "bot" in capsys.readouterr().out
    assert main(["show", record.list_runs()[1]["id"]]) == 0
    shown = capsys.readouterr().out
    assert "tool_end  one" in shown
    assert "=> hello" in shown
    assert main(["show", "nope"]) == 1
    assert main(["clear"]) == 0
    assert "Deleted 2" in capsys.readouterr().out


@pytest.mark.parametrize(("text", "message"), [(None, "no file"), ("x = 1", "no agent or flow")])
def test_files_without_agents(project, capsys, text, message):
    if text:
        (project / "app.py").write_text(text)
    assert main(["run", "app.py", "hi"]) == 1
    assert message in capsys.readouterr().err


def test_guide_and_version(capsys):
    assert main(["guide"]) == 0
    assert "@tool" in capsys.readouterr().out
    done = subprocess.run([sys.executable, "-m", "surefoot", "--version"], capture_output=True, text=True, check=True)
    assert done.stdout.strip()


def test_a_script_that_ends_at_once_is_still_recorded(project):
    code = "from surefoot import Agent; from surefoot.testing import Scripted; Agent(model=Scripted('x')).run('last')"
    subprocess.run([sys.executable, "-c", code], cwd=project, check=True)
    assert [r["input"] for r in record.list_runs()] == ["last"]


def test_import_is_light():
    code = "import sys, surefoot, surefoot.agent, json; print(json.dumps([m for m in sys.modules]))"
    done = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
    loaded = json.loads(done.stdout)
    assert not {"httpx", "pydantic", "http.server", "anthropic", "openai"} & set(loaded)


@pytest.mark.files_only
def test_a_record_of_the_first_version_still_works(project):
    (project / ".surefoot").mkdir()
    db = sqlite3.connect(project / ".surefoot" / "runs.db")
    columns = "parent, kind, name, env, model, status, started, ended, input, output, tokens_in, tokens_out"
    db.execute(f"create table runs (id text primary key, {columns}, tokens_cached, cost, error)")
    db.execute("insert into runs (id, parent, input) values ('0', '', 'old')")
    db.commit()
    db.close()
    run("new")
    assert [r["input"] for r in record.list_runs()] == ["new", "old"]


def test_many_programs_open_a_new_file_at_once(tmp_path):
    from surefoot.database import open_database

    def open_all(file):
        gate, errors = threading.Barrier(16), []

        def one():
            gate.wait()
            try:
                open_database(file, "create table if not exists a (b);", {"a": {"c": "text"}}).close()
            except Exception as error:
                errors.append(error)

        threads = [threading.Thread(target=one) for _ in range(16)]
        [t.start() for t in threads]
        [t.join() for t in threads]
        return errors

    assert [e for i in range(40) for e in open_all(tmp_path / f"{i}.db")] == []


def test_a_locked_file_is_waited_for(tmp_path, monkeypatch):
    from surefoot import database

    other = sqlite3.connect(tmp_path / "a.db", check_same_thread=False)
    other.execute("begin exclusive")
    timer = threading.Timer(0.3, other.rollback)
    timer.start()
    database.open_database(tmp_path / "a.db", "create table if not exists a (b);").close()
    timer.join()
    other.execute("begin exclusive")
    monkeypatch.setattr(database, "_WAIT", 0.1)
    with pytest.raises(sqlite3.OperationalError, match="locked"):
        database.open_database(tmp_path / "a.db", "create table if not exists c (b);")
    other.close()
