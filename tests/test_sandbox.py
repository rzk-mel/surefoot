"""The wall is only tested with a real engine: SUREFOOT_REAL_SANDBOX=docker. Everything else works with an imitation."""

import asyncio
import os
import shutil
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path

import pytest

from surefoot import Agent, File, Sandbox, SurefootError, sandbox
from surefoot.testing import Scripted, call

REAL = os.environ.get("SUREFOOT_REAL_SANDBOX", "")
real = pytest.mark.skipif(not REAL, reason="needs a real container engine")
imitated = pytest.mark.skipif(bool(REAL) or os.name == "nt", reason="uses an imitated engine")
ENGINE = """#!{python}
import os, subprocess, sys, tempfile
args = sys.argv[1:]
with open({log!r}, "a") as f:
    print(" ".join(args[:6]), "SECRET" if "MY_SECRET" in os.environ else "", file=f)
if args[0] == "run":
    if "broken" in args:
        print("no such runtime", file=sys.stderr)
        sys.exit(125)
    os.chdir(tempfile.mkdtemp())
    code = args[-1].replace("/tmp/said", tempfile.mkdtemp() + "/said")  # other tests have the same /tmp
    os.execv(sys.executable, [sys.executable, "-c", code])
if args[:2] == ["image", "inspect"]:
    sys.exit(args[-1] != "python:3.13-slim")
if args[0] == "pull":
    print("not found")
    sys.exit(1)
"""


@pytest.fixture
def engine(project, monkeypatch):
    if REAL:
        return None
    folder = project / "bin"
    folder.mkdir()
    file, log = folder / "docker", project / "log"
    file.write_text(ENGINE.format(python=sys.executable, log=str(log)))
    file.chmod(0o755)
    monkeypatch.setenv("PATH", str(folder))
    return log


def box(**more):
    return Sandbox(**({"engine": REAL} | more))


pytestmark = pytest.mark.usefixtures("engine")
anywhere = pytest.mark.skipif(not REAL and os.name == "nt", reason="needs an engine")


@anywhere
def test_code_runs_and_gives_files_back():
    ran = box(files=[File(b"1,2\n3,4\n", "data.csv")]).run(
        "import sys\nrows = open('data.csv').read().split()\nprint(len(rows))\n"
        "open('out.txt', 'w').write('done')\nprint('oops', file=sys.stderr)"
    )
    assert (ran.text, ran.ended) == ("2\noops\n", 0)
    assert [(f.name, f.data) for f in ran.files] == [("out.txt", b"done")]


@anywhere
def test_errors_and_too_much_time():
    ran = box().run("print('a')\n1/0")
    assert ran.ended == 1
    assert "ZeroDivisionError" in ran.text
    ran = box(timeout=2).run("import time\nprint('begun', flush=True)\ntime.sleep(60)")
    assert (ran.ended, ran.text) == (None, "begun\n")


@anywhere
def test_an_agent_uses_it():
    model = Scripted(call("run_python", code="print(6 * 7)\nopen('a.txt', 'w').write('x')"),
                     call("run_python", code="print('x' * 50)"), call("run_python", code="pass"), "42")  # fmt: skip
    result = Agent(model=model, tools=[box(most=30)]).run("6 * 7?")
    said = [m["text"] for m in result.messages if m["role"] == "tool"]
    assert said[0] == "42\n[new files: a.txt]"
    assert said[1] == "x" * 30 + "\n[cut]"
    assert said[2] == "[it printed nothing]"
    assert [f.name for f in result.files] == ["a.txt"]
    assert "no internet" in model.requests[0].tools[0].description


def test_with_a_network_it_asks_first():
    assert box().as_tool().ask is False
    made = box(network=True).as_tool()
    assert made.ask
    assert made.outside


@imitated
def test_the_command_takes_everything_away(engine, monkeypatch):
    monkeypatch.setenv("MY_SECRET", "x")
    box().run("pass")
    assert "SECRET" not in engine.read_text()
    command = box(runtime="runsc").command("n")
    for wanted in ("--network none", "--read-only", "--cap-drop ALL", "--security-opt no-new-privileges",
                   "--user 65534:65534", "--memory 512m --memory-swap 512m", "--pids-limit 128",
                   "--runtime runsc"):  # fmt: skip
        assert wanted in " ".join(command)
    assert not {"-v", "--volume", "--mount", "--privileged"} & set(command)


@imitated
def test_problems_with_the_engine(engine, monkeypatch):
    with pytest.raises(SurefootError, match="cannot get the image nothing: not found"):
        box(image="nothing").run("x")
    with pytest.raises(SurefootError, match="could not start: no such runtime"):
        box(runtime="broken").run("x")
    monkeypatch.setenv("PATH", "")
    with pytest.raises(SurefootError, match="needs Docker or Podman"):
        box().run("x")


@imitated
def test_an_answer_that_was_forged_or_is_missing():
    parent = "import os, signal\n"
    ran = box().run(parent + "os.kill(os.getppid(), signal.SIGKILL)")
    assert "broke off" in ran.text


def test_wrong_use():
    for wrong in ({"memory": "lots"}, {"disk": "-1"}, {"image": "--privileged"}, {"image": "a b"}, {"engine": "rkt"},
                  {"runtime": "-x"}):  # fmt: skip
        with pytest.raises(SurefootError):
            Sandbox(**wrong)


# -- the containers of `surefoot docker` ------------------------------------

unix = pytest.mark.skipif(os.name == "nt", reason="needs sockets of Unix")
BOX = """
import sys, surefoot.box as b
b._LONG = 0.5
b.serve(sys.argv[1], sys.argv[2], b.INSIDE.replace("/tmp/said", sys.argv[2] + "/tmp/said"))
"""


@pytest.fixture
def boxes(tmp_path, monkeypatch):
    """Two boxes, each of which is started again when it ends, as Docker does it."""
    folder = Path(tempfile.mkdtemp(dir="/tmp"))  # a socket cannot have a long path
    folder.chmod(0o700)
    monkeypatch.setenv("SUREFOOT_SANDBOX", str(folder))
    over, now, env = threading.Event(), {}, dict(os.environ)  # tests change it at the same moment

    def keep(n):
        while not over.is_set():
            home = Path(tempfile.mkdtemp(dir="/tmp"))
            (home / "tmp").mkdir()
            [f.chmod(0o777) for f in (home, home / "tmp")]
            now[n] = subprocess.Popen([sys.executable, "-c", BOX, str(folder), str(home)], env=env)
            now[n].wait()
            shutil.rmtree(home, ignore_errors=True)

    threads = [threading.Thread(target=keep, args=(n,)) for n in range(2)]
    [t.start() for t in threads]
    yield folder, now
    over.set()
    while any(t.is_alive() for t in threads):
        [p.kill() for p in list(now.values())]
        time.sleep(0.05)
    shutil.rmtree(folder)


@unix
def test_boxes_run_code(boxes, monkeypatch):
    monkeypatch.setenv("MY_SECRET", "hidden-value")
    ran = Sandbox(files=[File(b"1,2", "data.csv")]).run(
        "import os\nprint(open('data.csv').read(), 'MY_SECRET' in os.environ)\nopen('out.txt', 'w').write('done')"
    )
    assert (ran.text, ran.ended, [(f.name, f.data) for f in ran.files]) == ("1,2 False\n", 0, [("out.txt", b"done")])
    assert "ZeroDivisionError" in Sandbox().run("1/0").text
    ran = Sandbox(timeout=1).run("import time\nprint('begun', flush=True)\ntime.sleep(60)")
    assert (ran.ended, ran.text) == (None, "begun\n")
    assert len(Sandbox().run("print('x' * 100_000)").text) <= 20_001


@unix
def test_more_code_than_boxes(boxes):
    async def go():
        return await asyncio.gather(*(Sandbox().arun(f"print({n})") for n in range(14)))

    assert [r.text for r in asyncio.run(go())] == [f"{n}\n" for n in range(14)]


@unix
def test_a_box_that_dies(boxes, monkeypatch):
    folder, now = boxes
    ran = Sandbox().run("import os, signal\nos.kill(os.getppid(), signal.SIGKILL)")
    assert ran.text.startswith("[it")
    for process in list(now.values()):
        process.kill()  # what is left of them in the folder is no box
    assert Sandbox().run("print(1)").text == "1\n"
    monkeypatch.setattr(sandbox, "_PATIENCE", 0.3)
    monkeypatch.setenv("SUREFOOT_SANDBOX", str(folder / "nothing"))
    with pytest.raises(SurefootError, match="No sandbox container is free"):
        Sandbox().run("print(1)")


@unix
def test_who_does_not_wait_any_more_ends_the_code(boxes, project):
    async def go():
        code = f"import time\ntime.sleep(3)\nopen({str(project / 'late')!r}, 'w').write('x')"
        task = asyncio.create_task(Sandbox().arun(code))
        await asyncio.sleep(1.5)
        task.cancel()
        await asyncio.wait([task])
        await asyncio.sleep(3)

    asyncio.run(go())
    assert not (project / "late").exists()


@unix
def test_what_a_box_does_not_have(boxes, monkeypatch):
    with pytest.raises(SurefootError, match="have no network"):
        Sandbox(network=True).run("print(1)")
    monkeypatch.setattr(sandbox, "_told", False)
    with pytest.warns(UserWarning, match="image, memory of Sandbox"):
        Sandbox(image="mine", memory="1g").run("print(1)")


@pytest.mark.skipif(os.name == "nt" or os.getuid() != 0, reason="needs to be root, as in the container")
def test_the_code_cannot_reach_the_folder_of_the_boxes(boxes):
    folder, _ = boxes
    ran = Sandbox().run(f"import os\nprint(os.getuid(), os.getgroups())\nos.listdir({str(folder)!r})")
    assert ran.text.startswith("65534 []")
    assert "PermissionError" in ran.text


# -- the wall --------------------------------------------------------------


@real
@pytest.mark.parametrize(
    ("code", "said"),
    [
        ("import socket\nsocket.create_connection(('1.1.1.1', 53), 3)", "unreachable"),
        ("import urllib.request\nurllib.request.urlopen('http://169.254.169.254/', timeout=3)", "Error"),
        ("open('/etc/x', 'w')", "Read-only file system"),
        ("import os\nos.setuid(0)", "not permitted"),
        ("import ctypes, os\nctypes.CDLL(None, use_errno=True).mount(b'x', b'/work', b'tmpfs', 0, None)"
         "\nraise OSError(ctypes.get_errno(), os.strerror(ctypes.get_errno()))", "not permitted"),
        ("f = open('big', 'wb')\nwhile True: f.write(b'0' * 1_000_000)", "No space left"),
    ],
)  # fmt: skip
def test_what_is_not_possible(code, said):
    ran = box().run(code)
    assert ran.ended == 1
    assert said in ran.text


@real
def test_it_sees_nothing_of_this_computer(monkeypatch):
    monkeypatch.setenv("MY_SECRET", "hidden-value")
    ran = box().run(
        "import os\nprint(dict(os.environ))\n"
        "print(os.getuid(), os.getpid() < 50, os.path.exists('/var/run/docker.sock'))\n"
        "print(open('/proc/self/status').read())"
    )
    assert "hidden-value" not in ran.text
    assert "65534 True False" in ran.text
    assert "CapEff:\t0000000000000000" in ran.text
    assert "NoNewPrivs:\t1" in ran.text


@real
def test_too_much_memory_and_too_many_processes():
    ran = box(memory="64m").run("x = bytearray(500_000_000)\nprint('made it')")
    assert ran.ended != 0
    assert "made it" not in ran.text
    ran = box(timeout=20).run("import os, time\nn = 0\n"
                              "try:\n  while True:\n    if os.fork() == 0: time.sleep(30)\n    n += 1\n"
                              "except OSError: print('stopped at', n < 128)\nos._exit(0)")  # fmt: skip
    assert "stopped at True" in ran.text


@real
def test_nothing_stays_behind():
    ran = box(timeout=1).run("import signal, time\nsignal.signal(signal.SIGTERM, signal.SIG_IGN)\ntime.sleep(100)")
    assert ran.ended is None
    left = subprocess.run([REAL, "ps", "-a", "--format", "{{.Names}}"], capture_output=True, text=True, check=True)
    assert "surefoot-" not in left.stdout


@real
def test_the_output_cannot_fill_the_memory_here():
    ran = box(timeout=10).run(
        "import os\nfd = os.open('/proc/1/fd/1', os.O_WRONLY)\nwhile True: os.write(fd, b'x' * 65536)"
    )
    assert len(ran.text) < 1000
