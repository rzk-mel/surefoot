"""The program of a sandbox container that `surefoot docker` makes. It needs nothing but Python.

One container runs the code of one request and ends, and Docker starts it again, empty. It has no network: the code
comes through a socket in a folder that it shares with the server. The code runs as another user, who cannot look into
that folder.
"""

import contextlib
import json
import os
import select
import signal
import socket
import subprocess
import sys
import time
from typing import Any

# Runs inside. It gets the code and the files as JSON, and gives back what was printed and what is new.
INSIDE = """
import base64, json, os, subprocess, sys
given = json.load(sys.stdin)
for name, data in given["files"].items():
    with open(name, "wb") as f:
        f.write(base64.b64decode(data))
with open("main.py", "w", encoding="utf-8") as f:
    f.write(given["code"])
def look():
    return {n: (s.st_size, s.st_mtime_ns) for n in os.listdir(".") if os.path.isfile(n) and not os.path.islink(n)
            for s in [os.stat(n)]}
before, ended = look(), None
with open("/tmp/said", "wb") as out:
    try:
        ended = subprocess.run([sys.executable, "-u", "main.py"], stdout=out, stderr=out, stdin=subprocess.DEVNULL,
                               timeout=given["seconds"]).returncode
    except subprocess.TimeoutExpired:
        pass
with open("/tmp/said", "rb") as f:
    said = f.read(given["most"] + 1)
files, room = {}, given["room"]
for name, about in sorted(look().items()):
    if name != "main.py" and before.get(name) != about and about[0] <= room:
        room -= about[0]
        with open(name, "rb") as f:
            files[name] = base64.b64encode(f.read()).decode()
json.dump({"said": said.decode("utf-8", "replace"), "ended": ended, "files": files}, sys.stdout)
"""
NOBODY = 65534
_MOST_INPUT = 200_000_000
_OFTEN = 5  # Docker waits longer and longer for a container that ends quickly, until one has lived for 10 seconds
_LONG = 10.5


def serve(folder: str, home: str = "/work", inside: str = INSIDE) -> None:
    """Wait for one request, answer it, and end."""
    began, name = time.monotonic(), os.urandom(6).hex()  # short, because the path of a socket has to be
    hidden, path = os.path.join(folder, f".{name}"), os.path.join(folder, f"{name}.sock")
    door = socket.socket(socket.AF_UNIX)
    door.bind(hidden)
    os.chmod(hidden, 0o660)
    door.listen(1)
    os.rename(hidden, path)  # now it can be found
    try:
        talk, _ = door.accept()
    finally:
        with contextlib.suppress(FileNotFoundError):
            os.unlink(path)
        door.close()
    with talk, contextlib.suppress(OSError, ValueError):
        talk.settimeout(60)
        talk.sendall(b"ready\n")
        _answer(talk, home, inside)
    _rest(folder, time.monotonic() - began)


def _rest(folder: str, lived: float) -> None:
    notes, count = os.path.join(folder, f".{socket.gethostname()}.count"), 0
    with contextlib.suppress(OSError, ValueError), open(notes, encoding="utf-8") as file:
        count = int(file.read())
    count = 0 if lived >= _LONG else count + 1
    if count >= _OFTEN:
        time.sleep(_LONG - lived)
        count = 0
    with contextlib.suppress(OSError), open(notes, "w", encoding="utf-8") as file:
        file.write(str(count))


def _answer(talk: socket.socket, home: str, inside: str) -> None:
    with talk.makefile("rb") as source:
        size = int(source.readline(20))
        if not 0 < size <= _MOST_INPUT:
            return
        given = source.read(size)
    if len(given) < size:
        return
    asked = json.loads(given)
    most, until = 2 * asked["room"] + 8 * asked["most"], time.monotonic() + asked["seconds"] + 10
    other: dict[str, Any] = {"user": NOBODY, "group": NOBODY, "extra_groups": []} if os.getuid() == 0 else {}
    child = subprocess.Popen(  # noqa: S603  this is what it is for
        [sys.executable, "-c", inside], stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
        cwd=home, start_new_session=True, env={"PATH": os.environ.get("PATH", ""), "HOME": home,
                                               "PYTHONDONTWRITEBYTECODE": "1"}, **other)  # fmt: skip
    assert child.stdin and child.stdout  # noqa: S101, PT018
    try:
        with contextlib.suppress(BrokenPipeError):
            child.stdin.write(given)
            child.stdin.close()
        said, over = bytearray(), False
        while not over:
            over = child.poll() is not None  # then only what is there already, because others may hold the pipe
            pipes: list[Any] = [child.stdout, talk]
            ready, _, _ = select.select(pipes, [], [], 0 if over else 0.2)
            if child.stdout in ready and (part := os.read(child.stdout.fileno(), 65_536)):
                said += part[: max(0, most - len(said))]
                over = False
            elif child.stdout in ready:
                child.wait(5)
                break
            if talk in ready and not talk.recv(1):
                return  # nobody waits for it any more
            if time.monotonic() > until:
                talk.sendall(b'{"ended": null}\n')
                return
    finally:
        with contextlib.suppress(OSError):
            os.killpg(child.pid, signal.SIGKILL)
        child.wait()
    talk.sendall(json.dumps({"ended": child.returncode}).encode() + b"\n" + bytes(said))


if __name__ == "__main__":
    serve(sys.argv[1])
