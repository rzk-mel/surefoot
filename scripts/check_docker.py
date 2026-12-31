"""Run what `surefoot docker` writes, with a real Docker, and make its containers die.

python scripts/check_docker.py https://github.com/rzk-mel/surefoot/archive/<commit>.zip
"""

import subprocess
import sys
import tempfile
import time
from pathlib import Path

import httpx

APP = '''
import time
from pathlib import Path

from surefoot import Agent, call_id, tool
from surefoot.testing import Scripted, call

NOTES = Path(".surefoot/notes.txt")  # a volume, so that all containers see it


def note(text):
    with NOTES.open("a") as file:
        file.write(text + "\\n")


@tool(ask=False)
def pay(to: str) -> str:
    """Pay somebody."""
    note(f"pay {to} {call_id()}")
    return "paid"


@tool(effect="read")
def wait(seconds: int) -> str:
    """Wait."""
    note("wait")
    time.sleep(seconds)
    return "waited"


def answer(request):
    asked = [m["text"] for m in request.messages if m["role"] == "user"]
    done = sum(m["role"] == "tool" for m in request.messages)
    if "pay" in asked[-1] and done < 2:
        return call("wait", seconds=8) if done else call("pay", to=asked[-1])
    return f"answer {len(asked)}"


agent = Agent(name="shop", tools=[pay, wait], model=Scripted(*[answer] * 1000), durable=True)
'''
URL = "http://127.0.0.1:8000"
KILL = """
import os, signal
for p in filter(str.isdigit, os.listdir("/proc")):
    try:
        line = open(f"/proc/{p}/cmdline").read()
    except OSError:
        continue
    if "surefoot" in line and int(p) not in (1, os.getpid()):
        os.kill(int(p), signal.SIGKILL)
"""


def main(package: str) -> None:
    with tempfile.TemporaryDirectory() as folder:

        def docker(*command: str, check: bool = True) -> str:
            made = subprocess.run(["docker", "compose", *command], cwd=folder, capture_output=True, text=True)
            if check and made.returncode:
                raise SystemExit(f"{command}\n{made.stdout}\n{made.stderr}")
            return made.stdout

        def notes(what: str) -> int:
            text = docker(
                "run", "--rm", "--no-deps", "-T", "worker", "sh", "-c", "cat .surefoot/notes.txt 2>/dev/null || true"
            )
            return sum(line.startswith(what) for line in text.splitlines())

        def until(test, what: str, seconds: float = 150):
            end = time.monotonic() + seconds
            while not (found := test()):
                if time.monotonic() > end:
                    print(docker("ps", "-a"), docker("logs", "--tail", "60"))
                    raise SystemExit(f"Waited too long: {what}")
                time.sleep(0.5)
            print(f"ok: {what}", flush=True)
            return found

        Path(folder, "app.py").write_text(APP, "utf-8")
        subprocess.run([sys.executable, "-m", "surefoot", "docker", "app.py"], cwd=folder, check=True)
        needs = Path(folder, "requirements.txt")
        text = needs.read_text("utf-8")
        needs.write_text(f"{text.partition(' @ ')[0]} @ {package}\n", "utf-8")
        try:
            docker("up", "-d", "--build", "--wait", "--wait-timeout", "300")
            print("ok: all containers are up", flush=True)
            secrets = docker("run", "--rm", "--no-deps", "-T", "worker", "sh", "-c", "id -u; ls -a /app")
            assert secrets.split()[0] == "10001", secrets
            assert ".env" not in secrets.split(), secrets
            key = docker("exec", "-T", "server", "surefoot", "key", "add", "ani").strip()
            http = httpx.Client(base_url=URL, headers={"Authorization": f"Bearer {key}"}, timeout=120, trust_env=False)
            assert httpx.get(f"{URL}/agents", trust_env=False).status_code == 401
            say = "/agents/shop/runs"
            assert http.post(say, json={"input": "Hi", "chat": "1"}).json()["text"] == "answer 1"

            job = http.post("/agents/shop/jobs", json={"input": "pay a", "key": "a"}).json()["id"]
            until(lambda: notes("wait") == 1, "a worker is in the middle of a job")
            for n in ("1", "2"):
                docker("exec", "-T", "--index", n, "worker", "python", "-c", KILL)
            done = until(
                lambda: (j := http.get(f"/jobs/{job}").json())["status"] == "done" and j, "done after both died"
            )
            assert done["text"] == "answer 1", done
            assert notes("pay a ") == 1
            until(lambda: docker("ps", "--status", "running", "-q", "worker").count("\n") == 2, "both workers are back")

            # A new version while somebody waits for an answer.
            before = notes("wait")
            headers = ["-H", f"Authorization: Bearer {key}", "-H", "Content-Type: application/json"]
            curl = ["curl", "-s", *headers, "-d", '{"input": "pay b", "chat": "1"}', URL + say]
            with subprocess.Popen(curl, stdout=subprocess.PIPE, text=True) as asking:
                until(lambda: notes("wait") > before, "the server is in the middle of a run")
                docker("restart", "server")
                print("the one who asked got:", asking.communicate()[0])

            def said() -> int:
                try:
                    return len(http.get("/agents/shop/chats/1").json()["messages"])
                except httpx.HTTPError:
                    return 0

            until(lambda: said() == 4, "the answer is in the chat")
            assert notes("pay b ") == 1

            # Everything is new, apart from the volumes.
            docker("down")
            docker("up", "-d", "--wait", "--wait-timeout", "300")
            assert http.post(say, json={"input": "And?", "chat": "1"}).json()["text"] == "answer 3"
            assert "none was changed" in docker("exec", "-T", "server", "surefoot", "audit")
            print("ok: all data is there after new containers", flush=True)
        except (AssertionError, httpx.HTTPError):
            print(docker("logs", "--tail", "80", check=False))
            raise
        finally:
            docker("down", "-v", check=False)


main(sys.argv[1])
