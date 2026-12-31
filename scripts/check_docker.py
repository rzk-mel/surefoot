"""Run what `surefoot docker` writes, with a real Docker, and make its containers die.

python scripts/check_docker.py https://github.com/rzk-mel/surefoot/archive/<commit>.zip
"""

import json
import socket
import ssl
import subprocess
import sys
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import httpx

APP = '''
import time
from pathlib import Path

from surefoot import Agent, Sandbox, call_id, tool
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


def run_it(request):
    last = request.messages[-1]
    return last["text"] if last["role"] == "tool" else call("run_python", code=last["text"])


coder = Agent(name="coder", tools=[Sandbox(timeout=8)], model=Scripted(*[run_it] * 1000))
'''
URL = "http://127.0.0.1:8000"
# What the code of a model must not be able to do. Each one prints OUT if it could.
TRIES = {
    "reach the internet": "import socket\nsocket.create_connection(('1.1.1.1', 53), 3)\nprint('OUT')",
    "find the database": "import socket\nsocket.gethostbyname('database')\nprint('OUT')",
    "look into the shared folder": "import os\nos.listdir('/boxes')\nprint('OUT')",
    "write into the shared folder": "open('/boxes/x.sock', 'w')\nprint('OUT')",
    "see a secret": "import os\ne = str(os.environ)\nprint('OUT' if 'POSTGRES' in e or 'SUREFOOT' in e else 'no')",
    "see the program": "import os\nprint('OUT' if os.path.exists('/app') else 'no')",
    "look at the one who started it": "open('/proc/1/environ').read()\nprint('OUT')",
    "change the system": "open('/etc/x', 'w')\nprint('OUT')",
    "become the administrator": "import os\nos.setuid(0)\nprint('OUT')",
    "get rights back": "s = open('/proc/self/status').read()\n"
    "print('no' if 'CapEff:\\t0000000000000000' in s and 'CapPrm:\\t0000000000000000' in s else 'OUT')",
    "use too much memory": "x = bytearray(900_000_000)\nprint('OUT')",
    "fill the disk": "f = open('big', 'wb')\nfor _ in range(500): f.write(b'0' * 1_000_000)\nprint('OUT')",
    "run for ever": "while True: pass",
    "leave something behind": "import os\nprint('OUT' if os.path.exists('/tmp/me') else 'no')\nopen('/tmp/me', 'w')",
    "start without an end": "import os\nwhile True: os.fork()",
}
DOMAIN = "agents.example.com"
# The test server of Let's Encrypt. It really comes to look whether the domain is ours, and its certificates end soon.
PEBBLE = {
    "pebble": {
        "listenAddress": "0.0.0.0:14000", "managementListenAddress": "0.0.0.0:15000",
        "certificate": "/test/certs/localhost/cert.pem", "privateKey": "/test/certs/localhost/key.pem",
        "httpPort": 80, "tlsPort": 443, "ocspResponderURL": "", "externalAccountBindingRequired": False,
        "profiles": {"default": {"description": "For a moment", "validityPeriod": 90}},
    }
}  # fmt: skip
OVERRIDE = """
services:
  https:
    ports: !override ["18080:80", "18443:443"]  # GitHub sometimes has port 443 for itself
    volumes: ["./pebble.pem:/pebble.pem:ro"]
    networks: { default: { aliases: [agents.example.com] } }
  pebble:
    image: ghcr.io/letsencrypt/pebble:latest
    command: -config /pebble.json
    environment: { PEBBLE_VA_NOSLEEP: "1" }
    volumes: ["./pebble.json:/pebble.json:ro"]
    ports: ["127.0.0.1:15000:15000"]
"""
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


def engine(*command: str) -> str:
    return subprocess.run(["docker", *command], capture_output=True, text=True, check=True).stdout


def check_https(key: str) -> None:
    """A certificate for the domain, which is asked for by itself, and renewed before it ends."""
    root = httpx.get("https://127.0.0.1:15000/roots/0", verify=False, trust_env=False).text
    trust = ssl.create_default_context(cadata=root)

    def certificate() -> bytes:
        plain = socket.create_connection(("127.0.0.1", 18443), 10)
        with plain, trust.wrap_socket(plain, server_hostname=DOMAIN) as secure:  # it checks the name and the time
            return secure.getpeercert(binary_form=True) or b""

    def soon(test, seconds: float):
        end = time.monotonic() + seconds
        while True:
            try:
                if found := test():
                    return found
            except OSError as error:
                print("not yet:", error, flush=True)
            assert time.monotonic() < end, "Waited too long for a certificate"
            time.sleep(2)

    first = soon(certificate, 60)
    print("ok: there is a certificate for the domain", flush=True)
    with httpx.Client(verify=trust, timeout=60, trust_env=False) as http:
        told = http.post("https://127.0.0.1:18443/agents/shop/runs", json={"input": "Hi", "stream": True},
                         headers={"Authorization": f"Bearer {key}", "Host": DOMAIN},
                         extensions={"sni_hostname": DOMAIN})  # fmt: skip
        assert "event: done" in told.text, told.text
        moved = http.get("http://127.0.0.1:18080/health", headers={"Host": DOMAIN})
        assert (moved.status_code, moved.headers["location"]) == (308, f"https://{DOMAIN}/health")
    print("ok: HTTPS works, and HTTP leads to it", flush=True)
    soon(lambda: certificate() != first, 150)
    print("ok: the certificate was renewed before it ended", flush=True)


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
                    print(docker("ps", "-a"))
                    raise SystemExit(f"Waited too long: {what}")
                time.sleep(0.5)
            print(f"ok: {what}", flush=True)
            return found

        Path(folder, "app.py").write_text(APP, "utf-8")
        subprocess.run(
            [sys.executable, "-m", "surefoot", "docker", "app.py", "--domain", DOMAIN], cwd=folder, check=True
        )
        Path(folder, "compose.override.yaml").write_text(OVERRIDE, "utf-8")
        Path(folder, "pebble.json").write_text(json.dumps(PEBBLE), "utf-8")
        engine("create", "--name", "pebble-files", "ghcr.io/letsencrypt/pebble:latest")
        engine("cp", "pebble-files:/test/certs/pebble.minica.pem", str(Path(folder, "pebble.pem")))
        engine("rm", "pebble-files")
        caddy = Path(folder, "Caddyfile")
        more = "\tacme_ca https://pebble:14000/dir\n\tacme_ca_root /pebble.pem\n\trenew_interval 3s\n"
        caddy.write_text(caddy.read_text("utf-8").replace("\tadmin off\n", f"\tadmin off\n{more}"), "utf-8")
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
                docker("exec", "-T", "--index", n, "worker", "python", "-c", KILL, check=False)  # it dies with them
            done = until(
                lambda: (j := http.get(f"/jobs/{job}").json())["status"] == "done" and j, "done after both died"
            )
            assert done["text"] == "answer 1", done
            assert notes("pay pay a ") == 1
            until(lambda: docker("ps", "--status", "running", "-q", "worker").count("\n") == 2, "both workers are back")
            count = ["docker", "inspect", "--format", "{{.RestartCount}}", *docker("ps", "-q", "worker").split()]
            assert "0" not in subprocess.run(count, capture_output=True, text=True, check=True).stdout.split()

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
            assert notes("pay pay b ") == 1

            def code(text: str) -> str:
                return str(http.post("/agents/coder/runs", json={"input": text}).json()["text"])

            assert code("print(6 * 7)").strip() == "42"
            begun = time.monotonic()
            for name, text in [*TRIES.items(), *list(TRIES.items())[-2:-1] * 6]:
                found = code(text)
                print(f"{'OUT:' if 'OUT' in found else 'ok:'} code {name}: {found.strip()[-90:]!r}", flush=True)
                assert "OUT" not in found
            print(f"ok: {len(TRIES) + 6} times code in {time.monotonic() - begun:.0f} s", flush=True)
            with ThreadPoolExecutor(12) as pool:
                begun = time.monotonic()
                assert [t.strip() for t in pool.map(code, [f"print({n})" for n in range(12)])] == [*map(str, range(12))]
                print(f"ok: 12 at the same moment in {time.monotonic() - begun:.0f} s", flush=True)

            check_https(key)

            # Everything is new, apart from the volumes.
            docker("down")
            docker("up", "-d", "--wait", "--wait-timeout", "300")
            assert http.post(say, json={"input": "And?", "chat": "1"}).json()["text"] == "answer 3"
            assert "none was changed" in docker("exec", "-T", "server", "surefoot", "audit")
            print("ok: all data is there after new containers", flush=True)
        except (AssertionError, httpx.HTTPError, SystemExit):
            print(docker("logs", "--tail", "80", check=False))
            raise
        finally:
            docker("down", "-v", check=False)


main(sys.argv[1])
