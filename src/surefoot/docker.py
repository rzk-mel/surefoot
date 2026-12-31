"""`surefoot docker`: the files that run your agents in containers, with a worker and Postgres."""

from __future__ import annotations

import re
import secrets
import tomllib
from pathlib import Path

from .errors import SurefootError

_DOCKERFILE = """\
FROM python:3.14-slim
ENV PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
WORKDIR /app
# Nothing in here runs as root. The folders are for volumes.
RUN groupadd --gid 10001 app && useradd --uid 10001 --gid 10001 --create-home app \\
  && mkdir -p /app/.surefoot /marks /boxes && chown app /app/.surefoot /marks \\
  && chgrp app /boxes && chmod 2770 /boxes
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY . .
USER app
EXPOSE 8000
HEALTHCHECK --interval=10s --timeout=6s --start-period=30s \\
  CMD ["python", "-c", "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/ready', timeout=5)"]
CMD ["surefoot", "serve", "FILE", "--host", "0.0.0.0", "--port", "8000"]
"""

_COMPOSE = """\
# Start:        docker compose up -d --build
# A key:        docker compose exec server surefoot key add ani
# What happens: docker compose logs -f
x-surefoot: &surefoot
  build: .
  image: surefoot-app
  init: true
  restart: always            # after a crash, and when the computer starts again
  stop_grace_period: 40s     # tools at work may finish, the rest goes on in the next container
  env_file: .env
  environment:
    SUREFOOT_ENV: production
    SUREFOOT_DATABASE: postgresql://surefoot:${POSTGRES_PASSWORD:?is missing in .env}@database:5432/surefoot
    SUREFOOT_MARKS: /marks
@BOX_PLACE@  volumes:
    - files:/app/.surefoot
    - marks:/marks
@BOX_FOLDER@  cap_drop: [ALL]
  security_opt: ["no-new-privileges:true"]
  depends_on:
    database: { condition: service_healthy }

services:
  server:
    <<: *surefoot
    # Only this computer can reach it. Others need HTTPS: surefoot docker FILE --domain agents.example.com
    ports: ["127.0.0.1:8000:8000"]

  worker:                    # does the jobs of later() and every()
    <<: *surefoot
    command: ["surefoot", "work", "FILE"]
    healthcheck: { disable: true }
    deploy: { replicas: 2 }  # if one dies, the other one goes on at once

@HTTPS@@SANDBOX@  database:                  # delete it if your cloud has a Postgres, and change SUREFOOT_DATABASE
    image: postgres:18
    restart: always
    environment:
      POSTGRES_USER: surefoot
      POSTGRES_PASSWORD: ${POSTGRES_PASSWORD:?is missing in .env}
    volumes: ["database:/var/lib/postgresql"]
    healthcheck:
      test: ["CMD", "pg_isready", "-U", "surefoot", "-h", "127.0.0.1"]
      interval: 2s
      timeout: 5s
      retries: 60

volumes: { database: {}, files: {}, marks: {}@MORE@ }
"""

_HTTPS = """\
  https:                     # gets a certificate by itself, and renews it
    image: caddy:2
    restart: always
    ports: ["80:80", "443:443"]
    volumes: ["./Caddyfile:/etc/caddy/Caddyfile:ro", "certificates:/data", "caddy:/config"]
    read_only: true
    cap_drop: [ALL]
    cap_add: [NET_BIND_SERVICE]
    security_opt: ["no-new-privileges:true"]

"""

_CADDYFILE = """\
# Who may come in from outside, and where they get to. All about it: https://caddyserver.com/docs/caddyfile
{
	admin off
}

DOMAIN {
	reverse_proxy server:8000
}
"""

_SANDBOX = """\
  sandbox:                   # runs the code that a model has written. Each container runs one, and starts again empty
    build: ./sandbox
    image: surefoot-sandbox
    init: true
    restart: always
    stop_grace_period: 1s
    network_mode: none       # it can reach nothing, also not the server or the database
    read_only: true
    ipc: none
    tmpfs:
      - /work:mode=1777,size=64m,nosuid,nodev
      - /tmp:mode=1777,size=64m,nosuid,nodev,noexec
    volumes: ["boxes:/boxes"]
    cap_drop: [ALL]
    cap_add: [SETUID, SETGID, KILL]  # to become a user without any rights before the code runs
    security_opt: ["no-new-privileges:true"]
    logging: { driver: none }
    # runtime: runsc         # gVisor, a stronger wall, if it is installed. For code of strangers
    memswap_limit: 512m      # the same as memory below, or the code could use the swap, too
    deploy:
      replicas: 4            # so many at the same moment, the others wait
      resources: { limits: { memory: 512m, cpus: "1", pids: 128 } }

"""

_SANDBOX_IMAGE = """\
FROM python:3.14-slim
# What the code may import, such as pandas and matplotlib. It cannot install anything by itself.
# RUN pip install --no-cache-dir pandas matplotlib
RUN mkdir /boxes && chgrp 10001 /boxes && chmod 2770 /boxes
COPY box.py /box.py
WORKDIR /work
CMD ["python", "-I", "/box.py", "/boxes"]
"""

_REQUIREMENTS = """\
# For a fixed version, put a commit in the place of refs/heads/main.
surefoot[server,postgres,login,slack] @ https://github.com/rzk-mel/surefoot/archive/refs/heads/main.zip
"""

_ENV = """\
# Secrets. This file must not get into git or into an image.
# Fill in the one of your model, and remove the #:
# ANTHROPIC_API_KEY=
# OPENAI_API_KEY=
# GEMINI_API_KEY=

# Made for you. Keep a copy somewhere safe: without them, nobody can open the data again.
POSTGRES_PASSWORD={}
SUREFOOT_SECRET={}
SUREFOOT_LOGIN_KEY={}
"""

_HIDDEN = [".env", ".env.*", ".surefoot", ".git", ".venv", "__pycache__", "*.pyc"]


def _uses_sandbox(folder: Path) -> bool:
    """Whether any file of the project seems to use it."""
    files = [f for f in folder.rglob("*.py") if not any(p[0] == "." for p in f.relative_to(folder).parts)]
    return any(re.search(rb"\bSandbox\(", f.read_bytes()) for f in files[:5000])


def write(file: Path, domain: str = "", sandbox: bool = False) -> list[str]:
    """Write the files next to the program, and leave alone what is there. Returns what to tell."""
    if domain and not re.fullmatch(r"localhost|([a-z0-9]([a-z0-9-]*[a-z0-9])?\.)+[a-z][a-z0-9-]*", domain):
        raise SurefootError(f"{domain!r} is not a domain, such as agents.example.com.")
    if not file.is_file():
        raise SurefootError(f"{file} does not exist.")
    if not all(c.isalnum() or c in "._-" for c in file.name):
        raise SurefootError(f"Give {file.name!r} a name of letters, digits, _ and -.")
    folder, told = file.parent, []
    settings = folder / "surefoot.toml"
    has_production = settings.is_file() and "production" in tomllib.loads(settings.read_text("utf-8"))
    compose = _COMPOSE if has_production else _COMPOSE.replace("    SUREFOOT_ENV: production\n", "")
    sandbox = sandbox or _uses_sandbox(folder)
    for place, text in {
        "HTTPS": _HTTPS if domain else "",
        "SANDBOX": _SANDBOX if sandbox else "",
        "BOX_PLACE": "    SUREFOOT_SANDBOX: /boxes\n" if sandbox else "",
        "BOX_FOLDER": "    - boxes:/boxes\n" if sandbox else "",
        "MORE": (", certificates: {}, caddy: {}" if domain else "") + (", boxes: {}" if sandbox else ""),
    }.items():
        compose = compose.replace(f"@{place}@", text)
    wanted = {
        "Dockerfile": _DOCKERFILE.replace('"FILE"', f'"{file.name}"'),
        "compose.yaml": compose.replace('"FILE"', f'"{file.name}"'),
        ".dockerignore": "\n".join(_HIDDEN) + "\n",
        "requirements.txt": _REQUIREMENTS,
    }
    if domain:
        wanted["Caddyfile"] = _CADDYFILE.replace("DOMAIN", domain)
    if sandbox:
        wanted["sandbox/Dockerfile"] = _SANDBOX_IMAGE
        wanted["sandbox/box.py"] = Path(__file__).with_name("box.py").read_text("utf-8")
        (folder / "sandbox").mkdir(exist_ok=True)
    for name, text in wanted.items():
        if (folder / name).exists():
            told.append(f"{name:<20} was there, and stays as it is")
            if name == "compose.yaml" and (sandbox or domain):
                told.append("  For new parts in it, give it another name, run this again, and compare the two.")
        else:
            (folder / name).write_text(text, "utf-8")
            (folder / name).chmod(0o644)  # Caddy has no right to read what is only for its owner
            told.append(f"{name:<20} written")
    env = folder / ".env"
    if env.exists():
        told.append(".env                 was there, and stays as it is")
    else:
        env.touch(mode=0o600)
        env.write_text(_ENV.format(*(secrets.token_hex(32) for _ in range(3))), "utf-8")
        told.append(".env                 written, with new secrets. Put the key of your model there.")
    for name in (".gitignore", ".dockerignore"):
        rules = folder / name
        lines = rules.read_text("utf-8").splitlines() if rules.exists() else []
        if ".env" not in (line.strip().strip("/") for line in lines):
            rules.write_text("\n".join([*lines, ".env"]) + "\n", "utf-8")
    if domain and domain != "localhost":
        told.append(f"Let {domain} point to the computer that runs this, and open its ports 80 and 443.")
    needed = (folder / "requirements.txt").read_text("utf-8")
    if "surefoot" not in needed:
        told.append(f"Add this to requirements.txt:\n  {_REQUIREMENTS.splitlines()[1]}")
    return told
