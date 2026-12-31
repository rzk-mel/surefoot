"""`surefoot docker`: the files that run your agents in containers, with a worker and Postgres."""

from __future__ import annotations

import secrets
import tomllib
from pathlib import Path

from .errors import SurefootError

_DOCKERFILE = """\
FROM python:3.14-slim
ENV PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
WORKDIR /app
# Nothing in here runs as root. The two folders are for volumes.
RUN useradd --uid 10001 --create-home app && mkdir -p /app/.surefoot /marks && chown app /app/.surefoot /marks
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
  volumes:
    - files:/app/.surefoot
    - marks:/marks
  cap_drop: [ALL]
  security_opt: ["no-new-privileges:true"]
  depends_on:
    database: { condition: service_healthy }

services:
  server:
    <<: *surefoot
    # Only this computer can reach it. Put something with HTTPS in front of it, such as Caddy, before others do.
    ports: ["127.0.0.1:8000:8000"]

  worker:                    # does the jobs of later() and every()
    <<: *surefoot
    command: ["surefoot", "work", "FILE"]
    healthcheck: { disable: true }
    deploy: { replicas: 2 }  # if one dies, the other one goes on at once

  database:                  # not needed if your cloud has a Postgres: change SUREFOOT_DATABASE, and delete this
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

volumes: { database: {}, files: {}, marks: {} }
"""

_REQUIREMENTS = """\
# For a fixed version, put a commit in the place of refs/heads/main.
surefoot[server,postgres,login] @ https://github.com/rzk-mel/surefoot/archive/refs/heads/main.zip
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


def write(file: Path) -> list[str]:
    """Write the files next to the program, and leave alone what is there. Returns what to tell."""
    if not file.is_file():
        raise SurefootError(f"{file} does not exist.")
    if not all(c.isalnum() or c in "._-" for c in file.name):
        raise SurefootError(f"Give {file.name!r} a name of letters, digits, _ and -.")
    folder, told = file.parent, []
    settings = folder / "surefoot.toml"
    has_production = settings.is_file() and "production" in tomllib.loads(settings.read_text("utf-8"))
    compose = _COMPOSE if has_production else _COMPOSE.replace("    SUREFOOT_ENV: production\n", "")
    wanted = {
        "Dockerfile": _DOCKERFILE.replace('"FILE"', f'"{file.name}"'),
        "compose.yaml": compose.replace('"FILE"', f'"{file.name}"'),
        ".dockerignore": "\n".join(_HIDDEN) + "\n",
        "requirements.txt": _REQUIREMENTS,
    }
    for name, text in wanted.items():
        if (folder / name).exists():
            told.append(f"{name:<18} was there, and stays as it is")
        else:
            (folder / name).write_text(text, "utf-8")
            told.append(f"{name:<18} written")
    env = folder / ".env"
    if env.exists():
        told.append(".env               was there, and stays as it is")
    else:
        env.touch(mode=0o600)
        env.write_text(_ENV.format(*(secrets.token_hex(32) for _ in range(3))), "utf-8")
        told.append(".env               written, with new secrets. Put the key of your model there.")
    for name in (".gitignore", ".dockerignore"):
        rules = folder / name
        lines = rules.read_text("utf-8").splitlines() if rules.exists() else []
        if ".env" not in (line.strip().strip("/") for line in lines):
            rules.write_text("\n".join([*lines, ".env"]) + "\n", "utf-8")
    needed = (folder / "requirements.txt").read_text("utf-8")
    if "surefoot" not in needed:
        told.append(f"Add this to requirements.txt:\n  {_REQUIREMENTS.splitlines()[1]}")
    return told
