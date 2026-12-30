"""Settings from surefoot.toml, one section per environment."""

from __future__ import annotations

import os
import re
import tomllib
from dataclasses import dataclass, field, fields
from functools import lru_cache
from pathlib import Path
from typing import Any

from .errors import SurefootError


@dataclass(frozen=True)
class Settings:
    model: str = ""
    max_steps: int = 20
    max_cost: float | None = None
    context_limit: int = 150_000
    record: str = "full"  # full, metadata or off
    path: str = ".surefoot"
    zone: str = ""  # the time zone for schedules, such as Asia/Jakarta
    schema: str = "surefoot"  # the part of the database for this project, if it is in Postgres
    connections: int = 10  # to Postgres, at most, for each program
    database: str = field(default="", repr=False)  # from SUREFOOT_DATABASE
    prices: dict[str, dict[str, float]] = field(default_factory=dict)


def _find() -> Path | None:
    here = Path.cwd()
    return next((p / "surefoot.toml" for p in (here, *here.parents) if (p / "surefoot.toml").is_file()), None)


def project() -> Path:
    """The folder with surefoot.toml, or the current one."""
    file = _find()
    return file.parent if file else Path.cwd()


def environment() -> str:
    return os.environ.get("SUREFOOT_ENV", "default")


@lru_cache(maxsize=1)
def settings() -> Settings:
    """[default], then the section named by SUREFOOT_ENV, then SUREFOOT_MODEL, SUREFOOT_RECORD and SUREFOOT_SCHEMA."""
    file, data = _find(), {}
    if file:
        try:
            data = tomllib.loads(file.read_text("utf-8"))
        except tomllib.TOMLDecodeError as error:
            raise SurefootError(f"{file}: {error}") from None
    name = environment()
    if name != "default" and name not in data:
        known = ", ".join(k for k in data if k != "prices") or "none"
        raise SurefootError(f"SUREFOOT_ENV is {name!r}, but surefoot.toml has no [{name}] section. Found: {known}.")
    merged: dict[str, Any] = {**data.get("default", {}), **data.get(name, {}), "prices": data.get("prices", {})}
    for key in merged:
        if re.search(r"key|secret|password|token$", key, re.I):
            raise SurefootError(f"{file}: keep {key!r} out of this file. Use an environment variable.")
        if key == "database":
            raise SurefootError(f"{file}: keep the address of the database in SUREFOOT_DATABASE, with its password.")
        if key not in {f.name for f in fields(Settings)}:
            allowed = ", ".join(f.name for f in fields(Settings))
            raise SurefootError(f"{file}: unknown setting {key!r}. Allowed: {allowed}.")
    for key in ("model", "record", "schema"):
        if value := os.environ.get(f"SUREFOOT_{key.upper()}"):
            merged[key] = value
    if merged.get("record", "full") not in ("full", "metadata", "off"):
        raise SurefootError("record must be 'full', 'metadata' or 'off'.")
    merged["database"] = os.environ.get("SUREFOOT_DATABASE", "")
    if merged["database"] and not re.match(r"postgres(ql)?://", merged["database"]):
        raise SurefootError("SUREFOOT_DATABASE must begin with postgresql://")
    # Fixed now, so that changing the folder later does not split the record.
    merged["path"] = str(project() / merged.get("path", ".surefoot"))
    return Settings(**merged)
