import os
import sqlite3
import uuid
from pathlib import Path

import pytest

from surefoot import database, engine, record, switch
from surefoot.settings import settings

# Run all tests with Postgres: TEST_POSTGRES=postgresql://... pytest
POSTGRES = os.environ.get("TEST_POSTGRES", "")


_real = sqlite3.connect


def _connect(file, *more, **options):
    """Tests that look into a file of surefoot, or change something in it, do so in Postgres."""
    path = Path(str(file).removeprefix("file://").partition("?")[0]).absolute()
    if settings().database and path.parent == Path(settings().path) and not path.name.startswith("knowledge-"):
        database.tables_of()
        return database.open_database(path, "")
    return _real(file, *more, **options)


def pytest_collection_modifyitems(items):
    if POSTGRES:
        for item in items:
            if item.get_closest_marker("files_only"):
                item.add_marker(pytest.mark.skip(reason="about files"))


@pytest.fixture(autouse=True)
def project(tmp_path, monkeypatch):
    """Every test gets its own folder, record and settings."""
    monkeypatch.chdir(tmp_path)
    for name in (
        "SUREFOOT_ENV",
        "SUREFOOT_MODEL",
        "SUREFOOT_RECORD",
        "SUREFOOT_SECRET",
        "SUREFOOT_MARKS",
        "SUREFOOT_DATABASE",
    ):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr(engine, "BACKOFF", 0.001)
    monkeypatch.setenv("NO_PROXY", "127.0.0.1,localhost")
    monkeypatch.setenv("XDG_STATE_HOME", str(tmp_path / "state"))
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path / "state"))
    monkeypatch.setattr(switch, "_seen", (0, "", []))
    if POSTGRES:
        schema = f"t{uuid.uuid4().hex[:12]}"
        monkeypatch.setenv("SUREFOOT_DATABASE", POSTGRES)
        monkeypatch.setenv("SUREFOOT_SCHEMA", schema)
        monkeypatch.setattr(sqlite3, "connect", _connect)
    settings.cache_clear()
    yield tmp_path
    record.flush()
    database.let_go()
    settings.cache_clear()
    if POSTGRES:
        from surefoot import postgres

        db = postgres._connect(POSTGRES)
        db.execute("set client_min_messages = warning")
        db.execute(f"drop schema if exists {schema} cascade")
        db.close()
        postgres._ready.clear()
