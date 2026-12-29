import pytest

from surefoot import engine, record
from surefoot.settings import settings


@pytest.fixture(autouse=True)
def project(tmp_path, monkeypatch):
    """Every test gets its own folder, record and settings."""
    monkeypatch.chdir(tmp_path)
    for name in ("SUREFOOT_ENV", "SUREFOOT_MODEL", "SUREFOOT_RECORD", "SUREFOOT_SECRET"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr(engine, "BACKOFF", 0.001)
    monkeypatch.setenv("NO_PROXY", "127.0.0.1,localhost")
    settings.cache_clear()
    yield tmp_path
    record.flush()
    settings.cache_clear()
