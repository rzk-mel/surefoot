import pytest

from surefoot import engine, record, switch
from surefoot.settings import settings


@pytest.fixture(autouse=True)
def project(tmp_path, monkeypatch):
    """Every test gets its own folder, record and settings."""
    monkeypatch.chdir(tmp_path)
    for name in ("SUREFOOT_ENV", "SUREFOOT_MODEL", "SUREFOOT_RECORD", "SUREFOOT_SECRET", "SUREFOOT_MARKS"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr(engine, "BACKOFF", 0.001)
    monkeypatch.setenv("NO_PROXY", "127.0.0.1,localhost")
    monkeypatch.setenv("XDG_STATE_HOME", str(tmp_path / "state"))
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path / "state"))
    monkeypatch.setattr(switch, "_seen", (0, "", []))
    settings.cache_clear()
    yield tmp_path
    record.flush()
    settings.cache_clear()
