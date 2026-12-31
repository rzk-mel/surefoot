"""The files of `surefoot docker`. scripts/check_docker.py runs them for real."""

import os
from pathlib import Path

import pytest
import yaml

from surefoot import SurefootError
from surefoot.cli import main


def test_the_files():
    main(["new", "shop"])
    assert main(["docker", "shop/app.py"]) in (0, None)
    folder = Path("shop")
    compose = yaml.safe_load((folder / "compose.yaml").read_text("utf-8"))
    server, worker = compose["services"]["server"], compose["services"]["worker"]
    assert server["ports"] == ["127.0.0.1:8000:8000"]
    assert "ports" not in compose["services"]["database"]
    assert worker["command"] == ["surefoot", "work", "app.py"]
    assert server["restart"] == worker["restart"] == "always"
    assert worker["deploy"]["replicas"] == 2
    assert server["environment"]["SUREFOOT_ENV"] == "production"
    assert '"serve", "app.py"' in (folder / "Dockerfile").read_text("utf-8")
    assert "FILE" not in (folder / "Dockerfile").read_text("utf-8")
    lines = (folder / ".env").read_text("utf-8").splitlines()
    made = dict(line.split("=") for line in lines if line and not line.startswith("#"))
    assert set(made) == {"POSTGRES_PASSWORD", "SUREFOOT_SECRET", "SUREFOOT_LOGIN_KEY"}
    assert len(set(made.values())) == 3
    assert all(len(v) == 64 for v in made.values())
    if os.name != "nt":
        assert (folder / ".env").stat().st_mode & 0o077 == 0
    for name in (".gitignore", ".dockerignore"):
        assert ".env" in (folder / name).read_text("utf-8").splitlines()


def test_what_is_there_stays(capsys):
    Path("app.py").write_text("", "utf-8")
    for name in ("Dockerfile", ".env", "requirements.txt", ".gitignore", ".dockerignore"):
        Path(name).write_text("mine", "utf-8")
    main(["docker"])
    assert "SUREFOOT_ENV" not in Path("compose.yaml").read_text("utf-8")  # there is no such section
    assert Path("Dockerfile").read_text("utf-8") == Path(".env").read_text("utf-8") == "mine"
    assert Path(".gitignore").read_text("utf-8") == Path(".dockerignore").read_text("utf-8") == "mine\n.env\n"
    assert "Add this to requirements.txt" in capsys.readouterr().out
    main(["docker"])
    assert Path(".gitignore").read_text("utf-8") == "mine\n.env\n"


def test_wrong_files():
    from surefoot.docker import write

    with pytest.raises(SurefootError, match="does not exist"):
        write(Path("none.py"))
    Path('a" b.py').write_text("", "utf-8") if os.name != "nt" else Path("a b.py").write_text("", "utf-8")
    with pytest.raises(SurefootError, match="a name of letters"):
        write(next(Path().glob("a*.py")))


def test_https_and_the_sandbox(capsys):
    Path("app.py").write_text("agent = Agent(tools=[Sandbox()])", "utf-8")
    main(["docker", "--domain", "agents.example.com"])
    compose = yaml.safe_load(Path("compose.yaml").read_text("utf-8"))
    services = compose["services"]
    assert "@" not in Path("compose.yaml").read_text("utf-8").replace("@database", "")
    assert "agents.example.com {\n\treverse_proxy server:8000" in Path("Caddyfile").read_text("utf-8")
    assert services["sandbox"]["network_mode"] == "none"
    assert services["sandbox"]["volumes"] == ["boxes:/boxes"]
    assert "env_file" not in services["sandbox"]
    limits = services["sandbox"]["deploy"]["resources"]["limits"]
    assert services["sandbox"]["memswap_limit"] == limits["memory"]
    assert services["server"]["environment"]["SUREFOOT_SANDBOX"] == "/boxes"
    used = {v.split(":")[0] for s in services.values() for v in s.get("volumes", [])}
    assert used - {"./Caddyfile"} == set(compose["volumes"])
    compile(Path("sandbox/box.py").read_text("utf-8"), "box.py", "exec")
    assert "/boxes" in Path("sandbox/Dockerfile").read_text("utf-8")
    assert "agents.example.com point to" in capsys.readouterr().out
    main(["docker", "--domain", "agents.example.com"])
    assert "give it another name" in capsys.readouterr().out


def test_without_them_they_are_not_there():
    Path("app.py").write_text("# Sandbox is not used", "utf-8")
    main(["docker"])
    text = Path("compose.yaml").read_text("utf-8")
    assert "@" not in text.replace("@database", "")
    assert set(yaml.safe_load(text)["services"]) == {"server", "worker", "database"}
    assert not Path("sandbox").exists()
    for wrong in ("a b.com", "x; rm -rf /", "nodots", "https://a.com", "a.com/x"):
        assert main(["docker", "--domain", wrong]) == 1
